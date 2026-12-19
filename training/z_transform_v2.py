"""冻结 Z 的条件 PSCO/Flow v2 原型（P1/P2 修改，隔离于 C708）。

P1（PSCO）：
- 近恒等残差算子 z' = z + alpha * f_theta(z,c)，输出层零初始化（step0=identity）；
- FiLM 条件注入 h（不再只做输入加性移位）；仅瞬态段，不做 16 步渐近收缩；
- per-token 区域头（输入 z1 + 条件 c），区间用 interval score + coverage 校准；
- 投影时 detach 区域边界，避免端点 MSE 反向压 width；
- 条件交换对比 loss、输出方差守卫、raw/projected 分开记录。

P2（Flow）：
- 指令 c 独立为全局 FiLM + 单 token pooled cross-attn，不再与 256 个 z1 token 拼接；
- z1 经独立 start_proj 注入，与指令条件解耦；开启 use_adaln=True；
- condition dropout + condition-swap margin loss；
- 更强光度变换、独立短模板、zero-velocity baseline、端点 unroll 损失。

仅本地/实验原型；不修改 C708 的 training/z_transform.py 与已排队任务。
"""

from __future__ import annotations

import math
from typing import Dict, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from model.flow import VelocityField
from model.psco import make_contractive_a


TRANSFORM_NAMES_V2: Tuple[str, ...] = (
    "identity", "brighten", "darken", "contrast_up",
    "contrast_down", "warmer", "cooler", "noise",
)
TEMPLATES_V2: Dict[str, str] = {
    "identity": "unchanged",
    "brighten": "brighter",
    "darken": "darker",
    "contrast_up": "high contrast",
    "contrast_down": "low contrast",
    "warmer": "warmer",
    "cooler": "cooler",
    "noise": "noisy",
}


def apply_photometric_transform_v2(img: torch.Tensor, cmd_ids: torch.Tensor) -> torch.Tensor:
    out = []
    for i in range(img.shape[0]):
        x = img[i:i + 1]
        cmd = TRANSFORM_NAMES_V2[int(cmd_ids[i].item()) % len(TRANSFORM_NAMES_V2)]
        if cmd == "identity":
            y = x
        elif cmd == "brighten":
            y = x * 1.8
        elif cmd == "darken":
            y = x * 0.35
        elif cmd == "contrast_up":
            mean = x.mean(dim=(1, 2, 3), keepdim=True)
            y = (x - mean) * 1.8 + mean
        elif cmd == "contrast_down":
            mean = x.mean(dim=(1, 2, 3), keepdim=True)
            y = (x - mean) * 0.35 + mean
        elif cmd == "warmer":
            gain = torch.ones(x.shape[1], dtype=x.dtype, device=x.device)
            if x.shape[1] >= 3:
                gain[0], gain[1], gain[2] = 1.6, 1.0, 0.4
            y = x * gain.view(1, -1, 1, 1)
        elif cmd == "cooler":
            gain = torch.ones(x.shape[1], dtype=x.dtype, device=x.device)
            if x.shape[1] >= 3:
                gain[0], gain[1], gain[2] = 0.4, 1.0, 1.6
            y = x * gain.view(1, -1, 1, 1)
        elif cmd == "noise":
            y = x + 0.4 * torch.randn_like(x)
        else:
            raise ValueError(cmd)
        out.append(y)
    return torch.cat(out, dim=0)


def encode_instruction_ids_v2(tokenizer, cmd_ids: torch.Tensor, length: int, device: torch.device) -> torch.Tensor:
    rows = []
    for i in range(int(cmd_ids.numel())):
        cmd = TRANSFORM_NAMES_V2[int(cmd_ids[i].item()) % len(TRANSFORM_NAMES_V2)]
        ids = list(tokenizer.encode(TEMPLATES_V2[cmd], int(length)))[:int(length)]
        pad = int(getattr(tokenizer, "pad_id", 0))
        ids = ids + [pad] * (int(length) - len(ids))
        rows.append(ids)
    return torch.tensor(rows, dtype=torch.long, device=device)


def _masked_mse(pred, target, valid=None):
    err = (pred - target).pow(2)
    if valid is None:
        return err.mean()
    mask = valid.to(device=err.device, dtype=err.dtype)
    if mask.ndim == err.ndim - 1:
        mask = mask.unsqueeze(-1)
    mask = mask.expand_as(err)
    return (err * mask).sum() / mask.sum().clamp_min(1.0)


def _masked_cos(pred, target, valid=None):
    cos = F.cosine_similarity(pred.float(), target.float(), dim=-1)
    if valid is None:
        return cos.mean()
    mask = valid.to(device=cos.device, dtype=cos.dtype)
    return (cos * mask).sum() / mask.sum().clamp_min(1.0)


def _masked_mean(x, valid=None):
    if valid is None:
        return x.mean()
    mask = valid.to(device=x.device, dtype=x.dtype)
    if mask.ndim == x.ndim - 1:
        mask = mask.unsqueeze(-1)
    mask = mask.expand_as(x)
    return (x * mask).sum() / mask.sum().clamp_min(1.0)


def _image_encoder(model):
    enc = getattr(model, "image_target", None)
    return enc if enc is not None else model.image_online


def _text_encoder(model):
    enc = getattr(model, "text_target", None)
    return enc if enc is not None else model.text_online


class FiLMPsiResidual(nn.Module):
    """近恒等残差算子：z' = z + alpha * out_proj(transient_psi(z, cond))。"""

    def __init__(self, dim, transient_steps=1, delta=0.05, gamma=0.10, alpha_init=0.1):
        super().__init__()
        self.dim = dim
        self.transient_steps = int(transient_steps)
        self.delta = float(delta)
        self.gamma = float(gamma)
        self.h_proj = nn.Sequential(
            nn.LayerNorm(dim), nn.Linear(dim, dim), nn.GELU(), nn.Linear(dim, dim))
        # 输出层零初始化已保证 step0=identity；cond_film 用常规小随机初始化，
        # 避免 FiLM 条件在 out_proj 刚离开零时仍被零初始化双重拖慢。
        self.cond_film = nn.Linear(dim, 2 * dim)
        self.proj_a = nn.Linear(dim, dim)
        self.proj_b = nn.Linear(dim, dim)
        self.proj_gate = nn.Linear(dim, dim)
        self.out_proj = nn.Linear(dim, dim)
        nn.init.zeros_(self.out_proj.weight)
        nn.init.zeros_(self.out_proj.bias)
        self.alpha = nn.Parameter(torch.tensor(float(alpha_init)))

    def forward(self, z, valid, cond_global):
        h = self.h_proj(z)
        scale, shift = self.cond_film(cond_global).chunk(2, dim=-1)
        h = h * (1.0 + scale.unsqueeze(1)) + shift.unsqueeze(1)
        if valid is not None:
            h = h * valid.to(device=h.device, dtype=h.dtype).unsqueeze(-1)
        a_h = make_contractive_a(self.proj_a(h), self.delta, self.gamma)
        b_h = self.proj_b(h)
        g = torch.sigmoid(self.proj_gate(h))
        z_cur = z
        for _ in range(self.transient_steps):
            inc = (a_h - 1.0) * z_cur + b_h
            z_cur = z_cur + g * inc
        delta = self.alpha * self.out_proj(z_cur)
        z_new = z + delta
        if valid is not None:
            z_new = torch.where(valid.to(device=z.device, dtype=torch.bool).unsqueeze(-1), z_new, z)
        return z_new, z_cur


class TokenRegionHead(nn.Module):
    """per-token 区域头：输入 (z1, cond_global)，输出中心/宽度 [B,L,d]。"""

    def __init__(self, dim, min_width=0.05):
        super().__init__()
        self.min_width = float(min_width)
        self.net = nn.Sequential(
            nn.Linear(2 * dim, dim), nn.GELU(), nn.Linear(dim, 2 * dim))

    def forward(self, z, cond_global):
        c = cond_global.unsqueeze(1).expand(-1, z.shape[1], -1)
        params = self.net(torch.cat([z, c], dim=-1))
        center_res, raw_width = params.chunk(2, dim=-1)
        center = z + center_res
        width = F.softplus(raw_width) + self.min_width
        return center, width


class TransformFlowV2(nn.Module):
    """独立指令条件（FiLM + pooled cross-attn）与 z1 起点条件分离的变换流。"""

    def __init__(self, dim, cfg):
        super().__init__()
        heads = int(getattr(cfg, "flow_heads", getattr(cfg, "heads", 4)))
        if dim % heads != 0:
            heads = 1
        self.flow = VelocityField(
            dim,
            depth=int(getattr(cfg, "flow_depth", 2)),
            heads=heads,
            mlp_ratio=float(getattr(cfg, "mlp_ratio", 4.0)),
            use_adaln=True,  # P2：优先启用 AdaLN 全局调制
            grad_checkpoint=False,
            score_enabled=False,
            cond_heads=getattr(cfg, "flow_cond_heads", None),
            loop_depth=1,
        )
        self.cond_film = nn.Linear(dim, 2 * dim)
        nn.init.zeros_(self.cond_film.weight)
        nn.init.zeros_(self.cond_film.bias)
        self.start_proj = nn.Linear(dim, dim)
        nn.init.zeros_(self.start_proj.weight)
        nn.init.zeros_(self.start_proj.bias)
        self.null_cond = nn.Parameter(torch.zeros(dim))

    def _prepare_cond(self, cond_global, drop_mask=None):
        if drop_mask is not None:
            null = self.null_cond.unsqueeze(0).expand_as(cond_global)
            cond_global = torch.where(drop_mask.unsqueeze(-1), null, cond_global)
        return cond_global

    def velocity(self, z_t, t, z1, cond_global, valid1=None, drop_mask=None):
        cond = self._prepare_cond(cond_global, drop_mask)
        scale, shift = self.cond_film(cond).chunk(2, dim=-1)
        z_in = z_t * (1.0 + scale.unsqueeze(1)) + shift.unsqueeze(1) + self.start_proj(z1)
        cond_tokens = cond.unsqueeze(1)
        cond_valid = torch.ones(cond_tokens.shape[:2], dtype=torch.bool, device=cond_tokens.device)
        return self.flow(z_in, t, c=cond_tokens, source_valid=cond_valid, target_valid=valid1)

    def sample(self, z1, cond_global, valid1=None, steps=4, drop_mask=None):
        z = z1.clone()
        n = max(int(steps), 1)
        for i in range(n):
            t = torch.full((z1.shape[0],), i / n, device=z1.device, dtype=z1.dtype)
            v = self.velocity(z, t, z1, cond_global, valid1=valid1, drop_mask=drop_mask)
            z = z + v / n
        return z


class ZTransformV2Module(nn.Module):
    def __init__(self, cfg, *, cond_mode="command", num_commands=8, alpha_init=0.1):
        super().__init__()
        self.cfg = cfg
        self.dim = int(cfg.dim)
        self.cond_mode = str(cond_mode)
        self.num_commands = int(num_commands)
        self.min_width = float(getattr(cfg, "z_transform_region_min_width", 0.05))
        self.alpha = float(getattr(cfg, "z_transform_alpha", 0.1))

        self.cond_norm = nn.LayerNorm(self.dim)
        if self.cond_mode == "command":
            self.cmd_embed = nn.Embedding(self.num_commands, self.dim)
            self.cond_proj = nn.Linear(self.dim, self.dim)
        else:
            self.cond_proj = nn.Sequential(
                nn.LayerNorm(self.dim), nn.Linear(self.dim, self.dim), nn.GELU(), nn.Linear(self.dim, self.dim))

        self.psi = FiLMPsiResidual(
            self.dim,
            transient_steps=int(getattr(cfg, "psi_transient_steps", 1)),
            delta=float(getattr(cfg, "psi_delta", 0.05)),
            gamma=float(getattr(cfg, "psi_gamma", 0.10)),
            alpha_init=float(alpha_init),
        )
        self.region = TokenRegionHead(self.dim, min_width=self.min_width)
        self.flow = TransformFlowV2(self.dim, cfg)

    def encode_cond(self, cmd_ids=None, c_tokens=None, c_valid=None):
        if self.cond_mode == "command":
            if cmd_ids is None:
                raise ValueError("command 模式需要 cmd_ids")
            return self.cond_proj(self.cond_norm(self.cmd_embed(cmd_ids.long())))
        if c_tokens is None:
            raise ValueError("text 模式需要 c_tokens")
        if c_valid is None:
            pooled = c_tokens.mean(dim=1)
        else:
            mask = c_valid.to(device=c_tokens.device, dtype=c_tokens.dtype).unsqueeze(-1)
            pooled = (c_tokens * mask).sum(dim=1) / mask.sum(dim=1).clamp_min(1.0)
        return self.cond_proj(pooled)

    def region_params(self, z1, cond_global):
        return self.region(z1, cond_global)

    def psi_residual(self, z1, valid1, cond_global):
        return self.psi(z1, valid1, cond_global)

    @staticmethod
    def project(z, center, width):
        low = center - width
        high = center + width
        return torch.minimum(torch.maximum(z, low), high)

    @staticmethod
    def region_energy(z, center, width, valid=None):
        low = center - width
        high = center + width
        excess = (low - z).clamp_min(0.0) + (z - high).clamp_min(0.0)
        return _masked_mean(excess.pow(2).mean(dim=-1), valid)

    @staticmethod
    def interval_score(z_target, center, width, valid=None, alpha=0.1):
        low = center - width
        high = center + width
        score = (high - low) + (2.0 / alpha) * (low - z_target).clamp_min(0.0) \
            + (2.0 / alpha) * (z_target - high).clamp_min(0.0)
        return _masked_mean(score.mean(dim=-1), valid)

    @staticmethod
    def coverage_loss(z_target, center, width, valid=None, target_cov=0.9):
        low = center - width
        high = center + width
        inside = ((z_target >= low) & (z_target <= high)).to(dtype=z_target.dtype)
        cov = _masked_mean(inside.mean(dim=-1), valid)
        return (cov - float(target_cov)).pow(2)

    @staticmethod
    def variance_guard(pred, target, valid=None, min_ratio=0.1):
        pv = pred.var(dim=1, unbiased=False)
        tv = target.var(dim=1, unbiased=False)
        penalty = (float(min_ratio) * tv - pv).clamp_min(0.0).mean()
        return penalty / tv.mean().clamp_min(1e-6)


def flow_velocity_mse(module, z1, z2, valid1, valid2, cond, *, drop_mask=None,
                      t=None, z_t=None):
    b = z1.shape[0]
    if t is None:
        t = torch.rand(b, device=z1.device, dtype=z1.dtype)
    if z_t is None:
        z_t = (1.0 - t)[:, None, None] * z1 + t[:, None, None] * z2
    target_v = z2 - z1
    v = module.flow.velocity(z_t, t, z1, cond, valid1=valid1, drop_mask=drop_mask)
    return _masked_mse(v, target_v, valid2), v, t, z_t


def z_transform_v2_losses(
    module: ZTransformV2Module,
    z1, z2, valid1, valid2,
    cmd_ids=None, alt_cmd_ids=None,
    c_tokens=None, c_valid=None, alt_c_tokens=None, alt_c_valid=None,
    weights=None, cond_dropout=0.1, margin=0.05,
) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
    w = {
        "psi": 1.0, "region": 1.0, "coverage": 0.1, "stop": 0.1,
        "var": 0.1, "cond": 0.5, "flow": 1.0, "endpoint": 0.1,
    }
    if weights:
        w.update({k: float(v) for k, v in weights.items()})
    zero = torch.zeros((), device=z1.device, dtype=z1.dtype)
    total = zero
    parts: Dict[str, torch.Tensor] = {}
    cond = module.encode_cond(cmd_ids, c_tokens, c_valid)
    alt_cond = module.encode_cond(alt_cmd_ids, alt_c_tokens, alt_c_valid)

    if w["psi"] or w["region"] or w["coverage"] or w["stop"] or w["var"]:
        center, width = module.region_params(z1, cond)
        z_raw, _ = module.psi_residual(z1, valid1, cond)
        z_proj = module.project(z_raw, center.detach(), width.detach())
        psi_endpoint = _masked_mse(z_proj, z2, valid2)
        psi_raw_mse = _masked_mse(z_raw, z2, valid2)
        interval = module.interval_score(z2, center, width, valid2, alpha=0.1)
        coverage = module.coverage_loss(z2, center, width, valid2, target_cov=0.9)
        var_guard = module.variance_guard(z_raw, z2, valid2)
        z2_raw, _ = module.psi_residual(z2, valid2, cond)
        z2_stop = module.project(z2_raw, center.detach(), width.detach())
        stop_loss = _masked_mse(z2_stop, z2, valid2)

        center_alt, width_alt = module.region_params(z1, alt_cond)
        z_alt_raw, _ = module.psi_residual(z1, valid1, alt_cond)
        z_alt = module.project(z_alt_raw, center_alt.detach(), width_alt.detach())
        alt_mse = _masked_mse(z_alt, z2, valid2)
        cond_psi = (margin + alt_mse - psi_endpoint).clamp_min(0.0)

        total = total + (
            w["psi"] * psi_endpoint + w["region"] * interval
            + w["coverage"] * coverage + w["stop"] * stop_loss
            + w["var"] * var_guard + w["cond"] * cond_psi
        )
        parts.update({
            "psi_endpoint": psi_endpoint.detach(),
            "psi_raw_mse": psi_raw_mse.detach(),
            "interval": interval.detach(),
            "coverage_loss": coverage.detach(),
            "var_guard": var_guard.detach(),
            "psi_stop": stop_loss.detach(),
            "cond_psi": cond_psi.detach(),
            "region_width": width.mean().detach(),
        })
    else:
        parts.update({k: zero for k in (
            "psi_endpoint", "psi_raw_mse", "interval", "coverage_loss",
            "var_guard", "psi_stop", "cond_psi", "region_width")})

    if w["flow"] or w["endpoint"]:
        drop = None
        if cond_dropout and cond_dropout > 0:
            drop = torch.rand(z1.shape[0], device=z1.device) < float(cond_dropout)
        flow_loss, _v, t, z_t = flow_velocity_mse(
            module, z1, z2, valid1, valid2, cond, drop_mask=drop)
        endpoint_loss = zero
        if w["endpoint"]:
            z_end = module.flow.sample(z1, cond, valid1=valid1, steps=4)
            endpoint_loss = _masked_mse(z_end, z2, valid2)
        alt_flow, _va, _, _ = flow_velocity_mse(
            module, z1, z2, valid1, valid2, alt_cond, t=t, z_t=z_t)
        cond_flow = (margin + alt_flow - flow_loss).clamp_min(0.0)
        zero_vel = _masked_mse(z1, z2, valid2)
        vel_norm = (z2 - z1).pow(2).mean().sqrt()
        total = total + (
            w["flow"] * flow_loss + w["endpoint"] * endpoint_loss
            + w["cond"] * cond_flow
        )
        parts.update({
            "flow": flow_loss.detach(),
            "flow_endpoint": endpoint_loss.detach(),
            "cond_flow": cond_flow.detach(),
            "zero_velocity_mse": zero_vel.detach(),
            "target_velocity_norm": vel_norm.detach(),
        })
    else:
        parts.update({k: zero for k in (
            "flow", "flow_endpoint", "cond_flow", "zero_velocity_mse", "target_velocity_norm")})
    return total, parts


def train_z_transform_v2_stage(
    model, module, batch_fn, device, *,
    steps=300, lr=1e-3, grad_accum=4, pad_id=0, weights=None,
    cond_dropout=0.1, margin=0.05, log_every=20, seed=42,
):
    torch.manual_seed(int(seed))
    for p in model.parameters():
        p.requires_grad_(False)
    model.eval()
    module.to(device)
    module.train()
    opt = torch.optim.AdamW(module.parameters(), lr=float(lr), weight_decay=1e-4)
    history = []
    opt.zero_grad(set_to_none=True)
    for step in range(1, int(steps) + 1):
        loss_sum = 0.0
        parts_sum: Dict[str, float] = {}
        for _ in range(max(int(grad_accum), 1)):
            img1, img2, cmd_ids, alt_cmd_ids, instr_ids, alt_instr_ids = batch_fn()
            with torch.no_grad():
                z1, v1 = _image_encoder(model)(img1)
                z2, v2 = _image_encoder(model)(img2)
                if module.cond_mode == "text":
                    c_tokens, c_valid = _text_encoder(model)(instr_ids, pad_id=pad_id)
                    alt_tokens, alt_valid = _text_encoder(model)(alt_instr_ids, pad_id=pad_id)
                else:
                    c_tokens = c_valid = alt_tokens = alt_valid = None
            total, parts = z_transform_v2_losses(
                module, z1, z2, v1, v2,
                cmd_ids=cmd_ids, alt_cmd_ids=alt_cmd_ids,
                c_tokens=c_tokens, c_valid=c_valid,
                alt_c_tokens=alt_tokens, alt_c_valid=alt_valid,
                weights=weights, cond_dropout=cond_dropout, margin=margin)
            (total / max(int(grad_accum), 1)).backward()
            loss_sum += float(total.detach().cpu())
            for k, v in parts.items():
                parts_sum[k] = parts_sum.get(k, 0.0) + float(v.cpu())
        torch.nn.utils.clip_grad_norm_(module.parameters(), 1.0)
        opt.step()
        opt.zero_grad(set_to_none=True)
        denom = max(int(grad_accum), 1)
        row = {"step": step, "loss": loss_sum / denom}
        row.update({k: v / denom for k, v in parts_sum.items()})
        history.append(row)
        if log_every > 0 and (step % int(log_every) == 0 or step == 1 or step == int(steps)):
            print(
                f"[z_v2] step={step} loss={row['loss']:.4f} "
                f"psi={row['psi_endpoint']:.4f} raw={row['psi_raw_mse']:.4f} "
                f"interval={row['interval']:.4f} flow={row['flow']:.4f} "
                f"cond_psi={row['cond_psi']:.4f} cond_flow={row['cond_flow']:.4f}",
                flush=True)
    return history


@torch.no_grad()
def evaluate_z_transform_v2(
    model, module, batch_fn, device, *,
    pad_id=0, num_batches=16, flow_steps=8,
):
    module.to(device)
    module.eval()
    sums: Dict[str, float] = {}
    counts: Dict[str, float] = {}

    def add(key, value, valid=None):
        if valid is None:
            val_sum = float(value.detach().float().mean().cpu())
            weight = 1.0
        else:
            mask = valid.detach().float()
            if mask.ndim == value.ndim - 1:
                mask = mask.unsqueeze(-1)
            mask = mask.expand_as(value)
            val_sum = float((value.detach().float() * mask).sum().cpu())
            weight = float(mask.sum().cpu())
        sums[key] = sums.get(key, 0.0) + val_sum
        counts[key] = counts.get(key, 0.0) + weight

    for _ in range(max(int(num_batches), 1)):
        img1, img2, cmd_ids, alt_cmd_ids, instr_ids, alt_instr_ids = batch_fn()
        z1, v1 = _image_encoder(model)(img1)
        z2, v2 = _image_encoder(model)(img2)
        if module.cond_mode == "text":
            c_tokens, c_valid = _text_encoder(model)(instr_ids, pad_id=pad_id)
            alt_tokens, alt_valid = _text_encoder(model)(alt_instr_ids, pad_id=pad_id)
            cond = module.encode_cond(c_tokens=c_tokens, c_valid=c_valid)
            alt_cond = module.encode_cond(c_tokens=alt_tokens, c_valid=alt_valid)
        else:
            cond = module.encode_cond(cmd_ids=cmd_ids)
            alt_cond = module.encode_cond(cmd_ids=alt_cmd_ids)

        center, width = module.region_params(z1, cond)
        z_raw, _ = module.psi_residual(z1, v1, cond)
        z_psi = module.project(z_raw, center.detach(), width.detach())
        z_psi_alt_raw, _ = module.psi_residual(z1, v1, alt_cond)
        center_alt, width_alt = module.region_params(z1, alt_cond)
        z_psi_alt = module.project(z_psi_alt_raw, center_alt.detach(), width_alt.detach())
        z_flow = module.flow.sample(z1, cond, valid1=v1, steps=flow_steps)
        z_flow_alt = module.flow.sample(z1, alt_cond, valid1=v1, steps=flow_steps)

        vw = v2.to(dtype=z1.dtype) if v2 is not None else None
        add("endpoint_mse_identity", _masked_mse(z1, z2, vw))
        add("endpoint_cos_identity", _masked_cos(z1, z2, vw))
        add("zero_velocity_mse", _masked_mse(z1, z2, vw))
        add("target_velocity_norm", (z2 - z1).pow(2).mean().sqrt())
        add("endpoint_mse_psi", _masked_mse(z_psi, z2, vw))
        add("endpoint_mse_psi_raw", _masked_mse(z_raw, z2, vw))
        add("endpoint_cos_psi", _masked_cos(z_psi, z2, vw))
        add("endpoint_mse_psi_alt", _masked_mse(z_psi_alt, z2, vw))
        add("endpoint_mse_flow", _masked_mse(z_flow, z2, vw))
        add("endpoint_mse_flow_alt", _masked_mse(z_flow_alt, z2, vw))
        add("endpoint_cos_flow", _masked_cos(z_flow, z2, vw))
        add("region_energy_target", module.region_energy(z2, center, width, vw))
        add("region_energy_psi", module.region_energy(z_psi, center, width, vw))
        add("region_width", width.mean())
        add("region_interval_score", module.interval_score(z2, center, width, vw, alpha=0.1))
        low, high = center - width, center + width
        in_region = ((z2 >= low) & (z2 <= high)).to(dtype=z1.dtype)
        add("region_member_target", in_region, vw)
        add("cond_swap_psi_mse_delta", _masked_mse(z_psi_alt, z2, vw) - _masked_mse(z_psi, z2, vw))
        add("cond_swap_flow_mse_delta", _masked_mse(z_flow_alt, z2, vw) - _masked_mse(z_flow, z2, vw))
        add("cond_swap_psi_output_l1", (z_psi_alt - z_psi).abs().mean())
        add("cond_swap_flow_output_l1", (z_flow_alt - z_flow).abs().mean())
        add("psi_raw_token_var", z_raw.var(dim=1).mean())
        add("psi_proj_token_var", z_psi.var(dim=1).mean())
        add("flow_token_var", z_flow.var(dim=1).mean())
        add("target_token_var", z2.var(dim=1).mean())

        # condition-swap velocity MSE
        t = torch.rand(z1.shape[0], device=z1.device, dtype=z1.dtype)
        z_t = (1.0 - t)[:, None, None] * z1 + t[:, None, None] * z2
        v_ok = module.flow.velocity(z_t, t, z1, cond, valid1=v1)
        v_alt = module.flow.velocity(z_t, t, z1, alt_cond, valid1=v1)
        target_v = z2 - z1
        add("velocity_mse_ok", _masked_mse(v_ok, target_v, vw))
        add("velocity_mse_alt", _masked_mse(v_alt, target_v, vw))
        add("cond_swap_velocity_mse_delta", _masked_mse(v_alt, target_v, vw) - _masked_mse(v_ok, target_v, vw))
        add("cond_swap_velocity_l1", (v_alt - v_ok).abs().mean())
    return {k: sums[k] / max(counts.get(k, 1.0), 1e-12) for k in sums}
