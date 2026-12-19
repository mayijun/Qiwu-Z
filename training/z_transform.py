"""Frozen-Z 的条件 PSCO / Flow 变换阶段骨架（DEV §2.2.237 / C705）。

只做 Z 空间训练与评测，不改变主线前向与默认配置：
- 输入 (Z1, c, Z2)：Z1/Z2 由冻结 encoder 对原图/变换图编码，c 为指令 token；
- PSCO 臂：条件移位后的 PsiLayer + 逐维区间投影（区域 R(c)）；
- Flow 臂：从 Z1 出发的条件直线流匹配（目标速度 Z2-Z1），条件为 (c, Z1)；
- 所有损失 masked mean，兼容 B=1/grad_accum=4；
- 该文件是实验骨架，生产接入前需按 math/dev.md §2.2.237 补高维证明与预注册。
"""

from __future__ import annotations

import math
from typing import Callable, Dict, Iterable, Optional, Sequence, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from model.flow import VelocityField
from model.operator import PsiLayer


# 光度变换保持 token 网格不变，便于第一版 token-level 对齐；几何变换留待后续。
TRANSFORM_NAMES: Tuple[str, ...] = (
    "identity",
    "brighten",
    "darken",
    "contrast_up",
    "contrast_down",
    "warmer",
    "cooler",
    "noise",
)

TRANSFORM_TEMPLATES: Dict[str, str] = {
    "identity": "keep the image unchanged",
    "brighten": "make the image brighter",
    "darken": "make the image darker",
    "contrast_up": "increase the image contrast",
    "contrast_down": "decrease the image contrast",
    "warmer": "make the image warmer",
    "cooler": "make the image cooler",
    "noise": "add noise to the image",
}


def apply_photometric_transform(img: torch.Tensor, cmd_ids: torch.Tensor) -> torch.Tensor:
    """对 [B,C,H,W] 图像逐样本施加离散光度变换；保持形状与 token 网格。"""
    if img.ndim != 4:
        raise ValueError(f"img 需为 [B,C,H,W]，收到 {tuple(img.shape)}")
    out = []
    for i in range(img.shape[0]):
        x = img[i : i + 1]
        cmd = TRANSFORM_NAMES[int(cmd_ids[i].item()) % len(TRANSFORM_NAMES)]
        if cmd == "identity":
            y = x
        elif cmd == "brighten":
            y = x * 1.5
        elif cmd == "darken":
            y = x * 0.5
        elif cmd == "contrast_up":
            mean = x.mean(dim=(1, 2, 3), keepdim=True)
            y = (x - mean) * 1.5 + mean
        elif cmd == "contrast_down":
            mean = x.mean(dim=(1, 2, 3), keepdim=True)
            y = (x - mean) * 0.5 + mean
        elif cmd == "warmer":
            gain = torch.ones(x.shape[1], dtype=x.dtype, device=x.device)
            if x.shape[1] >= 3:
                gain[0], gain[1], gain[2] = 1.4, 1.0, 0.6
            y = x * gain.view(1, -1, 1, 1)
        elif cmd == "cooler":
            gain = torch.ones(x.shape[1], dtype=x.dtype, device=x.device)
            if x.shape[1] >= 3:
                gain[0], gain[1], gain[2] = 0.6, 1.0, 1.4
            y = x * gain.view(1, -1, 1, 1)
        elif cmd == "noise":
            y = x + 0.25 * torch.randn_like(x)
        else:
            raise ValueError(f"未知变换 {cmd}")
        out.append(y)
    return torch.cat(out, dim=0)


def encode_instruction_ids(
    tokenizer,
    cmd_ids: torch.Tensor,
    length: int,
    device: torch.device,
) -> torch.Tensor:
    """把离散命令 id 映射成模板指令 token id；仅使用 tokenizer 的 encode 接口。"""
    rows = []
    for i in range(int(cmd_ids.numel())):
        cmd = TRANSFORM_NAMES[int(cmd_ids[i].item()) % len(TRANSFORM_NAMES)]
        text = TRANSFORM_TEMPLATES[cmd]
        ids = tokenizer.encode(text, int(length))
        ids = list(ids)[: int(length)]
        if len(ids) < int(length):
            ids = ids + [int(tokenizer.pad_id)] * (int(length) - len(ids))
        rows.append(ids)
    return torch.tensor(rows, dtype=torch.long, device=device)


def _masked_mse(pred: torch.Tensor, target: torch.Tensor, valid: Optional[torch.Tensor] = None) -> torch.Tensor:
    err = (pred - target).pow(2)
    if valid is None:
        return err.mean()
    mask = valid.to(device=err.device, dtype=err.dtype)
    if mask.ndim == err.ndim - 1:
        mask = mask.unsqueeze(-1)
    mask = mask.expand_as(err)
    denom = mask.sum().clamp_min(1.0)
    return (err * mask).sum() / denom


def _masked_cos(pred: torch.Tensor, target: torch.Tensor, valid: Optional[torch.Tensor] = None) -> torch.Tensor:
    cos = F.cosine_similarity(pred.float(), target.float(), dim=-1)
    if valid is None:
        return cos.mean()
    mask = valid.to(device=cos.device, dtype=cos.dtype)
    return (cos * mask).sum() / mask.sum().clamp_min(1.0)


def _masked_mean(x: torch.Tensor, valid: Optional[torch.Tensor] = None) -> torch.Tensor:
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


class ZTransformModule(nn.Module):
    """条件 PSCO + 区域头 + 条件 Flow 速度场（仅 Z 空间，不包含 encoder/decoder）。"""

    def __init__(self, cfg):
        super().__init__()
        self.cfg = cfg
        self.dim = int(cfg.dim)
        self.min_width = float(getattr(cfg, "z_transform_region_min_width", 0.05))

        self.cond_norm = nn.LayerNorm(self.dim)
        self.cond_proj = nn.Linear(self.dim, self.dim)

        self.psi = PsiLayer(
            self.dim,
            transient_steps=int(getattr(cfg, "psi_transient_steps", 2)),
            scan_steps=int(getattr(cfg, "psi_scan_steps", 16)),
            delta=float(getattr(cfg, "psi_delta", 0.05)),
            gamma=float(getattr(cfg, "psi_gamma", 0.10)),
            residual=str(getattr(cfg, "psi_residual", "none")),
            scan_backend=str(getattr(cfg, "psi_scan_backend", "auto")),
        )
        # 零初始化条件移位：step 0 与无条件 PsiLayer 行为一致，再学习条件。
        self.psi_cond = nn.Linear(self.dim, self.dim)
        nn.init.zeros_(self.psi_cond.weight)
        nn.init.zeros_(self.psi_cond.bias)

        # 逐维区间 [center-width, center+width]；width=softplus(raw)+min_width。
        self.region_head = nn.Linear(self.dim, 2 * self.dim)

        flow_heads = int(getattr(cfg, "flow_heads", getattr(cfg, "heads", 4)))
        if self.dim % flow_heads != 0:
            flow_heads = 1
        self.flow = VelocityField(
            self.dim,
            depth=int(getattr(cfg, "flow_depth", 2)),
            heads=flow_heads,
            mlp_ratio=float(getattr(cfg, "mlp_ratio", 4.0)),
            use_adaln=bool(getattr(cfg, "flow_adaln", False)),
            grad_checkpoint=False,
            score_enabled=False,
            cond_heads=getattr(cfg, "flow_cond_heads", None),
            loop_depth=1,
        )

    def encode_cond(self, c_tokens: torch.Tensor, c_valid: Optional[torch.Tensor] = None) -> torch.Tensor:
        if c_valid is None:
            pooled = c_tokens.mean(dim=1)
        else:
            mask = c_valid.to(device=c_tokens.device, dtype=c_tokens.dtype).unsqueeze(-1)
            pooled = (c_tokens * mask).sum(dim=1) / mask.sum(dim=1).clamp_min(1.0)
        return self.cond_proj(self.cond_norm(pooled))

    def region_params(self, cond_global: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        params = self.region_head(cond_global)
        center, raw_width = params.chunk(2, dim=-1)
        width = F.softplus(raw_width) + self.min_width
        return center, width

    @staticmethod
    def project(z: torch.Tensor, center: torch.Tensor, width: torch.Tensor) -> torch.Tensor:
        low = (center - width).unsqueeze(1)
        high = (center + width).unsqueeze(1)
        return torch.minimum(torch.maximum(z, low), high)

    @staticmethod
    def region_energy(
        z: torch.Tensor,
        center: torch.Tensor,
        width: torch.Tensor,
        valid: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        low = (center - width).unsqueeze(1)
        high = (center + width).unsqueeze(1)
        # 区间外距离：z<low 取 low-z，z>high 取 z-high，区间内为 0。
        # 旧实现写成 (z-low).clamp_min(0)+(high-z).clamp_min(0)，区间内反而为
        # high-low=2w，且对 width 的梯度为正，直接把 width 压到 min_width。
        excess = (low - z).clamp_min(0.0) + (z - high).clamp_min(0.0)
        # 逐维均值而非求和，避免 d=256 时区域项比端点项大两个数量级。
        per_token = excess.pow(2).mean(dim=-1)
        return _masked_mean(per_token, valid)

    def psi_forward(
        self,
        z: torch.Tensor,
        valid: Optional[torch.Tensor],
        cond_global: torch.Tensor,
    ) -> torch.Tensor:
        shift = self.psi_cond(cond_global).unsqueeze(1)
        return self.psi(z + shift, valid=valid)


def transform_flow_loss(
    module: ZTransformModule,
    z1: torch.Tensor,
    z2: torch.Tensor,
    valid1: Optional[torch.Tensor],
    valid2: Optional[torch.Tensor],
    c_tokens: torch.Tensor,
    c_valid: Optional[torch.Tensor],
) -> torch.Tensor:
    """从 Z1 出发、以 (c,Z1) 为条件的直线流匹配速度 MSE。"""
    b = z1.shape[0]
    t = torch.rand(b, device=z1.device, dtype=z1.dtype)
    z_t = (1.0 - t)[:, None, None] * z1 + t[:, None, None] * z2
    target_v = z2 - z1
    c_all = torch.cat([c_tokens, z1], dim=1)
    if c_valid is None and valid1 is None:
        valid_all = None
    else:
        if c_valid is None:
            c_valid = torch.ones(c_tokens.shape[:2], dtype=torch.bool, device=c_tokens.device)
        if valid1 is None:
            valid1 = torch.ones(z1.shape[:2], dtype=torch.bool, device=z1.device)
        valid_all = torch.cat([c_valid, valid1], dim=1)
    v_pred = module.flow(z_t, t, c=c_all, source_valid=valid_all, target_valid=valid2)
    return _masked_mse(v_pred, target_v, valid2)


@torch.no_grad()
def flow_sample(
    module: ZTransformModule,
    z1: torch.Tensor,
    valid1: Optional[torch.Tensor],
    c_tokens: torch.Tensor,
    c_valid: Optional[torch.Tensor],
    steps: int = 8,
) -> torch.Tensor:
    """从 Z1 用显式 Euler 积分条件速度场；c_all=(c,Z1) 固定。"""
    z = z1.clone()
    c_all = torch.cat([c_tokens, z1], dim=1)
    if c_valid is None:
        c_valid = torch.ones(c_tokens.shape[:2], dtype=torch.bool, device=c_tokens.device)
    if valid1 is None:
        valid1 = torch.ones(z1.shape[:2], dtype=torch.bool, device=z1.device)
    valid_all = torch.cat([c_valid, valid1], dim=1)
    n = max(int(steps), 1)
    for i in range(n):
        t = torch.full((z1.shape[0],), i / n, device=z1.device, dtype=z1.dtype)
        v = module.flow(z, t, c=c_all, source_valid=valid_all, target_valid=valid1)
        z = z + v / n
    return z


def z_transform_losses(
    module: ZTransformModule,
    z1: torch.Tensor,
    z2: torch.Tensor,
    valid1: Optional[torch.Tensor],
    valid2: Optional[torch.Tensor],
    c_tokens: torch.Tensor,
    c_valid: Optional[torch.Tensor],
    weights: Optional[Dict[str, float]] = None,
) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
    w = {
        "psi": 1.0,
        "region": 1.0,
        "stop": 0.25,
        "flow": 1.0,
        "width": 0.01,
    }
    if weights:
        w.update({k: float(v) for k, v in weights.items()})

    zero = torch.zeros((), device=z1.device, dtype=z1.dtype)
    total = zero
    parts: Dict[str, torch.Tensor] = {}

    if w["psi"] or w["region"] or w["stop"] or w["width"]:
        cond = module.encode_cond(c_tokens, c_valid)
        center, width = module.region_params(cond)
        z_psi = module.project(module.psi_forward(z1, valid1, cond), center, width)
        psi_endpoint = _masked_mse(z_psi, z2, valid2)
        region_energy = module.region_energy(z2, center, width, valid2)
        z2_stop = module.project(module.psi_forward(z2, valid2, cond), center, width)
        psi_stop = _masked_mse(z2_stop, z2, valid2)
        width_mean = width.mean()
        total = total + (
            w["psi"] * psi_endpoint
            + w["region"] * region_energy
            + w["stop"] * psi_stop
            + w["width"] * width_mean
        )
        parts.update({
            "psi_endpoint": psi_endpoint.detach(),
            "region_energy": region_energy.detach(),
            "psi_stop": psi_stop.detach(),
            "region_width": width_mean.detach(),
        })
    else:
        parts.update({
            "psi_endpoint": zero,
            "region_energy": zero,
            "psi_stop": zero,
            "region_width": zero,
        })

    if w["flow"]:
        flow_loss = transform_flow_loss(module, z1, z2, valid1, valid2, c_tokens, c_valid)
        total = total + w["flow"] * flow_loss
        parts["flow"] = flow_loss.detach()
    else:
        parts["flow"] = zero
    return total, parts


def train_z_transform_stage(
    model,
    module: ZTransformModule,
    batch_fn: Callable[[], Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]],
    device: torch.device,
    *,
    steps: int = 300,
    lr: float = 1e-3,
    grad_accum: int = 4,
    pad_id: int = 0,
    weights: Optional[Dict[str, float]] = None,
    log_every: int = 20,
    seed: int = 42,
) -> list:
    """冻结 base model，只训练 module；batch_fn 返回 (img1,img2,instr_ids,alt_instr_ids)。"""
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
            img1, img2, instr_ids, _alt = batch_fn()
            with torch.no_grad():
                z1, v1 = _image_encoder(model)(img1)
                z2, v2 = _image_encoder(model)(img2)
                c_tokens, c_valid = _text_encoder(model)(instr_ids, pad_id=pad_id)
            total, parts = z_transform_losses(
                module, z1, z2, v1, v2, c_tokens, c_valid, weights=weights)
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
                f"[z_transform] step={step} loss={row['loss']:.4f} "
                f"psi={row['psi_endpoint']:.4f} flow={row['flow']:.4f} "
                f"region={row['region_energy']:.4f} width={row['region_width']:.4f}",
                flush=True,
            )
    return history


@torch.no_grad()
def evaluate_z_transform(
    model,
    module: ZTransformModule,
    batch_fn: Callable[[], Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]],
    device: torch.device,
    *,
    pad_id: int = 0,
    num_batches: int = 16,
    flow_steps: int = 8,
) -> Dict[str, float]:
    """冻结 Z 上的端点、区域、条件交换与反塌缩指标。"""
    module.to(device)
    module.eval()
    sums: Dict[str, float] = {}
    counts: Dict[str, float] = {}

    def add(key: str, value: torch.Tensor, valid: Optional[torch.Tensor] = None):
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
        img1, img2, instr_ids, alt_instr_ids = batch_fn()
        z1, v1 = _image_encoder(model)(img1)
        z2, v2 = _image_encoder(model)(img2)
        c_tokens, c_valid = _text_encoder(model)(instr_ids, pad_id=pad_id)
        alt_tokens, alt_valid = _text_encoder(model)(alt_instr_ids, pad_id=pad_id)

        cond = module.encode_cond(c_tokens, c_valid)
        alt_cond = module.encode_cond(alt_tokens, alt_valid)
        center, width = module.region_params(cond)

        z_psi = module.project(module.psi_forward(z1, v1, cond), center, width)
        z_psi_alt = module.project(module.psi_forward(z1, v1, alt_cond), center, width)
        z_flow = flow_sample(module, z1, v1, c_tokens, c_valid, steps=flow_steps)
        z_flow_alt = flow_sample(module, z1, v1, alt_tokens, alt_valid, steps=flow_steps)

        vw = v2.to(dtype=z1.dtype) if v2 is not None else None
        add("endpoint_mse_identity", _masked_mse(z1, z2, vw))
        add("endpoint_mse_psi", _masked_mse(z_psi, z2, vw))
        add("endpoint_mse_psi_alt", _masked_mse(z_psi_alt, z2, vw))
        add("endpoint_cos_psi", _masked_cos(z_psi, z2, vw))
        add("endpoint_cos_identity", _masked_cos(z1, z2, vw))
        add("endpoint_mse_flow", _masked_mse(z_flow, z2, vw))
        add("endpoint_mse_flow_alt", _masked_mse(z_flow_alt, z2, vw))
        add("endpoint_cos_flow", _masked_cos(z_flow, z2, vw))
        add("region_energy_target", module.region_energy(z2, center, width, vw))
        add("region_energy_psi", module.region_energy(z_psi, center, width, vw))
        add("region_energy_flow", module.region_energy(z_flow, center, width, vw))

        # 区域成员率：所有维度均落在 [low, high] 内。
        low = (center - width).unsqueeze(1)
        high = (center + width).unsqueeze(1)
        in_region = ((z2 >= low) & (z2 <= high)).all(dim=-1).to(dtype=z1.dtype)
        add("region_member_target", in_region, vw)

        add("cond_swap_psi_mse_delta", _masked_mse(z_psi_alt, z2, vw) - _masked_mse(z_psi, z2, vw))
        add("cond_swap_flow_mse_delta", _masked_mse(z_flow_alt, z2, vw) - _masked_mse(z_flow, z2, vw))
        add("cond_swap_psi_output_l1", (z_psi_alt - z_psi).abs().mean())
        add("cond_swap_flow_output_l1", (z_flow_alt - z_flow).abs().mean())
        add("psi_output_token_var", z_psi.var(dim=1).mean())
        add("target_token_var", z2.var(dim=1).mean())
        add("flow_output_token_var", z_flow.var(dim=1).mean())

    return {k: sums[k] / max(counts.get(k, 1.0), 1e-12) for k in sums}
