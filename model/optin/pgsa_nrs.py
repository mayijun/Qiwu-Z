"""PGSA-NRS（DEV §2.2.307/§2.2.308/§2.2.309）：opt-in 可预测性门控对齐与噪声参考软收缩。

默认关闭：`cfg.pgsa_nrs_enabled=False` 时不创建本模块、不导入本文件、不改变旧路径。
开启后仅增加 EMA 统计 buffer（无新参数、无量化瓶颈），按当前 batch（含 B=1）
更新：

- 共享可预测性 `g_ema`：EMA 的 image/text anchor 二阶矩 + Kish 有效样本量
  `n_eff=w²/w2`；岭惩罚 `λ=γ·tr(C_ii)/n_eff`（γ=pgsa_nrs_gamma，默认 2），
  计算岭自由度 `df=Σ σ_j/(σ_j+λ)` 与自由度校正
  `R²_adj=max(0,1-(1-R²_in)(n_eff-1)/(n_eff-df-1))`，门控取 `clip(R²_adj/c,0,1)`；
  `n_eff-df-1<=0` 或非有限时 fail-closed 为 0；stop-grad；
- 语义子空间 `semantic_basis`：anchor 协方差 top-r 特征向量；
- 噪声参考 `noise_basis`：token residual 协方差 top-k 特征向量，并对
  `semantic_basis` 去语义投影 + SVD 正交化（数值上逼近 `TQ=0`）。

损失：
- gated alignment：`w_sh * (1 - cos(anchor_i, anchor_t))`，`w_sh=η_rel·clip(g_ema/c,0,1)`；
- noise shrink：`noise_weight * (2λ_eff - λ_eff²) * mean‖T r‖²/(‖r‖²+eps)`，
  `λ_eff=η_rel·λ`，其中 `T` 为去语义噪声参考投影；归一化份额 ∈[0,1]，
  故收缩项 ≤ noise_weight；相对退火起点由 `set_anneal_start(start_step)` 设置。

本文件只做 DEV opt-in 实现；不声称估计一致性、优化收敛或语义收益。
"""

from __future__ import annotations

import math

import torch
import torch.nn as nn

from .geometry import (
    GateBundle,
    OnlineStats,
    apply_metric,
    is_identity_metric,
    is_spd_metric,
    metric_cosine,
    metric_gram_schmidt,
    metric_orthogonalize,
    metric_quad,
    metric_soft_shrink,
)


def pgsa_gate(g, c=1.0):
    """截断可预测性门 `clip(g/c, 0, 1)`；g 可为 tensor 或 float。"""
    c = float(c)
    if not math.isfinite(c) or c <= 0.0:
        raise ValueError("pgsa gate c 必须为正有限数")
    if torch.is_tensor(g):
        return torch.clamp(g / c, 0.0, 1.0)
    return max(0.0, min(1.0, float(g) / c))


def pgsa_annealed_gate(eta, g, c=1.0):
    """退火门 `η * gate(g)`；eta 应为 [0,1] 标量。"""
    return float(eta) * pgsa_gate(g, c)


def pgsa_relative_anneal(start_step, step, anneal_steps):
    """相对起点退火 `clip((step-start_step)/anneal_steps,0,1)`（§2.2.309）。

    `anneal_steps<=0` 时直接返回 1；`step` 为绝对步，`start_step` 为本轮
    resume/训练起点（optimizer step 或 microbatch 计数需与 anneal_steps 同单位）。
    """
    t = float(anneal_steps)
    if t <= 0.0:
        return 1.0
    return max(0.0, min(1.0, (float(step) - float(start_step)) / t))


def pgsa_soft_shrink(x, basis, lam, metric=None):
    """沿正交基 `basis [d,k]` 的软收缩；单位阵退化为 `x - λ x basis basis^T`。"""
    if basis is None or basis.numel() == 0:
        return x
    if is_identity_metric(metric, x.shape[-1]):
        proj = (x @ basis) @ basis.t()
        return x - float(lam) * proj
    return metric_soft_shrink(x, basis, lam, metric=metric)


def pgsa_noise_energy(residual_rows, basis, metric=None):
    """有效 residual 行在噪声基上的平均平方能量 `mean‖T r‖²`。"""
    if residual_rows is None or residual_rows.numel() == 0:
        return None
    if basis is None or basis.numel() == 0:
        return residual_rows.sum() * 0.0
    if is_identity_metric(metric, residual_rows.shape[-1]):
        proj = residual_rows @ basis
        return proj.pow(2).sum(dim=-1).mean()
    # 基在 G-度量下正交归一：系数 = B^T G r，能量 = Σ 系数²。
    coeff = apply_metric(residual_rows, metric) @ basis
    return coeff.pow(2).sum(dim=-1).mean()


def pgsa_noise_share(residual_rows, basis, eps=1e-8, metric=None):
    """归一化噪声份额 `mean ‖T r‖²/(‖r‖²+eps)`，∈[0,1]（正交基下）。"""
    if residual_rows is None or residual_rows.numel() == 0:
        return None
    if basis is None or basis.numel() == 0:
        return residual_rows.sum() * 0.0
    if is_identity_metric(metric, residual_rows.shape[-1]):
        proj = residual_rows @ basis
        num = proj.pow(2).sum(dim=-1)
        den = residual_rows.pow(2).sum(dim=-1) + float(eps)
        return (num / den.clamp_min(float(eps))).mean()
    coeff = apply_metric(residual_rows, metric) @ basis
    num = coeff.pow(2).sum(dim=-1)
    den = metric_quad(residual_rows, metric) + float(eps)
    return (num / den.clamp_min(float(eps))).mean()


def pgsa_coupling_proxy(residual_rows, sem_basis, noise_basis, metric=None, eps=1e-8):
    """语义基与噪声基上的 residual 归一化交叉协方差能量（∈[0,1] 数值界）。

    它作为 O'Neill 曲率修正项 `3‖A‖²` 的可观测代理/诊断（不是严格曲率）：
    在 G-正交的语义基 Q 与噪声基 T 坐标中，计算 `E[c_Q c_T^T]` 的 Frobenius
    平方能量并除以两侧能量乘积。基缺失、形状不匹配或空 residual 返回 None。
    """
    if residual_rows is None or residual_rows.numel() == 0:
        return None
    if sem_basis is None or noise_basis is None:
        return None
    if sem_basis.numel() == 0 or noise_basis.numel() == 0:
        return None
    d = int(residual_rows.shape[-1])
    if tuple(sem_basis.shape[:1]) != (d,) or tuple(noise_basis.shape[:1]) != (d,):
        return None
    if is_identity_metric(metric, d):
        cq = residual_rows @ sem_basis
        ct = residual_rows @ noise_basis
    else:
        gr = apply_metric(residual_rows, metric)
        cq = gr @ sem_basis
        ct = gr @ noise_basis
    n = float(residual_rows.shape[0])
    if n <= 0.0:
        return None
    cross = (cq.t() @ ct) / n
    eq = cq.pow(2).sum(dim=-1).mean()
    et = ct.pow(2).sum(dim=-1).mean()
    val = cross.pow(2).sum() / (eq * et + float(eps))
    return val.clamp(0.0, 1.0)


def pgsa_basis_cov_trace(residual_rows, basis, metric=None, eps=1e-8):
    """residual 在 basis 坐标下（去均值后）协方差矩阵的迹（诊断用，非损失）。

    对单位度量：``coeff = residual_rows @ basis``；对 SPD 度量：``G-正交``
    系数 ``coeff = (G·rows) @ basis``。返回 ``mean_i sum_j (coeff_ij - mean_i)^2``，
    即投影协方差 trace；空输入/形状不匹配返回 None。
    """
    if residual_rows is None or residual_rows.numel() == 0:
        return None
    if basis is None or basis.numel() == 0:
        return residual_rows.sum() * 0.0
    d = int(residual_rows.shape[-1])
    if tuple(basis.shape[:1]) != (d,):
        return None
    if is_identity_metric(metric, d):
        coeff = residual_rows @ basis
    else:
        coeff = apply_metric(residual_rows, metric) @ basis
    if coeff.shape[0] > 1:
        coeff = coeff - coeff.mean(dim=0, keepdim=True)
    return coeff.pow(2).sum(dim=-1).mean()


def pgsa_residual_energy_trace(residual_rows, metric=None):
    """residual 行在有效度量下的总能量 trace 均值（诊断用）。"""
    if residual_rows is None or residual_rows.numel() == 0:
        return None
    d = int(residual_rows.shape[-1])
    if is_identity_metric(metric, d):
        return residual_rows.pow(2).sum(dim=-1).mean()
    return metric_quad(residual_rows, metric).mean()


def pgsa_fiber_share_penalties(share, target_weight=0.0, target_share=0.05,
                               noncollapse_weight=0.0, floor_share=0.02):
    """Fiber 保持正则：目标 noise-share 匹配 + 非塌缩下界惩罚。

    返回 `(target_term, noncollapse_term)`。两者权重默认 0 时恒为零，旧
    shrink 路径逐项不变；权重>0 时分别对应
    `w_target*(share-target_share)^2` 与
    `w_floor*max(0, floor_share-share)^2`。
    """
    target = float(target_weight) * (share - float(target_share)) ** 2
    gap = (float(floor_share) - share).clamp_min(0.0)
    noncollapse = float(noncollapse_weight) * gap.pow(2)
    return target, noncollapse


def _sample_residual_energy(tokens, valid, eps=1e-8):
    """逐样本有效 token 去均值残差的平均平方能量 `[B]`（detached float）。"""
    if tokens is None or valid is None:
        return None
    x = tokens.detach().float()
    m = valid.to(device=x.device, dtype=torch.bool)
    if x.ndim != 3 or tuple(m.shape) != tuple(x.shape[:2]):
        return None
    vf = m.unsqueeze(-1).to(dtype=x.dtype)
    denom = vf.sum(dim=1).clamp_min(1.0)  # [B,1]
    mean = (x * vf).sum(dim=1) / denom    # [B,d]
    centered = (x - mean.unsqueeze(1)) * vf
    row_e = centered.pow(2).sum(dim=-1)   # [B,L]
    cnt = m.to(dtype=x.dtype).sum(dim=1).clamp_min(1.0)
    return (row_e * m.to(dtype=x.dtype)).sum(dim=1) / cnt


class PGSAEndogenousMetric(nn.Module):
    """定义 E0 的内生有效分辨率/精度算子头（opt-in，默认不创建）。

    对角低秩（对角 + 轻量 MLP）参数化，输入为 detached 当前语义 anchor 与
    PGSA-NRS 在线反馈（g_ema、noise_share、eta、逐样本 residual 能量），输出
    严格对角 SPD 度量 `G_theta [B,d,d]`：

    - `u_j = clamp(logits_j, -c, c)`，`c = 0.5*log(cond_max)`；
    - `G_jj = exp(u_j) / mean(exp(u))`，故 `tr(G)=d`、`cond(G)≤cond_max`；
    - 非有限/非法样本 fail-closed 回退单位阵行 `I`；
    - 输出层权重零初始化，bias 仅加极小非均匀 ramp，避免 `is_identity_metric`
      把可学习头误判为单位阵而切断梯度；初始 G≈I。
    """

    def __init__(self, dim, *, hidden=32, cond_max=100.0,
                 stopgrad_inputs=True, eps=1e-8):
        super().__init__()
        d = int(dim)
        if d <= 0:
            raise ValueError("PGSAEndogenousMetric dim 必须为正")
        if int(hidden) < 1:
            raise ValueError("PGSAEndogenousMetric hidden 必须 >=1")
        if not math.isfinite(float(cond_max)) or float(cond_max) <= 1.0:
            raise ValueError("PGSAEndogenousMetric cond_max 必须为有限且 >1")
        self.dim = d
        self.hidden = int(hidden)
        self.cond_max = float(cond_max)
        self.stopgrad_inputs = bool(stopgrad_inputs)
        self.eps = float(eps)
        self.max_logit = 0.5 * math.log(self.cond_max)
        self.in_proj = nn.Linear(d, self.hidden)
        self.fb_proj = nn.Linear(4, self.hidden)
        self.out_proj = nn.Linear(self.hidden, d)
        nn.init.zeros_(self.out_proj.weight)
        nn.init.zeros_(self.out_proj.bias)
        if d > 1:
            ramp = torch.linspace(-1e-3, 1e-3, d)
            with torch.no_grad():
                self.out_proj.bias.copy_(ramp)

    def forward(self, img_anchor, txt_anchor, *, g_ema=0.0, noise_share=0.0,
                eta=1.0, img_tokens=None, valid_i=None,
                txt_tokens=None, valid_t=None):
        if not torch.is_tensor(img_anchor) or not torch.is_tensor(txt_anchor):
            raise ValueError("PGSAEndogenousMetric 需要 tensor anchors")
        ia = img_anchor.float()
        ta = txt_anchor.float()
        if ia.ndim != 2 or ta.ndim != 2 or ia.shape != ta.shape:
            raise ValueError(
                f"PGSAEndogenousMetric anchors 形状必须一致且 [B,d]，收到 "
                f"{tuple(ia.shape)} / {tuple(ta.shape)}")
        if int(ia.shape[-1]) != self.dim:
            raise ValueError(
                f"PGSAEndogenousMetric dim 不匹配：{ia.shape[-1]} vs {self.dim}")
        batch = int(ia.shape[0])
        device = ia.device
        if self.stopgrad_inputs:
            ia = ia.detach()
            ta = ta.detach()
        finite_rows = torch.isfinite(ia).all(dim=-1) & torch.isfinite(ta).all(dim=-1)
        ia = torch.nan_to_num(ia, nan=0.0, posinf=0.0, neginf=0.0)
        ta = torch.nan_to_num(ta, nan=0.0, posinf=0.0, neginf=0.0)
        w_dtype = self.in_proj.weight.dtype
        h = self.in_proj(ia.to(dtype=w_dtype)) + self.in_proj(ta.to(dtype=w_dtype))

        def _scalar(v):
            if torch.is_tensor(v):
                v = v.detach().float().reshape(-1)[0] if v.numel() else 0.0
            try:
                val = float(v)
            except (TypeError, ValueError):
                val = 0.0
            return val if math.isfinite(val) else 0.0

        g_val = _scalar(g_ema)
        n_val = _scalar(noise_share)
        e_val = _scalar(eta)
        ei = _sample_residual_energy(img_tokens, valid_i)
        et = _sample_residual_energy(txt_tokens, valid_t)
        if ei is not None and et is not None:
            er = 0.5 * (ei + et)
        elif ei is not None:
            er = ei
        elif et is not None:
            er = et
        else:
            er = torch.zeros(batch, device=device, dtype=torch.float32)
        er = torch.log1p(er.clamp_min(0.0)).to(device=device, dtype=w_dtype)
        fb = torch.stack([
            torch.full((batch,), g_val, device=device, dtype=w_dtype),
            torch.full((batch,), n_val, device=device, dtype=w_dtype),
            torch.full((batch,), e_val, device=device, dtype=w_dtype),
            er,
        ], dim=-1)
        h = h + self.fb_proj(fb)
        # bugfix（E053 观察到 bf16 下 exp(±1e-3) 舍入为单位阵，叠加 metric shortcut
        # 切断 G_theta 梯度）：out_proj/exp/归一化在 float32 且关闭 autocast 计算，
        # 并返回 float32 metric；下游 geometry 统一 dtype 传播与可微路径。
        with torch.autocast(device_type=device.type, enabled=False):
            logits = torch.matmul(
                h.float(), self.out_proj.weight.float().t()
            ) + self.out_proj.bias.float()
            logits = torch.nan_to_num(
                logits, nan=0.0, posinf=self.max_logit, neginf=-self.max_logit)
            logits = logits.clamp(-self.max_logit, self.max_logit)
            e = torch.exp(logits)
            mean = e.mean(dim=-1, keepdim=True).clamp_min(self.eps)
            diag = e / mean
            diag_ok = torch.isfinite(diag).all(dim=-1, keepdim=True) & (
                diag > 0.0).all(dim=-1, keepdim=True)
            diag = torch.where(diag_ok, diag, torch.ones_like(diag))
            diag = torch.where(
                finite_rows.unsqueeze(-1), diag, torch.ones_like(diag))
            metric = torch.diag_embed(diag)
        return metric.to(device=device, dtype=torch.float32)


def pgsa_gated_alignment(img_anchor, txt_anchor, gate, metric=None):
    """门控 anchor 余弦对齐损失；`gate` 可为标量/tensor。"""
    if img_anchor is None or txt_anchor is None:
        raise ValueError("pgsa_gated_alignment 需要 image/text anchor")
    ia = img_anchor.float()
    ta = txt_anchor.float()
    if ia.shape != ta.shape or ia.ndim != 2:
        raise ValueError(
            f"anchor 形状必须一致且为 [B,d]，收到 {tuple(ia.shape)} / {tuple(ta.shape)}")
    cos = metric_cosine(ia, ta, metric=metric, eps=1e-12)
    return gate * (1.0 - cos).mean()


def _masked_residual_rows(tokens, valid):
    if tokens is None or valid is None:
        return None
    x = tokens.detach().float()
    m = valid.to(device=x.device, dtype=torch.bool)
    if x.ndim != 3 or tuple(m.shape) != tuple(x.shape[:2]):
        return None
    vf = m.unsqueeze(-1).to(dtype=x.dtype)
    denom = vf.sum(dim=1, keepdim=True).clamp_min(1.0)
    mean = (x * vf).sum(dim=1, keepdim=True) / denom
    rows = (x - mean)[m]
    return rows if rows.numel() else None


def _valid_anchor_rows(img_anchor, txt_anchor):
    ia = img_anchor.detach().float()
    ta = txt_anchor.detach().float()
    if ia.ndim != 2 or ta.ndim != 2 or ia.shape != ta.shape:
        raise ValueError(
            f"anchor 形状必须一致且为 [B,d]，收到 {tuple(ia.shape)} / {tuple(ta.shape)}")
    mask = torch.isfinite(ia).all(dim=1) & torch.isfinite(ta).all(dim=1)
    if not bool(mask.any()):
        return None, None
    return ia[mask], ta[mask]


def _masked_centered_tokens(tokens, valid):
    """按样本有效 token 均值中心化，返回 [B,L,D]（无效位置置零）。"""
    if tokens is None or valid is None:
        return None
    x = tokens.detach().float()
    m = valid.to(device=x.device, dtype=torch.bool)
    if x.ndim != 3 or tuple(m.shape) != tuple(x.shape[:2]):
        return None
    vf = m.unsqueeze(-1).to(dtype=x.dtype)
    denom = vf.sum(dim=1, keepdim=True).clamp_min(1.0)
    mean = (x * vf).sum(dim=1, keepdim=True) / denom
    centered = (x - mean) * vf
    return centered


def pgsa_token_scores(tokens, valid, state, metric=None, eps=1e-8):
    """从当前 token 残差与语义/噪声基导出 token 级三路代理分数。

    返回 dict：``shared``/``private``/``free`` 均为 [B,L,1]（detached）。
    这是基能量分解的代理：``shared=语义基能量占比``、``free=噪声基能量占比``、
    ``private=剩余占比``；不是独立训练的私有可预测性估计。基无效时返回全 0。
    """
    x = _masked_centered_tokens(tokens, valid)
    if x is None:
        return None
    b, l, d = x.shape
    zero = x.new_zeros((b, l, 1))
    if not bool(state.basis_valid.item()):
        return {"shared": zero, "private": zero, "free": zero}
    sem = state.semantic_basis.to(device=x.device, dtype=x.dtype)
    noi = state.noise_basis.to(device=x.device, dtype=x.dtype)
    total = metric_quad(x, metric)
    if is_identity_metric(metric, d):
        sem_e = (x @ sem).pow(2).sum(dim=-1)
        noi_e = (x @ noi).pow(2).sum(dim=-1)
    else:
        gx = apply_metric(x, metric)
        sem_e = (gx @ sem).pow(2).sum(dim=-1)
        noi_e = (gx @ noi).pow(2).sum(dim=-1)
    denom = total + float(eps)
    shared = (sem_e / denom).clamp(0.0, 1.0)
    free = (noi_e / denom).clamp(0.0, 1.0)
    private = (1.0 - shared - free).clamp(0.0, 1.0)
    m = valid.to(device=x.device, dtype=x.dtype).unsqueeze(-1)
    return {
        "shared": (shared.unsqueeze(-1) * m).detach(),
        "private": (private.unsqueeze(-1) * m).detach(),
        "free": (free.unsqueeze(-1) * m).detach(),
    }


class PGSANRSState(nn.Module):
    """EMA 可预测性/协方差统计与去语义噪声参考基（无参数，仅 buffer）。"""

    def __init__(self, dim, *, ema_decay=0.95, gamma=2.0,
                 gate_ema_beta=0.9, semantic_rank=16, noise_rank=8,
                 update_every=10, eps=1e-8,
                 metric_head_enabled=False, metric_head_hidden=32,
                 metric_head_cond_max=100.0,
                 metric_head_stopgrad_inputs=True,
                 fiber_calibrate_enabled=False,
                 fiber_calibrate_decay=0.95,
                 fiber_calibrate_min_share=0.02):
        super().__init__()
        d = int(dim)
        if d <= 0:
            raise ValueError("pgsa dim 必须为正")
        if not (0.0 < float(ema_decay) <= 1.0):
            raise ValueError("pgsa_nrs_ema_decay 必须在 (0,1]")
        if not math.isfinite(float(gamma)) or float(gamma) <= 0.0:
            raise ValueError("pgsa_nrs_gamma 必须为有限正数")
        if not (0.0 <= float(gate_ema_beta) < 1.0):
            raise ValueError("pgsa_nrs_gate_ema_beta 必须在 [0,1)")
        sr = int(semantic_rank)
        nr = int(noise_rank)
        if sr < 1 or sr > d or nr < 1 or nr > d:
            raise ValueError(
                f"pgsa semantic_rank/noise_rank 必须在 [1,{d}]，收到 {sr}/{nr}")
        if int(update_every) < 1:
            raise ValueError("pgsa_nrs_update_every 必须 >=1")
        cal_decay = float(fiber_calibrate_decay)
        cal_min = float(fiber_calibrate_min_share)
        if not math.isfinite(cal_decay) or not (0.0 < cal_decay <= 1.0):
            raise ValueError("fiber_calibrate_decay 必须在 (0,1]")
        if not math.isfinite(cal_min) or not (0.0 <= cal_min <= 1.0):
            raise ValueError("fiber_calibrate_min_share 必须在 [0,1]")
        if bool(fiber_calibrate_enabled) and cal_min <= 0.0:
            raise ValueError(
                "fiber_calibrate_enabled=True 需要 fiber_calibrate_min_share>0")
        self.dim = d
        self.ema_decay = float(ema_decay)
        self.gamma = float(gamma)
        self.gate_ema_beta = float(gate_ema_beta)
        self.semantic_rank = sr
        self.noise_rank = nr
        self.update_every = int(update_every)
        self.eps = float(eps)
        self.fiber_calibrate_enabled = bool(fiber_calibrate_enabled)
        self.fiber_calibrate_decay = cal_decay
        self.fiber_calibrate_min_share = cal_min
        self._calls = 0
        self.anneal_start_step = 0.0
        self.last_neff = 0.0
        self.last_df = 0.0
        self.last_r2_in = 0.0
        self.last_r2_adj = 0.0

        self.register_buffer("mu_i", torch.zeros(d, dtype=torch.float32))
        self.register_buffer("mu_t", torch.zeros(d, dtype=torch.float32))
        self.register_buffer("m_ii", torch.zeros(d, d, dtype=torch.float32))
        self.register_buffer("m_tt", torch.zeros(d, d, dtype=torch.float32))
        self.register_buffer("m_it", torch.zeros(d, d, dtype=torch.float32))
        self.register_buffer("w_anchor", torch.zeros((), dtype=torch.float32))
        self.register_buffer("w2_anchor", torch.zeros((), dtype=torch.float32))
        self.register_buffer("mu_res", torch.zeros(d, dtype=torch.float32))
        self.register_buffer("m_res", torch.zeros(d, d, dtype=torch.float32))
        self.register_buffer("w_res", torch.zeros((), dtype=torch.float32))
        self.register_buffer("g_ema", torch.zeros((), dtype=torch.float32))
        self.register_buffer("semantic_basis", torch.zeros(d, sr, dtype=torch.float32))
        self.register_buffer("noise_basis", torch.zeros(d, nr, dtype=torch.float32))
        self.register_buffer("basis_valid", torch.zeros((), dtype=torch.float32))
        self.register_buffer("updates", torch.zeros((), dtype=torch.long))
        # G_r=I 退化路径：metric_g 为空表示单位度量（None）；非空为 [d,d] SPD。
        self.register_buffer("metric_g", torch.zeros(0, dtype=torch.float32))
        self.register_buffer("noise_share_ema", torch.zeros((), dtype=torch.float32))
        # 可选 stop-grad fiber share 自标定参考（EMA，正下界锚定）：默认权重 0 不读取。
        self.register_buffer("fiber_share_ref", torch.zeros((), dtype=torch.float32))
        self.register_buffer(
            "fiber_share_ref_updates", torch.zeros((), dtype=torch.long))
        if self.fiber_calibrate_enabled:
            self.fiber_share_ref.fill_(cal_min)
        # 定义 E0 内生精度算子头：默认不建参数（旧 state_dict/旧路径逐位不变）。
        self.metric_head = None
        if bool(metric_head_enabled):
            self.metric_head = PGSAEndogenousMetric(
                d, hidden=int(metric_head_hidden),
                cond_max=float(metric_head_cond_max),
                stopgrad_inputs=bool(metric_head_stopgrad_inputs),
                eps=self.eps)

    @torch.no_grad()
    def observe(self, img_anchor, txt_anchor, img_tokens, valid_i,
                txt_tokens, valid_t):
        """用当前 batch（支持 B=1）更新 anchor/residual EMA 与门控统计。"""
        ia, ta = _valid_anchor_rows(img_anchor, txt_anchor)
        if ia is not None:
            n = int(ia.size(0))
            w_old = float(self.w_anchor.item())
            w_new = self.ema_decay * w_old + float(n)
            keep = self.ema_decay * w_old
            self.mu_i.copy_((keep * self.mu_i + ia.sum(dim=0)) / w_new)
            self.mu_t.copy_((keep * self.mu_t + ta.sum(dim=0)) / w_new)
            self.m_ii.copy_((keep * self.m_ii + ia.t() @ ia) / w_new)
            self.m_tt.copy_((keep * self.m_tt + ta.t() @ ta) / w_new)
            self.m_it.copy_((keep * self.m_it + ia.t() @ ta) / w_new)
            self.w_anchor.fill_(w_new)
            # 权重平方和递推：w2_{t+1}=β² w2_t + n（每样本单位权重 1）。
            w2_old = float(self.w2_anchor.item())
            self.w2_anchor.fill_(self.ema_decay * self.ema_decay * w2_old + float(n))

        ri = _masked_residual_rows(img_tokens, valid_i)
        rt = _masked_residual_rows(txt_tokens, valid_t)
        if ri is not None and rt is not None:
            rows = torch.cat([ri, rt], dim=0)
        else:
            rows = ri if ri is not None else rt
        if rows is not None and rows.numel():
            n = int(rows.size(0))
            w_old = float(self.w_res.item())
            w_new = self.ema_decay * w_old + float(n)
            keep = self.ema_decay * w_old
            self.mu_res.copy_((keep * self.mu_res + rows.sum(dim=0)) / w_new)
            self.m_res.copy_((keep * self.m_res + rows.t() @ rows) / w_new)
            self.w_res.fill_(w_new)

        self._update_gate()
        self._calls += 1
        if self._calls % self.update_every == 0 or not bool(self.basis_valid.item()):
            self._refresh_basis()
        self.updates.add_(1)

    def _anchor_covariances(self):
        cii = self.m_ii - torch.outer(self.mu_i, self.mu_i)
        ctt = self.m_tt - torch.outer(self.mu_t, self.mu_t)
        cit = self.m_it - torch.outer(self.mu_i, self.mu_t)
        cii = 0.5 * (cii + cii.t())
        ctt = 0.5 * (ctt + ctt.t())
        return cii, ctt, cit

    def set_anneal_start(self, start_step):
        """设置本轮训练的退火起点（绝对 step 口径）。"""
        self.anneal_start_step = float(start_step)

    @torch.no_grad()
    def set_metric(self, metric=None):
        """设置可选 G_r 度量；None 或显式单位阵统一退化为 G_r=I 路径。"""
        if metric is None:
            self.metric_g = self.metric_g.new_zeros(0)
            return
        m = torch.as_tensor(metric, device=self.mu_i.device, dtype=torch.float32)
        if tuple(m.shape) != (self.dim, self.dim):
            raise ValueError(
                f"PGSANRSState metric 形状必须为 [{self.dim},{self.dim}]，"
                f"收到 {tuple(m.shape)}")
        if is_identity_metric(m, self.dim):
            self.metric_g = self.metric_g.new_zeros(0)
            return
        self.metric_g = (0.5 * (m + m.t())).detach().clone()

    def metric_matrix(self):
        """返回当前 G_r；None 表示 G_r=I 退化路径。"""
        if self.metric_g.numel() == 0:
            return None
        return self.metric_g.to(dtype=self.mu_i.dtype)

    def metric_is_valid(self):
        """当前 G_r 是否可消费：None/单位阵合法；非空时必须有限且 SPD。"""
        return is_spd_metric(self.metric_matrix(), dim=self.dim)

    @torch.no_grad()
    def export_online_stats(self, *, cfg=None, step=None, tokens=None,
                            valid=None, metric=None):
        """导出目标 `OnlineStats`（不预分 shared/private/noise 角色）。

        residual 为当前 token 在有效度量下的中心化残差能量开方；predictability
        为连续可预测性后验（§2.2.309 门控读数）；不携带语义/噪声基或 token 掩码。
        """
        if metric is None:
            metric = self.metric_matrix()
        else:
            metric = torch.as_tensor(metric, device=self.mu_i.device,
                                     dtype=torch.float32)
        if cfg is not None:
            anneal_steps = int(getattr(cfg, "pgsa_nrs_anneal_steps", 0) or 0)
            if anneal_steps > 0 and step is not None:
                eta = pgsa_relative_anneal(
                    float(getattr(self, "anneal_start_step", 0.0)), step, anneal_steps)
            elif anneal_steps > 0:
                eta = 0.0
            else:
                eta = 1.0
            gate_c = float(getattr(cfg, "pgsa_nrs_gate_c", 1.0) or 1.0)
        else:
            eta = 1.0
            gate_c = 1.0
        predictability = pgsa_gate(self.g_ema.detach(), gate_c)
        if not torch.is_tensor(predictability):
            predictability = self.g_ema.new_tensor(float(predictability))
        residual = None
        if tokens is not None and valid is not None:
            x = _masked_centered_tokens(tokens.detach(), valid)
            if x is not None:
                q = metric_quad(x, metric)
                m = valid.to(device=x.device, dtype=torch.bool)
                residual = torch.sqrt(q.clamp_min(0.0)) * m.to(dtype=x.dtype)
                residual = residual.detach()
        n_eff = float(getattr(self, "last_neff", 0.0))
        metric_ok = is_spd_metric(metric, dim=self.dim)
        content_present = (
            residual is not None or predictability is not None or metric is not None)
        finite_ok = math.isfinite(float(eta)) and 0.0 <= float(eta) <= 1.0
        finite_ok = finite_ok and math.isfinite(n_eff) and n_eff >= 0.0
        if residual is not None:
            finite_ok = finite_ok and bool(torch.isfinite(residual).all()) \
                and bool((residual >= 0.0).all())
        if predictability is not None:
            finite_ok = finite_ok and bool(torch.isfinite(predictability).all()) \
                and bool((predictability >= 0.0).all()) \
                and bool((predictability <= 1.0).all())
        if residual is not None or predictability is not None:
            finite_ok = finite_ok and n_eff > 0.0
        valid_flag = (
            bool(int(self.updates.item()) > 0)
            and content_present
            and metric_ok
            and finite_ok
        )
        return OnlineStats(
            residual=residual,
            predictability=predictability.detach() if torch.is_tensor(predictability) else predictability,
            metric=None if metric is None else metric.detach(),
            anneal=float(eta),
            n_eff=float(n_eff),
            valid=bool(valid_flag),
        ).detached()

    def export_gate_bundle(self, *, cfg=None, step=None, token_scores=None,
                           noise_share=None, eta=None, g_private=0.0,
                           metric=None):
        """导出 detached GateBundle 供 SPT 消费（两模态接口）。

        ``valid`` 收紧为：updates>0 且 basis_valid 为真、metric 有限 SPD、
        基/门控/噪声份额/eta/token 分数均有限；任一不满足则 fail-closed。
        """
        if eta is None:
            anneal_steps = int(getattr(cfg, "pgsa_nrs_anneal_steps", 0) or 0) if cfg is not None else 0
            if anneal_steps > 0 and step is not None:
                eta = pgsa_relative_anneal(self.anneal_start_step, step, anneal_steps)
            elif anneal_steps > 0:
                eta = 0.0
            else:
                eta = 1.0
        if noise_share is None:
            noise_share = self.noise_share_ema.detach()
        ts = token_scores or {}
        if metric is None:
            metric = self.metric_matrix()
        metric_ok = is_spd_metric(metric, dim=self.dim)

        def _finite(v):
            if torch.is_tensor(v):
                return bool(torch.isfinite(v).all())
            try:
                return math.isfinite(float(v))
            except (TypeError, ValueError):
                return False

        token_ok = True
        for _key in ("shared", "private", "free"):
            _tv = ts.get(_key)
            if _tv is not None and not _finite(_tv):
                token_ok = False
                break
        valid = (
            bool(int(self.updates.item()) > 0)
            and bool(float(self.basis_valid.item()) > 0.5)
            and metric_ok
            and token_ok
            and _finite(self.g_ema)
            and _finite(g_private)
            and _finite(noise_share)
            and _finite(eta)
            and bool(torch.isfinite(self.semantic_basis).all())
            and bool(torch.isfinite(self.noise_basis).all())
        )
        return GateBundle(
            g_shared=self.g_ema.detach(),
            g_private=g_private,
            noise_share=noise_share,
            token_shared=ts.get("shared"),
            token_private=ts.get("private"),
            token_free=ts.get("free"),
            semantic_basis=self.semantic_basis.detach(),
            noise_basis=self.noise_basis.detach(),
            metric=None if metric is None else metric.detach(),
            eta=float(eta),
            valid=bool(valid),
        ).detached()

    @torch.no_grad()
    def _update_gate(self):
        """Kish n_eff + df 校正岭门控（§2.2.309）；denom≤0 时 fail-closed 为 0。"""
        w = float(self.w_anchor.item())
        w2 = float(self.w2_anchor.item())
        if w <= self.eps or w2 <= self.eps:
            return
        n_eff = (w * w) / w2
        self.last_neff = float(n_eff)
        cii, ctt, cit = self._anchor_covariances()
        tr_tt = float(torch.diagonal(ctt).sum().item())
        tr_xx = float(torch.trace(cii).item())
        g_val = 0.0
        if n_eff > 1.0 + self.eps and tr_tt > self.eps and tr_xx > self.eps:
            lam = max(self.gamma * tr_xx / n_eff, self.eps)
            ev = torch.clamp(torch.linalg.eigvalsh(cii), min=0.0)
            df = float((ev / (ev + lam)).sum().item())
            denom = n_eff - df - 1.0
            self.last_df = float(df)
            if math.isfinite(denom) and denom > self.eps:
                eye = torch.eye(self.dim, device=cii.device, dtype=cii.dtype)
                try:
                    w_sol = torch.linalg.solve(cii + lam * eye, cit)
                    num = float((cit * w_sol).sum().item())
                    r2_in = max(0.0, min(1.0, num / tr_tt))
                    r2_adj = max(
                        0.0,
                        1.0 - (1.0 - r2_in) * (n_eff - 1.0) / denom,
                    )
                    r2_adj = min(1.0, r2_adj)
                    self.last_r2_in = float(r2_in)
                    self.last_r2_adj = float(r2_adj)
                    if math.isfinite(r2_adj):
                        g_val = float(r2_adj)
                except RuntimeError:
                    g_val = 0.0
            else:
                self.last_r2_in = 0.0
                self.last_r2_adj = 0.0
        g = self.g_ema.new_tensor(g_val)
        if int(self.updates.item()) == 0:
            self.g_ema.copy_(g)
        else:
            self.g_ema.copy_(
                self.gate_ema_beta * self.g_ema
                + (1.0 - self.gate_ema_beta) * g)

    @torch.no_grad()
    def _refresh_basis(self):
        if (float(self.w_anchor.item()) <= self.eps
                or float(self.w_res.item()) <= self.eps):
            return
        cii, ctt, _ = self._anchor_covariances()
        c_anchor = 0.5 * (cii + ctt)
        c_anchor = 0.5 * (c_anchor + c_anchor.t())
        ev_a, vec_a = torch.linalg.eigh(c_anchor)
        u_q = vec_a[:, -self.semantic_rank:].flip(1)
        if u_q.shape[1] < self.semantic_rank:
            pad = u_q.new_zeros(self.dim, self.semantic_rank - u_q.shape[1])
            u_q = torch.cat([u_q, pad], dim=1)

        c_res = self.m_res - torch.outer(self.mu_res, self.mu_res)
        c_res = 0.5 * (c_res + c_res.t())
        ev_r, vec_r = torch.linalg.eigh(c_res)
        u_t = vec_r[:, -self.noise_rank:].flip(1)
        if u_t.shape[1] < self.noise_rank:
            pad = u_t.new_zeros(self.dim, self.noise_rank - u_t.shape[1])
            u_t = torch.cat([u_t, pad], dim=1)

        u_perp = u_t - u_q @ (u_q.t() @ u_t)
        u_svd, s_svd, _ = torch.linalg.svd(u_perp, full_matrices=False)
        tol = self.eps + (s_svd.max() * 1e-6 if s_svd.numel() else 0.0)
        keep = (s_svd > tol).to(dtype=u_svd.dtype)
        u_noise = u_svd * keep.unsqueeze(0)
        metric = self.metric_matrix()
        if not is_identity_metric(metric, self.dim):
            u_q_g = metric_gram_schmidt(u_q, metric=metric, tol=self.eps)
            u_perp_g = metric_orthogonalize(
                u_q_g, u_t, metric=metric, eps=self.eps)
            u_noise_g = metric_gram_schmidt(
                u_perp_g, metric=metric, tol=self.eps)
            energy = metric_quad(u_noise_g.t(), metric)
            self.semantic_basis.copy_(u_q_g)
            self.noise_basis.copy_(u_noise_g[:, :self.noise_rank])
            self.basis_valid.fill_(
                1.0 if bool((energy > self.eps).any()) else 0.0)
            return
        self.semantic_basis.copy_(u_q)
        self.noise_basis.copy_(u_noise[:, :self.noise_rank])
        self.basis_valid.fill_(1.0 if bool(keep.any()) else 0.0)

    def gate_shared(self, c=1.0):
        """当前 EMA 共享可预测门（detached tensor）。"""
        return pgsa_gate(self.g_ema.detach(), c)

    def fiber_share_calibration(self, target_share, floor_share):
        """返回有效 ``(target, floor, ref)``；校准关闭时原样返回 configured 值。

        校准开启时使用上一步 stop-grad 参考 ``fiber_share_ref``（正向 clamp 到
        ``min_share``）并取 ``target_eff = max(ref, floor)``，保证 target≥floor
        且塌缩时参考不会被当前 share 拉向 0（L-SC-8/9/10）。
        """
        floor = float(floor_share)
        target = float(target_share)
        if not bool(getattr(self, "fiber_calibrate_enabled", False)):
            return target, floor, None
        min_sh = float(self.fiber_calibrate_min_share)
        updates = int(self.fiber_share_ref_updates.detach().item())
        if updates > 0:
            ref = float(self.fiber_share_ref.detach().float().item())
        else:
            ref = max(target, floor, min_sh)
        ref = min(max(ref, min_sh), 1.0)
        return max(ref, floor), floor, ref

    @torch.no_grad()
    def observe_fiber_share(self, share_val):
        """stop-grad 更新 fiber share 参考 EMA（正下界 clamp，当前 share 塌缩不拖低参考）。"""
        if not bool(getattr(self, "fiber_calibrate_enabled", False)):
            return
        try:
            val = float(share_val)
        except (TypeError, ValueError):
            return
        if not math.isfinite(val):
            return
        min_sh = float(self.fiber_calibrate_min_share)
        obs = min(max(val, min_sh), 1.0)
        if int(self.fiber_share_ref_updates.detach().item()) == 0:
            ref = obs
        else:
            beta = float(self.fiber_calibrate_decay)
            prev = float(self.fiber_share_ref.detach().float().item())
            ref = beta * prev + (1.0 - beta) * obs
        ref = min(max(ref, min_sh), 1.0)
        self.fiber_share_ref.fill_(ref)
        self.fiber_share_ref_updates.add_(1)


def _residual_rows_connected(tokens, valid):
    x = tokens.float()
    m = valid.to(device=x.device, dtype=torch.bool)
    if x.ndim != 3 or tuple(m.shape) != tuple(x.shape[:2]):
        return None
    vf = m.unsqueeze(-1).to(dtype=x.dtype)
    denom = vf.sum(dim=1, keepdim=True).clamp_min(1.0)
    mean = (x * vf).sum(dim=1, keepdim=True) / denom
    rows = (x - mean)[m]
    return rows if rows.numel() else None


def pgsa_nrs_loss(state, cfg, img_anchor, txt_anchor,
                  img_tokens, valid_i, txt_tokens, valid_t,
                  step=None, training=True):
    """计算 PGSA-NRS 总损失与诊断信息；返回 dict（含 total/align/noise/info）。"""
    if state is None:
        raise ValueError("pgsa_nrs_loss 需要 PGSANRSState（cfg.pgsa_nrs_enabled=True）")
    if training:
        state.observe(img_anchor, txt_anchor, img_tokens, valid_i,
                      txt_tokens, valid_t)

    anneal_steps = int(getattr(cfg, "pgsa_nrs_anneal_steps", 0) or 0)
    start_step = float(getattr(state, "anneal_start_step", 0.0))
    if anneal_steps > 0 and step is not None:
        eta = pgsa_relative_anneal(start_step, step, anneal_steps)
    elif anneal_steps > 0 and step is None:
        eta = 0.0
    else:
        eta = 1.0

    c_sh = float(getattr(cfg, "pgsa_nrs_gate_c", 1.0) or 1.0)
    align_w = float(getattr(cfg, "pgsa_nrs_align_weight", 0.0) or 0.0)
    noise_w = float(getattr(cfg, "pgsa_nrs_noise_weight", 0.0) or 0.0)
    lam_cfg = float(getattr(cfg, "pgsa_nrs_lambda", 0.0) or 0.0)
    lam_eff = eta * lam_cfg

    def _cfg_f(name, default):
        v = getattr(cfg, name, default)
        return float(default if v is None else v)

    fiber_target_w = eta * _cfg_f("pgsa_nrs_fiber_target_weight", 0.0)
    fiber_target_share_cfg = _cfg_f("pgsa_nrs_fiber_target_share", 0.05)
    fiber_nc_w = eta * _cfg_f("pgsa_nrs_fiber_noncollapse_weight", 0.0)
    fiber_floor_share_cfg = _cfg_f("pgsa_nrs_fiber_floor_share", 0.02)
    if hasattr(state, "fiber_share_calibration"):
        (fiber_target_share, fiber_floor_share,
         fiber_ref_before) = state.fiber_share_calibration(
            fiber_target_share_cfg, fiber_floor_share_cfg)
    else:
        fiber_target_share = fiber_target_share_cfg
        fiber_floor_share = fiber_floor_share_cfg
        fiber_ref_before = None
    coupling_w = eta * _cfg_f("pgsa_nrs_coupling_weight", 0.0)
    gate = pgsa_annealed_gate(eta, state.g_ema.detach(), c_sh)
    metric = state.metric_matrix()
    metric_head_used = False
    if getattr(state, "metric_head", None) is not None:
        metric = state.metric_head(
            img_anchor, txt_anchor,
            g_ema=state.g_ema.detach(),
            noise_share=state.noise_share_ema.detach(),
            eta=eta,
            img_tokens=img_tokens, valid_i=valid_i,
            txt_tokens=txt_tokens, valid_t=valid_t,
        )
        metric_head_used = True

    align_raw = pgsa_gated_alignment(img_anchor, txt_anchor, gate, metric=metric)
    align = align_w * align_raw
    zero = (img_anchor.float().sum() + txt_anchor.float().sum()) * 0.0
    noise_classic = zero
    fiber_target_term = zero
    fiber_noncollapse_term = zero
    coupling_term = zero
    coupling_val = 0.0
    noise = zero
    noise_energy_val = 0.0
    noise_share_val = 0.0
    noise_share_computed = False
    residual_trace_val = 0.0
    fiber_cov_trace_val = 0.0
    semantic_cov_trace_val = 0.0
    need_fiber = (
        bool(state.basis_valid.item())
        and ((noise_w > 0.0 and lam_eff > 0.0)
             or fiber_target_w > 0.0
             or fiber_nc_w > 0.0
             or coupling_w > 0.0)
    )
    if need_fiber:
        energy = None
        share = None
        coupling_val_t = None
        metric_3d = torch.is_tensor(metric) and metric.ndim == 3
        if metric_3d:
            batch = int(metric.shape[0])
            energy_acc = zero
            share_acc = zero
            coupling_acc = zero
            res_trace_acc = zero
            fiber_cov_acc = zero
            sem_cov_acc = zero
            row_count = 0
            for b in range(batch):
                ri = (_residual_rows_connected(
                    img_tokens[b:b + 1], valid_i[b:b + 1])
                    if img_tokens is not None and valid_i is not None else None)
                rt = (_residual_rows_connected(
                    txt_tokens[b:b + 1], valid_t[b:b + 1])
                    if txt_tokens is not None and valid_t is not None else None)
                if ri is not None and rt is not None:
                    rows_b = torch.cat([ri, rt], dim=0)
                elif ri is not None:
                    rows_b = ri
                else:
                    rows_b = rt
                if rows_b is None:
                    continue
                g_b = metric[b].to(device=rows_b.device, dtype=rows_b.dtype)
                basis_b = state.noise_basis.to(
                    device=rows_b.device, dtype=rows_b.dtype)
                sem_b = state.semantic_basis.to(
                    device=rows_b.device, dtype=rows_b.dtype)
                e_b = pgsa_noise_energy(rows_b, basis_b, metric=g_b)
                s_b = pgsa_noise_share(
                    rows_b, basis_b, eps=state.eps, metric=g_b)
                if s_b is None:
                    continue
                nb = float(rows_b.shape[0])
                if e_b is not None:
                    energy_acc = energy_acc + e_b * nb
                share_acc = share_acc + s_b * nb
                res_t = pgsa_residual_energy_trace(rows_b, metric=g_b)
                fcov_t = pgsa_basis_cov_trace(
                    rows_b, basis_b, metric=g_b, eps=state.eps)
                scov_t = pgsa_basis_cov_trace(
                    rows_b, sem_b, metric=g_b, eps=state.eps)
                if res_t is not None:
                    res_trace_acc = res_trace_acc + res_t * nb
                if fcov_t is not None:
                    fiber_cov_acc = fiber_cov_acc + fcov_t * nb
                if scov_t is not None:
                    sem_cov_acc = sem_cov_acc + scov_t * nb
                if coupling_w > 0.0:
                    c_b = pgsa_coupling_proxy(
                        rows_b, sem_b, basis_b, metric=g_b, eps=state.eps)
                    if c_b is not None:
                        coupling_acc = coupling_acc + c_b * nb
                row_count += int(rows_b.shape[0])
            if row_count > 0:
                energy = energy_acc / float(row_count)
                share = share_acc / float(row_count)
                residual_trace_val = float(
                    (res_trace_acc / float(row_count)).detach().float())
                fiber_cov_trace_val = float(
                    (fiber_cov_acc / float(row_count)).detach().float())
                semantic_cov_trace_val = float(
                    (sem_cov_acc / float(row_count)).detach().float())
                if coupling_w > 0.0:
                    coupling_val_t = coupling_acc / float(row_count)
        else:
            rows = _residual_rows_connected(img_tokens, valid_i)
            rows_t = _residual_rows_connected(txt_tokens, valid_t)
            if rows is not None and rows_t is not None:
                rows = torch.cat([rows, rows_t], dim=0)
            elif rows is None:
                rows = rows_t
            if rows is not None:
                basis = state.noise_basis.to(device=rows.device, dtype=rows.dtype)
                sem_basis = state.semantic_basis.to(
                    device=rows.device, dtype=rows.dtype)
                energy = pgsa_noise_energy(rows, basis, metric=metric)
                share = pgsa_noise_share(
                    rows, basis, eps=state.eps, metric=metric)
                res_t = pgsa_residual_energy_trace(rows, metric=metric)
                fcov_t = pgsa_basis_cov_trace(
                    rows, basis, metric=metric, eps=state.eps)
                scov_t = pgsa_basis_cov_trace(
                    rows, sem_basis, metric=metric, eps=state.eps)
                if res_t is not None:
                    residual_trace_val = float(res_t.detach().float())
                if fcov_t is not None:
                    fiber_cov_trace_val = float(fcov_t.detach().float())
                if scov_t is not None:
                    semantic_cov_trace_val = float(scov_t.detach().float())
                if share is not None and coupling_w > 0.0:
                    coupling_val_t = pgsa_coupling_proxy(
                        rows, sem_basis, basis, metric=metric, eps=state.eps)
        if share is not None:
            if noise_w > 0.0 and lam_eff > 0.0:
                noise_classic = (
                    noise_w * (2.0 * lam_eff - lam_eff * lam_eff) * share)
            ft, fnc = pgsa_fiber_share_penalties(
                share,
                target_weight=fiber_target_w,
                target_share=fiber_target_share,
                noncollapse_weight=fiber_nc_w,
                floor_share=fiber_floor_share,
            )
            fiber_target_term = ft
            fiber_noncollapse_term = fnc
            if coupling_val_t is not None:
                coupling_val = float(coupling_val_t.detach().float())
                coupling_term = coupling_w * coupling_val_t
            noise = (noise_classic + fiber_target_term
                     + fiber_noncollapse_term + coupling_term)
            noise_share_val = float(share.detach().float())
            noise_share_computed = True
        if energy is not None:
            noise_energy_val = float(energy.detach().float())
    with torch.no_grad():
        if training and noise_share_computed:
            beta = float(state.gate_ema_beta)
            state.noise_share_ema.mul_(beta).add_(
                (1.0 - beta) * noise_share_val)
            if hasattr(state, "observe_fiber_share"):
                state.observe_fiber_share(noise_share_val)
        noise_share_bundle = (
            noise_share_val if noise_share_computed
            else float(state.noise_share_ema.detach().float()))

    token_scores = pgsa_token_scores(
        txt_tokens, valid_t, state, metric=metric, eps=state.eps)
    bundle = state.export_gate_bundle(
        cfg=cfg, step=step, token_scores=token_scores,
        noise_share=noise_share_bundle, eta=eta, metric=metric)
    online_stats = state.export_online_stats(
        cfg=cfg, step=step, tokens=txt_tokens, valid=valid_t, metric=metric)
    metric_trace_mean = float(state.dim)
    metric_cond_mean = 1.0
    metric_cond_max_val = 1.0
    metric_diag_min = 1.0
    metric_diag_max = 1.0
    metric_dev_max = 0.0
    metric_out_weight_norm = 0.0
    metric_out_weight_absmax = 0.0
    if torch.is_tensor(metric) and metric.numel() > 0:
        with torch.no_grad():
            md = torch.diagonal(
                metric.detach().float(), dim1=-2, dim2=-1)
            if md.numel() > 0 and torch.isfinite(md).all() and bool((md > 0).all()):
                traces = md.sum(dim=-1)
                conds = md.max(dim=-1).values / md.min(dim=-1).values.clamp_min(
                    state.eps)
                metric_trace_mean = float(traces.mean())
                metric_cond_mean = float(conds.mean())
                metric_cond_max_val = float(conds.max())
                metric_diag_min = float(md.min())
                metric_diag_max = float(md.max())
                metric_dev_max = float((md - 1.0).abs().max())
    if metric_head_used and getattr(state, "metric_head", None) is not None:
        with torch.no_grad():
            _mw = state.metric_head.out_proj.weight.detach().float()
            metric_out_weight_norm = float(_mw.norm())
            metric_out_weight_absmax = float(_mw.abs().max())
    fiber_floor_gap = (
        max(0.0, float(fiber_floor_share) - float(noise_share_val))
        if noise_share_computed else 0.0)
    fiber_floor_active = (
        1.0 if noise_share_computed
        and float(noise_share_val) < float(fiber_floor_share) else 0.0)

    total = align + noise
    info = {
        "pgsa_nrs_g_ema": float(state.g_ema.detach().float()),
        "pgsa_nrs_gate_sh": float(gate.detach().float())
        if torch.is_tensor(gate) else float(gate),
        "pgsa_nrs_eta": float(eta),
        "pgsa_nrs_lambda": float(lam_eff),
        "pgsa_nrs_align": float(align.detach().float()),
        "pgsa_nrs_align_raw": float(align_raw.detach().float()),
        "pgsa_nrs_noise": float(noise.detach().float()),
        "pgsa_nrs_noise_classic": float(noise_classic.detach().float()),
        "pgsa_nrs_fiber_target": float(fiber_target_term.detach().float()),
        "pgsa_nrs_fiber_noncollapse": float(
            fiber_noncollapse_term.detach().float()),
        "pgsa_nrs_coupling_proxy": float(coupling_val),
        "pgsa_nrs_coupling": float(coupling_term.detach().float()),
        "pgsa_nrs_fiber_target_share": float(fiber_target_share_cfg),
        "pgsa_nrs_fiber_floor_share": float(fiber_floor_share_cfg),
        "pgsa_nrs_fiber_target_share_eff": float(fiber_target_share),
        "pgsa_nrs_fiber_floor_share_eff": float(fiber_floor_share),
        "pgsa_nrs_fiber_calibrated": float(bool(getattr(
            state, "fiber_calibrate_enabled", False))),
        "pgsa_nrs_fiber_share_ref": float(
            fiber_ref_before if fiber_ref_before is not None else 0.0),
        "pgsa_nrs_fiber_share_ref_updates": int(
            state.fiber_share_ref_updates.detach().item()
            if hasattr(state, "fiber_share_ref_updates") else 0),
        "pgsa_nrs_fiber_floor_gap": float(fiber_floor_gap),
        "pgsa_nrs_fiber_floor_active": float(fiber_floor_active),
        "pgsa_nrs_residual_energy_trace": float(residual_trace_val),
        "pgsa_nrs_fiber_cov_trace": float(fiber_cov_trace_val),
        "pgsa_nrs_semantic_cov_trace": float(semantic_cov_trace_val),
        "pgsa_nrs_noise_energy": float(noise_energy_val),
        "pgsa_nrs_noise_share": float(noise_share_val),
        "pgsa_nrs_neff": float(getattr(state, "last_neff", 0.0)),
        "pgsa_nrs_df": float(getattr(state, "last_df", 0.0)),
        "pgsa_nrs_r2_in": float(getattr(state, "last_r2_in", 0.0)),
        "pgsa_nrs_r2_adj": float(getattr(state, "last_r2_adj", 0.0)),
        "pgsa_nrs_basis_valid": float(state.basis_valid.detach().float()),
        "pgsa_nrs_updates": int(state.updates.detach().item()),
        "pgsa_nrs_bundle_valid": float(bundle.valid),
        "pgsa_nrs_online_valid": float(online_stats.valid),
        "pgsa_nrs_metric_head": float(metric_head_used),
        "pgsa_nrs_metric_trace": float(metric_trace_mean),
        "pgsa_nrs_metric_cond_mean": float(metric_cond_mean),
        "pgsa_nrs_metric_cond_max": float(metric_cond_max_val),
        "pgsa_nrs_metric_diag_min": float(metric_diag_min),
        "pgsa_nrs_metric_diag_max": float(metric_diag_max),
        "pgsa_nrs_metric_dev_max": float(metric_dev_max),
        "pgsa_nrs_metric_out_weight_norm": float(metric_out_weight_norm),
        "pgsa_nrs_metric_out_weight_absmax": float(metric_out_weight_absmax),
    }
    if online_stats.residual is not None:
        info["pgsa_nrs_online_residual_mean"] = float(
            online_stats.residual.detach().float().mean())
    if online_stats.predictability is not None:
        info["pgsa_nrs_online_predictability"] = float(
            online_stats.predictability.detach().float().mean())
    return {
        "total": total, "align": align, "noise": noise,
        "info": info, "bundle": bundle, "online_stats": online_stats,
    }
