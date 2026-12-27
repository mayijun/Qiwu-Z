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
import torch.nn.functional as F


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


def pgsa_soft_shrink(x, basis, lam):
    """沿正交基 `basis [d,k]` 的软收缩 `x - λ x basis basis^T`。"""
    if basis is None or basis.numel() == 0:
        return x
    proj = (x @ basis) @ basis.t()
    return x - float(lam) * proj


def pgsa_noise_energy(residual_rows, basis):
    """有效 residual 行在噪声基上的平均平方能量 `mean‖T r‖²`。"""
    if residual_rows is None or residual_rows.numel() == 0:
        return None
    if basis is None or basis.numel() == 0:
        return residual_rows.sum() * 0.0
    proj = residual_rows @ basis
    return proj.pow(2).sum(dim=-1).mean()


def pgsa_noise_share(residual_rows, basis, eps=1e-8):
    """归一化噪声份额 `mean ‖T r‖²/(‖r‖²+eps)`，∈[0,1]（正交基下）。"""
    if residual_rows is None or residual_rows.numel() == 0:
        return None
    if basis is None or basis.numel() == 0:
        return residual_rows.sum() * 0.0
    proj = residual_rows @ basis
    num = proj.pow(2).sum(dim=-1)
    den = residual_rows.pow(2).sum(dim=-1) + float(eps)
    return (num / den.clamp_min(float(eps))).mean()


def pgsa_gated_alignment(img_anchor, txt_anchor, gate):
    """门控 anchor 余弦对齐损失；`gate` 可为标量/tensor。"""
    if img_anchor is None or txt_anchor is None:
        raise ValueError("pgsa_gated_alignment 需要 image/text anchor")
    ia = img_anchor.float()
    ta = txt_anchor.float()
    if ia.shape != ta.shape or ia.ndim != 2:
        raise ValueError(
            f"anchor 形状必须一致且为 [B,d]，收到 {tuple(ia.shape)} / {tuple(ta.shape)}")
    cos = F.cosine_similarity(ia, ta, dim=-1, eps=1e-12)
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


class PGSANRSState(nn.Module):
    """EMA 可预测性/协方差统计与去语义噪声参考基（无参数，仅 buffer）。"""

    def __init__(self, dim, *, ema_decay=0.95, gamma=2.0,
                 gate_ema_beta=0.9, semantic_rank=16, noise_rank=8,
                 update_every=10, eps=1e-8):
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
        self.dim = d
        self.ema_decay = float(ema_decay)
        self.gamma = float(gamma)
        self.gate_ema_beta = float(gate_ema_beta)
        self.semantic_rank = sr
        self.noise_rank = nr
        self.update_every = int(update_every)
        self.eps = float(eps)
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
        self.semantic_basis.copy_(u_q)
        self.noise_basis.copy_(u_noise[:, :self.noise_rank])
        self.basis_valid.fill_(1.0 if bool(keep.any()) else 0.0)

    def gate_shared(self, c=1.0):
        """当前 EMA 共享可预测门（detached tensor）。"""
        return pgsa_gate(self.g_ema.detach(), c)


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
    gate = pgsa_annealed_gate(eta, state.g_ema.detach(), c_sh)

    align_raw = pgsa_gated_alignment(img_anchor, txt_anchor, gate)
    align = align_w * align_raw
    zero = (img_anchor.float().sum() + txt_anchor.float().sum()) * 0.0
    noise = zero
    noise_energy_val = 0.0
    noise_share_val = 0.0
    if bool(state.basis_valid.item()) and noise_w > 0.0 and lam_eff > 0.0:
        rows = _residual_rows_connected(img_tokens, valid_i)
        rows_t = _residual_rows_connected(txt_tokens, valid_t)
        if rows is not None and rows_t is not None:
            rows = torch.cat([rows, rows_t], dim=0)
        elif rows is None:
            rows = rows_t
        if rows is not None:
            basis = state.noise_basis.to(device=rows.device, dtype=rows.dtype)
            energy = pgsa_noise_energy(rows, basis)
            share = pgsa_noise_share(rows, basis, eps=state.eps)
            if share is not None:
                noise = noise_w * (2.0 * lam_eff - lam_eff * lam_eff) * share
                noise_share_val = float(share.detach().float())
            if energy is not None:
                noise_energy_val = float(energy.detach().float())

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
        "pgsa_nrs_noise_energy": float(noise_energy_val),
        "pgsa_nrs_noise_share": float(noise_share_val),
        "pgsa_nrs_neff": float(getattr(state, "last_neff", 0.0)),
        "pgsa_nrs_df": float(getattr(state, "last_df", 0.0)),
        "pgsa_nrs_r2_in": float(getattr(state, "last_r2_in", 0.0)),
        "pgsa_nrs_r2_adj": float(getattr(state, "last_r2_adj", 0.0)),
        "pgsa_nrs_basis_valid": float(state.basis_valid.detach().float()),
        "pgsa_nrs_updates": int(state.updates.detach().item()),
    }
    return {"total": total, "align": align, "noise": noise, "info": info}
