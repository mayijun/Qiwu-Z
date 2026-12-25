"""只读对齐审计原语：TGC-RTA 两项分解与 image/text 跨模态几何。

所有函数只做 read-only 前向/统计，不更新参数、不修改 checkpoint、不写训练状态。
模型级入口通过 ``dev/probe.py tgc_rta_audit`` /
``dev/probe.py image_text_alignment_audit`` 调用；纯函数可直接 import 复用。
"""
from __future__ import annotations

import contextlib
import dataclasses
import gc
import math
from pathlib import Path
from typing import Any

import torch
import torch.nn.functional as F


def _resolve_device(device: str | torch.device | None) -> torch.device:
    if isinstance(device, torch.device):
        return device
    raw = str(device or "auto").strip().lower()
    if raw in ("", "auto"):
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(raw)


def _f64(x: torch.Tensor) -> torch.Tensor:
    return x.detach().to(device="cpu", dtype=torch.float64)


def _safe_float(x: torch.Tensor | float | int | None) -> float | None:
    if x is None:
        return None
    value = float(x.detach().cpu()) if torch.is_tensor(x) else float(x)
    return value if math.isfinite(value) else None


def _safe_div(a: float | None, b: float | None) -> float | None:
    if a is None or b is None or not math.isfinite(a) or not math.isfinite(b):
        return None
    if abs(b) <= 1e-24:
        return None
    out = a / b
    return float(out) if math.isfinite(out) else None


def _mean_row_cos(x: torch.Tensor, y: torch.Tensor) -> float | None:
    a = _f64(x)
    b = _f64(y)
    if a.shape != b.shape or a.ndim != 2 or a.size(0) < 1:
        return None
    val = F.cosine_similarity(a, b, dim=-1)
    return _safe_float(val.mean())


def tgc_decomposition(
    student: torch.Tensor,
    target_raw: torch.Tensor,
    mu: torch.Tensor | None = None,
) -> dict[str, Any]:
    """对 ``[S,d]`` student / frozen teacher 目标做样本轴精确二分。

    对 target center 后的目标 ``t_s = g_s - mu``：
    ``mean_s ||s_s - t_s||^2 = ||bar s - bar t||^2 + mean_s ||(s_s-bar s)-(g_s-bar g)||^2``。
    mu=None 时退化为 full-g（未中心化）；raw 与 effective 两套读数都会返回。
    """
    x = _f64(student)
    g = _f64(target_raw)
    if x.ndim != 2 or g.ndim != 2 or x.shape != g.shape:
        raise ValueError(f"tgc_decomposition 需要同形状 [S,d]，得到 {tuple(x.shape)} 与 {tuple(g.shape)}")
    n, d = int(x.size(0)), int(x.size(1))
    if n < 2:
        return {"valid": False, "n": n, "d": d, "reason": "N_LT_2"}
    if not (torch.isfinite(x).all() and torch.isfinite(g).all()):
        return {"valid": False, "n": n, "d": d, "reason": "NON_FINITE"}
    mu_t = torch.zeros(d, dtype=torch.float64) if mu is None else _f64(mu).reshape(-1)
    if int(mu_t.numel()) != d:
        raise ValueError(f"mu 维度 {int(mu_t.numel())} != d={d}")

    t = g - mu_t.unsqueeze(0)
    per_row_eff = (x - t).square().mean(dim=-1)
    per_row_raw = (x - g).square().mean(dim=-1)
    x_bar = x.mean(dim=0)
    g_bar = g.mean(dim=0)
    t_bar = t.mean(dim=0)
    within = (((x - x_bar) - (g - g_bar)).square().mean(dim=-1)).mean()
    raw_mean_term = (x_bar - g_bar).square().mean()
    eff_mean_term = (x_bar - t_bar).square().mean()
    raw_mse = per_row_raw.mean()
    eff_mse = per_row_eff.mean()
    raw_identity_error = abs((raw_mean_term + within) - raw_mse)
    eff_identity_error = abs((eff_mean_term + within) - eff_mse)
    target_dispersion = ((g - g_bar).square().mean(dim=-1)).mean()
    student_dispersion = ((x - x_bar).square().mean(dim=-1)).mean()
    q50 = torch.quantile(per_row_eff, 0.5) if n >= 1 else None
    q90 = torch.quantile(per_row_eff, 0.9) if n >= 1 else None
    return {
        "valid": True,
        "n": n,
        "d": d,
        "target_center_applied": bool(mu is not None),
        "mu_norm": _safe_float(mu_t.norm()) if mu is not None else None,
        "raw_mse": _safe_float(raw_mse),
        "raw_mean_term": _safe_float(raw_mean_term),
        "raw_within_term": _safe_float(within),
        "raw_mean_share": _safe_div(_safe_float(raw_mean_term), _safe_float(raw_mse)),
        "raw_within_share": _safe_div(_safe_float(within), _safe_float(raw_mse)),
        "raw_identity_error": _safe_float(raw_identity_error),
        "effective_mse": _safe_float(eff_mse),
        "effective_mean_term": _safe_float(eff_mean_term),
        "effective_within_term": _safe_float(within),
        "effective_mean_share": _safe_div(_safe_float(eff_mean_term), _safe_float(eff_mse)),
        "effective_within_share": _safe_div(_safe_float(within), _safe_float(eff_mse)),
        "effective_identity_error": _safe_float(eff_identity_error),
        "effective_row_mse_median": _safe_float(q50),
        "effective_row_mse_p90": _safe_float(q90),
        "student_cohort_mean_norm": _safe_float(x_bar.norm()),
        "target_raw_cohort_mean_norm": _safe_float(g_bar.norm()),
        "target_effective_cohort_mean_norm": _safe_float(t_bar.norm()),
        "student_row_norm_mean": _safe_float(x.norm(dim=-1).mean()),
        "target_raw_row_norm_mean": _safe_float(g.norm(dim=-1).mean()),
        "target_effective_row_norm_mean": _safe_float(t.norm(dim=-1).mean()),
        "target_dispersion_mse": _safe_float(target_dispersion),
        "student_dispersion_mse": _safe_float(student_dispersion),
        "cosine_pair_raw_mean": _mean_row_cos(x, g),
        "cosine_pair_effective_mean": _mean_row_cos(x, t),
        "cosine_cohort_mean": _safe_float(F.cosine_similarity(x_bar, t_bar, dim=0)),
    }


def buffer_alignment(
    mu: torch.Tensor | None,
    cohort_mean: torch.Tensor | None,
    *,
    count: float | None = None,
    dtype: str | None = None,
) -> dict[str, Any]:
    """只读描述 running target mean 的范数、与 cohort mean 的 cos/lag。"""
    if mu is None:
        return {
            "present": False,
            "count": None if count is None else float(count),
            "dtype": dtype,
            "mu_norm": None,
            "lag_l2": None,
            "lag_rms": None,
            "mu_cohort_cosine": None,
        }
    m = _f64(mu).reshape(-1)
    out: dict[str, Any] = {
        "present": True,
        "count": None if count is None else float(count),
        "dtype": dtype,
        "mu_norm": _safe_float(m.norm()),
        "lag_l2": None,
        "lag_rms": None,
        "mu_cohort_cosine": None,
    }
    if cohort_mean is not None:
        c = _f64(cohort_mean).reshape(-1)
        if c.shape == m.shape:
            lag = m - c
            out["lag_l2"] = _safe_float(lag.norm())
            out["lag_rms"] = _safe_float(lag.square().mean().sqrt())
            out["mu_cohort_cosine"] = _safe_float(F.cosine_similarity(m, c, dim=0))
    return out


def _retrieval_summary(x: torch.Tensor, y: torch.Tensor, *, center: bool) -> dict[str, Any]:
    from dev.common.geometry import retrieval_top1

    a = retrieval_top1(x, y, center=center, exclude_diagonal=True)
    b = retrieval_top1(y, x, center=center, exclude_diagonal=True)
    out: dict[str, Any] = {"valid": bool(a.get("valid") and b.get("valid"))}
    if out["valid"]:
        # with_self 是 paired retrieval；without_self 屏蔽对角后是 collateral/非配对检索。
        out["i2t"] = {"with_self": a.get("with_self"), "without_self": a.get("without_self")}
        out["t2i"] = {"with_self": b.get("with_self"), "without_self": b.get("without_self")}
    return out


def linear_cka(x: torch.Tensor, y: torch.Tensor, *, center: bool = True) -> float | None:
    """线性 CKA（双精度、CPU）；center=True 等价于 Gram 中心化 HSIC 口径。"""
    a = _f64(x)
    b = _f64(y)
    if a.ndim != 2 or b.ndim != 2 or a.size(0) != b.size(0):
        return None
    if a.size(0) < 2:
        return None
    if center:
        a = a - a.mean(dim=0, keepdim=True)
        b = b - b.mean(dim=0, keepdim=True)
    xy = a.t() @ b
    xx = a.t() @ a
    yy = b.t() @ b
    if float(xx.square().sum()) <= 1e-24 or float(yy.square().sum()) <= 1e-24:
        return None
    num = float(xy.square().sum())
    den = math.sqrt(max(float(xx.square().sum()), 1e-24) * max(float(yy.square().sum()), 1e-24))
    return _safe_div(num, den)


def procrustes_alignment(
    x: torch.Tensor,
    y: torch.Tensor,
    *,
    center: bool = True,
) -> dict[str, Any]:
    """只读正交 Procrustes 诊断：度量两空间共享几何比例（不是训练机制）。"""
    a = _f64(x)
    b = _f64(y)
    if a.ndim != 2 or b.ndim != 2 or a.shape != b.shape or a.size(0) < 2:
        return {"valid": False}
    if not (torch.isfinite(a).all() and torch.isfinite(b).all()):
        return {"valid": False, "reason": "NON_FINITE"}
    if center:
        a = a - a.mean(dim=0, keepdim=True)
        b = b - b.mean(dim=0, keepdim=True)
    n = float(a.size(0))
    cxx = a.t() @ a / n
    cyy = b.t() @ b / n
    cxy = a.t() @ b / n
    try:
        u, singular, vh = torch.linalg.svd(cxy, full_matrices=False)
    except RuntimeError:
        return {"valid": False, "reason": "SVD_FAILED"}
    w = u @ vh
    cross = float(torch.trace(w.t() @ cxy))
    tx = float(torch.trace(cxx))
    ty = float(torch.trace(cyy))
    if not (math.isfinite(cross) and math.isfinite(tx) and math.isfinite(ty)):
        return {"valid": False, "reason": "NON_FINITE"}
    if tx <= 1e-12 or ty <= 1e-12:
        return {"valid": False, "reason": "ZERO_VARIANCE", "trace_x": tx, "trace_y": ty}
    den = math.sqrt(max(tx, 1e-24) * max(ty, 1e-24))
    residual_den = max(tx + ty, 1e-24)
    return {
        "valid": True,
        "alignment": _safe_float(cross / den),
        "residual_ratio": _safe_float((tx + ty - 2.0 * cross) / residual_den),
        "trace_x": _safe_float(tx),
        "trace_y": _safe_float(ty),
        "top_singular_sum": _safe_float(singular.sum()),
    }


def paired_geometry_report(
    x: torch.Tensor,
    y: torch.Tensor,
    *,
    permutations: int = 4,
    seed: int = 0,
    center: bool = False,
) -> dict[str, Any]:
    """成对特征 ``[N,d]`` 的只读跨模态几何/检索/共享几何摘要。"""
    a = _f64(x)
    b = _f64(y)
    if a.ndim != 2 or b.ndim != 2 or a.shape != b.shape:
        return {"valid": False, "reason": "SHAPE_MISMATCH"}
    n, d = int(a.size(0)), int(a.size(1))
    if n < 2 or d < 1:
        return {"valid": False, "n": n, "d": d, "reason": "N_LT_2_OR_EMPTY"}
    if not (torch.isfinite(a).all() and torch.isfinite(b).all()):
        return {"valid": False, "n": n, "d": d, "reason": "NON_FINITE"}
    from dev.common.geometry import rsa

    an = F.normalize(a, dim=-1, eps=1e-12)
    bn = F.normalize(b, dim=-1, eps=1e-12)
    cos_mat = an @ bn.t()
    diag = cos_mat.diagonal()
    off_sum = cos_mat.sum() - diag.sum()
    off_mean = off_sum / float(n * (n - 1))
    paired_mean = diag.mean()
    out: dict[str, Any] = {
        "valid": True,
        "n": n,
        "d": d,
        "center": bool(center),
        "paired_cos_mean": _safe_float(paired_mean),
        "offdiag_cos_mean": _safe_float(off_mean),
        "paired_cos_margin": _safe_float(paired_mean - off_mean),
        "cosine_raw": {
            "paired_cos_mean": _safe_float(paired_mean),
            "offdiag_cos_mean": _safe_float(off_mean),
            "margin": _safe_float(paired_mean - off_mean),
        },
        "cosine_centered": {
            "paired_cos_mean": _safe_float(_mean_row_cos(a - a.mean(0, keepdim=True), b - b.mean(0, keepdim=True))),
            "offdiag_cos_mean": None,
        },
        "retrieval_raw": _retrieval_summary(a, b, center=False),
        "retrieval_centered": _retrieval_summary(a, b, center=True),
        "rsa_raw": rsa(a, b, center=False),
        "rsa_centered": rsa(a, b, center=True),
        "cka_centered": linear_cka(a, b, center=True),
        "procrustes_centered": procrustes_alignment(a, b, center=True),
    }
    # centered offdiag 单独补算，避免上面只给 paired mean 留下不完整字段。
    ac = F.normalize(a - a.mean(0, keepdim=True), dim=-1, eps=1e-12)
    bc = F.normalize(b - b.mean(0, keepdim=True), dim=-1, eps=1e-12)
    cc = ac @ bc.t()
    cdiag = cc.diagonal()
    coff = (cc.sum() - cdiag.sum()) / float(n * (n - 1))
    out["cosine_centered"]["offdiag_cos_mean"] = _safe_float(coff)
    out["cosine_centered"]["margin"] = _safe_float(cdiag.mean() - coff)

    k = int(permutations)
    if k > 0:
        gen = torch.Generator().manual_seed(int(seed))
        perm_cos: list[float] = []
        perm_cka: list[float] = []
        perm_proc: list[float] = []
        for _ in range(k):
            perm = torch.randperm(n, generator=gen)
            bp = b[perm]
            perm_cos.append(float((an * F.normalize(bp, dim=-1, eps=1e-12)).sum(dim=-1).mean()))
            cka_p = linear_cka(a, bp, center=True)
            if cka_p is not None:
                perm_cka.append(cka_p)
            proc_p = procrustes_alignment(a, bp, center=True).get("alignment")
            if proc_p is not None:
                perm_proc.append(float(proc_p))
        out["shuffled"] = {
            "permutations": k,
            "paired_cos_mean": _safe_float(torch.tensor(perm_cos).mean()) if perm_cos else None,
            "cka_centered_mean": _safe_float(torch.tensor(perm_cka).mean()) if perm_cka else None,
            "procrustes_alignment_mean": _safe_float(torch.tensor(perm_proc).mean()) if perm_proc else None,
        }
    return out


def caption_group_dispersion(groups: list[torch.Tensor]) -> dict[str, Any]:
    """多 caption 教师目标的组内/组间离散度（只读；groups 为 [K,d] 张量列表）。"""
    clean = [_f64(g) for g in groups if g is not None and g.ndim == 2 and g.size(0) >= 2]
    if not clean:
        return {"valid": False, "reason": "NO_GROUP_WITH_K_GE_2"}
    dims = {int(g.size(1)) for g in clean}
    if len(dims) != 1:
        return {"valid": False, "reason": "DIM_MISMATCH"}
    within_mse: list[torch.Tensor] = []
    within_cos: list[torch.Tensor] = []
    means: list[torch.Tensor] = []
    for g in clean:
        k = int(g.size(0))
        idx = torch.triu_indices(k, k, offset=1)
        diff = g[idx[0]] - g[idx[1]]
        within_mse.append(diff.square().mean())
        gn = F.normalize(g, dim=-1, eps=1e-12)
        within_cos.append((gn[idx[0]] * gn[idx[1]]).sum(dim=-1))
        means.append(g.mean(dim=0))
    within_cos_all = torch.cat(within_cos)
    m_stack = F.normalize(torch.stack(means, dim=0), dim=-1, eps=1e-12)
    g_count = int(m_stack.size(0))
    if g_count >= 2:
        midx = torch.triu_indices(g_count, g_count, offset=1)
        between_cos = (m_stack[midx[0]] * m_stack[midx[1]]).sum(dim=-1)
        between_mean = _safe_float(between_cos.mean())
    else:
        between_mean = None
    return {
        "valid": True,
        "n_groups": g_count,
        "k_mean": _safe_float(torch.tensor([float(g.size(0)) for g in clean]).mean()),
        "dim": int(clean[0].size(1)),
        "within_pair_mse_per_dim": _safe_float(torch.stack(within_mse).mean()),
        "within_pair_cos_mean": _safe_float(within_cos_all.mean()),
        "between_group_mean_cos": between_mean,
        "cos_gap_within_minus_between": _safe_float(
            within_cos_all.mean() - between_mean) if between_mean is not None else None,
    }


def _load_audit_model(ckpt: str | Path, device: torch.device):
    """加载 checkpoint 的在线部分用于只读前向；保留 fp32 target-mean buffers。"""
    from dev.common.ckpt import load_blob, restore_tok
    from model import MultimodalJEPA
    from model.config import config_from_checkpoint

    blob = load_blob(str(ckpt))
    raw_cfg = blob["cfg"]
    if dataclasses.is_dataclass(raw_cfg):
        raw_cfg = dataclasses.asdict(raw_cfg)
    cfg = config_from_checkpoint(raw_cfg)
    model = MultimodalJEPA(cfg, blob["vocab_size"])
    model.load_state_dict_for_restore(blob["model"])
    tokenizer = restore_tok(blob)
    model.eval()
    for attr in ("image_target", "text_target", "shared_target", "anchor_image", "anchor_text"):
        if getattr(model, attr, None) is not None:
            delattr(model, attr)
    state = blob.get("model") or {}
    buffers: dict[str, tuple[torch.Tensor, str]] = {}
    for name in ("rta_target_mean_image", "rta_target_mean_text", "rta_target_mean_count"):
        if name in state and torch.is_tensor(state[name]):
            src = state[name]
            buffers[name] = (src.detach().float().cpu(), str(src.dtype).replace("torch.", ""))
    model = model.to(device=device, dtype=torch.bfloat16 if device.type == "cuda" else torch.float32)
    model.eval()
    del blob
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()
    return model, cfg, tokenizer, buffers


def _audit_flags(cfg) -> dict[str, Any]:
    keys = (
        "dim",
        "semantic_pool_token",
        "semantic_pool_stopgrad_non_rta",
        "raw_teacher_mean_weight",
        "raw_teacher_mean_target_center",
        "raw_teacher_mean_target_center_window",
        "teacher_global_token",
        "freeze_vision",
        "freeze_text_tower",
    )
    out: dict[str, Any] = {}
    for key in keys:
        val = getattr(cfg, key, None)
        if isinstance(val, (bool, int, float, str)) or val is None:
            out[key] = val
    return out


def _require_siglip_frozen(cfg) -> None:
    if not bool(getattr(cfg, "freeze_vision", True)) or not bool(getattr(cfg, "freeze_text_tower", True)):
        raise RuntimeError(
            "只读审计假定冻结 SigLIP 教师塔（freeze_vision/freeze_text_tower=True）；"
            "当前 ckpt 不满足，不能用 online 塔代指 teacher target")


def _teacher_targets_from_batch(
    model,
    cfg,
    images: torch.Tensor,
    text_ids: torch.Tensor,
    *,
    pad_id: int,
    need_teacher: bool,
) -> dict[str, torch.Tensor | None]:
    """同一次在线前向中提取学生 token/SAP 与冻结教师 JL-LN target。"""
    captured: dict[str, torch.Tensor] = {}
    vision = getattr(getattr(model.image_online, "patch_embed", None), "vision", None)
    if vision is None and need_teacher:
        raise RuntimeError("image_online 缺少 SigLIP vision 子模块，无法捕获教师 pooler")

    def _hook(_mod, _inp, out):
        pool = getattr(out, "pooler_output", None)
        if pool is not None:
            captured["image_pool"] = pool.detach()

    handle = vision.register_forward_hook(_hook) if (vision is not None and need_teacher) else None
    try:
        with torch.no_grad():
            ctx = (torch.autocast("cuda", dtype=torch.bfloat16)
                   if images.device.type == "cuda" else contextlib.nullcontext())
            with ctx:
                z_i, valid_i = model.image_online(images)
                z_t, valid_t = model.text_online(text_ids, pad_id=pad_id)
                text_pool = None
                if need_teacher:
                    text_tower = getattr(getattr(model.text_online, "patch_embed", None), "text", None)
                    if text_tower is None:
                        raise RuntimeError("text_online 缺少 SigLIP text 子模块，无法捕获教师 pooler")
                    text_pool = text_tower(input_ids=text_ids, attention_mask=None).pooler_output.detach()
    finally:
        if handle is not None:
            handle.remove()

    g_i = g_t = None
    if need_teacher:
        if "image_pool" not in captured or text_pool is None:
            raise RuntimeError("未捕获到 image/text 教师 native pooler")
        proj = getattr(model, "teacher_global_proj", None)
        if proj is None:
            raise RuntimeError("teacher_global_token=True 但缺少 teacher_global_proj")
        d = int(cfg.dim)
        proj_f = proj.detach().float()
        with torch.no_grad():
            g_i = F.layer_norm(captured["image_pool"].float() @ proj_f.t(), (d,)).float()
            g_t = F.layer_norm(text_pool.float() @ proj_f.t(), (d,)).float()

    with torch.no_grad():
        stopgrad = bool(getattr(cfg, "semantic_pool_stopgrad_non_rta", False))
        sap_i = getattr(model.image_online, "_last_semantic_pool", None)
        sap_t = getattr(model.text_online, "_last_semantic_pool", None)
        if stopgrad:
            if sap_i is None or sap_t is None:
                raise RuntimeError(
                    "semantic_pool_stopgrad_non_rta=True 但 encoder 未产出 _last_semantic_pool")
            rta_i = sap_i.detach().float()
            rta_t = sap_t.detach().float()
            rta_rule = "last_semantic_pool"
        else:
            zif = z_i.detach().float()
            ztf = z_t.detach().float()
            rta_i = _masked_token_mean(zif, valid_i)
            rta_t = _masked_token_mean(ztf, valid_t)
            rta_rule = "masked_token_mean"
        zi = z_i.detach().float()
        zt = z_t.detach().float()
        res_i = _masked_residual_rms_profile(zi, valid_i)
        res_t = _masked_residual_rms_profile(zt, valid_t)
        full_i = _masked_token_mean(zi, valid_i)
        full_t = _masked_token_mean(zt, valid_t)
    return {
        "rta_i": rta_i.cpu(),
        "rta_t": rta_t.cpu(),
        "sap_i": sap_i.detach().float().cpu() if sap_i is not None else None,
        "sap_t": sap_t.detach().float().cpu() if sap_t is not None else None,
        "res_i": res_i.cpu(),
        "res_t": res_t.cpu(),
        "full_i": full_i.cpu(),
        "full_t": full_t.cpu(),
        "g_i": g_i.cpu() if g_i is not None else None,
        "g_t": g_t.cpu() if g_t is not None else None,
        "valid_pair": (valid_i.any(dim=1) & valid_t.any(dim=1)).detach().cpu().bool(),
        "rta_rule": rta_rule,
    }


def _masked_token_mean(x: torch.Tensor, valid: torch.Tensor) -> torch.Tensor:
    weights = valid.unsqueeze(-1).to(dtype=x.dtype)
    return (x * weights).sum(dim=1) / weights.sum(dim=1).clamp_min(1.0)


def _masked_residual_rms_profile(z: torch.Tensor, valid: torch.Tensor) -> torch.Tensor:
    """残差 token 逐样本 RMS 剖面 [B,d]。

    ``z - z.mean(token_dim)`` 每个样本零和，直接 token-mean 池化恒为 0；
    这里用有效 token 的逐维 RMS 作为只读描述量（不是潜向量本身）。
    """
    res = z - z.mean(dim=1, keepdim=True)
    weights = valid.unsqueeze(-1).to(dtype=res.dtype)
    denom = weights.sum(dim=1).clamp_min(1.0)
    ms = (res.square() * weights).sum(dim=1) / denom
    return ms.clamp_min(0.0).sqrt()


def _iter_fixed_eval_batches(eval_pt: str | Path, batch_size: int, limit: int, device: torch.device):
    from dev.common.eval_set import load_fixed_eval

    images, text_ids, captions, meta = load_fixed_eval(str(eval_pt))
    total = int(images.size(0))
    n = total if int(limit) <= 0 else min(total, int(limit))
    if int(batch_size) < 1:
        raise ValueError("batch_size 必须 >= 1")
    for start in range(0, n, int(batch_size)):
        end = min(start + int(batch_size), n)
        img = images[start:end].float().to(device) / 255.0
        ids = text_ids[start:end].long().to(device)
        yield img, ids, captions[start:end], meta, total


def run_tgc_audit(
    ckpt: str | Path,
    eval_set: str | Path,
    *,
    batch_size: int = 64,
    limit: int = 0,
    device: str | torch.device | None = "auto",
) -> dict[str, Any]:
    dev = _resolve_device(device)
    model, cfg, tokenizer, buffers = _load_audit_model(ckpt, dev)
    flags = _audit_flags(cfg)
    out: dict[str, Any] = {
        "audit": "tgc_rta_decomposition",
        "read_only": True,
        "ckpt": str(ckpt),
        "eval_set": str(eval_set),
        "device": str(dev),
        "config": flags,
        "buffer_present": {
            "image": "rta_target_mean_image" in buffers,
            "text": "rta_target_mean_text" in buffers,
            "count": "rta_target_mean_count" in buffers,
        },
    }
    if not bool(getattr(cfg, "teacher_global_token", False)):
        out.update({"applicable": False, "reason": "teacher_global_token=false，无 JL-LN teacher target"})
        return out
    rtm_w = float(getattr(cfg, "raw_teacher_mean_weight", 0.0) or 0.0)
    tc_cfg = bool(getattr(cfg, "raw_teacher_mean_target_center", False))
    target_center_active = ("rta_target_mean_image" in buffers and "rta_target_mean_text" in buffers)
    out["applicable"] = True
    out["tgc_rta_weight"] = rtm_w
    out["target_center_config"] = tc_cfg
    out["target_center_buffer_active"] = bool(target_center_active)
    _require_siglip_frozen(cfg)

    pad_id = int(getattr(tokenizer, "pad_id", 0)) if tokenizer is not None else 0
    keys = ("rta_i", "rta_t", "g_i", "g_t", "res_i", "res_t")
    collected: dict[str, list[torch.Tensor]] = {k: [] for k in keys}
    meta: dict[str, Any] = {}
    total_available = 0
    captions_all: list[str] = []
    for img, ids, captions, meta, total in _iter_fixed_eval_batches(eval_set, batch_size, limit, dev):
        total_available = total
        if tokenizer is None and meta.get("pad_id") is not None:
            pad_id = int(meta["pad_id"])
        batch = _teacher_targets_from_batch(model, cfg, img, ids, pad_id=pad_id, need_teacher=True)
        mask = batch["valid_pair"]
        if not bool(mask.any()):
            continue
        for key in keys:
            val = batch.get(key)
            if val is None:
                raise RuntimeError(f"batch 缺少 {key}")
            collected[key].append(val[mask])
        captions_all.extend(list(captions))
    tensors = {k: torch.cat(v, dim=0) if v else torch.empty(0) for k, v in collected.items()}
    n_valid = int(tensors["rta_i"].size(0))
    out["n_samples"] = n_valid
    out["n_available"] = total_available
    out["eval_meta"] = {k: meta.get(k) for k in ("samples", "split", "seed", "image_size", "text_len") if k in meta}
    out["student_rta_rule"] = (
        "last_semantic_pool" if bool(getattr(cfg, "semantic_pool_stopgrad_non_rta", False))
        else "masked_token_mean")
    if n_valid < 2:
        out.update({"valid": False, "reason": "N_VALID_LT_2"})
        return out

    mu_i = buffers.get("rta_target_mean_image", (None, None))[0] if target_center_active else None
    mu_t = buffers.get("rta_target_mean_text", (None, None))[0] if target_center_active else None
    mu_i_dtype = buffers.get("rta_target_mean_image", (None, None))[1] if target_center_active else None
    mu_t_dtype = buffers.get("rta_target_mean_text", (None, None))[1] if target_center_active else None
    count_buf = buffers.get("rta_target_mean_count", (None, None))[0]
    count_val = _safe_float(count_buf) if count_buf is not None else None
    g_i_bar = _f64(tensors["g_i"]).mean(dim=0)
    g_t_bar = _f64(tensors["g_t"]).mean(dim=0)
    out["buffer"] = {
        "image": buffer_alignment(mu_i, g_i_bar, count=count_val, dtype=mu_i_dtype),
        "text": buffer_alignment(mu_t, g_t_bar, count=count_val, dtype=mu_t_dtype),
    }
    out["modalities"] = {}
    for name, s_key, g_key, mu, mu_dtype in (
        ("image", "rta_i", "g_i", mu_i, mu_i_dtype),
        ("text", "rta_t", "g_t", mu_t, mu_t_dtype),
    ):
        dec = tgc_decomposition(tensors[s_key], tensors[g_key], mu if target_center_active else None)
        dec["buffer"] = buffer_alignment(mu, _f64(tensors[g_key]).mean(dim=0),
                                         count=count_val, dtype=mu_dtype)
        out["modalities"][name] = dec
    out["valid"] = True
    return out


def _collect_channels(
    model,
    cfg,
    eval_set: str | Path,
    *,
    tokenizer=None,
    batch_size: int,
    limit: int,
    device: torch.device,
    need_teacher: bool,
) -> tuple[dict[str, torch.Tensor], dict[str, Any], list[str]]:
    keys = ("sap_i", "sap_t", "res_i", "res_t", "full_i", "full_t")
    if need_teacher:
        keys += ("g_i", "g_t")
    collected: dict[str, list[torch.Tensor]] = {k: [] for k in keys}
    meta: dict[str, Any] = {}
    total_available = 0
    captions_all: list[str] = []
    pad_id = int(getattr(tokenizer, "pad_id", 0)) if tokenizer is not None else 0
    for img, ids, captions, meta, total in _iter_fixed_eval_batches(eval_set, batch_size, limit, device):
        total_available = total
        if tokenizer is None and meta.get("pad_id") is not None:
            pad_id = int(meta["pad_id"])
        batch = _teacher_targets_from_batch(model, cfg, img, ids, pad_id=pad_id, need_teacher=need_teacher)
        mask = batch["valid_pair"]
        if not bool(mask.any()):
            continue
        for key in keys:
            val = batch.get(key)
            if val is None:
                continue
            collected[key].append(val[mask])
        captions_all.extend(list(captions))
    meta["n_available"] = total_available
    tensors = {k: torch.cat(v, dim=0) if v else torch.empty(0) for k, v in collected.items()}
    return tensors, meta, captions_all


def run_image_text_audit(
    ckpt: str | Path,
    eval_set: str | Path,
    *,
    batch_size: int = 64,
    limit: int = 0,
    device: str | torch.device | None = "auto",
    caption_groups: str | Path | None = None,
    permutations: int = 4,
    seed: int = 0,
) -> dict[str, Any]:
    dev = _resolve_device(device)
    model, cfg, tokenizer, buffers = _load_audit_model(ckpt, dev)
    flags = _audit_flags(cfg)
    out: dict[str, Any] = {
        "audit": "image_text_alignment_geometry",
        "read_only": True,
        "ckpt": str(ckpt),
        "eval_set": str(eval_set),
        "device": str(dev),
        "config": flags,
        "geometry_scope": "paired rows; all statistics are descriptive, not convergence proof",
    }
    _require_siglip_frozen(cfg)
    teacher_available = bool(getattr(cfg, "teacher_global_token", False))
    out["teacher_available"] = teacher_available
    if not teacher_available:
        out["teacher_note"] = "teacher_global_token=false；跳过 JL-LN teacher target 几何，仅审计学生通道"

    tensors, meta, captions = _collect_channels(
        model, cfg, eval_set, tokenizer=tokenizer, batch_size=batch_size, limit=limit, device=dev,
        need_teacher=teacher_available,
    )
    out["n_samples"] = int(tensors["res_i"].size(0)) if tensors.get("res_i") is not None else 0
    out["n_available"] = int(meta.get("n_available", 0))
    out["eval_meta"] = {k: meta.get(k) for k in ("samples", "split", "seed", "image_size", "text_len") if k in meta}
    out["n_captions"] = len(captions)
    if out["n_samples"] < 2:
        out.update({"valid": False, "reason": "N_VALID_LT_2"})
        return out
    out["valid"] = True
    out["student_channel_rule"] = (
        "semantic_pool_last" if bool(getattr(cfg, "semantic_pool_stopgrad_non_rta", False))
        else "masked_token_mean")
    if bool(getattr(cfg, "semantic_pool_stopgrad_non_rta", False)):
        out["channel_rule_note"] = (
            "stopgrad_non_rta=true 时，非 RTA 损失看到的语义均值通道是 detached；"
            "RTA 使用 attached _last_semantic_pool；residual=z-mean(z) 为另一通道")

    channels: dict[str, dict[str, torch.Tensor]] = {}
    if teacher_available and tensors.get("g_i") is not None and tensors.get("g_i", torch.empty(0)).size(0) > 0:
        channels["teacher"] = {"image": tensors["g_i"], "text": tensors["g_t"]}
    if tensors.get("sap_i", torch.empty(0)).size(0) > 0 and tensors.get("sap_t", torch.empty(0)).size(0) > 0:
        channels["sap_semantic_channel"] = {"image": tensors["sap_i"], "text": tensors["sap_t"]}
    if tensors.get("res_i", torch.empty(0)).size(0) > 0 and tensors.get("res_t", torch.empty(0)).size(0) > 0:
        channels["residual_rms_profile"] = {"image": tensors["res_i"], "text": tensors["res_t"]}
    if tensors.get("full_i", torch.empty(0)).size(0) > 0 and tensors.get("full_t", torch.empty(0)).size(0) > 0:
        channels["token_mean_full"] = {"image": tensors["full_i"], "text": tensors["full_t"]}

    out["residual_channel_note"] = (
        "residual=z-mean(z) 每个样本零和，直接 token-mean 池化恒为 0；"
        "residual_rms_profile 是逐样本有效 token 的逐维 RMS 描述量，不是潜向量")
    out["channels"] = {}
    for name, pair in channels.items():
        out["channels"][name] = paired_geometry_report(
            pair["image"], pair["text"], permutations=permutations, seed=seed,
        )
    # 通道能量与相互几何：帮助判断共享/源信息主要落在哪个通道。
    energy: dict[str, Any] = {}
    if "sap_i" in tensors and tensors["sap_i"].size(0) > 0 and "res_i" in tensors and tensors["res_i"].size(0) > 0:
        sap_i = _f64(tensors["sap_i"])
        sap_t = _f64(tensors["sap_t"])
        res_i = _f64(tensors["res_i"])
        res_t = _f64(tensors["res_t"])
        sap_e = (sap_i.square().mean(dim=-1) + sap_t.square().mean(dim=-1)).mean()
        res_e = (res_i.square().mean(dim=-1) + res_t.square().mean(dim=-1)).mean()
        energy = {
            "sap_rms": _safe_float(torch.sqrt(sap_e)),
            "residual_token_rms": _safe_float(torch.sqrt(res_e)),
            "residual_to_sap_rms_ratio": _safe_div(
                _safe_float(torch.sqrt(res_e)), _safe_float(torch.sqrt(sap_e))),
            "sap_energy_share": _safe_div(_safe_float(sap_e), _safe_float(sap_e + res_e)),
            "sap_residual_profile_cos_mean_image": _mean_row_cos(sap_i, res_i),
            "sap_residual_profile_cos_mean_text": _mean_row_cos(sap_t, res_t),
        }
    out["channel_energy"] = energy

    if caption_groups:
        path = Path(str(caption_groups))
        blob = torch.load(path, map_location="cpu", weights_only=False)
        if isinstance(blob, dict):
            raw = blob.get("text_ids", blob.get("groups"))
        else:
            raw = blob
        if raw is None:
            out["caption_group_dispersion"] = {"valid": False, "reason": "NO_text_ids_IN_FILE"}
        else:
            if torch.is_tensor(raw) and raw.ndim == 3:
                groups_ids = [raw[i] for i in range(int(raw.size(0)))]
            elif isinstance(raw, (list, tuple)):
                groups_ids = list(raw)
            else:
                raise ValueError("caption_groups 需要 [G,K,L] 张量或 list[[K,L]]")
            text_tower = getattr(getattr(model.text_online, "patch_embed", None), "text", None)
            proj = getattr(model, "teacher_global_proj", None)
            if text_tower is None or proj is None:
                out["caption_group_dispersion"] = {"valid": False, "reason": "TEACHER_TOWER_OR_PROJ_MISSING"}
            else:
                d = int(cfg.dim)
                proj_f = proj.detach().float()
                flat_ids = torch.cat([ids.long().reshape(-1, ids.size(-1)) for ids in groups_ids], dim=0).to(dev)
                g_flat = []
                with torch.no_grad():
                    for start in range(0, int(flat_ids.size(0)), int(batch_size)):
                        ids_b = flat_ids[start:start + int(batch_size)]
                        ctx = (torch.autocast("cuda", dtype=torch.bfloat16)
                               if dev.type == "cuda" else contextlib.nullcontext())
                        with ctx:
                            pool = text_tower(input_ids=ids_b, attention_mask=None).pooler_output.float()
                        g_flat.append(F.layer_norm(pool @ proj_f.t(), (d,)).cpu())
                g_flat_all = torch.cat(g_flat, dim=0)
                groups_g = []
                pos = 0
                for ids in groups_ids:
                    k = int(ids.reshape(-1, ids.size(-1)).size(0))
                    groups_g.append(g_flat_all[pos:pos + k])
                    pos += k
                out["caption_group_dispersion"] = caption_group_dispersion(groups_g)
    return out


def self_test() -> dict[str, Any]:
    """纯函数 CPU 自检：分解恒等式、buffer 对齐、几何/Procrustes/多 caption 离散。"""
    checks: dict[str, bool] = {}

    def _val(d: dict[str, Any], key: str, default: float = 0.0) -> float:
        v = d.get(key)
        return float(default if v is None else v)

    gen = torch.Generator().manual_seed(7)
    n, d = 32, 16
    target = torch.randn(n, d, generator=gen)
    noise = 0.05 * torch.randn(n, d, generator=gen)
    student = target + noise
    mu = target.mean(dim=0) + 0.1 * torch.randn(d, generator=gen)
    dec = tgc_decomposition(student, target, mu)
    checks["decomp_valid"] = bool(dec["valid"])
    checks["decomp_identity"] = dec["effective_identity_error"] is not None and float(dec["effective_identity_error"]) < 1e-10
    checks["decomp_shares_sum"] = abs(_val(dec, "effective_mean_share") + _val(dec, "effective_within_share") - 1.0) < 1e-10
    # 只平移目标均值：within 项不变，mean 项变化。
    dec0 = tgc_decomposition(student, target, None)
    checks["decomp_within_invariant_to_center"] = abs(
        _val(dec0, "effective_within_term") - _val(dec, "effective_within_term")) < 1e-10
    buf = buffer_alignment(mu, target.mean(dim=0), count=123.0, dtype="float32")
    checks["buffer_valid"] = bool(buf["present"] and buf["mu_cohort_cosine"] is not None)
    checks["buffer_lag_nonnegative"] = _val(buf, "lag_l2", -1.0) >= 0.0

    # 对齐报告：相关配对 vs 打乱对照
    x = torch.randn(24, 12, generator=gen)
    y = x @ (torch.eye(12) + 0.1 * torch.randn(12, 12, generator=gen)) + 0.05 * torch.randn(24, 12, generator=gen)
    rep = paired_geometry_report(x, y, permutations=2, seed=11)
    checks["geometry_valid"] = bool(rep["valid"])
    checks["geometry_cka_high"] = _val(rep, "cka_centered") > 0.5
    checks["geometry_cka_above_shuffle"] = (
        _val(rep, "cka_centered") > _val(rep.get("shuffled", {}), "cka_centered_mean"))
    proc = procrustes_alignment(x, y, center=True)
    checks["procrustes_valid"] = bool(proc["valid"])
    checks["procrustes_alignment_positive"] = _val(proc, "alignment") > 0.3

    groups = [
        torch.randn(5, 12, generator=gen) * 0.1 + torch.tensor([10.0] + [0.0] * 11),
        torch.randn(4, 12, generator=gen) * 0.1 + torch.tensor([-10.0] + [0.0] * 11),
    ]
    disp = caption_group_dispersion(groups)
    checks["caption_dispersion_valid"] = bool(disp["valid"])
    checks["caption_within_cos_high"] = _val(disp, "within_pair_cos_mean") > 0.9
    checks["caption_gap_positive"] = _val(disp, "cos_gap_within_minus_between") > 0.9
    return {"ok": bool(all(checks.values())), "checks": checks}
