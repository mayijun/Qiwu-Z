"""Prediction-residual diagnostics shared by read-only JEPA probes.

所有函数只处理已经 detached 的有限残差，不建立训练损失、不读取或写入
M̄，也不把 token 行当作独立序列样本。对角白化采用 leave-one-window-out：
校准窗口与评分窗口必须分离；同一批残差既估尺度又评分会机械地得到 d。
"""

from __future__ import annotations

import math

import torch
import torch.nn.functional as F

from dev.common.stats import covariance_spectrum


def _as_bool(valid, shape, device):
    if valid is None:
        return torch.ones(shape, dtype=torch.bool, device=device)
    mask = valid.to(device=device, dtype=torch.bool)
    if mask.shape != shape:
        raise ValueError(f"valid shape {tuple(mask.shape)} != {tuple(shape)}")
    return mask


def residual_rows(pred, target, valid=None, sequence_valid=None):
    """展开有效查询位，返回归一化残差、逐位余弦能量和 batch 行号。

    ``r = normalize(target) - normalize(pred)`` 只用于二阶/方向诊断；
    ``energy = 1 - cosine_similarity(pred, target)`` 与现行 cosine JEPA
    同口径。零向量处两者不保证满足 ``energy = ||r||²/2``，因此不混称。
    """
    if pred.shape != target.shape or pred.ndim != 3:
        raise ValueError("pred/target 必须同为 [B,L,d]")
    b, length, d = pred.shape
    mask = _as_bool(valid, (b, length), pred.device)
    p = pred.detach().float()
    y = target.detach().float()
    cosine = F.cosine_similarity(p, y, dim=-1)
    p_unit = F.normalize(p, dim=-1, eps=1e-8)
    y_unit = F.normalize(y, dim=-1, eps=1e-8)
    r = (y_unit - p_unit)[mask]
    energy = (1.0 - cosine)[mask]
    batch_ids = torch.arange(b, device=pred.device)[:, None].expand(b, length)[mask]
    positions = torch.arange(length, device=pred.device)[None, :].expand(b, length)[mask]
    length_mask = valid if sequence_valid is None else _as_bool(
        sequence_valid, (b, length), pred.device)
    valid_lengths = length_mask.sum(dim=1).detach().cpu() if length_mask is not None else None
    if r.numel() == 0:
        r = r.reshape(0, d)
    return {
        "r": r.cpu(),
        "energy": energy.cpu(),
        "batch_ids": batch_ids.cpu(),
        "positions": positions.cpu(),
        "valid_lengths": valid_lengths,
        "n_rows": int(r.shape[0]),
        "d": int(d),
        "nonfinite": not bool(torch.isfinite(r).all().item()
                              and torch.isfinite(energy).all().item()),
    }


def pooled_sequence_rows(pred, target, valid=None):
    """按查询 mask 做等权 token 均值，返回非空序列的 pooled 行。"""
    b, length, d = pred.shape
    mask = _as_bool(valid, (b, length), pred.device)
    p = pred.detach().float()
    y = target.detach().float()
    w = mask.unsqueeze(-1).to(p.dtype)
    counts = mask.sum(dim=1)
    good = counts > 0
    denom = counts.clamp_min(1).to(p.dtype).unsqueeze(-1)
    p_pool = (p * w).sum(dim=1) / denom
    y_pool = (y * w).sum(dim=1) / denom
    return p_pool[good].cpu(), y_pool[good].cpu()


def target_swap_summary(pred_pool, target_pool, *, permutations=20, seed=277):
    """全局目标置换的 pooled 余弦距离零分布；不是审核过的语义硬负例。"""
    p = pred_pool.double()
    y = target_pool.double()
    n = int(p.shape[0])
    base = {"n_sequences": n, "permutations": int(permutations)}
    if n < 2:
        return {**base, "valid": False, "reason": "N_SEQUENCES_LT_2"}
    own = 1.0 - F.cosine_similarity(p, y, dim=-1)
    generator = torch.Generator(device="cpu").manual_seed(int(seed))
    null_means = []
    for _ in range(int(permutations)):
        order = torch.randperm(n, generator=generator)
        null = 1.0 - F.cosine_similarity(p, y[order], dim=-1)
        null_means.append(float(null.mean()))
    null_mean = sum(null_means) / len(null_means)
    own_mean = float(own.mean())
    return {
        **base,
        "valid": True,
        "own_cosine_distance": own_mean,
        "permuted_target_cosine_distance_mean": null_mean,
        "permuted_target_cosine_distance_min": min(null_means),
        "permuted_target_cosine_distance_max": max(null_means),
        "null_minus_own": null_mean - own_mean,
        "boundary": "global target permutation; length/domain and other nuisance not controlled",
    }


def fit_diagonal_noise(rows, *, ridge=0.1, floor=1e-6):
    """跨校准行拟合未中心化逐坐标二阶矩，并向各维均值收缩。"""
    x = rows.double()
    n, d = x.shape
    if n < 1:
        return None, {"valid": False, "reason": "EMPTY_CALIBRATION"}
    if not bool(torch.isfinite(x).all()):
        return None, {"valid": False, "reason": "NON_FINITE"}
    if not 0.0 <= float(ridge) < 1.0:
        raise ValueError("ridge 必须在 [0,1)")
    if float(floor) < 0.0:
        raise ValueError("floor 必须非负")
    raw = x.square().mean(dim=0)
    reference = float(raw.mean())
    if not math.isfinite(reference) or reference <= torch.finfo(raw.dtype).tiny:
        return None, {"valid": False, "reason": "ZERO_OR_NONFINITE_ENERGY"}
    shrunk = (1.0 - float(ridge)) * raw + float(ridge) * reference
    # 即使显式 floor=0，也保留相对 eps 的数值下限，避免 0 方差除法/溢出。
    effective_floor = max(float(floor), torch.finfo(raw.dtype).eps)
    scales = shrunk.clamp_min(effective_floor * reference)
    return scales, {
        "valid": True,
        "n_calibration_rows": n,
        "d": d,
        "ridge": float(ridge),
        "floor_relative_to_mean_requested": float(floor),
        "floor_relative_to_mean_effective": effective_floor,
        "raw_mean_second_moment": reference,
        "effective_min_scale": float(scales.min()),
        "effective_max_scale": float(scales.max()),
    }


def whiten_scores(rows, scales):
    x = rows.double()
    s = (x.square() / scales.unsqueeze(0)).sum(dim=1)
    if not bool(torch.isfinite(s).all()):
        return {"valid": False, "reason": "NON_FINITE_WHITENED_SCORE",
                "n_rows": int(x.shape[0]), "d": int(x.shape[1])}
    return {
        "valid": True,
        "n_rows": int(x.shape[0]),
        "d": int(x.shape[1]),
        "score_mean": float(s.mean()),
        "score_median": float(s.median()),
        "score_p90": float(torch.quantile(s, 0.9)),
        "excess_over_d_mean": float(s.mean() - x.shape[1]),
        "excess_over_d_median": float(s.median() - x.shape[1]),
        "note": "d 只是高斯且尺度正确时的参考中心，不是本数据的卡方 p 值",
    }


def cross_window_whitening(windows, *, ridge=0.1, floor=1e-6):
    """每个 window 轮流作评分集，其余 window 拟合对角尺度。

    window 通常是一个 microbatch/评估批次。token 数只报告为行数，不能
    当作独立样本数；只有一个 window 时拒绝执行，避免同窗自确认。
    """
    valid_windows = [(i, w) for i, w in enumerate(windows)
                     if int(w.get("n_rows", 0)) > 0]
    if len(valid_windows) < 2:
        return {"valid": False, "reason": "NEED_AT_LEAST_2_NONEMPTY_WINDOWS",
                "n_nonempty_windows": len(valid_windows)}
    folds = []
    for test_index, (original_index, test) in enumerate(valid_windows):
        train = torch.cat([w["r"] for j, (_, w) in enumerate(valid_windows)
                           if j != test_index], dim=0)
        scales, fit_info = fit_diagonal_noise(train, ridge=ridge, floor=floor)
        if scales is None:
            folds.append({"window": test.get("window", original_index), **fit_info})
            continue
        score = whiten_scores(test["r"], scales)
        folds.append({"window": test.get("window", original_index), **fit_info, **score})
    scored = [f for f in folds if f.get("score_mean") is not None]
    if not scored:
        return {"valid": False, "reason": "NO_VALID_HELDOUT_FOLD", "folds": folds}
    excess = [f["excess_over_d_mean"] for f in scored]
    return {
        "valid": True,
        "n_windows": len(valid_windows),
        "n_scored_windows": len(scored),
        "mean_window_excess_over_d": sum(excess) / len(excess),
        "min_window_excess_over_d": min(excess),
        "max_window_excess_over_d": max(excess),
        "folds": folds,
        "calibration": "leave-one-window-out; diagonal uncentered second moment + scalar shrinkage",
        "independent_unit": "window; token rows are not independent sequences",
    }


def energy_by_window(windows):
    """空查询 window 返回 None，不用 NaN 或伪零能量占位。"""
    values = []
    for w in windows:
        energy = w["energy"]
        values.append(None if energy.numel() == 0 else float(energy.double().mean()))
    return values


def energy_summary(windows):
    values = energy_by_window(windows)
    finite = [v for v in values if v is not None and math.isfinite(v)]
    all_energy = (torch.cat([w["energy"] for w in windows if w["energy"].numel()])
                  if any(w["energy"].numel() for w in windows) else None)
    return {
        "valid": bool(finite) and len(finite) == len(
            [v for v in values if v is not None]),
        "reason": None if finite else "EMPTY",
        "n_windows": len(values),
        "n_nonempty_windows": sum(v is not None for v in values),
        "mean_window_energy": sum(finite) / len(finite) if finite else None,
        "window_energy": values,
        "mean_token_cosine_distance_pooled_for_reference": (
            float(all_energy.double().mean()) if all_energy is not None else None),
    }


def reducibility(first, last, *, eps=1e-12):
    """按 window 编号配对相同查询的少/多上下文能量，跳过空 window。"""
    e0 = energy_by_window(first)
    e1 = energy_by_window(last)
    n = min(len(e0), len(e1))
    if n == 0:
        return {"valid": False, "reason": "EMPTY"}
    e0, e1 = e0[:n], e1[:n]
    window_ids = [first[i].get("window", i) for i in range(n)]
    pairs = []
    for i, (a, b) in enumerate(zip(e0, e1)):
        if a is None or b is None:
            continue
        if not (math.isfinite(a) and math.isfinite(b)):
            return {"valid": False, "reason": "NON_FINITE", "window": window_ids[i]}
        pairs.append((i, a, b))
    if not pairs:
        return {"valid": False, "reason": "NO_PAIRED_NONEMPTY_WINDOWS",
                "n_windows": n}
    mean0 = sum(a for _, a, _ in pairs) / len(pairs)
    mean1 = sum(b for _, _, b in pairs) / len(pairs)
    if mean0 <= eps:
        return {"valid": False, "reason": "ZERO_LESS_CONTEXT_ENERGY",
                "less_energy": mean0, "more_energy": mean1}
    rho = 1.0 - mean1 / mean0
    window_rho = []
    for a, b in zip(e0, e1):
        if a is None or b is None or a <= eps:
            window_rho.append(None)
        else:
            window_rho.append(1.0 - b / a)
    comparable = [v for v in window_rho if v is not None]
    return {
        "valid": True,
        "n_windows": n,
        "n_paired_windows": len(pairs),
        "window_ids": window_ids,
        "less_context_energy": mean0,
        "more_context_energy": mean1,
        "delta_more_minus_less": mean1 - mean0,
        "rho": rho,
        "window_rho": window_rho,
        "improved_windows": sum(v > 0 for v in comparable),
        "comparable_windows": len(comparable),
        "paired_queries": True,
        "boundary": "rho>0 只是该固定模型/查询协议下的上下文可约性，不是普遍 aleatoric 估计",
    }


def _top_subspace(rows, k):
    x = rows.double()
    n, d = x.shape
    gram = x.t() @ x / max(n, 1)
    gram = 0.5 * (gram + gram.t())
    values, vectors = torch.linalg.eigh(gram)
    values = values.flip(0).clamp_min(0)
    vectors = vectors.flip(1)
    return vectors[:, :k], values


def spectral_summary(windows, *, k=8):
    """报告各 window 残差二阶谱及跨 window 主子空间重叠。

    重叠为 ``||U_i^T U_j||_F² / k``；随机独立 k 维子空间的参照约为
    ``k/d``。该参照不是显著性检验，且未扣除共同均值/长度等 nuisance。
    """
    nonempty = [w for w in windows if int(w.get("n_rows", 0)) > 0]
    if not nonempty:
        return {"valid": False, "reason": "EMPTY"}
    d = int(nonempty[0]["d"])
    k = int(k)
    if k <= 0:
        return {"valid": False, "reason": "SPECTRAL_K_DISABLED", "d": d}
    k_eff = min(k, d, min(int(w["n_rows"]) for w in nonempty))
    spectra = []
    subs = []
    for w in nonempty:
        n = int(w["n_rows"])
        c = w["r"].double().t() @ w["r"].double()
        spectrum = covariance_spectrum(c, n)
        mean_r = w["r"].double().mean(dim=0)
        spectra.append({
            "n_rows": n,
            "spectrum": spectrum,
            "residual_mean_l2": float(mean_r.norm()),
            "residual_mean_energy_fraction": float(
                mean_r.square().sum() / w["r"].double().square().sum().clamp_min(1e-30)),
        })
    if k_eff < 1:
        return {"valid": False, "reason": "NO_POSITIVE_RANK", "windows": spectra}
    rank_deficient = [int(w["n_rows"]) < k for w in nonempty]
    for w in nonempty:
        u, values = _top_subspace(w["r"], k_eff)
        subs.append(u)
    overlaps = []
    pair_detail = []
    for i in range(len(subs)):
        for j in range(i + 1, len(subs)):
            overlap = float((subs[i].t() @ subs[j]).square().sum() / k_eff)
            overlaps.append(overlap)
            pair_detail.append({"i": i, "j": j, "overlap": overlap})
    return {
        "valid": True,
        "k_requested": k,
        "k_effective": k_eff,
        "d": d,
        "random_subspace_reference_k_over_d": k_eff / d,
        "windows_with_n_rows_lt_k_requested": sum(rank_deficient),
        "mean_pair_overlap": sum(overlaps) / len(overlaps) if overlaps else None,
        "min_pair_overlap": min(overlaps) if overlaps else None,
        "max_pair_overlap": max(overlaps) if overlaps else None,
        "pairs": pair_detail,
        "windows": spectra,
        "boundary": "uncentered second moment; token rank cap n and no independent-sample guarantee",
    }


def quadrant_counts(white, reduction, *, rho_eps=0.0):
    """按 window 描述性划分惊奇×可约性；不声称统计显著或值得训练。"""
    if not white.get("valid") or not reduction.get("valid"):
        return {"valid": False, "reason": "MISSING_WHITENING_OR_REDUCIBILITY"}
    s_by_window = {f["window"]: f.get("excess_over_d_mean")
                   for f in white.get("folds", []) if f.get("score_mean") is not None}
    rho_by_window = reduction.get("window_rho", [])
    window_ids = reduction.get("window_ids", list(range(len(rho_by_window))))
    counts = {"learnable_surprise": 0, "noise_like_surprise": 0,
              "uncovered_low_surprise": 0, "explained_low_surprise": 0}
    used = 0
    for window_id, rho in zip(window_ids, rho_by_window):
        s = s_by_window.get(window_id)
        if s is None or rho is None:
            continue
        used += 1
        high_s = s > 0.0
        reducible = rho > float(rho_eps)
        if high_s and reducible:
            counts["learnable_surprise"] += 1
        elif high_s and not reducible:
            counts["noise_like_surprise"] += 1
        elif not high_s and reducible:
            counts["uncovered_low_surprise"] += 1
        else:
            counts["explained_low_surprise"] += 1
    return {"valid": used > 0, "n_windows": used, "counts": counts,
            "thresholds": {"white_excess_over_d": 0.0, "rho": float(rho_eps)},
            "boundary": "descriptive window counts, not significance tests or memory-write authorization"}
