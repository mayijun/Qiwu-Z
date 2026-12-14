"""Cross-split calibration and length strata for prediction residuals.

只做离线、float64 的诊断统计。三种二阶模型：

* ``scalar``: ``v I``，v 为全部坐标的平均未中心化二阶矩；
* ``diag``: 逐坐标 v_j，向坐标均值收缩；
* ``lowrank_diag``: ``V + U diag(lambda) U^T``，top-k 主方向加对角残差。

``center=none`` 保留共同均值；``global`` 只在训练切片估计均值并应用到
测试切片；``sequence`` 在每条序列内部去均值，用于判断序列共模方向是否
造成重尾。序列内中心化后不再把 ``Q-d`` 当作满维噪声参考，也不把
``q+logdet`` 当作可与未中心化模型直接比较的完整高斯 NLL。
"""

from __future__ import annotations

import math

import torch


METHODS = ("scalar", "diag", "lowrank_diag")
CENTERS = ("none", "global", "sequence")


def _quantile_edges(values, q=(1 / 3, 2 / 3)):
    x = torch.tensor(sorted(float(v) for v in values), dtype=torch.float64)
    if x.numel() < 3 or torch.unique(x).numel() < 3:
        return None
    edges = torch.quantile(x, torch.tensor(q, dtype=torch.float64))
    if float(edges[0]) >= float(edges[1]):
        return None
    return [float(edges[0]), float(edges[1])]


def length_stratum(length, edges):
    if edges is None:
        return "all"
    value = float(length)
    if value <= edges[0]:
        return "short"
    if value <= edges[1]:
        return "middle"
    return "long"


def _transform_samples(samples, mode, *, mean=None, fit=False):
    """Return per-sample transformed rows; sequence centering drops n<2."""
    if mode not in CENTERS:
        raise ValueError(f"unknown center mode {mode}")
    if mode == "none":
        return [(s, s["r"].double()) for s in samples], None
    if mode == "global":
        if fit:
            rows = torch.cat([s["r"].double() for s in samples], dim=0)
            mean = rows.mean(dim=0)
        if mean is None:
            raise ValueError("global centering requires a fitted mean")
        return [(s, s["r"].double() - mean) for s in samples], {"mean": mean}
    if fit:
        pass
    transformed = []
    skipped = 0
    for sample in samples:
        x = sample["r"].double()
        if x.shape[0] < 2:
            skipped += 1
            continue
        transformed.append((sample, x - x.mean(dim=0, keepdim=True)))
    return transformed, {"skipped_singleton_sequences": skipped}


def _row_metadata(sample, x, q):
    n = int(x.shape[0])
    return {
        "sample_id": sample.get("sample_id"),
        "window": sample.get("window"),
        "length": sample.get("length"),
        "query_length": sample.get("query_length", n),
        "n_rows": n,
        "q_mean": float(q.mean()),
        "q_median": float(q.median()),
        "energy_mean": float(sample["energy"].double().mean()),
    }


def fit_covariance(rows, *, method="diag", rank=8, ridge=0.1, floor=1e-6):
    x = rows.double()
    n, d = x.shape
    if n < 1 or d < 1:
        return None, {"valid": False, "reason": "EMPTY"}
    if not bool(torch.isfinite(x).all()):
        return None, {"valid": False, "reason": "NON_FINITE"}
    if method not in METHODS:
        raise ValueError(f"unknown covariance method {method}")
    if not 0.0 <= ridge < 1.0:
        raise ValueError("ridge must be in [0,1)")
    if rank < 1:
        raise ValueError("rank must be positive")
    second = x.t() @ x / n
    second = 0.5 * (second + second.t())
    diagonal = second.diagonal().clamp_min(0)
    reference = float(diagonal.mean())
    if not math.isfinite(reference) or reference <= torch.finfo(torch.float64).tiny:
        return None, {"valid": False, "reason": "ZERO_ENERGY"}
    eps = max(float(floor), torch.finfo(torch.float64).eps)
    info = {
        "valid": True, "method": method, "n_rows": n, "d": d,
        "ridge": float(ridge), "rank_requested": int(rank),
        "reference_mean_diagonal": reference,
        "floor_effective_relative": eps,
    }
    if method == "scalar":
        v = torch.full((d,), reference, dtype=x.dtype)
        return {"method": method, "v": v, "u": None, "lam": None,
                "logdet": float(d * math.log(reference)), **info}, info

    v0 = (1.0 - ridge) * diagonal + ridge * reference
    if method == "diag":
        v = v0.clamp_min(eps * reference)
        logdet = float(torch.log(v).sum())
        return {"method": method, "v": v, "u": None, "lam": None,
                "logdet": logdet, **info}, info

    k = min(int(rank), d, max(n - 1, 1))
    values, vectors = torch.linalg.eigh(second)
    values = values.flip(0)[:k].clamp_min(eps * reference)
    u = vectors.flip(1)[:, :k]
    # Residual diagonal of S - U Lambda U^T.  It need not be exactly the
    # conditional variance; this is the standard POET/factor-style approximation.
    explained_diag = (u.square() * values.unsqueeze(0)).sum(dim=1)
    residual_diag = (diagonal - explained_diag).clamp_min(0)
    residual_reference = float(residual_diag.mean())
    if residual_reference <= torch.finfo(torch.float64).tiny:
        residual_reference = reference
    v = ((1.0 - ridge) * residual_diag + ridge * residual_reference)
    v = v.clamp_min(eps * reference)
    return {
        "method": method, "v": v, "u": u, "lam": values,
        **info,
        "rank_effective": k,
        "top_eigenvalues": [float(z) for z in values],
        "residual_diagonal_mean": float(v.mean()),
    }, info


def score_rows(x, estimator):
    """Return per-row quadratic forms and the model's constant logdet."""
    x = x.double()
    v = estimator["v"]
    base = (x.square() / v.unsqueeze(0)).sum(dim=1)
    if estimator["method"] != "lowrank_diag":
        return base, float(estimator["logdet"])
    u, lam = estimator["u"], estimator["lam"]
    xv = x / v.unsqueeze(0)
    a = xv @ u  # [n,k]
    m = torch.diag(1.0 / lam) + u.t() @ (u / v.unsqueeze(1))
    solved = torch.linalg.solve(m, a.t()).t()
    correction = (a * solved).sum(dim=1)
    q = base - correction
    sign, logdet_m = torch.linalg.slogdet(m)
    if int(sign) <= 0 or not bool(torch.isfinite(logdet_m)):
        raise RuntimeError("low-rank Woodbury matrix is not SPD")
    logdet_value = torch.log(v).sum() + torch.log(lam).sum() + logdet_m
    if not bool(torch.isfinite(logdet_value)):
        raise RuntimeError("low-rank log determinant is not finite")
    logdet = float(logdet_value)
    return q, logdet


def _summarize_scored(records, *, d, center, estimator):
    if not records:
        return {"valid": False, "reason": "NO_TEST_SEQUENCES"}
    q_token = torch.cat([r["q"] for r in records])
    q_seq = torch.tensor([r["meta"]["q_mean"] for r in records], dtype=torch.float64)
    lengths = torch.tensor([r["meta"]["length"] for r in records], dtype=torch.float64)
    nrows = torch.tensor([r["meta"]["n_rows"] for r in records], dtype=torch.float64)
    result = {
        "valid": bool(torch.isfinite(q_token).all()),
        "n_sequences": len(records),
        "n_rows": int(q_token.numel()),
        "q_token_weighted_mean": float(q_token.mean()),
        "q_sequence_mean": float(q_seq.mean()),
        "q_sequence_median": float(q_seq.median()),
        "q_sequence_q10": float(torch.quantile(q_seq, 0.1)),
        "q_sequence_q90": float(torch.quantile(q_seq, 0.9)),
        "q_sequence_max": float(q_seq.max()),
        "nll_token_weighted_mean": (
            float((q_token + estimator["logdet"]).mean())
            if center != "sequence" else None),
        "logdet": (float(estimator["logdet"])
                   if center != "sequence" and estimator["logdet"] is not None else None),
        "length_mean": float(lengths.mean()),
        "query_rows_mean": float(nrows.mean()),
        "center": center,
        "reference_d": d if center != "sequence" else None,
        "reference_note": (
            "Q-d 只是诊断参考；global 使用训练均值，sequence 已改变逐序列秩"
            if center != "none" else "仅在高斯/独立/真实尺度等额外前提下 Q 期望约为 d"
        ),
    }
    if center != "sequence":
        result["excess_over_d_token_weighted"] = result["q_token_weighted_mean"] - d
        result["excess_over_d_sequence_mean"] = result["q_sequence_mean"] - d
    else:
        result["excess_over_d_token_weighted"] = None
        result["excess_over_d_sequence_mean"] = None
    if len(records) >= 3 and float(lengths.std()) > 0:
        qmean = q_seq - q_seq.mean()
        lmean = lengths - lengths.mean()
        denom = torch.sqrt((qmean * qmean).sum() * (lmean * lmean).sum())
        result["pearson_qseq_length"] = float((qmean * lmean).sum() / denom) if denom > 0 else None
        nmean = nrows - nrows.mean()
        denom_n = torch.sqrt((qmean * qmean).sum() * (nmean * nmean).sum())
        result["pearson_qseq_query_rows"] = float((qmean * nmean).sum() / denom_n) if denom_n > 0 else None
    else:
        result["pearson_qseq_length"] = None
        result["pearson_qseq_query_rows"] = None
    return result


def evaluate_model(train_samples, test_samples, *, method, center,
                   rank=8, ridge=0.1, floor=1e-6, length_edges=None):
    train_transformed, center_info = _transform_samples(
        train_samples, center, fit=True)
    if not train_transformed:
        return {"valid": False, "reason": "EMPTY_TRAIN_AFTER_CENTERING"}
    train_rows = torch.cat([x for _, x in train_transformed], dim=0)
    estimator, fit_info = fit_covariance(
        train_rows, method=method, rank=rank, ridge=ridge, floor=floor)
    if estimator is None:
        return {"valid": False, "reason": fit_info.get("reason"), "fit": fit_info}
    fitted_mean = center_info.get("mean") if isinstance(center_info, dict) else None
    test_transformed, test_center_info = _transform_samples(
        test_samples, center, mean=fitted_mean)
    if center == "global":
        test_center_info = {"used_train_mean": True}
    records = []
    model_logdet = estimator.get("logdet")
    for sample, x in test_transformed:
        q, current_logdet = score_rows(x, estimator)
        if model_logdet is None:
            model_logdet = current_logdet
        if not bool(torch.isfinite(q).all()):
            continue
        records.append({"q": q, "meta": _row_metadata(sample, x, q)})
    estimator = {**estimator, "logdet": model_logdet}
    d = int(train_rows.shape[1])
    overall = _summarize_scored(records, d=d, center=center, estimator=estimator)
    strata = {}
    if length_edges is not None:
        for name in ("short", "middle", "long"):
            subset = [r for r in records
                      if length_stratum(r["meta"]["length"], length_edges) == name]
            strata[name] = _summarize_scored(
                subset, d=d, center=center, estimator=estimator)
    return {
        "valid": overall["valid"],
        "method": method,
        "center": center,
        "fit": {k: v for k, v in fit_info.items() if k != "top_eigenvalues"},
        "fit_top_eigenvalues": fit_info.get("top_eigenvalues"),
        "train_centering": (
            {"mean_dim": int(center_info["mean"].numel())}
            if isinstance(center_info, dict) and torch.is_tensor(center_info.get("mean"))
            else center_info),
        "test_centering": test_center_info,
        "length_edges_valid_length": length_edges,
        "overall": overall,
        "length_strata": strata,
    }


def evaluate_direction(train_name, train_samples, test_name, test_samples, *,
                      methods=METHODS, centers=CENTERS, rank=8,
                      ridge=0.1, floor=1e-6, length_stratify=True,
                      length_edges=None):
    train_ids = {s.get("sample_id") for s in train_samples if s.get("sample_id") is not None}
    test_ids = {s.get("sample_id") for s in test_samples if s.get("sample_id") is not None}
    overlap = sorted(train_ids & test_ids)
    if overlap:
        raise ValueError(f"train/test sample_id overlap: {overlap[:5]}")
    edges = length_edges
    if length_stratify and edges is None:
        lengths = [s.get("length") for s in train_samples if s.get("length") is not None]
        edges = _quantile_edges(lengths)
    results = {}
    for center in centers:
        for method in methods:
            key = f"{method}_{center}"
            results[key] = evaluate_model(
                train_samples, test_samples, method=method, center=center,
                rank=rank, ridge=ridge, floor=floor, length_edges=edges)
    return {
        "train": train_name,
        "test": test_name,
        # 只返回汇总；不得把 samples/r 张量带进 JSON 报告。
        "n_train_sequences": len(train_samples),
        "n_test_sequences": len(test_samples),
        "n_train_rows": sum(int(s["r"].shape[0]) for s in train_samples),
        "n_test_rows": sum(int(s["r"].shape[0]) for s in test_samples),
        "length_edges_valid_length": edges,
        "length_stratification": (
            "fixed/train-only edges applied to test" if edges is not None
            else "disabled: fewer than 3 distinct train lengths"),
        "models": results,
    }


def sequence_samples_from_row(row, meta):
    """把 flatten 的窗口残差行拆成逐序列样本，保留全局 eval 行号。"""
    batch_ids = row["batch_ids"]
    valid_lengths = row.get("valid_lengths")
    if valid_lengths is None:
        raise ValueError("residual row lacks valid_lengths; regenerate the dump")
    samples = []
    for b in range(int(valid_lengths.numel())):
        select = batch_ids == b
        n = int(select.sum())
        if n == 0:
            continue
        if meta.get("index_start") is not None:
            sample_id = int(meta["index_start"]) + b
        else:
            sample_id = f"w{meta.get('window')}b{b}"
        positions = row.get("positions")
        samples.append({
            "sample_id": sample_id,
            "window": meta.get("window"),
            "batch_index": b,
            # 旧 dump 没有 sequence_valid，length 实际是评分/查询行数；
            # 新 dump 由 diag 传入完整 target valid，二者不再混用。
            "length": int(valid_lengths[b]),
            "query_length": n,
            "length_semantics": "row_valid_count",
            "r": row["r"][select].float(),
            "energy": row["energy"][select].float(),
            "positions": positions[select] if positions is not None else None,
        })
    return samples


def load_dump(path):
    blob = torch.load(path, map_location="cpu", weights_only=True)
    if blob.get("schema") != "jepa-residual-samples/v1":
        raise ValueError(f"unsupported residual dump schema in {path}")
    return blob


def dumps_summary(dump):
    return {
        "ckpt": dump.get("ckpt"),
        "step": dump.get("step"),
        "modality": dump.get("modality"),
        "level": dump.get("level"),
        "split": dump.get("split"),
        "n_sequences": len(dump.get("samples", [])),
        "n_rows": sum(int(s["r"].shape[0]) for s in dump.get("samples", [])),
    }
