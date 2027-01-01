"""RICD-RS 只读分辨率 census 完整执行（DEV §2.2.345 / 只读协议选择流程）。

把 census 从“手填每格估计”推进到**可参数化的只读执行引擎**：

1. 读取 `ricd-rs-census-manifest/v1`（分辨率链 → 目标/条件特征表路径与键、cluster
   标签、可选 `group_ids` 做确定性组内均值 coarsening、`cost`、`nesting`）；
2. 对每条链按 image-cluster 切分（多 split seed、train_frac），在训练 split 上拟合
   RBF KRR 或 ridge 条件期望 `μ̂`，在 held-out 行上估计中心化绝对可预测能量
   `g_hat = mean ‖μ̂(x)-ȳ_train‖²`、`v_hat`、`rho_hat`；
3. 用按 image-cluster 的 bootstrap 计算 `g` 与相邻分辨率增量 `Δg` 的 95% CI、
   近似 `deff/n_eff/mde80`，并可用 image-cluster 置换条件做 null 对照；
4. 产出 `ricd-rs-census/v1` cells，直接送入 `resolution_selection.select_from_census`
   得到 `ricd-rs-selection/v1`（容量 C、S1/N1/N2 判据、最细可行/平局/停止 verdict）。

边界（诚实声明）：仅只读统计；不加载模型 ckpt、不训练、不改数据流/默认；KRR/ridge
读出与 bootstrap CI 不是总体 `g` 的一致性证明；`deff/n_eff/MDE80` 是自描述的近似
诊断量；特征/组标签/cluster 对齐是调用方责任，错位/非有限/缺字段 fail-closed raise。
"""
from __future__ import annotations

import hashlib
import json
import math
import random
from pathlib import Path
from typing import Any

import torch

from dev.common import resolution_selection as rs
from dev.common.predictability_r2 import (
    krr_pred,
    load_feature_matrix,
    rbf_krr,
    ridge_fit,
)

SCHEMA_MANIFEST = "ricd-rs-census-manifest/v1"
SCHEMA_CENSUS = rs.SCHEMA_IN
SCHEMA_BUNDLE = "ricd-rs-census-bundle/v1"
DEFAULT_SPLIT_SEEDS = (42, 43, 44, 45, 46)
DEFAULT_TRAIN_FRAC = 0.5
DEFAULT_ESTIMATOR = "krr"
DEFAULT_KRR_LAMBDA = 1e-2
DEFAULT_RIDGE_LAMBDA = 1e-2
DEFAULT_BOOTSTRAP_REPS = 2000
DEFAULT_NULL_REPS = 100
Z_ALPHA_BETA = 1.959963984540054 + 0.8416212335729143  # 双侧 α=.05, power=.8


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _finite(value: Any, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{name} 必须为有限数，得到 {value!r}")
    out = float(value)
    if not math.isfinite(out):
        raise ValueError(f"{name} 必须有限，得到 {value!r}")
    return out


def _quantile(sorted_values: list[float], q: float) -> float:
    if not sorted_values:
        raise ValueError("empty values for quantile")
    if len(sorted_values) == 1:
        return sorted_values[0]
    pos = q * (len(sorted_values) - 1)
    lo = int(math.floor(pos))
    hi = int(math.ceil(pos))
    if lo == hi:
        return sorted_values[lo]
    w = pos - lo
    return sorted_values[lo] * (1.0 - w) + sorted_values[hi] * w


def _ci95_from_tensor(draws: torch.Tensor) -> list[float]:
    vals = sorted(float(v) for v in draws.tolist())
    return [_quantile(vals, 0.025), _quantile(vals, 0.975)]


def _std_from_tensor(draws: torch.Tensor) -> float:
    if draws.numel() <= 1:
        return 0.0
    return float(torch.std(draws.to(torch.float64), unbiased=False))


def _path_key(spec: Any, base_dir: Path) -> tuple[Path, str]:
    if isinstance(spec, str):
        path, key = spec, ""
    elif isinstance(spec, dict):
        if "path" not in spec:
            raise ValueError(f"文件 spec 缺少 path：{spec!r}")
        path, key = str(spec["path"]), str(spec.get("key", ""))
    else:
        raise ValueError(f"无法解析文件 spec：{spec!r}")
    p = Path(path)
    if not p.is_absolute():
        p = base_dir / p
    return p, key


def _canon_label(v: Any) -> str:
    if isinstance(v, bool):
        return str(v)
    if isinstance(v, int):
        return str(v)
    if isinstance(v, float):
        if math.isfinite(v) and v.is_integer():
            return str(int(v))
        return str(v)
    return str(v)


def _load_labels_file(spec: Any, base_dir: Path, expected_len: int | None = None) -> tuple[list[str], dict]:
    p, key = _path_key(spec, base_dir)
    if not p.is_file():
        raise FileNotFoundError(str(p))
    suffix = p.suffix.lower()
    used_key = key
    if suffix == ".npy":
        import numpy as np

        arr = np.load(p, allow_pickle=False)
        if key:
            raise ValueError("--key 不支持用于 .npy 标签文件")
        vals = [_canon_label(v) for v in arr.reshape(-1).tolist()]
    elif suffix == ".npz":
        import numpy as np

        with np.load(p, allow_pickle=False) as z:
            names = list(z.files)
            if key:
                if key not in z:
                    raise ValueError(f"{p} 缺少 npz key {key!r}；现有={names}")
                arr = z[key]
            else:
                if len(names) != 1:
                    raise ValueError(f"{p} 有多个数组 {names}；请指定 key")
                arr = z[names[0]]
                used_key = names[0]
            vals = [_canon_label(v) for v in arr.reshape(-1).tolist()]
    elif suffix in (".pt", ".pth", ".bin"):
        obj = torch.load(p, map_location="cpu", weights_only=False)
        if isinstance(obj, dict):
            if key:
                if key not in obj:
                    raise ValueError(f"{p} 缺少 key {key!r}；现有={sorted(map(str, obj))}")
                obj = obj[key]
            else:
                if len(obj) != 1:
                    raise ValueError(f"{p} 是 dict，请指定 key；现有={sorted(map(str, obj))}")
                used_key = str(next(iter(obj)))
                obj = obj[used_key]
        if torch.is_tensor(obj):
            vals = [_canon_label(v) for v in obj.detach().cpu().reshape(-1).tolist()]
        elif isinstance(obj, (list, tuple)):
            vals = [_canon_label(v) for v in obj]
        else:
            raise ValueError(f"标签文件必须包含一维张量/列表：{p}")
    else:
        raise ValueError(f"不支持的标签文件后缀 {suffix!r}：{p}")
    if expected_len is not None and len(vals) != expected_len:
        raise ValueError(f"标签行数 {len(vals)} != 期望 {expected_len}：{p}")
    meta = {"path": str(p), "sha256": _sha256_file(p), "key": used_key, "n": len(vals)}
    return vals, meta


def _load_matrix_file(spec: Any, base_dir: Path) -> tuple[torch.Tensor, dict]:
    p, key = _path_key(spec, base_dir)
    tensor, meta = load_feature_matrix(p, key)
    return tensor, meta


def _load_group_ids(spec: Any, base_dir: Path, expected_len: int) -> tuple[list[str], dict]:
    vals, meta = _load_labels_file(spec, base_dir, expected_len)
    return vals, meta


def coarsen_by_group(features: torch.Tensor, cluster_labels: list[str],
                     group_labels: list[str]) -> tuple[torch.Tensor, list[str]]:
    """按 `(cluster, group)` 做确定性组内均值 coarsening；顺序按首次出现。"""
    if features.ndim != 2:
        raise ValueError(f"features 必须为 2D，得到 {tuple(features.shape)}")
    n = int(features.shape[0])
    if len(cluster_labels) != n or len(group_labels) != n:
        raise ValueError(f"标签长度不匹配：features={n}, clusters={len(cluster_labels)}, "
                         f"groups={len(group_labels)}")
    sums: dict[tuple[str, str], torch.Tensor] = {}
    counts: dict[tuple[str, str], int] = {}
    order: list[tuple[str, str]] = []
    for i in range(n):
        k = (cluster_labels[i], group_labels[i])
        if k not in sums:
            sums[k] = features[i].clone()
            counts[k] = 1
            order.append(k)
        else:
            sums[k] += features[i]
            counts[k] += 1
    if not order:
        raise ValueError("空特征，无法 coarsening")
    pooled = torch.stack([sums[k] / float(counts[k]) for k in order], dim=0)
    return pooled, [k[0] for k in order]


def _load_resolution_cell(res_spec: dict[str, Any], base_dir: Path,
                          default_nesting: str = "unknown") -> dict[str, Any]:
    for key in ("resolution", "resolution_index", "cost", "target", "condition", "clusters"):
        if key not in res_spec:
            raise ValueError(f"resolution spec 缺少字段 {key!r}")
    ri = res_spec["resolution_index"]
    if isinstance(ri, bool) or not isinstance(ri, int) or ri < 0:
        raise ValueError(f"resolution_index 必须为非负整数，得到 {ri!r}")
    cost = _finite(res_spec["cost"], "resolution.cost")
    if cost < 0:
        raise ValueError("resolution.cost 不能为负")
    target_spec = res_spec["target"]
    cond_spec = res_spec["condition"]
    base_clusters, cluster_meta = _load_labels_file(res_spec["clusters"], base_dir)
    target_base, target_meta = _load_matrix_file(target_spec, base_dir)
    n_base = int(target_base.shape[0])
    if len(base_clusters) != n_base:
        raise ValueError(f"cluster 行数 {len(base_clusters)} != target 行数 {n_base}")
    provenance = {
        "resolution": str(res_spec["resolution"]),
        "clusters": cluster_meta,
        "target": target_meta,
    }

    target = target_base
    clusters = base_clusters
    if isinstance(target_spec, dict) and target_spec.get("group_ids") is not None:
        groups_t, gm = _load_group_ids(target_spec["group_ids"], base_dir, n_base)
        target, clusters = coarsen_by_group(target_base, base_clusters, groups_t)
        provenance["target_group_ids"] = gm

    cond_base, cond_meta = _load_matrix_file(cond_spec, base_dir)
    provenance["condition"] = cond_meta
    condition = cond_base
    if isinstance(cond_spec, dict) and cond_spec.get("group_ids") is not None:
        if int(cond_base.shape[0]) != n_base:
            raise ValueError(f"condition 行数 {cond_base.shape[0]} 与 base rows {n_base} 不一致，"
                             "无法使用 group_ids coarsening")
        groups_c, gc = _load_group_ids(cond_spec["group_ids"], base_dir, n_base)
        condition, cond_clusters = coarsen_by_group(cond_base, base_clusters, groups_c)
        if cond_clusters != clusters:
            raise ValueError("condition coarsening 后的 cluster 序列与 target 不一致")
        provenance["condition_group_ids"] = gc
    if int(condition.shape[0]) != int(target.shape[0]):
        raise ValueError(f"condition 行数 {condition.shape[0]} != target 行数 {target.shape[0]}")
    nesting = str(res_spec.get("nesting", default_nesting)).strip().lower()
    if nesting not in ("yes", "no", "unknown"):
        nesting = "unknown"
    return {
        "resolution": str(res_spec["resolution"]),
        "resolution_index": ri,
        "cost": cost,
        "nesting": nesting,
        "target": target,
        "condition": condition,
        "clusters": clusters,
        "provenance": provenance,
    }


def _fit_predict_centered(X_train: torch.Tensor, Y_train: torch.Tensor,
                          X_eval: torch.Tensor, *, estimator: str,
                          krr_lambda: float, ridge_lambda: float) -> tuple[torch.Tensor, torch.Tensor]:
    if int(X_train.shape[0]) < 2:
        raise ValueError(f"训练行数不足（{X_train.shape[0]} < 2）")
    if estimator == "krr":
        model = rbf_krr(X_train, Y_train, lam=krr_lambda)
        pred = krr_pred(model, X_eval)
        return pred - model["Ym"], model["Ym"]
    if estimator == "ridge":
        model = ridge_fit(X_train, Y_train, lam=ridge_lambda)
        pred = (X_eval - model["Xm"]) @ model["W"] + model["Ym"]
        return pred - model["Ym"], model["Ym"]
    raise ValueError(f"未知 estimator {estimator!r}（仅支持 krr/ridge）")


def _select_inner_ridge_lambda(X: torch.Tensor, Y: torch.Tensor,
                               cluster_rows: dict[str, list[int]],
                               train_clusters: set[str], seed: int,
                               lambdas: list[float]) -> float:
    """在 train cluster 内部再切 20% 验证，按 held-out R² 选 ridge λ（不看外层 test）。"""
    clusters_sorted = sorted(train_clusters)
    if len(clusters_sorted) < 3 or not lambdas:
        return lambdas[0] if lambdas else 1.0
    rng = random.Random(int(seed) * 7919 + 13)
    shuffled = clusters_sorted[:]
    rng.shuffle(shuffled)
    n_val = max(1, int(len(shuffled) * 0.2))
    val = set(shuffled[:n_val])
    inner_tr = set(shuffled[n_val:])
    if not inner_tr:
        return lambdas[0]
    itr = [r for c in sorted(inner_tr) for r in cluster_rows[c]]
    iva = [r for c in sorted(val) for r in cluster_rows[c]]
    if len(itr) < 2 or len(iva) < 1:
        return lambdas[0]
    ti = torch.tensor(itr, dtype=torch.long)
    vi = torch.tensor(iva, dtype=torch.long)
    Xtr, Ytr, Xva, Yva = X[ti], Y[ti], X[vi], Y[vi]
    best_lam = float(lambdas[0])
    best_r2 = -math.inf
    for lam in lambdas:
        model = ridge_fit(Xtr, Ytr, lam=float(lam))
        pred = (Xva - model["Xm"]) @ model["W"]
        yc = Yva - model["Ym"]
        ss_res = float((yc - pred).square().sum())
        ss_tot = float(yc.square().sum())
        r2 = 1.0 - ss_res / max(ss_tot, 1e-30) if ss_tot > 0 else -ss_res
        if r2 > best_r2 + 1e-12:
            best_r2 = r2
            best_lam = float(lam)
    return best_lam


def _cluster_shuffle_condition(X: torch.Tensor, cluster_rows: dict[str, list[int]],
                               clusters_sorted: list[str], seed: int) -> torch.Tensor:
    rng = random.Random(int(seed))
    perm = clusters_sorted[:]
    rng.shuffle(perm)
    mapping = {clusters_sorted[i]: perm[i] for i in range(len(clusters_sorted))}
    out = X.clone()
    for c in clusters_sorted:
        rows = cluster_rows[c]
        donor = cluster_rows[mapping[c]]
        for k, row in enumerate(rows):
            out[row] = X[donor[k % len(donor)]]
    return out


def _split_clusters(unique_clusters: list[str], seed: int,
                    train_frac: float) -> tuple[set[str], list[str]]:
    if len(unique_clusters) < 2:
        raise ValueError(f"cluster 数不足（{len(unique_clusters)} < 2），无法 held-out 切分")
    rng = random.Random(int(seed))
    shuffled = unique_clusters[:]
    rng.shuffle(shuffled)
    n_train = int(math.floor(float(train_frac) * len(shuffled)))
    n_train = max(1, min(len(shuffled) - 1, n_train))
    train = set(shuffled[:n_train])
    test = sorted(shuffled[n_train:])
    return train, test


def estimate_chain(chain_spec: dict[str, Any], base_dir: Path, *,
                   split_seeds: tuple[int, ...], train_frac: float,
                   estimator: str, krr_lambda: float, ridge_lambda: float,
                   ridge_lambdas: list[float] | None,
                   bootstrap_reps: int, null_reps: int,
                   tau_step: float) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    for key in ("modality_target", "modality_condition", "condition_role", "resolutions"):
        if key not in chain_spec:
            raise ValueError(f"chain spec 缺少字段 {key!r}")
    raw_res = chain_spec["resolutions"]
    if not isinstance(raw_res, list) or not raw_res:
        raise ValueError("chain.resolutions 必须为非空列表")
    default_nesting = str(chain_spec.get("nesting", "unknown")).strip().lower()
    cells_in = [_load_resolution_cell(r, base_dir, default_nesting) for r in raw_res]
    cells_in.sort(key=lambda c: c["resolution_index"])
    idxs = [c["resolution_index"] for c in cells_in]
    if len(set(idxs)) != len(idxs):
        raise ValueError(f"链内 resolution_index 重复：{idxs}")
    cluster_sets = [frozenset(c["clusters"]) for c in cells_in]
    if any(s != cluster_sets[0] for s in cluster_sets):
        raise ValueError("链内各分辨率的 cluster 集合必须完全一致（用于配对切分/bootstrap）")
    unique_clusters = sorted(cluster_sets[0])
    m_clusters = len(unique_clusters)
    if m_clusters < 2:
        raise ValueError("cluster 数不足 2")
    cluster_rows_all: list[dict[str, list[int]]] = []
    for c in cells_in:
        cr: dict[str, list[int]] = {}
        for i, lab in enumerate(c["clusters"]):
            cr.setdefault(lab, []).append(i)
        cluster_rows_all.append(cr)
    k = len(cells_in)
    g_sum = [0.0] * k
    v_sum = [0.0] * k
    deff_sum = [0.0] * k
    null_sum = [0.0] * k
    null_count = [0] * k
    selected_lams: list[list[float]] = [[] for _ in range(k)]
    draw_sum = [torch.zeros(bootstrap_reps, dtype=torch.float64) for _ in range(k)]
    n_seeds = len(split_seeds)
    if n_seeds < 1:
        raise ValueError("split_seeds 不能为空")

    for seed in split_seeds:
        train_set, test_clusters = _split_clusters(unique_clusters, seed, train_frac)
        test_set = set(test_clusters)
        m_test = len(test_clusters)
        cl_idx = {c: j for j, c in enumerate(test_clusters)}
        gen = torch.Generator().manual_seed(int(seed) + 104729)
        resample = torch.randint(0, m_test, (bootstrap_reps, m_test), generator=gen)
        for ci, cell in enumerate(cells_in):
            cr = cluster_rows_all[ci]
            train_rows = [r for c in sorted(train_set) for r in cr[c]]
            test_rows = [r for c in test_clusters for r in cr[c]]
            if len(train_rows) < 2 or len(test_rows) < 1:
                raise ValueError(f"seed={seed} 分辨率 {cell['resolution']} 切分后行数不足")
            tr = torch.tensor(train_rows, dtype=torch.long)
            te = torch.tensor(test_rows, dtype=torch.long)
            X, Y = cell["condition"], cell["target"]
            ridge_lam_used = ridge_lambda
            if estimator == "ridge" and ridge_lambdas:
                ridge_lam_used = _select_inner_ridge_lambda(
                    X, Y, cr, train_set, seed, ridge_lambdas)
                selected_lams[ci].append(ridge_lam_used)
            pred_c, ym = _fit_predict_centered(
                X[tr], Y[tr], X[te], estimator=estimator,
                krr_lambda=krr_lambda, ridge_lambda=ridge_lam_used)
            y_c = Y[te] - ym
            g_rows = pred_c.square().sum(dim=1)
            v_rows = y_c.square().sum(dim=1)
            row_cl = torch.tensor([cl_idx[cell["clusters"][i]] for i in test_rows],
                                  dtype=torch.long)
            n_c = torch.zeros(m_test, dtype=torch.float64)
            sum_g_c = torch.zeros(m_test, dtype=torch.float64)
            sum_v_c = torch.zeros(m_test, dtype=torch.float64)
            ones = torch.ones(len(test_rows), dtype=torch.float64)
            n_c.index_add_(0, row_cl, ones)
            sum_g_c.index_add_(0, row_cl, g_rows)
            sum_v_c.index_add_(0, row_cl, v_rows)
            total_n = float(n_c.sum())
            if total_n <= 0:
                raise ValueError("test 行数为 0")
            g_seed = float(sum_g_c.sum()) / total_n
            v_seed = float(sum_v_c.sum()) / total_n
            g_sum[ci] += g_seed
            v_sum[ci] += v_seed
            draws = (sum_g_c[resample].sum(dim=1) /
                     n_c[resample].sum(dim=1).clamp_min(1e-30))
            draw_sum[ci] += draws
            seed_se = _std_from_tensor(draws)
            iid_se = float(torch.std(g_rows.to(torch.float64), unbiased=False)) / math.sqrt(len(test_rows))
            deff_s = (seed_se / iid_se) ** 2 if iid_se > 1e-15 else 1.0
            if not math.isfinite(deff_s) or deff_s <= 0:
                deff_s = 1.0
            deff_sum[ci] += deff_s
            if null_reps > 0:
                for rep in range(null_reps):
                    X_null = _cluster_shuffle_condition(
                        X, cr, unique_clusters, seed * 100003 + rep * 7919 + 17)
                    pred_n, _ = _fit_predict_centered(
                        X_null[tr], Y[tr], X_null[te], estimator=estimator,
                        krr_lambda=krr_lambda, ridge_lambda=ridge_lam_used)
                    null_sum[ci] += float(pred_n.square().sum(dim=1).mean())
                    null_count[ci] += 1

    draws_out: list[torch.Tensor] = []
    cells_out: list[dict[str, Any]] = []
    role = str(chain_spec["condition_role"]).strip()
    for ci, cell in enumerate(cells_in):
        g_hat = g_sum[ci] / n_seeds
        v_hat = v_sum[ci] / n_seeds
        if v_hat <= 1e-15:
            raise ValueError(f"分辨率 {cell['resolution']} 的 held-out v_hat <= 0，无法定义 rho")
        draws = draw_sum[ci] / float(n_seeds)
        g_ci = _ci95_from_tensor(draws)
        g_se = _std_from_tensor(draws)
        deff = deff_sum[ci] / n_seeds
        if not math.isfinite(deff) or deff <= 0:
            deff = 1.0
        n_records = int(cell["target"].shape[0])
        n_images = len(set(cell["clusters"]))
        n_eff = min(float(n_records), float(n_records) / deff)
        null_g = (null_sum[ci] / null_count[ci]) if null_count[ci] > 0 else None
        out = {
            "modality_target": str(chain_spec["modality_target"]),
            "modality_condition": str(chain_spec["modality_condition"]),
            "condition_role": role,
            "condition_name": str(chain_spec.get("condition_name", "")).strip(),
            "resolution": cell["resolution"],
            "resolution_index": cell["resolution_index"],
            "cost": cell["cost"],
            "nesting": cell["nesting"],
            "n_records": n_records,
            "n_images": n_images,
            "n_eff": n_eff,
            "deff": deff,
            "mde80": Z_ALPHA_BETA * g_se,
            "g_hat": g_hat,
            "g_ci95": g_ci,
            "v_hat": v_hat,
            "rho_hat": g_hat / v_hat,
            "delta_g_hat": None,
            "delta_g_ci95": None,
            "target_resolution_next_coarser": None,
            "null_g_hat": null_g,
            "verdict": None,
        }
        if selected_lams[ci]:
            out["ridge_lambda_selected_mean"] = (
                sum(selected_lams[ci]) / float(len(selected_lams[ci])))
        cells_out.append(out)
        draws_out.append(draws)
    # 相邻分辨率增量与配对 bootstrap CI
    for ci in range(k - 1):
        finer, coarser = cells_out[ci], cells_out[ci + 1]
        delta_draws = draws_out[ci] - draws_out[ci + 1]
        delta_hat = float(finer["g_hat"] - coarser["g_hat"])
        delta_ci = _ci95_from_tensor(delta_draws)
        finer["delta_g_hat"] = delta_hat
        finer["delta_g_ci95"] = delta_ci
        finer["target_resolution_next_coarser"] = coarser["resolution"]
        finer["mde80"] = Z_ALPHA_BETA * _std_from_tensor(delta_draws)
        if role in rs.FINE_ROLES:
            finer["verdict"] = rs.classify_delta(delta_hat, (delta_ci[0], delta_ci[1]), tau_step)
        elif role == rs.COARSE_ROLE:
            finer["verdict"] = "coarse_condition_not_fine_support"
        else:
            finer["verdict"] = "inconclusive"
    if k >= 1:
        cells_out[-1]["verdict"] = "baseline"
    provenance = [cell["provenance"] for cell in cells_in]
    return cells_out, provenance


def _config_value(override: Any, manifest: dict[str, Any], key: str, default: Any) -> Any:
    if override is not None:
        return override
    if key in manifest and manifest[key] is not None:
        return manifest[key]
    return default


def run_census_manifest(manifest: str | Path | dict[str, Any], *,
                        base_dir: str | Path | None = None,
                        capacity: float | None = None,
                        tau_step: float | None = None,
                        tie_tol: float | None = None,
                        split_seeds: list[int] | tuple[int, ...] | None = None,
                        train_frac: float | None = None,
                        estimator: str | None = None,
                        krr_lambda: float | None = None,
                        ridge_lambda: float | None = None,
                        ridge_lambdas: list[float] | None = None,
                        bootstrap_reps: int | None = None,
                        null_reps: int | None = None) -> dict[str, Any]:
    """执行完整只读 census：特征/标签 → held-out 估计 → census cells → 选择 verdict。"""
    manifest_path: Path | None = None
    manifest_sha: str | None = None
    if isinstance(manifest, (str, Path)):
        manifest_path = Path(manifest)
        if not manifest_path.is_file():
            raise FileNotFoundError(str(manifest_path))
        doc = json.loads(manifest_path.read_text(encoding="utf-8"))
        manifest_sha = _sha256_file(manifest_path)
        base = manifest_path.resolve().parent if base_dir is None else Path(base_dir)
    elif isinstance(manifest, dict):
        doc = manifest
        base = Path.cwd() if base_dir is None else Path(base_dir)
    else:
        raise ValueError("manifest 必须为 JSON 路径或 dict")
    if not isinstance(doc, dict):
        raise ValueError("manifest 根必须为对象")
    if doc.get("schema") != SCHEMA_MANIFEST:
        raise ValueError(f"manifest schema 必须为 {SCHEMA_MANIFEST!r}，得到 {doc.get('schema')!r}")
    chains = doc.get("chains")
    if not isinstance(chains, list) or not chains:
        raise ValueError("manifest.chains 必须为非空列表")

    cap = _config_value(capacity, doc, "capacity", None)
    if cap is None:
        raise ValueError("缺少 capacity（CLI --capacity 或 manifest.capacity）")
    cap = _finite(cap, "capacity")
    if cap < 0:
        raise ValueError("capacity 不能为负")
    tau = _finite(_config_value(tau_step, doc, "tau_step", 0.0), "tau_step")
    tie = _finite(_config_value(tie_tol, doc, "tie_tol", 0.0), "tie_tol")
    if tau < 0 or tie < 0:
        raise ValueError("tau_step/tie_tol 不能为负")
    seeds_raw = _config_value(split_seeds, doc, "split_seeds", list(DEFAULT_SPLIT_SEEDS))
    if not isinstance(seeds_raw, (list, tuple)) or not seeds_raw:
        raise ValueError("split_seeds 必须为非空整数列表")
    seeds = tuple(int(s) for s in seeds_raw)
    tf = _finite(_config_value(train_frac, doc, "train_frac", DEFAULT_TRAIN_FRAC), "train_frac")
    if not (0.0 < tf < 1.0):
        raise ValueError("train_frac 必须在 (0,1)")
    est = str(_config_value(estimator, doc, "estimator", DEFAULT_ESTIMATOR)).strip().lower()
    if est not in ("krr", "ridge"):
        raise ValueError(f"未知 estimator {est!r}（仅支持 krr/ridge）")
    kl = _finite(_config_value(krr_lambda, doc, "krr_lambda", DEFAULT_KRR_LAMBDA), "krr_lambda")
    rl = _finite(_config_value(ridge_lambda, doc, "ridge_lambda", DEFAULT_RIDGE_LAMBDA),
                 "ridge_lambda")
    if kl <= 0 or rl <= 0:
        raise ValueError("krr_lambda/ridge_lambda 必须为正")
    rlams_raw = _config_value(ridge_lambdas, doc, "ridge_lambdas", None)
    rlams_grid: list[float] | None = None
    if rlams_raw is not None:
        if not isinstance(rlams_raw, (list, tuple)) or not rlams_raw:
            raise ValueError("ridge_lambdas 必须为正数非空列表或 null")
        rlams_grid = [_finite(x, "ridge_lambdas[]") for x in rlams_raw]
        if any(x <= 0 for x in rlams_grid):
            raise ValueError("ridge_lambdas 元素必须为正")
    b_reps = int(_config_value(bootstrap_reps, doc, "bootstrap_reps", DEFAULT_BOOTSTRAP_REPS))
    n_reps = int(_config_value(null_reps, doc, "null_reps", DEFAULT_NULL_REPS))
    if b_reps < 2 or n_reps < 0:
        raise ValueError("bootstrap_reps 必须 >=2 且 null_reps >=0")

    all_cells: list[dict[str, Any]] = []
    provenance: list[dict[str, Any]] = []
    for ci, chain in enumerate(chains):
        if not isinstance(chain, dict):
            raise ValueError(f"chains[{ci}] 必须为对象")
        cells, prov = estimate_chain(
            chain, base, split_seeds=seeds, train_frac=tf, estimator=est,
            krr_lambda=kl, ridge_lambda=rl, ridge_lambdas=rlams_grid,
            bootstrap_reps=b_reps, null_reps=n_reps, tau_step=tau)
        all_cells.extend(cells)
        provenance.extend(prov)
    census_doc = {
        "schema": SCHEMA_CENSUS,
        "config": {
            "split_seeds": list(seeds),
            "train_frac": tf,
            "estimator": est,
            "krr_lambda": kl,
            "ridge_lambda": rl,
            "ridge_lambdas": rlams_grid,
            "bootstrap_reps": b_reps,
            "null_reps": n_reps,
            "tau_step": tau,
            "tie_tol": tie,
            "capacity": cap,
        },
        "cells": all_cells,
        "provenance": provenance,
    }
    selection_doc = rs.select_from_census(census_doc, cap, tau_step=tau, tie_tol=tie)
    inputs = {
        "manifest": {"path": str(manifest_path) if manifest_path else None,
                     "sha256": manifest_sha},
        "provenance": provenance,
    }
    return {
        "schema": SCHEMA_BUNDLE,
        "census": census_doc,
        "selection": selection_doc,
        "inputs": inputs,
    }


def self_test(seed: int = 0) -> dict[str, Any]:
    """合成 CPU 自检：coarsening → held-out 绝对能量 → 增量 CI → 容量选择。"""
    import tempfile

    rng = torch.Generator().manual_seed(int(seed) + 20261231)
    n_img, n_tok, d = 36, 4, 4
    u = torch.randn(n_img, d, generator=rng, dtype=torch.float64)
    v = torch.randn(n_img, n_tok, d, generator=rng, dtype=torch.float64)
    X_tok = (u[:, None, :] + v).reshape(n_img * n_tok, d)
    Y_tok = X_tok + 0.01 * torch.randn_like(X_tok)
    clusters = torch.tensor([i for i in range(n_img) for _ in range(n_tok)], dtype=torch.long)
    groups = clusters.clone()
    with tempfile.TemporaryDirectory() as td:
        td_p = Path(td)
        torch.save(X_tok, td_p / "x_tok.pt")
        torch.save(Y_tok, td_p / "y_tok.pt")
        torch.save(clusters, td_p / "clusters.pt")
        torch.save(groups, td_p / "groups.pt")
        manifest = {
            "schema": SCHEMA_MANIFEST,
            "split_seeds": [42, 43],
            "train_frac": 0.5,
            "estimator": "krr",
            "krr_lambda": 1e-2,
            "bootstrap_reps": 60,
            "null_reps": 2,
            "tau_step": 0.0,
            "tie_tol": 0.0,
            "capacity": 100.0,
            "chains": [{
                "modality_target": "text",
                "modality_condition": "image",
                "condition_role": "cross_fine",
                "condition_name": "self_test",
                "nesting": "yes",
                "resolutions": [
                    {"resolution": "tok", "resolution_index": 0, "cost": 64.0,
                     "target": {"path": "y_tok.pt"}, "condition": {"path": "x_tok.pt"},
                     "clusters": {"path": "clusters.pt"}},
                    {"resolution": "caption", "resolution_index": 1, "cost": 8.0,
                     "target": {"path": "y_tok.pt", "group_ids": {"path": "groups.pt"}},
                     "condition": {"path": "x_tok.pt", "group_ids": {"path": "groups.pt"}},
                     "clusters": {"path": "clusters.pt"}},
                ],
            }],
        }
        mp = td_p / "manifest.json"
        mp.write_text(json.dumps(manifest), encoding="utf-8")
        out = run_census_manifest(mp)
        cells = out["census"]["cells"]
        tok, cap = cells[0], cells[1]
        out_cap = run_census_manifest(mp, capacity=10.0)
        checks = {
            "two_cells": len(cells) == 2 and tok["resolution"] == "tok"
                          and cap["resolution"] == "caption",
            "g_finite_and_fine_ge_coarse":
                math.isfinite(tok["g_hat"]) and math.isfinite(cap["g_hat"])
                and tok["g_hat"] >= cap["g_hat"],
            "delta_positive_ci":
                tok["delta_g_hat"] is not None and tok["delta_g_ci95"] is not None
                and tok["delta_g_hat"] > 0.0 and tok["delta_g_ci95"][0] > 0.0,
            "capacity_selects_finest":
                out["selection"]["chains"][0]["selected_resolution"] == "tok"
                and out["selection"]["verdict"] == "fine_gain_supported",
            "capacity_bound_selects_coarse":
                out_cap["selection"]["chains"][0]["selected_resolution"] == "caption",
            "null_present": tok["null_g_hat"] is not None
                            and math.isfinite(tok["null_g_hat"]),
            "selection_schema": out["selection"]["schema"] == rs.SCHEMA_OUT,
            "census_schema": out["census"]["schema"] == SCHEMA_CENSUS,
        }
    return {"ok": all(checks.values()), "schema": SCHEMA_BUNDLE, "checks": checks}
