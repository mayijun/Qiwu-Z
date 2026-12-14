#!/usr/bin/env python
"""概念集合读出对照探针（C366，只读）。

问题：当前架构每个词只有一行方向 ``w_c``，读数是 ``cos(z, w_c)/tau``
（``model/shared_concept.py::_concept_logits``），即条件均值原型。若“文本是
有损压缩、一个词对应 Z 中一片区域”，则每个词还应有一个集合对象
``(mu_c, Sigma_c)`` 或至少一个宽度 ``kappa_c``。

本探针在**冻结的 pooled 图像 Z** 上只读比较：

- ``prototype_raw``：原始余弦原型（现架构口径）；
- ``prototype_centered``：减全局均值后的余弦原型（C354 的截距修复）；
- ``ridge``：one-hot 岭回归线性头（拟合读出基线，C351 同族）；
- ``lda_shared``：共享类内协方差的 Gaussian 分数；
- ``gauss_diag``：逐词对角协方差（收缩到共享对角）；
- ``gauss_full``：逐词完整协方差（收缩到共享类内 + 特征值地板）——集合模型；
- ``vmf``：逐词均值方向 + 标量 ``kappa_c``（只学宽度）。

所有协方差模型都在**无标签 PCA 子空间**上估计（默认 r=32），因为
n_c≈30–100 在 d=256 下无法可靠估计完整协方差；同时报告 r=d 的结果。

只读：不训练 encoder、不写 ckpt/optimizer/M̄，不改默认。标签既可由
``--labels-jsonl`` 直接给出，也可由 C335 格式的 ``--samples-jsonl`` 按图像行
映射（``target_str``/``group``/``n_present``）。

用法示例（CPU pilot）::

    PYTHONPATH=. .venv/bin/python dev/probe_concept_set_readout.py \
      --features-pt .trae/c276-artifacts/p0h_eval512_features.pt \
      --labels-jsonl experiments/2026-12-14_c366-concept-set-readout/raw/labels_eval512.jsonl \
      --min-per-word 20 --pca-dims 16,32,64,0 --seeds 42,7,2026 \
      --output experiments/2026-12-14_c366-concept-set-readout/raw/pilot_eval512.json
"""
from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

ESTIMATORS = (
    "prototype_raw",
    "prototype_centered",
    "ridge",
    "lda_shared",
    "gauss_diag",
    "gauss_full",
    "vmf",
)


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--features-pt", required=True,
                   help="含 pooled 特征张量的 .pt；默认取 image_final_mean")
    p.add_argument("--feature-key", default="image_final_mean")
    p.add_argument("--labels-jsonl", default="",
                   help='每行 {"index":int,"target":str,"present":[str],"group":str}')
    p.add_argument("--samples-jsonl", default="",
                   help="C335 格式样本表；按 row 与 features meta.row_indices 映射")
    p.add_argument("--exclude-multi", action="store_true",
                   help="samples 模式：排除 n_present>1 的行（干净子集）")
    p.add_argument("--mode", choices=("closed", "binary", "both"), default="closed",
                   help="closed=单词互斥分类；binary=逐词出现/不出现（集合隶属）")
    p.add_argument("--min-per-word", type=int, default=20)
    p.add_argument("--min-positives", type=int, default=20,
                   help="binary 模式：训练集正例下限")
    p.add_argument("--val-frac", type=float, default=0.2)
    p.add_argument("--test-frac", type=float, default=0.2)
    p.add_argument("--pca-dims", default="16,32,64,0",
                   help="逗号分隔；0 表示不做 PCA（完整 d）")
    p.add_argument("--seeds", default="42,7,2026")
    p.add_argument("--shrink-grid", default="0,0.1,0.25,0.5,0.75,0.9,1.0")
    p.add_argument("--ridge-grid", default="0.01,0.1,1,10,100,1000")
    p.add_argument("--floor-rel", type=float, default=1e-3,
                   help="协方差特征值地板，相对共享类内协方差的平均特征值")
    p.add_argument("--bootstrap-reps", type=int, default=2000)
    p.add_argument("--bootstrap-seed", type=int, default=365)
    p.add_argument("--label-shuffle-control", action=argparse.BooleanOptionalAction,
                   default=True, help="打乱训练标签重训一次，检查是否回到机会（默认开）")
    p.add_argument("--group-holdout", action="store_true",
                   help="额外做跨语义组迁移：共享协方差/原型估计自其他组")
    p.add_argument("--group-nshot", default="7,14,28")
    p.add_argument("--max-words", type=int, default=0)
    p.add_argument("--output", required=True)
    p.add_argument("--threads", type=int, default=4, help="CPU 线程数；过多会在小矩阵 eigh/cholesky 上抖动")
    p.add_argument("--device", default="cpu")
    return p.parse_args(argv)


# ---------------------------------------------------------------- 标签与特征

def load_features(path: str, key: str):
    blob = torch.load(path, map_location="cpu", weights_only=False)
    if not isinstance(blob, dict) or key not in blob:
        raise SystemExit(f"{path} 缺少 {key}（现有键：{list(blob)[:12] if isinstance(blob, dict) else type(blob)}）")
    x = blob[key]
    if x.ndim != 2:
        raise SystemExit(f"{key} 必须是 [N,d]，收到 {tuple(x.shape)}")
    meta = blob.get("meta")
    return x.double(), (meta if isinstance(meta, dict) else {})


def load_labels_jsonl(path: str):
    rows = []
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line:
            continue
        r = json.loads(line)
        rows.append({
            "index": int(r["index"]),
            "target": str(r["target"]),
            "present": [str(w) for w in r.get("present", [r["target"]])],
            "group": str(r.get("group", "")),
        })
    if not rows:
        raise SystemExit(f"空标签文件：{path}")
    return rows


def labels_from_samples(path: str, meta: dict, exclude_multi: bool):
    row_indices = meta.get("row_indices")
    if not row_indices:
        raise SystemExit("samples 模式需要 features meta 里的 row_indices")
    row_to_index = {int(r): i for i, r in enumerate(row_indices)}
    out, missing, skipped_multi = [], 0, 0
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line:
            continue
        s = json.loads(line)
        row = int(s["row"])
        if row not in row_to_index:
            missing += 1
            continue
        n_present = int(s.get("n_present", 1))
        if exclude_multi and n_present > 1:
            skipped_multi += 1
            continue
        present = [str(w) for w in s.get("candidate_strs", [])]
        out.append({
            "index": row_to_index[row],
            "target": str(s["target_str"]),
            "present": present,
            "group": str(s.get("group", "")),
        })
    if not out:
        raise SystemExit("samples 模式没有可用行")
    return out, {"missing_rows": missing, "skipped_multi": skipped_multi}


def summarize_labels(labels):
    by_word, by_group = {}, {}
    for r in labels:
        by_word[r["target"]] = by_word.get(r["target"], 0) + 1
        by_group[r["group"]] = by_group.get(r["group"], 0) + 1
    return {"rows": len(labels), "words": len(by_word),
            "per_word": dict(sorted(by_word.items(), key=lambda kv: -kv[1])),
            "per_group": by_group}


# ---------------------------------------------------------------- 切分

def split_rows(labels, *, val_frac, test_frac, seed, min_per_word):
    rng = np.random.default_rng(seed)
    by_word = {}
    for r in labels:
        by_word.setdefault(r["target"], []).append(r)
    keep = {w: rs for w, rs in by_word.items() if len(rs) >= min_per_word}
    if len(keep) < 3:
        raise SystemExit(f"只有 {len(keep)} 个词达到 min_per_word={min_per_word}")
    words = sorted(keep)
    w_index = {w: i for i, w in enumerate(words)}
    tr, va, te = [], [], []
    per_word = {}
    for w in words:
        idx = np.array([r["index"] for r in keep[w]])
        rng.shuffle(idx)
        n = len(idx)
        n_test = max(1, int(round(test_frac * n)))
        n_val = max(1, int(round(val_frac * n)))
        if n - n_test - n_val < 2:
            n_test, n_val = 1, 1
        te.extend(idx[:n_test].tolist())
        va.extend(idx[n_test:n_test + n_val].tolist())
        tr.extend(idx[n_test + n_val:].tolist())
        per_word[w] = {"n": int(n), "train": int(n - n_test - n_val),
                       "val": int(n_val), "test": int(n_test)}
    # 行索引是特征行号；一个行号只对应一个词，检查无重叠
    assert not (set(tr) & set(va)) and not (set(tr) & set(te)) and not (set(va) & set(te))
    target = {r["index"]: w_index[r["target"]] for r in labels if r["target"] in w_index}
    return {
        "train_idx": np.array(tr), "val_idx": np.array(va), "test_idx": np.array(te),
        "words": words, "word_index": w_index, "target": target, "per_word": per_word,
    }


# ---------------------------------------------------------------- 统计量

def class_stats(x, y, n_cls):
    """返回 (means [C,d], counts [C])；空类 mean 为 0。"""
    d = x.shape[1]
    means = torch.zeros(n_cls, d, dtype=x.dtype)
    counts = torch.zeros(n_cls)
    for c in range(n_cls):
        m = y == c
        n = int(m.sum())
        counts[c] = n
        if n:
            means[c] = x[m].mean(dim=0)
    return means, counts


def within_cov(x, y, means, counts):
    """共享类内协方差（无偏分母 max(n-C,1)）。"""
    n, d = x.shape
    c = int(counts.numel())
    cov = torch.zeros(d, d, dtype=x.dtype)
    for k in range(c):
        m = y == k
        nk = int(m.sum())
        if nk >= 2:
            z = x[m] - means[k]
            cov += z.t() @ z
    denom = max(n - c, 1)
    return cov / denom


def _shrink(cov, target, alpha):
    return (1.0 - alpha) * cov + alpha * target


def _psd_floor(mat, floor):
    """对称化 + PD 强制：先无抖动 Cholesky，失败再按地板加抖动（比 eigh 快）。"""
    mat = 0.5 * (mat + mat.t())
    d = mat.shape[0]
    eye = torch.eye(d, dtype=mat.dtype)
    jitters = [0.0] + [max(float(floor), 1e-12) * (10.0 ** i) for i in range(7)]
    for jitter in jitters:
        try:
            chol = torch.linalg.cholesky(mat + jitter * eye)
            logdet = 2.0 * float(torch.log(torch.diagonal(chol)).sum())
            return torch.cholesky_inverse(chol), logdet
        except RuntimeError:
            continue
    evals, evecs = torch.linalg.eigh(mat)
    evals = evals.clamp_min(floor)
    inv = (evecs / evals) @ evecs.t()
    return inv, float(torch.log(evals).sum())


def _apply_pca(x, pca):
    if pca is None:
        return x
    mean, basis = pca
    return (x - mean) @ basis


def _fit_pca(x, dim):
    if dim <= 0 or dim >= x.shape[1]:
        return None
    mean = x.mean(dim=0)
    _, _, vh = torch.linalg.svd(x - mean, full_matrices=False)
    return mean, vh[:dim].t().contiguous()


# ---------------------------------------------------------------- 估计器

def _proto_scores(x, means, counts, center=None, pca=None):
    """余弦原型分数；PCA 坐标已中心化，全维时才用 center 显式去均值。"""
    if pca is not None:
        x = _apply_pca(x, pca)
        means = _apply_pca(means, pca)
    elif center is not None:
        x = x - center
        means = means - center
    xn = x / x.norm(dim=1, keepdim=True).clamp_min(1e-12)
    mn = means / means.norm(dim=1, keepdim=True).clamp_min(1e-12)
    return xn @ mn.t()


def _ridge_scores(x_tr, y_tr, n_cls, x_ev, lam):
    mu = x_tr.mean(dim=0)
    sd = x_tr.std(dim=0).clamp_min(1e-6)
    xtr = (x_tr - mu) / sd
    xev = (x_ev - mu) / sd
    y = torch.zeros(x_tr.shape[0], n_cls, dtype=x_tr.dtype)
    y[torch.arange(x_tr.shape[0]), y_tr] = 1.0
    a = xtr.t() @ xtr + float(lam) * torch.eye(xtr.shape[1], dtype=x_tr.dtype)
    w = torch.linalg.solve(a, xtr.t() @ y)
    return xev @ w


def _gauss_scores(x_tr, y_tr, n_cls, x_ev, *, mode, shrink, floor_rel, pca):
    """可选共享/对角/完整协方差的 Gaussian 类分数（含 logdet）。"""
    xtr = _apply_pca(x_tr, pca)
    xev = _apply_pca(x_ev, pca)
    d = xtr.shape[1]
    means, counts = class_stats(xtr, y_tr, n_cls)
    sw = within_cov(xtr, y_tr, means, counts)
    scale = float(torch.diagonal(sw).mean().clamp_min(1e-12))
    out = torch.empty(x_ev.shape[0], n_cls, dtype=x_tr.dtype)
    shared_inv = None
    if mode == "lda_shared":
        target = scale * torch.eye(d, dtype=x_tr.dtype)
        inv, logdet = _psd_floor(_shrink(sw, target, shrink), floor_rel * scale)
        shared_inv = (inv, logdet)
    for k in range(n_cls):
        m = y_tr == k
        nk = int(m.sum())
        mu = means[k]
        if nk < 2:
            out[:, k] = -1e9
            continue
        z = xtr[m] - mu
        if mode == "gauss_diag":
            var = z.square().mean(dim=0)
            pooled = torch.diagonal(sw)
            var = _shrink(var, pooled, shrink).clamp_min(floor_rel * scale)
            diff = xev - mu
            out[:, k] = -0.5 * (diff.square() / var).sum(dim=1) - 0.5 * float(torch.log(var).sum())
        elif mode == "lda_shared":
            inv, logdet = shared_inv
            diff = xev - mu
            out[:, k] = -0.5 * torch.einsum("nd,dd,nd->n", diff, inv, diff) - 0.5 * logdet
        elif mode == "gauss_full":
            cov = z.t() @ z / max(nk - 1, 1)
            cov = _shrink(cov, sw, shrink)
            inv, logdet = _psd_floor(cov, floor_rel * scale)
            diff = xev - mu
            out[:, k] = -0.5 * torch.einsum("nd,dd,nd->n", diff, inv, diff) - 0.5 * logdet
        else:
            raise ValueError(mode)
    return out


def _vmf_scores(x_tr, y_tr, n_cls, x_ev, pca):
    """逐词均值 + 标量 kappa；大 kappa 渐近 log 归一化（README 已注明）。"""
    if pca is None:
        # 与 centered 原型同坐标：减全局均值后再比方向
        mu = x_tr.mean(dim=0)
        xtr, xev = x_tr - mu, x_ev - mu
    else:
        xtr, xev = _apply_pca(x_tr, pca), _apply_pca(x_ev, pca)
    d = xtr.shape[1]
    means, counts = class_stats(xtr, y_tr, n_cls)
    phi = means / means.norm(dim=1, keepdim=True).clamp_min(1e-12)
    xe = xev / xev.norm(dim=1, keepdim=True).clamp_min(1e-12)
    out = torch.empty(x_ev.shape[0], n_cls, dtype=x_tr.dtype)
    for k in range(n_cls):
        m = y_tr == k
        nk = int(m.sum())
        if nk < 2:
            out[:, k] = -1e9
            continue
        xk = xtr[m]
        cos = (xk / xk.norm(dim=1, keepdim=True).clamp_min(1e-12)) @ phi[k]
        rbar = float(cos.mean().clamp(-0.999999, 0.999999))
        kappa = float((d - 1) / max(1e-6, 1.0 - rbar))
        kappa = min(max(kappa, 1e-3), 1e5)
        log_norm = ((d - 1) / 2.0) * math.log(kappa) \
            - ((d - 1) / 2.0) * math.log(2.0 * math.pi) - kappa
        out[:, k] = kappa * (xe @ phi[k]) + log_norm
    return out


# ---------------------------------------------------------------- 选择与评测

def macro_micro(hits, y, n_cls):
    recall = []
    for c in range(n_cls):
        m = y == c
        if int(m.sum()):
            recall.append(float(hits[m].float().mean()))
    micro = float(hits.float().mean())
    macro = float(np.mean(recall)) if recall else float("nan")
    return macro, micro, recall


def _fit_select(method, x_tr, y_tr, n_cls, x_va, y_va, *, grid, pca, floor_rel, mode):
    best, best_score = None, -1.0
    for g in grid:
        if method == "ridge":
            sc = _ridge_scores(x_tr, y_tr, n_cls, x_va, g)
        else:
            sc = _gauss_scores(x_tr, y_tr, n_cls, x_va, mode=mode, shrink=g,
                               floor_rel=floor_rel, pca=pca)
        hits = sc.argmax(1) == y_va
        macro, _, _ = macro_micro(hits, y_va, n_cls)
        if macro > best_score:
            best, best_score = g, macro
    return best, best_score


def run_seed(x, labels, split, seed_out, *, pca_dims, shrink_grid, ridge_grid,
             floor_rel, bootstrap_reps, bootstrap_seed, do_shuffle):
    words = split["words"]
    n_cls = len(words)
    target = split["target"]
    def y_of(idx):
        return torch.tensor([target[int(i)] for i in idx], dtype=torch.long)
    tr_idx, va_idx, te_idx = split["train_idx"], split["val_idx"], split["test_idx"]
    y_tr, y_va, y_te = y_of(tr_idx), y_of(va_idx), y_of(te_idx)
    out = {"seed": seed_out, "words": words,
           "chance": 1.0 / n_cls,
           "splits": {"train": int(len(tr_idx)), "val": int(len(va_idx)),
                      "test": int(len(te_idx))},
           "per_word": split["per_word"], "pca": {}}
    for r in pca_dims:
        pca = _fit_pca(x[tr_idx], r)
        d_eff = x.shape[1] if pca is None else int(pca[1].shape[1])
        res = {"d_eff": d_eff, "estimators": {}, "selected": {}}
        # 原型（无超参）：train 估计，val 仅用于记录
        for name, centered in (("prototype_raw", False), ("prototype_centered", True)):
            center = x[tr_idx].mean(dim=0) if centered else None
            means, counts = class_stats(x[tr_idx], y_tr, n_cls)
            sc = _proto_scores(x[te_idx], means, counts, center=center,
                               pca=pca if centered else None)
            hits = sc.argmax(1) == y_te
            macro, micro, recall = macro_micro(hits, y_te, n_cls)
            res["estimators"][name] = {"macro": macro, "micro": micro,
                                       "per_word_recall": recall,
                                       "hits": hits.numpy().astype(np.int8)}
        # 有超参的：val 选择，然后 refit(train+val)
        for name, method in (("ridge", "ridge"), ("lda_shared", "lda_shared"),
                             ("gauss_diag", "gauss_diag"), ("gauss_full", "gauss_full")):
            grid = ridge_grid if method == "ridge" else shrink_grid
            best, val_score = _fit_select(method, x[tr_idx], y_tr, n_cls,
                                          x[va_idx], y_va, grid=grid, pca=pca,
                                          floor_rel=floor_rel,
                                          mode=method)
            fit_idx = np.concatenate([tr_idx, va_idx])
            y_fit = torch.cat([y_tr, y_va])
            if method == "ridge":
                sc = _ridge_scores(x[fit_idx], y_fit, n_cls, x[te_idx], best)
            else:
                sc = _gauss_scores(x[fit_idx], y_fit, n_cls, x[te_idx],
                                   mode=method, shrink=best, floor_rel=floor_rel,
                                   pca=pca)
            hits = sc.argmax(1) == y_te
            macro, micro, recall = macro_micro(hits, y_te, n_cls)
            res["estimators"][name] = {"macro": macro, "micro": micro,
                                       "per_word_recall": recall,
                                       "selected": best, "val_macro_at_selected": val_score,
                                       "hits": hits.numpy().astype(np.int8)}
        # vMF（宽度模型）
        sc = _vmf_scores(x[tr_idx], y_tr, n_cls, x[te_idx], pca)
        hits = sc.argmax(1) == y_te
        macro, micro, recall = macro_micro(hits, y_te, n_cls)
        res["estimators"]["vmf"] = {"macro": macro, "micro": micro,
                                    "per_word_recall": recall,
                                    "hits": hits.numpy().astype(np.int8)}
        # 配对 bootstrap：gauss_full 相对 ridge / lda_shared / prototype_centered
        base = {k: v["hits"] for k, v in res["estimators"].items()}
        res["deltas"] = {}
        for a, b in (("gauss_full", "ridge"), ("gauss_full", "lda_shared"),
                     ("gauss_full", "prototype_centered"), ("vmf", "prototype_centered"),
                     ("prototype_centered", "prototype_raw")):
            res["deltas"][f"{b}->{a}"] = _paired_delta(
                base[b], base[a], y_te, words, bootstrap_reps, bootstrap_seed)
        for _v in res["estimators"].values():
            _v.pop("hits", None)  # 逐行命中只在内存里用于配对统计
        # 诊断：逐词 kappa / 协方差 PR / 均值夹角
        res["diagnostics"] = _diagnostics(x, split, pca, y_tr, n_cls)
        # 标签打乱对照（只在第一个 pca 维上做，控制成本）
        if do_shuffle and r == pca_dims[0]:
            rng = np.random.default_rng(seed_out + 11)
            perm = torch.tensor(rng.permutation(len(tr_idx)))
            y_shuf = y_tr[perm]
            best, _ = _fit_select("gauss_full", x[tr_idx], y_shuf, n_cls,
                                  x[va_idx], y_va, grid=shrink_grid, pca=pca,
                                  floor_rel=floor_rel, mode="gauss_full")
            sc = _gauss_scores(x[tr_idx], y_shuf, n_cls, x[te_idx],
                               mode="gauss_full", shrink=best, floor_rel=floor_rel,
                               pca=pca)
            hits = sc.argmax(1) == y_te
            macro, micro, _ = macro_micro(hits, y_te, n_cls)
            res["label_shuffle_control"] = {"macro": macro, "micro": micro,
                                            "chance": 1.0 / n_cls}
        out["pca"][f"r={r}" if r else "r=full"] = res
    return out


def _paired_delta(a_hits, b_hits, y, words, reps, seed):
    """逐行命中向量差（b-a）的配对 bootstrap；行与标签一起重采样。"""
    rng = np.random.default_rng(seed)
    a = np.asarray(a_hits, dtype=np.float64)
    b = np.asarray(b_hits, dtype=np.float64)
    y = np.asarray(y, dtype=np.int64)
    n = len(y)
    def macro(h, yy):
        vals = [h[yy == c].mean() for c in range(len(words)) if (yy == c).any()]
        return float(np.mean(vals))
    d0 = macro(b, y) - macro(a, y)
    draws = []
    for _ in range(int(reps)):
        idx = rng.integers(0, n, n)
        draws.append(macro(b[idx], y[idx]) - macro(a[idx], y[idx]))
    draws.sort()
    lo = draws[int(0.025 * (len(draws) - 1))]
    hi = draws[int(0.975 * (len(draws) - 1))]
    # McNemar 计数（b 对 a 错 / b 错 a 对）
    b_ok_a_bad = int(((b == 1) & (a == 0)).sum())
    b_bad_a_ok = int(((b == 0) & (a == 1)).sum())
    return {"delta_macro": d0, "ci95": [lo, hi],
            "wins": b_ok_a_bad, "losses": b_bad_a_ok,
            "reps": int(reps), "seed": int(seed),
            "positive_means_b_better": True}


def _diagnostics(x, split, pca, y_tr, n_cls):
    words = split["words"]
    xtr = _apply_pca(x[split["train_idx"]], pca)
    mu_g = xtr.mean(dim=0)
    means, counts = class_stats(xtr, y_tr, n_cls)
    sw = within_cov(xtr, y_tr, means, counts)
    sw_scale = float(torch.diagonal(sw).mean().clamp_min(1e-12))
    rows = {}
    for k, w in enumerate(words):
        m = y_tr == k
        nk = int(m.sum())
        if nk < 2:
            continue
        xk = xtr[m]
        phi = means[k] / means[k].norm().clamp_min(1e-12)
        cos = (xk / xk.norm(dim=1, keepdim=True).clamp_min(1e-12)) @ phi
        rbar = float(cos.mean().clamp(-0.999999, 0.999999))
        kappa = float((xtr.shape[1] - 1) / max(1e-6, 1.0 - rbar))
        cov = (xk - means[k]).t() @ (xk - means[k]) / max(nk - 1, 1)
        evals = torch.linalg.eigvalsh(0.5 * (cov + cov.t())).clamp_min(0.0)
        tr, fro2 = float(evals.sum()), float(evals.square().sum())
        pr = (tr * tr / fro2) / xtr.shape[1] if fro2 > 0 else float("nan")
        rows[w] = {"n_train": nk, "rbar": rbar, "kappa": kappa,
                   "cov_pr_over_d": pr,
                   "trace_ratio_to_pooled": float(cov.trace()) / sw_scale,
                   "cos_mu_to_global": float(
                       (means[k] @ mu_g) / (means[k].norm() * mu_g.norm()).clamp_min(1e-12))}
    return rows


# ---------------------------------------------------------------- 主流程

def main(argv=None):
    args = parse_args(argv)
    if args.threads > 0:
        torch.set_num_threads(int(args.threads))
    x, meta = load_features(args.features_pt, args.feature_key)
    if args.labels_jsonl:
        labels = load_labels_jsonl(args.labels_jsonl)
        label_meta = {"missing_rows": 0, "skipped_multi": 0}
    elif args.samples_jsonl:
        labels, label_meta = labels_from_samples(args.samples_jsonl, meta, args.exclude_multi)
    else:
        raise SystemExit("需要 --labels-jsonl 或 --samples-jsonl")
    if args.max_words:
        order = sorted({r["target"] for r in labels})
        keep = set(order[: args.max_words])
        labels = [r for r in labels if r["target"] in keep]
    label_summary = summarize_labels(labels)
    pca_dims = [int(v) for v in args.pca_dims.split(",") if v.strip() != ""]
    shrink_grid = [float(v) for v in args.shrink_grid.split(",")]
    ridge_grid = [float(v) for v in args.ridge_grid.split(",")]
    seeds = [int(v) for v in args.seeds.split(",")]
    results = []
    if args.mode in ("closed", "both"):
        for seed in seeds:
            split = split_rows(labels, val_frac=args.val_frac, test_frac=args.test_frac,
                               seed=seed, min_per_word=args.min_per_word)
            results.append(run_seed(x, labels, split, seed, pca_dims=pca_dims,
                                    shrink_grid=shrink_grid, ridge_grid=ridge_grid,
                                    floor_rel=args.floor_rel,
                                    bootstrap_reps=args.bootstrap_reps,
                                    bootstrap_seed=args.bootstrap_seed + seed % 1000,
                                    do_shuffle=args.label_shuffle_control))
    binary = None
    if args.mode in ("binary", "both"):
        binary = run_binary(x, labels, pca_dims=pca_dims, seeds=seeds,
                            min_pos=args.min_positives,
                            shrink_grid=shrink_grid, ridge_grid=ridge_grid,
                            floor_rel=args.floor_rel,
                            bootstrap_reps=args.bootstrap_reps,
                            bootstrap_seed=args.bootstrap_seed)
    out = {
        "schema": "jepa-concept-set-readout/v1",
        "features_pt": args.features_pt,
        "feature_key": args.feature_key,
        "n_rows_available": int(x.shape[0]),
        "dim": int(x.shape[1]),
        "label_meta": label_meta,
        "labels": label_summary,
        "config": {
            "min_per_word": args.min_per_word, "val_frac": args.val_frac,
            "test_frac": args.test_frac, "pca_dims": pca_dims,
            "shrink_grid": shrink_grid, "ridge_grid": ridge_grid,
            "floor_rel": args.floor_rel, "seeds": seeds,
            "bootstrap_reps": args.bootstrap_reps,
            "feature_meta": meta,
        },
        "results": results,
        "binary": binary,
        "boundary": "只读；不训练 encoder、不改默认；Gaussian/vMF 是表示几何诊断，不是可部署准确率。",
    }
    if args.group_holdout:
        out["group_holdout"] = group_holdout(x, labels, args)
    Path(args.output).parent.mkdir(parents=True, exist_ok=True)
    Path(args.output).write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"wrote {args.output}")
    return 0


def _average_precision(scores, labels):
    """AP：按分数降序，正例位置上的 precision 均值。"""
    s = torch.as_tensor(scores, dtype=torch.float64)
    y = torch.as_tensor(labels, dtype=torch.float64)
    order = torch.argsort(s, descending=True)
    y = y[order]
    tp = y.cumsum(0)
    k = torch.arange(1, y.numel() + 1, dtype=torch.float64)
    prec = tp / k
    pos = float(y.sum())
    return float((prec * y).sum() / pos) if pos > 0 else float("nan")


def _f1_at(scores, labels, thr):
    s = torch.as_tensor(scores, dtype=torch.float64)
    y = torch.as_tensor(labels, dtype=torch.bool)
    pred = s >= thr
    tp = int((pred & y).sum())
    fp = int((pred & ~y).sum())
    fn = int((~pred & y).sum())
    if tp == 0:
        return 0.0
    return 2.0 * tp / (2.0 * tp + fp + fn)


def _best_threshold(scores, labels):
    """在 val 上选最大化 F1 的阈值（候选为唯一分数）。"""
    s = torch.as_tensor(scores, dtype=torch.float64)
    cand = torch.unique(s)
    best_t, best_f = float(cand.max()) + 1e-9, -1.0
    for t in cand.tolist():
        f = _f1_at(s, labels, t)
        if f > best_f:
            best_f, best_t = f, t
    return best_t, best_f


def _word_bootstrap(deltas, reps, seed):
    """逐词 delta 的宏平均 bootstrap（词级重采样）。"""
    d = np.asarray([v for v in deltas if np.isfinite(v)], dtype=np.float64)
    if d.size == 0:
        return {"valid": False}
    rng = np.random.default_rng(seed)
    draws = [float(d[rng.integers(0, d.size, d.size)].mean()) for _ in range(int(reps))]
    draws.sort()
    return {"valid": True, "n_words": int(d.size),
            "delta_mean": float(d.mean()),
            "ci95": [draws[int(0.025 * (len(draws) - 1))],
                     draws[int(0.975 * (len(draws) - 1))]],
            "wins": int((d > 0).sum()), "losses": int((d < 0).sum()),
            "reps": int(reps), "seed": int(seed)}


def run_binary(x, labels, *, pca_dims, seeds, min_pos, shrink_grid, ridge_grid,
               floor_rel, bootstrap_reps, bootstrap_seed):
    """逐词隶属检验：正例 = 该词出现在 caption，负例 = 未出现。

    这是“词对应 Z 中一片区域”的直接形式：比较逐词协方差密度与原型 /
    线性头在 held-out 行上的 AP。多词 caption 是集合的正例，不做互斥。
    """
    present = [set(r["present"]) for r in labels]
    index = np.array([r["index"] for r in labels])
    n = len(index)
    out = {"seeds": {}, "config": {"min_pos": min_pos, "pca_dims": pca_dims}}
    for seed in seeds:
        rng = np.random.default_rng(seed)
        perm = rng.permutation(n)
        n_test = max(1, int(round(0.2 * n)))
        n_val = max(1, int(round(0.2 * n)))
        te, va, tr = perm[:n_test], perm[n_test:n_test + n_val], perm[n_test + n_val:]
        words = sorted({r["target"] for r in labels} | {w for s in present for w in s})
        seed_out = {"splits": {"train": int(len(tr)), "val": int(len(va)),
                               "test": int(len(te))}, "pca": {}}
        for r_dim in pca_dims:
            pca = _fit_pca(x[index[tr]], r_dim)
            pca_key = f"r={r_dim}" if r_dim else "r=full"
            xtr, xva, xte = x[index[tr]], x[index[va]], x[index[te]]
            # 中心化坐标：PCA 已减均值；全维时显式减训练均值
            shift = (xtr.mean(dim=0) if pca is None else
                     torch.zeros(int(pca[1].shape[1]), dtype=xtr.dtype))
            def centered(xx):
                return _apply_pca(xx, pca) - shift
            # 全局协方差（中心化坐标）作为收缩目标
            xtr_p = centered(xtr)
            mu_g = xtr_p.mean(dim=0)
            zc = xtr_p - mu_g
            cov_g = zc.t() @ zc / max(len(tr) - 1, 1)
            scale = float(torch.diagonal(cov_g).mean().clamp_min(1e-12))
            words_out, skipped = {}, {}
            for w in words:
                y_tr = torch.tensor([w in present[i] for i in tr])
                y_va = torch.tensor([w in present[i] for i in va])
                y_te = torch.tensor([w in present[i] for i in te])
                if int(y_tr.sum()) < min_pos or int(y_va.sum()) < 3 or int(y_te.sum()) < 3:
                    skipped[w] = {"n_train_pos": int(y_tr.sum()),
                                  "n_val_pos": int(y_va.sum()),
                                  "n_test_pos": int(y_te.sum())}
                    continue
                # 原型：train 估计（val 阈值），train+val 重估（test 分数）
                mean_tr = xtr[y_tr].mean(dim=0)
                mean_fit = torch.cat([xtr, xva])[torch.cat([y_tr, y_va])].mean(dim=0)
                sc_proto = _proto_scores(xte, mean_fit.unsqueeze(0),
                                         torch.tensor([1.0]), center=None)[:, 0]
                sc_proto_va = _proto_scores(xva, mean_tr.unsqueeze(0),
                                            torch.tensor([1.0]), center=None)[:, 0]
                # 中心化原型（中心化坐标）
                pos_p = centered(xtr[y_tr])
                mean_p_tr = pos_p.mean(dim=0)
                pos_fit_p = centered(torch.cat([xtr, xva])[torch.cat([y_tr, y_va])])
                mean_p_fit = pos_fit_p.mean(dim=0)
                xe_p = centered(xte)
                xv_p = centered(xva)
                sc_cent = (xe_p / xe_p.norm(dim=1, keepdim=True).clamp_min(1e-12)) @ \
                    (mean_p_fit / mean_p_fit.norm().clamp_min(1e-12))
                sc_cent_va = (xv_p / xv_p.norm(dim=1, keepdim=True).clamp_min(1e-12)) @ \
                    (mean_p_tr / mean_p_tr.norm().clamp_min(1e-12))
                # ridge（二分类）：val 选 λ，train+val 重拟合
                best_lam, best_ap = None, -1.0
                sc_ridge_va = None
                for lam in ridge_grid:
                    sc = _ridge_scores(xtr, y_tr.long(), 2, xva, lam)[:, 1]
                    ap = _average_precision(sc, y_va)
                    if ap > best_ap:
                        best_lam, best_ap, sc_ridge_va = lam, ap, sc
                fit_mask = torch.cat([y_tr, y_va]).long()
                x_fit = torch.cat([xtr, xva])
                sc_ridge = _ridge_scores(x_fit, fit_mask, 2, xte, best_lam)[:, 1]
                # 逐词 Gaussian：val 选 α，train+val 重拟合
                best_alpha, best_ap_g = None, -1.0
                sc_gauss_va = None
                for alpha in shrink_grid:
                    sc = _gauss_scores(xtr, y_tr.long(), 2, xva,
                                       mode="gauss_full", shrink=alpha,
                                       floor_rel=floor_rel, pca=pca)[:, 1]
                    ap = _average_precision(sc, y_va)
                    if ap > best_ap_g:
                        best_alpha, best_ap_g, sc_gauss_va = alpha, ap, sc
                sc_gauss = _gauss_scores(x_fit, fit_mask, 2, xte,
                                         mode="gauss_full", shrink=best_alpha,
                                         floor_rel=floor_rel, pca=pca)[:, 1]
                sc_diag = _gauss_scores(x_fit, fit_mask, 2, xte,
                                        mode="gauss_diag", shrink=best_alpha,
                                        floor_rel=floor_rel, pca=pca)[:, 1]
                sc_diag_va = _gauss_scores(xtr, y_tr.long(), 2, xva,
                                           mode="gauss_diag", shrink=best_alpha,
                                           floor_rel=floor_rel, pca=pca)[:, 1]
                # vMF：方向 + kappa；同词内常数不影响 AP
                phi_tr = mean_p_tr / mean_p_tr.norm().clamp_min(1e-12)
                cos_pos = (pos_p / pos_p.norm(dim=1, keepdim=True).clamp_min(1e-12)) @ phi_tr
                rbar = float(cos_pos.mean().clamp(-0.999999, 0.999999))
                kappa = float((xe_p.shape[1] - 1) / max(1e-6, 1.0 - rbar))
                phi_fit = mean_p_fit / mean_p_fit.norm().clamp_min(1e-12)
                sc_vmf = (xe_p / xe_p.norm(dim=1, keepdim=True).clamp_min(1e-12)) @ phi_fit
                sc_vmf_va = (xv_p / xv_p.norm(dim=1, keepdim=True).clamp_min(1e-12)) @ phi_tr

                def f1_from(sc_v, sc_t):
                    thr, _ = _best_threshold(sc_v, y_va)
                    return _f1_at(sc_t, y_te, thr)

                words_out[w] = {
                    "n_train_pos": int(y_tr.sum()), "n_val_pos": int(y_va.sum()),
                    "n_test_pos": int(y_te.sum()), "n_test_neg": int((~y_te).sum()),
                    "prevalence_test": float(y_te.float().mean()),
                    "ap": {
                        "prototype_raw": _average_precision(sc_proto, y_te),
                        "prototype_centered": _average_precision(sc_cent, y_te),
                        "ridge": _average_precision(sc_ridge, y_te),
                        "gauss_full": _average_precision(sc_gauss, y_te),
                        "gauss_diag": _average_precision(sc_diag, y_te),
                        "vmf": _average_precision(sc_vmf, y_te),
                    },
                    "f1": {
                        "prototype_raw": f1_from(sc_proto_va, sc_proto),
                        "prototype_centered": f1_from(sc_cent_va, sc_cent),
                        "ridge": f1_from(sc_ridge_va, sc_ridge),
                        "gauss_full": f1_from(sc_gauss_va, sc_gauss),
                        "gauss_diag": f1_from(sc_diag_va, sc_diag),
                        "vmf": f1_from(sc_vmf_va, sc_vmf),
                    },
                    "selected": {"ridge_lambda": best_lam, "gauss_alpha": best_alpha,
                                 "vmf_kappa": kappa},
                }
            # 宏平均与逐词 bootstrap
            def macro(key, sub):
                vals = [v[sub][key] for v in words_out.values()]
                return float(np.nanmean(vals)) if vals else float("nan")
            agg = {est: macro(est, "ap") for est in
                   ("prototype_raw", "prototype_centered", "ridge",
                    "gauss_full", "gauss_diag", "vmf")}
            f1_agg = {est: macro(est, "f1") for est in
                      ("prototype_raw", "prototype_centered", "ridge",
                       "gauss_full", "gauss_diag", "vmf")}
            deltas = {}
            for a, b in (("gauss_full", "ridge"), ("gauss_full", "prototype_centered"),
                         ("gauss_diag", "prototype_centered"),
                         ("vmf", "prototype_centered")):
                diffs = [v["ap"][a] - v["ap"][b] for v in words_out.values()]
                deltas[f"{b}->{a}"] = _word_bootstrap(diffs, bootstrap_reps, bootstrap_seed)
            seed_out["pca"][pca_key] = {
                "words": words_out, "skipped": skipped,
                "macro_ap": agg, "macro_f1": f1_agg, "deltas": deltas,
                "macro_prevalence": float(np.mean(
                    [v["prevalence_test"] for v in words_out.values()]))
                if words_out else float("nan"),
            }
        out["seeds"][str(seed)] = seed_out
    return out


def group_holdout(x, labels, args):
    """跨语义组迁移：共享协方差/PCA 从其他组估计，held-out 组用 nshot 行定均值。

    回答的是 C336 的协方差版本：若集合形状是“组特定”的，共享协方差在
    held-out 组上应显著差于该组自己 nshot 行重拟合的协方差。
    """
    from collections import defaultdict
    groups = defaultdict(list)
    for row in labels:
        if row["group"]:
            groups[row["group"]].append(row)
    nshots = [int(v) for v in args.group_nshot.split(",") if v.strip()]
    pca_dims = [int(v) for v in args.pca_dims.split(",") if v.strip()]
    out = {}
    for r in pca_dims:
        key = f"r={r}" if r else "r=full"
        out[key] = {}
        for g, rows in groups.items():
            by_word = defaultdict(list)
            for row in rows:
                by_word[row["target"]].append(row["index"])
            words = sorted(w for w, idx in by_word.items()
                           if len(idx) >= max(nshots) + 5)
            if len(words) < 3:
                continue
            other_rows = [row for row in labels
                          if row["group"] and row["group"] != g]
            if len(other_rows) < 20:
                continue
            pca = _fit_pca(x[[row["index"] for row in other_rows]], r)
            # 共享统计量在“其他组自己的词空间”里估计
            other_words = sorted({row["target"] for row in other_rows})
            ow_index = {w: i for i, w in enumerate(other_words)}
            xo = x[[row["index"] for row in other_rows]]
            yo = torch.tensor([ow_index[row["target"]] for row in other_rows])
            xo_p = _apply_pca(xo, pca)
            means_o, counts_o = class_stats(xo_p, yo, len(other_words))
            sw = within_cov(xo_p, yo, means_o, counts_o)
            scale = float(torch.diagonal(sw).mean().clamp_min(1e-12))
            inv, _ = _psd_floor(
                _shrink(sw, scale * torch.eye(sw.shape[0], dtype=x.dtype), 0.5),
                args.floor_rel * scale)
            wi = {w: i for i, w in enumerate(words)}
            per_n = {}
            for nshot in nshots:
                rng = np.random.default_rng(args.bootstrap_seed + nshot)
                adapt, test = [], []
                for w in words:
                    idx = np.array(by_word[w])
                    rng.shuffle(idx)
                    adapt.extend([(int(i), w) for i in idx[:nshot]])
                    test.extend([(int(i), w) for i in idx[nshot:]])
                if len(test) < 5:
                    continue
                y_te = torch.tensor([wi[w] for _, w in test])
                xt = x[[i for i, _ in test]]
                means = torch.zeros(len(words), x.shape[1], dtype=x.dtype)
                cnt = torch.zeros(len(words))
                for i, w in adapt:
                    means[wi[w]] += x[i]
                    cnt[wi[w]] += 1
                means = means / cnt.clamp_min(1).unsqueeze(1)
                # 1) 原型（余弦；全维时减其他组的全局均值）
                center = xo.mean(dim=0) if pca is None else None
                sc = _proto_scores(xt, means, cnt, center=center, pca=pca)
                hits = sc.argmax(1) == y_te
                macro, micro, _ = macro_micro(hits, y_te, len(words))
                # 2) 共享协方差（来自其他组，固定收缩 0.5）
                xte = _apply_pca(xt, pca)
                me = _apply_pca(means, pca)
                diff = xte.unsqueeze(0) - me.unsqueeze(1)  # [C,N,d]
                sc2 = -0.5 * torch.einsum("cnd,dd,cnd->cn", diff, inv, diff).t()
                hits2 = sc2.argmax(1) == y_te
                macro2, micro2, _ = macro_micro(hits2, y_te, len(words))
                # 3) held-out 组自己 nshot 行重拟合的逐词协方差
                sc3 = _gauss_scores(
                    torch.stack([x[i] for i, _ in adapt]),
                    torch.tensor([wi[w] for _, w in adapt]), len(words),
                    xt, mode="gauss_full", shrink=0.5,
                    floor_rel=args.floor_rel, pca=pca)
                hits3 = sc3.argmax(1) == y_te
                macro3, micro3, _ = macro_micro(hits3, y_te, len(words))
                per_n[nshot] = {"words": words, "n_test": len(test),
                                "n_adapt": len(adapt),
                                "prototype": {"macro": macro, "micro": micro},
                                "shared_cov": {"macro": macro2, "micro": micro2},
                                "perword_cov": {"macro": macro3, "micro": micro3}}
            if per_n:
                out[key][g] = per_n
    return out


if __name__ == "__main__":
    raise SystemExit(main())
