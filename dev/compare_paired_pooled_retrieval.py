#!/usr/bin/env python3
"""两臂 paired pooled 特征对照：**无标签** instance 检索 + 几何诊断（只读、CPU）。

回答的问题：把 A 臂换成 B 臂后，pooled Z 的**无标签** instance 容量是否受损？
它不使用任何词表 / 锚 / 类标签，因此与"用同一标签集拟合的线性读出"是独立的
证据通道（后者对同一监督是循环的）。

输入是两份行对齐的 pooled 特征导出（同一 stream draw、同一行序，通常只差 ckpt），
键名由 `--image-key` / `--text-key` 指定。两臂共享同一确定性划分，holdout 行上：

- 原始余弦 i2t / t2i 的 top1、MRR、median rank，逐臂报告；
- 行级置换零假设（打乱配对）的 p95 与单侧 p；
- **配对 bootstrap**：两臂共用行索引，报 ΔMRR / Δtop1 的均值与 CI95；
- `dev/common/retrieval_geometry.energy_diagnostics`：centered PR/d、rank99、
  共同均值能量占比、逐维平方能量；
- 两臂逐行 MRR 的 Spearman 相关（行级 tie 结构是否被重排）。

边界：有限样本下的 paired-instance 检索（Flickr 抽样、单语料），不做变换拟合、
不证明语义接地 / 因果 / 非线性信息保留；bootstrap 固定整张 holdout 打分矩阵、
只对"行"重采样，因此不覆盖 gallery 组成变化带来的方差；train 流行可能已被训练
见过（由调用方标注）。

例：
  python dev/compare_paired_pooled_retrieval.py \
    --baseline feats_p0h.pt --treatment feats_s100.pt \
    --image-key image_final_mean --text-key text_final_mean \
    --output pair.json
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from dev.common.retrieval_geometry import (  # noqa: E402
    cosine_scores,
    deterministic_split,
    energy_diagnostics,
    pairing_permutation_null,
    retrieval_metrics,
)


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def load_pair(path: Path, image_key: str, text_key: str):
    if path.suffix.lower() == ".npz":
        with np.load(path) as z:
            if image_key not in z or text_key not in z:
                raise SystemExit(f"{path}: 缺少 {image_key}/{text_key}；可用键={list(z.files)}")
            image = torch.from_numpy(z[image_key]).float()
            text = torch.from_numpy(z[text_key]).float()
        if image.shape != text.shape:
            raise SystemExit(f"{path}: image/text 形状不一致 {tuple(image.shape)} vs {tuple(text.shape)}")
        return image, text, {}
    blob = torch.load(path, map_location="cpu", weights_only=False)
    if not isinstance(blob, dict) or image_key not in blob or text_key not in blob:
        raise SystemExit(f"{path}: 缺少 {image_key}/{text_key}；可用键={sorted(blob)}")
    image = blob[image_key].float()
    text = blob[text_key].float()
    if image.shape != text.shape:
        raise SystemExit(f"{path}: image/text 形状不一致 {tuple(image.shape)} vs {tuple(text.shape)}")
    meta = blob.get("meta") if isinstance(blob.get("meta"), dict) else {}
    return image, text, meta


def per_row_values(metrics: dict) -> tuple[np.ndarray, np.ndarray]:
    """把 i2t/t2i 两侧的秩折成逐行统计量（均值即 mean_mrr / mean_top1）。"""
    r_i = np.asarray(metrics["i2t"]["ranks"], dtype=np.float64)
    r_t = np.asarray(metrics["t2i"]["ranks"], dtype=np.float64)
    mrr = 0.5 * (1.0 / r_i + 1.0 / r_t)
    top1 = 0.5 * ((r_i == 1).astype(np.float64) + (r_t == 1).astype(np.float64))
    return mrr, top1


def paired_bootstrap(delta: np.ndarray, reps: int, seed: int) -> dict:
    rng = np.random.default_rng(seed)
    n = int(delta.size)
    idx = rng.integers(0, n, size=(reps, n))
    means = delta[idx].mean(axis=1)
    return {
        "mean": float(delta.mean()),
        "ci95": [float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))],
        "p_gt0": float((means > 0).mean()),
        "reps": int(reps),
    }


def spearman(a: np.ndarray, b: np.ndarray) -> float:
    ra = np.argsort(np.argsort(a)).astype(np.float64)
    rb = np.argsort(np.argsort(b)).astype(np.float64)
    ra -= ra.mean()
    rb -= rb.mean()
    denom = float(np.sqrt((ra * ra).sum() * (rb * rb).sum()))
    return float((ra * rb).sum() / denom) if denom > 0 else 0.0


def arm_block(image: torch.Tensor, text: torch.Tensor, holdout: torch.Tensor,
              permutations: int, perm_seed: int) -> dict:
    scores = cosine_scores(image[holdout], text[holdout])
    metrics = retrieval_metrics(scores, include_ranks=True)
    null = pairing_permutation_null(scores, permutations=permutations, seed=perm_seed)
    return {
        "holdout": metrics,
        "permutation_null": {k: v for k, v in null.items()
                             if k not in ("top1_values", "mrr_values")},
    }


def subspace_overlap(a: torch.Tensor, b: torch.Tensor, ranks: list[int]) -> dict:
    r"""两臂 centered 行空间的主子空间对照（只读）。

    对每个 rank k：取各自的 top-k 右奇异向量 `Va`、`Vb`（k×d，正交行），报

    - `overlap` = ‖Va Vbᵀ‖_F² / k ∈ [0,1]：A 的 top-k 子空间有多少落在 B 的
      top-k 子空间里（k 个主方向平均，1 = 完全重合）；
    - `energy_share_a/b` = top-k 特征值占各自 centered 迹的比例；
    - 主角度余弦的 min / median。

    它区分"幅度/尺度收缩"（overlap 高、energy_share 同步）与"谱重排/方向丢失"
    （overlap 低或 only-top-1 保留）。不做对齐、不拟合任何映射。
    """
    za = (a.double() - a.double().mean(dim=0))
    zb = (b.double() - b.double().mean(dim=0))
    _, sa, va = torch.linalg.svd(za, full_matrices=False)
    _, sb, vb = torch.linalg.svd(zb, full_matrices=False)
    ea = sa.square()
    eb = sb.square()
    ta, tb = float(ea.sum()), float(eb.sum())
    out = {}
    for k in ranks:
        k = min(int(k), va.size(0), vb.size(0))
        if k < 1:
            continue
        ca = torch.linalg.svdvals(va[:k] @ vb[:k].t())
        out[str(k)] = {
            "overlap": float((va[:k] @ vb[:k].t()).square().sum()) / k,
            "energy_share_baseline": float(ea[:k].sum()) / max(ta, 1e-12),
            "energy_share_treatment": float(eb[:k].sum()) / max(tb, 1e-12),
            "principal_cos_min": float(ca.min().clamp(0.0, 1.0)),
            "principal_cos_median": float(ca.median().clamp(0.0, 1.0)),
        }
    return out


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--baseline", required=True, help="A 臂 pooled 特征 .pt")
    p.add_argument("--treatment", required=True, help="B 臂 pooled 特征 .pt")
    p.add_argument("--image-key", default="image_final_mean")
    p.add_argument("--text-key", default="text_final_mean")
    p.add_argument("--seed", type=int, default=123, help="共享划分的置换种子")
    p.add_argument("--permutations", type=int, default=300)
    p.add_argument("--permutation-seed", type=int, default=20261212)
    p.add_argument("--bootstrap", type=int, default=2000)
    p.add_argument("--bootstrap-seed", type=int, default=323)
    p.add_argument("--subspace-ranks", default="8,16,32",
                   help="两臂主子空间 overlap 的 rank 列表；置空则跳过")
    p.add_argument("--label", default="", help="写进报告的臂说明（不参与计算）")
    p.add_argument("--output", required=True)
    return p.parse_args(argv)


def main(argv=None) -> int:
    args = parse_args(argv)
    base_path, trt_path = Path(args.baseline), Path(args.treatment)
    xb, tb, mb = load_pair(base_path, args.image_key, args.text_key)
    xt, tt, mt = load_pair(trt_path, args.image_key, args.text_key)
    if xb.shape != xt.shape:
        raise SystemExit(f"两臂行数/维度不一致：{tuple(xb.shape)} vs {tuple(xt.shape)}")
    n = int(xb.size(0))
    subspace_ranks = [int(v) for v in str(args.subspace_ranks).split(",") if v.strip()] \
        if args.subspace_ranks else []
    train, val, holdout = deterministic_split(n, seed=args.seed)
    hb = arm_block(xb, tb, holdout, args.permutations, args.permutation_seed)
    ht = arm_block(xt, tt, holdout, args.permutations, args.permutation_seed)
    mrr_b, top1_b = per_row_values(hb["holdout"])
    mrr_t, top1_t = per_row_values(ht["holdout"])
    report = {
        "schema": "jepa_paired_pooled_retrieval/v1",
        "label": args.label or None,
        "inputs": {
            "baseline": {"path": str(base_path.resolve()), "sha256": _sha256(base_path),
                         "meta": mb},
            "treatment": {"path": str(trt_path.resolve()), "sha256": _sha256(trt_path),
                          "meta": mt},
        },
        "protocol": {
            "rows": n,
            "split": "deterministic 60/20/20 permutation",
            "split_seed": args.seed,
            "holdout_rows": int(holdout.numel()),
            "chance_top1": 1.0 / int(holdout.numel()),
            "bootstrap": "row-level paired resampling of per-row metrics, "
                         "score matrix fixed on full holdout",
            "boundary": "label-free paired-instance retrieval only; no semantic/"
                        "causal/nonlinear claim; gallery composition held fixed",
        },
        "arms": {"baseline": hb, "treatment": ht},
        "delta": {
            "mean_mrr": paired_bootstrap(mrr_t - mrr_b, args.bootstrap, args.bootstrap_seed),
            "mean_top1": paired_bootstrap(top1_t - top1_b, args.bootstrap, args.bootstrap_seed),
            "ratio_mrr": float(mrr_t.mean() / max(mrr_b.mean(), 1e-12)),
            "ratio_top1": float(top1_t.mean() / max(top1_b.mean(), 1e-12)),
        },
        "row_rank_spearman_mrr": spearman(mrr_b, mrr_t),
        "subspace": {
            "image": subspace_overlap(xb, xt, subspace_ranks),
            "text": subspace_overlap(tb, tt, subspace_ranks),
        },
        "energy": {
            "baseline_image": energy_diagnostics(xb),
            "treatment_image": energy_diagnostics(xt),
            "baseline_text": energy_diagnostics(tb),
            "treatment_text": energy_diagnostics(tt),
            "baseline_image_holdout": energy_diagnostics(xb[holdout]),
            "treatment_image_holdout": energy_diagnostics(xt[holdout]),
        },
    }
    out = Path(args.output)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=1) + "\n", encoding="utf-8")
    d = report["delta"]
    print(f"[pair] holdout={int(holdout.numel())} chance={1.0/int(holdout.numel()):.4f}")
    print(f"[pair] MRR  {mrr_b.mean():.4f} -> {mrr_t.mean():.4f} "
          f"(ratio {d['ratio_mrr']:.3f}, delta {d['mean_mrr']['mean']:+.4f} "
          f"CI[{d['mean_mrr']['ci95'][0]:+.4f},{d['mean_mrr']['ci95'][1]:+.4f}])")
    print(f"[pair] top1 {top1_b.mean():.4f} -> {top1_t.mean():.4f} "
          f"(ratio {d['ratio_top1']:.3f}, delta {d['mean_top1']['mean']:+.4f} "
          f"CI[{d['mean_top1']['ci95'][0]:+.4f},{d['mean_top1']['ci95'][1]:+.4f}])")
    print(f"[pair] PR/d image {report['energy']['baseline_image']['centered_pr_over_d']:.4f}"
          f" -> {report['energy']['treatment_image']['centered_pr_over_d']:.4f}")
    for k, row in report["subspace"]["image"].items():
        print(f"[pair] image top{k} overlap {row['overlap']:.3f} "
              f"energy_share {row['energy_share_baseline']:.3f}->{row['energy_share_treatment']:.3f} "
              f"cos_min {row['principal_cos_min']:.3f}")
    print(f"[done] {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
