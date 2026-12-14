#!/usr/bin/env python
r"""跨模态相对几何只读探针：CCA 谱 + 正交 Procrustes 残差（CPU、参数化）。

**回答的问题。** 两个模态的样本级表示各自「形状健康」时，它们之间是否存在一个
可迁移的线性共享子空间与相对标架？还是只有共模？

两个量（都是 §2.2.115 的结构性盲区在数据侧的对应判据）：

1. **CCA 谱**：在拟合流上估计 ridge-CCA，只读 held-out 流上的 canonical
   correlation。谱若只有 top-1 接近 1、其余接近 0，说明共享子空间就是共模
   方向；谱若整体近 0，说明当前表示里没有可迁移的跨模态线性共享结构。
2. **正交标架残差**：在拟合流交叉协方差上做正交 Procrustes，得到单一
   \(W=UV^\top\)，在 held-out 流上报归一化残差与 alignment；同时给配对打乱
   的零假设。残差接近 null ⇒ 相对标架不可估计，而不是"权重没调好"。

**为什么这两个量而不是谱正则。** 谱势 / GSP / 核谱只依赖单个协方差谱，对
正交共轭 \(Q^\top\Sigma Q\) 严格不变（Lean `FrameBlindness.spectralFunctional_invariant`），
因此它们在数学上看不见相对标架；CCA 与 Procrustes 直接读交叉协方差，是少数
对该方向敏感的量。

**输入契约。** 一个 `.pt` blob（dict），含两个 `[N,d]` 行级特征（每个样本一个
向量，通常是 pooled 读出），默认为 `export_eval_pooled_features.py` 写出的
`image_final_mean` / `text_final_mean`。行顺序即配对顺序。不接受 token 级
`[N,L,d]`：token 集合没有天然对应关系，逐 token 的 CCA/Procrustes 需要另定
对应口径，不在本入口内假装。

**只读 held-out。** `cca.train_summary` 只用于看样本内过拟合程度：$n_{\text{train}}$
与 $d$ 同量级时 ridge-CCA 的样本内 canonical correlation 会大量接近 1，不能当
"共享子空间很大"的证据；判读一律用 `cca.held_out` 与 `procrustes`/`null`。

只读：不加载 ckpt、不训练、不写模型或运行状态；结论只描述该 blob 的线性几何，
不证明语义对齐、因果使用或训练收益。

用法::

  python dev/probe_crossmodal_geometry.py \
    --features-pt experiments/<run>/raw/feats.pt \
    --output experiments/<run>/raw/crossmodal_geometry.json
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from dev.common.cca import (  # noqa: E402
    fit_cca_rows,
    orthogonal_procrustes,
    projections,
    rotation_defect,
    row_canonical_corr,
)
from dev.common.retrieval_geometry import (  # noqa: E402
    deterministic_split,
    permutation_p_value,
)

BOUNDARY = (
    "只读：描述给定 blob 的线性跨模态几何，不是互信息、不是完整 token 信息上界；"
    "CCA/Procrustes 只覆盖线性可迁移结构，fitted on train、report on held-out；"
    "打乱配对零假设只控制配对，不控制样本选择与 ckpt 特异性；"
    "residual_ratio 必须看幅度（≈1 即与 null 同量级），单独的小 p 值不算对齐证据；"
    "谱不变性只说明谱正则不能代替该约束，不证明任何新损失有收益。"
)


def parse_args(argv=None):
    p = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--features-pt", required=True,
                   help="含两个 [N,d] 行级特征的 .pt blob")
    p.add_argument("--output", required=True, help="结果 JSON 路径")
    p.add_argument("--image-key", default="image_final_mean")
    p.add_argument("--text-key", default="text_final_mean")
    p.add_argument("--ridge", type=float, default=1e-3)
    p.add_argument("--modes", type=int, default=8,
                   help="report 的 canonical 方向数")
    p.add_argument("--seed", type=int, default=123)
    p.add_argument("--train-frac", type=float, default=0.6)
    p.add_argument("--val-frac", type=float, default=0.2)
    p.add_argument("--min-rows", type=int, default=20)
    p.add_argument("--permutations", type=int, default=200,
                   help="打乱配对零假设次数；0 表示跳过")
    p.add_argument("--normalize", choices=["none", "rows"], default="none")
    return p.parse_args(argv)


def _load_rows(path: Path, image_key: str, text_key: str, normalize: str):
    blob = torch.load(path, map_location="cpu", weights_only=False)
    if not isinstance(blob, dict):
        raise SystemExit(f"{path} 不是 dict blob（得到 {type(blob).__name__}）")
    missing = [k for k in (image_key, text_key) if k not in blob]
    if missing:
        raise SystemExit(
            f"{path} 缺少键 {missing}；可用键={sorted(blob.keys())}。"
            "需要行级 [N,d] 特征，token 级 [N,L,d] 不在本入口口径内。")
    x = torch.as_tensor(blob[image_key]).double()
    y = torch.as_tensor(blob[text_key]).double()
    if x.dim() != 2 or y.dim() != 2:
        raise SystemExit(
            f"需要 [N,d] 行级特征，得到 image={tuple(x.shape)} text={tuple(y.shape)}")
    if x.size(0) != y.size(0):
        raise SystemExit(f"行数不配对：image={x.size(0)} text={y.size(0)}")
    if x.size(1) != y.size(1):
        raise SystemExit(f"维度不同：image d={x.size(1)} text d={y.size(1)}")
    keep = torch.isfinite(x).all(dim=1) & torch.isfinite(y).all(dim=1)
    if not bool(keep.all()):
        x, y = x[keep], y[keep]
    if normalize == "rows":
        x, y = F.normalize(x, dim=1), F.normalize(y, dim=1)
    if x.size(0) < 5:
        raise SystemExit(f"有效行数太少：{x.size(0)}")
    return x, y, int(keep.sum())


def _cca_summary(values: torch.Tensor, top: int = 8) -> dict:
    """canonical correlation 的简单摘要。

    这里**不能**复用谱摘要（PR/rank99 是特征值的口径）：canonical correlation
    不是方差占比，其平方和不是能量；只报头部值与阈值计数。
    """
    v = values.double().clamp(-1.0, 1.0)
    return {
        "top": [float(t) for t in v[:min(top, int(v.numel()))]],
        "sum_sq": float(v.square().sum()),
        "count_gt_0.5": int((v > 0.5).sum()),
        "count_gt_0.3": int((v > 0.3).sum()),
        "count_gt_0.1": int((v > 0.1).sum()),
        "n": int(v.numel()),
    }


def _mean_share(rows: torch.Tensor) -> float:
    """全局均值方向占总能量的比例：接近 1 表示共模主导。"""
    energy = float(rows.square().sum(dim=1).mean())
    if energy <= 0.0:
        return float("nan")
    return float(rows.mean(dim=0).square().sum() / energy)


def _procrustes_eval(xtr, ytr, xev, yev, rank_cap: int):
    n_tr = int(xtr.size(0))
    d = int(xtr.size(1))
    cxy = xtr.t() @ ytr / n_tr
    rank = max(1, min(int(rank_cap), n_tr, d))
    w, r, s = orthogonal_procrustes(cxy, rank)
    w = w.to(xev.dtype)
    n_ev = max(int(xev.size(0)), 1)
    num = float((xev @ w - yev).square().sum())
    den = float(xev.square().sum() + yev.square().sum())
    residual = num / max(den, 1e-12)
    cxx = xev.t() @ xev / n_ev
    cyy = yev.t() @ yev / n_ev
    cxy = xev.t() @ yev / n_ev
    cross = float(torch.trace(w.t() @ cxy))
    scale = max(float(torch.trace(cxx)) * float(torch.trace(cyy)), 1e-12) ** 0.5
    return {
        "rank": int(r),
        "residual_ratio": residual,
        "alignment": cross / scale,
        "rotation_defect": rotation_defect(w),
        "top_singular": [float(v) for v in s[:min(4, int(s.numel()))]],
    }


def main(argv=None):
    args = parse_args(argv)
    path = Path(args.features_pt)
    x, y, n_valid = _load_rows(
        path, args.image_key, args.text_key, args.normalize)
    n, d = int(x.size(0)), int(x.size(1))
    if n < int(args.min_rows):
        raise SystemExit(f"有效行数 {n} < --min-rows {args.min_rows}")

    train, val, test = deterministic_split(
        n, seed=args.seed, train_frac=args.train_frac, val_frac=args.val_frac)
    eval_idx = val if int(val.numel()) >= 5 else test
    if int(eval_idx.numel()) < 5:
        raise SystemExit(f"held-out 行数太少：{int(eval_idx.numel())}")

    mu_x = x[train].mean(dim=0)
    mu_y = y[train].mean(dim=0)
    xtr, ytr = x[train] - mu_x, y[train] - mu_y
    xev, yev = x[eval_idx] - mu_x, y[eval_idx] - mu_y

    model = fit_cca_rows(xtr, ytr, args.ridge)
    modes = max(1, min(int(args.modes), int(model["s"].numel())))
    px, py = projections(model, modes)
    cca_fit = [float(v) for v in model["s"][:modes]]
    cca_eval = [float(v) for v in row_canonical_corr(xev, yev, px, py)]
    procrustes = _procrustes_eval(xtr, ytr, xev, yev, rank_cap=min(n, d))

    null = None
    if int(args.permutations) > 0:
        gen = torch.Generator(device="cpu").manual_seed(int(args.seed) + 17)
        res_vals, cca_vals = [], []
        for _ in range(int(args.permutations)):
            perm = torch.randperm(n, generator=gen)
            yp = y[perm]
            yp_tr = yp[train] - yp[train].mean(dim=0)
            yp_ev = yp[eval_idx] - yp[train].mean(dim=0)
            m = fit_cca_rows(xtr, yp_tr, args.ridge)
            px_, py_ = projections(m, modes)
            cca_vals.append(float(row_canonical_corr(xev, yp_ev, px_, py_)[0]))
            res_vals.append(
                _procrustes_eval(xtr, yp_tr, xev, yp_ev, rank_cap=min(n, d))
                ["residual_ratio"])
        res_t = torch.tensor(res_vals, dtype=torch.float64)
        null = {
            "permutations": int(args.permutations),
            "residual_mean": float(res_t.mean()),
            "residual_p05": float(torch.quantile(res_t, 0.05)),
            "residual_gap": float(res_t.mean() - procrustes["residual_ratio"]),
            "residual_p_value": float(
                (1 + int((res_t <= procrustes["residual_ratio"]).sum()))
                / (int(args.permutations) + 1)),
            "top1_cca_mean": float(torch.tensor(cca_vals).mean()),
            "top1_cca_p_value": permutation_p_value(cca_vals, cca_eval[0]),
        }

    result = {
        "features_pt": str(path),
        "image_key": args.image_key,
        "text_key": args.text_key,
        "rows": {"total": n, "valid": n_valid, "train": int(train.numel()),
                 "held_out": int(eval_idx.numel()), "dim": d},
        "protocol": {
            "normalize": args.normalize,
            "ridge": float(args.ridge),
            "seed": int(args.seed),
            "train_frac": float(args.train_frac),
            "val_frac": float(args.val_frac),
            "center": "train mean subtracted from both wings",
        },
        "common_mode_share": {
            "image": _mean_share(x[eval_idx]),
            "text": _mean_share(y[eval_idx]),
        },
        "cca": {
            "fit": cca_fit,
            "held_out": cca_eval,
            "train_summary": _cca_summary(model["s"]),
        },
        "procrustes": procrustes,
        "null": null,
        "boundary": BOUNDARY,
    }

    out = Path(args.output)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")

    head = " ".join(f"{v:.3f}" for v in cca_eval[:4])
    print(f"rows={n} d={d} cca_held_out=[{head}] "
          f"residual={procrustes['residual_ratio']:.3f} "
          f"alignment={procrustes['alignment']:.3f} -> {out}")


if __name__ == "__main__":
    main()
