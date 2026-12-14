#!/usr/bin/env python
"""两 ckpt 的 token 位移与谱夹层证书（只读；CPU/GPU 均可，参数化）。

回答一个具体问题：C354 这类"语义目标训练后 token PR/d 掉到 0.60×"的塌缩，
是否能被 §2.2.96 P4 的 Weyl 夹层**用实测位移解释**？即

    PR/d(S) ≥ (Σλ⁰ − d·η)² / (d·Σ(λ⁰+η)²),   η = ‖C − C⁰‖₂

其中 C⁰、C 是两 ckpt 在同一图像上的**去中心 token 矩阵**，λ⁰ 为 C⁰ 的样本谱。
若实测 PR/d 明显高于该下界，说明塌缩不是"逐 token 位移"能解释的（球约束无效）；
若接近，则球/残差证书可以作为设计工具，ε 由 (96.8) 反解。

同时报告：
* ε_max / ε_mean（逐 token 位移，`max_j‖s_j−s⁰_j‖` / 均值）；
* 共模位移 `‖mean(s) − mean(s⁰)‖` 与去中心后残差范数（区分"整体平移"与"形变"）；
* 每个图像的 P4 下界与实测 PR/d（可逐图比较，不只均值）。

不训练、不写模型；输出 JSON。用法::

  python dev/probe_token_displacement.py --ckpt-a <anchor.pt> --ckpt-b <cand.pt> \
      --eval-pt <eval1024.pt> --limit 16 --device cpu --output out.json
"""
from __future__ import annotations

import argparse
import json
import statistics as st
import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from dev.common.ckpt import build_model  # noqa: E402
from dev.probe_anchor_token_readout import cache_tokens, pr_over_d  # noqa: E402


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--ckpt-a", required=True, help="锚/源 ckpt（如 p0h）")
    p.add_argument("--ckpt-b", required=True, help="候选 ckpt（训练后）")
    p.add_argument("--eval-pt", required=True, help="固定 eval 集（含图像）")
    p.add_argument("--limit", type=int, default=16, help="图像数（CPU 建议 16）")
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--output", required=True)
    return p.parse_args(argv)


def _centered(x: torch.Tensor) -> torch.Tensor:
    return x - x.mean(0, keepdim=True)


def _pr_from_cov(c: torch.Tensor) -> float:
    lam = torch.linalg.svdvals(c).pow(2)
    s = float(lam.sum())
    if s <= 0:
        return 0.0
    return float(s * s / (lam.pow(2).sum() * c.size(1)))


def _p4_lower(c0: torch.Tensor, eta: float) -> float:
    lam0 = torch.linalg.svdvals(c0).pow(2)
    d = c0.size(1)
    num = float(lam0.sum()) - d * eta
    if num <= 0:
        return 0.0
    den = d * float((lam0 + eta).pow(2).sum())
    return float(num * num / den) if den > 0 else 0.0


def main(argv=None):
    args = parse_args(argv)
    dev = torch.device(args.device)
    rows = []
    for tag, path in (("a", args.ckpt_a), ("b", args.ckpt_b)):
        blob = torch.load(path, map_location="cpu", weights_only=False)
        _, _, model = build_model(blob, dev)
        model.eval()
        tok, valid, _ = cache_tokens(model, args.eval_pt, dev, int(args.limit))
        rows.append((path, tok, valid))
        del model
    (pa, sa, va), (pb, sb, vb) = rows
    if not torch.equal(va, vb):
        raise SystemExit("两 ckpt 的有效 token 掩码不一致：不可逐 token 比较")

    per = []
    for i in range(sa.size(0)):
        m = va[i]
        s0 = sa[i][m].float()
        s = sb[i][m].float()
        if s0.size(0) < 8:
            continue
        c0, c = _centered(s0), _centered(s)
        e = c - c0
        eta = float(torch.linalg.svdvals(e)[0])          # ‖E‖₂
        fro = float(e.norm())
        disp = (s - s0).norm(dim=1)                       # 逐 token 位移
        common = float((s.mean(0) - s0.mean(0)).norm())
        pr0, pr = _pr_from_cov(c0), _pr_from_cov(c)
        per.append({
            "img": i, "tokens": int(s0.size(0)),
            "eps_max": float(disp.max()), "eps_mean": float(disp.mean()),
            "eps_median": float(disp.median()),
            "common_mode_shift": common,
            "residual_eta2": eta, "residual_fro": fro,
            "pr0": pr0, "pr": pr,
            "p4_lower": _p4_lower(c0, eta),
            "p4_ratio_obs_over_lower": (pr / _p4_lower(c0, eta)) if _p4_lower(c0, eta) > 0 else None,
        })
    if not per:
        raise SystemExit("没有可比较的图像（有效 token 太少）")

    def mean(k):
        vals = [r[k] for r in per if r[k] is not None]
        return float(sum(vals) / len(vals)) if vals else None

    out = {
        "ckpt_a": pa, "ckpt_b": pb, "eval_pt": args.eval_pt,
        "images": len(per),
        "eps_max_mean": mean("eps_max"), "eps_mean": mean("eps_mean"),
        "eps_median_mean": mean("eps_median"),
        "common_mode_shift_mean": mean("common_mode_shift"),
        "residual_eta2_mean": mean("residual_eta2"),
        "pr0_mean": mean("pr0"), "pr_mean": mean("pr"),
        "p4_lower_mean": mean("p4_lower"),
        "pr_retain": (mean("pr") / mean("pr0")) if mean("pr0") else None,
        "p4_lower_over_pr0": (mean("p4_lower") / mean("pr0")) if mean("pr0") else None,
        "observed_over_p4_lower": (mean("pr") / mean("p4_lower")) if mean("p4_lower") else None,
        "p4_lower_median": float(st.median([r["p4_lower"] for r in per])),
        "pr_median": float(st.median([r["pr"] for r in per])),
        "per_image": per,
        "reading": "若 observed_over_p4_lower >> 1，则塌缩不能被逐 token 位移解释（球约束不够）；"
                   "若 ≈1，则 P4 可作为设计工具，ε 由 (96.8) 反解。",
    }
    print(json.dumps({k: v for k, v in out.items() if k != "per_image"},
                     indent=2, ensure_ascii=False))
    Path(args.output).write_text(json.dumps(out, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
