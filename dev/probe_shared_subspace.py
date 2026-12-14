#!/usr/bin/env python
r"""跨模态共享词子空间：图像探针投影到文本探针列空间后的词级 AP（只读）。

动机（C381 §5.8）：冻结锚 AP 只反映「Z 相对 166 个锚方向的朝向」，不反映两模态
共享子空间的大小。本工具用**两个监督线性探针**（各自岭回归到同一批 caption 多热
词标签）估计共享结构：

- \(W_{\rm img}\)（图像特征）与 \(W_{\rm txt}\)（文本特征），均按折内训练行拟合；
- 把 \(W_{\rm img}\) 投影到 \(W_{\rm txt}\) 的列空间：\(P_{\rm txt}W_{\rm img}\)；
- 分别用「共享部分」与「正交部分」给留出行的图像打分，按 `eval_anchor_ap.py`
  同一 AP 口径逐词计算，再对折取均值；
- 同时报投影能量比 \(\|P_{\rm txt}W_{\rm img}\|^2/\|W_{\rm img}\|^2\) 与主角余弦中位数。

用途：任何声称「扩大跨模态共享语义」的机制，应当抬高共享部分 AP 或投影能量比，
而不是只抬高冻结锚 AP。所有对象（features、captions、lexicon、folds、λ）由参数
给出，不写死某个 run。
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from dev.eval_anchor_gate import load_captions, load_siglip_tokenizer, tokenize  # noqa: E402
from dev.eval_anchor_ap import ap_per_word, load_features  # noqa: E402
from model.shared_concept import concept_labels  # noqa: E402


def parse_args(argv=None):
    p = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--features-dir", required=True)
    p.add_argument("--reference-features", required=True, help="init 特征（含 image/text_final_mean）")
    p.add_argument("--lexicon", required=True)
    p.add_argument("--captions", required=True)
    p.add_argument("--arms", default="control,pooled")
    p.add_argument("--folds", type=int, default=5)
    p.add_argument("--lambda", dest="lam", type=float, default=1.0)
    p.add_argument("--min-positives", type=int, default=5)
    p.add_argument("--seed", type=int, default=123)
    p.add_argument("--out", required=True)
    return p.parse_args(argv)


def load_pair(path: Path):
    if path.suffix == ".npz":
        b = np.load(path)
        return (torch.from_numpy(b["image_final_mean"]).float(),
                torch.from_numpy(b["text_final_mean"]).float())
    b = torch.load(path, map_location="cpu", weights_only=False)
    return b["image_final_mean"].float(), b["text_final_mean"].float()


def ridge(x: torch.Tensor, y: torch.Tensor, lam: float) -> torch.Tensor:
    xc = x - x.mean(0, keepdim=True)
    return torch.linalg.solve(xc.t() @ xc + float(lam) * torch.eye(x.size(1)),
                              xc.t() @ (y - y.mean(0, keepdim=True)))


def main(argv=None):
    args = parse_args(argv)
    lex = json.loads(Path(args.lexicon).read_text(encoding="utf-8"))
    lex_ids = [int(v) for v in lex["ids"]]
    tok, pad = load_siglip_tokenizer(lex.get("model"))
    caps = load_captions(args.captions, 0)
    ids, valid = tokenize(caps, tok, int(pad), int(lex.get("text_len") or 64))
    present, gold, active = concept_labels(ids, valid, torch.tensor(lex_ids))
    act = torch.where(active)[0]
    P = present.float()
    keep = [c for c in range(len(lex_ids))
            if int(P[act][:, c].sum()) >= int(args.min_positives)]
    g = gold[act]
    folds = torch.zeros(act.numel(), dtype=torch.long)
    rng = torch.Generator().manual_seed(args.seed)
    for c in torch.unique(g).tolist():
        idx = torch.where(g == c)[0]
        folds[idx[torch.randperm(len(idx), generator=rng)]] = \
            torch.arange(len(idx)) % int(args.folds)

    def ap_fold(s, rows):
        return float(np.mean([ap_per_word(s[:, c], P[rows][:, c] > 0.5) for c in keep]))

    arms = {"init": Path(args.reference_features)}
    for a in [x.strip() for x in args.arms.split(",") if x.strip()]:
        for ext in (".npz", ".pt"):
            p = Path(args.features_dir) / f"{a}{ext}"
            if p.exists():
                arms[a] = p
                break
        else:
            raise SystemExit(f"缺少 {a} 特征")

    out = {"protocol": {
        "features_dir": str(args.features_dir), "folds": int(args.folds),
        "lambda": float(args.lam), "words": len(keep),
        "active_rows": int(act.numel()), "min_positives": int(args.min_positives),
        "statistic": ("OOF per-fold AP averaged over folds; shared = image probe "
                      "restricted to text probe column span; orth = complement; "
                      "energy = ||P_txt W_img||^2/||W_img||^2."),
    }, "arms": {}}
    for name, path in arms.items():
        zi, zt = load_pair(path)
        r = {"image_probe": [], "text_probe": [], "shared": [], "orth": []}
        for f in range(int(args.folds)):
            tr, te = act[folds != f], act[folds == f]
            wi, wt = ridge(zi[tr], P[tr], args.lam), ridge(zt[tr], P[tr], args.lam)
            qi, _ = torch.linalg.qr(wi)
            qt, _ = torch.linalg.qr(wt)
            proj = qt @ (qt.t() @ wi)
            orth = wi - proj
            mu_i, mu_t = zi[tr].mean(0, keepdim=True), zt[tr].mean(0, keepdim=True)
            r["image_probe"].append(ap_fold((zi[te] - mu_i) @ wi, te))
            r["text_probe"].append(ap_fold((zt[te] - mu_t) @ wt, te))
            r["shared"].append(ap_fold((zi[te] - mu_i) @ proj, te))
            r["orth"].append(ap_fold((zi[te] - mu_i) @ orth, te))
            if f == 0:
                r["energy_frac"] = float(proj.norm() ** 2 / wi.norm() ** 2)
                r["cos_median"] = float(torch.linalg.svdvals(qi.t() @ qt).median())
        out["arms"][name] = {
            k: (float(np.mean(v)) if isinstance(v, list) else float(v))
            for k, v in r.items()}
        s = out["arms"][name]
        print(f"{name:13s} img {s['image_probe']:.4f} txt {s['text_probe']:.4f} "
              f"shared {s['shared']:.4f} orth {s['orth']:.4f} "
              f"energy {s['energy_frac']:.3f} cos_med {s['cos_median']:.3f}")
    Path(args.out).write_text(json.dumps(out, ensure_ascii=False, indent=2) + "\n",
                              encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
