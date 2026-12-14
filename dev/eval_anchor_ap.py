#!/usr/bin/env python
"""固定文本锚的逐词跨图像 AP 评测（features 目录，不训练、不需要 ckpt）。

对每个 active 行 i 与词 c，用 image pooled Z 与锚行的 cosine 给 (i,c) 打分；正例
是 caption 含 c 的行。逐词 AP，macro 只在正例 >= ``--min-positives`` 的词上平均。
同时报告：

- ``raw`` 与 ``centered``（减 train-pool 全局均值、锚减锚均值）两种读数；
- ``balanced``：按词正例率四分位等权平均，避免高频词主导；
- ``null``：caption 行置换 T 次与随机分数 T 次，给出 lift；
- 每个臂的 text 侧 AP（同一锚读 text pooled Z），作为接口上限参考。

所有对象（features、anchor、lexicon、captions、min-positives、null reps）由参数
给出；缺特征失败关闭。边界：AP 对词频/场景先验敏感，必须与 null、balanced 和
逐词表一起报告，不能只报一个 macro。
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from dev.eval_anchor_gate import (  # noqa: E402
    load_anchor, load_captions, load_siglip_tokenizer, tokenize,
)
from model.shared_concept import concept_labels  # noqa: E402


def parse_args(argv=None):
    p = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--features-dir", required=True)
    p.add_argument("--reference-features", required=True,
                   help="init 特征（.pt 或 .npz，含 image_final_mean）")
    p.add_argument("--anchor", required=True)
    p.add_argument("--lexicon", required=True)
    p.add_argument("--captions", required=True)
    p.add_argument("--arms", default="control,pooled,raw_mil,centered_mil")
    p.add_argument("--min-positives", type=int, default=5)
    p.add_argument("--null-reps", type=int, default=20)
    p.add_argument("--bootstrap-pairs", default="",
                   help="形如 pooled:control,pooled:init；逐行重采样 AP 差的 95%% CI")
    p.add_argument("--bootstrap-reps", type=int, default=1000)
    p.add_argument("--windows", default="",
                   help="可选，形如 0:512,512:1024；在每个行窗内独立重算 AP/null")
    p.add_argument("--seed", type=int, default=2026)
    p.add_argument("--out", required=True)
    return p.parse_args(argv)


def load_features(path: Path):
    if path.suffix == ".npz":
        b = np.load(path)
        return (torch.from_numpy(b["image_final_mean"]).float(),
                torch.from_numpy(b["text_final_mean"]).float())
    b = torch.load(path, map_location="cpu", weights_only=False)
    return b["image_final_mean"].float(), b["text_final_mean"].float()


def ap_per_word(scores: torch.Tensor, labels: torch.Tensor) -> float:
    order = scores.argsort(descending=True)
    y = labels[order].float()
    tp = y.cumsum(0)
    prec = tp / torch.arange(1, y.numel() + 1, dtype=torch.float)
    return float((prec * y).sum() / max(float(y.sum()), 1.0))


def macro_ap(s, P, keep):
    return float(np.mean([ap_per_word(s[:, c], P[:, c] > 0.5) for c in keep]))


def ap_per_word_batched(scores: torch.Tensor, labels: torch.Tensor) -> torch.Tensor:
    """``ap_per_word`` 的向量化版本。

    scores/labels 为 ``[B, N, C]``；沿 N 逐词排序并返回 ``[B, C]``。零正例
    词的分母为 0，返回 NaN，由调用方按该次重采样的有效词求 macro。与逐词
    实现使用同一 descending argsort/cumsum 定义，不改变 AP 口径。
    """
    order = scores.argsort(dim=1, descending=True)
    y = labels.gather(1, order).to(torch.float32)
    tp = y.cumsum(dim=1)
    rank = torch.arange(1, y.size(1) + 1, dtype=torch.float32,
                        device=y.device).view(1, -1, 1)
    prec = tp / rank
    den = y.sum(dim=1)
    ap = (prec * y).sum(dim=1) / den.clamp_min(1.0)
    return torch.where(den > 0, ap, torch.full_like(ap, float("nan")))


def balanced_ap(s, P, keep, prev):
    order = np.argsort(prev)
    groups = np.array_split(np.asarray(order), 4)
    vals = []
    for g in groups:
        if len(g) == 0:
            continue
        vals.append(float(np.mean([ap_per_word(s[:, c], P[:, c] > 0.5)
                                   for c in [keep[i] for i in g]])))
    return float(np.mean(vals)), [float(v) for v in vals]


def main(argv=None):
    args = parse_args(argv)
    lex = json.loads(Path(args.lexicon).read_text(encoding="utf-8"))
    lex_ids = [int(v) for v in lex["ids"]]
    words = lex.get("words") or lex.get("tokens") or [str(v) for v in lex_ids]
    tok, pad = load_siglip_tokenizer(lex.get("model"))
    caps = load_captions(args.captions, 0)
    ids, valid = tokenize(caps, tok, int(pad), int(lex.get("text_len") or 64))
    present, gold, active = concept_labels(ids, valid, torch.tensor(lex_ids))
    act = torch.where(active)[0]
    w, tau = load_anchor(args.anchor, lex_ids)
    wn = F.normalize(w, dim=1)
    wnc = F.normalize(w - w.mean(0, keepdim=True), dim=1)
    P = present[act].float()
    keep = [c for c in range(len(lex_ids))
            if int(P[:, c].sum()) >= int(args.min_positives)]
    prev = [float(P[:, c].mean()) for c in keep]

    feats = {"init": load_features(Path(args.reference_features))}
    for arm in [a.strip() for a in args.arms.split(",") if a.strip()]:
        for ext in (".npz", ".pt"):
            p = Path(args.features_dir) / f"{arm}{ext}"
            if p.exists():
                feats[arm] = load_features(p)
                break
        else:
            raise SystemExit(f"缺少 {arm} 特征")

    rng = torch.Generator().manual_seed(int(args.seed))
    out = {"protocol": {
        "features_dir": str(args.features_dir), "anchor": str(args.anchor),
        "tau": float(tau), "active_rows": int(act.numel()),
        "words": len(keep), "min_positives": int(args.min_positives),
        "mean_prevalence": float(np.mean(prev)),
        "null_reps": int(args.null_reps),
        "statistic": ("AP per word over active rows; macro over words with "
                      ">=min_positives; balanced = equal weight per prevalence "
                      "quartile; null = caption row permutation."),
    }, "arms": {}, "words": {}}
    perms = [torch.randperm(act.numel(), generator=rng)
             for _ in range(int(args.null_reps))]
    scores_centered = {}
    scores_raw = {}
    for arm, (img, txt) in feats.items():
        mu = img[act].mean(0, keepdim=True)
        s_raw = F.normalize(img[act].float(), dim=1) @ wn.t()
        s_cen = F.normalize(img[act].float() - mu, dim=1) @ wnc.t()
        scores_centered[arm] = s_cen
        scores_raw[arm] = s_raw
        st = F.normalize(txt[act].float() - txt[act].mean(0, keepdim=True),
                         dim=1) @ wnc.t()
        raw = macro_ap(s_raw, P, keep)
        cen = macro_ap(s_cen, P, keep)
        bal, bal_groups = balanced_ap(s_cen, P, keep, prev)
        null = float(np.mean([macro_ap(s_cen, P[p], keep) for p in perms]))
        rnd = float(np.mean([
            macro_ap(torch.randn(s_cen.size(0), s_cen.size(1), generator=rng),
                     P, keep)
            for _ in range(max(1, len(perms) // 4))]))
        txt_ap = macro_ap(st, P, keep)
        per_word = {}
        for c in keep:
            per_word[words[c]] = {
                "prev": float(P[:, c].mean()),
                "ap_raw": ap_per_word(s_raw[:, c], P[:, c] > 0.5),
                "ap_centered": ap_per_word(s_cen[:, c], P[:, c] > 0.5),
            }
        out["arms"][arm] = {
            "ap_raw": raw, "ap_centered": cen,
            "balanced_centered": bal, "balanced_groups": bal_groups,
            "null_centered": null, "random_centered": rnd,
            "lift_vs_null": cen / max(null, 1e-9),
            "text_ap_centered": txt_ap,
            "pooled_pr_ratio_note": "AP 不是 PR/d；健康看训练日志与 features",
            "per_word": per_word,
        }
        print(f"{arm:13s} AP raw {raw:.4f} centered {cen:.4f} "
              f"balanced {bal:.4f} null {null:.4f} lift {cen / max(null, 1e-9):.2f}x "
              f"text {txt_ap:.4f}")
    if args.bootstrap_pairs.strip():
        rng2 = torch.Generator().manual_seed(int(args.seed) + 1)
        out["pairs"] = {}
        n = int(act.numel())
        for pair in [p for p in args.bootstrap_pairs.split(",") if ":" in p]:
            a, b = [x.strip() for x in pair.split(":")]
            if a not in scores_centered or b not in scores_centered:
                continue
            reps = int(args.bootstrap_reps)
            # 逐次重采样的词集合会变化（某词可能抽不到正例）。按预注册的
            # “该次重采样后仍有正例的词”求 macro；分块控制显存。
            bs = 32
            diffs = []
            sa = scores_centered[a]
            sb = scores_centered[b]
            keep_t = torch.tensor(keep, dtype=torch.long)
            for lo in range(0, reps, bs):
                hi = min(lo + bs, reps)
                idx = torch.randint(0, n, (hi - lo, n), generator=rng2)
                pp = P[idx][:, :, keep_t] > 0.5          # [B,n,C]
                aa = sa[idx][:, :, keep_t]
                bb = sb[idx][:, :, keep_t]
                apa = ap_per_word_batched(aa, pp)
                apb = ap_per_word_batched(bb, pp)
                ma = torch.nanmean(apa, dim=1)
                mb = torch.nanmean(apb, dim=1)
                diffs.extend((ma - mb).tolist())
            d = np.asarray(diffs)
            out["pairs"][f"{a}_minus_{b}"] = {
                "delta_macro_centered": float(np.mean(d)),
                "ci95": [float(np.percentile(d, 2.5)),
                         float(np.percentile(d, 97.5))],
                "p_gt0": float((d > 0).mean()),
                "reps": int(args.bootstrap_reps),
            }
            print(f"pair {a} - {b}: delta {np.mean(d):+.4f} "
                  f"CI [{np.percentile(d, 2.5):+.4f},{np.percentile(d, 97.5):+.4f}]")
    if args.windows.strip():
        act_pos = act.numpy()
        out["windows"] = {}
        for spec in [w for w in args.windows.split(",") if ":" in w]:
            lo, hi = [int(v) for v in spec.split(":")]
            mask = (act_pos >= lo) & (act_pos < hi)
            idx = torch.from_numpy(np.where(mask)[0])
            if idx.numel() == 0:
                continue
            Pw = P[idx]
            keep_w = [c for c in range(len(lex_ids))
                      if int(Pw[:, c].sum()) >= int(args.min_positives)]
            if not keep_w:
                continue
            permw = torch.randperm(idx.numel(), generator=rng)
            rows = {}
            for arm in scores_centered:
                row = {"ap_raw": macro_ap(scores_raw[arm][idx], Pw, keep_w),
                       "ap_centered": macro_ap(scores_centered[arm][idx], Pw, keep_w),
                       "null_centered": macro_ap(scores_centered[arm][idx],
                                                 Pw[permw], keep_w)}
                rows[arm] = row
            out["windows"][spec] = {
                "rows": int(idx.numel()), "words": len(keep_w), "arms": rows}
            print(f"window {spec}: active {int(idx.numel())} words {len(keep_w)} " +
                  " ".join(f"{a}:{r['ap_centered']:.4f}/{r['null_centered']:.4f}"
                           for a, r in rows.items()))
    Path(args.out).write_text(json.dumps(out, ensure_ascii=False, indent=2) + "\n",
                              encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
