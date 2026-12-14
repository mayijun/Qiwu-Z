#!/usr/bin/env python
"""两个特征导出上的冻结锚读出 A/B 配对比较（只读、CPU、全参数化）。

`dev/eval_anchor_gate.py` 只给单份特征的 macro/maxshare/CI；要判断"训练后 Z 的
零样本读出是否真的变了"，必须在**同一批 held-out 行**上做配对比较。本工具复用
`eval_anchor_gate` 的标签、切分与读出实现，只增加：

* 同一 `--seed` 置换下的 held-out 行（两份特征必须行对齐、来自同一 eval 流）；
* 逐行正确性 → 配对 bootstrap（行重采样，类等权 macro 差值）与 McNemar 精确 p；
* 可选 `--center`（减 pool 行均值，与 gate 的 `anchor__centered` 同口径）。

用法::

    python dev/compare_anchor_readout.py \
        --features-a feats_p0h.pt --features-b feats_bridge.pt \
        --captions-json captions.json --lexicon lexicon.json \
        --anchor anchor_w.pt --holdout 432 --center --output cmp.json

不训练、不写模型；不证明语义接地。两份特征的 `rows` 必须一致。
"""
from __future__ import annotations

import argparse
import json
import math
import random
import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from dev.eval_anchor_gate import (  # noqa: E402
    load_anchor,
    load_captions,
    load_siglip_tokenizer,
    macro_micro,
    readout,
    tokenize,
)
from model.shared_concept import concept_labels  # noqa: E402


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--features-a", required=True, help="基线特征 .pt")
    p.add_argument("--features-b", required=True, help="对照特征 .pt")
    p.add_argument("--captions-json", required=True)
    p.add_argument("--lexicon", required=True)
    p.add_argument("--anchor", required=True, help="冻结锚 {weight,ids,tau}")
    p.add_argument("--features-key", default="image_final_mean")
    p.add_argument("--holdout", type=int, default=432)
    p.add_argument("--seed", type=int, default=123)
    p.add_argument("--caption-index", type=int, default=0)
    p.add_argument("--text-len", type=int, default=0)
    p.add_argument("--tokenizer", default=None)
    p.add_argument("--center", action="store_true",
                   help="减 pool 行均值（R1–R3 类偏置口径）")
    p.add_argument("--bootstrap", type=int, default=4000)
    p.add_argument("--bootstrap-seed", type=int, default=0)
    p.add_argument("--output", required=True)
    return p.parse_args(argv)


def _macro(correct, gold, rows, cols):
    """类内准确率等权，只统计 `cols`（train 类）中的类，与 eval_anchor_gate 同口径。"""
    keep = set(int(c) for c in cols)
    per = {}
    for i in rows:
        g = int(gold[i])
        if g not in keep:
            continue
        per.setdefault(g, []).append(correct[i])
    if not per:
        return 0.0
    return sum(sum(v) / len(v) for v in per.values()) / len(per)


def _mcnemar(a, b):
    b01 = sum(1 for x, y in zip(a, b) if x == 0 and y == 1)
    b10 = sum(1 for x, y in zip(a, b) if x == 1 and y == 0)
    n = b01 + b10
    if n == 0:
        return b01, b10, 1.0
    k = min(b01, b10)
    tail = sum(math.comb(n, i) for i in range(k + 1)) / (2 ** n)
    return b01, b10, min(1.0, 2.0 * tail)


def main(argv=None):
    args = parse_args(argv)
    fa = torch.load(args.features_a, map_location="cpu", weights_only=False)
    fb = torch.load(args.features_b, map_location="cpu", weights_only=False)
    for f, name in ((fa, "a"), (fb, "b")):
        if args.features_key not in f:
            raise SystemExit(f"特征 {name} 缺少键 {args.features_key}")
    lexicon = json.loads(Path(args.lexicon).read_text())
    lex_ids = [int(v) for v in lexicon["ids"]]
    n_classes = len(lex_ids)

    tok, pad = load_siglip_tokenizer(args.tokenizer or lexicon["model"])
    text_len = int(args.text_len or lexicon.get("text_len") or 64)
    caps = load_captions(args.captions_json, args.caption_index)
    ids, valid = tokenize(caps, tok, int(pad), text_len)
    _, gold, active = concept_labels(ids, valid, torch.tensor(lex_ids))

    za, zb = fa[args.features_key].float(), fb[args.features_key].float()
    n = min(za.size(0), zb.size(0), len(caps))
    za, zb, gold, active = za[:n], zb[:n], gold[:n], active[:n]
    if za.shape != zb.shape:
        raise SystemExit(f"特征形状不一致: {tuple(za.shape)} vs {tuple(zb.shape)}")

    act = torch.where(active)[0]
    perm = act[torch.randperm(len(act), generator=torch.Generator().manual_seed(args.seed))]
    hold, pool = perm[:int(args.holdout)], perm[int(args.holdout):]
    cols = torch.unique(gold[pool])

    if args.center:
        mu_a, mu_b = za[pool].mean(0, keepdim=True), zb[pool].mean(0, keepdim=True)
        za, zb = za - mu_a, zb - mu_b

    w, tau = load_anchor(args.anchor, lex_ids)
    pa = readout(za[hold], w, tau, cols, n_classes)
    pb = readout(zb[hold], w, tau, cols, n_classes)
    ga, gb = gold[hold], gold[hold]
    ca = [int(p == g) for p, g in zip(pa.tolist(), ga.tolist())]
    cb = [int(p == g) for p, g in zip(pb.tolist(), gb.tolist())]
    rows = list(range(len(ca)))

    ma, mb = _macro(ca, ga, rows, cols), _macro(cb, gb, rows, cols)
    rng = random.Random(args.bootstrap_seed)
    deltas = []
    for _ in range(int(args.bootstrap)):
        rs = [rng.randrange(len(rows)) for _ in range(len(rows))]
        deltas.append(_macro(ca, ga, rs, cols) - _macro(cb, gb, rs, cols))
    deltas.sort()
    lo = deltas[int(0.025 * (len(deltas) - 1))]
    hi = deltas[int(0.975 * (len(deltas) - 1))]
    b01, b10, p = _mcnemar(ca, cb)

    res_a = macro_micro(pa, ga, cols)
    res_b = macro_micro(pb, gb, cols)
    out = {
        "features_a": args.features_a, "features_b": args.features_b,
        "rows": n, "active_rows": int(len(act)), "holdout": int(len(hold)),
        "holdout_classes": int(torch.unique(gold[hold]).numel()),
        "train_classes": int(len(cols)), "chance_macro": 1.0 / float(len(cols)),
        "centered": bool(args.center), "anchor": args.anchor, "tau": tau,
        "macro_a": ma, "macro_b": mb, "delta_a_minus_b": ma - mb,
        "ci95": [lo, hi], "mcnemar_b01": b01, "mcnemar_b10": b10,
        "mcnemar_p": p,
        "micro_a": res_a["micro"], "micro_b": res_b["micro"],
        "x_chance_a": ma / (1.0 / float(len(cols))),
        "x_chance_b": mb / (1.0 / float(len(cols))),
    }
    print(json.dumps(out, indent=2, ensure_ascii=False))
    Path(args.output).write_text(json.dumps(out, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
