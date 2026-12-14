#!/usr/bin/env python
"""Multi-group shared token-readout probe (read-only).

C334 showed that a projection P fitted on object words does not zero-shot
transfer to vehicle/animal words, while a P refitted on the target group does
(54.8% / 61.5%).  This probe asks the next question: if a single P is fitted on
the union of several groups, does it cover all groups, or is the token space
group-specific?

It reuses the C334 components (row loading, stratified split, frozen-token
cache, token-cloze fit/eval) and only adds a balanced union fit.  No encoder
training, no optimizer/M-bar/checkpoint writes.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import torch

_HERE = Path(__file__).resolve()
for _p in [_HERE.parent, *_HERE.parents]:
    if (_p / "model" / "__init__.py").exists():
        sys.path.insert(0, str(_p))
        break

from dev.common.cloze import load_images  # noqa: E402
from dev.common.ckpt import build_model, load_blob  # noqa: E402
from model.token_cloze import TokenClozeHead, token_cloze_loss  # noqa: E402
from dev.probe_token_readout_transfer import (  # noqa: E402
    _cap, candidate_rows, cache_tokens, evaluate, fit_readout, load_rows,
    stratified,
)


def fit_union(head, cache, groups, spans, head_weight, epochs, batch, lr, device):
    """Fit one shared P over per-group batches (ragged K is group-local)."""
    tokens, valids = cache
    opt = torch.optim.AdamW(head.parameters(), lr=lr)
    for _ in range(epochs):
        head.train()
        for g, (start, end) in zip(groups, spans):
            n = end - start
            perm = torch.randperm(n) + start
            for b in range(0, n, batch):
                sel = perm[b:b + batch]
                src = tokens[sel].to(device)
                valid = valids[sel].to(device)
                rows = [g["train"][int(i) - start] for i in sel.tolist()]
                rows_w = candidate_rows(head_weight, rows, device)
                gold = torch.tensor([r["gold_index"] for r in rows], device=device)
                loss = token_cloze_loss(head, src, valid, rows_w, gold)
                opt.zero_grad(set_to_none=True)
                loss.backward()
                opt.step()
    return head


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--ckpt", required=True)
    p.add_argument("--samples-jsonl", action="append", required=True,
                   help="one fixed-vocabulary sample file per group; repeatable")
    p.add_argument("--heldout-samples", default=None,
                   help="optional held-out group file; never used in the shared-P fit")
    p.add_argument("--parquet", required=True)
    p.add_argument("--output", required=True)
    p.add_argument("--val-per-class", type=int, default=8)
    p.add_argument("--fit-epochs", type=int, default=200)
    p.add_argument("--fit-batch", type=int, default=64)
    p.add_argument("--fit-lr", type=float, default=1e-3)
    p.add_argument("--batch-size", type=int, default=8)
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--per-class-cap", type=int, default=0,
                   help="0 = cap each group to the minimum per-class train count")
    return p.parse_args(argv)


def balanced_union(groups, per_class_cap, seed):
    """Cap every group's train split to the same per-class count."""
    counts = []
    for g in groups:
        by_class = {}
        for r in g["train"]:
            by_class.setdefault(int(r["gold_index"]), []).append(r)
        counts.append(min(len(v) for v in by_class.values()))
    cap = min(counts) if per_class_cap <= 0 else min(per_class_cap, min(counts))
    out = []
    for g in groups:
        out.append({"name": g["name"], "val": g["val"], "meta": g.get("meta"),
                    "train": _cap(g["train"], cap, seed + 7)})
    return out, cap


def main(argv=None):
    args = parse_args(argv)
    groups = []
    for path in args.samples_jsonl:
        rows = load_rows(path)
        group = str(rows[0].get("group") or Path(path).stem)
        tr, va, meta = stratified(rows, args.val_per_class, args.seed)
        groups.append({"name": group, "train": tr, "val": va, "meta": meta})
    groups, cap = balanced_union(groups, args.per_class_cap, args.seed)
    hrows = load_rows(args.heldout_samples) if args.heldout_samples else None
    train_rows = [r for g in groups for r in g["train"]]
    val_rows = [r for g in groups for r in g["val"]]
    if not train_rows or not val_rows:
        raise SystemExit("empty train/val")
    spans = []
    pos = 0
    for g in groups:
        spans.append((pos, pos + len(g["train"])))
        pos += len(g["train"])

    device = torch.device(args.device)
    blob = load_blob(args.ckpt)
    cfg, tok, model = build_model(blob, device)
    head_weight = model.text_decoder.head.weight.detach()
    dim = int(head_weight.shape[1])
    image_size = int(cfg.image_size)
    needed = {int(r["row"]) for r in train_rows + val_rows}
    if hrows:
        needed |= {int(r["row"]) for r in hrows}
    images = load_images(args.parquet, needed)
    missing = needed - set(images)
    if missing:
        raise SystemExit(f"parquet missing {len(missing)} images")

    train_cache = cache_tokens(model, train_rows, images, image_size, device,
                               args.batch_size)
    head = TokenClozeHead(dim).to(device)
    fit_union(head, train_cache, groups, spans, head_weight,
              args.fit_epochs, args.fit_batch, args.fit_lr, device)

    out = {
        "schema": "token-readout-multigroup/v1",
        "ckpt": str(args.ckpt),
        "per_class_cap": cap,
        "union_train": {"n": len(train_rows)},
        "groups": {},
        "per_group_control": {},
        "boundary": (
            "Read-only frozen-token shared-P probe. The union P is fitted on "
            "all groups' train rows; each group's val is held out. The "
            "per-group control fits a separate P on the same capped train rows. "
            "Candidate rows come from the frozen text head. Not instance "
            "retrieval, MI, semantic grounding or a training result."
        ),
    }
    for g, (start, end) in zip(groups, spans):
        cache = cache_tokens(model, g["val"], images, image_size, device,
                             args.batch_size)
        res = evaluate(head, cache, g["val"], head_weight, device)
        tr_cache = (train_cache[0][start:end], train_cache[1][start:end])
        tr_res = evaluate(head, tr_cache, g["train"], head_weight, device)
        k = len(g["val"][0]["candidate_ids"])
        out["groups"][g["name"]] = {
            "n_train": len(g["train"]), "n_val": len(g["val"]),
            "val_top1": res["top1"], "val_ce": res["ce"],
            "train_top1": tr_res["top1"], "train_ce": tr_res["ce"],
            "chance": 1.0 / k, "k": k,
        }
        # Same-cap per-group control: a separate P fitted only on this group.
        ctr_cache = cache_tokens(model, g["train"], images, image_size, device,
                                 args.batch_size)
        ctr_head = TokenClozeHead(dim).to(device)
        fit_readout(ctr_head, ctr_cache, g["train"], head_weight,
                    args.fit_epochs, args.fit_batch, args.fit_lr, device)
        ctr_res = evaluate(ctr_head, cache, g["val"], head_weight, device)
        out["per_group_control"][g["name"]] = {
            "val_top1": ctr_res["top1"], "val_ce": ctr_res["ce"],
            "n_val": len(g["val"]),
        }
        print(f"{g['name']}: shared={res['top1']:.4f} "
              f"control={ctr_res['top1']:.4f} chance={1.0/k:.4f} "
              f"n={len(g['val'])}")

    if hrows:
        hname = str(hrows[0].get("group") or Path(args.heldout_samples).stem)
        htr, hva, hmeta = stratified(hrows, args.val_per_class, args.seed)
        hva_cache = cache_tokens(model, hva, images, image_size, device,
                                 args.batch_size)
        h_res = evaluate(head, hva_cache, hva, head_weight, device)
        htr_cache = cache_tokens(model, htr, images, image_size, device,
                                 args.batch_size)
        h_head = TokenClozeHead(dim).to(device)
        fit_readout(h_head, htr_cache, htr, head_weight,
                    args.fit_epochs, args.fit_batch, args.fit_lr, device)
        h_ctr = evaluate(h_head, hva_cache, hva, head_weight, device)
        k = len(hva[0]["candidate_ids"])
        out["heldout"] = {
            "name": hname, "n_train": len(htr), "n_val": len(hva),
            "zero_shot_top1": h_res["top1"], "zero_shot_ce": h_res["ce"],
            "refit_top1": h_ctr["top1"], "refit_ce": h_ctr["ce"],
            "chance": 1.0 / k, "k": k,
        }
        print(f"heldout {hname}: zero_shot={h_res['top1']:.4f} "
              f"refit={h_ctr['top1']:.4f} chance={1.0/k:.4f} n={len(hva)}")
    Path(args.output).parent.mkdir(parents=True, exist_ok=True)
    with open(args.output, "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2)
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
