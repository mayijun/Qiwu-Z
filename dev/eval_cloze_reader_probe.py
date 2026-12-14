#!/usr/bin/env python
"""G0.5 frozen-reader learnability probe for the discriminative-cloze task.

For every mined cloze sample (DEV §2.2.79) we run the frozen p0h model with
only the target token masked, keep the visible caption as context, and extract
four frozen vectors at the target position:

  q       : text query Z at the masked target (context-only baseline)
  r       : txt_from_img reader output (query + image source)
  r - q   : source-induced reader displacement
  img_pool: masked mean of the image source Z (simple source baseline)

A linear (optionally MLP) candidate scorer is fitted on the train split and
evaluated on held-out image rows.  The scorer uses the sample's own K
candidates, so its CE is a restricted softmax and the uniform solution costs
log K.  This is a frozen-feature gate: it does not train the model, update
weights, or prove end-to-end learnability.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import random
import sys
from pathlib import Path

import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from dev.common.ckpt import build_model, load_blob  # noqa: E402
from dev.eval_cloze_teacher_gate import load_images  # noqa: E402


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--ckpt", required=True)
    p.add_argument("--samples-jsonl", required=True)
    p.add_argument("--parquet", required=True)
    p.add_argument("--output", required=True)
    p.add_argument("--limit", type=int, default=0,
                   help="0 = all mined samples")
    p.add_argument("--batch-size", type=int, default=8)
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--query-mask", choices=("target", "content"), default="target",
                   help="target=only the gold token is masked (cloze); "
                        "content=all content tokens masked (C300-style control)")
    p.add_argument("--train-frac", type=float, default=0.70)
    p.add_argument("--val-frac", type=float, default=0.15)
    p.add_argument("--epochs", type=int, default=300)
    p.add_argument("--lr", type=float, default=1e-2)
    p.add_argument("--weight-decay", type=float, default=1e-4)
    p.add_argument("--mlp-hidden", type=int, default=0,
                   help="0 = linear scorer; >0 = one hidden layer")
    p.add_argument("--center", dest="center", action="store_true", default=True,
                   help="subtract the train-split feature mean before the probe")
    p.add_argument("--no-center", dest="center", action="store_false")
    p.add_argument("--seed", type=int, default=312)
    p.add_argument("--bootstrap", type=int, default=2000)
    p.add_argument("--min-samples", type=int, default=100,
                   help="safety floor for a meaningful probe")
    p.add_argument("--save-features", default=None,
                   help="optional .pt with frozen features for later reuse")
    return p.parse_args(argv)


def split_of(row: int) -> str:
    h = int.from_bytes(hashlib.sha256(f"c312:{row}".encode()).digest()[:2], "big")
    u = h % 100
    if u < 15:
        return "test"
    if u < 30:
        return "val"
    return "train"


def load_samples(path: str, limit: int, seed: int):
    rows = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    if limit and len(rows) > limit:
        rng = random.Random(seed)
        idx = sorted(rng.sample(range(len(rows)), limit))
        rows = [rows[i] for i in idx]
    return rows


def encode_caption(tok, caption: str, length: int):
    ids = tok.encode(caption, length)
    out = list(ids[:length])
    out += [int(tok.pad_id)] * (length - len(out))
    return out


@torch.no_grad()
def extract_features(args, cfg, tok, model, samples, images):
    device = torch.device(args.device)
    pad_id = int(tok.pad_id)
    mask_id = int(tok.mask_id)
    feats = {"q": [], "r": [], "img_pool": [], "r_minus_q": []}
    meta = []
    skipped = 0
    for start in range(0, len(samples), args.batch_size):
        batch = samples[start:start + args.batch_size]
        pils, ids_list, positions, keep = [], [], [], []
        for s in batch:
            row = int(s["row"])
            pos = int(s["token_position"])
            gold = int(s["target_id"])
            ids = encode_caption(tok, s["caption"], cfg.text_len)
            if pos >= len(ids) or ids[pos] != gold or row not in images:
                skipped += 1
                continue
            pils.append(images[row])
            ids_list.append(ids)
            positions.append(pos)
            keep.append(s)
        if not pils:
            continue
        ids_t = torch.tensor(ids_list, dtype=torch.long, device=device)
        valid = ids_t != pad_id
        masked = ids_t.clone()
        if args.query_mask == "target":
            for i, pos in enumerate(positions):
                masked[i, pos] = mask_id
        else:
            # C300-style control: mask every non-special content token.
            from dev.common.ckpt import text_content_mask
            content = text_content_mask(ids_t, tok, pad_id)
            masked[content] = mask_id
        # Image tensor [B,3,256,256] in [0,1].
        import numpy as np
        arr = []
        for im in pils:
            im = im.resize((cfg.image_size, cfg.image_size), resample=3)
            arr.append(torch.from_numpy(np.asarray(im, dtype="float32") / 255.0).permute(2, 0, 1))
        img_t = torch.stack(arr).to(device)
        img_z, img_valid = model.image_online(img_t)
        q_z, q_valid = model.text_online(masked, pad_id=pad_id, valid=valid)
        r = model.txt_from_img(q_z, img_z, q_valid=q_valid, source_valid=img_valid)
        idx = torch.arange(len(positions), device=device)
        pos_t = torch.tensor(positions, dtype=torch.long, device=device)
        r_t = r[idx, pos_t]
        q_t = q_z[idx, pos_t]
        denom = img_valid.sum(1).clamp_min(1).unsqueeze(-1)
        img_pool = (img_z * img_valid.unsqueeze(-1)).sum(1) / denom
        # Frozen model's own decoder readout at the target position.  This is
        # the zero-shot cloze baseline; no fitting is involved.
        dec_h = model.text_decoder(r.float(), return_logits=False, valid=None)
        dec_logits = model.text_decoder.head(dec_h[idx, pos_t].float())
        dec_rows = []
        for i, s in enumerate(keep):
            cands = torch.tensor([int(c) for c in s["candidate_ids"]],
                                 dtype=torch.long, device=device)
            gold = int(s["target_id"])
            gold_pos_i = int((cands == gold).nonzero()[0])
            sel = dec_logits[i].gather(0, cands)
            ce = float(F.cross_entropy(sel.unsqueeze(0),
                                       torch.tensor([gold_pos_i], device=device)))
            order = torch.argsort(sel, descending=True).tolist()
            rank = order.index(gold_pos_i) + 1
            dec_rows.append({"dec_ce": ce, "dec_rank": rank,
                             "dec_top1": 1.0 if rank == 1 else 0.0})
        feats["q"].append(q_t.float().cpu())
        feats["r"].append(r_t.float().cpu())
        feats["img_pool"].append(img_pool.float().cpu())
        feats["r_minus_q"].append((r_t - q_t).float().cpu())
        for s, drow in zip(keep, dec_rows):
            meta.append({"row": int(s["row"]), "split": split_of(int(s["row"])),
                         "gold": int(s["target_id"]),
                         "candidates": [int(c) for c in s["candidate_ids"]],
                         **drow})
    out = {k: torch.cat(v, 0) if v else torch.zeros(0) for k, v in feats.items()}
    return out, meta, skipped


class CandidateScorer(torch.nn.Module):
    def __init__(self, vocab: int, dim: int, hidden: int = 0):
        super().__init__()
        self.net = (torch.nn.Sequential(torch.nn.Linear(dim, hidden), torch.nn.GELU(),
                                        torch.nn.Linear(hidden, vocab))
                    if hidden else torch.nn.Linear(dim, vocab))

    def forward(self, x):
        return self.net(x)


def fit_and_eval(features, meta, vocab_index, args, device, return_state=False):
    train_idx = [i for i, m in enumerate(meta) if m["split"] == "train"]
    val_idx = [i for i, m in enumerate(meta) if m["split"] == "val"]
    test_idx = [i for i, m in enumerate(meta) if m["split"] == "test"]
    if not train_idx or not test_idx:
        raise SystemExit("empty train/test split")

    x = features.to(device)
    cand = torch.tensor([[vocab_index[c] for c in m["candidates"]] for m in meta],
                        dtype=torch.long, device=device)
    gold_pos = torch.tensor([m["candidates"].index(m["gold"]) for m in meta],
                            dtype=torch.long, device=device)
    mu = None
    if args.center:
        # Train-only centering; no held-out statistics.
        mu = x[torch.tensor(train_idx, dtype=torch.long, device=device)].mean(0, keepdim=True)
        x = x - mu
    x = F.normalize(x, dim=-1)

    model = CandidateScorer(len(vocab_index), x.size(1), args.mlp_hidden).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    train_t = torch.tensor(train_idx, dtype=torch.long, device=device)
    val_t = torch.tensor(val_idx, dtype=torch.long, device=device)
    best = {"val_acc": -1.0, "state": None, "epoch": -1}
    for epoch in range(args.epochs):
        model.train()
        perm = train_t[torch.randperm(len(train_t), device=device)]
        for b in range(0, len(perm), 256):
            idx = perm[b:b + 256]
            logits = model(x[idx])                        # [n, Vc]
            sel = logits.gather(1, cand[idx])             # [n, K]
            loss = F.cross_entropy(sel, gold_pos[idx])
            opt.zero_grad()
            loss.backward()
            opt.step()
        if val_idx:
            model.eval()
            with torch.no_grad():
                sel = model(x[val_t]).gather(1, cand[val_t])
                acc = (sel.argmax(-1) == gold_pos[val_t]).float().mean().item()
            if acc > best["val_acc"]:
                best = {"val_acc": acc, "epoch": epoch,
                        "state": {k: v.detach().clone() for k, v in model.state_dict().items()}}
    if best["state"] is not None:
        model.load_state_dict(best["state"])
    model.eval()
    out = {"best_epoch": best["epoch"], "val_acc": best["val_acc"]}
    with torch.no_grad():
        test_t = torch.tensor(test_idx, dtype=torch.long, device=device)
        sel = model(x[test_t]).gather(1, cand[test_t])
        pred = sel.argmax(-1)
        gold = gold_pos[test_t]
        acc = (pred == gold).float().mean().item()
        ce = F.cross_entropy(sel, gold).item()
        order = sel.argsort(-1, descending=True)
        ranks = (order == gold.unsqueeze(-1)).float().argmax(-1) + 1
        out.update({
            "test_n": len(test_idx), "test_acc": acc, "test_ce": ce,
            "test_mean_rank": ranks.float().mean().item(),
            "test_uniform_ce": float(torch.log(torch.tensor(float(sel.size(1))))),
            "test_uniform_acc": 1.0 / sel.size(1),
            "pred": pred.cpu().tolist(), "gold": gold.cpu().tolist(),
        })
    if return_state:
        return out, {"state": best["state"], "mu": mu}
    return out


def _dec_stats(rows):
    if not rows:
        return None
    k = len(rows[0]["candidates"])
    n = len(rows)
    return {
        "n": n,
        "top1": sum(m["dec_top1"] for m in rows) / n,
        "mean_ce": sum(m["dec_ce"] for m in rows) / n,
        "mean_rank": sum(m["dec_rank"] for m in rows) / n,
        "uniform_top1": 1.0 / k,
        "uniform_ce": float(torch.log(torch.tensor(float(k)))),
    }


def main(argv=None):
    args = parse_args(argv)
    samples = load_samples(args.samples_jsonl, args.limit, args.seed)
    if not samples:
        raise SystemExit("no samples")
    wanted = {int(s["row"]) for s in samples}
    images = load_images(args.parquet, wanted)
    blob = load_blob(args.ckpt)
    cfg, tok, model = build_model(blob, torch.device(args.device))
    if tok is None:
        raise SystemExit("checkpoint has no tokenizer metadata")
    feats, meta, skipped = extract_features(args, cfg, tok, model, samples, images)
    if len(meta) < args.min_samples:
        raise SystemExit(f"too few usable samples: {len(meta)}")
    if args.save_features:
        Path(args.save_features).parent.mkdir(parents=True, exist_ok=True)
        torch.save({"features": feats, "meta": meta}, args.save_features)

    # Candidate vocabulary from train+val+test; the scorer only sees candidate
    # ids, and every sample's restricted denominator is its own K set.
    vocab = sorted({c for m in meta for c in m["candidates"]})
    vocab_index = {c: i for i, c in enumerate(vocab)}
    device = torch.device(args.device)
    results = {}
    for name in ("q", "r", "r_minus_q", "img_pool"):
        results[name] = fit_and_eval(feats[name], meta, vocab_index, args, device)
    # Concatenated q+r control.
    both = torch.cat([F.normalize(feats["q"], dim=-1),
                      F.normalize(feats["r"], dim=-1)], dim=-1)
    results["q+r"] = fit_and_eval(both, meta, vocab_index, args, device)

    # Paired bootstrap for the key contrast r - q on test rows.
    rng = random.Random(args.seed)
    test_rows = [i for i, m in enumerate(meta) if m["split"] == "test"]
    test_pos = {m: j for j, m in enumerate(test_rows)}
    diffs = []
    for _ in range(args.bootstrap):
        pick = [rng.choice(test_rows) for _ in range(len(test_rows))]
        r_hits = sum(results["r"]["pred"][test_pos[i]] ==
                     results["r"]["gold"][test_pos[i]] for i in pick)
        q_hits = sum(results["q"]["pred"][test_pos[i]] ==
                     results["q"]["gold"][test_pos[i]] for i in pick)
        diffs.append(r_hits - q_hits)
    diffs.sort()
    summary = {
        "schema": "cloze-reader-probe/v1",
        "ckpt": str(args.ckpt),
        "query_mask": args.query_mask,
        "n_samples": len(meta),
        "n_skipped": skipped,
        "split_sizes": {s: sum(1 for m in meta if m["split"] == s)
                        for s in ("train", "val", "test")},
        "candidate_vocab": len(vocab),
        "features": results,
        "r_minus_q_test_acc_bootstrap95": [
            diffs[int(0.025 * len(diffs))], diffs[int(0.975 * len(diffs))]
        ],
        "decoder_zero_shot_all": _dec_stats(meta),
        "decoder_zero_shot_test": _dec_stats(
            [m for m in meta if m["split"] == "test"]),
        "boundary": (
            "Frozen-feature probe only. It tests whether candidate identity is "
            "linearly readable at the reader output position; it does not train "
            "the model, prove end-to-end learnability, or establish semantic "
            "alignment. Candidate sets are frequency-matched, not audited "
            "negatives; context shortcuts remain possible."
        ),
    }
    Path(args.output).parent.mkdir(parents=True, exist_ok=True)
    with open(args.output, "w", encoding="utf-8") as f:
        json.dump({"summary": summary, "meta": meta}, f, indent=2)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
