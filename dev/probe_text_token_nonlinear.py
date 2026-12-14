#!/usr/bin/env python3
"""Fixed-capacity nonlinear token identity probe on exported text features.

Reuses C285 fit/validation/eval rows and fit-only class sets.  Only the small
MLP is optimized.  The eval windows are never used for epoch selection.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from dev.probe_text_token_identity import MODES, LAYERS, encode_labels  # noqa: E402


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def load_rows(path):
    blob = torch.load(path, map_location="cpu", weights_only=False)
    return blob["records"]


def row_mask(row, mode):
    return row["odd_content"] if mode == "odd_content" else torch.ones_like(row["ids"], dtype=torch.bool)


def build_dataset(records, layer, mode, classes):
    xs, ys, seq, source = [], [], [], []
    for row in records:
        mask = row_mask(row, mode)
        ids = row["ids"]
        y = encode_labels(ids, classes)
        take = mask & y.ge(0)
        if not take.any():
            continue
        xs.append(row[layer][take].float())
        ys.append(y[take].long())
        seq.append(torch.full((int(take.sum()),), row["source_index"], dtype=torch.long))
        source.append(torch.full((int(take.sum()),), hash(row["split"]) % (2**31), dtype=torch.long))
    if not xs:
        return None
    return {"x": torch.cat(xs), "y": torch.cat(ys),
            "seq": torch.cat(seq), "source": torch.cat(source)}


def standardize_fit(x):
    mean = x.mean(0)
    std = x.std(0, unbiased=False).clamp_min(1e-6)
    return mean, std


def iterate_batches(n, batch_size, generator):
    perm = torch.randperm(n, generator=generator)
    for start in range(0, n, batch_size):
        yield perm[start:start + batch_size]


@torch.no_grad()
def evaluate(model, data, mean, std, batch_size=2048):
    model.eval()
    correct = torch.zeros((), dtype=torch.long)
    total = torch.zeros((), dtype=torch.long)
    by_seq = {}
    for start in range(0, data["x"].size(0), batch_size):
        idx = slice(start, min(start + batch_size, data["x"].size(0)))
        x = (data["x"][idx] - mean) / std
        y = data["y"][idx]
        pred = model(x).argmax(1)
        hit = pred.eq(y)
        correct += hit.sum()
        total += y.numel()
        seqs = data["seq"][idx]
        for sid in seqs.unique().tolist():
            take = seqs == sid
            entry = by_seq.setdefault(int(sid), {"correct": 0, "total": 0})
            entry["correct"] += int(hit[take].sum())
            entry["total"] += int(take.sum())
    return {"correct": int(correct), "total": int(total),
            "top1": float(correct / total) if total else None,
            "per_sequence": [{"source_index": sid, **values}
                             for sid, values in sorted(by_seq.items())]}


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--features", required=True)
    p.add_argument("--linear-reference", required=True)
    p.add_argument("--output", required=True)
    p.add_argument("--hidden", type=int, default=256)
    p.add_argument("--epochs", type=int, default=60)
    p.add_argument("--patience", type=int, default=12)
    p.add_argument("--batch-size", type=int, default=256)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--weight-decay", type=float, default=1e-4)
    p.add_argument("--seed", type=int, default=293)
    p.add_argument("--max-train-tokens", type=int, default=20000)
    p.add_argument("--shuffle-labels", action="store_true",
                   help="fixed fit-label permutation per mode; validation/eval labels stay real")
    args = p.parse_args(argv)
    torch.set_num_threads(max(1, min(8, torch.get_num_threads())))
    records = load_rows(args.features)
    linear = json.loads(Path(args.linear_reference).read_text())
    splits = {
        "fit": [r for r in records if r["split"] == "train" and r["source_index"] < 768],
        "validation": [r for r in records if r["split"] == "train" and r["source_index"] >= 768],
        "eval0": [r for r in records if r["split"] == "eval0"],
        "eval128": [r for r in records if r["split"] == "eval128"],
    }
    result = {"schema": "c293-nonlinear-token-identity/v1",
              "protocol": vars(args), "feature_sha256": sha256(args.features),
              "linear_reference_sha256": sha256(args.linear_reference),
              "windows": {}, "boundary": "Fixed one-hidden-layer GELU probe only; not MI, arbitrary nonlinear upper bound, semantic understanding or decoder use."}

    for mode in MODES:
        # C285 class IDs are stored in its eligibility record.
        # Recover them from the train_fit report's class metadata if available;
        # otherwise select from the same first768 rows with identical counts.
        for layer in LAYERS:
            started = time.time()
            # Read class IDs directly from the original JSON eligibility block.
            classes = torch.tensor(
                linear["eligibility"][mode]["class_ids"], dtype=torch.long)
            datasets = {}
            for split, rows in splits.items():
                ds = build_dataset(rows, layer, mode, classes)
                if ds is None:
                    raise RuntimeError(f"empty split {split}/{mode}/{layer}")
                datasets[split] = ds
            train = datasets["fit"]
            if args.shuffle_labels:
                generator = torch.Generator().manual_seed(
                    args.seed + (0 if mode == "all_valid" else 1))
                perm = torch.randperm(train["y"].numel(), generator=generator)
                train = dict(train)
                train["y"] = train["y"][perm]
            if train["x"].size(0) > args.max_train_tokens:
                # Deterministic cap is NOT used by default (fit has <12k tokens);
                # fail rather than silently changing the preregistered protocol.
                raise RuntimeError("fit token count exceeds guard; refusing silent subsample")
            mean, std = standardize_fit(train["x"])
            torch.manual_seed(args.seed + sum(map(ord, mode + layer)))
            model = torch.nn.Sequential(
                torch.nn.Linear(train["x"].size(1), args.hidden),
                torch.nn.GELU(),
                torch.nn.Linear(args.hidden, classes.numel()))
            opt = torch.optim.AdamW(model.parameters(), lr=args.lr,
                                    weight_decay=args.weight_decay)
            gen = torch.Generator().manual_seed(args.seed)
            best = {"val_top1": -1.0, "epoch": -1, "state": None}
            bad = 0
            history = []
            for epoch in range(args.epochs):
                model.train()
                total_loss = 0.0
                n = 0
                for idx in iterate_batches(train["x"].size(0), args.batch_size, gen):
                    xb = (train["x"][idx] - mean) / std
                    yb = train["y"][idx]
                    opt.zero_grad(set_to_none=True)
                    logits = model(xb)
                    loss = torch.nn.functional.cross_entropy(logits, yb)
                    loss.backward()
                    opt.step()
                    total_loss += float(loss.detach()) * yb.numel()
                    n += yb.numel()
                val = evaluate(model, datasets["validation"], mean, std)
                history.append({"epoch": epoch, "train_loss": total_loss / n,
                                "val_top1": val["top1"]})
                if val["top1"] > best["val_top1"] + 1e-6:
                    best = {"val_top1": val["top1"], "epoch": epoch,
                            "state": {k: v.detach().clone() for k, v in model.state_dict().items()}}
                    bad = 0
                else:
                    bad += 1
                    if bad >= args.patience:
                        break
            model.load_state_dict(best["state"])
            out = {"best_epoch": best["epoch"], "history": history,
                   "n_classes": classes.numel(),
                   "n_fit_tokens": train["x"].size(0),
                   "splits": {}}
            for split, ds in datasets.items():
                out["splits"][split] = evaluate(model, ds, mean, std)
            target_layer = layer if not args.shuffle_labels else f"{layer}_label_shuffle"
            result["windows"].setdefault(mode, {})[target_layer] = out
            print(json.dumps({"mode": mode, "layer": layer,
                              "epoch": best["epoch"],
                              "fit": out["splits"]["fit"]["top1"],
                              "val": out["splits"]["validation"]["top1"],
                              "eval0": out["splits"]["eval0"]["top1"],
                              "eval128": out["splits"]["eval128"]["top1"],
                              "seconds": round(time.time() - started, 1)}), flush=True)
            path = Path(args.output)
            path.parent.mkdir(parents=True, exist_ok=True)
            tmp = path.with_suffix(path.suffix + ".tmp")
            tmp.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
            tmp.replace(path)
    print(f"wrote {args.output}")


if __name__ == "__main__":
    main()
