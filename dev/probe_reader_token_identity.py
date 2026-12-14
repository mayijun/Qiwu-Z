#!/usr/bin/env python3
"""Fit eligible target-token identity probes on saved reader messages.

Uses the first half of each 64-row window for fitting and the second half for
held-out evaluation, without cross-window fitting.  This is deliberately a
small diagnostic: 32 sequences, one fixed lambda, and frequent classes chosen
on fit rows.  It does not estimate MI or decoder causality.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch


def fit_predict(x_train, y_train, x_test, k, lam=1000.0):
    mx = x_train.mean(0)
    sx = x_train.std(0, unbiased=False).clamp_min(1e-6)
    xs = (x_train - mx) / sx
    onehot = torch.nn.functional.one_hot(y_train, k).float()
    prior = onehot.mean(0)
    yc = onehot - prior
    # Feature dimension is 256, so solve the primal ridge system for all classes.
    w = torch.linalg.solve(xs.t() @ xs + lam * torch.eye(xs.size(1)), xs.t() @ yc)
    b = prior - mx / sx @ w
    return (x_test - mx) / sx @ w + b, prior


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--messages", required=True)
    p.add_argument("--output", required=True)
    p.add_argument("--min-count", type=int, default=10)
    p.add_argument("--lambda", dest="lam", type=float, default=1000.0)
    args = p.parse_args(argv)
    blob = torch.load(args.messages, map_location="cpu", weights_only=False)
    out = {"schema": "c285-reader-token-identity/v1", "windows": {}}
    for window in sorted({r["window"] for r in blob["records"]}):
        rows = [r for r in blob["records"] if r["window"] == window]
        rows.sort(key=lambda r: r["index"])
        train_rows, test_rows = rows[:len(rows)//2], rows[len(rows)//2:]
        train_ids = torch.cat([r["token_ids"] for r in train_rows])
        values, counts = train_ids.unique(return_counts=True)
        classes = values[counts >= args.min_count].sort().values
        if classes.numel() < 2:
            out["windows"][window] = {"available": False, "reason": "too few classes"}
            continue
        class_map = {int(t): i for i, t in enumerate(classes.tolist())}

        def xy(rs, kind):
            xs, ys, ids = [], [], []
            for r in rs:
                x = r[f"{kind}_own"].float()
                for j, token in enumerate(r["token_ids"].tolist()):
                    if token in class_map:
                        xs.append(x[j])
                        ys.append(class_map[token])
                        ids.append(token)
            return torch.stack(xs), torch.tensor(ys), torch.tensor(ids)

        item = {"n_train_sequences": len(train_rows), "n_test_sequences": len(test_rows),
                "n_classes": len(classes), "lambda": args.lam, "representations": {}}
        for kind in ("h", "z"):
            xtr, ytr, _ = xy(train_rows, kind)
            xte, yte, idte = xy(test_rows, kind)
            logits, prior = fit_predict(xtr, ytr, xte, len(classes), args.lam)
            pred = logits.argmax(1)
            correct = pred == yte
            majority = int(torch.bincount(ytr, minlength=len(classes)).argmax())
            item["representations"][kind] = {
                "n_train_tokens": len(ytr), "n_test_tokens": len(yte),
                "top1": float(correct.float().mean()),
                "majority_top1": float((yte == majority).float().mean()),
                "train_top1": float((fit_predict(xtr, ytr, xtr, len(classes), args.lam)[0].argmax(1) == ytr).float().mean()),
            }
        out["windows"][window] = item
        print(window, json.dumps(item))
    Path(args.output).write_text(json.dumps(out, indent=2) + "\n")


if __name__ == "__main__":
    main()
