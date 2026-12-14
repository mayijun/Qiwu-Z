#!/usr/bin/env python3
"""Linear/MLP token readouts on exported masked-query reader states.

The archive contains one record per eligible sequence with target positions,
IDs and query_z/h_own/z_own vectors.  Fit classes and standardizers use only
the first768 train_fit rows; validation selects lambda/epoch.  Eval is never
used for model selection.  Output retains per-sequence counts for audits.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import torch
from torch import nn

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from dev.probe_text_token_identity import select_class_ids  # noqa: E402

REPRESENTATIONS = ("query_z", "h_own", "z_own")


def sha256_file(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def load_archive(path):
    x = torch.load(path, map_location="cpu", weights_only=False)
    if x.get("schema") != "c302-masked-query-reader-features/v1":
        raise ValueError(f"unexpected schema {x.get('schema')!r}")
    return x


def rows_for(records, split):
    rows = [r for r in records if r["split"] == split]
    return sorted(rows, key=lambda r: (int(r["source_index"]), int(r["stream_index"])))


def flatten(rows, representation, class_ids, vocab_size):
    class_ids = torch.as_tensor(class_ids, dtype=torch.long)
    if class_ids.numel() == 0:
        raise ValueError("no fit-only eligible classes; increase train rows or lower min_count")
    mapping = torch.full((int(vocab_size),), -1, dtype=torch.long)
    mapping[class_ids] = torch.arange(class_ids.numel())
    xs, ys, seq, source, positions = [], [], [], [], []
    for i, r in enumerate(rows):
        ids = r["token_ids"].long()
        y = mapping[ids]
        take = y >= 0
        if not bool(take.any()):
            continue
        x = r[representation].float()
        if x.shape[0] != ids.numel():
            raise RuntimeError("feature/target length mismatch")
        xs.append(x[take])
        ys.append(y[take])
        seq.append(torch.full((int(take.sum()),), i, dtype=torch.long))
        source.append(torch.full((int(take.sum()),), int(r["source_index"]), dtype=torch.long))
        positions.append(r["positions"].long()[take])
    if not xs:
        return None
    return {"x": torch.cat(xs), "y": torch.cat(ys), "seq": torch.cat(seq),
            "source": torch.cat(source), "positions": torch.cat(positions),
            "n_sequences": len(rows)}


def fit_standardizer(x):
    mean = x.mean(0)
    std = x.std(0, unbiased=False).clamp_min(1e-6)
    return mean, std


def fit_ridge(x, y, k, lambdas):
    x = x.double()
    mean, std = fit_standardizer(x)
    xs = ((x - mean) / std).double()
    y_onehot = torch.nn.functional.one_hot(y, k).double()
    yc = y_onehot - y_onehot.mean(0)
    gram = xs.t() @ xs
    rhs = xs.t() @ yc
    # Same centered ridge as C285: intercept is class prior, features centered.
    eigval, eigvec = torch.linalg.eigh(gram)
    projected = eigvec.t() @ rhs  # [d,K]
    coefs = []
    for lam in lambdas:
        coef = eigvec @ (projected / (eigval.clamp_min(0)[:, None] + lam))
        coefs.append(coef.float())
    return {"mean": mean.float(), "std": std.float(), "prior": y_onehot.mean(0).float(),
            "coefs": coefs, "lambdas": lambdas}


def ridge_logits(model, x, index):
    xs = (x - model["mean"]) / model["std"]
    return xs @ model["coefs"][index] + model["prior"]


class MLP(nn.Module):
    def __init__(self, d, hidden, k):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(d, hidden), nn.GELU(), nn.Linear(hidden, k))

    def forward(self, x):
        return self.net(x)


def evaluate(model, x, y, seq, n_seq, kind="ridge", ridge_index=0, batch=2048):
    correct = torch.zeros(n_seq, dtype=torch.long)
    loss_sum = 0.0
    for start in range(0, x.size(0), batch):
        stop = min(x.size(0), start + batch)
        xb, yb, sb = x[start:stop], y[start:stop], seq[start:stop]
        if kind == "ridge":
            logits = ridge_logits(model, xb, ridge_index)
        else:
            model.eval()
            with torch.no_grad():
                logits = model(xb)
        loss_sum += float(nn.functional.cross_entropy(logits, yb, reduction="sum"))
        hit = logits.argmax(1).eq(yb)
        correct += torch.bincount(sb[hit], minlength=n_seq)
    return correct, loss_sum / max(x.size(0), 1)


def train_mlp(fit, val, ridge, k, args, rep_index):
    torch.manual_seed(args.seed + 1009 * rep_index)
    model = MLP(fit["x"].size(1), args.hidden, k)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)
    mean, std = ridge["mean"], ridge["std"]
    xfit = ((fit["x"] - mean) / std).float()
    xval = ((val["x"] - mean) / std).float()
    yfit, yval = fit["y"], val["y"]
    gen = torch.Generator().manual_seed(args.seed)
    best = {"top1": -1.0, "epoch": -1, "state": None}
    bad = 0
    history = []
    for epoch in range(1, args.epochs + 1):
        model.train()
        perm = torch.randperm(xfit.size(0), generator=gen)
        for start in range(0, xfit.size(0), 256):
            idx = perm[start:start + 256]
            opt.zero_grad(set_to_none=True)
            loss = nn.functional.cross_entropy(model(xfit[idx]), yfit[idx])
            loss.backward()
            opt.step()
        correct, ce = evaluate(model, xval, yval, val["seq"], int(val["n_sequences"]), kind="mlp")
        total = torch.bincount(val["seq"], minlength=int(val["n_sequences"]))
        top1 = float(correct.sum() / total.sum())
        history.append({"epoch": epoch, "val_top1": top1, "val_ce": ce})
        if top1 > best["top1"] + 1e-12:
            best = {"top1": top1, "epoch": epoch,
                    "state": {k: v.detach().clone() for k, v in model.state_dict().items()}}
            bad = 0
        else:
            bad += 1
        if bad >= args.patience:
            break
    if best["state"] is None:
        raise RuntimeError("MLP has no selected state")
    model.load_state_dict(best["state"])
    return model, best, history, (mean, std)


def counts_by_sequence(correct, rows, data):
    total = torch.zeros(len(rows), dtype=torch.long)
    total.scatter_add_(0, data["seq"], torch.ones_like(data["seq"]))
    out = []
    for i, r in enumerate(rows):
        out.append({"source_index": int(r["source_index"]),
                    "correct": int(correct[i]), "total": int(total[i])})
    return out


def majority_baselines(fit_rows, rows, class_ids, vocab_size):
    """Global and physical/content-position majority using fit rows only."""
    k = class_ids.numel()
    mapping = torch.full((int(vocab_size),), -1, dtype=torch.long)
    mapping[class_ids] = torch.arange(k)
    labels = []
    for r in fit_rows:
        y = mapping[r["token_ids"].long()]
        labels.append(y[y >= 0])
    labels = torch.cat(labels)
    global_col = int(torch.bincount(labels, minlength=k).argmax())
    pos_counts = {}
    for r in fit_rows:
        y = mapping[r["token_ids"].long()]
        positions = r["positions"].long()
        for pos in positions.unique():
            take = positions == pos
            yy = y[take]
            yy = yy[yy >= 0]
            if yy.numel():
                pos_counts.setdefault(int(pos), []).append(yy)
    pos_col = {}
    for pos, chunks in pos_counts.items():
        yy = torch.cat(chunks)
        pos_col[pos] = int(torch.bincount(yy, minlength=k).argmax())
    out = {}
    for name, selector in (("global", lambda r: torch.zeros_like(r["positions"])),
                           ("position", lambda r: r["positions"])):
        correct = torch.zeros(len(rows), dtype=torch.long)
        total = torch.zeros(len(rows), dtype=torch.long)
        for i, r in enumerate(rows):
            y = mapping[r["token_ids"].long()]
            take = y >= 0
            total[i] = int(take.sum())
            if name == "global":
                pred = torch.full_like(y, global_col)
            else:
                pred = y.clone()
                for pos in r["positions"].tolist():
                    pred[r["positions"] == pos] = pos_col.get(int(pos), global_col)
            correct[i] = int((pred[take] == y[take]).sum())
        out[name] = {"correct": correct.tolist(), "total": total.tolist(),
                     "top1": float(correct.sum() / total.sum().clamp_min(1))}
    return out


def paired_bootstrap_data(correct_a, correct_b, total, source_indices, seed=302, rounds=5000):
    num = (correct_a - correct_b).double()
    den = total.double()
    valid = den > 0
    num, den = num[valid], den[valid]
    observed = float(num.sum() / den.sum())
    g = torch.Generator().manual_seed(seed)
    vals = torch.empty(rounds, dtype=torch.float64)
    for i in range(rounds):
        ix = torch.randint(0, num.numel(), (num.numel(),), generator=g)
        vals[i] = num[ix].sum() / den[ix].sum()
    q = torch.tensor([.025, .975], dtype=torch.float64)
    return {"observed_micro_delta": observed, "ci95": vals.quantile(q).tolist(),
            "n_sequences": int(num.numel()), "seed": seed, "rounds": rounds,
            "unit": "whole sequence; pooled eligible-token numerator/denominator"}


def permuted_null(fit, val, k, args):
    """Fit-label permutation control with same features and ridge selection."""
    g = torch.Generator().manual_seed(args.seed + 77)
    perm = torch.randperm(fit["y"].numel(), generator=g)
    fit_null = dict(fit)
    fit_null["y"] = fit["y"][perm]
    ridge = fit_ridge(fit_null["x"], fit_null["y"], k, [100.0])
    correct, _ = evaluate(ridge, val["x"], val["y"], val["seq"], int(val["n_sequences"]))
    total = torch.bincount(val["seq"], minlength=int(val["n_sequences"]))
    return {"lambda": 100.0, "validation_top1": float(correct.sum() / total.sum()),
            "seed": args.seed + 77, "kind": "fixed fit-label permutation; real val labels"}


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--features", required=True)
    ap.add_argument("--output", required=True)
    ap.add_argument("--lambdas", default="1,10,100,1000")
    ap.add_argument("--hidden", type=int, default=256)
    ap.add_argument("--epochs", type=int, default=60)
    ap.add_argument("--patience", type=int, default=12)
    ap.add_argument("--seed", type=int, default=302)
    ap.add_argument("--bootstrap", type=int, default=5000)
    ap.add_argument("--mlp", action="store_true", help="also train fixed-capacity MLP")
    args = ap.parse_args(argv)
    archive = load_archive(args.features)
    records = archive["records"]
    fit_rows = rows_for(records, "train_fit")
    val_rows = rows_for(records, "train_val")
    eval_rows = {s: rows_for(records, s) for s in ("eval0", "eval128")}
    # Fit classes from true IDs and all target positions, independent of representation.
    fit_ids = [r["token_ids"] for r in fit_rows]
    max_token_id = max(int(r["token_ids"].max()) for r in records if r["token_ids"].numel())
    vocab_size = max_token_id + 1
    class_ids, class_info = select_class_ids(
        torch.cat(fit_ids), torch.ones_like(torch.cat(fit_ids), dtype=torch.bool),
        min_count=10, max_classes=512)
    result = {"schema": "c302-masked-query-readout/v1",
              "feature_sha256": sha256_file(args.features),
              "class_info": class_info, "representations": {},
              "boundary": "Finite readout on masked odd-content positions; not MI, clean-text identity, source selection or decoder use."}
    for rep in REPRESENTATIONS:
        fit = flatten(fit_rows, rep, class_ids, vocab_size)
        val = flatten(val_rows, rep, class_ids, vocab_size)
        if fit is None or val is None:
            raise SystemExit(f"empty fit/val for {rep}")
        ridge = fit_ridge(fit["x"], fit["y"], class_ids.numel(),
                          [float(x) for x in args.lambdas.split(",")])
        val_scores = []
        for li, lam in enumerate(ridge["lambdas"]):
            correct, ce = evaluate(ridge, val["x"], val["y"], val["seq"], len(val_rows),
                                   ridge_index=li)
            total = torch.bincount(val["seq"], minlength=len(val_rows))
            top1 = float(correct.sum() / total.sum())
            val_scores.append({"lambda": lam, "top1": top1, "ce": ce,
                               "correct": int(correct.sum()), "total": int(total.sum())})
        best = max(range(len(val_scores)), key=lambda i: (val_scores[i]["top1"], -val_scores[i]["ce"], -i))
        ridge["selected"] = best
        rep_out = {"ridge": {"selected_index": best, "validation": val_scores,
                             "null": permuted_null(fit, val, class_ids.numel(), args),
                             "splits": {}}}
        for split, rows in [("train_fit", fit_rows), ("train_val", val_rows), *eval_rows.items()]:
            data = fit if split == "train_fit" else val if split == "train_val" else flatten(rows, rep, class_ids, vocab_size)
            if data is None:
                continue
            correct, ce = evaluate(ridge, data["x"], data["y"], data["seq"], len(rows),
                                   ridge_index=best)
            total = torch.bincount(data["seq"], minlength=len(rows))
            per_seq = counts_by_sequence(correct, rows, data)
            rep_out["ridge"]["splits"][split] = {
                "correct": int(correct.sum()), "eligible": int(total.sum()),
                "top1": float(correct.sum() / total.sum()), "ce": ce,
                "per_sequence": per_seq,
                "total_by_sequence": total.tolist(),
                "source_indices": [int(r["source_index"]) for r in rows],
            }
        if args.mlp:
            mlp, best_mlp, history, (mean, std) = train_mlp(
                fit, val, ridge, class_ids.numel(), args, REPRESENTATIONS.index(rep))
            rep_out["mlp"] = {"selected_epoch": best_mlp["epoch"],
                              "validation_top1": best_mlp["top1"],
                              "history": history, "splits": {}}
            for split, rows in [("train_fit", fit_rows), ("train_val", val_rows), *eval_rows.items()]:
                data = (fit if split == "train_fit" else val if split == "train_val"
                        else flatten(rows, rep, class_ids, vocab_size))
                if data is None:
                    continue
                x = ((data["x"] - mean) / std).float()
                correct, ce = evaluate(mlp, x, data["y"], data["seq"], len(rows), kind="mlp")
                total = torch.bincount(data["seq"], minlength=len(rows))
                rep_out["mlp"]["splits"][split] = {
                    "correct": int(correct.sum()), "eligible": int(total.sum()),
                    "top1": float(correct.sum() / total.sum()), "ce": ce,
                    "per_sequence": counts_by_sequence(correct, rows, data),
                    "total_by_sequence": total.tolist(),
                    "source_indices": [int(r["source_index"]) for r in rows],
                }
        for split, rows in eval_rows.items():
            rep_out["ridge"]["splits"][split]["majority"] = majority_baselines(
                fit_rows, rows, class_ids, vocab_size)
        result["representations"][rep] = rep_out
        print(rep, "ridge val", val_scores[best],
              ("mlp val " + str(best_mlp["top1"]) if args.mlp else ""), flush=True)
    # Paired z-vs-query/h on eval using eligible totals.
    result["paired"] = {}
    for split, rows in eval_rows.items():
        for other in ("query_z", "h_own"):
            a = result["representations"]["z_own"]["ridge"]["splits"][split]
            b = result["representations"][other]["ridge"]["splits"][split]
            ca = torch.tensor([r["correct"] for r in a["per_sequence"]])
            cb = torch.tensor([r["correct"] for r in b["per_sequence"]])
            total = torch.tensor(a["total_by_sequence"])
            result["paired"][f"z_own_minus_{other}_{split}"] = paired_bootstrap_data(
                ca, cb, total, a["source_indices"], args.seed, args.bootstrap)
    out = Path(args.output)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(result, indent=2) + "\n")
    print("wrote", out)


if __name__ == "__main__":
    main()
