#!/usr/bin/env python3
"""Paired comparison of C285 linear and C293 nonlinear token probes."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch


def linear_seq(reference, split, mode, layer):
    data = reference["splits"][split]["modes"][mode]["layers"][layer]["ridge"]
    return {r["source_index"]: r for r in data["per_sequence"]}


def nonlinear_seq(result, mode, layer, split):
    data = result["windows"][mode][layer]["splits"][split]
    return {r["source_index"]: r for r in data["per_sequence"]}


def bootstrap(values, seed=293, n=5000):
    g = torch.Generator().manual_seed(seed)
    x = torch.tensor(values, dtype=torch.float64)
    means = torch.empty(n, dtype=torch.float64)
    for i in range(n):
        idx = torch.randint(0, len(x), (len(x),), generator=g)
        means[i] = x[idx].mean()
    q = torch.tensor([.025, .975], dtype=means.dtype)
    return [float(v) for v in means.quantile(q)]


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--linear", required=True)
    p.add_argument("--nonlinear", required=True)
    p.add_argument("--output", required=True)
    args = p.parse_args(argv)
    linear = json.loads(Path(args.linear).read_text())
    nonlinear = json.loads(Path(args.nonlinear).read_text())
    out = {"schema": "c293-linear-vs-nonlinear/v1", "splits": {}}
    split_map = {"eval0": "eval_skip_0", "eval128": "eval_skip_128",
                 "fit": "train_fit", "validation": "validation"}
    for nl_split, lin_split in split_map.items():
        # C285 uses global eval row IDs (e.g. 128..255); the reusable feature
        # archive stores within-window ordinal source_index for eval slices.
        id_offset = 128 if nl_split == "eval128" else 0
        out["splits"][nl_split] = {}
        for mode in ("all_valid", "odd_content"):
            out["splits"][nl_split][mode] = {}
            for layer in ("embed", "frontend", "head", "final"):
                a = linear_seq(linear, lin_split, mode, layer)
                b = nonlinear_seq(nonlinear, mode, layer, nl_split)
                deltas, old_correct, new_correct, totals = [], 0, 0, 0
                for ordinal, (local_sid, new_row) in enumerate(sorted(b.items())):
                    sid = local_sid + id_offset
                    if sid not in a:
                        raise RuntimeError(f"missing linear sequence {sid}")
                    old_row = a[sid]
                    total = old_row["total"]
                    if total != new_row["total"]:
                        raise RuntimeError(
                            f"token denominator mismatch {nl_split}/{mode}/{layer}/{sid}")
                    if total <= 0:
                        continue
                    old = old_row["correct"] / total
                    new = new_row["correct"] / total
                    deltas.append(new - old)
                    old_correct += a[sid]["correct"]
                    new_correct += new_row["correct"]
                    totals += total
                mean_delta = sum(deltas) / len(deltas)
                ci = bootstrap(deltas, seed=293 + len(deltas)) if nl_split.startswith("eval") else None
                out["splits"][nl_split][mode][layer] = {
                    "linear_top1_micro": old_correct / totals,
                    "nonlinear_top1_micro": new_correct / totals,
                    "absolute_gain_micro": (new_correct - old_correct) / totals,
                    "sequence_macro_gain": mean_delta,
                    "paired_bootstrap95_macro_gain": ci,
                    "n_sequences": len(deltas),
                    "n_tokens": totals,
                    "best_epoch": nonlinear["windows"][mode][layer]["best_epoch"],
                    "n_fit_tokens": nonlinear["windows"][mode][layer]["n_fit_tokens"],
                }
    Path(args.output).write_text(json.dumps(out, indent=2) + "\n")
    for split in ("eval0", "eval128"):
        print("\n", split)
        for mode in ("all_valid", "odd_content"):
            for layer in ("frontend", "head", "final"):
                x = out["splits"][split][mode][layer]
                print(mode, layer, "gain", round(x["absolute_gain_micro"], 4),
                      "macro", round(x["sequence_macro_gain"], 4), "CI", x["paired_bootstrap95_macro_gain"])


if __name__ == "__main__":
    main()
