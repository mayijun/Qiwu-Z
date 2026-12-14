#!/usr/bin/env python3
"""Replay selected C285 linear ridge predictions from frozen C293 features.

This is a generic evidence-replay tool: all paths, including the exact original
C285 identity-probe source, are explicit arguments.  It verifies the source
hash, class counts and per-sequence eval counts before emitting token-level
argmax predictions.  No checkpoint is loaded and no model is trained.
"""
from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from dev.probe_text_token_mlp import (  # noqa: E402
    eligible_token_metadata,
    row_token_offsets,
    selected_flat_indices,
    split_records,
)


def sha256_file(path: str | Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def load_identity_module(path: str | Path, expected_sha256: str):
    actual = sha256_file(path)
    if actual != expected_sha256:
        raise RuntimeError(f"C285 identity source hash mismatch: {actual} != {expected_sha256}")
    spec = importlib.util.spec_from_file_location("c294_c285_identity", path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"cannot load identity source {path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def archive_targets(rows, class_ids, identity):
    """Use the original C285 target implementation on compact valid rows."""
    length = max(int(row["ids"].numel()) for row in rows)
    ids = torch.zeros((len(rows), length), dtype=torch.long)
    layouts = {
        "all_valid": {
            "mask": torch.zeros_like(ids, dtype=torch.bool),
            "positions": torch.zeros_like(ids),
        },
        "odd_content": {
            "mask": torch.zeros_like(ids, dtype=torch.bool),
            "positions": torch.full_like(ids, -1),
        },
    }
    for i, row in enumerate(rows):
        n = int(row["ids"].numel())
        ids[i, :n] = row["ids"]
        for mode, key in (("all_valid", "physical_position"),
                          ("odd_content", "content_position")):
            positions = row[key]
            if positions.numel() != n:
                raise RuntimeError(f"{mode} position length mismatch")
            layouts[mode]["positions"][i, :n] = positions
        layouts["all_valid"]["mask"][i, :n] = True
        layouts["odd_content"]["mask"][i, :n] = row["odd_content"]
    return ids, {
        mode: identity.prepare_targets(ids, layouts[mode], class_ids)
        for mode in ("all_valid", "odd_content")
    }


def compare_sequence_counts(correct, target, reference, split, mode, layer):
    reference_split = {"eval0": "eval_skip_0", "eval128": "eval_skip_128"}[split]
    rows = reference["splits"][reference_split]["modes"][mode]["layers"][layer]["ridge"]["per_sequence"]
    totals = target["total_by_seq"].tolist()
    if len(rows) != len(correct) or len(rows) != len(totals):
        raise RuntimeError(f"sequence length mismatch {split}/{mode}/{layer}")
    for i, row in enumerate(rows):
        if int(row["source_index"]) != int(reference["splits"][reference_split]["source_indices"][i]):
            raise RuntimeError(f"reference source order mismatch {split}/{mode}/{layer}/{i}")
        if int(row["correct"]) != int(correct[i]) or int(row["total"]) != int(totals[i]):
            raise RuntimeError(
                "linear replay mismatch "
                f"{split}/{mode}/{layer}/seq{i}: "
                f"correct {int(correct[i])} vs {row['correct']}, "
                f"total {int(totals[i])} vs {row['total']}")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", required=True)
    parser.add_argument("--reference", required=True)
    parser.add_argument("--identity-source", required=True)
    parser.add_argument("--output", required=True)
    args = parser.parse_args(argv)

    reference_path = Path(args.reference)
    reference = json.loads(reference_path.read_text())
    expected_source = reference["source"]["probe_sha256"]
    identity = load_identity_module(args.identity_source, expected_source)
    archive = torch.load(args.archive, map_location="cpu", weights_only=False)
    if archive.get("schema") != "c293-text-token-features/v1":
        raise RuntimeError(f"unsupported archive {archive.get('schema')!r}")
    records = archive["records"]
    fit_all = split_records(records, "train")
    n_fit = int(round(len(fit_all) * 0.75))
    fit_rows = fit_all[:n_fit]
    if n_fit != 768:
        raise RuntimeError(f"expected the pre-registered 768 fit rows, got {n_fit}")
    splits = {
        "eval0": split_records(records, "eval0"),
        "eval128": split_records(records, "eval128"),
    }
    output = {
        "schema": "c294-linear-token-predictions/v1",
        "reference_sha256": sha256_file(reference_path),
        "archive_sha256": sha256_file(args.archive),
        "identity_source_sha256": expected_source,
        "reconciliation": "per-sequence correct/total exactly matched C285 for every emitted row",
        "modes": {},
    }

    for mode in ("all_valid", "odd_content"):
        class_ids = torch.tensor(
            reference["eligibility"][mode]["class_ids"], dtype=torch.long)
        fit_ids, fit_targets = archive_targets(fit_rows, class_ids, identity)
        del fit_ids
        fit_target = fit_targets[mode]
        old = reference["eligibility"][mode]
        checks = {
            "class_ids": old["class_ids"],
            "class_fit_counts": old["class_fit_counts"],
            "fit_eligible_positions": old["fit_eligible_positions"],
            "fit_target_positions": old["fit_target_positions"],
        }
        current = {
            "class_ids": class_ids.tolist(),
            "class_fit_counts": torch.bincount(
                fit_target["y"][fit_target["eligible"]],
                minlength=class_ids.numel()).tolist(),
            "fit_eligible_positions": int(fit_target["eligible"].sum()),
            "fit_target_positions": int(fit_target["base_mask"].sum()),
        }
        if current != checks:
            raise RuntimeError(f"fit eligibility mismatch for {mode}: {current} != {checks}")
        output["modes"][mode] = {}
        for layer in ("embed", "frontend", "head", "final"):
            x_fit = torch.cat([row[layer].float() for row in fit_rows], dim=0)
            fit_idx, _ = selected_flat_indices(fit_rows, fit_target)
            y_fit = fit_target["y"][fit_target["eligible"]]
            if fit_idx.numel() != y_fit.numel():
                raise RuntimeError("fit index/label mismatch")
            # Only real labels are needed for the selected real ridge.  Passing
            # y again as null_y preserves the original accumulator API.
            acc = identity.make_fit_accumulator(
                x_fit.size(1), class_ids.numel(), "cpu", torch.float64)
            identity.accumulate_fit(
                acc, x_fit[fit_idx], y_fit, y_fit)
            selected_lambda = float(
                reference["selection"][mode][layer]["selected_lambda"])
            ridge = identity.solve_ridges(acc, [selected_lambda], null=False)
            layer_out = {}
            for split, rows in splits.items():
                _, targets = archive_targets(rows, class_ids, identity)
                target = targets[mode]
                x_all = torch.cat([row[layer].float() for row in rows], dim=0)
                idx, seq = selected_flat_indices(rows, target)
                y = target["y"][target["eligible"]]
                logits = identity.ridge_logits(ridge, x_all[idx], 0)
                predictions = logits.argmax(dim=1).cpu()
                correct_flat = predictions.eq(y)
                correct = torch.bincount(
                    seq[correct_flat], minlength=len(rows)).cpu()
                compare_sequence_counts(
                    correct, target, reference, split, mode, layer)
                metadata = eligible_token_metadata(rows, target)
                if not torch.equal(metadata["flat_index"], idx):
                    raise RuntimeError("metadata flat-index mismatch")
                if not torch.equal(metadata["sequence_index"], seq):
                    raise RuntimeError("metadata sequence-index mismatch")
                tokens = []
                for j in range(predictions.numel()):
                    tokens.append({
                        "sequence_index": int(metadata["sequence_index"][j]),
                        "source_index": int(metadata["source_index"][j]),
                        "token_id": int(metadata["token_id"][j]),
                        "target_col": int(metadata["class_col"][j]),
                        "pred_col": int(predictions[j]),
                        "physical_position": int(metadata["physical_position"][j]),
                        "content_position": int(metadata["content_position"][j]),
                    })
                layer_out[split] = {
                    "selected_lambda": selected_lambda,
                    "class_ids": old["class_ids"],
                    "tokens": tokens,
                }
                print(f"{mode:11s} {layer:8s} {split:7s} "
                      f"tokens={len(tokens)} correct={int(correct.sum())} "
                      f"lambda={selected_lambda:g} OK", flush=True)
            output["modes"][mode][layer] = layer_out

    path = Path(args.output)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(output, ensure_ascii=False, separators=(",", ":")),
                   encoding="utf-8")
    tmp.replace(path)
    print(f"wrote {path}")


if __name__ == "__main__":
    main()
