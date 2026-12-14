#!/usr/bin/env python3
"""Pre-registered paired token-strata analysis for C285/C293 predictions.

All inputs are explicit: C294 preregistration, token surfaces, fit counts and
the two per-token prediction archives.  The tool refuses to emit a substantive
comparison unless token order, labels, sequence totals and additive partitions
reconcile exactly.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import re
import unicodedata
from pathlib import Path

import torch

LAYERS = ("embed", "frontend", "head", "final")
SPLITS = ("eval0", "eval128")
MODES = ("all_valid", "odd_content")
DIMENSIONS = ("surface", "frequency", "position")


def sha256_file(path: str | Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def surface_text(surface: str) -> str:
    # SentencePiece uses U+2581 for a word-start space.  Treat both forms alike.
    return surface.replace("▁", " ")


def classify_surface(token_id, surface, spec, special_ids):
    text = surface_text(surface)
    stripped = text.strip().lower()
    nonspace = [c for c in text if not c.isspace()]
    if int(token_id) in special_ids:
        return "special"
    if not nonspace:
        return "whitespace"
    if all(unicodedata.category(c).startswith(("P", "S")) for c in nonspace):
        return "punctuation_or_symbol"
    if all(c.isnumeric() for c in nonspace) or stripped in spec["numeric_words"]:
        return "number"
    if stripped in spec["function_words"]:
        return "function_word"
    word_start = text[:1].isspace() or (text[:1].isupper() and not text[:1].isnumeric())
    if ((not word_start and not text[:1].isupper())
            or stripped in spec["bound_pieces"]):
        return "subword_fragment"
    if re.fullmatch(r"[a-z]+", stripped):
        return "open_class_word"
    return "other_surface"


def frequency_stratum(count, spec):
    for name, bounds in spec["frequency_bins_all_valid_fit_count"].items():
        lo, hi = bounds
        if int(count) >= int(lo) and (hi is None or int(count) <= int(hi)):
            return name
    raise RuntimeError(f"fit count {count} falls outside fixed frequency bins")


def position_stratum(position, mode, spec):
    if mode == "all_valid":
        bands = ((0, 3, "0-3"), (4, 15, "4-15"),
                 (16, 31, "16-31"), (32, 63, "32-63"))
    else:
        bands = ((1, 5, "1-5"), (7, 15, "7-15"), (17, 10_000, "17+"))
    value = int(position)
    for lo, hi, name in bands:
        if lo <= value <= hi:
            return name
    raise RuntimeError(f"position {value} outside {mode} bands")


def load_prediction_rows(path, source):
    blob = json.loads(Path(path).read_text())
    if blob.get("schema") != source["expected_schema"]:
        raise RuntimeError(f"unexpected prediction schema in {path}: {blob.get('schema')}")
    return blob


def get_tokens(blob, mode, layer, split):
    try:
        return blob["modes"][mode][layer][split]["tokens"]
    except KeyError as exc:
        raise RuntimeError(f"missing prediction tokens {mode}/{layer}/{split}") from exc


def validate_token_pair(linear_tokens, mlp_tokens, class_ids, source_indices, split):
    if len(linear_tokens) != len(mlp_tokens):
        raise RuntimeError("linear/MLP token count mismatch")
    n_rows = len(source_indices)
    rows = []
    for i, (a, b) in enumerate(zip(linear_tokens, mlp_tokens)):
        for key in ("sequence_index", "source_index", "token_id", "target_col",
                    "physical_position", "content_position"):
            if a[key] != b[key]:
                raise RuntimeError(f"token alignment mismatch at {i}: {key}")
        if not (0 <= a["target_col"] < len(class_ids)):
            raise RuntimeError(f"target column out of range at {i}")
        if int(class_ids[a["target_col"]]) != int(a["token_id"]):
            raise RuntimeError(f"class ID mismatch at {i}")
        if not (0 <= b["pred_col"] < len(class_ids)):
            raise RuntimeError(f"prediction column out of range at {i}")
        seq = int(a["sequence_index"])
        if not 0 <= seq < n_rows:
            raise RuntimeError(f"sequence index {seq} outside {n_rows}")
        if int(a["source_index"]) != int(source_indices[seq]):
            raise RuntimeError(f"source index mismatch at sequence {seq}")
        rows.append({
            "sequence_index": seq,
            "source_index": int(a["source_index"]),
            "token_id": int(a["token_id"]),
            "target_col": int(a["target_col"]),
            "linear_correct": int(a["pred_col"] == a["target_col"]),
            "mlp_correct": int(b["pred_col"] == b["target_col"]),
            "physical_position": int(a["physical_position"]),
            "content_position": int(a["content_position"]),
        })
    return rows


def summarize_groups(rows, labels, n_sequences, active_sequences, bootstrap, seed, samples):
    """Return additive micro metrics and whole-sequence paired intervals."""
    groups = {}
    for row, label in zip(rows, labels):
        groups.setdefault(label, []).append(row)
    overall_n = len(rows)
    output = {}
    for label, group in sorted(groups.items()):
        seq = torch.tensor([r["sequence_index"] for r in group], dtype=torch.long)
        lin = torch.tensor([r["linear_correct"] for r in group], dtype=torch.long)
        mlp = torch.tensor([r["mlp_correct"] for r in group], dtype=torch.long)
        den_all = torch.bincount(seq, minlength=n_sequences)
        lin_all = torch.bincount(seq[lin.bool()], minlength=n_sequences)
        mlp_all = torch.bincount(seq[mlp.bool()], minlength=n_sequences)
        den = den_all[active_sequences]
        lin_by_seq = lin_all[active_sequences]
        mlp_by_seq = mlp_all[active_sequences]
        n = int(den.sum())
        lin_correct = int(lin.sum())
        mlp_correct = int(mlp.sum())
        result = {
            "tokens": n,
            "sequences": int((den > 0).sum()),
            "linear_correct": lin_correct,
            "mlp_correct": mlp_correct,
            "linear_top1": lin_correct / n,
            "mlp_top1": mlp_correct / n,
            "paired_micro_gain": (mlp_correct - lin_correct) / n,
            "contribution_to_overall_gain": (mlp_correct - lin_correct) / overall_n,
            "share_of_tokens": n / overall_n,
        }
        if bootstrap:
            result["paired_bootstrap95_micro_gain"] = bootstrap(
                den, mlp_by_seq - lin_by_seq, seed=seed, samples=samples)
        output[label] = result
    return output


def make_bootstrap(samples):
    def bootstrap(den, delta_num, *, seed, samples=samples):
        # The resampling unit is a whole sequence from the active set: the same
        # mode/layer/window sequences with at least one eligible token as C293.
        # For a stratum with no token in a sampled sequence, both numerator and
        # denominator contribute zero after indexing these per-sequence arrays.
        n = den.numel()
        denominator = den.to(torch.float64)
        numerator = delta_num.to(torch.float64)
        observed = float(numerator.sum() / denominator.sum().clamp_min(1))
        generator = torch.Generator(device="cpu").manual_seed(seed)
        values = []
        zero_denominator = 0
        for _ in range(samples):
            pick = torch.randint(0, n, (n,), generator=generator)
            d = float(denominator[pick].sum())
            if d <= 0:
                zero_denominator += 1
                continue
            values.append(float(numerator[pick].sum() / d))
        if zero_denominator > 0.05 * samples:
            return {"observed": observed, "ci95": None,
                    "reason": "sparse_stratum",
                    "zero_denominator_replicates": zero_denominator,
                    "defined_replicates": len(values)}
        ordered = torch.tensor(values, dtype=torch.float64)
        q = torch.tensor([0.025, 0.975], dtype=torch.float64)
        ci = [float(x) for x in torch.quantile(ordered, q)]
        return {"observed": observed, "ci95": ci,
                "reason": None, "zero_denominator_replicates": zero_denominator,
                "defined_replicates": len(values), "seed": seed,
                "unit": "whole sequence; micro denominator within stratum"}
    return bootstrap


def reconcile_archive_counts(rows, reference, mlp_reference, mode, layer, split):
    lin_key = {"eval0": "eval_skip_0", "eval128": "eval_skip_128"}[split]
    lin = reference["splits"][lin_key]["modes"][mode]["layers"][layer]["ridge"]
    mlp_block = mlp_reference["modes"][mode][layer]["real"]
    mlp = mlp_block["splits"][split]["mlp"]
    selected_lambda = float(reference["selection"][mode][layer]["selected_lambda"])
    if selected_lambda < 0:
        raise RuntimeError("invalid selected lambda")
    if int(mlp_block["selected_epoch"]) <= 0:
        raise RuntimeError("invalid selected MLP epoch")
    for name, metrics in (("linear", lin), ("mlp", mlp)):
        if int(metrics["eligible_targets"]) != len(rows):
            raise RuntimeError(f"{name} total mismatch {mode}/{layer}/{split}")
        expected = torch.tensor([int(r["correct"]) for r in metrics["per_sequence"]])
        actual = torch.zeros(len(expected), dtype=torch.long)
        for row in rows:
            actual[row["sequence_index"]] += row[f"{name}_correct"]
        if not torch.equal(expected, actual):
            bad = int((expected != actual).sum())
            raise RuntimeError(
                f"{name} per-sequence mismatch {mode}/{layer}/{split}: {bad} sequences")
        totals = torch.zeros(len(expected), dtype=torch.long)
        for row in rows:
            totals[row["sequence_index"]] += 1
        if totals.tolist() != [int(r["total"]) for r in metrics["per_sequence"]]:
            raise RuntimeError(f"{name} denominator mismatch {mode}/{layer}/{split}")


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--preregistration", required=True)
    parser.add_argument("--token-surfaces", required=True)
    parser.add_argument("--linear-predictions", required=True)
    parser.add_argument("--mlp-predictions", required=True)
    parser.add_argument("--linear-reference", required=True)
    parser.add_argument("--mlp-reference", required=True)
    parser.add_argument("--output", required=True)
    return parser.parse_args(argv)


def main(argv=None):
    args = parse_args(argv)
    prereg = json.loads(Path(args.preregistration).read_text())
    taxonomy = prereg["taxonomy"]
    surfaces_blob = json.loads(Path(args.token_surfaces).read_text())
    linear_reference = json.loads(Path(args.linear_reference).read_text())
    mlp_reference = json.loads(Path(args.mlp_reference).read_text())
    linear_blob = load_prediction_rows(
        args.linear_predictions, {"expected_schema": "c294-linear-token-predictions/v1"})
    mlp_blob = load_prediction_rows(
        args.mlp_predictions, {"expected_schema": "c294-token-predictions/v1"})
    fit_counts = {
        mode: dict(zip(
            linear_reference["eligibility"][mode]["class_ids"],
            linear_reference["eligibility"][mode]["class_fit_counts"]))
        for mode in MODES
    }
    all_counts = fit_counts["all_valid"]
    special_ids = {int(x) for x in surfaces_blob["all_special_ids"]}
    bootstrap_samples = int(prereg["metrics"]["bootstrap_samples"])
    bootstrap_seed = int(prereg["metrics"]["bootstrap_seed"])
    bootstrap = make_bootstrap(bootstrap_samples)
    token_class_map = {}
    for token_id, count in all_counts.items():
        key = str(token_id)
        if key not in surfaces_blob["tokens"]:
            raise RuntimeError(f"missing token surface for {token_id}")
        surface = surfaces_blob["tokens"][key]["surface"]
        token_class_map[key] = {
            "surface": surface,
            "decoded": surfaces_blob["tokens"][key].get("decoded"),
            "fit_count_all_valid": count,
            "surface_class": classify_surface(token_id, surface, taxonomy, special_ids),
            "frequency": frequency_stratum(count, taxonomy),
        }

    output = {
        "schema": "c294-token-strata/v1",
        "preregistration_sha256": sha256_file(args.preregistration),
        "input_sha256": {
            "token_surfaces": sha256_file(args.token_surfaces),
            "linear_predictions": sha256_file(args.linear_predictions),
            "mlp_predictions": sha256_file(args.mlp_predictions),
            "linear_reference": sha256_file(args.linear_reference),
            "mlp_reference": sha256_file(args.mlp_reference),
        },
        "status": "reconciled",
        "dimensions": {},
        "token_class_map": token_class_map,
        "boundary": prereg["boundaries"],
    }

    for mode in MODES:
        output["dimensions"][mode] = {}
        for layer in LAYERS:
            output["dimensions"][mode][layer] = {}
            for split in SPLITS:
                class_ids = linear_reference["eligibility"][mode]["class_ids"]
                lin_tokens = get_tokens(linear_blob, mode, layer, split)
                mlp_tokens = get_tokens(mlp_blob, mode, layer, split)
                ref_rows = linear_reference["splits"][
                    {"eval0": "eval_skip_0", "eval128": "eval_skip_128"}[split]
                ]["source_indices"]
                rows = validate_token_pair(
                    lin_tokens, mlp_tokens, class_ids, ref_rows, split)
                reconcile_archive_counts(
                    rows, linear_reference, mlp_reference, mode, layer, split)
                labels = {dimension: [] for dimension in DIMENSIONS}
                for row in rows:
                    token_id = row["token_id"]
                    key = str(token_id)
                    if key not in surfaces_blob["tokens"]:
                        raise RuntimeError(f"missing token surface for {token_id}")
                    surface = surfaces_blob["tokens"][key]["surface"]
                    surface_class = classify_surface(
                        token_id, surface, taxonomy, special_ids)
                    count = all_counts[token_id]
                    frequency = frequency_stratum(count, taxonomy)
                    position_key = ("physical_position" if mode == "all_valid"
                                    else "content_position")
                    position = position_stratum(row[position_key], mode, taxonomy)
                    labels["surface"].append(surface_class)
                    labels["frequency"].append(frequency)
                    labels["position"].append(position)
                split_out = {"tokens": len(rows), "dimensions": {}}
                active_sequences = torch.tensor([
                    i for i, metrics in enumerate(
                        linear_reference["splits"][
                            {"eval0": "eval_skip_0", "eval128": "eval_skip_128"}[split]
                        ]["modes"][mode]["layers"][layer]["ridge"]["per_sequence"])
                    if int(metrics["total"]) > 0
                ], dtype=torch.long)
                for dimension in DIMENSIONS:
                    groups = summarize_groups(
                        rows, labels[dimension], len(ref_rows), active_sequences,
                        bootstrap, seed=bootstrap_seed, samples=bootstrap_samples)
                    total_n = sum(g["tokens"] for g in groups.values())
                    total_delta = sum(
                        g["mlp_correct"] - g["linear_correct"]
                        for g in groups.values())
                    if total_n != len(rows):
                        raise RuntimeError(f"{dimension} partition lost tokens")
                    overall_delta = sum(r["mlp_correct"] - r["linear_correct"] for r in rows)
                    if total_delta != overall_delta:
                        raise RuntimeError(f"{dimension} additive delta mismatch")
                    split_out["dimensions"][dimension] = groups
                output["dimensions"][mode][layer][split] = split_out
                print(f"{mode:11s} {layer:8s} {split:7s} n={len(rows):4d} "
                      f"gain={overall_delta / len(rows):+.5f} reconciled", flush=True)

    # Compact primary decision support; all cells remain available above.
    decisions = {}
    for mode in MODES:
        decisions[mode] = {}
        for layer in ("head", "final"):
            windows = []
            for split in SPLITS:
                group = output["dimensions"][mode][layer][split]["dimensions"]["surface"].get(
                    "open_class_word")
                windows.append(group)
            gains = [g["paired_micro_gain"] if g else None for g in windows]
            cis = [g["paired_bootstrap95_micro_gain"]["ci95"] if g else None
                   for g in windows]
            same_positive = all(g is not None and g >= 0.05 for g in gains)
            ci_nonzero = any(ci is not None and ci[0] > 0 or ci is not None and ci[1] < 0
                             for ci in cis)
            decisions[mode][layer] = {
                "open_class_gains": gains,
                "open_class_ci95": cis,
                "meets_material_rescue_rule": bool(same_positive and ci_nonzero),
            }
    output["decision_support"] = decisions
    path = Path(args.output)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(output, ensure_ascii=False, indent=2), encoding="utf-8")
    tmp.replace(path)
    print(f"wrote {path}")


if __name__ == "__main__":
    main()
