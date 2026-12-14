#!/usr/bin/env python3
"""C299: join clean-text token probes to masked-query reader/decoder outcomes.

This tool is deliberately read-only and path-parameterized.  It consumes the
archived C285 per-token counterfactuals and C294 per-token predictions, verifies
their alignment and sequence-weighted totals, then reports pre-registered
surface/frequency/position and probe-correctness strata with whole-sequence
bootstrap intervals.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from collections import defaultdict
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from dev.analyze_text_token_strata import (  # noqa: E402
    classify_surface,
    frequency_stratum,
    position_stratum,
)

WINDOWS = (("skip0", "eval0", 0), ("skip128", "eval128", 128))
CONDITIONS = ("other", "zero", "global", "position")
METRICS = ("ce", "target_logit")


def sha256_file(path: str | Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def close(actual, expected, tolerance=2e-5):
    return abs(float(actual) - float(expected)) <= tolerance


def summarize(rows, value_keys, sequence_domain, samples, seed, sparse_threshold=.05):
    """Compute micro and sequence-macro summaries for a list of token rows."""
    if not rows:
        return None
    sequence_domain = sorted(set(sequence_domain))
    domain_size = max(sequence_domain) + 1
    seq = torch.tensor([r["sequence_index"] for r in rows], dtype=torch.long)
    den = torch.bincount(seq, minlength=domain_size)
    active = torch.tensor([i for i in sequence_domain if den[i] > 0], dtype=torch.long)
    n = len(rows)
    output = {
        "tokens": n,
        "sequences": int(active.numel()),
        "source_indices": sorted({int(r["source_index"]) for r in rows}),
    }
    for key in value_keys:
        values = torch.tensor([float(r[key]) for r in rows], dtype=torch.float64)
        by_seq_num = torch.bincount(seq, weights=values, minlength=domain_size)
        micro = float(values.mean())
        seq_means = by_seq_num[active] / den[active].to(torch.float64)
        macro = float(seq_means.mean())
        result = {"micro": micro, "sequence_macro_over_active_sequences": macro}
        if samples and active.numel() < 2:
            result["bootstrap95_micro"] = None
            result["bootstrap_status"] = "insufficient_sequence_support"
            result["active_sequences"] = int(active.numel())
        elif samples:
            # Resample only sequences with at least one token in this group.
            a_num = by_seq_num[active]
            a_den = den[active].to(torch.float64)
            generator = torch.Generator(device="cpu").manual_seed(seed)
            draws = []
            zero_den = 0
            for _ in range(samples):
                pick = torch.randint(0, active.numel(), (active.numel(),), generator=generator)
                denominator = float(a_den[pick].sum())
                if denominator <= 0:
                    zero_den += 1
                    continue
                draws.append(float(a_num[pick].sum() / denominator))
            if zero_den > sparse_threshold * samples or not draws:
                result["bootstrap95_micro"] = None
                result["bootstrap_status"] = "sparse_stratum"
                result["zero_denominator_replicates"] = zero_den
            else:
                q = torch.tensor([.025, .975], dtype=torch.float64)
                result["bootstrap95_micro"] = [
                    float(x) for x in torch.quantile(
                        torch.tensor(draws, dtype=torch.float64), q)]
                result["bootstrap_status"] = "ok"
                result["zero_denominator_replicates"] = zero_den
            result["bootstrap_samples_defined"] = len(draws)
        output[key] = result
    return output


def verify_sequence_accounting(seq_records, rows, tolerance=2e-5):
    """Check token-weighted CE/logit deltas against every archived sequence."""
    by_source = defaultdict(list)
    for row in rows:
        by_source[int(row["source_index"])].append(row)
    for seq in seq_records:
        source_index = int(seq["source_index"])
        seq_rows = by_source[source_index]
        n = int(seq["n_ce"])
        if len(seq_rows) != n or n == 0:
            raise RuntimeError(f"token count mismatch at {source_index}")
        for condition in ("own",) + CONDITIONS:
            ce_values = [r["ce_own"] if condition == "own"
                         else r["ce_own"] + r[f"ce_{condition}_minus_own"]
                         for r in seq_rows]
            if not close(sum(ce_values) / n, seq[condition], tolerance):
                raise RuntimeError(f"sequence CE mismatch {source_index}/{condition}")
            if condition != "own":
                logit_delta = sum(
                    r[f"target_logit_{condition}_minus_own"] for r in seq_rows) / n
                if not close(logit_delta, seq[f"target_logit_{condition}_minus_own"],
                             tolerance):
                    raise RuntimeError(f"sequence logit mismatch {source_index}/{condition}")


def transition(linear_correct, mlp_correct):
    if linear_correct and mlp_correct:
        return "both_correct"
    if not linear_correct and mlp_correct:
        return "linear_wrong_mlp_correct"
    if linear_correct and not mlp_correct:
        return "linear_correct_mlp_wrong"
    return "both_wrong"


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--preregistration", required=True)
    parser.add_argument("--taxonomy-preregistration", required=True,
                        help="C294 preregistration containing the verbatim closed-class lists")
    parser.add_argument("--reader-reference", required=True)
    parser.add_argument("--linear-reference", required=True)
    parser.add_argument("--linear-predictions", required=True)
    parser.add_argument("--mlp-predictions", required=True)
    parser.add_argument("--token-surfaces", required=True)
    parser.add_argument("--output", required=True)
    args = parser.parse_args(argv)

    prereg = json.loads(Path(args.preregistration).read_text())
    taxonomy_path = Path(args.taxonomy_preregistration)
    taxonomy_sha = sha256_file(taxonomy_path)
    expected_taxonomy_sha = prereg["inputs"]["c294_preregistration_sha256"]
    if taxonomy_sha != expected_taxonomy_sha:
        raise RuntimeError(
            f"C294 taxonomy preregistration changed: {taxonomy_sha} != {expected_taxonomy_sha}")
    input_paths = {
        "reader_reference": (args.reader_reference, "reader_source_message_sha256"),
        "linear_reference": (args.linear_reference, "linear_reference_sha256"),
        "linear_predictions": (args.linear_predictions, "linear_predictions_sha256"),
        "mlp_predictions": (args.mlp_predictions, "mlp_predictions_sha256"),
        "token_surfaces": (args.token_surfaces, "token_surfaces_sha256"),
    }
    input_hashes = {"c294_taxonomy_preregistration": taxonomy_sha}
    for key, (path, prereg_hash_key) in input_paths.items():
        actual = sha256_file(path)
        input_hashes[key] = actual
        expected = prereg["inputs"][prereg_hash_key]
        if actual != expected:
            raise RuntimeError(f"input hash mismatch for {key}: {actual} != {expected}")
    taxonomy_source = json.loads(taxonomy_path.read_text())
    reader = json.loads(Path(args.reader_reference).read_text())
    linear_ref = json.loads(Path(args.linear_reference).read_text())
    linear_blob = json.loads(Path(args.linear_predictions).read_text())
    mlp_blob = json.loads(Path(args.mlp_predictions).read_text())
    surfaces_blob = json.loads(Path(args.token_surfaces).read_text())
    taxonomy = taxonomy_source["taxonomy"]
    special_ids = {int(x) for x in surfaces_blob["all_special_ids"]}
    fit_counts = dict(zip(
        linear_ref["eligibility"]["all_valid"]["class_ids"],
        linear_ref["eligibility"]["all_valid"]["class_fit_counts"]))
    samples = int(prereg["bootstrap"]["samples"])
    seed = int(prereg["bootstrap"]["seed"])
    value_keys = ["ce_own", "target_logit_own"]
    for condition in CONDITIONS:
        value_keys.extend([f"ce_{condition}_minus_own",
                           f"target_logit_{condition}_minus_own"])

    output = {
        "schema": "c299-reader-decoder-token-use/v1",
        "preregistration_sha256": sha256_file(args.preregistration),
        "input_sha256": input_hashes,
        "status": "reconciled",
        "windows": {},
        "boundary": prereg["boundaries"],
    }

    for window, split, global_offset in WINDOWS:
        block = reader["windows"][window]
        seq_records = block["records"]
        source_to_seq = {int(r["source_index"]): i for i, r in enumerate(seq_records)}
        if len(source_to_seq) != len(seq_records):
            raise RuntimeError(f"duplicate source_index in {window}")
        raw_tokens = block["token_records"]
        seen_keys = set()
        rows = []
        for raw in raw_tokens:
            source_index = int(raw["source_index"])
            position = int(raw["position"])
            key = (source_index, position)
            if key in seen_keys:
                raise RuntimeError(f"duplicate decoder token key {key}")
            seen_keys.add(key)
            if source_index not in source_to_seq:
                raise RuntimeError(f"token source {source_index} absent from seq records")
            if int(raw["index"]) != source_to_seq[source_index]:
                raise RuntimeError(f"sequence index mismatch at {key}")
            for condition in CONDITIONS:
                for metric in METRICS:
                    direct = float(raw[f"{metric}_{condition}"]) - float(raw[f"{metric}_own"])
                    archived = float(raw[f"{metric}_{condition}_minus_own"])
                    if not close(direct, archived, 1e-5):
                        raise RuntimeError(
                            f"condition delta mismatch {key}/{condition}/{metric}: "
                            f"{direct} vs {archived}")
            row = {
                "window": window,
                "sequence_index": int(raw["index"]),
                "source_index": source_index,
                "position": position,
                "content_position": int(raw["content_position"]),
                "token_id": int(raw["token_id"]),
                **{key: float(raw[key]) for key in value_keys},
            }
            for condition in CONDITIONS:
                row[f"ce_{condition}"] = float(raw[f"ce_{condition}"])
                row[f"target_logit_{condition}"] = float(
                    raw[f"target_logit_{condition}"])
            token_id = row["token_id"]
            surface_info = surfaces_blob["tokens"].get(str(token_id))
            if surface_info is None:
                raise RuntimeError(f"missing token surface {token_id}")
            row["surface_class"] = classify_surface(
                token_id, surface_info["surface"], taxonomy, special_ids)
            if token_id in fit_counts:
                row["fit_count_all_valid"] = int(fit_counts[token_id])
                row["frequency"] = frequency_stratum(
                    fit_counts[token_id], taxonomy)
            else:
                row["fit_count_all_valid"] = None
                row["frequency"] = "unseen_or_lt10_in_c285_fit"
            row["position_band"] = position_stratum(
                row["content_position"], "odd_content", taxonomy)
            rows.append(row)

        # Verify sequence-weighted CE/logit accounting against the original
        # per-sequence records before creating any strata.
        verify_sequence_accounting(seq_records, rows)

        joined = {}
        for mode in ("odd_content", "all_valid"):
            class_ids = [int(x) for x in linear_ref["eligibility"][mode]["class_ids"]]
            lin_tokens = linear_blob["modes"][mode]["head"][split]["tokens"]
            mlp_tokens = mlp_blob["modes"][mode]["head"][split]["tokens"]
            if len(lin_tokens) != len(mlp_tokens):
                raise RuntimeError(f"C294 prediction length mismatch {mode}/{split}")
            pmap = {}
            for lin, mlp in zip(lin_tokens, mlp_tokens):
                for field in ("sequence_index", "source_index", "physical_position",
                              "content_position", "token_id", "target_col"):
                    if lin[field] != mlp[field]:
                        raise RuntimeError(f"C294 pair mismatch {mode}/{split}/{field}")
                key = (int(lin["source_index"]), int(lin["physical_position"]))
                if key in pmap:
                    raise RuntimeError(f"duplicate C294 key {key}")
                pmap[key] = {
                    "sequence_index": int(lin["sequence_index"]),
                    "content_position": int(lin["content_position"]),
                    "token_id": int(lin["token_id"]),
                    "target_col": int(lin["target_col"]),
                    "linear_correct": int(lin["pred_col"] == lin["target_col"]),
                    "mlp_correct": int(mlp["pred_col"] == mlp["target_col"]),
                }
            cohort = []
            for row in rows:
                prediction = pmap.get((row["source_index"], row["position"]))
                if prediction is None:
                    continue
                if prediction["token_id"] != row["token_id"]:
                    raise RuntimeError(f"join token ID mismatch at {row['source_index']}/{row['position']}")
                if prediction["sequence_index"] != row["sequence_index"]:
                    raise RuntimeError(f"join sequence index mismatch at {key}")
                if prediction["content_position"] != row["content_position"]:
                    raise RuntimeError(f"join content position mismatch at {key}")
                if class_ids[prediction["target_col"]] != row["token_id"]:
                    raise RuntimeError(f"target_col mapping mismatch at {key}")
                merged = dict(row)
                merged.update(prediction)
                merged["transition"] = transition(
                    prediction["linear_correct"], prediction["mlp_correct"])
                cohort.append(merged)
            joined[mode] = cohort

        if len(joined["all_valid"]) < len(joined["odd_content"]):
            raise RuntimeError("all_valid join unexpectedly smaller than odd_content")
        odd_keys = {(r["source_index"], r["position"]) for r in joined["odd_content"]}
        all_keys = {(r["source_index"], r["position"]) for r in joined["all_valid"]}
        if not odd_keys.issubset(all_keys):
            raise RuntimeError("odd_content join is not a subset of all_valid join")

        sequence_domain = [int(r["index"]) for r in seq_records]
        window_out = {
            "used_sequences": len(seq_records),
            "all_decoder_tokens": len(rows),
            "join_tokens": {mode: len(cohort) for mode, cohort in joined.items()},
            "overall_sequence_macro_ce_own": sum(float(r["own"]) for r in seq_records) / len(seq_records),
            "overall_sequence_macro_comparisons": {
                condition: {
                    "other_minus_own_sequence_mean": sum(
                        float(r[f"delta_{condition}_minus_own"]) for r in seq_records) / len(seq_records),
                    "archived_paired_bootstrap95": block["comparisons"][condition].get("paired_bootstrap95"),
                } for condition in CONDITIONS if condition in block["comparisons"]
            },
            "cohorts": {},
        }

        cohorts = {"all_decoder_targets": rows, **{f"c294_{mode}_join": c for mode, c in joined.items()}}
        for cohort_name, cohort_rows in cohorts.items():
            cohort_out = {"tokens": len(cohort_rows), "dimensions": {}}
            dimensions = {
                "surface": lambda r: r["surface_class"],
                "frequency": lambda r: r["frequency"],
                "position": lambda r: r["position_band"],
            }
            if cohort_name.startswith("c294_"):
                dimensions["probe_transition"] = lambda r: r["transition"]
                dimensions["mlp_correct"] = lambda r: "mlp_correct" if r["mlp_correct"] else "mlp_wrong"
                dimensions["linear_correct"] = lambda r: "linear_correct" if r["linear_correct"] else "linear_wrong"
                dimensions["surface_x_mlp_correct"] = lambda r: (
                    f"{r['surface_class']}/"
                    f"{'mlp_correct' if r['mlp_correct'] else 'mlp_wrong'}")
            for dimension, getter in dimensions.items():
                groups = defaultdict(list)
                for row in cohort_rows:
                    groups[getter(row)].append(row)
                group_out = {}
                for label, group_rows in sorted(groups.items()):
                    group_out[label] = summarize(
                        group_rows, value_keys, sequence_domain, samples,
                        seed + global_offset)
                if sum(g["tokens"] for g in group_out.values()) != len(cohort_rows):
                    raise RuntimeError(f"partition failed {cohort_name}/{dimension}")
                cohort_out["dimensions"][dimension] = group_out
            window_out["cohorts"][cohort_name] = cohort_out
            print(f"{window} {cohort_name:24s} n={len(cohort_rows):4d} reconciled", flush=True)
        output["windows"][window] = window_out
        output.setdefault("all_decoder_token_rows", []).extend(rows)
        output.setdefault("odd_content_join_token_rows", []).extend(joined["odd_content"])

    # Primary decision is computed only after all windows are reconciled.
    primary = []
    for window, _, _ in WINDOWS:
        group = output["windows"][window]["cohorts"]["c294_odd_content_join"][
            "dimensions"]["surface"].get("open_class_word")
        if group is None:
            primary.append(None)
        else:
            primary.append(group["ce_other_minus_own"])
    gains = [g["micro"] if g else None for g in primary]
    cis = [g["bootstrap95_micro"] if g else None for g in primary]
    positive_both = all(g is not None and g > 0 for g in gains)
    ci_nonzero = any(ci is not None and (ci[0] > 0 or ci[1] < 0) for ci in cis)
    near_zero = all(g is not None and abs(g) < .02 for g in gains)
    stable_positive = bool(positive_both and ci_nonzero)
    verdict = ("stable_positive_correct_source_advantage" if stable_positive
               else "descriptive_near_zero_both_windows" if near_zero
               else "inconclusive")
    output["primary_decision"] = {
        "cohort": "c294_odd_content_join/open_class_word",
        "metric": "ce_other_minus_own",
        "observed_micro": gains,
        "ci95": cis,
        "stable_positive_advantage": stable_positive,
        "descriptive_near_zero": near_zero,
        "verdict": verdict,
        "near_zero_definition": "absolute micro delta <0.02 nats in both windows; not an equivalence test",
    }

    path = Path(args.output)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(output, ensure_ascii=False, indent=2), encoding="utf-8")
    tmp.replace(path)
    print(f"wrote {path}")


if __name__ == "__main__":
    main()
