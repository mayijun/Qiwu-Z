#!/usr/bin/env python3
"""Summarize instance-subspace gradient JSON without recomputing model evidence.

All reported values are derived from saved probe records.  The optional
accumulated input must contain the final, unclipped g=4 gradients; an earlier
writer version aliased and in-place clipped those tensors and must not be used
for pre-clip attribution.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import itertools
import json
import math
import statistics
from collections import defaultdict
from pathlib import Path

import torch

BANDS = ("top32", "mid96", "high128")
DERIVED_GROUPS = {"encoder_total", "other_total"}


def sha256_file(path: str | Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def unique_windows(data: dict) -> dict:
    windows = {}
    for window in data["windows"]:
        name = window["name"]
        if name in windows and windows[name] != window:
            raise ValueError(f"conflicting duplicate window record: {name}")
        # The first remote writer appended the same completed object twice.
        windows.setdefault(name, window)
    return windows


def cosine(left: torch.Tensor, right: torch.Tensor) -> float:
    left = left.float().reshape(-1)
    right = right.float().reshape(-1)
    denom = left.norm() * right.norm()
    if float(denom) == 0.0:
        return 0.0
    return float(torch.dot(left, right) / denom)


def direction_summary(vectors: list[torch.Tensor]) -> dict:
    if not vectors:
        return {"n": 0, "pairwise_cosine_mean": None,
                "mean_direction_norm_ratio": None}
    pairs = [cosine(a, b) for a, b in itertools.combinations(vectors, 2)]
    mean_vector = torch.stack([v.float() for v in vectors]).mean(0)
    mean_norm = statistics.fmean(float(v.float().norm()) for v in vectors)
    return {
        "n": len(vectors),
        "pairwise_cosine_mean": statistics.fmean(pairs) if pairs else None,
        # ||mean(g_i)|| / mean_i ||g_i||; 1 means equal aligned vectors,
        # smaller values indicate cancellation.  It is not an independence
        # statistic and can be low for isotropic noise as well as opposition.
        "mean_direction_norm_ratio": (
            float(mean_vector.norm()) / mean_norm if mean_norm > 0 else None),
    }


def history_summary(history: dict, last_n: int = 50) -> dict:
    tags = history["tags"]
    steps = sorted({point["step"] for values in tags.values() for point in values})
    selected = set(steps[-last_n:])
    out = {"last_n_steps": len(selected), "step_min": min(selected),
           "step_max": max(selected), "tags": {}}
    for tag, points in tags.items():
        values = [p["value"] for p in points if p["step"] in selected]
        if values:
            out["tags"][tag] = {
                "n": len(values), "min": min(values),
                "median": statistics.median(values), "max": max(values)}
    clip = [p["value"] for p in tags.get("train/grad_clip_coef", [])
            if p["step"] in selected]
    out["clipped_count"] = sum(value < 1.0 for value in clip)
    out["clip_coef_available_n"] = len(clip)
    return out


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", required=True, help="per-sample gradient JSON")
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--accumulated-input", default=None,
                        help="final total-only JSON with clone-protected pre-clip accumulators")
    parser.add_argument("--coefficients", default=None,
                        help="optional total_head_coefficients.pt for direction statistics")
    parser.add_argument("--history", default=None,
                        help="optional exported TensorBoard gradient-history JSON")
    args = parser.parse_args(argv)

    input_path = Path(args.input)
    data = json.loads(input_path.read_text())
    windows = unique_windows(data)
    accumulated_windows = {}
    input_hashes = {input_path.name: sha256_file(input_path)}
    if args.accumulated_input:
        accumulated_path = Path(args.accumulated_input)
        accumulated_data = json.loads(accumulated_path.read_text())
        accumulated_windows = unique_windows(accumulated_data)
        input_hashes[accumulated_path.name] = sha256_file(accumulated_path)
        if set(accumulated_windows) != set(windows):
            raise ValueError("accumulated input window names do not match --input")
        for name, window in windows.items():
            acc = accumulated_windows[name]
            left = [(s["stream_index"], s.get("within_window")) for s in window["samples"]]
            right = [(s["stream_index"], s.get("within_window")) for s in acc["samples"]]
            if left != right:
                raise ValueError(f"accumulated input sample mismatch: {name}")
            if "accumulated_parameter_gradient_frobenius_preclip" not in acc:
                raise ValueError(f"missing protected pre-clip accumulators: {name}")

    coefficients = None
    if args.coefficients:
        coefficient_path = Path(args.coefficients)
        coefficients = torch.load(coefficient_path, map_location="cpu", weights_only=False)
        input_hashes[coefficient_path.name] = sha256_file(coefficient_path)

    history = None
    if args.history:
        history_path = Path(args.history)
        history = history_summary(json.loads(history_path.read_text()))
        input_hashes[history_path.name] = sha256_file(history_path)

    outdir = Path(args.output_dir)
    outdir.mkdir(parents=True, exist_ok=True)
    total_rows, loss_rows, sample_rows, group_rows, direction_rows = [], [], [], [], []
    summary = {
        "schema": "instance-subspace-gradient-summary/v2",
        "source_probe_dir": "raw/probe",
        "source_sha256": sha256_file(input_path),
        "input_sha256": input_hashes,
        "source_index": [
            {"kind": "instance_gradient", "file": input_path.name,
             "sha256": sha256_file(input_path)},
            *([{"kind": "accumulated_gradient",
                "file": accumulated_path.name,
                "sha256": sha256_file(accumulated_path)}]
              if args.accumulated_input else []),
            *([{"kind": "head_coefficients", "file": coefficient_path.name,
                "sha256": sha256_file(coefficient_path)}]
              if args.coefficients else []),
            *([{"kind": "gradient_history", "file": history_path.name,
                "sha256": sha256_file(history_path)}]
              if args.history else []),
        ],
        "checkpoint": data.get("checkpoint"),
        "eval_pt": data.get("eval_pt"),
        "drift": data.get("drift_c66_to_p0h"),
        "history_last50": history,
        "windows": {},
        "direction_boundary": (
            "Cosine and cancellation describe only these eight eval gradients "
            "in fixed ridge-derived coordinates; they do not identify causal "
            "semantic axes, mutual information, Adam updates or retrieval gain."),
    }

    for name, window in windows.items():
        samples = window["samples"]
        acc = accumulated_windows.get(name)
        acc_groups = (acc or {}).get(
            "accumulated_parameter_gradient_frobenius_preclip", {})
        acc_bands = (acc or {}).get("window_mean_head_bands_preclip", {})
        clip_coef = (acc or window)["clip_coef"]
        wsum = {
            "n": len(samples),
            "stream_indices": [s["stream_index"] for s in samples],
            "preclip_norm": (acc or window)["preclip_norm"],
            "clip_coef": clip_coef,
            "clipped_norm": (acc or window).get("clipped_norm"),
            "modalities": {},
            "accumulated_parameter_gradient_frobenius_preclip": acc_groups or None,
            "window_mean_head_bands_preclip": acc_bands or None,
        }
        for modality in ("image", "text"):
            means = {}
            for band in BANDS + ("all",):
                vals = [s["total_head_bands"][modality][band]["sq"] for s in samples]
                means[band] = statistics.fmean(vals)
            total = sum(means[b] for b in BANDS)
            acc_mod = acc_bands.get(modality, {})
            wsum["modalities"][modality] = {
                # Mean of per-sample squared projected gradients, NOT the
                # squared norm of the g=4 mean gradient.
                "mean_sample_sq": means,
                "energy_shares": {b: means[b] / total for b in BANDS},
                "mean_sample_frobenius": statistics.fmean(
                    s["total_head_bands"][modality]["frobenius"] for s in samples),
                "accumulated_mean_gradient": acc_mod or None,
            }
            for band in BANDS:
                total_rows.append({
                    "window": name, "modality": modality, "band": band,
                    "mean_sample_sq": means[band],
                    "sample_energy_share": means[band] / total,
                    "accumulated_sq_preclip": acc_mod.get(band, {}).get("sq"),
                    "accumulated_frobenius_preclip": acc_mod.get("frobenius"),
                })

        loss_agg = defaultdict(lambda: defaultdict(float))
        for sample in samples:
            for entry in sample["losses"]:
                for modality in ("image", "text"):
                    head = entry["head"].get(modality)
                    if not head:
                        continue
                    for band in BANDS + ("all",):
                        loss_agg[(entry["loss"], modality)][band] += (
                            head[band]["sq"] / len(samples))
        for (loss, modality), values in sorted(loss_agg.items()):
            if values["all"] <= 1e-14:
                continue
            loss_rows.append({"window": name, "loss": loss,
                              "modality": modality, **values})

        for sample in samples:
            sample_rows.append({
                "window": name, "stream_index": sample["stream_index"],
                "text_valid_tokens": sample["text_valid_tokens"],
                "total_loss": sample["total"],
                "weighted_sum_gap": sample["weighted_sum_gap"],
                **{f"grad_{group}": norm for group, norm in
                   sample.get("parameter_gradient_frobenius", {}).items()},
            })

        if acc_groups:
            primitive = {k: v for k, v in acc_groups.items()
                          if k not in DERIVED_GROUPS}
            total_sq = sum(v * v for v in primitive.values())
            if not math.isclose(total_sq, wsum["preclip_norm"] ** 2,
                                rel_tol=2e-5, abs_tol=1e-8):
                raise ValueError(
                    f"group norm/total norm mismatch for {name}: "
                    f"{math.sqrt(total_sq)} vs {wsum['preclip_norm']}")
            wsum["all_trainable_gradient_sq_preclip"] = total_sq
            for group, norm in sorted(acc_groups.items()):
                group_rows.append({
                    "window": name, "group": group, "frobenius_preclip": norm,
                    "square_share_of_all_trainable": (
                        norm * norm / total_sq if group not in DERIVED_GROUPS else None),
                    "norm_after_global_clip_approx": norm * clip_coef,
                    "derived_total": group in DERIVED_GROUPS,
                })
            wsum["key_square_shares"] = {
                group: acc_groups[group] ** 2 / total_sq
                for group in ("frozen_bank_head", "text_decoder", "encoder_total")
                if group in acc_groups}
            wsum["key_norms_after_clip_approx"] = {
                group: acc_groups[group] * clip_coef
                for group in ("frozen_bank_head", "text_decoder", "encoder_total")
                if group in acc_groups}

        controls = []
        if samples and samples[0].get("numerical_controls"):
            for param, values in samples[0]["numerical_controls"].items():
                controls.append({"param": param, **values})
        wsum["numerical_controls_first_sample"] = controls
        wsum["parameter_gradient_frobenius_available"] = any(
            s.get("parameter_gradient_frobenius") for s in samples)
        adam_items = window.get("adamw_counterfactual") or {}
        wsum["adam_any_parameter_available"] = any(
            v.get("available") for v in adam_items.values())
        wsum["adam_effective_head_W_available"] = (
            adam_items.get("image_online.head.weight", {}).get("available", False)
            and adam_items.get("text_online.head.u", {}).get("available", False)
            and adam_items.get("text_online.head.v", {}).get("available", False))
        wsum["adam_boundary"] = window.get("optimizer_boundary")
        summary["windows"][name] = wsum

    if coefficients:
        records = coefficients["records"]
        summary["direction_consistency"] = {"within_window": {}, "cross_window": {}}
        names = list(windows)
        for name in names:
            summary["direction_consistency"]["within_window"][name] = {}
            for modality in ("image", "text"):
                summary["direction_consistency"]["within_window"][name][modality] = {}
                for band, (start, end) in {
                        "top32": (0, 32), "mid96": (32, 128),
                        "high128": (128, 256)}.items():
                    vectors = [r["U_t_G"][start:end].reshape(-1) for r in records
                               if r["window"] == name and r["modality"] == modality]
                    stats = direction_summary(vectors)
                    summary["direction_consistency"]["within_window"][name][modality][band] = stats
                    direction_rows.append({"comparison": "within_window",
                                           "window_a": name, "window_b": "",
                                           "modality": modality, "band": band, **stats})
        if len(names) == 2:
            left_name, right_name = names
            summary["direction_consistency"]["cross_window"] = {}
            for modality in ("image", "text"):
                summary["direction_consistency"]["cross_window"][modality] = {}
                for band, (start, end) in {
                        "top32": (0, 32), "mid96": (32, 128),
                        "high128": (128, 256)}.items():
                    left = [r["U_t_G"][start:end].reshape(-1) for r in records
                            if r["window"] == left_name and r["modality"] == modality]
                    right = [r["U_t_G"][start:end].reshape(-1) for r in records
                             if r["window"] == right_name and r["modality"] == modality]
                    pair_cos = [cosine(a, b) for a in left for b in right]
                    mean_cos = cosine(torch.stack(left).mean(0), torch.stack(right).mean(0))
                    stats = {"n_left": len(left), "n_right": len(right),
                             "all_pairwise_cosine_mean": statistics.fmean(pair_cos),
                             "window_mean_cosine": mean_cos}
                    summary["direction_consistency"]["cross_window"][modality][band] = stats
                    direction_rows.append({
                        "comparison": "cross_window", "window_a": left_name,
                        "window_b": right_name, "modality": modality,
                        "band": band, "n": None,
                        "pairwise_cosine_mean": stats["all_pairwise_cosine_mean"],
                        "mean_direction_norm_ratio": None,
                        "window_mean_cosine": mean_cos})

    def write_csv(path, rows):
        if not rows:
            path.write_text("")
            return
        keys = []
        for row in rows:
            for key in row:
                if key not in keys:
                    keys.append(key)
        with path.open("w", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=keys)
            writer.writeheader()
            writer.writerows(rows)

    write_csv(outdir / "total_head_bands.csv", total_rows)
    write_csv(outdir / "loss_head_bands.csv", loss_rows)
    write_csv(outdir / "samples.csv", sample_rows)
    write_csv(outdir / "accumulated_parameter_groups.csv", group_rows)
    write_csv(outdir / "head_direction_consistency.csv", direction_rows)
    (outdir / "summary.generated.json").write_text(
        json.dumps(summary, indent=2, allow_nan=False) + "\n")
    print(json.dumps({
        "windows": list(windows), "samples": len(sample_rows),
        "total_rows": len(total_rows), "loss_rows": len(loss_rows),
        "group_rows": len(group_rows), "direction_rows": len(direction_rows),
        "accumulated_merged": bool(accumulated_windows),
        "history_merged": history is not None,
    }))


if __name__ == "__main__":
    main()
