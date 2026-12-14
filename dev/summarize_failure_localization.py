#!/usr/bin/env python3
"""Deterministically summarize C285 token/reader/Adam evidence.

No model values are recomputed or imputed.  The output only flattens saved
records and adds explicit ratios/shares; per-sequence and per-parameter raw
evidence remains in the input JSON files.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--experiment", required=True)
    args = p.parse_args(argv)
    exp = Path(args.experiment)
    raw = exp / "raw/probe"
    token = json.loads((raw / "text_token_identity.json").read_text())
    reader = json.loads((raw / "reader_summary.json").read_text())
    adam = json.loads((raw / "adam_update_attribution.json").read_text())
    source_index = []
    for path in sorted(raw.glob("*.json")):
        source_index.append({"file": path.name, "bytes": path.stat().st_size,
                             "sha256": sha256(path), "kind": "probe_json"})
    out = {"schema": "c285-failure-localization-summary/v1",
           "source_probe_dir": "raw/probe", "source_index": source_index,
           "inputs": {}, "token_identity": {}, "reader": reader, "adam": {}}
    for name in ("text_token_identity.json", "reader_source_message.json",
                 "reader_summary.json", "reader_messages.tensordata",
                 "adam_update_attribution.json", "adam_state_format_audit.json",
                 "c260_matched_reference.json"):
        path = raw / name
        if path.exists():
            out["inputs"][name] = {"sha256": sha256(path), "bytes": path.stat().st_size}

    for split in ("train_fit", "validation", "eval_skip_0", "eval_skip_128"):
        src = token["splits"][split]["modes"]
        dst = {}
        for mode, data in src.items():
            dst[mode] = {
                "n_classes": data["n_classes"],
                "eligible_targets": data["targets"]["eligible_positions"],
                "coverage": data["targets"]["coverage"],
                "baselines": {
                    name: {"top1": metric["top1"],
                           "top1_all_positions": metric["top1_all_positions_if_ineligible_wrong"]}
                    for name, metric in data["baselines"].items()},
                "layers": {
                    layer: {
                        "lambda": values["lambda"],
                        "top1": values["ridge"]["top1"],
                        "top1_all_positions": values["ridge"]["top1_all_positions_if_ineligible_wrong"],
                        "null_top1": values["label_shuffled_null_same_lambda"]["top1"],
                        "correct": values["ridge"]["correct"],
                        "eligible_targets": values["ridge"]["eligible_targets"],
                    } for layer, values in data["layers"].items()},
            }
        out["token_identity"][split] = dst

    for window, data in adam["windows"].items():
        w = {"preclip_norm": data["preclip_norm"],
             "global_clip_coef": data["global_clip_coef"],
             "fresh_state_pids": data["fresh_state_pids"],
             "scenarios": {}}
        for scenario, values in data["scenarios"].items():
            mods = values["by_module"]
            total_delta_sq = sum(v["delta_sq"] for v in mods.values())
            enc_keys = ("shared", "image", "text")
            encoder_delta_sq = sum(mods[k]["delta_sq"] for k in enc_keys if k in mods)
            encoder_pre_sq = sum(mods[k]["pre_sq"] for k in enc_keys if k in mods)
            module_rows = {}
            for group, v in mods.items():
                module_rows[group] = {
                    "preclip_norm": v["pre_norm"], "postclip_grad_norm": v["post_norm"],
                    "delta_norm": v["delta_norm"],
                    "delta_square_share": v["delta_sq"] / total_delta_sq,
                    "delta_rms": (v["delta_sq"] / v["n"]) ** 0.5,
                    "cos_delta_neg_grad": v["cos_delta_neg_g"],
                    "weight_decay_share_of_delta_norm": v["decay_share_of_delta_norm"],
                    "mt_grad_cosine": v["cos_mt_g"],
                }
            for group in ("text_decoder.head", "frozen_bank_head", "encoder_total"):
                if group == "encoder_total":
                    sq = encoder_delta_sq
                    pre_sq = encoder_pre_sq
                else:
                    sq = sum(v["delta_sq"] for n, v in values["parameters"].items()
                             if n.startswith(group + "."))
                    pre_sq = sum(v["pre_sq"] for n, v in values["parameters"].items()
                                 if n.startswith(group + "."))
                module_rows[group] = {
                    "delta_norm": sq ** 0.5,
                    "delta_square_share": sq / total_delta_sq,
                    "preclip_norm": pre_sq ** 0.5,
                }
            w["scenarios"][scenario] = {
                "total_delta_norm": total_delta_sq ** 0.5,
                "encoder_delta_square_share": encoder_delta_sq / total_delta_sq,
                "modules": module_rows,
                "optimizer_groups": values["by_optimizer_group"],
            }
        out["adam"][window] = w
    (exp / "summary.generated.json").write_text(
        json.dumps(out, indent=2, allow_nan=False) + "\n")
    print(json.dumps({"experiment": str(exp), "token_splits": list(out["token_identity"]),
                      "reader_windows": list(out["reader"]["windows"]),
                      "adam_windows": list(out["adam"]),
                      "inputs": len(out["inputs"])}, indent=2))


if __name__ == "__main__":
    main()
