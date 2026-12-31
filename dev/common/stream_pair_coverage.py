"""Generic read-only stream pair coverage audit.

Replays a deterministic streaming parquet order (shuffle seed/buffer + skip),
collects a window of image paths, and checks which rows lack entries in a pair
table. Predicts optimizer steps whose last microbatch row is unpaired and
optionally compares with observed ``active_rows`` scalar events.
No data/model changes; parameterized parquet/pairs/stream/events.
"""
from __future__ import annotations

import csv
import json
from collections import Counter
from pathlib import Path

SCHEMA = "stream-pair-coverage/v1"


def load_pairs(path):
    pairs = {}
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        r = json.loads(line)
        p = r.get("image_path")
        if p is None:
            p = r.get("image")
        if p is None:
            p = r.get("path")
        if p is not None:
            pairs[str(p)] = r
    return pairs


def analyze_stream_paths(paths, pairs, microbatch_size=4, base_step=0,
                         observed_zero_steps=None):
    mb = int(microbatch_size)
    if mb <= 0:
        raise ValueError("microbatch_size must be > 0")
    paths = [str(p) for p in paths]
    unpaired = [p for p in paths if p not in pairs]
    zero_steps = []
    n_steps = len(paths) // mb
    for i in range(n_steps):
        last = paths[mb * i + mb - 1]
        if last not in pairs:
            zero_steps.append(int(base_step) + i)
    observed = None
    matches = None
    if observed_zero_steps is not None:
        observed = sorted(int(s) for s in observed_zero_steps)
        matches = observed == zero_steps
    return {
        "n_window": len(paths),
        "n_unpaired_in_window": len(unpaired),
        "unpaired_fraction_in_window": (len(unpaired) / len(paths)
                                        if paths else 0.0),
        "predicted_zero_active_rows_steps": zero_steps,
        "observed_zero_active_rows_steps": observed,
        "observed_matches_predicted": matches,
        "unpaired_examples": unpaired[:5],
    }


def collect_stream_paths(parquet, seed=42, shuffle_buffer=10000, skip=0,
                         window=400):
    from datasets import Image, load_dataset
    if int(window) <= 0:
        raise ValueError("window must be > 0")
    if int(skip) < 0:
        raise ValueError("skip must be >= 0")
    ds = load_dataset("parquet", data_files=parquet, split="train",
                      streaming=True)
    ds = ds.cast_column("image", Image(decode=False))
    if int(shuffle_buffer) > 0:
        ds = ds.shuffle(seed=int(seed), buffer_size=int(shuffle_buffer))
    paths = []
    for i, ex in enumerate(ds, 1):
        if i <= int(skip):
            continue
        img = ex.get("image") or {}
        paths.append(str(img.get("path", "")))
        if len(paths) >= int(window):
            break
    return paths


def load_observed_zero_steps(events_csv, active_tag):
    tags = {}
    with open(events_csv, encoding="utf-8") as f:
        for row in csv.DictReader(f):
            tag = str(row.get("tag", ""))
            if active_tag and (tag.endswith("/train/" + active_tag)
                               or tag == active_tag):
                try:
                    tags[int(float(row["step"]))] = float(row["value"])
                except Exception:
                    continue
    return sorted(s for s, v in tags.items() if v == 0.0)


def synthetic_test():
    pairs = {"a": {}, "b": {}, "c": {}}
    paths = ["a", "b", "c", "missing", "a", "b", "c", "missing"]
    res = analyze_stream_paths(paths, pairs, microbatch_size=2, base_step=10,
                               observed_zero_steps=[11, 13])
    assert res["n_unpaired_in_window"] == 2
    assert res["predicted_zero_active_rows_steps"] == [11, 13]
    assert res["observed_matches_predicted"] is True
    out = {"ok": True, "schema": SCHEMA, "predicted": res[
        "predicted_zero_active_rows_steps"]}
    print(json.dumps(out, ensure_ascii=False))
    return out


def run_cli(args):
    if isinstance(args, dict):
        from types import SimpleNamespace
        args = SimpleNamespace(**args)
    if getattr(args, "self_test", False):
        return 0 if synthetic_test().get("ok") else 1
    if not all((getattr(args, "parquet", ""), getattr(args, "pairs", ""),
                getattr(args, "out", ""))):
        raise SystemExit(
            "stream_pair_coverage needs --parquet --pairs --out")
    pairs = load_pairs(args.pairs)
    paths = collect_stream_paths(
        args.parquet, seed=int(getattr(args, "seed", 42)),
        shuffle_buffer=int(getattr(args, "shuffle_buffer", 10000)),
        skip=int(getattr(args, "skip", 0)),
        window=int(getattr(args, "window", 400)))
    observed = None
    ev = getattr(args, "events_csv", "") or ""
    if ev:
        observed = load_observed_zero_steps(
            ev, str(getattr(args, "active_tag", "style_meta_invariance_active_rows")))
    res = analyze_stream_paths(
        paths, pairs, microbatch_size=int(getattr(args, "microbatch_size", 4)),
        base_step=int(getattr(args, "base_step", 0)),
        observed_zero_steps=observed)
    out = {
        "schema": SCHEMA,
        "parquet": str(args.parquet),
        "pairs": str(args.pairs),
        "n_pair_table_rows": len(pairs),
        "stream": {
            "seed": int(getattr(args, "seed", 42)),
            "shuffle_buffer": int(getattr(args, "shuffle_buffer", 10000)),
            "skip": int(getattr(args, "skip", 0)),
            "window": int(getattr(args, "window", 400)),
            "microbatch_size": int(getattr(args, "microbatch_size", 4)),
            "base_step": int(getattr(args, "base_step", 0)),
        },
        **res,
        "boundary": (
            "read-only stream pair coverage audit; predicts zero active_rows "
            "steps when the last microbatch row lacks a pair-table entry; "
            "does not modify data/manifest/model; descriptive only"),
    }
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(out, ensure_ascii=False, indent=2) + "\n",
                              encoding="utf-8")
    print(json.dumps({
        "n_window": res["n_window"],
        "n_unpaired_in_window": res["n_unpaired_in_window"],
        "unpaired_fraction_in_window": res["unpaired_fraction_in_window"],
        "predicted_zero_steps": res["predicted_zero_active_rows_steps"][:10],
        "observed_matches_predicted": res["observed_matches_predicted"],
    }, ensure_ascii=False))
    return 0
