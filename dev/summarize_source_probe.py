#!/usr/bin/env python3
"""汇总 `dev/probe_crossmodal_source.py` 的逐行 own/other/zero CE，给出配对统计。

用法：
  python dev/summarize_source_probe.py probe.json [probe2.json ...] --output out.json

输出每个文件的 own/other/zero 均值、逐行 (other-own) 与 (zero-own) 的均值/中位数、
配对 bootstrap 95% CI、other 更差行数；可选 `--compare A.json B.json` 形式比较两个探针
（逐行对齐要求两文件行序一致）。

边界：只描述给定 ckpt / 样本 / mask 的源敏感性；bootstrap 以行为单位，行内 token 不独立；
不是检索、配对准确率或语义对齐证明。
"""
from __future__ import annotations

import argparse
import json
import random
import statistics
from pathlib import Path


def _rows(report: dict, key: str):
    out = []
    for row in report.get("records", []):
        value = row.get(key)
        if value is None:
            continue
        out.append(float(value))
    return out


def _bootstrap(values, draws=2000, seed=123):
    if not values:
        return None
    rng = random.Random(seed)
    n = len(values)
    means = sorted(sum(values[rng.randrange(n)] for _ in range(n)) / n
                   for _ in range(draws))
    return [means[int(0.025 * draws)], means[int(0.975 * draws) - 1]]


def summarize(path: str) -> dict:
    report = json.loads(Path(path).read_text(encoding="utf-8"))
    own = _rows(report, "own")
    other = _rows(report, "other")
    zero = _rows(report, "zero_attention")
    delta_other = _rows(report, "delta_other_minus_own")
    delta_zero = _rows(report, "delta_zeroattn_minus_own")
    return {
        "path": path,
        "ckpt": report.get("ckpt"),
        "cross_text_source_access": report.get("cross_text_source_access"),
        "query_residual_scale": report.get("query_residual_scale"),
        "query_mask": report.get("query_mask"),
        "source_kind": report.get("source_kind"),
        "skip": report.get("skip"),
        "n": len(delta_other),
        "own_mean": report.get("mean_own_ce"),
        "other_mean": report.get("mean_other_ce"),
        "zero_mean": report.get("mean_zero_attention_ce"),
        "delta_other_mean": statistics.fmean(delta_other) if delta_other else None,
        "delta_other_median": statistics.median(delta_other) if delta_other else None,
        "delta_other_ci95": _bootstrap(delta_other),
        "delta_other_worse": sum(1 for v in delta_other if v > 0),
        "delta_zero_mean": statistics.fmean(delta_zero) if delta_zero else None,
        "delta_zero_ci95": _bootstrap(delta_zero),
        "reader_z_absdiff": report.get("mean_reader_z_absdiff_other_vs_own"),
        "source_z_absdiff": report.get("mean_source_z_absdiff_other_vs_own"),
        "target_logit_delta": report.get("mean_target_logit_other_minus_own"),
        "boundary": "per-row paired bootstrap over the probe rows; token dependence ignored",
    }


def compare(a: dict, b: dict) -> dict:
    ra = _rows(json.loads(Path(a).read_text(encoding="utf-8")), "delta_other_minus_own")
    rb = _rows(json.loads(Path(b).read_text(encoding="utf-8")), "delta_other_minus_own")
    if len(ra) != len(rb):
        return {"valid": False, "reason": f"row count differs: {len(ra)} vs {len(rb)}"}
    diff = [y - x for x, y in zip(ra, rb)]
    return {
        "valid": True,
        "a": a,
        "b": b,
        "n": len(diff),
        "mean_diff": statistics.fmean(diff),
        "median_diff": statistics.median(diff),
        "ci95": _bootstrap(diff),
        "b_better": sum(1 for v in diff if v > 0),
    }


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("probes", nargs="*", help="probe JSON 文件")
    parser.add_argument("--compare", nargs=2, metavar=("A", "B"), default=None,
                        help="比较两个探针（逐行 B-A）")
    parser.add_argument("--output", required=True)
    args = parser.parse_args(argv)
    payload = {
        "schema": "source-probe-summary/v1",
        "summaries": [summarize(p) for p in args.probes],
        "compare": (compare(*args.compare) if args.compare else None),
        "boundary": "只描述给定 ckpt/样本/mask 的源敏感性；不是检索或语义证明。",
    }
    Path(args.output).write_text(json.dumps(payload, ensure_ascii=False, indent=2),
                                 encoding="utf-8")
    print(json.dumps({k: v for k, v in payload.items() if k != "summaries"},
                     ensure_ascii=False, indent=2))
    for item in payload["summaries"]:
        print(f"{Path(item['path']).name}: n={item['n']} own={item['own_mean']:.4f} "
              f"delta={item['delta_other_mean']:+.5f} "
              f"CI={item['delta_other_ci95']} worse={item['delta_other_worse']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
