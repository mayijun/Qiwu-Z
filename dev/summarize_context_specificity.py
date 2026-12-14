#!/usr/bin/env python
"""Summarize generic context-specificity JSON files into JSON/CSV/Markdown.

Usage:
  python dev/summarize_context_specificity.py OUT_DIR raw/a.json raw/b.json

All numbers are read from completed raw reports.  Missing/invalid arms remain
missing and paired counts are taken from each report's sample_id intersection.
"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path


METRICS = (
    "jePa_q_cosine_distance",
    "decoder_query_ce",
    "decoder_query_content_ce",
    "cross_reader_query_ce",
    "cross_reader_query_content_ce",
)
ARM_ORDER = ("clean", "masked", "train-all-mask", "identity-repeat",
             "within-row-permute", "unigram-replace", "matched-donor")
CONTEXT_ARMS = ("clean", "masked", "train-all-mask",
                "within-row-permute", "unigram-replace", "matched-donor")


def fmt(value, digits=6):
    if value is None:
        return "NA"
    if isinstance(value, int):
        return str(value)
    return f"{value:.{digits}g}"


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("output_dir")
    ap.add_argument("reports", nargs="+")
    args = ap.parse_args(argv)
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    windows = {}
    rows = []
    for path_text in args.reports:
        path = Path(path_text)
        report = json.loads(path.read_text())
        name = path.stem
        if not report.get("complete"):
            raise SystemExit(f"refusing to summarize incomplete report: {path}")
        windows[name] = report
        for mode, metrics in report.get("comparisons", {}).items():
            for metric in METRICS:
                pair = metrics.get(metric)
                if not pair:
                    continue
                rows.append({
                    "window": name, "mode": mode, "metric": metric,
                    "valid": pair.get("valid"), "n": pair.get("n"),
                    "delta_mean": pair.get("delta_mean"),
                    "delta_median": pair.get("delta_median"),
                    "ci_low": (pair.get("bootstrap_95_ci") or [None, None])[0],
                    "ci_high": (pair.get("bootstrap_95_ci") or [None, None])[1],
                    "worse": pair.get("worse_by_perturbation"),
                    "improved": pair.get("improved_by_perturbation"),
                    "unchanged": pair.get("unchanged"),
                    "excluded": ",".join(str(x) for x in pair.get("excluded_sample_ids", [])),
                })

    # Each distinct skip is one window; the supplementary masked report for
    # the same skip is not an independent replication.
    by_skip = {}
    for name, report in windows.items():
        by_skip.setdefault(report["protocol"]["skip_samples"], {})[name] = report

    consistency = []
    observed_modes = [m for m in ARM_ORDER
                      if any(m in report.get("comparisons", {})
                             for report in windows.values()) and m != "clean"]
    for mode in observed_modes:
        for metric in METRICS:
            observations = []
            for skip, candidates in sorted(by_skip.items()):
                for name, report in sorted(candidates.items()):
                    pair = report.get("comparisons", {}).get(mode, {}).get(metric)
                    if pair and pair.get("valid") and pair.get("delta_mean") is not None:
                        observations.append((f"{name}@skip{skip}", pair))
                        break
            if len(observations) < 2:
                continue
            signs = {1 if p["delta_mean"] > 0 else -1 if p["delta_mean"] < 0 else 0
                     for _, p in observations}
            stable = len(signs) == 1 and 0 not in signs and all(
                p.get("bootstrap_95_ci")
                and p["bootstrap_95_ci"][0] * p["bootstrap_95_ci"][1] > 0
                for _, p in observations)
            consistency.append({
                "mode": mode, "metric": metric, "n_windows": len(observations),
                "same_direction": len(signs) == 1 and 0 not in signs,
                "both_intervals_exclude_zero": stable,
                "classification": "stable_descriptive" if stable else (
                    "same_direction_uncertain" if len(signs) == 1 and 0 not in signs
                    else "direction_inconsistent_or_null"),
                "windows": [{"window": name, "delta_mean": p["delta_mean"],
                             "ci": p["bootstrap_95_ci"]}
                            for name, p in observations],
            })

    payload = {"schema": "context-specificity-summary/v1", "windows": windows,
               "rows": rows, "cross_window": consistency}
    (out_dir / "summary.json").write_text(
        json.dumps(payload, ensure_ascii=False, indent=2) + "\n")
    fields = ["window", "mode", "metric", "valid", "n", "delta_mean",
              "delta_median", "ci_low", "ci_high", "worse", "improved",
              "unchanged", "excluded"]
    with (out_dir / "summary.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)

    lines = [
        "# 上下文特异性结果汇总（由原始 JSON 确定性生成）",
        "",
        "正的 Δ = 干预减 clean，表示损失增加；区间为样本级 2000 次描述性 bootstrap。",
        "`*_content_ce` 为 Q_all 内的内容 token 子集，空子集逐样本排除。",
        "",
        "| 窗口 | 干预 | 指标 | n | Δ均值 | 95% CI | 变差/改善/不变 |",
        "|---|---|---|---:|---:|---:|---:|",
    ]
    for r in rows:
        if r["metric"] == "reader_q_mse_minus_clean":
            continue
        ci = f"[{fmt(r['ci_low'])}, {fmt(r['ci_high'])}]"
        counts = f"{r['worse']}/{r['improved']}/{r['unchanged']}"
        lines.append(
            f"| {r['window']} | {r['mode']} | {r['metric']} | {r['n']} | "
            f"{fmt(r['delta_mean'])} | {ci} | {counts} |")

    lines.extend(["", "## 各臂样本均值（非配对差）", "",
                  "按有效臂等权平均每条样本的序列均值；与 token 加权值不同。", "",
                  "| 窗口 | 指标 | clean | masked | train-all-mask | permute | unigram | donor |",
                  "|---|---|---:|---:|---:|---:|---:|---:|"])
    for name, report in windows.items():
        if "clean" not in report["records"][0]["arms"]:
            continue
        for metric in METRICS:
            values = {}
            for mode in CONTEXT_ARMS:
                vals = [r["arms"][mode][metric] for r in report["records"]
                        if r["arms"].get(mode, {}).get("valid")
                        and r["arms"][mode].get(metric) is not None]
                values[mode] = sum(vals) / len(vals) if vals else None
            lines.append(
                f"| {name} | {metric} | {fmt(values['clean'])} | "
                f"{fmt(values['masked'])} | {fmt(values['train-all-mask'])} | "
                f"{fmt(values['within-row-permute'])} | "
                f"{fmt(values['unigram-replace'])} | {fmt(values['matched-donor'])} |")

    lines.extend(["", "## 重复编码噪声", ""])
    for name, report in windows.items():
        identity = report.get("identity_repeat", {})
        if not identity:
            continue
        for metric in METRICS:
            pair = identity.get(metric, {})
            lines.append(
                f"- {name} `{metric}`: Δ={fmt(pair.get('delta_mean'))}, "
                f"CI={pair.get('bootstrap_95_ci')}, n={pair.get('n')}")

    lines.extend(["", "## 跨两个 skip 窗口的方向一致性", "",
                  "`stable_descriptive` 仅表示两窗同向且各自 95% 描述性区间不跨 0，不是独立训练复现或总体显著性。", "",
                  "| 干预 | 指标 | 分类 | 各窗 Δ |", "|---|---|---|---|"])
    for item in consistency:
        values = "; ".join(
            f"{x['window']}:{fmt(x['delta_mean'])}" for x in item["windows"])
        lines.append(f"| {item['mode']} | {item['metric']} | "
                     f"{item['classification']} | {values} |")

    lines.extend(["", "## 可用性与长度检查", ""])
    for name, report in windows.items():
        for mode in ("train-all-mask", "within-row-permute",
                     "unigram-replace", "matched-donor"):
            unavailable = []
            n_valid = 0
            if not any(mode in record["arms"] for record in report["records"]):
                continue  # arm was not requested in this supplementary report
            for record in report["records"]:
                arm = record["arms"].get(mode, {})
                if arm.get("valid"):
                    n_valid += 1
                else:
                    unavailable.append(record["sample_id"])
            lines.append(
                f"- {name} `{mode}` unavailable={unavailable or 'none'}; "
                f"valid={n_valid}/{len(report['records'])}")
    (out_dir / "summary.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
