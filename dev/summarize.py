#!/usr/bin/env python
"""只读报告汇总族：把已完成的分析产物汇总成 Markdown / CSV / JSON 表。

五个子命令只读既有报告，不重新计算模型证据，也不填补缺失实验：

  health   LOG... [--format markdown|csv] [--labels a,b] [--output FILE]
           训练日志「健康断言」块 → 跨 run 对比表（原 summarize_health.py）
  context  OUT_DIR RAW.json...            上下文特异性报告 → summary.{json,csv,md}
                                           （原 summarize_context_specificity.py）
  teacher  RAW.json... [--csv FILE]       teacher-ridge/RBF 探针报告 → 行表
                                           （原 summarize_teacher_ridge.py）
  subspace --input JSON --output-dir DIR  instance-subspace 梯度报告 → 多张 CSV
           [--accumulated-input ...] [--coefficients ...] [--history ...]
                                           （原 summarize_instance_subspace_gradient.py）
  source   PROBE.json... --output FILE [--compare A B]
                                          源敏感性探针报告 → 配对统计
                                           （原 summarize_source_probe.py）

用法::

  .venv/bin/python dev/summarize.py health logs/*.log --format csv --output health.csv
  .venv/bin/python dev/summarize.py context out/ raw/a.json raw/b.json
  .venv/bin/python dev/summarize.py teacher raw.json --csv teacher.csv
  .venv/bin/python dev/summarize.py subspace --input g.json --output-dir out/
  .venv/bin/python dev/summarize.py source probe.json --output summary.json
"""
from __future__ import annotations

import sys


# ---- summarize_health :: 训练日志健康断言汇总 ----
# 汇总一个或多个训练日志里的「健康断言」块，输出跨 run 对比表。
#
# 解析口径与 ``evaluation.health.assert_health`` 打印的格式严格对齐：
#
#     === 训练健康断言 ===
#       PASS  readout_cos_img  = 0.1234  阈值 < 0.95  — ...
#       FAIL  align_std        = 0.0123  阈值 > 0.05  — ...
#     ==> 检测到塌缩 / 退化，训练失败（exit 1）
#
# 负向测试（``expect_collapse``）的判定语义已在打印时反转，故这里直接信任 PASS/FAIL 标记。
# 某个日志没有断言块（训练崩在门控之前）时，该行记为 NO_ASSERT，方便定位崩溃配置。
#
# 用法：
#     python dev/summarize_health.py run1.log run2.log ...
#     python dev/summarize_health.py --format csv --output summary.csv logs/*.log
#     python dev/summarize_health.py --labels baseline,fixD_off logs/*.log

import re

# 打印格式由 evaluation.health.assert_health 决定，这里只匹配它已固定的三行文法。
_LINE_RE=re.compile('^\\s*(?P<mark>PASS|FAIL)\\s+(?P<key>\\S+?)\\s*=\\s*(?P<val>[-+0-9.eE]+)\\s*阈值\\s*(?P<op>[<>])\\s*(?P<bound>[0-9.]+)')
_TITLE_RE=re.compile('^===\\s+.*断言.*\\s+===$')
_VERDICT_RE=re.compile('^==>\\s*(?P<msg>.+?)\\s*$')


def _parse_log(path:Path)->dict:
	metrics:dict={};A='';B=False
	try:text=path.read_text(encoding='utf-8',errors='replace')
	except OSError as D:return{'__error__':str(D),'__verdict__':'','__metrics__':metrics}
	for C in text.splitlines():
		if _TITLE_RE.match(C):B=True;metrics={};A='';continue
		if B:
			m=_LINE_RE.match(C)
			if m:metrics[m.group('key')]=m.group('mark'),m.group('val');continue
			v=_VERDICT_RE.match(C)
			if v:A=v.group('msg');B=False
	return{'__metrics__':metrics,'__verdict__':A}
def _label(path:Path,labels:list[str],idx:int)->str:
	if idx<len(labels)and labels[idx]:return labels[idx]
	return path.stem
def _result_of(metrics:dict)->str:
	if not metrics:return'NO_ASSERT'
	A=[k for(k,(A,B))in metrics.items()if A=='FAIL'];return'FAIL('+','.join(A)+')'if A else'PASS'
def build_table(logs:list[Path],labels:list[str])->tuple[list[str],list[dict]]:
	rows=[];all_keys:list[str]=[];A=set()
	for(i,p)in enumerate(logs):
		B=_parse_log(p);label=_label(p,labels,i);metrics=B['__metrics__'];row={'__label__':label,'__result__':_result_of(metrics),'__verdict__':B.get('__verdict__',''),'__path__':str(p)}
		for k in metrics:
			if k not in A:A.add(k);all_keys.append(k)
		for(k,(C,D))in metrics.items():row[k]=C,D
		rows.append(row)
	return all_keys,rows
def _fmt_cell(row:dict,key:str)->str:
	v=row.get(key)
	if v is None:return'—'
	A,B=v;return f"{B} ({A})"
def render_markdown(all_keys:list[str],rows:list[dict])->str:
	C=['run']+all_keys+['result'];B=[];B.append('| '+' | '.join(C)+' |');B.append('|'+'|'.join(['---']*len(C))+'|')
	for A in rows:D=[A['__label__']]+[_fmt_cell(A,k)for k in all_keys]+[A['__result__']];B.append('| '+' | '.join(D)+' |')
	E=sum(1 for A in rows if A['__result__']=='PASS');F=sum(1 for A in rows if A['__result__'].startswith('FAIL'));G=sum(1 for A in rows if A['__result__']=='NO_ASSERT');B.append('');B.append(f"汇总：{len(rows)} 个 run — PASS {E} / FAIL {F} / NO_ASSERT {G}")
	for A in rows:
		if A['__result__']!='PASS':B.append(f"  - {A["__label__"]}: {A["__result__"]}  ({A["__path__"]})")
	return'\n'.join(B)
def render_csv(all_keys:list[str],rows:list[dict])->str:
	import csv,io;B=io.StringIO();w=csv.writer(B);w.writerow(['run']+all_keys+['result'])
	for A in rows:w.writerow([A['__label__']]+[_fmt_cell(A,k)for k in all_keys]+[A['__result__']])
	return B.getvalue()
def _health_main(argv=None):
	A=argparse.ArgumentParser(description=__doc__);A.add_argument('logs',nargs='+',help='训练日志文件（含健康断言块）');A.add_argument('--format',choices=['markdown','csv'],default='markdown');A.add_argument('--labels',default='',help='逗号分隔的 run 名，按顺序覆盖文件名标签');A.add_argument('--output',default='',help='写入文件（默认 stdout）');args=A.parse_args(argv);logs=[Path(p)for p in args.logs];B=[str(p)for p in logs if not p.is_file()]
	if B:print(f"[summarize] 警告：以下日志不存在，跳过：{B}",file=sys.stderr);logs=[p for p in logs if p.is_file()]
	if not logs:print('[summarize] 没有可读的日志文件',file=sys.stderr);sys.exit(2)
	labels=[s.strip()for s in args.labels.split(',')]if args.labels else[];all_keys,rows=build_table(logs,labels);out=render_csv(all_keys,rows)if args.format=='csv'else render_markdown(all_keys,rows)
	if args.output:Path(args.output).write_text(out+'\n',encoding='utf-8');print(f"[summarize] 已写入 {args.output}",file=sys.stderr)
	else:print(out)


# ---- summarize_context_specificity :: 上下文特异性 JSON 汇总 ----
# Summarize generic context-specificity JSON files into JSON/CSV/Markdown.
#
# Usage:
#   python dev/summarize_context_specificity.py OUT_DIR raw/a.json raw/b.json
#
# All numbers are read from completed raw reports.  Missing/invalid arms remain
# missing and paired counts are taken from each report's sample_id intersection.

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


def _context_main(argv=None):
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


# ---- summarize_teacher_ridge :: teacher-ridge 探针 JSON 汇总 ----
# Summarize teacher-ridge/RBF probe JSON across depths, pools and split seeds.
#
# Usage:
#   python dev/summarize_teacher_ridge.py RAW.json [--csv out.csv]
#
# The input is produced by dev/probe_teacher_ridge.py.  This script only reads the
# stored metrics; it never recomputes scores or fills missing experiments.

import argparse
import csv
import json
from pathlib import Path


def _row(source, modality, key, split, rbf):
    raw = rbf["holdout_retrieval"]
    ctr = rbf["holdout_retrieval_centered"]
    null = rbf.get("null") or []
    # _retrieval names q->k "i2t".  For text-source cross targets the first
    # direction is actually text->image, so swap to true modality directions.
    swap = modality == "text"
    def pair(d, a, b):
        return (d[b], d[a]) if swap else (d[a], d[b])
    raw_i2t, raw_t2i = pair(raw, "i2t_correct", "t2i_correct")
    ctr_i2t, ctr_t2i = pair(ctr, "i2t_correct", "t2i_correct")
    null_i2t = sum(pair(n["holdout_retrieval_centered"], "i2t_correct", "t2i_correct")[0] for n in null) / len(null) if null else None
    null_t2i = sum(pair(n["holdout_retrieval_centered"], "i2t_correct", "t2i_correct")[1] for n in null) / len(null) if null else None
    fit_i2t, fit_t2i = pair(rbf["fit_retrieval"], "i2t_correct", "t2i_correct")
    return {
        "source": source,
        "modality": modality,
        "layer": key,
        "split": split,
        "selection": (rbf.get("selected") or {}).get("selection"),
        "lambda": (rbf.get("selected") or {}).get("lambda"),
        "gamma_factor": (rbf.get("selected") or {}).get("gamma_factor"),
        "r2_holdout": rbf.get("r2_holdout"),
        "raw_i2t": raw_i2t,
        "raw_t2i": raw_t2i,
        "ctr_i2t": ctr_i2t,
        "ctr_t2i": ctr_t2i,
        "n_holdout": raw["n"],
        "null_ctr_i2t_mean": null_i2t,
        "null_ctr_t2i_mean": null_t2i,
        "fit_i2t": fit_i2t,
        "fit_t2i": fit_t2i,
    }


def _teacher_main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("json", nargs="+")
    p.add_argument("--csv")
    args = p.parse_args(argv)
    rows = []
    for name in args.json:
        path = Path(name)
        report = json.loads(path.read_text(encoding="utf-8"))
        source = path.name
        for modality, layers in report.get("modalities", {}).items():
            for key, entry in layers.items():
                ext = entry.get("external_cross_rbf")
                if ext:
                    rows.append(_row(source, modality, key, "external", ext))
                rbf = entry.get("cross_rbf")
                if not rbf:
                    continue
                rows.append(_row(source, modality, key, "123", rbf))
                for rep in entry.get("split_replicates") or []:
                    rows.append(_row(source, modality, key, str(rep["seed"]), rep["cross_rbf"]))
    fields = list(rows[0]) if rows else []
    if args.csv:
        out = Path(args.csv)
        out.parent.mkdir(parents=True, exist_ok=True)
        with out.open("w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=fields)
            writer.writeheader()
            writer.writerows(rows)
    for row in rows:
        if row["split"] not in ("123", "external"):
            continue
        print(
            f"{row['source']} {row['modality']:5s} {row['layer']:18s} "
            f"R2={row['r2_holdout']:+.3f} "
            f"raw={row['raw_i2t']:3d}/{row['raw_t2i']:3d} "
            f"ctr={row['ctr_i2t']:3d}/{row['ctr_t2i']:3d} "
            f"null={row['null_ctr_i2t_mean']}/{row['null_ctr_t2i_mean']}"
        )
    if args.csv:
        print(f"wrote {len(rows)} rows to {args.csv}")


# ---- summarize_instance_subspace_gradient :: instance-subspace 梯度 JSON 汇总 ----
# Summarize instance-subspace gradient JSON without recomputing model evidence.
#
# All reported values are derived from saved probe records.  The optional
# accumulated input must contain the final, unclipped g=4 gradients; an earlier
# writer version aliased and in-place clipped those tensors and must not be used
# for pre-clip attribution.

import argparse
import csv
import hashlib
import itertools
import json
import math
import statistics
from collections import defaultdict
from pathlib import Path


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


def _subspace_main(argv=None):
    import torch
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


# ---- summarize_source_probe :: 源敏感性探针 JSON 汇总 ----
# 汇总 `dev/probe_crossmodal_source.py` 的逐行 own/other/zero CE，给出配对统计。
#
# 用法：
#   python dev/summarize_source_probe.py probe.json [probe2.json ...] --output out.json
#
# 输出每个文件的 own/other/zero 均值、逐行 (other-own) 与 (zero-own) 的均值/中位数、
# 配对 bootstrap 95% CI、other 更差行数；可选 `--compare A.json B.json` 形式比较两个探针
# （逐行对齐要求两文件行序一致）。
#
# 边界：只描述给定 ckpt / 样本 / mask 的源敏感性；bootstrap 以行为单位，行内 token 不独立；
# 不是检索、配对准确率或语义对齐证明。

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


def _source_main(argv=None) -> int:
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


COMMANDS = {
    'health': _health_main,
    'context': _context_main,
    'teacher': _teacher_main,
    'subspace': _subspace_main,
    'source': _source_main,
}


def main(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    if not argv or argv[0] in ('-h', '--help'):
        print(__doc__)
        return 0 if argv else 2
    command = argv[0]
    if command not in COMMANDS:
        print(f"未知子命令: {command}\n可用: {', '.join(COMMANDS)}", file=sys.stderr)
        return 2
    result = COMMANDS[command](argv[1:])
    return 0 if result is None else result


if __name__ == '__main__':
    sys.exit(main())
