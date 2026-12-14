#!/usr/bin/env python
"""Paired statistics for frozen-source cloze readout logs (generic, parameterized).

Every C350/C352/C353/C355-style arm writes one JSON object per line with

  {"eval": <step>, "own": {"top1","ce","pred":[...]}, "shuffled": {...},
   "zero": {...}, "query_only": {...}, "gold": [...], "tag": "..."}

This tool turns those rows into the paired quantities the pre-registered gates
ask for, without hardcoding any run, step or path:

  * single log: own vs a chosen baseline (default ``shuffled``) on the same rows
    -> delta, bootstrap CI, McNemar exact p, CE gap;
  * two logs (``--log`` twice): own vs own at the same eval tag, i.e. an A/B arm
    difference on identical val rows (same split order is required);
  * ``--list``: print available (kind, tag) pairs so a caller can pick steps.

Usage:
  python dev/analyze_cloze_readout_log.py --log <log.jsonl> --tag 300
  python dev/analyze_cloze_readout_log.py --log a.log --log b.log --tag 400
  python dev/analyze_cloze_readout_log.py --log <log.jsonl> --list

The tool is read-only: it never writes into the log or the workspace unless
``--json`` is given.
"""

from __future__ import annotations

import argparse
import json
import math
import random
from pathlib import Path


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--log", action="append", default=[], required=True,
                   help="eval JSONL log；给两次即比较两臂（同 tag、同 val 行序）")
    p.add_argument("--tag", type=int, default=None,
                   help="eval 步数；省略时取每份日志最后一个 eval")
    p.add_argument("--baseline", default="shuffled",
                   help="单日志模式的对照键（shuffled/zero/query_only）")
    p.add_argument("--bootstrap", type=int, default=4000)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--list", action="store_true", help="列出可用 (kind, tag)")
    p.add_argument("--json", default=None, help="把结果写成 JSON")
    return p.parse_args(argv)


def load_rows(path: str):
    rows = {}
    for line in Path(path).read_text().splitlines():
        line = line.strip()
        if not line.startswith("{"):
            continue
        try:
            obj = json.loads(line)
        except json.JSONDecodeError:
            continue
        for kind in ("eval", "fit"):
            if kind in obj:
                rows[(kind, str(obj[kind]))] = obj
    return rows


def _numeric(tag: str):
    try:
        return int(tag)
    except ValueError:
        return -1


def pick_tag(rows, tag):
    if tag is not None:
        for kind in ("eval", "fit"):
            if (kind, str(tag)) in rows:
                return rows[(kind, str(tag))]
        raise SystemExit(f"tag {tag} 不存在；可用: {sorted(k for k in rows)}")
    evals = [t for (kind, t) in rows if kind == "eval"]
    if not evals:
        raise SystemExit("日志里没有 eval 行")
    return rows[("eval", max(evals, key=_numeric))]


def correct(pred, gold):
    return [int(p == g) for p, g in zip(pred, gold)]


def paired_delta(a, b):
    return sum(x - y for x, y in zip(a, b)) / len(a)


def bootstrap_ci(a, b, n_boot, seed):
    rng = random.Random(seed)
    n = len(a)
    deltas = []
    for _ in range(n_boot):
        s = 0
        for _ in range(n):
            i = rng.randrange(n)
            s += a[i] - b[i]
        deltas.append(s / n)
    deltas.sort()
    lo = deltas[int(0.025 * (len(deltas) - 1))]
    hi = deltas[int(0.975 * (len(deltas) - 1))]
    return lo, hi


def mcnemar_exact(a, b):
    b01 = sum(1 for x, y in zip(a, b) if x == 0 and y == 1)
    b10 = sum(1 for x, y in zip(a, b) if x == 1 and y == 0)
    n = b01 + b10
    if n == 0:
        return b01, b10, 1.0
    k = min(b01, b10)
    tail = sum(math.comb(n, i) for i in range(k + 1)) / (2 ** n)
    return b01, b10, min(1.0, 2.0 * tail)


def main(argv=None):
    args = parse_args(argv)
    logs = [load_rows(p) for p in args.log]

    if args.list:
        for path, rows in zip(args.log, logs):
            print(path, sorted(rows))
        return

    if len(logs) == 1:
        row = pick_tag(logs[0], args.tag)
        own = row["own"]
        base = row[args.baseline]
        gold = row["gold"]
        a = correct(own["pred"], gold)
        b = correct(base["pred"], gold)
        delta = paired_delta(a, b)
        lo, hi = bootstrap_ci(a, b, args.bootstrap, args.seed)
        b01, b10, p = mcnemar_exact(a, b)
        out = {
            "log": args.log[0], "tag": row.get("tag", args.tag), "n": len(gold),
            "own_top1": sum(a) / len(a), "base_top1": sum(b) / len(b),
            "baseline": args.baseline, "delta": delta, "ci95": [lo, hi],
            "own_ce": own["ce"], "base_ce": base["ce"],
            "ce_gap": base["ce"] - own["ce"],
            "mcnemar_b01": b01, "mcnemar_b10": b10, "mcnemar_p": p,
            "token_pr_over_d": row.get("token_pr_over_d"),
            "token_rms": row.get("token_rms"),
        }
        print(json.dumps(out, indent=2, ensure_ascii=False))
    elif len(logs) == 2:
        ra = pick_tag(logs[0], args.tag)
        rb = pick_tag(logs[1], args.tag)
        if len(ra["gold"]) != len(rb["gold"]):
            raise SystemExit(f"行数不同: {len(ra['gold'])} vs {len(rb['gold'])}")
        if ra["gold"] != rb["gold"]:
            raise SystemExit("gold 行序不同：两臂不是同一 val 切分/顺序，不能配对")
        a = correct(ra["own"]["pred"], ra["gold"])
        b = correct(rb["own"]["pred"], rb["gold"])
        delta = paired_delta(a, b)
        lo, hi = bootstrap_ci(a, b, args.bootstrap, args.seed)
        b01, b10, p = mcnemar_exact(a, b)
        out = {
            "log_a": args.log[0], "log_b": args.log[1],
            "tag_a": ra.get("tag"), "tag_b": rb.get("tag"), "n": len(a),
            "a_top1": sum(a) / len(a), "b_top1": sum(b) / len(b),
            "delta_a_minus_b": delta, "ci95": [lo, hi],
            "a_ce": ra["own"]["ce"], "b_ce": rb["own"]["ce"],
            "mcnemar_b01": b01, "mcnemar_b10": b10, "mcnemar_p": p,
        }
        print(json.dumps(out, indent=2, ensure_ascii=False))
    else:
        raise SystemExit("--log 最多给两次")

    if args.json:
        Path(args.json).write_text(json.dumps(out, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
