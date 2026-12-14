#!/usr/bin/env python
"""比较两个 direct student-pair ridge 报告的 instance 检索（只读，不训练）。

输入是 `dev/eval_direct_pair_ridge.py --output` 产出的 JSON；两臂必须使用同一
特征归档行数（同一 deterministic split），比较同一 internal holdout 行上的
per-row 命中与 reciprocal rank：

- top-1 计数 / 比例、MRR、平均名次；
- exp−control 的 paired bootstrap CI（同一行重采样，两臂同时取）；
- 两臂各自的 row-permutation null p95（top-1 / MRR）。

不证明 instance identity、跨域泛化或因果；ridge 是线性读出，队列/训练收益
必须另有训练侧证据。
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np


def _load(path: str) -> dict:
    blob = json.loads(Path(path).read_text(encoding="utf-8"))
    ret = blob.get("internal_holdout_retrieval")
    if not isinstance(ret, dict) or "ranks" not in ret:
        raise SystemExit(f"{path}: 缺少 internal_holdout_retrieval.ranks")
    ranks = np.asarray(ret["ranks"], dtype=np.int64)
    if ranks.ndim != 1 or ranks.size == 0 or (ranks < 1).any():
        raise SystemExit(f"{path}: ranks 非法")
    nulls = ret.get("row_permutation_null") or []
    out = {
        "report": path,
        "n": int(ranks.size),
        "n_train_archive": blob.get("n_train_archive"),
        "lambda": blob.get("lambda"),
        "ranks": ranks,
        "top1": int((ranks == 1).sum()),
        "mrr": float((1.0 / ranks).mean()),
        "mean_rank": float(ranks.mean()),
        "null_top1_p95": None,
        "null_mrr_p95": None,
    }
    if nulls:
        out["null_top1_p95"] = float(np.quantile(
            [float(x["top1"]) for x in nulls], 0.95))
        out["null_mrr_p95"] = float(np.quantile(
            [float(x["mrr"]) for x in nulls], 0.95))
    return out


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--control-report", required=True)
    p.add_argument("--exp-report", required=True)
    p.add_argument("--output", required=True)
    p.add_argument("--bootstrap", type=int, default=2000)
    p.add_argument("--seed", type=int, default=323)
    args = p.parse_args(argv)
    ctrl = _load(args.control_report)
    exp = _load(args.exp_report)
    if ctrl["n"] != exp["n"]:
        raise SystemExit(
            f"两臂 holdout 行数不同：{ctrl['n']} vs {exp['n']}（split 不一致）")
    if (ctrl["n_train_archive"] is not None and exp["n_train_archive"] is not None
            and ctrl["n_train_archive"] != exp["n_train_archive"]):
        raise SystemExit("两臂特征归档行数不同，不能配对比较")
    hit_c = (ctrl["ranks"] == 1).astype(np.float64)
    hit_e = (exp["ranks"] == 1).astype(np.float64)
    rr_c = 1.0 / ctrl["ranks"]
    rr_e = 1.0 / exp["ranks"]
    diff_hit = hit_e - hit_c
    diff_rr = rr_e - rr_c
    rng = np.random.default_rng(int(args.seed))
    n = ctrl["n"]
    boots_hit = np.empty(int(args.bootstrap))
    boots_rr = np.empty(int(args.bootstrap))
    for i in range(int(args.bootstrap)):
        idx = rng.integers(0, n, n)
        boots_hit[i] = diff_hit[idx].mean()
        boots_rr[i] = diff_rr[idx].mean()

    def ci(boots):
        return [float(np.quantile(boots, 0.025)), float(np.quantile(boots, 0.975))]

    result = {
        "schema": "instance-retrieval-arm-compare/v1",
        "control": {k: ctrl[k] for k in
                    ("report", "n", "top1", "mrr", "mean_rank",
                     "null_top1_p95", "null_mrr_p95", "lambda")},
        "exp": {k: exp[k] for k in
                ("report", "n", "top1", "mrr", "mean_rank",
                 "null_top1_p95", "null_mrr_p95", "lambda")},
        "delta": {
            "top1_count": int(exp["top1"] - ctrl["top1"]),
            "top1_pp": float(diff_hit.mean()),
            "top1_ci95": ci(boots_hit),
            "mrr": float(diff_rr.mean()),
            "mrr_ci95": ci(boots_rr),
        },
        "beats_own_null": {
            "control_top1": (ctrl["null_top1_p95"] is not None
                             and ctrl["top1"] > ctrl["null_top1_p95"]),
            "exp_top1": (exp["null_top1_p95"] is not None
                         and exp["top1"] > exp["null_top1_p95"]),
            "control_mrr": (ctrl["null_mrr_p95"] is not None
                            and ctrl["mrr"] > ctrl["null_mrr_p95"]),
            "exp_mrr": (exp["null_mrr_p95"] is not None
                        and exp["mrr"] > exp["null_mrr_p95"]),
        },
        "bootstrap": int(args.bootstrap), "seed": int(args.seed),
        "boundary": ("只比较同一 holdout 行上的线性 ridge 检索；null 是行置换；"
                     "不证明 instance identity、跨域泛化或队列/训练收益。"),
    }
    Path(args.output).parent.mkdir(parents=True, exist_ok=True)
    Path(args.output).write_text(
        json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(result["delta"], ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
