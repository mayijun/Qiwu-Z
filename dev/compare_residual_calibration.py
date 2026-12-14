#!/usr/bin/env python
"""跨切片比较 JEPA 残差的标量/对角/低秩+对角校准与长度分层。

输入是 diag_residual_surprise.py --residual-dump-dir 生成的两个目录，
每个目录含 image.pt / text.pt。必须使用不重叠样本；脚本用 sample_id
 fail-closed 检查。两个方向都会运行：A→B 与 B→A。

用法：
  PYTHONPATH=. .venv/bin/python dev/compare_residual_calibration.py \
    --train-dir /path/w1 --test-dir /path/w2 --output /path/compare.json

不读取 checkpoint、不运行模型、不写 M̄。Q 是测试序列内查询 token 的
平均二次型；q+logdet 只是高斯风格 NLL 代理，不是概率校准证明。
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from dev.common.residual_calibration import (  # noqa: E402
    CENTERS, METHODS, evaluate_direction, load_dump,
)


def _load_modality(directory, modality):
    path = Path(directory) / f"{modality}.pt"
    blob = load_dump(path)
    if blob["modality"] != modality:
        raise ValueError(f"{path}: modality={blob['modality']} != {modality}")
    return blob


def _jsonable(value):
    if isinstance(value, dict):
        return {str(k): _jsonable(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_jsonable(v) for v in value]
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, float):
        return value if value == value and abs(value) != float("inf") else None
    return value


def render(report):
    lines = [
        f"rank={report['rank']} ridge={report['ridge']} floor={report['floor']}",
        "Qseq=逐序列平均二次型的均值/中位数；NLL=q+logdet（sequence 中心化不报告）",
    ]
    for modality, directions in report["modalities"].items():
        lines.append(f"\n[{modality}]")
        for direction, result in directions.items():
            if not result.get("models"):
                lines.append(f"  {direction}: INVALID")
                continue
            edges = result["length_edges_valid_length"]
            lines.append(
                f"  {direction}: train/test seq={result['n_train_sequences']}/"
                f"{result['n_test_sequences']} rows={result['n_train_rows']}/"
                f"{result['n_test_rows']} length_edges={edges}")
            for key, model in result["models"].items():
                overall = model.get("overall", {})
                if not overall.get("valid"):
                    lines.append(f"    {key:28s} INVALID {overall.get('reason')}")
                    continue
                nll = overall.get("nll_token_weighted_mean")
                nll_text = f"{nll:9.2f}" if nll is not None else "     n/a"
                lines.append(
                    f"    {key:28s} Qseq={overall['q_sequence_mean']:8.2f} "
                    f"med={overall['q_sequence_median']:8.2f} "
                    f"p90={overall['q_sequence_q90']:8.2f} "
                    f"max={overall['q_sequence_max']:9.2f} NLL={nll_text} "
                    f"corr(len)={str(overall.get('pearson_qseq_length'))[:6]}")
                if modality == "text" and model.get("length_strata"):
                    cells = []
                    for stratum, value in model["length_strata"].items():
                        if value.get("valid"):
                            cells.append(
                                f"{stratum}:n{value['n_sequences']}:"
                                f"Q{value['q_sequence_median']:.1f}")
                    if cells:
                        lines.append("      length medians " + " ".join(cells))
    return "\n".join(lines)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--train-dir", required=True)
    parser.add_argument("--test-dir", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--rank", type=int, default=8)
    parser.add_argument("--ridge", type=float, default=0.1)
    parser.add_argument("--floor", type=float, default=1e-6)
    parser.add_argument("--methods", default=",".join(METHODS))
    parser.add_argument("--centers", default=",".join(CENTERS))
    parser.add_argument("--no-length-strata", action="store_true")
    parser.add_argument("--length-edges", default="",
                        help="可选固定有效长度边界，如 8,11；默认每方向训练三分位")
    args = parser.parse_args(argv)
    fixed_edges = None
    if args.length_edges.strip():
        fixed_edges = [float(x) for x in args.length_edges.split(",") if x.strip()]
        if len(fixed_edges) != 2 or not fixed_edges[0] < fixed_edges[1]:
            parser.error("--length-edges 需要两个严格递增的数，如 8,11")
    methods = tuple(x.strip() for x in args.methods.split(",") if x.strip())
    centers = tuple(x.strip() for x in args.centers.split(",") if x.strip())
    if any(x not in METHODS for x in methods):
        parser.error(f"methods 仅支持 {METHODS}")
    if any(x not in CENTERS for x in centers):
        parser.error(f"centers 仅支持 {CENTERS}")
    if args.rank < 1 or not 0 <= args.ridge < 1 or args.floor < 0:
        parser.error("rank>=1, ridge∈[0,1), floor>=0")

    report = {
        "schema": "jepa-residual-calibration-comparison/v1",
        "train_dir": args.train_dir,
        "test_dir": args.test_dir,
        "rank": args.rank,
        "ridge": args.ridge,
        "floor": args.floor,
        "methods": methods,
        "centers": centers,
        "fixed_length_edges_valid_length": fixed_edges,
        "scope": "offline float64; cross-split fit/test; no checkpoint/model access",
        "modalities": {},
    }
    for modality in ("image", "text"):
        a = _load_modality(args.train_dir, modality)
        b = _load_modality(args.test_dir, modality)
        directions = {}
        for train_name, train_blob, test_name, test_blob in (
                ("A_to_B", a, "B", b), ("B_to_A", b, "A", a)):
            directions[train_name] = evaluate_direction(
                train_name, train_blob["samples"], test_name, test_blob["samples"],
                methods=methods, centers=centers, rank=args.rank,
                ridge=args.ridge, floor=args.floor,
                length_stratify=not args.no_length_strata,
                length_edges=fixed_edges)
            directions[train_name]["train_level"] = float(train_blob.get("level"))
            directions[train_name]["test_level"] = float(test_blob.get("level"))
            if train_blob.get("level") != test_blob.get("level"):
                raise ValueError("cross-split comparison requires the same dump level")
        report["modalities"][modality] = directions
    print(render(report))
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(_jsonable(report), ensure_ascii=False, indent=2) + "\n",
                      encoding="utf-8")
    print(f"\nJSON: {output}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
