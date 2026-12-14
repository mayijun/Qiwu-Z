#!/usr/bin/env python3
"""按显式行号评测候选池 pt（C292 holdout/replay 子集通用工具）。

用法与 probe_pair_learning_progress 相同，但必须额外提供：
  --pool-pt /path/pool192.pt --rows-json /path/rows.json
输出 records.index 会恢复为原 pool192 行号；不做更新、不写模型。
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import torch

from dev.common.eval_set import load_fixed_eval


def main():
    import dev.probe_pair_learning_progress as lp

    argv = sys.argv[1:]
    rows_path = pool_path = None
    filtered = []
    i = 0
    while i < len(argv):
        if argv[i] == "--rows-json":
            rows_path = argv[i + 1]
            i += 2
        elif argv[i] == "--pool-pt":
            pool_path = argv[i + 1]
            i += 2
        else:
            filtered.append(argv[i])
            i += 1
    if rows_path is None or pool_path is None:
        raise SystemExit("需要 --rows-json 与 --pool-pt")
    rows = [int(x) for x in json.loads(Path(rows_path).read_text())]
    images, text_ids, captions, meta = load_fixed_eval(pool_path)
    subset = {
        "images": images[rows], "text_ids": text_ids[rows],
        "captions": [captions[r] for r in rows],
        "meta": {**(meta or {}), "source_rows": rows},
    }
    rows_file = Path(rows_path)
    subset_path = rows_file.with_suffix(".subset.pt")
    torch.save(subset, subset_path)
    sys.argv = [sys.argv[0]] + filtered + [
        "--eval-pt", str(subset_path), "--skip", "0", "--samples", str(len(rows))]
    rc = lp.main()
    out_path = Path(filtered[filtered.index("--output") + 1])
    blob = json.loads(out_path.read_text())
    for record, global_row in zip(blob["records"], rows):
        record["subset_index"] = record["index"]
        record["index"] = global_row
    blob["source_rows"] = rows
    blob["eval"]["source_rows"] = rows
    blob["eval"]["pool_pt"] = str(pool_path)
    out_path.write_text(json.dumps(blob, ensure_ascii=False, indent=2) + "\n")
    return rc


if __name__ == "__main__":
    raise SystemExit(main())
