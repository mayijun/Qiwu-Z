#!/usr/bin/env python
"""Pooled 几何只读探针：PR/top1/excitation/mean-share，逐模态。

读的是 `export_eval_pooled_features.py` 产出的 npz（`image_final_mean` /
`text_final_mean`），对每个臂、每个模态调用共享原语
`dev/common/stats.py::representation_geometry`（SADL 型 normalized log-det +
去中心 PR/top1/rank99）。用于反塌缩/秩收缩门禁：任何池化级对齐臂都应同时报告
这些量，而不是只看 identity/AP。

可复用性：分析对象全部由 `--features name:path` 给出，不绑定具体 run、ckpt、
模型版本或 loss 配方；特征键缺失时失败关闭。维数、行数从文件读取，模型结构或
cfg 改变后无需改本工具。

用法（repo 根目录）：

    PYTHONPATH=. python3 dev/pooled_geometry.py \
        --features init:exp/.../raw/features/init_wc.npz \
        --features arm:exp/.../raw/features/arm.npz \
        --out /tmp/pooled_geometry.json
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from dev.common.stats import representation_geometry  # noqa: E402


def geometry_of(path: Path, sides, keys):
    blob = np.load(path)
    out = {}
    for side in sides:
        key = keys[side]
        if key not in blob.files:
            raise SystemExit(f"{path} 缺少 {key}（可用键：{sorted(blob.files)}）")
        x = torch.as_tensor(np.asarray(blob[key], dtype=np.float64))
        out[side] = representation_geometry(x)
    return out


def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("--features", action="append", required=True,
                   help="name:path.npz（可重复；也接受 name=path）")
    p.add_argument("--sides", default="image,text")
    p.add_argument("--image-key", default="image_final_mean")
    p.add_argument("--text-key", default="text_final_mean")
    p.add_argument("--out", default="")
    a = p.parse_args(argv)
    sides = tuple(s.strip() for s in a.sides.split(",") if s.strip())
    keys = {"image": a.image_key, "text": a.text_key}
    result = {"protocol": {"sides": sides, "keys": keys}, "arms": {}}
    hdr = (f"{'arm':18s} " + " ".join(
        f"{s[:3]} exc/PRd/top1/rank99/mshare" for s in sides))
    print(hdr)
    for spec in a.features:
        # 与仓库其余探针一致用 `name:path`；同时接受 `name=path`（旧帮助文本）。
        sep = ":" if ":" in spec else ("=" if "=" in spec else "")
        if not sep:
            raise SystemExit(f"--features 需要 name:path，收到 {spec}")
        name, path = spec.split(sep, 1)
        g = geometry_of(Path(path), sides, keys)
        result["arms"][name] = g
        cells = []
        for s in sides:
            v = g[s]
            cells.append(
                f"{v.get('score', float('nan')):.3f}/{v.get('pr_over_d', float('nan')):.3f}"
                f"/{v.get('top1_energy', float('nan')):.3f}/{v.get('rank99')}"
                f"/{v.get('mean_norm_sq_over_energy', float('nan')):.3f}")
        print(f"{name:18s} " + " ".join(cells))
    if a.out:
        Path(a.out).parent.mkdir(parents=True, exist_ok=True)
        Path(a.out).write_text(json.dumps(result, ensure_ascii=False, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
