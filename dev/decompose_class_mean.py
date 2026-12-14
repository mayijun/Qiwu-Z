#!/usr/bin/env python3
"""按 gold 词类减去 train class-mean，输出残差特征与方差分解（只读）。

用途：把 pooled Z 分解成「词类共模」与「类内残差」，检查 instance 级信息是否
还在残差里，以及残差是否仍跨模态可配对。只读固定特征，不加载模型、不训练、
不写 checkpoint。

输入：
- ``--features-pt``：含 ``image_final_mean`` / ``text_final_mean`` 等 [N,d]
  键的 .pt；
- ``--labels-json``：``{"present","gold","active","ids","train_idx","val_idx","test_idx"}``，
  由同一 512 行 caption/词表生成；
- ``--output-dir``：写出 ``residual.pt``（同键 + ``meta``）与 ``stats.json``。

类均值只在 train split 的 active 行上估计；val/test 行减同一个 train 均值，
避免泄漏。active 但 train 样本数 < ``--min-class-count`` 的类、以及 inactive
行，减全局 train 均值。方差分解也在 train active 行上计算。
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--features-pt", required=True)
    p.add_argument("--labels-json", required=True)
    p.add_argument("--output-dir", required=True)
    p.add_argument("--keys", default="image_final_mean,text_final_mean")
    p.add_argument("--min-class-count", type=int, default=2)
    return p.parse_args(argv)


def _decompose(z, gold, active, train_idx, min_count):
    n, d = z.shape
    tr = torch.as_tensor(train_idx, dtype=torch.long)
    tr_active = tr[active[tr]]
    gm = z[tr_active].mean(dim=0) if tr_active.numel() else z.mean(dim=0)
    means = {}
    counts = {}
    for c in torch.unique(gold[tr_active]).tolist():
        rows = tr_active[gold[tr_active] == int(c)]
        counts[int(c)] = int(rows.numel())
        if rows.numel() >= int(min_count):
            means[int(c)] = z[rows].mean(dim=0)
    r = z.clone()
    for c, mu in means.items():
        rows = (gold == int(c)) & active
        r[rows] = z[rows] - mu
    rest = active & ~torch.tensor([int(c) in means for c in gold.tolist()], dtype=torch.bool)
    r[rest] = z[rest] - gm
    r[~active] = z[~active] - gm
    total_ss = float(((z[tr_active] - gm) ** 2).sum())
    within_ss = 0.0
    for c, mu in means.items():
        rows = tr_active[gold[tr_active] == int(c)]
        within_ss += float(((z[rows] - mu) ** 2).sum())
    between_ss = max(0.0, total_ss - within_ss)
    denom = max(1e-12, total_ss)
    stats = {
        "rows": int(n),
        "active_rows": int(active.sum()),
        "train_active_rows": int(tr_active.numel()),
        "classes_total": len(counts),
        "classes_with_mean": len(means),
        "classes_below_min": int(sum(1 for v in counts.values() if v < int(min_count))),
        "global_mean_norm": float(gm.norm()),
        "total_ss": total_ss,
        "within_ss": within_ss,
        "between_ss": between_ss,
        "between_frac": between_ss / denom,
        "within_frac": within_ss / denom,
        "raw_energy_mean": float(z.pow(2).sum(dim=1).mean()),
        "residual_energy_mean": float(r.pow(2).sum(dim=1).mean()),
        "residual_over_raw": float(r.pow(2).sum(dim=1).mean() / max(1e-12, float(z.pow(2).sum(dim=1).mean()))),
        "class_counts": {str(k): v for k, v in sorted(counts.items())},
    }
    return r, stats


def main(argv=None) -> int:
    args = parse_args(argv)
    feat = torch.load(args.features_pt, map_location="cpu", weights_only=False)
    labels = json.loads(Path(args.labels_json).read_text(encoding="utf-8"))
    gold = torch.as_tensor(labels["gold"], dtype=torch.long)
    active = torch.as_tensor(labels["active"], dtype=torch.bool)
    train_idx = labels["train_idx"]
    keys = [k.strip() for k in args.keys.split(",") if k.strip()]
    out = {"meta": {
        "features_pt": str(args.features_pt),
        "labels_json": str(args.labels_json),
        "min_class_count": int(args.min_class_count),
        "keys": keys,
        "boundary": ("类均值只在 train active 行估计；残差用于诊断，"
                     "不证明 instance 对齐或训练收益。"),
    }}
    stats = {}
    for key in keys:
        if key not in feat:
            raise SystemExit(f"features 缺少键 {key}")
        z = feat[key].float()
        if z.size(0) != gold.numel():
            raise SystemExit(f"{key} 行数 {z.size(0)} != labels {gold.numel()}")
        r, s = _decompose(z, gold, active, train_idx, args.min_class_count)
        out[key] = r
        stats[key] = s
        print(key, {k: (round(v, 4) if isinstance(v, float) else v)
                    for k, v in s.items() if k != "class_counts"})
    od = Path(args.output_dir)
    od.mkdir(parents=True, exist_ok=True)
    torch.save(out, od / "residual.pt")
    (od / "stats.json").write_text(
        json.dumps(stats, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print("wrote", od / "residual.pt", od / "stats.json")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
