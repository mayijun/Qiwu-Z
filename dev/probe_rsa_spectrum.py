#!/usr/bin/env python
"""RSA 的谱段分解：学生类均值 Gram 与教师 Gram 的头部/尾部各相关多少（只读）。

背景（C364）：class-Gram 目标让 Frobenius MSE 下降，但总 RSA 只有 1.07×。
总 Spearman 会被头部少数大方向主导，也可能被尾部噪声淹没。本工具把**教师**
Gram 做特征分解，按秩 cut r 分成 top-r 与 tail（G−G_top），分别报告学生 Gram
与它们的非对角 Spearman，从而区分：

* 只拟合头部（top RSA 升、tail 不动）；
* 尾部也动（tail RSA 升）；
* 或 MSE 下降只是整体尺度/共模变化（两段都不升）。

多份特征用 `--features name=path` 同时给，输出可直接比较。标签/类均值口径与
`dev/eval_anchor_gate.py::class_rsa` 完全一致（active 行、min_rows、去全局均值、
锚行按 keep 类取），因此 full 列应能复现 gate 的 spearman。

用法::

  python dev/probe_rsa_spectrum.py \
    --features p0h=feats_p0h.pt --features c364=feats_arm.pt \
    --captions-json caps.jsonl --lexicon lex.json --anchor anchor.pt \
    --ranks 1,3,5,10,22,40 --output rsa_spec.json
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from dev.eval_anchor_gate import (  # noqa: E402
    _cosine_matrix,
    _spearman,
    load_anchor,
    load_captions,
    load_siglip_tokenizer,
    tokenize,
)
from model.shared_concept import concept_labels  # noqa: E402


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--features", action="append", default=[], required=True,
                   help="name=features.pt，可重复")
    p.add_argument("--captions-json", required=True)
    p.add_argument("--lexicon", required=True)
    p.add_argument("--anchor", required=True)
    p.add_argument("--features-key", default="image_final_mean")
    p.add_argument("--caption-index", type=int, default=0)
    p.add_argument("--label-mode", choices=("gold", "present"), default="gold",
                   help="gold=caption 第一个词表词（gate 主口径）；present=所有含该词的行"
                        "（多词重叠原型，仅作次级诊断，不能与 gold 数值直接比较）")
    p.add_argument("--text-len", type=int, default=0)
    p.add_argument("--tokenizer", default=None)
    p.add_argument("--min-rows", type=int, default=2)
    p.add_argument("--split-half", action="store_true",
                   help="与 gate 的 RSA 同口径：每类至少 2*min_rows 行；并报各段两半可靠性")
    p.add_argument("--seed", type=int, default=123,
                   help="split-half 随机种子（与 eval_anchor_gate 一致）")
    p.add_argument("--ranks", default="1,3,5,10,22,40",
                   help="top-r 切点（按教师 Gram 特征值降序）")
    p.add_argument("--jackknife", action="store_true",
                   help="对 full/top/tail 各段报留一类刀切 SE；并输出相对基线的配对 Δ 区间")
    p.add_argument("--baseline", default=None,
                   help="配对 Δ 的基线臂名；默认第一份 --features")
    p.add_argument("--output", required=True)
    return p.parse_args(argv)


def main(argv=None):
    args = parse_args(argv)
    lex = json.loads(Path(args.lexicon).read_text())
    lex_ids = [int(v) for v in lex["ids"]]
    tok, pad = load_siglip_tokenizer(args.tokenizer or lex["model"])
    text_len = int(args.text_len or lex.get("text_len") or 64)
    caps = load_captions(args.captions_json, args.caption_index)
    ids, valid = tokenize(caps, tok, int(pad), text_len)
    present, gold, active = concept_labels(ids, valid, torch.tensor(lex_ids))
    w, _tau = load_anchor(args.anchor, lex_ids)

    # 以第一份特征的 active/标签为准（同一 eval 流）；逐份复核行数。
    ranks = [int(r) for r in args.ranks.split(",") if r.strip()]
    out = {"ranks": ranks, "min_rows": args.min_rows, "arms": {},
           "label_mode": args.label_mode}
    sim_w = None
    anchor_keep = None
    iu = None
    n_classes = None
    # 分段目标固定在**全体保留类**的教师谱上；留一类刀切时只取子矩阵，
    # 不重新分解。否则每个 delete-one 样本的“top-r”定义不同，无法作刀切。
    segments: dict[str, torch.Tensor] = {}
    estimates: dict[str, dict[str, float]] = {}
    jack_values: dict[str, dict[str, list[float]]] = {}

    for spec in args.features:
        name, path = spec.split("=", 1)
        if name in estimates:
            raise SystemExit(f"重复的 arm 名: {name}")
        feats = torch.load(path, map_location="cpu", weights_only=False)
        if args.features_key not in feats:
            raise SystemExit(f"{name} 缺少 {args.features_key}")
        z = feats[args.features_key].float()
        n = min(z.size(0), len(gold))
        z, g, act = z[:n], gold[:n], active[:n]
        zc = z - z.mean(0, keepdim=True)
        rows = torch.where(act)[0]
        need = 2 * args.min_rows if args.split_half else args.min_rows
        if args.label_mode == "gold":
            cls, counts = torch.unique(g[rows], return_counts=True)
            keep = cls[counts >= need]
            class_rows = [rows[g[rows] == c] for c in keep]
        else:
            counts = present[:n][rows].sum(dim=0)
            keep = torch.nonzero(counts >= need, as_tuple=False).flatten()
            class_rows = [rows[present[:n][rows, c]] for c in keep]
        if int(keep.numel()) < 4:
            raise SystemExit(f"{name}: keep classes < 4")
        means = torch.stack([zc[idx].mean(0) for idx in class_rows])
        sim_z = _cosine_matrix(means)
        if sim_w is None:
            anchor_keep = keep.clone()
            wa = w[keep.long()].float()
            sim_w = _cosine_matrix(wa)
            n_classes = int(keep.numel())
            iu = torch.triu_indices(n_classes, n_classes, offset=1)
            # 教师 Gram 的谱分解（对称；eigh 升序）
            evals, evecs = torch.linalg.eigh(sim_w.double())
            order = torch.argsort(evals, descending=True)
            evals, evecs = evals[order], evecs[:, order]
            out["teacher_eigenvalues_top"] = [round(float(x), 6) for x in evals[:10]]
            out["classes"] = n_classes
            segments = {"full": sim_w.double()}
            for r in ranks:
                rr = min(max(r, 1), n_classes)
                if f"top{rr}" in segments:
                    continue
                top = (evecs[:, :rr] * evals[:rr].clamp_min(0)) @ evecs[:, :rr].t()
                segments[f"top{rr}"] = top
                segments[f"tail{rr}"] = sim_w.double() - top
            out["segment_definition"] = (
                "top/tail 是全体保留类上教师 Gram 的固定谱截断；"
                "刀切删除类时只取对应子矩阵，不重算特征向量")
        else:
            if sim_z.shape != sim_w.shape:
                raise SystemExit(f"{name}: 类数量与第一份不一致")
            if anchor_keep is None or not torch.equal(keep, anchor_keep):
                raise SystemExit(f"{name}: 类 ID/顺序与第一份不一致，禁止按位置比较")

        arm: dict[str, float] = {}
        for seg, target in segments.items():
            arm[seg] = _spearman(sim_z[iu[0], iu[1]],
                                 target[iu[0], iu[1]].float())
        # 学生投影到教师 top-r 子空间后的相对 Frobenius 误差（诊断）。
        for r in ranks:
            rr = min(max(r, 1), n_classes)
            top = segments[f"top{rr}"]
            proj = evecs[:, :rr] @ evecs[:, :rr].t()
            z_top = proj @ sim_z.double() @ proj
            arm[f"relfro_top{rr}"] = float(
                (z_top - top).norm() / top.norm().clamp_min(1e-12))
        if args.split_half:
            # 与 eval_anchor_gate.class_rsa 相同的分裂种子和每类前/后半行。
            g2 = torch.Generator().manual_seed(int(args.seed) + 11)
            halves = [[], []]
            for idx in class_rows:
                perm = idx[torch.randperm(len(idx), generator=g2)]
                halves[0].append(perm[: len(idx) // 2])
                halves[1].append(perm[len(idx) // 2:])
            half_sim = []
            for half in halves:
                m_h = torch.stack([zc[idx].mean(0) for idx in half])
                half_sim.append(_cosine_matrix(m_h))
            # gate 的 full 可靠性：两半学生 Gram 彼此的 Spearman。
            arm["split_half_reliability_full"] = _spearman(
                half_sim[0][iu[0], iu[1]], half_sim[1][iu[0], iu[1]])
            # 分段没有“两个标量的相关”这种可靠性；直接报每半各自对同一
            # 教师分段目标的 RSA，用两半差异判断该段分数是否稳定。
            for hi, hsim in enumerate(half_sim):
                for seg, target in segments.items():
                    arm[f"split_half_score{hi}_{seg}"] = _spearman(
                        hsim[iu[0], iu[1]], target[iu[0], iu[1]].float())

        estimates[name] = arm
        out["arms"][name] = arm

        if args.jackknife:
            jv = {seg: [] for seg in segments}
            for drop in range(n_classes):
                sel = [i for i in range(n_classes) if i != drop]
                m = len(sel)
                ii = torch.triu_indices(m, m, offset=1)
                sz = sim_z[sel][:, sel]
                for seg, target in segments.items():
                    st = target[sel][:, sel]
                    jv[seg].append(_spearman(sz[ii[0], ii[1]],
                                             st[ii[0], ii[1]].float()))
            jack_values[name] = jv

        print(name, json.dumps({k: round(v, 4) for k, v in arm.items()
                                if k in segments}, ensure_ascii=False))

    if args.jackknife:
        def se_of(vals: list[float]) -> float:
            t = torch.tensor(vals, dtype=torch.double)
            n = t.numel()
            return float((((n - 1) / n) * ((t - t.mean()) ** 2).sum()).sqrt())

        out["jackknife"] = {}
        for name, jv in jack_values.items():
            out["jackknife"][name] = {}
            for seg, vals in jv.items():
                se = se_of(vals)
                est = estimates[name][seg]
                out["jackknife"][name][seg] = {
                    "se": se, "ci95": [est - 1.96 * se, est + 1.96 * se],
                    "reps": len(vals),
                }

        baseline = args.baseline or next(iter(estimates))
        if baseline not in estimates:
            raise SystemExit(f"baseline 不存在: {baseline}")
        out["baseline"] = baseline
        out["delta_vs_baseline"] = {}
        for name, jv in jack_values.items():
            if name == baseline:
                continue
            out["delta_vs_baseline"][name] = {}
            for seg, vals in jv.items():
                delta = estimates[name][seg] - estimates[baseline][seg]
                dv = [a - b for a, b in zip(vals, jack_values[baseline][seg])]
                paired_se = se_of(dv)
                conservative_se = (
                    out["jackknife"][name][seg]["se"] ** 2
                    + out["jackknife"][baseline][seg]["se"] ** 2) ** 0.5
                out["delta_vs_baseline"][name][seg] = {
                    "delta": delta,
                    "paired_se": paired_se,
                    "paired_ci95": [delta - 1.96 * paired_se,
                                    delta + 1.96 * paired_se],
                    "conservative_se": conservative_se,
                    "conservative_ci95": [delta - 1.96 * conservative_se,
                                          delta + 1.96 * conservative_se],
                }

    Path(args.output).write_text(json.dumps(out, indent=2, ensure_ascii=False))
    print("wrote", args.output)


if __name__ == "__main__":
    main()
