#!/usr/bin/env python
r"""逐 token 跨模态对应探针：L0 分布级 / L1 教师锚定软对应 / L2 弱真值校准。

**口径来源。** ``math/dev.md`` §2.2.116。图的 patch 数与文的 token 数、顺序语义都
不同，所以逐 token 对应不是"已知标签"，而是必须先定义、且自身误差可测的口径。
本入口只测，不训练、不改模型、不写 run 状态。

三层逐层收窄：

- ``l0`` 免对应（分布级）：固定锚点的 RBF 核均值嵌入给出样本级集合表示，用
  ridge-CCA 的 held-out canonical correlation 判断"token 集合是否携带身份信息"。
  若 L0 已是 null，L1/L2 读到的任何"对应"都不可解释。
- ``l1`` 教师锚定软对应（主口径）：教师侧独立解 ``1-cos`` 代价的非平衡熵正则 OT
  （带 dustbin），学生侧用同一目标在自己的 ``Z`` 上独立解，再把两份计划聚合到公共
  轴（粗网格胞元 / 词序号）后比较。学生侧读数不参与定义对应，故不循环。
- ``l2`` 弱真值校准：用短语 span → box 的弱真值给 L1 定标（in-box 质量、top-1
  in-box、q-box 与同尺寸随机框对照），未过校准不得报"学生不对齐"。

**两个 null 都必须连带效应量读。** null-A 逐样本打乱学生计划的胞元顺序（保持自身
行分布、破坏 cell 对应）；null-B 把学生计划随机配对到另一张教师计划。``p`` 值单独
不可读——null 集中时 ``p`` 会触底而效应量仍很小。

**相对帧敏感。** 单侧旋转学生文本会同时改变代价与计划（§2.2.116 不变量），
``--rotation-check`` 就是验证该口径对相对帧敏感。

用法::

  python dev/probe_token_correspondence.py --stage l1 \
    --student-pt <student_tokens.pt> --teacher-pt <teacher_tokens.pt> \
    --output <l1.json>
  python dev/probe_token_correspondence.py --stage l2 \
    --student-pt <student_tokens.pt> --teacher-pt <teacher_tokens.pt> \
    --boxes-json <boxes.json> --output <l2.json>
  python dev/probe_token_correspondence.py --stage l1 --self-test

只读：不加载 ckpt、不访问网络、只写 ``--output`` 指定的 JSON。
"""
from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from dev.common.cca import (  # noqa: E402
    fit_cca_rows,
    projections,
    row_canonical_corr,
)
from dev.common.correspondence import (  # noqa: E402
    anchor_points,
    box_mass,
    cell_centers,
    grid_index,
    load_token_blob,
    mean_pool_features,
    median_bandwidth,
    plan_stats,
    select_tokens,
    set_kernel_features,
    token_plan,
)
from dev.common.retrieval_geometry import deterministic_split  # noqa: E402

BOUNDARY = (
    "只读：描述给定 token blob 在上述口径下的读数，不是语义对齐证明；"
    "L1 的绝对精度受冻结教师上限约束（教师自身 token 级跨模态检索接近随机），"
    "未过 L2 校准不得报“学生不对齐”；cell 级计划 cosine 在两侧都退化到同一平坦"
    "分布时也会偏高，必须与 null 分位和行熵一起读，p 值单独不可读；"
    "格聚合是固定几何映射、不看表示，故不循环，但也把读数分辨率上限限制在胞元；"
    "dustbin 只部分处理无视觉指称词与多词组合指称；不覆盖非线性对应、因果使用与"
    "训练收益。"
)

MASS_NOTE = "行/列边际是上界式松弛：plan 行和不必等于 1/L，差额进入 dustbin。"


def parse_args(argv=None):
    p = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--stage", choices=["l0", "l1", "l2"], required=True,
                   help="l0=分布级 / l1=教师锚定软对应 / l2=弱真值校准")
    p.add_argument("--student-pt", help="学生 token blob（dict）；l0/l1/l2 都需要")
    p.add_argument("--teacher-pt", help="教师 token blob（dict）；l1/l2 必需")
    p.add_argument("--boxes-json",
                   help="l2 弱真值框：list[{sample,word_start,word_end,box[,box_q]}]")
    p.add_argument("--output", help="结果 JSON 路径（非 --self-test 时必填）")

    p.add_argument("--student-image-key", default="image_tokens")
    p.add_argument("--student-text-key", default="text_tokens")
    p.add_argument("--student-image-mask-key", default="image_mask")
    p.add_argument("--student-text-mask-key", default="text_mask")
    p.add_argument("--student-word-ids-key", default="student_word_ids")
    p.add_argument("--teacher-image-key", default="teacher_image_tokens")
    p.add_argument("--teacher-text-key", default="teacher_text_tokens")
    p.add_argument("--teacher-image-mask-key", default="teacher_image_mask")
    p.add_argument("--teacher-text-mask-key", default="teacher_text_mask")
    p.add_argument("--teacher-word-ids-key", default="teacher_word_ids")

    p.add_argument("--coarse", type=int, default=4,
                   help="公共粗网格边长（胞元数 C=coarse²）")
    p.add_argument("--teacher-grid", type=int, default=14,
                   help="教师 patch 网格边长（方阵）")
    p.add_argument("--student-grid", type=int, default=32,
                   help="学生 patch 网格边长（方阵）")
    p.add_argument("--eps", type=float, default=0.05, help="熵正则温度")
    p.add_argument("--tau", type=float, default=0.5, help="dustbin 罚；越小弃配越贵")
    p.add_argument("--iters", type=int, default=60, help="Sinkhorn 交替缩放次数")
    p.add_argument("--seed", type=int, default=123)
    p.add_argument("--permutations", type=int, default=100, help="null-A/null-B 次数")
    p.add_argument("--anchors", type=int, default=64, help="L0 锚点数")
    p.add_argument("--ridge", type=float, default=1e-3, help="CCA ridge")
    p.add_argument("--rotation-check", action=argparse.BooleanOptionalAction,
                   default=True, help="单侧正交旋转敏感性检查（默认开）")
    p.add_argument("--rotation-samples", type=int, default=32)
    p.add_argument("--confidence-dustbin", type=float, default=0.5,
                   help="教师 dustbin 低于该值的词进入 top-1 一致率")
    p.add_argument("--random-boxes", type=int, default=100, help="L2 同尺寸随机框数量")
    p.add_argument("--min-samples", type=int, default=5)
    p.add_argument("--self-test", action="store_true",
                   help="在内存里生成合成数据跑全部门槛断言（不写文件）")
    return p.parse_args(argv)


# ---------------------------------------------------------------------------
# 通用小工具
# ---------------------------------------------------------------------------
def _finite(obj):
    """把 nan/inf 递归替换成 None，保证写出严格 JSON。"""
    if isinstance(obj, dict):
        return {k: _finite(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_finite(v) for v in obj]
    if isinstance(obj, float):
        return obj if math.isfinite(obj) else None
    return obj


def _describe(values):
    """均值 + 5/95 分位摘要（跳过 nan）。"""
    v = torch.as_tensor(values, dtype=torch.float64).reshape(-1)
    v = v[torch.isfinite(v)]
    if int(v.numel()) == 0:
        return {"mean": None, "p05": None, "p95": None, "n": 0}
    return {
        "mean": float(v.mean()),
        "p05": float(torch.quantile(v, 0.05)),
        "p95": float(torch.quantile(v, 0.95)),
        "n": int(v.numel()),
    }


def _nanmean(values):
    v = torch.as_tensor(values, dtype=torch.float64).reshape(-1)
    v = v[torch.isfinite(v)]
    return float(v.mean()) if int(v.numel()) else float("nan")


def _mean(values):
    v = torch.as_tensor(values, dtype=torch.float64).reshape(-1)
    return float(v.mean()) if int(v.numel()) else float("nan")


def _check_frame(blob, label):
    """同一侧的图像/文本 token 必须同帧同维（1-cos 代价的前提）。"""
    di = int(blob["image"].size(2))
    dt = int(blob["text"].size(2))
    if di != dt:
        raise SystemExit(
            f"{label}侧图像 token d={di} 与文本 token d={dt} 不同；1-cos 代价要求"
            "两者落在同一帧（§2.2.116 只定义单位化后的共享空间）")


def _check_grid(blob, side, flag, label):
    """patch 数必须等于网格格数；掩码可以有洞，但几何按原下标索引。"""
    n_patch = int(blob["image"].size(1))
    side = int(side)
    if side < 1:
        raise SystemExit(f"{flag} 必须 >= 1，当前 {side}")
    if n_patch != side * side:
        raise SystemExit(
            f"{label}侧 patch 数 {n_patch} != {flag} 的 {side}×{side}="
            f"{side * side}；栅格映射要求展平顺序与导出的 patch 行优先顺序一致")


def _check_pairs(student, teacher):
    ns = int(student["image"].size(0))
    nt = int(teacher["image"].size(0))
    if ns != nt:
        raise SystemExit(f"两侧样本数不配对：学生 {ns} vs 教师 {nt}（行顺序即配对顺序）")


def _load_student(args):
    if not args.student_pt:
        raise SystemExit(
            "--student-pt 必填：学生 token blob，需含 image_tokens[N,P,d] / "
            "text_tokens[N,L,d]（可选 image_mask/text_mask/student_word_ids）")
    try:
        blob = load_token_blob(
            args.student_pt,
            image_key=args.student_image_key,
            text_key=args.student_text_key,
            image_mask_key=args.student_image_mask_key,
            text_mask_key=args.student_text_mask_key,
            word_ids_key=args.student_word_ids_key,
        )
    except (ValueError, FileNotFoundError) as exc:
        raise SystemExit(f"读取 --student-pt 失败：{exc}") from exc
    _check_frame(blob, "学生")
    _check_grid(blob, args.student_grid, "--student-grid", "学生")
    return blob


def _load_teacher(args):
    if not args.teacher_pt:
        raise SystemExit(
            "--teacher-pt 必填：教师 token blob，需含 teacher_image_tokens / "
            "teacher_text_tokens（可选 mask 与 teacher_word_ids）")
    try:
        blob = load_token_blob(
            args.teacher_pt,
            image_key=args.teacher_image_key,
            text_key=args.teacher_text_key,
            image_mask_key=args.teacher_image_mask_key,
            text_mask_key=args.teacher_text_mask_key,
            word_ids_key=args.teacher_word_ids_key,
        )
    except (ValueError, FileNotFoundError) as exc:
        raise SystemExit(f"读取 --teacher-pt 失败：{exc}") from exc
    _check_frame(blob, "教师")
    _check_grid(blob, args.teacher_grid, "--teacher-grid", "教师")
    return blob


def _identity_mode(student, teacher):
    return "word" if (student["word_ids"] is not None
                      and teacher["word_ids"] is not None) else "marginal"


def _word_width(*id_tensors):
    """两侧词序号的并集宽度 W = max(id)+1（缺词补零行）。"""
    top = -1
    for ids in id_tensors:
        if ids is None:
            continue
        v = torch.as_tensor(ids).long()
        keep = v[v >= 0]
        if int(keep.numel()):
            top = max(top, int(keep.max()))
    return top + 1 if top >= 0 else 1


def _pad_plan(plan, width):
    """把 ``[w,C]`` 计划补零到 ``[width,C]``。"""
    p = torch.as_tensor(plan).double()
    if int(p.size(0)) == int(width):
        return p
    out = torch.zeros(int(width), int(p.size(1)), dtype=p.dtype)
    out[:int(p.size(0))] = p
    return out


def _sinkhorn_kwargs(args):
    return {"eps": float(args.eps), "tau": float(args.tau), "iters": int(args.iters)}


def _norm_box(box):
    x0, y0, x1, y1 = [float(v) for v in box]
    if x1 < x0:
        x0, x1 = x1, x0
    if y1 < y0:
        y0, y1 = y1, y0
    return x0, y0, x1, y1


# ---------------------------------------------------------------------------
# L0：免对应（分布级）
# ---------------------------------------------------------------------------
def _cca_report(x, y, args, modes=4):
    """train 上拟合 ridge-CCA，held-out 上报 canonical correlation。"""
    n = int(x.size(0))
    if n < 5:
        raise SystemExit(f"L0 需要至少 5 个双侧有效样本，当前 {n}")
    train, val, test = deterministic_split(n, seed=args.seed)
    held = val if int(val.numel()) >= 5 else test
    if int(held.numel()) < 3:
        raise SystemExit(f"held-out 行数太少：{int(held.numel())}")
    mu_x = x[train].mean(dim=0)
    mu_y = y[train].mean(dim=0)
    xtr, ytr = x[train] - mu_x, y[train] - mu_y
    xev, yev = x[held] - mu_x, y[held] - mu_y
    model = fit_cca_rows(xtr, ytr, args.ridge)
    k = max(1, min(int(modes), int(model["s"].numel()), int(model["u"].size(1))))
    px, py = projections(model, k)
    corr = row_canonical_corr(xev, yev, px, py)
    return {
        "held_out_cca": [float(v) for v in corr],
        "fit_cca": [float(v) for v in model["s"][:k]],
        "rows": {"total": n, "train": int(train.numel()),
                 "held_out": int(held.numel()),
                 "dim": [int(x.size(1)), int(y.size(1))]},
        "ridge": float(args.ridge),
    }


def run_l0(student, args):
    """L0：token 集合的样本级核均值嵌入 + mean-pool 基线，各报 held-out CCA。"""
    n = int(student["image"].size(0))
    img, txt = [], []
    for i in range(n):
        it = select_tokens(student["image"][i], student["image_mask"][i],
                           dtype=None)
        tt = select_tokens(student["text"][i], student["text_mask"][i], dtype=None)
        if it.size(0) < 2 or tt.size(0) < 2:
            continue
        img.append(it)
        txt.append(tt)
    m = len(img)
    need = max(5, int(args.min_samples))
    if m < need:
        raise SystemExit(f"L0 需要至少 {need} 个双侧有效样本，当前 {m}")

    anc_i = anchor_points(img, args.anchors, seed=args.seed)
    anc_t = anchor_points(txt, args.anchors, seed=int(args.seed) + 1)
    bw_i = median_bandwidth(anc_i)
    bw_t = median_bandwidth(anc_t)
    f_i = set_kernel_features(img, anc_i, bw_i)
    f_t = set_kernel_features(txt, anc_t, bw_t)
    set_kernel = _cca_report(f_i, f_t, args)
    set_kernel.update({
        "kernel": "rbf_mean_embedding",
        "anchors": int(anc_i.size(0)),
        "bandwidth": {"image": bw_i, "text": bw_t},
    })

    pool_i = mean_pool_features(img)
    pool_t = mean_pool_features(txt)
    mean_pool = _cca_report(pool_i, pool_t, args)
    mean_pool["kernel"] = "mean_pool"

    return {
        "stage": "l0",
        "set_kernel": set_kernel,
        "mean_pool": mean_pool,
        "protocol_notes": {
            "samples": m,
            "skipped": n - m,
            "tokens_median": {
                "image": float(torch.tensor([s.size(0) for s in img]).median()),
                "text": float(torch.tensor([s.size(0) for s in txt]).median()),
            },
            "anchors_per_modality": True,
            "reading": "L0 只回答“token 集合是否携带身份信息”，不回答对应关系；"
                       "这里为 null 时 L1/L2 读数不可解释",
            "cca_caveat": "train 行数与特征维同量级时 held-out canonical correlation "
                          "不稳定，只能与 null 对照读取",
        },
        "boundary": BOUNDARY,
    }


# ---------------------------------------------------------------------------
# L1：教师锚定软对应（主口径）
# ---------------------------------------------------------------------------
def _sample_pair(student, teacher, i, cell_s, cell_t, args, identity, rotate_q=None):
    """单样本的两侧计划；返回 None 表示该样本某一侧有效 token 太少。"""
    tim, ttm = teacher["image_mask"][i], teacher["text_mask"][i]
    sim, stm = student["image_mask"][i], student["text_mask"][i]
    it = select_tokens(teacher["image"][i], tim)
    qt = select_tokens(teacher["text"][i], ttm)
    si = select_tokens(student["image"][i], sim)
    st = select_tokens(student["text"][i], stm)
    if min(it.size(0), qt.size(0), si.size(0), st.size(0)) < 2:
        return None
    c = int(args.coarse) * int(args.coarse)
    if identity == "word":
        wid_t = teacher["word_ids"][i][ttm]
        wid_s = student["word_ids"][i][stm]
        width = _word_width(wid_t, wid_s)
    else:
        wid_t, wid_s, width = None, None, 1
    if rotate_q is not None:
        st = st @ rotate_q
    p_t = token_plan(it, qt, cell_t[tim], c, wid_t, n_words=width,
                     **_sinkhorn_kwargs(args))
    p_s = token_plan(si, st, cell_s[sim], c, wid_s, n_words=width,
                     **_sinkhorn_kwargs(args))
    return {
        "plan_t": p_t,
        "plan_s": p_s,
        "width": width,
        "counts": {
            "teacher_image": int(it.size(0)),
            "teacher_text": int(qt.size(0)),
            "student_image": int(si.size(0)),
            "student_text": int(st.size(0)),
        },
    }


def _null_pack(cos_vals, top_vals, observed, permutations):
    d = _describe(cos_vals)
    return {
        "permutations": int(permutations),
        "cosine_mean": d["mean"],
        "cosine_p05": d["p05"],
        "cosine_p95": d["p95"],
        "cosine_effect": observed["cosine_mean"] - d["mean"],
        "top1_agree_mean": _nanmean(top_vals),
        "top1_agree_effect": observed["top1_agree_mean"] - _nanmean(top_vals),
    }


def run_l1(student, teacher, args):
    """L1：两侧独立解非平衡 OT，聚合到公共轴，报一致度 + 两个 null + 旋转检查。"""
    _check_pairs(student, teacher)
    n = int(student["image"].size(0))
    coeff = int(args.coarse)
    n_cells = coeff * coeff
    identity = _identity_mode(student, teacher)
    cell_s = grid_index((int(args.student_grid),) * 2, coeff)
    cell_t = grid_index((int(args.teacher_grid),) * 2, coeff)

    pairs, skipped = [], 0
    for i in range(n):
        r = _sample_pair(student, teacher, i, cell_s, cell_t, args, identity)
        if r is None:
            skipped += 1
            continue
        pairs.append((i, r))
    need = max(3, int(args.min_samples))
    if len(pairs) < need:
        raise SystemExit(
            f"L1 需要至少 {need} 个双侧有效样本（每侧 >=2 有效 token），当前 "
            f"{len(pairs)}（跳过 {skipped}）")
    if int(args.permutations) < 1:
        raise SystemExit("--permutations 必须 >= 1：L1 必须同时报 null 分位与效应量")

    width = max(r["width"] for _, r in pairs)
    m = len(pairs)
    plan_t = torch.zeros(m, width, n_cells, dtype=torch.float64)
    plan_s = torch.zeros(m, width, n_cells, dtype=torch.float64)
    conf = torch.zeros(m, width, dtype=torch.bool)
    dust_t, dust_s = [], []
    for k, (_, r) in enumerate(pairs):
        w = r["width"]
        plan_t[k, :w] = r["plan_t"]["plan"]
        plan_s[k, :w] = r["plan_s"]["plan"]
        conf[k, :w] = r["plan_t"]["dustbin"] <= float(args.confidence_dustbin)
        dust_t.append(r["plan_t"]["dustbin"])
        dust_s.append(r["plan_s"]["dustbin"])

    stats = plan_stats(plan_t, plan_s, conf)
    observed = {
        "cosine_mean": float(stats["cosine"].mean()),
        "cosine": _describe(stats["cosine"]),
        "top1_agree_mean": _nanmean(stats["top1_agree"]),
        "top1_agree": _describe(stats["top1_agree"]),
        "row_entropy_mean": float(stats["row_entropy"].mean()),
        "row_entropy": _describe(stats["row_entropy"]),
        "conf_words_mean": float(conf.double().sum(dim=1).mean()),
    }

    gen = torch.Generator(device="cpu").manual_seed(int(args.seed) + 7)
    null_a_cos, null_a_top, null_b_cos, null_b_top = [], [], [], []
    for _ in range(int(args.permutations)):
        shuffled = plan_s.clone()
        for k in range(m):
            shuffled[k] = plan_s[k][:, torch.randperm(n_cells, generator=gen)]
        s_a = plan_stats(plan_t, shuffled, conf)
        null_a_cos.append(float(s_a["cosine"].mean()))
        null_a_top.append(_nanmean(s_a["top1_agree"]))
        perm = torch.randperm(m, generator=gen)
        s_b = plan_stats(plan_t, plan_s[perm], conf)
        null_b_cos.append(float(s_b["cosine"].mean()))
        null_b_top.append(_nanmean(s_b["top1_agree"]))

    rotation = None
    if bool(args.rotation_check):
        rotation = _rotation_check(student, teacher, pairs, plan_t, conf, cell_s,
                                   cell_t, args, identity)

    counts = [r["counts"] for _, r in pairs]
    notes = {
        "identity_mode": identity,
        "identity_axis": (
            "word：两侧 *_word_ids 都给出，按同一条 caption 的词序号并集对齐"
            if identity == "word" else
            "marginal：至少一侧缺 *_word_ids，只比较沿文本轴边缘化后的胞元质量"),
        "W_max": width,
        "W_per_sample": [int(r["width"]) for _, r in pairs],
        "W_union_missing": int(sum(1 for _, r in pairs if r["width"] < width)),
        "coarse": coeff,
        "n_cells": n_cells,
        "grids": {"teacher": [int(args.teacher_grid)] * 2,
                  "student": [int(args.student_grid)] * 2},
        "samples": m,
        "skipped_samples": skipped,
        "tokens_median": {
            k: float(torch.tensor([c[k] for c in counts]).median())
            for k in ("teacher_image", "teacher_text", "student_image", "student_text")
        },
        "dustbin_mean": {
            "teacher": float(torch.cat(dust_t).mean()),
            "student": float(torch.cat(dust_s).mean()),
        },
        "dustbin_note": MASS_NOTE,
        "conf_dustbin": float(args.confidence_dustbin),
        "sinkhorn": _sinkhorn_kwargs(args),
    }
    return {
        "stage": "l1",
        "identity_mode": identity,
        "plan_shape": [m, width, n_cells],
        "observed": observed,
        "null_a_cell_permutation": _null_pack(
            null_a_cos, null_a_top, observed, args.permutations),
        "null_b_cross_sample": _null_pack(
            null_b_cos, null_b_top, observed, args.permutations),
        "rotation": rotation,
        "protocol_notes": notes,
        "boundary": BOUNDARY,
    }


def _rotation_check(student, teacher, pairs, plan_t, conf, cell_s, cell_t, args,
                    identity):
    """单侧正交旋转学生文本后重算计划：口径若对相对帧敏感，cosine 应明显下降。

    对照取**同一子集**的未旋转计划（即主口径已算出的 ``plan_s`` 行），因此两者只差
    一个 ``Q``；``Q`` 由 ``torch.linalg.qr`` 生成，正交性缺陷一并报出。
    """
    m = len(pairs)
    width = int(plan_t.size(1))
    k = max(1, min(int(args.rotation_samples), m))
    gen = torch.Generator(device="cpu").manual_seed(int(args.seed) + 31)
    idx = torch.randperm(m, generator=gen)[:k].sort().values.tolist()
    d = int(student["text"].size(2))
    rot_cos, unrot_cos, defects = [], [], []
    for t in idx:
        i, r = pairs[t]
        q, _ = torch.linalg.qr(torch.randn(d, d, generator=gen, dtype=torch.float64))
        rr = _sample_pair(student, teacher, i, cell_s, cell_t, args, identity,
                          rotate_q=q)
        if rr is None:
            continue
        s_rot = _pad_plan(rr["plan_s"]["plan"], width).unsqueeze(0)
        s_un = _pad_plan(r["plan_s"]["plan"], width).unsqueeze(0)
        rot_cos.append(float(plan_stats(
            plan_t[t:t + 1], s_rot, conf[t:t + 1])["cosine"]))
        unrot_cos.append(float(plan_stats(
            plan_t[t:t + 1], s_un, conf[t:t + 1])["cosine"]))
        defects.append(float((q.t() @ q - torch.eye(d, dtype=q.dtype)).norm()
                             / math.sqrt(d)))
    rot_m = _nanmean(rot_cos)
    unrot_m = _nanmean(unrot_cos)
    drop = unrot_m - rot_m
    return {
        "samples": len(rot_cos),
        "rotated_cosine_mean": rot_m,
        "unrotated_cosine_mean": unrot_m,
        "relative_drop": drop / max(abs(unrot_m), 1e-12),
        "rotation_defect": _nanmean(defects),
        "depth_sensitive": bool(rot_m < 0.5 * unrot_m),
        "note": "两侧同时旋转时计划不变（全局规范不可辨识）；只旋转学生文本改变的"
                "是相对帧，显著下降说明该口径能看见相对帧缺陷",
    }


# ---------------------------------------------------------------------------
# L2：弱真值校准
# ---------------------------------------------------------------------------
def _load_boxes(path):
    p = Path(path)
    if not p.exists():
        raise SystemExit(f"--boxes-json 不存在：{p}")
    try:
        raw = json.loads(p.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise SystemExit(f"{p} 不是合法 JSON：{exc}") from exc
    if not isinstance(raw, list) or not raw:
        raise SystemExit(f"{p} 需要非空 list，元素含 sample/word_start/word_end/box")
    out = []
    for k, e in enumerate(raw):
        if not isinstance(e, dict):
            raise SystemExit(f"{p} 第 {k} 项不是 dict")
        for key in ("sample", "word_start", "word_end", "box"):
            if key not in e:
                raise SystemExit(f"{p} 第 {k} 项缺键 {key}")
        box = [float(v) for v in e["box"]]
        if len(box) != 4:
            raise SystemExit(f"{p} 第 {k} 项 box 需要 4 个归一化坐标")
        item = {"sample": int(e["sample"]), "word_start": int(e["word_start"]),
                "word_end": int(e["word_end"]), "box": box}
        if e.get("box_q") is not None:
            q = [float(v) for v in e["box_q"]]
            if len(q) != 4:
                raise SystemExit(f"{p} 第 {k} 项 box_q 需要 4 个归一化坐标")
            item["box_q"] = q
        out.append(item)
    return out


def _teacher_plan_only(teacher, i, cell_t, coeff, args):
    """只算教师侧计划（L2 只用教师计划定标，不看学生侧）。"""
    tim, ttm = teacher["image_mask"][i], teacher["text_mask"][i]
    it = select_tokens(teacher["image"][i], tim)
    qt = select_tokens(teacher["text"][i], ttm)
    if min(it.size(0), qt.size(0)) < 2:
        raise SystemExit(
            f"教师样本 {i} 有效 token 不足（图像 {it.size(0)}，文本 {qt.size(0)}）")
    ids = teacher["word_ids"][i][ttm]
    width = _word_width(ids)
    return token_plan(it, qt, cell_t[tim], int(coeff) ** 2, ids, n_words=width,
                      **_sinkhorn_kwargs(args))


def run_l2(student, teacher, args, boxes=None):
    """L2：短语 span → box 的弱真值校准（仅在 word 口径可用）。"""
    identity = _identity_mode(student, teacher)
    if identity != "word":
        raise SystemExit(
            "L2 只在 word 口径可用：两侧都需要 *_word_ids 才能把短语 span 落到词轴。"
            "当前至少一侧缺词序号，marginal 口径只比较边缘化质量，无法与 span 对齐")
    if boxes is None:
        if not args.boxes_json:
            raise SystemExit(
                "--boxes-json 必填（l2）：list[{sample,word_start,word_end,box[,box_q]}]")
        boxes = _load_boxes(args.boxes_json)
    _check_pairs(student, teacher)
    if int(args.random_boxes) < 1:
        raise SystemExit("--random-boxes 必须 >= 1：L2 必须报同尺寸随机框的 p95 与均值")
    coeff = int(args.coarse)
    cell_t = grid_index((int(args.teacher_grid),) * 2, coeff)
    xy = cell_centers(coeff)
    n = int(teacher["image"].size(0))
    gen = torch.Generator(device="cpu").manual_seed(int(args.seed) + 101)

    cache = {}
    in_box, in_q, top1 = [], [], []
    per_entry = []
    null_means, null_p95s, all_null = [], [], []
    for j, e in enumerate(boxes):
        s = int(e["sample"])
        if not 0 <= s < n:
            raise SystemExit(f"boxes 第 {j} 项 sample={s} 超出 [0,{n})")
        if s not in cache:
            cache[s] = _teacher_plan_only(teacher, s, cell_t, coeff, args)
        plan = cache[s]["plan"]
        rows = list(range(int(e["word_start"]), int(e["word_end"])))
        if not rows:
            raise SystemExit(f"boxes 第 {j} 项 span 为空（word_start >= word_end）")
        if max(rows) >= int(plan.size(0)):
            raise SystemExit(
                f"boxes 第 {j} 项 span 超出教师词轴：word_end={max(rows) + 1} > "
                f"W={int(plan.size(0))}")
        sel = plan[rows]
        x0, y0, x1, y1 = _norm_box(e["box"])
        m_in = float(box_mass(sel, xy, [x0, y0, x1, y1]).mean())
        in_box.append(m_in)
        centers = xy[sel.argmax(dim=1)]
        inside = ((centers[:, 0] >= x0) & (centers[:, 0] <= x1)
                  & (centers[:, 1] >= y0) & (centers[:, 1] <= y1))
        top1.append(float(inside.double().mean()))
        m_q = None
        if e.get("box_q") is not None:
            m_q = float(box_mass(sel, xy, e["box_q"]).mean())
            in_q.append(m_q)

        w, h = x1 - x0, y1 - y0
        vals = []
        for _ in range(int(args.random_boxes)):
            rx = float(torch.rand((), generator=gen)) * max(0.0, 1.0 - w)
            ry = float(torch.rand((), generator=gen)) * max(0.0, 1.0 - h)
            vals.append(float(box_mass(sel, xy, [rx, ry, rx + w, ry + h]).mean()))
        vt = torch.tensor(vals, dtype=torch.float64)
        null_means.append(float(vt.mean()))
        null_p95s.append(float(torch.quantile(vt, 0.95)))
        all_null.append(vt)
        per_entry.append({
            "sample": s, "word_start": int(e["word_start"]),
            "word_end": int(e["word_end"]), "box": [x0, y0, x1, y1],
            "in_box_mass": m_in, "in_box_q_mass": m_q,
            "top1_in_box": top1[-1],
            "random_box_mean": null_means[-1], "random_box_p95": null_p95s[-1],
            "span_words": len(rows),
        })

    in_mean = _mean(in_box)
    q_mean = _mean(in_q) if in_q else None
    null_mean = _mean(null_means)
    null_p95 = _mean(null_p95s)
    pooled_p95 = float(torch.quantile(torch.cat(all_null), 0.95))
    reasons = []
    ok_null = in_mean > null_p95
    if not ok_null:
        reasons.append(
            f"in_box_mass_mean({in_mean:.4f}) <= 同尺寸随机框 p95({null_p95:.4f})")
    ok_q = True
    if q_mean is not None:
        ok_q = in_mean > q_mean
        if not ok_q:
            reasons.append(
                f"in_box_mass_mean({in_mean:.4f}) <= q-box 均值({q_mean:.4f})")
    valid = bool(ok_null and ok_q)
    return {
        "stage": "l2",
        "identity_mode": identity,
        "entries": len(boxes),
        "in_box_mass_mean": in_mean,
        "in_box_q_mean": q_mean,
        "top1_in_box_mean": _mean(top1),
        "null_random": {
            "boxes": int(args.random_boxes),
            "mean": null_mean,
            "p95": null_p95,
            "pooled_p95": pooled_p95,
            "note": "同尺寸随机框；因计划在胞元上是离散质量，随机框整格命中即得 1，"
                    "p95 取逐条目 5/95 分位后再跨条目平均",
        },
        "protocol_valid": valid,
        "valid": valid,
        "reasons": reasons if reasons else ["all_evaluated_criteria_met"],
        "criteria_evaluated": ["in_box_mass_mean > null_p95",
                               "in_box_mass_mean > in_box_q_mean"],
        "criteria_not_evaluated": [
            "§2.2.116 第 (iii) 条：两种教师分辨率下计划一致性超过阈值（需第二份教师 blob）"],
        "per_entry": per_entry,
        "protocol_notes": {
            "coarse": coeff,
            "n_cells": coeff * coeff,
            "teacher_grid": [int(args.teacher_grid)] * 2,
            "word_axis": "教师 *_word_ids，span 为半开区间 [word_start, word_end)",
            "sinkhorn": _sinkhorn_kwargs(args),
        },
        "boundary": BOUNDARY,
    }


# ---------------------------------------------------------------------------
# 合成数据（仅 --self-test 使用，全部在内存里）
# ---------------------------------------------------------------------------
def _test_args(args, **over):
    ns = argparse.Namespace(**vars(args))
    for k, v in over.items():
        setattr(ns, k, v)
    return ns


def _synth_basis(count, dim, seed):
    gen = torch.Generator(device="cpu").manual_seed(int(seed))
    b = torch.randn(int(count), int(dim), generator=gen, dtype=torch.float64)
    return b / b.norm(dim=1, keepdim=True).clamp_min(1e-12)


def _synth_cells(gen, coarse, n_words):
    """词序号 → 胞元：词 0/1 水平相邻（便于 L2 用最小框），其余互不重复。"""
    c = int(coarse)
    n_cells = c * c
    if not 1 <= int(n_words) <= n_cells:
        raise ValueError(f"n_words={n_words} not in [1,{n_cells}]")
    row = int(torch.randint(0, c, (1,), generator=gen))
    col = int(torch.randint(0, max(1, c - 1), (1,), generator=gen))
    picked = [row * c + col, row * c + col + 1]
    for v in torch.randperm(n_cells, generator=gen).tolist():
        if len(picked) >= int(n_words):
            break
        if v not in picked:
            picked.append(v)
    return torch.tensor(picked[:int(n_words)], dtype=torch.long)


def _synth_image(grid, coarse, cells, basis, bg, noise, gen):
    """``grid×grid`` patch：活跃胞元放该胞元的概念方向，其余放背景方向。"""
    h = int(grid)
    cell_of_patch = grid_index((h, h), coarse)
    tok = bg.unsqueeze(0).repeat(h * h, 1)
    active = torch.isin(cell_of_patch, cells)
    tok[active] = basis[cell_of_patch[active]]
    tok = tok + float(noise) * torch.randn(tok.shape, generator=gen, dtype=tok.dtype)
    return (tok / tok.norm(dim=1, keepdim=True).clamp_min(1e-12)).float()


def _synth_text(dirs, tpw, noise, gen):
    """每个词重复 ``tpw`` 个 token（同词不同噪声），词序号即行序号 // tpw。"""
    rows, ids = [], []
    dim = int(dirs.size(1))
    for w in range(int(dirs.size(0))):
        for _ in range(int(tpw)):
            v = dirs[w] + float(noise) * torch.randn(dim, generator=gen, dtype=dirs.dtype)
            rows.append(v / v.norm().clamp_min(1e-12))
            ids.append(w)
    return torch.stack(rows).float(), torch.tensor(ids, dtype=torch.long)


def _synth_blobs(*, n=32, dim=48, coarse=4, teacher_grid=14, student_grid=32,
                 words=5, teacher_tpw=1, student_tpw=2, noise=0.07,
                 independent=False, unrelated=0, seed=11):
    """合成一对学生/教师 blob：同一样本的词与图像胞元由同一组潜方向生成。

    ``independent=True`` 时，教师与学生的文本词→胞元映射各自独立随机（图像保持不变），
    用来模拟"文本表示与自身图像区域无关"。``unrelated>0`` 时追加与图像完全无关的随机
    方向词，用于 dustbin 检查。
    """
    n_cells = int(coarse) ** 2
    basis = _synth_basis(n_cells, dim, seed)
    extra = _synth_basis(max(int(unrelated), 1), dim, seed + 900)
    bg = _synth_basis(1, dim, seed + 300)[0]
    gen = torch.Generator(device="cpu").manual_seed(int(seed) + 1)

    img_t, img_s, txt_t, txt_s, id_t, id_s, cells_all = [], [], [], [], [], [], []
    for _ in range(int(n)):
        cells_img = _synth_cells(gen, coarse, words)
        cells_txt_t = _synth_cells(gen, coarse, words) if independent else cells_img
        cells_txt_s = _synth_cells(gen, coarse, words) if independent else cells_img
        cells_all.append(cells_img)
        dirs_t = basis[cells_txt_t]
        dirs_s = basis[cells_txt_s]
        if int(unrelated) > 0:
            dirs_t = torch.cat([dirs_t, extra[:int(unrelated)]])
            dirs_s = torch.cat([dirs_s, extra[:int(unrelated)]])
        img_t.append(_synth_image(teacher_grid, coarse, cells_img, basis, bg, noise, gen))
        img_s.append(_synth_image(student_grid, coarse, cells_img, basis, bg, noise, gen))
        x, w = _synth_text(dirs_t, teacher_tpw, noise, gen)
        txt_t.append(x)
        id_t.append(w)
        x, w = _synth_text(dirs_s, student_tpw, noise, gen)
        txt_s.append(x)
        id_s.append(w)

    student = {
        "image": torch.stack(img_s),
        "text": torch.stack(txt_s),
        "image_mask": torch.ones(len(img_s), int(student_grid) ** 2, dtype=torch.bool),
        "text_mask": torch.ones(len(txt_s), int(txt_s[0].size(0)), dtype=torch.bool),
        "word_ids": torch.stack(id_s),
    }
    teacher = {
        "image": torch.stack(img_t),
        "text": torch.stack(txt_t),
        "image_mask": torch.ones(len(img_t), int(teacher_grid) ** 2, dtype=torch.bool),
        "text_mask": torch.ones(len(txt_t), int(txt_t[0].size(0)), dtype=torch.bool),
        "word_ids": torch.stack(id_t),
    }
    return student, teacher, cells_all


def _box_around(center, half):
    x, y = float(center[0]), float(center[1])
    return [x - half, y - half, x + half, y + half]


# ---------------------------------------------------------------------------
# --self-test
# ---------------------------------------------------------------------------
def _self_test(args):
    """在内存里生成合成数据并断言口径的 8 条基本性质；返回进程退出码。"""
    t0 = time.time()
    fast = _test_args(args, permutations=min(int(args.permutations), 30),
                      rotation_samples=8)
    rows = []

    def check(name, ok, detail):
        rows.append(bool(ok))
        print(f"[{'PASS' if ok else 'FAIL'}] {name}: {detail}")

    # 1) 对齐数据：同一潜变量的两侧计划应高度一致
    st_a, te_a, cells_a = _synth_blobs(seed=11)
    out_a = run_l1(st_a, te_a, fast)
    cos_a = out_a["observed"]["cosine_mean"]
    top1_a = out_a["observed"]["top1_agree_mean"]
    ent_a = out_a["observed"]["row_entropy_mean"]
    check("1 对齐数据 plan cosine > 0.9", cos_a > 0.9,
          f"cosine_mean={cos_a:.4f} top1_agree={top1_a:.3f} row_entropy={ent_a:.3f} "
          f"nullA_p95={out_a['null_a_cell_permutation']['cosine_p95']:.3f}")

    # 2) 独立数据：读数应落在 null 的 95 分位内（两个 null 取较宽者）
    st_i, te_i, _ = _synth_blobs(independent=True, seed=11)
    out_i = run_l1(st_i, te_i, fast)
    cos_i = out_i["observed"]["cosine_mean"]
    na_i = out_i["null_a_cell_permutation"]
    nb_i = out_i["null_b_cross_sample"]
    p95_i = max(na_i["cosine_p95"], nb_i["cosine_p95"])
    check("2 独立数据 cosine 落在 null 95 分位内", cos_i <= p95_i,
          f"cosine_mean={cos_i:.4f} nullA_p95={na_i['cosine_p95']:.4f} "
          f"nullB_p95={nb_i['cosine_p95']:.4f} "
          f"effect={na_i['cosine_effect']:+.4f}")

    # 3) 相对帧：单侧正交旋转应使 cosine 显著下降
    rot = out_a["rotation"]
    rot_m, unrot_m = rot["rotated_cosine_mean"], rot["unrotated_cosine_mean"]
    check("3 单侧正交旋转使 cosine 显著下降", rot_m < 0.5 * unrot_m,
          f"rotated={rot_m:.4f} unrotated={unrot_m:.4f} "
          f"drop={rot['relative_drop']:.3f} qr_defect={rot['rotation_defect']:.2e}")

    # 4) dustbin：无关词应显著高于相关词
    st_u, te_u, _ = _synth_blobs(words=8, unrelated=2, seed=13)
    cell_t = grid_index((int(fast.teacher_grid),) * 2, int(fast.coarse))
    dust = _teacher_plan_only(te_u, 0, cell_t, int(fast.coarse), fast)["dustbin"]
    rel, unrel = float(dust[:8].mean()), float(dust[8:].mean())
    check("4 无关词 dustbin 显著高于相关词", unrel > 1.2 * rel,
          f"related_dustbin={rel:.4f} unrelated_dustbin={unrel:.4f} "
          f"ratio={unrel / max(rel, 1e-12):.2f}")

    # 5) 不等基数：P=196 vs 1024、L=16 vs 32 必须跑通
    st_c, te_c, _ = _synth_blobs(words=16, teacher_tpw=1, student_tpw=2, seed=17)
    fast_c = _test_args(fast, teacher_grid=14, student_grid=32)
    out_c = run_l1(st_c, te_c, fast_c)
    shape_c = out_c["plan_shape"]
    ok_c = (int(te_c["image"].size(1)) == 196 and int(st_c["image"].size(1)) == 1024
            and int(te_c["text"].size(1)) == 16 and int(st_c["text"].size(1)) == 32
            and shape_c[1] == 16)
    check("5 不等基数 P=196/1024、L=16/32 跑通", ok_c,
          f"shape(plan)={tuple(shape_c)} cosine_mean={out_c['observed']['cosine_mean']:.4f}"
          f" dustbin(t/s)={out_c['protocol_notes']['dustbin_mean']['teacher']:.4f}/"
          f"{out_c['protocol_notes']['dustbin_mean']['student']:.4f}")

    # 6) marginal 模式：缺 word id 时必须降级并写 identity_mode
    st_m = dict(st_a)
    te_m = dict(te_a)
    st_m["word_ids"] = None
    te_m["word_ids"] = None
    out_m = run_l1(st_m, te_m, fast)
    check("6 marginal 模式可跑且写 identity_mode",
          out_m["identity_mode"] == "marginal" and out_m["plan_shape"][1] == 1,
          f"identity_mode={out_m['identity_mode']} plan_shape={tuple(out_m['plan_shape'])}"
          f" cosine_mean={out_m['observed']['cosine_mean']:.4f}")

    # 7) L2：p 框内质量应高于 q 框与同尺寸随机框
    cen = cell_centers(int(fast.coarse))
    entries = []
    for s in range(min(8, len(cells_a))):
        cells = cells_a[s]
        q_cell = next(c for c in range(int(fast.coarse) ** 2)
                      if c not in (int(cells[0]), int(cells[1])))
        for w in (0, 1):
            entries.append({
                "sample": s, "word_start": w, "word_end": w + 1,
                "box": _box_around(cen[int(cells[w])], 0.0625),
                "box_q": _box_around(cen[q_cell], 0.0625),
            })
    out_l2 = run_l2(st_a, te_a, fast, boxes=entries)
    check("7 L2 p 框质量 > q 框与随机框", bool(out_l2["protocol_valid"]),
          f"in_box={out_l2['in_box_mass_mean']:.4f} q_box={out_l2['in_box_q_mean']:.4f} "
          f"random_p95={out_l2['null_random']['p95']:.4f} "
          f"top1_in_box={out_l2['top1_in_box_mean']:.3f} reasons={out_l2['reasons']}")

    # 8) L0：相关集合的 held-out CCA 应高于独立集合（行数取 48，保证 CCA 可估）
    fast_l0 = _test_args(fast, anchors=64)
    st_l0a, _, _ = _synth_blobs(n=48, seed=11)
    st_l0i, _, _ = _synth_blobs(n=48, independent=True, seed=11)
    l0_a = run_l0(st_l0a, fast_l0)
    l0_i = run_l0(st_l0i, fast_l0)
    cca_a = l0_a["set_kernel"]["held_out_cca"][0]
    cca_i = l0_i["set_kernel"]["held_out_cca"][0]
    pool_a = l0_a["mean_pool"]["held_out_cca"][0]
    pool_i = l0_i["mean_pool"]["held_out_cca"][0]
    check("8 L0 相关集合 held-out CCA > 独立集合", cca_a > cca_i + 0.2,
          f"set_kernel: aligned={cca_a:.4f} independent={cca_i:.4f}; "
          f"mean_pool: aligned={pool_a:.4f} independent={pool_i:.4f}")

    elapsed = time.time() - t0
    passed = all(rows)
    print(f"self-test: {sum(rows)}/{len(rows)} passed in {elapsed:.1f}s")
    if passed:
        print("SELF-TEST PASS")
        return 0
    print("SELF-TEST FAIL")
    return 1


# ---------------------------------------------------------------------------
def _fmt(value, digits=3):
    return "n/a" if value is None else f"{float(value):.{digits}f}"


def _headline(result, out):
    stage = result.get("stage")
    if stage == "l0":
        sk = result["set_kernel"]["held_out_cca"][0]
        mp = result["mean_pool"]["held_out_cca"][0]
        return f"L0 set_kernel cca1={sk:.3f} mean_pool cca1={mp:.3f} -> {out}"
    if stage == "l1":
        obs = result["observed"]
        na = result["null_a_cell_permutation"]
        return (f"L1 mode={result['identity_mode']} cosine={obs['cosine_mean']:.3f} "
                f"(nullA_p95={na['cosine_p95']:.3f}) "
                f"top1={obs['top1_agree_mean']:.3f} -> {out}")
    return (f"L2 in_box={result['in_box_mass_mean']:.3f} "
            f"q={_fmt(result['in_box_q_mean'])} "
            f"null_p95={result['null_random']['p95']:.3f} "
            f"valid={result['valid']} -> {out}")


def main(argv=None):
    args = parse_args(argv)
    if args.self_test:
        return _self_test(args)
    if not args.output:
        raise SystemExit("--output 必填：结果 JSON 路径（--self-test 时才可省略）")
    if args.stage == "l0":
        result = run_l0(_load_student(args), args)
    elif args.stage == "l1":
        result = run_l1(_load_student(args), _load_teacher(args), args)
    else:
        result = run_l2(_load_student(args), _load_teacher(args), args)
    out = Path(args.output)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(_finite(result), indent=2, ensure_ascii=False),
                   encoding="utf-8")
    print(_headline(result, out))
    return 0


if __name__ == "__main__":
    sys.exit(main())
