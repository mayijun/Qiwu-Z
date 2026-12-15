"""跨模态线性帧的**标定成本**、方向稳定性与协议依赖（只读，可复用）。

为什么需要它：`experiments/2026-12-15_c536-text-nomask-100/` 证明，在
no-mask 读出下用 fit 行拟合一个线性帧（CCA），可以把留出行的配对 top-1 从
chance 抬到 24–27%。但“帧需要多少配对标定行、它是不是一个稳定对象、换读出
协议是否还能用”都没有回答，而这三件事决定帧能否作为**可部署部件**。

本模块只做有限样本线性代数与检索读数，不训练、不改模型状态、不声称语义。

可复用性（按仓库 `dev/` 准入规则的两条要求）：

(a) 分析对象与口径：任意两模态的成对行特征 ``[N,d]``（fit 行 + 留出 eval 行），
    口径由参数选择——帧族（raw/center/diag/whiten/正交 Procrustes/CCA/单侧
    ridge/能量截断）由 ``classes`` 决定，标定行预算由 ``ns`` 决定，秩由 ``ks``
    决定，随机重复由 ``reps`` 决定。没有绑定任何 run、ckpt、层名或维度。
(b) 为什么现有入口不够：`dev/probe.py cross_modal_frame` 只有 cca/ridge 两档且
    是 CLI，无法回答“非配对变换贡献为零”“标定行剂量”“半行方向稳定性”
    “配对置换零分布”“协议迁移”“能量截断后是否还能拟合”这六个问题；
    `dev/common/gauge.py` 是**逐 ckpt 帧对象**（估计 + 摘要），
    `dev/common/retrieval_geometry.py` 是**非配对变换 + 检索指标**，
    两者都没有把它们组合成“帧族 × 预算 × 稳定性”的对照。这里只组合它们，
    不复制实现。

用法（薄入口见 `experiments/*/scripts/*.py`）::

    from dev.common.frame_calibration import ladder, calibration_dose, subspace_stability
"""
from __future__ import annotations

import math

import torch

from dev.common.cca import fit_cca_rows, orthogonal_procrustes, projections
from dev.common.retrieval_geometry import (
    apply_transform,
    cosine_scores,
    fit_transform,
    retrieval_metrics,
)

_TINY = 1e-12


def _as(x) -> torch.Tensor:
    return x.detach().to(device="cpu", dtype=torch.float64)


def frame_metrics(image_rows, text_rows) -> dict:
    """配对实例检索读数（对角线为正例）；返回 i2t/t2i 的 top1/MRR/中位秩。"""
    s = cosine_scores(_as(image_rows), _as(text_rows))
    m = retrieval_metrics(s, include_ranks=False)
    return {
        side: {
            "top1": round(float(m[side]["top1"]), 4),
            "top5": round(float(m[side]["top5"]), 4),
            "mrr": round(float(m[side]["mrr"]), 4),
            "median_rank": round(float(m[side]["median_rank"]), 1),
        }
        for side in ("i2t", "t2i")
    } | {"chance_top1": round(float(m["chance_top1"]), 5)}


def fit_cca_frame(fit_image, fit_text, k: int, ridge: float = 1e-3) -> dict:
    """在 fit 行上拟合 ridge-CCA 双侧线性帧（均值 + 两侧投影）。"""
    xi, xt = _as(fit_image), _as(fit_text)
    mx, my = xi.mean(0, keepdim=True), xt.mean(0, keepdim=True)
    model = fit_cca_rows(xi - mx, xt - my, float(ridge))
    kk = max(1, min(int(k), int(xi.size(1)), int(xt.size(1))))
    px, py = projections(model, kk)
    return {"mx": mx, "my": my, "px": px, "py": py, "sv": model["s"][:kk].clone(),
            "k": kk, "ridge": float(ridge), "n_fit": int(xi.size(0))}


def apply_cca_frame(frame: dict, image_rows, text_rows):
    xi, xt = _as(image_rows), _as(text_rows)
    return (xi - frame["mx"]) @ frame["px"], (xt - frame["my"]) @ frame["py"]


def fit_orthogonal_frame(fit_image, fit_text) -> dict:
    """正交 Procrustes 帧：``R = polar(Xc^T Yc)``，作用在图像侧。"""
    xi, xt = _as(fit_image), _as(fit_text)
    mx, my = xi.mean(0, keepdim=True), xt.mean(0, keepdim=True)
    cxy = (xi - mx).t() @ (xt - my) / max(1, int(xi.size(0)))
    r, _rank, s = orthogonal_procrustes(cxy, int(cxy.size(0)))
    return {"mx": mx, "my": my, "R": r, "sv": s, "n_fit": int(xi.size(0))}


def apply_orthogonal_frame(frame: dict, image_rows, text_rows):
    xi, xt = _as(image_rows), _as(text_rows)
    return (xi - frame["mx"]) @ frame["R"], xt - frame["my"]


def fit_ridge_frame(fit_image, fit_text, ridge: float = 1e-3) -> dict:
    """单侧线性帧：标准化后 ``text -> image`` 的最小二乘映射。"""
    xi, xt = _as(fit_image), _as(fit_text)
    mx, my = xi.mean(0, keepdim=True), xt.mean(0, keepdim=True)
    sx, st = xi.std(0, keepdim=True).clamp_min(1e-6), xt.std(0, keepdim=True).clamp_min(1e-6)
    a, b = (xi - mx) / sx, (xt - my) / st
    gram = b.t() @ b
    lam = float(ridge) * float(torch.diagonal(gram).mean())
    w = torch.linalg.solve(gram + lam * torch.eye(gram.size(0), dtype=gram.dtype), b.t() @ a)
    return {"mx": mx, "my": my, "sx": sx, "sy": st, "w": w}


def apply_ridge_frame(frame: dict, image_rows, text_rows):
    xi, xt = _as(image_rows), _as(text_rows)
    return (xi - frame["mx"]) / frame["sx"], ((xt - frame["my"]) / frame["sy"]) @ frame["w"]


def unpaired_ladder(fit_image, fit_text, eval_image, eval_text, *, ridge: float = 1e-3,
                    classes=("raw", "center", "diag", "whiten", "shr50")) -> dict:
    """非配对变换的阶梯：只用各模态自己的 fit 统计量，不需要配对。

    若这一档就能抬检索，则“帧”其实是各向异性修正，部署时不需要配对数据。
    """
    specs = {"raw": {"kind": "raw"}, "center": {"kind": "center"}, "diag": {"kind": "diag"},
             "whiten": {"kind": "shrink", "gamma": 0.0},
             "shr50": {"kind": "shrink", "gamma": 0.5}}
    out = {}
    for name in classes:
        spec = specs[name]
        pi = fit_transform(fit_image, spec, ridge=ridge)
        pt = fit_transform(fit_text, spec, ridge=ridge)
        out[name] = frame_metrics(apply_transform(eval_image, pi), apply_transform(eval_text, pt))
    return out


def ladder(fit_image, fit_text, eval_image, eval_text, *, ks=(2, 4, 8, 16, 32, 64, 128, 256),
           ridge: float = 1e-3) -> dict:
    """一整套对照：非配对阶梯 + 正交帧（原坐标/白化坐标）+ CCA 秩剂量 + 单侧 ridge。"""
    out = {"n_fit": int(_as(fit_image).size(0)), "n_eval": int(_as(eval_image).size(0))}
    out.update(unpaired_ladder(fit_image, fit_text, eval_image, eval_text, ridge=ridge))

    fr = fit_orthogonal_frame(fit_image, fit_text)
    out["procrustes_raw"] = frame_metrics(*apply_orthogonal_frame(fr, eval_image, eval_text))

    spec = {"kind": "shrink", "gamma": 0.0}
    pi = fit_transform(fit_image, spec, ridge=ridge)
    pt = fit_transform(fit_text, spec, ridge=ridge)
    wfi, wft = apply_transform(fit_image, pi), apply_transform(fit_text, pt)
    wei, wet = apply_transform(eval_image, pi), apply_transform(eval_text, pt)
    frw = fit_orthogonal_frame(wfi, wft)
    out["procrustes_whiten"] = frame_metrics(*apply_orthogonal_frame(frw, wei, wet))

    for k in ks:
        frame = fit_cca_frame(fit_image, fit_text, k, ridge)
        out[f"cca_k{k}"] = frame_metrics(*apply_cca_frame(frame, eval_image, eval_text))

    rr = fit_ridge_frame(fit_image, fit_text, ridge)
    out["ridge_one_sided"] = frame_metrics(*apply_ridge_frame(rr, eval_image, eval_text))
    return out


def calibration_dose(fit_image, fit_text, eval_image, eval_text, *, ks=(16, 32, 64),
                     ns=(32, 64, 128, 256, 512, 1024, 2048, 4096), reps: int = 3,
                     ridge: float = 1e-3, seed: int = 0) -> dict:
    """标定行预算剂量：每个 n 有放回地抽 ``reps`` 次 fit 子集，报 top1 的均值/极值。"""
    xi, xt = _as(fit_image), _as(fit_text)
    n_all = int(xi.size(0))
    out = {}
    for k in ks:
        rows = []
        for n in ns:
            if int(n) > n_all:
                continue
            vals = []
            for r in range(int(reps)):
                g = torch.Generator().manual_seed(int(seed) + 1000 * int(k) + r)
                idx = torch.randperm(n_all, generator=g)[: int(n)]
                frame = fit_cca_frame(xi[idx], xt[idx], k, ridge)
                vals.append(frame_metrics(*apply_cca_frame(frame, eval_image, eval_text)))
            i2t = torch.tensor([v["i2t"]["top1"] for v in vals], dtype=torch.float64)
            rows.append({"n": int(n), "reps": int(reps),
                         "i2t_top1_mean": round(float(i2t.mean()), 4),
                         "i2t_top1_min": round(float(i2t.min()), 4),
                         "i2t_top1_max": round(float(i2t.max()), 4),
                         "t2i_top1_mean": round(
                             sum(v["t2i"]["top1"] for v in vals) / len(vals), 4),
                         "i2t_mrr_mean": round(sum(v["i2t"]["mrr"] for v in vals) / len(vals), 4)})
        out[f"cca_k{k}"] = rows
    return out


def principal_angles_deg(q1, q2) -> list[float]:
    a, _ = torch.linalg.qr(_as(q1))
    b, _ = torch.linalg.qr(_as(q2))
    c = torch.linalg.svdvals(a.t() @ b).clamp(-1.0, 1.0)
    return [float(v) for v in torch.rad2deg(torch.acos(c))]


def subspace_stability(fit_image, fit_text, *, ks=(8, 16, 32, 64), seed: int = 7,
                       ridge: float = 1e-3, eval_image=None, eval_text=None) -> dict:
    """半行各自拟合帧，报两侧 canonical 方向子空间的主角（中位/最小/最大）。

    主角大不代表帧无用：方向不可辨识但**函数**可迁移是可能的。给出 eval 行时
    额外报告两个半行帧在留出行上的 top-1（``functional``），这是可部署判据。
    """
    xi, xt = _as(fit_image), _as(fit_text)
    n = int(xi.size(0))
    g = torch.Generator().manual_seed(int(seed))
    perm = torch.randperm(n, generator=g)
    h = n // 2
    ia, ib = perm[:h], perm[h:]
    out = {}
    for k in ks:
        fa = fit_cca_frame(xi[ia], xt[ia], k, ridge)
        fb = fit_cca_frame(xi[ib], xt[ib], k, ridge)
        ai = principal_angles_deg(fa["px"], fb["px"])
        at = principal_angles_deg(fa["py"], fb["py"])
        out[f"k{k}"] = {
            "image_median_deg": round(float(torch.tensor(ai).median()), 1),
            "text_median_deg": round(float(torch.tensor(at).median()), 1),
            "image_min_deg": round(min(ai), 1),
            "image_max_deg": round(max(ai), 1),
        }
        if eval_image is not None and eval_text is not None:
            out[f"k{k}"]["functional"] = {
                "half0_i2t_top1": frame_metrics(*apply_cca_frame(fa, eval_image, eval_text))["i2t"]["top1"],
                "half1_i2t_top1": frame_metrics(*apply_cca_frame(fb, eval_image, eval_text))["i2t"]["top1"],
            }
    return out


def pairing_null(fit_image, fit_text, eval_image, eval_text, *, k: int = 64,
                 perms: int = 4, ridge: float = 1e-3, seed: int = 0) -> dict:
    """打乱 fit 行的配对关系后重拟合帧：证明增益来自配对，而不是边缘分布。"""
    xi, xt = _as(fit_image), _as(fit_text)
    g = torch.Generator().manual_seed(int(seed))
    vals = []
    for _ in range(int(perms)):
        p = torch.randperm(int(xt.size(0)), generator=g)
        frame = fit_cca_frame(xi, xt[p], k, ridge)
        vals.append(frame_metrics(*apply_cca_frame(frame, eval_image, eval_text)))
    return {"k": int(k), "perms": int(perms),
            "i2t_top1_mean": round(sum(v["i2t"]["top1"] for v in vals) / len(vals), 4),
            "t2i_top1_mean": round(sum(v["t2i"]["top1"] for v in vals) / len(vals), 4)}


def protocol_transfer(frame: dict, alt_image, alt_text, *, kind: str = "cca") -> dict:
    """把同一个帧作用到另一读出协议的留出行上（同一权重、不同池化/掩码协议）。"""
    apply = apply_cca_frame if kind == "cca" else apply_orthogonal_frame
    return frame_metrics(*apply(frame, alt_image, alt_text))


def energy_truncated(fit_image, fit_text, eval_image, eval_text, *, rs=(16, 32, 64),
                     ns=(128, 256, 512, 1024, 2048, 4096), reps: int = 3,
                     ridge: float = 1e-3, seed: int = 0) -> dict:
    """先按**各模态自身能量**降到 r 维，再在 r 维里拟合 CCA 并报标定剂量。

    回答“能否用非配对的能量截断先降维，从而缩小配对标定预算”。
    """
    xi, xt = _as(fit_image), _as(fit_text)
    out = {}
    for r in rs:
        bases = []
        for z in (xi, xt):
            zc = z - z.mean(0, keepdim=True)
            cov = zc.t() @ zc / float(z.size(0))
            _ev, evec = torch.linalg.eigh(0.5 * (cov + cov.t()))
            bases.append((z.mean(0, keepdim=True), evec[:, -int(r):]))
        (mi, bi), (mt, bt) = bases
        si, st = (xi - mi) @ bi, (xt - mt) @ bt
        sd_i, sd_t = si.std(0).clamp_min(1e-8), st.std(0).clamp_min(1e-8)
        si, st = si / sd_i, st / sd_t
        ei, et = ((eval_image - mi) @ bi) / sd_i, ((eval_text - mt) @ bt) / sd_t
        out[f"pca{int(r)}_no_frame"] = frame_metrics(_as(ei), _as(et))
        rows = []
        for n in ns:
            if int(n) > int(si.size(0)):
                continue
            vals = []
            for rep in range(int(reps)):
                g = torch.Generator().manual_seed(int(seed) + 100 * int(r) + rep)
                idx = torch.randperm(int(si.size(0)), generator=g)[: int(n)]
                frame = fit_cca_frame(si[idx], st[idx], int(r), ridge)
                vals.append(frame_metrics(*apply_cca_frame(frame, ei, et)))
            rows.append({"n": int(n),
                         "i2t_top1_mean": round(sum(v["i2t"]["top1"] for v in vals) / len(vals), 4),
                         "i2t_mrr_mean": round(sum(v["i2t"]["mrr"] for v in vals) / len(vals), 4)})
        out[f"pca{int(r)}_cca_dose"] = rows
    return out


def fit_ridge_map(fit_image, fit_text, *, lam: float = 1e-3, mode: str = "centered") -> dict:
    """单侧线性帧 ``text -> image`` 的闭式解（``W = (S_yy+reg)^{-1} S_xy^T``）。

    ``mode``：
    - ``uncentered``：直接用未中心化二阶矩（流式 buffer 最省事的写法）；
    - ``centered``：减 fit 均值后再解（推荐）；
    - ``std``：再除 fit 标准差（逐维等权）。
    ``reg`` 取 ``lam * mean(diag(S_yy)) * I``，与 `dev/common/retrieval_geometry` 的
    相对 ridge 口径一致。
    """
    x, y = _as(fit_image), _as(fit_text)
    n, d = int(x.size(0)), int(x.size(1))
    eye = torch.eye(d, dtype=x.dtype)
    fr = {"mode": str(mode), "lam": float(lam), "n_fit": n,
          "mx": torch.zeros(1, d, dtype=x.dtype), "my": torch.zeros(1, d, dtype=x.dtype),
          "sx": torch.ones(1, d, dtype=x.dtype), "sy": torch.ones(1, d, dtype=x.dtype)}
    if mode in ("centered", "std"):
        fr["mx"], fr["my"] = x.mean(0, keepdim=True), y.mean(0, keepdim=True)
    if mode == "std":
        fr["sx"] = (x - fr["mx"]).std(0, keepdim=True).clamp_min(1e-8)
        fr["sy"] = (y - fr["my"]).std(0, keepdim=True).clamp_min(1e-8)
    xs, ys = (x - fr["mx"]) / fr["sx"], (y - fr["my"]) / fr["sy"]
    s_yy = ys.t() @ ys / float(n)
    s_xy = xs.t() @ ys / float(n)
    reg = float(lam) * float(torch.diagonal(s_yy).mean().clamp_min(_TINY)) * eye
    fr["w"] = torch.linalg.solve(s_yy + reg, s_xy.t())
    return fr


def apply_ridge_map(frame: dict, image_rows, text_rows):
    x, y = _as(image_rows), _as(text_rows)
    return ((x - frame["mx"]) / frame["sx"],
            (((y - frame["my"]) / frame["sy"]) @ frame["w"]))


def stream_ridge_map(fit_image, fit_text, *, lam: float = 1e-3, decay: float = 1.0,
                     mode: str = "uncentered") -> dict:
    """逐行累加二阶矩再解同一帧（模拟 $B=1$ 流式 buffer）。

    ``decay=1`` 是精确和；``decay<1`` 是 EMA，有效窗口约 ``1/(1-decay)`` 行。

    - ``uncentered``：只累加 $E[yy^\\top]$、$E[xy^\\top]$，不减均值；
    - ``ema_cov``：同时累加 $E[y]$、$E[x]$、$E[xx^\\top]$、$E[yy^\\top]$、$E[xy^\\top]$，
      读取时按 ``1-decay^t`` 去偏后合成中心化协方差（``decay=1`` 时等于批量中心化）。
    """
    x, y = _as(fit_image), _as(fit_text)
    n, d = int(x.size(0)), int(y.size(1))
    eye = torch.eye(d, dtype=x.dtype)
    keep = float(decay)
    if not 0.0 < keep <= 1.0:
        raise ValueError("decay 必须在 (0,1]")
    alpha = 1.0 - keep if keep < 1.0 else 1.0
    s_x = torch.zeros(1, d, dtype=x.dtype)
    s_y = torch.zeros(1, d, dtype=x.dtype)
    s_yy = torch.zeros(d, d, dtype=x.dtype)
    s_xy = torch.zeros(d, d, dtype=x.dtype)
    if mode == "uncentered":
        for i in range(n):
            xv, yv = x[i:i + 1], y[i:i + 1]
            s_yy.mul_(keep).add_(yv.t() @ yv, alpha=alpha)
            s_xy.mul_(keep).add_(xv.t() @ yv, alpha=alpha)
        mean_y, mean_x = torch.zeros(1, d, dtype=x.dtype), torch.zeros(1, d, dtype=x.dtype)
    elif mode == "ema_cov":
        for i in range(n):
            xv, yv = x[i:i + 1], y[i:i + 1]
            s_x.mul_(keep).add_(xv, alpha=alpha)
            s_y.mul_(keep).add_(yv, alpha=alpha)
            s_yy.mul_(keep).add_(yv.t() @ yv, alpha=alpha)
            s_xy.mul_(keep).add_(xv.t() @ yv, alpha=alpha)
        # keep=1 时累加器是"和"，去偏因子必须是 n；keep<1 时权重和为 1-keep^n。
        db = float(n) if keep >= 1.0 else (1.0 - keep ** n)
        mean_x, mean_y = s_x / db, s_y / db
        s_yy = s_yy / db - mean_y.t() @ mean_y
        s_xy = s_xy / db - mean_x.t() @ mean_y
    else:
        raise ValueError("stream_ridge_map 的 mode 只支持 uncentered|ema_cov")
    reg = float(lam) * float(torch.diagonal(s_yy).mean().clamp_min(_TINY)) * eye
    return {"mode": str(mode), "lam": float(lam), "decay": float(decay), "n_fit": n,
            "mx": mean_x, "my": mean_y,
            "sx": torch.ones(1, d, dtype=x.dtype), "sy": torch.ones(1, d, dtype=x.dtype),
            "w": torch.linalg.solve(s_yy + reg, s_xy.t())}


def fit_teacher_anchor(student_rows, teacher_rows, *, lam: float = 0.1) -> dict:
    """教师锚定帧：把学生 Z 线性映到**冻结教师空间**（``Z -> T``，单侧 ridge）。

    与 §6u（`experiments/2026-12-15_three-view-frame-audit`）逐位一致：
    ``Z`` 按 fit 行列标准化、``T`` 只减 fit 均值；``reg = lam * mean(diag(ZᵀZ))``。
    两侧各拟合一个，然后在教师空间做配对检索。教师只在标定时需要。
    """
    z, t = _as(student_rows), _as(teacher_rows)
    mz = z.mean(0, keepdim=True)
    sz = z.std(0, keepdim=True).clamp_min(1e-8)
    zs = (z - mz) / sz
    tc = t - t.mean(0, keepdim=True)
    gram = zs.t() @ zs
    reg = float(lam) * float(torch.diagonal(gram).mean().clamp_min(_TINY))
    w = torch.linalg.solve(gram + reg * torch.eye(gram.size(0), dtype=gram.dtype), zs.t() @ tc)
    return {"mz": mz, "sz": sz, "w": w, "lam": float(lam), "n_fit": int(z.size(0))}


def apply_teacher_anchor(frame: dict, student_rows) -> torch.Tensor:
    """把学生行投到教师空间（中心化教师坐标，可直接做余弦检索）。"""
    z = _as(student_rows)
    return ((z - frame["mz"]) / frame["sz"]) @ frame["w"]


def fit_target_map(source, target, *, lam: float = 1e-2) -> dict:
    """把 ``source`` 线性映到**另一个空间** ``target``（维度可不同）的 ridge 解。

    与 `fit_ridge_map` 的区别：那里源与目标是同一坐标（d→d），这里目标可以是
    768 维教师空间。源侧逐维标准化、目标侧只减均值，正则按源 Gram 对角均值取相对量。
    """
    x, y = _as(source), _as(target)
    if int(x.size(0)) != int(y.size(0)):
        raise ValueError(f"配对行数不一致：{int(x.size(0))} vs {int(y.size(0))}")
    mx = x.mean(0, keepdim=True)
    sx = x.std(0, keepdim=True).clamp_min(1e-8)
    my = y.mean(0, keepdim=True)
    xs, yc = (x - mx) / sx, y - my
    gram = xs.t() @ xs
    reg = float(lam) * float(torch.diagonal(gram).mean().clamp_min(_TINY))
    eye = torch.eye(int(gram.size(0)), dtype=gram.dtype)
    return {"mx": mx, "sx": sx, "my": my, "n_fit": int(x.size(0)), "lam": float(lam),
            "w": torch.linalg.solve(gram + reg * eye, xs.t() @ yc)}


def apply_target_map(frame: dict, source):
    x = _as(source)
    return ((x - frame["mx"]) / frame["sx"]) @ frame["w"]


def pair_top1(pred, target) -> dict:
    """严格 ``>`` 口径的配对 top1（i2t/t2i 并列报告），与 §6u 的读法一致。"""
    a = torch.nn.functional.normalize(_as(pred), dim=1)
    b = torch.nn.functional.normalize(_as(target), dim=1)
    s = a @ b.t()
    own = s.diag()
    i2t = (s > own.unsqueeze(1)).sum(1)
    t2i = (s.t() > own.unsqueeze(1)).sum(1)
    return {"i2t": round(float((i2t < 1).double().mean()), 4),
            "t2i": round(float((t2i < 1).double().mean()), 4),
            "chance": round(1.0 / float(s.size(0)), 5)}


class StreamingTeacherAnchor:
    """教师锚定帧的**流式**矩估计（B=1 可累加；只读标定，不产生梯度）。

    逐样本累加两侧 ``z zᵀ``、``z tᵀ``、``Σz``、``Σt``，refresh 时按 fit 统计量做
    中心化/标准化再解两个 ridge 映射：``z_s = (z-μ_z)/σ_z``，``t_c = t-μ_t``，
    ``W_s = Σ_zs,zt (Σ_zs,zs + λ·tr(Σ_zs,zs)/d·I)^{-1}``。与 `fit_teacher_anchor`
    的批量解等价（``decay=1`` 时逐位一致到浮点误差），用于验证“在线 buffer 能否
    复现离线帧”，不是新的估计器。

    ``decay<1`` 是 EMA；有效窗口约 ``1/(1-decay)``，偏置未证（与 §2.2.155 同边界）。
    """

    def __init__(self, dim_z: int, dim_t: int, *, lam: float = 0.01,
                 refresh_every: int = 10, min_rows: int = 64, decay: float = 1.0):
        if not 0.0 < float(decay) <= 1.0:
            raise ValueError("decay 必须在 (0,1]")
        self.dim_z, self.dim_t = int(dim_z), int(dim_t)
        self.lam = float(lam)
        self.refresh_every = max(1, int(refresh_every))
        self.min_rows = max(1, int(min_rows))
        self.decay = float(decay)
        self.n = 0
        self.sum_zi = torch.zeros(self.dim_z, dtype=torch.float64)
        self.sum_zt = torch.zeros(self.dim_z, dtype=torch.float64)
        self.sum_ti = torch.zeros(self.dim_t, dtype=torch.float64)
        self.sum_tt = torch.zeros(self.dim_t, dtype=torch.float64)
        self.s_zz_i = torch.zeros(self.dim_z, self.dim_z, dtype=torch.float64)
        self.s_zz_t = torch.zeros(self.dim_z, self.dim_z, dtype=torch.float64)
        self.s_zt_i = torch.zeros(self.dim_z, self.dim_t, dtype=torch.float64)
        self.s_zt_t = torch.zeros(self.dim_z, self.dim_t, dtype=torch.float64)
        self.mz_i = torch.zeros(self.dim_z, dtype=torch.float64)
        self.mz_t = torch.zeros(self.dim_z, dtype=torch.float64)
        self.sz_i = torch.ones(self.dim_z, dtype=torch.float64)
        self.sz_t = torch.ones(self.dim_z, dtype=torch.float64)
        self.w_i = torch.zeros(self.dim_z, self.dim_t, dtype=torch.float64)
        self.w_t = torch.zeros(self.dim_z, self.dim_t, dtype=torch.float64)
        self.fitted = False
        self._pending = 0

    def _acc(self, s: torch.Tensor, x: torch.Tensor) -> torch.Tensor:
        keep = self.decay
        if keep >= 1.0:
            return s + x
        return s.mul(keep).add(x, alpha=1.0 - keep)

    def observe(self, z_image, z_text, t_image, t_text) -> bool:
        zi, zt = _as(z_image), _as(z_text)
        ti, tt = _as(t_image), _as(t_text)
        if zi.shape != zt.shape or ti.shape != tt.shape:
            raise ValueError("两侧行数/形状必须一致")
        if zi.shape[0] != ti.shape[0]:
            raise ValueError("学生与教师行数必须一致")
        self.sum_zi = self._acc(self.sum_zi, zi.sum(0))
        self.sum_zt = self._acc(self.sum_zt, zt.sum(0))
        self.sum_ti = self._acc(self.sum_ti, ti.sum(0))
        self.sum_tt = self._acc(self.sum_tt, tt.sum(0))
        self.s_zz_i = self._acc(self.s_zz_i, zi.t() @ zi)
        self.s_zz_t = self._acc(self.s_zz_t, zt.t() @ zt)
        self.s_zt_i = self._acc(self.s_zt_i, zi.t() @ ti)
        self.s_zt_t = self._acc(self.s_zt_t, zt.t() @ tt)
        self.n += int(zi.shape[0])
        self._pending += 1
        if self._pending >= self.refresh_every:
            self.refresh()
        return self.fitted

    @torch.no_grad()
    def refresh(self) -> bool:
        self._pending = 0
        if self.n < self.min_rows:
            return False
        # decay=1：mass=n（精确和）；decay<1：S 估计 (1-ρⁿ)μ，故 mass=1-ρⁿ（去偏）。
        mass = float(self.n) if self.decay >= 1.0 else 1.0 - self.decay ** self.n
        if not mass > 0.0:
            return False
        mz_i, mz_t = self.sum_zi / mass, self.sum_zt / mass
        mt_i, mt_t = self.sum_ti / mass, self.sum_tt / mass
        sz_i = (self.s_zz_i / mass - torch.outer(mz_i, mz_i)).diagonal().clamp_min(1e-12).sqrt()
        sz_t = (self.s_zz_t / mass - torch.outer(mz_t, mz_t)).diagonal().clamp_min(1e-12).sqrt()
        czz_i = self.s_zz_i - mass * torch.outer(mz_i, mz_i)
        czz_t = self.s_zz_t - mass * torch.outer(mz_t, mz_t)
        czt_i = self.s_zt_i - mass * torch.outer(mz_i, mt_i)
        czt_t = self.s_zt_t - mass * torch.outer(mz_t, mt_t)

        def solve(czz, czt, sz):
            inv = (1.0 / sz).unsqueeze(1) * (1.0 / sz).unsqueeze(0)
            g = czz * inv
            reg = self.lam * float(torch.diagonal(g).mean().clamp_min(1e-12))
            w = torch.linalg.solve(g + reg * torch.eye(g.size(0), dtype=g.dtype),
                                   czt * (1.0 / sz).unsqueeze(1))
            return w if torch.isfinite(w).all() else None

        w_i = solve(czz_i, czt_i, sz_i)
        w_t = solve(czz_t, czt_t, sz_t)
        if w_i is None or w_t is None:
            return False
        self.mz_i, self.mz_t, self.sz_i, self.sz_t = mz_i, mz_t, sz_i, sz_t
        self.w_i, self.w_t = w_i, w_t
        self.fitted = True
        return True

    def apply(self, z_image, z_text):
        zi, zt = _as(z_image), _as(z_text)
        return (((zi - self.mz_i) / self.sz_i) @ self.w_i,
                ((zt - self.mz_t) / self.sz_t) @ self.w_t)


def self_test(seed: int = 0) -> dict:
    """合成数据自检：已知共享因子时 CCA 帧必须远高于非配对档与置换零分布。"""
    g = torch.Generator().manual_seed(int(seed))
    n_fit, n_eval, d, r = 2048, 512, 64, 3
    a = torch.randn(d, r, generator=g, dtype=torch.float64)
    b = torch.randn(d, r, generator=g, dtype=torch.float64)

    # 共模偏移必须是**同一个**固定向量：fit/eval 若各偏移一次，eval 均值就会
    # 躲过 fit 中心化，那是采样器错误而不是“共模”。
    off_i = 3.0 * torch.randn(d, generator=g, dtype=torch.float64)
    off_t = 3.0 * torch.randn(d, generator=g, dtype=torch.float64)

    def draw(n):
        f = torch.randn(n, r, generator=g, dtype=torch.float64)
        xi = f @ a.t() + 0.3 * torch.randn(n, d, generator=g, dtype=torch.float64)
        xt = f @ b.t() + 0.3 * torch.randn(n, d, generator=g, dtype=torch.float64)
        return xi + off_i, xt + off_t

    xi, xt = draw(n_fit)
    ei, et = draw(n_eval)
    frame = fit_cca_frame(xi, xt, r)
    cca = frame_metrics(*apply_cca_frame(frame, ei, et))
    raw = frame_metrics(ei, et)
    whiten = unpaired_ladder(xi, xt, ei, et, classes=("whiten",))["whiten"]
    null = pairing_null(xi, xt, ei, et, k=r, perms=3)
    ok = (cca["i2t"]["top1"] > 0.5 and raw["i2t"]["top1"] < 0.05
          and whiten["i2t"]["top1"] < 0.05 and null["i2t_top1_mean"] < 0.05
          and cca["i2t"]["top1"] > 50.0 * cca["chance_top1"])
    return {"ok": bool(ok), "cca": cca["i2t"], "raw": raw["i2t"], "whiten": whiten["i2t"],
            "null": null, "chance": cca["chance_top1"]}
