"""对比目标的定帧力分解（只读、参数化）。

给定**已归档**的 paired pooled 行 $(X,Y)$ 与一个线性读出 $W$，把对称 InfoNCE 对
输入行的梯度精确拆成「吸引正例」与「排斥负例」两项，并用一次有限差分回答一个
更直接的问题：**沿该梯度走一步，逐 ckpt Procrustes 帧的夹角是否真的变小**。

键取**全部归档 fit 行**（正例是同一前缀行），因此负例是 4096 行历史 replay，
不是仅当前 batch；仍不是训练时那条 FIFO 队列的陈旧键。读数只回答「目标在该
ckpt 处的局部偏好」，不证明 100 步后的轨迹、收敛或对齐收益。

这不是训练、不改 ckpt、不写模型状态。

**梯度口径**：按 ``cross_entropy(reduction="sum")`` 计（PyTorch 默认 ``mean`` 会多一个
$1/n$ 因子）。吸引/排斥的夹角与范数比不受该因子影响；一步闭合的步长按行范数标定，
也不受影响。``--selftest`` 会用 autograd 在四种配置（$W=I$ / 随机 $W$ × 是否中心化）
校验解析梯度。

用法::

  PYTHONPATH=. .venv/bin/python -m dev.common.contrast_force \
    --features experiments/<run>/raw/features/arm_fit.npz \
    --rows 512 --temperature 0.07 --eta-frac 0.01

若给出 ``--head-ckpt``，从 checkpoint 读共享无 bias 线性头（``sample_contrast``）；
缺省 $W=I$（等价于 ``head_kind=identity``）。
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import numpy as np
import torch

_TINY = 1e-12


def load_rows(path, keys=("image_final_mean", "text_final_mean"), rows=0):
    """读一对图文 pooled 行；``rows>0`` 时只保留前 rows 行。"""
    b = np.load(path)
    missing = [k for k in keys if k not in b.files]
    if missing:
        raise KeyError(f"{path} 缺少 {missing}；现有键={sorted(b.files)}")
    x = torch.from_numpy(b[keys[0]]).double()
    y = torch.from_numpy(b[keys[1]]).double()
    if x.shape != y.shape:
        raise ValueError(f"图文行形状必须一致，得到 {tuple(x.shape)} vs {tuple(y.shape)}")
    if rows and rows > 0:
        x, y = x[:rows], y[:rows]
    return x, y


def load_head(ckpt, prefix="sample_contrast", shared=True, dim=0):
    """从 checkpoint 取线性头权重；缺失或形状不符时报错并给出显式提示。"""
    blob = torch.load(ckpt, map_location="cpu", weights_only=False)
    sd = blob.get("model") or blob.get("state_dict") or {}
    if shared:
        key = f"{prefix}.shared_proj.net.weight"
        if key not in sd:
            raise KeyError(f"checkpoint 缺少 {key}；该 ckpt 不是 shared 线性头")
        w = sd[key].double()
    else:
        ki, kt = f"{prefix}.image_proj.net.weight", f"{prefix}.text_proj.net.weight"
        if ki not in sd or kt not in sd:
            raise KeyError(f"checkpoint 缺少 {ki}/{kt}")
        wi, wt = sd[ki].double(), sd[kt].double()
        if not torch.allclose(wi, wt, rtol=0.0, atol=1e-6):
            raise ValueError("image/text 线性头不相等，不能当作共享头分析")
        w = wi
    if w.size(1) != int(dim):
        raise ValueError(f"头输入维 {w.size(1)} 与 --dim {dim} 不一致")
    return w


def procrustes(x, y):
    """中心化配对正交 Procrustes：返回 R 使 ``xc @ R ≈ yc``。"""
    xc = x - x.mean(dim=0, keepdim=True)
    yc = y - y.mean(dim=0, keepdim=True)
    u, _s, vh = torch.linalg.svd(xc.t() @ yc)
    return u @ vh


def frame_angle_deg(R):
    """trace 口径的帧角；近 90° 旋转时是粗摘要，需与相位谱并看。"""
    d = int(R.size(0))
    tr = float(torch.diagonal(R).sum())
    cos = max(-1.0, min(1.0, (tr - 1.0) / max(1, d - 1)))
    return float(np.degrees(np.arccos(cos)))


def frame_frob(R):
    d = int(R.size(0))
    return float(torch.linalg.matrix_norm(R - torch.eye(d, dtype=R.dtype)) / (2.0 * d) ** 0.5)


def paired_cos(x, y):
    """逐行中心化后求配对余弦均值（与 §2.2.119 的 centered 口径一致）。"""
    xc = x - x.mean(dim=0, keepdim=True)
    yc = y - y.mean(dim=0, keepdim=True)
    xn = torch.nn.functional.normalize(xc, dim=-1)
    yn = torch.nn.functional.normalize(yc, dim=-1)
    return float((xn * yn).sum(dim=-1).mean())


def contrast_force(x, y, w=None, *, n_query=512, temperature=0.07, center=False,
                   center_mode=None, center_prefix=512):
    """对称 InfoNCE 对 query 行的梯度，拆成吸引项与排斥项。

    记 $u=\\hat Wx$、$v=\\hat Wy$、$p=\\mathrm{softmax}(u_k v^\\top/\\tau)$，键为全部行、
    正例是同一前缀行。对 i2t 方向
    $$\\partial L_k/\\partial u_k=\\tau^{-1}(m_k-v_k),\\qquad m_k=\\textstyle\\sum_j p_{kj}v_j .$$
    再经归一化与 $W$ 回传：$g_x=W^\\top(I-uu^\\top)g_u/\\lVert Wx\\rVert$。吸引项取
    $-v_k$ 分量、排斥项取 $m_k$ 分量；两者之和即总梯度。t2i 对称。

    ``center_mode``：``none`` 不减均值；``row`` 减整批行均值（detached）；
    ``prefix`` 只用前 ``center_prefix`` 行估均值（更接近训练队列的 FIFO 历史）。
    """
    x = x.double()
    y = y.double()
    n_all, d = x.shape
    n = int(min(max(2, int(n_query)), n_all))
    mode = str(center_mode) if center_mode is not None else ("row" if center else "none")
    if mode not in ("none", "row", "prefix"):
        raise ValueError("center_mode 只支持 none|row|prefix")
    if mode == "row":
        x = x - x.mean(dim=0, keepdim=True)
        y = y - y.mean(dim=0, keepdim=True)
    elif mode == "prefix":
        k = int(min(max(1, int(center_prefix)), n_all))
        x = x - x[:k].mean(dim=0, keepdim=True)
        y = y - y[:k].mean(dim=0, keepdim=True)
    ux = x if w is None else x @ w.t()
    vy = y if w is None else y @ w.t()
    ux_norm = ux.norm(dim=-1, keepdim=True).clamp_min(_TINY)
    vy_norm = vy.norm(dim=-1, keepdim=True).clamp_min(_TINY)
    u = ux / ux_norm
    v = vy / vy_norm
    uq, vq = u[:n], v[:n]  # query 行

    logits_i2t = (uq @ v.t()) / float(temperature)      # [n, N]
    logits_t2i = (vq @ u.t()) / float(temperature)      # [n, N]
    p_i = torch.softmax(logits_i2t, dim=-1)
    p_t = torch.softmax(logits_t2i, dim=-1)
    m_i = p_i @ v
    m_t = p_t @ u

    def back(g_u, u_norm, u_rows):
        # 归一化 Jacobian 必须始终施加；W=I 也不等于恒等回传。
        proj = g_u - u_rows * (u_rows * g_u).sum(dim=-1, keepdim=True)
        g_z = proj / u_norm
        return g_z if w is None else g_z @ w

    g_u = (m_i - v[:n]) / float(temperature)
    a_u = -v[:n] / float(temperature)
    r_u = m_i / float(temperature)
    g_x = back(g_u, ux_norm[:n], uq)
    a_x = back(a_u, ux_norm[:n], uq)
    r_x = back(r_u, ux_norm[:n], uq)

    g_v = (m_t - u[:n]) / float(temperature)
    a_v = -u[:n] / float(temperature)
    r_v = m_t / float(temperature)
    g_y = back(g_v, vy_norm[:n], vq)
    a_y = back(a_v, vy_norm[:n], vq)
    r_y = back(r_v, vy_norm[:n], vq)

    def summary(a, r, g):
        aa, rr, gg = a.flatten(), r.flatten(), g.flatten()
        cos_ar = float((aa @ rr) / (aa.norm() * rr.norm()).clamp_min(_TINY))
        cos_gr = float((gg @ rr) / (gg.norm() * rr.norm()).clamp_min(_TINY))
        cos_ga = float((gg @ aa) / (gg.norm() * aa.norm()).clamp_min(_TINY))
        return {
            "cos_attract_repel": cos_ar,
            "cos_total_repel": cos_gr,
            "cos_total_attract": cos_ga,
            "repel_over_attract": float(rr.norm() / aa.norm().clamp_min(_TINY)),
            "grad_norm": float(gg.norm()),
            "mean_row_norm": float(g.norm(dim=-1).mean()),
        }

    def pair_alignment(g, d):
        """下降步 $x-\\eta g$ 与配对差 $d=y-x$ 的对齐度（正=该步在拉近配对）。"""
        gn = torch.nn.functional.normalize(g, dim=-1, eps=1e-8)
        dn = torch.nn.functional.normalize(d, dim=-1, eps=1e-8)
        cos_step = -(gn * dn).sum(dim=-1)
        return {"cos_step_pair": float(cos_step.mean()),
                "frac_pos": float((cos_step > 0).double().mean())}

    return {
        "n_query": n,
        "n_keys": int(n_all),
        "temperature": float(temperature),
        "center_mode": mode,
        "center_prefix": int(center_prefix) if mode == "prefix" else None,
        "image": summary(a_x, r_x, g_x),
        "text": summary(a_y, r_y, g_y),
        "image_grad_pair": pair_alignment(g_x, y[:n] - x[:n]),
        "text_grad_pair": pair_alignment(g_y, x[:n] - y[:n]),
        "pos_logit": float(logits_i2t.diag().mean()),
        "neg_logit": float((logits_i2t.sum() - logits_i2t.diag().sum())
                           / max(n * n_all - n, 1)),
        "_grads": (g_x, g_y, n),
    }


def step_closure(x, y, gx, gy, n, eta_frac=0.01):
    """沿负梯度走一步后，逐 ckpt Procrustes 帧是否更靠近恒等。

    只更新前 ``n`` 行（query），其余行保持原样；帧在同一批 fit 行上重估。返回
    值都是**同一批行**上的诊断，不是 held-out 读数。关键边界：近 90° 旋转下全帧角
    的估计噪声很大；``frame_angle_before/after`` 的差必须与 ``frame_noise_floor``
    的同臂 split-half 主角对比，小于地板时不可读作帧移动。
    """
    x = x.double()
    y = y.double()
    r0 = procrustes(x, y)
    row_scale = float(torch.sqrt(x.square().sum(dim=1).mean().clamp_min(_TINY)))
    grad_scale = float(torch.sqrt(gx.square().sum(dim=1).mean().clamp_min(_TINY)))
    eta = float(eta_frac) * row_scale / max(grad_scale, _TINY)
    x1 = torch.cat([x[:n] - eta * gx, x[n:]], dim=0)
    y1 = torch.cat([y[:n] - eta * gy, y[n:]], dim=0)
    r1 = procrustes(x1, y1)
    d = int(r0.size(0))
    tr = float(torch.diagonal(r0.t() @ r1).sum())
    rel = max(-1.0, min(1.0, (tr - 1.0) / max(1, d - 1)))
    return {
        "eta": eta,
        "eta_over_row_norm": eta * grad_scale / max(row_scale, _TINY),
        "frame_angle_before": frame_angle_deg(r0),
        "frame_angle_after": frame_angle_deg(r1),
        "frame_frob_before": frame_frob(r0),
        "frame_frob_after": frame_frob(r1),
        "frame_step_angle_deg": float(np.degrees(np.arccos(rel))),
        "paired_cos_before": paired_cos(x, y),
        "paired_cos_after": paired_cos(x1, y1),
    }


def pr_over_d(rows):
    rows = rows.double()
    xc = rows - rows.mean(dim=0, keepdim=True)
    cov = xc.t() @ xc / max(int(rows.size(0)), 1)
    ev = torch.linalg.eigvalsh(0.5 * (cov + cov.t())).clamp_min(0)
    tr = float(ev.sum().clamp_min(_TINY))
    frob = float((cov * cov).sum())
    return tr * tr / max(frob, _TINY) / int(rows.size(1))


def _principal_angles_deg(u1, u2):
    q1, _ = torch.linalg.qr(u1.double())
    q2, _ = torch.linalg.qr(u2.double())
    s = torch.linalg.svdvals(q1.t() @ q2).clamp(-1.0, 1.0)
    return torch.rad2deg(torch.acos(s))


def frame_noise_floor(x, y, ranks=(32, 64, 128), seed=2026, splits=2):
    """同臂 split-half 的帧子空间噪声地板。

    全帧角在近 90° 旋转下不可辨识；可辨识量是 top-$r$ 子空间主角。同一个 ckpt
    的两次半行估帧也会给出非零角，任何「跨臂帧差」必须小于这个地板才能读作
    帧移动。
    """
    x, y = x.double(), y.double()
    n = int(x.size(0))
    g = torch.Generator().manual_seed(int(seed))
    perm = torch.randperm(n, generator=g)
    h = n // 2
    out = {}
    for r in ranks:
        rr = max(1, min(int(r), int(x.size(1)), h))
        vals = []
        for ia, ib in ((perm[:h], perm[h:]), (perm[h:], perm[:h])):
            ca = (x[ia] - x[ia].mean(0, keepdim=True)).t() @ (y[ia] - y[ia].mean(0, keepdim=True))
            cb = (x[ib] - x[ib].mean(0, keepdim=True)).t() @ (y[ib] - y[ib].mean(0, keepdim=True))
            va = torch.linalg.svd(ca).Vh[:rr].t()
            vb = torch.linalg.svd(cb).Vh[:rr].t()
            vals.append(float(torch.median(_principal_angles_deg(va, vb))))
        out[str(rr)] = float(np.mean(vals))
    return out


def parse_args(argv=None):
    p = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--features", required=True,
                   help="npz：image_final_mean / text_final_mean（paired 前缀行）")
    p.add_argument("--head-ckpt", default=None,
                   help="可选 checkpoint；缺省 W=I（等价 head_kind=identity）")
    p.add_argument("--head-spectrum-kappa", type=float, default=0.0,
                   help=">1 时构造**合成**冻结读出 W0（对数等距谱 κ，非训练头），"
                        "用于只读检验 §2.2.119.7 的谱展布是否改变力平衡")
    p.add_argument("--head-seed", type=int, default=20261215)
    p.add_argument("--selftest", action="store_true",
                   help="用 autograd 校验解析梯度（sum 归约语义）后退出")
    p.add_argument("--head-prefix", default="sample_contrast")
    p.add_argument("--head-shared", type=int, default=1, choices=[0, 1])
    p.add_argument("--rows", type=int, default=0,
                   help="保留的 fit 行数；0=全部（键=这些行）")
    p.add_argument("--queries", type=int, default=512,
                   help="参与梯度与有限差分的 query 行数（取其前缀）")
    p.add_argument("--temperature", type=float, default=0.07)
    p.add_argument("--center", type=int, default=0, choices=[0, 1],
                   help="1 时先减行均值再归一化（等价 --center-mode row）")
    p.add_argument("--center-mode", default=None,
                   choices=["none", "row", "prefix"],
                   help="覆盖 --center：prefix 只用前 --center-prefix 行估均值（FIFO 历史）")
    p.add_argument("--center-prefix", type=int, default=512)
    p.add_argument("--eta-frac", type=float, default=0.01)
    p.add_argument("--compare-features", default=None,
                   help="可选第二个 npz：报 top-r 帧子空间跨臂主角，并与 split-half 地板并列")
    p.add_argument("--out", default=None, help="可选 JSON 输出路径")
    return p.parse_args(argv)


def _top_subspace(c, r):
    return torch.linalg.svd(c.double()).Vh[:r].t()


def _centered_cross(x, y):
    xc = x.double() - x.double().mean(dim=0, keepdim=True)
    yc = y.double() - y.double().mean(dim=0, keepdim=True)
    return xc.t() @ yc / max(int(x.size(0)), 1)


def build_spectrum_head(dim, kappa=10.0, seed=20261215):
    """合成冻结读出 $W_0=U\\mathrm{diag}(\\sigma)V^\\top$（§2.2.119.7 的对数等距谱）。

    这不是训练出来的头：只用于只读检验「谱展布是否改变力平衡」。构造与
    ``model/sample_contrast.py::init_log_spectrum_`` 相同（安全复用，避免第二份实现）。
    """
    import torch.nn as nn

    from model.sample_contrast import init_log_spectrum_
    lin = nn.Linear(int(dim), int(dim), bias=False)
    g = torch.Generator(device="cpu").manual_seed(int(seed))
    init_log_spectrum_(lin.weight, float(kappa), g)
    return lin.weight.detach().double()


def selftest(torch_mod=None, n=24, dim=8, proj=8, tau=0.07, tol=1e-10):
    """用 autograd 校验解析梯度（keys detach、对称 0.5 权重、**sum** 归约）。"""
    tt = torch_mod or torch
    g = tt.Generator().manual_seed(0)
    x = tt.randn(n, dim, dtype=tt.float64, generator=g)
    y = tt.randn(n, dim, dtype=tt.float64, generator=g)
    w = tt.randn(proj, dim, dtype=tt.float64, generator=g) * 0.3 \
        + tt.eye(proj, dim, dtype=tt.float64)
    norm = lambda a: tt.nn.functional.normalize(a, dim=-1, eps=1e-8)
    worst = 0.0
    for center in (False, True):
        for wt in (None, w):
            xq = x.clone().requires_grad_(True)
            yq = y.clone().requires_grad_(True)
            if center:
                xs, ys = xq - x.mean(0, keepdim=True), yq - y.mean(0, keepdim=True)
            else:
                xs, ys = xq, yq
            u = xs if wt is None else xs @ wt.t()
            v = ys if wt is None else ys @ wt.t()
            vk, uk = norm(v).detach(), norm(u).detach()
            idx = tt.arange(n)
            li = norm(u) @ vk.t() / tau
            lt = norm(v) @ uk.t() / tau
            loss = 0.5 * (
                tt.nn.functional.cross_entropy(li, idx, reduction="sum")
                + tt.nn.functional.cross_entropy(lt, idx, reduction="sum"))
            ga, gb = tt.autograd.grad(loss, (xq, yq))
            res = contrast_force(x, y, wt, n_query=n, temperature=tau, center=center)
            gx, gy, _ = res["_grads"]
            ex = float((ga - 0.5 * gx).norm() / ga.norm().clamp_min(1e-12))
            ey = float((gb - 0.5 * gy).norm() / gb.norm().clamp_min(1e-12))
            worst = max(worst, ex, ey)
    return {"max_rel_err": worst, "ok": bool(worst < float(tol))}


def main(argv=None):
    a = parse_args(argv)
    if a.selftest:
        out = selftest()
        print(json.dumps(out, ensure_ascii=False))
        raise SystemExit(0 if out["ok"] else 1)
    x, y = load_rows(Path(a.features), rows=int(a.rows))
    w = None
    if a.head_ckpt:
        w = load_head(a.head_ckpt, prefix=a.head_prefix,
                      shared=bool(a.head_shared), dim=x.size(1))
    elif a.head_spectrum_kappa and a.head_spectrum_kappa > 1.0:
        w = build_spectrum_head(x.size(1), a.head_spectrum_kappa, a.head_seed)
    res = contrast_force(x, y, w, n_query=int(a.queries),
                         temperature=a.temperature, center=bool(a.center),
                         center_mode=a.center_mode,
                         center_prefix=int(a.center_prefix))
    gx, gy, n = res.pop("_grads")
    res["step"] = step_closure(x, y, gx, gy, n, eta_frac=a.eta_frac)
    res["pr_over_d_image_before"] = pr_over_d(x)
    res["pr_over_d_image_after"] = pr_over_d(
        torch.cat([x[:n] - res["step"]["eta"] * gx, x[n:]], dim=0))
    res["frame_noise_floor_median_deg"] = frame_noise_floor(x, y)
    if a.compare_features:
        x2, y2 = load_rows(Path(a.compare_features), rows=int(a.rows))
        if x2.size(1) != x.size(1):
            raise ValueError("compare-features 的维度必须一致")
        c1, c2 = _centered_cross(x, y), _centered_cross(x2, y2)
        cross = {}
        for r in (32, 64, 128):
            rr = max(1, min(r, int(x.size(1))))
            angs = _principal_angles_deg(_top_subspace(c1, rr), _top_subspace(c2, rr))
            cross[str(rr)] = {"median": float(torch.median(angs)),
                              "max": float(angs.max())}
        res["compare"] = {"path": str(a.compare_features),
                          "top_r_median_deg": cross}
    res["features"] = str(a.features)
    if w is None:
        res["head"] = "identity"
    elif a.head_ckpt:
        res["head"] = f"ckpt:{a.head_ckpt}"
    else:
        res["head"] = (f"synthetic_frozen_kappa={a.head_spectrum_kappa}"
                       f"_seed={a.head_seed}")
    text = json.dumps(res, indent=2, ensure_ascii=False)
    if a.out:
        Path(a.out).parent.mkdir(parents=True, exist_ok=True)
        Path(a.out).write_text(text, encoding="utf-8")
    print(text)


if __name__ == "__main__":
    main()
