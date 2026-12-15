"""重复观测下的线性 CKA 可靠性分解（测量口径，不是训练目标）。

参考 arXiv:2611.37526v2 §3.1–3.5。对每个 scene s 的第 j 个观测

    h^(j) = mu(s) + eps^(j),   E[eps | s] = 0,   Cov(mu) = B,
    W = E[Cov(eps | s)],       V = B + W,

A1（同模态观测在 scene 内可交换、不同观测噪声不相关）与 A2（跨模态观测噪声
不相关）下，观测均值的线性 CKA 满足

    CKA(hx_bar_rx, hy_bar_ry) = CKA_star * Ax(rx) * Ay(ry),
    Am(r) = ||Bm||_F / ||Bm + Wm/r||_F.

本模块只实现论文的**线性核 / 无偏 HSIC U 统计量**及其 scene-level 加权
bootstrap。所有函数作用于 scene × 观测 × 特征的 ``float64`` 张量；不训练、
不拟合、不做检索，也不把 CKA 解释成互信息或语义正确性。

实现边界：
* :func:`linear_gram` 先按 scene 对特征减均值，HSIC 内部再清 Gram 对角；
  这与人口 ``Cov`` 定义及论文公开实现的 ``gram_zero`` 一致。只清对角而不
  去均值会让未居中的均值项在 weighted bootstrap 中被重复计数；
* ``b_hat <= 0`` 时比值无定义，返回 ``None``/``nan`` 而不是截断成正数；
* bootstrap 用 multiplicity weights，复制 scene 不产生伪同 scene 项；
* 特征维数不影响 n×n Gram 的内存，但 n 很大时必须分块；本模块在分配 Gram
  前调用 memguard，并提供逐对 Gram 的累积接口。
"""

from __future__ import annotations

import math

import torch

from dev.common.memguard import guard_matrix

# ---------------------------------------------------------------------------
# 无偏 HSIC U-statistic（Song et al. 2012；论文式 (7)(12)）
# ---------------------------------------------------------------------------


def _zero_diag(k: torch.Tensor) -> torch.Tensor:
    return k - torch.diag_embed(torch.diagonal(k))


def hsic_unbiased(k: torch.Tensor, l: torch.Tensor) -> torch.Tensor:
    """无偏 HSIC（线性核 Gram）；要求 n >= 4。

    式 (7)：``[tr(K̃L̃) + 1ᵀK̃1 1ᵀL̃1/((n-1)(n-2))
    - 2 1ᵀK̃L̃1/(n-2)] / (n(n-3))``。
    """
    n = k.size(0)
    if n < 4:
        raise ValueError(f"无偏 HSIC 需要 n>=4，得到 n={n}")
    if k.shape != (n, n) or l.shape != (n, n):
        raise ValueError(f"Gram 形状不匹配：{tuple(k.shape)}, {tuple(l.shape)}, n={n}")
    kt = _zero_diag(k)
    lt = _zero_diag(l)
    ones = torch.ones(n, dtype=k.dtype, device=k.device)
    t1 = torch.sum(kt * lt)
    sk = kt.sum()
    sl = lt.sum()
    t3 = ones @ kt @ lt @ ones
    return (t1 + sk * sl / ((n - 1) * (n - 2)) - 2.0 * t3 / (n - 2)) / (n * (n - 3))


def hsic_weighted(k: torch.Tensor, l: torch.Tensor, omega: torch.Tensor) -> torch.Tensor:
    """scene-level multiplicity bootstrap 的加权无偏 HSIC（式 12）。

    ``omega`` 为每个原始 scene 被抽中的次数，``sum(omega)=n``。副本之间的
    kernel 项按“同一原始 scene”处理：先把 ``K̃`` 的对角清零，再用 omega 加权。
    """
    n = k.size(0)
    if int(omega.sum()) != n:
        raise ValueError("bootstrap multiplicity 之和必须等于 n")
    if n < 4:
        raise ValueError(f"无偏 HSIC 需要 n>=4，得到 n={n}")
    kt = _zero_diag(k)
    lt = _zero_diag(l)
    w = omega.to(dtype=k.dtype, device=k.device)
    kw = kt @ w
    lw = lt @ w
    m = kt * lt
    t1 = w @ m @ w
    t2 = (w @ kt @ w) * (w @ lt @ w)
    t3 = torch.sum(w * kw * lw)
    return (t1 + t2 / ((n - 1) * (n - 2)) - 2.0 * t3 / (n - 2)) / (n * (n - 3))


def linear_gram(h: torch.Tensor, *, guard: bool = True, center: bool = True) -> torch.Tensor:
    """``[n,d]`` 行特征的线性协方差 Gram；分配前过内存预算守卫。

    **必须默认先按 scene 减均值**：人口线性 CKA 用 ``Cov(u,v)``，论文公开
    实现的 ``gram_zero`` 也是先 ``x - x.mean(0)`` 再 ``x @ x.T`` 并清对角。
    只清 Gram 对角而不去均值并不能替代这一步；未居中的 Gram 会让均值项在
    multiplicity bootstrap 中被重复计数，产生严重上偏。
    """
    if h.dim() != 2:
        raise ValueError(f"需要 [n,d]，得到 {tuple(h.shape)}")
    n = h.size(0)
    if guard:
        guard_matrix(n, n, h.element_size(), f"HSIC Gram n={n}")
    if center:
        h = h - h.mean(dim=0, keepdim=True)
    return h @ h.t()


# ---------------------------------------------------------------------------
# 单模态测量分量
# ---------------------------------------------------------------------------


def modality_components(grams: list[torch.Tensor]) -> tuple[torch.Tensor, torch.Tensor]:
    """从 R 个同尺寸 Gram 返回 ``(b_hat, v_hat)`` 张量（可微/可 bootstrap）。

    ``b_hat`` 为所有有序 j!=k 的 HSIC(K_j,K_k) 平均（式 8 的等价直接形式）；
    ``v_hat`` 为 j=j 平均。R=1 时无法估计 B，返回 ``b=None`` 的约定由调用方
    处理；本函数要求 R>=2。
    """
    r = len(grams)
    if r < 2:
        raise ValueError("估计 B 需要至少 2 个重复观测")
    v = torch.stack([hsic_unbiased(g, g) for g in grams]).mean()
    cross = []
    for j in range(r):
        for k in range(r):
            if j != k:
                cross.append(hsic_unbiased(grams[j], grams[k]))
    b = torch.stack(cross).mean()
    return b, v


def modality_components_fast(
    grams: list[torch.Tensor],
    omega: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """论文式 (8)：用 ``HSIC(KΣ,KΣ)-Σ_j HSIC(K_j,K_j)`` 降低到 R+1 次。

    给定 ``omega`` 时使用 weighted HSIC（式 12）；线性性使同一恒等式在
    bootstrap 下仍成立。注意这里返回的 ``b`` 是 ``||B||_F^2`` 的估计，
    ``v`` 是 ``||V||_F^2`` 的估计，二者之差**不是** ``||W||_F^2``，而是
    ``2<B,W>+||W||_F^2``；W 必须由观测差分 Gram 单独估计。
    """
    r = len(grams)
    if r < 2:
        raise ValueError("估计 B 需要至少 2 个重复观测")
    if omega is None:
        diag = torch.stack([hsic_unbiased(g, g) for g in grams])
        k_sum = torch.stack(grams).sum(dim=0)
        sum_hsic = hsic_unbiased(k_sum, k_sum)
    else:
        diag = torch.stack([hsic_weighted(g, g, omega) for g in grams])
        k_sum = torch.stack(grams).sum(dim=0)
        sum_hsic = hsic_weighted(k_sum, k_sum, omega)
    v = diag.mean()
    b = (sum_hsic - diag.sum()) / (r * (r - 1))
    return b, v


def bootstrap_modality(
    grams: list[torch.Tensor],
    omega: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """:func:`modality_components` 的 weighted-bootstrap 版本。"""
    r = len(grams)
    if r < 2:
        raise ValueError("估计 B 需要至少 2 个重复观测")
    v = torch.stack([hsic_weighted(g, g, omega) for g in grams]).mean()
    cross = []
    for j in range(r):
        for k in range(r):
            if j != k:
                cross.append(hsic_weighted(grams[j], grams[k], omega))
    b = torch.stack(cross).mean()
    return b, v


# ---------------------------------------------------------------------------
# CKA 分解与两观测 averaging 预测
# ---------------------------------------------------------------------------


def cka_from_hsic(c: float, bx: float, by: float) -> float | None:
    """``c/sqrt(bx*by)``；任一分量非正/非有限时返回 None（不截断）。"""
    if bx is None or by is None or c is None:
        return None
    if not (math.isfinite(c) and math.isfinite(bx) and math.isfinite(by)):
        return None
    if bx <= 0 or by <= 0:
        return None
    denom = math.sqrt(bx * by)
    if denom <= 0:
        return None
    return c / denom


def observed_cka(gx: torch.Tensor, gy: torch.Tensor) -> float:
    """直接观测的线性 CKA = HSIC(Kx,Ky)/sqrt(HSIC(Kx,Kx) HSIC(Ky,Ky))。"""
    c = float(hsic_unbiased(gx, gy))
    hx = float(hsic_unbiased(gx, gx))
    hy = float(hsic_unbiased(gy, gy))
    out = cka_from_hsic(c, hx, hy)
    return float("nan") if out is None else out


def curve_s_hat(
    b: float,
    v: float,
    w: float,
    r: int,
) -> float:
    """式 (9)：用两观测标定的 ``b,v,w`` 预测 mean-r 表征的协方差范数。"""
    if r < 1:
        raise ValueError("r>=1")
    return b + (v - b - w) / r + w / (r * r)


def sb_reliability(rho1: float, r: int) -> float:
    """Spearman-Brown：``r*rho/(1+(r-1)*rho)``，rho=A(1)。"""
    if not (0.0 < rho1 <= 1.0):
        return float("nan")
    return r * rho1 / (1.0 + (r - 1.0) * rho1)


def predict_curve(
    *,
    b12: float,
    v12: float,
    w12: float,
    c12: float,
    hx: float,
    r_values: list[int],
) -> dict:
    """论文 §3.5 的 p(r) 与 p_SB(r)。

    ``c12`` 是固定图像侧与前两条 caption 均值的交叉 HSIC；``hx`` 是图像侧
    自 HSIC。返回逐 r 的 ``s_hat / p_matrix / p_sb``。``rho`` 由同一对分量
    ``sqrt(b12/v12)`` 得到；非正时对应字段为 None。
    """
    rho = math.sqrt(b12 / v12) if b12 > 0 and v12 > 0 else None
    out = {"rho2": (b12 / v12 if b12 > 0 and v12 > 0 else None),
           "rho": rho, "r": {}}
    for r in r_values:
        s = curve_s_hat(b12, v12, w12, r)
        p = c12 / math.sqrt(hx * s) if hx > 0 and s > 0 else None
        psb = None
        if rho is not None and hx > 0 and b12 > 0:
            a_sb = sb_reliability(rho, r)
            # c12/sqrt(hx*b12) 是 r→∞ 的 CKA 预测；乘 SB reliability。
            c_inf = c12 / math.sqrt(hx * b12)
            psb = c_inf * a_sb
        out["r"][str(r)] = {"s_hat": s, "p_matrix": p, "p_sb": psb}
    return out


# ---------------------------------------------------------------------------
# 顶层场景张量工具
# ---------------------------------------------------------------------------


def as_scene_obs(value: torch.Tensor, n_scenes: int, n_obs: int, name: str) -> torch.Tensor:
    """把 ``[N*R,d]`` 或 ``[N,R,d]`` 特征规范成 ``[N,R,d]`` 并校验。"""
    t = torch.as_tensor(value, dtype=torch.float64)
    if t.dim() == 2:
        if t.size(0) != n_scenes * n_obs:
            raise ValueError(
                f"{name}: [N*R,d] 行数 {t.size(0)} != {n_scenes}*{n_obs}")
        t = t.reshape(n_scenes, n_obs, -1)
    elif t.dim() == 3:
        if tuple(t.shape[:2]) != (n_scenes, n_obs):
            raise ValueError(
                f"{name}: 期望 [N,R,d]={n_scenes,n_obs,'d'}，得到 {tuple(t.shape)}")
    else:
        raise ValueError(f"{name}: 需要 [N*R,d] 或 [N,R,d]，得到 {tuple(t.shape)}")
    if t.size(-1) == 0:
        raise ValueError(f"{name}: 特征维为 0")
    return t


def fit_pca_basis(h: torch.Tensor, k: int) -> tuple[torch.Tensor, torch.Tensor] | None:
    """拟合去前 k 个主成分所需的 ``(mean, vh)``；k<=0 返回 None。"""
    if k <= 0:
        return None
    n, d = h.shape
    kk = min(k, n - 1, d)
    if kk <= 0:
        return None
    mean = h.mean(dim=0, keepdim=True)
    _u, _s, vh = torch.linalg.svd(h - mean, full_matrices=False)
    return mean, vh[:kk]


def apply_pca_residuals(h: torch.Tensor, basis) -> torch.Tensor:
    """用 :func:`fit_pca_basis` 的基去掉前 k 个 PC。

    返回 centered residual（不加回均值）；:func:`linear_gram` 仍会再减一次
    当前输入均值，因此两者等价。PCA 基在 scene-mean 特征上拟合，再用于该
    模态的每一条 caption 观测。
    """
    if basis is None:
        return h
    mean, vh = basis
    hc = h - mean
    return hc - (hc @ vh.t()) @ vh


def _cka_parts(c: float, hx: float, hy: float) -> float | None:
    return cka_from_hsic(c, hx, hy)


def audit_pair(
    x: torch.Tensor,
    y: torch.Tensor,
    *,
    bootstrap: int = 0,
    seed: int = 403,
    r_values: tuple[int, ...] = (3, 4, 5),
    disjoint_r: int = 3,
    permutations: int = 0,
) -> dict:
    """单图像观测 + R 个文本观测的完整可靠性分解。

    参数
    ----
    x : ``[N,dx]``，每个 scene 唯一图像观测（Ax=1）。
    y : ``[N,R,dy]``，同 scene 的 R 个文本观测。
    bootstrap : scene-level multiplicity 次数；0 跳过。
    r_values : 需要观测/预测的平均观测数；r<=R。
    disjoint_r : 用前两条 caption 校准、用其后的 disjoint_r 条观测检验的
        观测数；要求 ``2 + disjoint_r <= R``。这是有限 R 下唯一不共享
        caption 的干净预测检验。

    返回可直接 JSON 序列化的 dict；非正的 b/v 对应字段为 None。
    """
    if x.dim() != 2:
        raise ValueError(f"x 需要 [N,dx]（每 scene 一个图像观测），得到 {tuple(x.shape)}")
    if y.dim() != 3:
        raise ValueError(f"y 需要 [N,R,dy]，得到 {tuple(y.shape)}")
    n, r, _dy = y.shape
    if x.size(0) != n:
        raise ValueError(f"scene 数不一致：x={x.size(0)} y={n}")
    if r < 2:
        raise ValueError("至少需要 2 个文本观测")
    if any(rr < 1 or rr > r for rr in r_values):
        raise ValueError(f"r_values 必须在 [1,{r}] 内：{r_values}")
    if disjoint_r is not None and 2 + disjoint_r > r:
        raise ValueError(f"disjoint_r={disjoint_r} 需要 2+disjoint_r<={r}")

    x = x.to(torch.float64)
    y = y.to(torch.float64)
    gx = linear_gram(x)
    gy = [linear_gram(y[:, j, :]) for j in range(r)]

    def mean_gram(indices: tuple[int, ...] | list[int]) -> torch.Tensor:
        h = y[:, list(indices), :].mean(dim=1)
        return linear_gram(h)

    g_mean_all = mean_gram(list(range(r)))
    hx_t = hsic_unbiased(gx, gx)
    hx = float(hx_t)

    b_t, v_t = modality_components_fast(gy)
    b, v = float(b_t), float(v_t)

    # W 的直接估计：两个独立观测之差的协方差为 2W，HSIC(D,D)/4。
    w_pairs = []
    gd_cache: dict[tuple[int, int], torch.Tensor] = {}
    for j in range(r):
        for k in range(j + 1, r):
            d = y[:, j, :] - y[:, k, :]
            gd = linear_gram(d)
            gd_cache[(j, k)] = gd
            w_pairs.append(float(hsic_unbiased(gd, gd)) / 4.0)
    w = sum(w_pairs) / len(w_pairs) if w_pairs else None
    cross_bw = (v - b - w) / 2.0 if w is not None else None

    c_all = float(hsic_unbiased(gx, g_mean_all))
    hy_all = float(hsic_unbiased(g_mean_all, g_mean_all))
    raw_each = [observed_cka(gx, gy[j]) for j in range(r)]
    raw_mean = sum(raw_each) / len(raw_each)
    # A1 诊断：每条 caption 的 V_j、与图像的 c_j，以及 j≠k 的 B_jk。
    # 若 B_jk 随 caption 对/序号显著变化，说明可交换性或“所有 cross 相等”
    # 不成立，两观测 calibration 不能代表全部观测。
    v_each = [float(hsic_unbiased(gy[j], gy[j])) for j in range(r)]
    c_each = [float(hsic_unbiased(gx, gy[j])) for j in range(r)]
    b_matrix = [[float(hsic_unbiased(gy[j], gy[k])) for k in range(r)]
                for j in range(r)]

    def derived(c: float, bv: float, vv: float, hy: float) -> dict:
        rho = math.sqrt(bv / vv) if bv > 0 and vv > 0 else None
        raw_model = _cka_parts(c, hx, vv)
        star = _cka_parts(c, hx, bv)
        avg = _cka_parts(c, hx, hy)
        a_r = math.sqrt(bv / hy) if bv > 0 and hy > 0 else None
        ratio = (star / raw_model
                 if star is not None and raw_model not in (None, 0.0) else None)
        return {
            "b": bv, "v": vv, "w": w, "cross_bw": cross_bw,
            "c": c, "hx": hx, "hy_mean_r": hy,
            "reliability1": rho, "a_mean_r": a_r,
            "raw_model": raw_model,
            "cka_star": star,
            "cka_mean_r": avg,
            "star_over_raw_model": ratio,
        }

    base = derived(c_all, b, v, hy_all)
    base.update({
        "raw_each_caption": raw_each,
        "raw_mean_pairwise": raw_mean,
        "star_over_raw_direct": (
            base["cka_star"] / raw_mean
            if base["cka_star"] is not None and raw_mean not in (None, 0.0)
            else None),
        "avg5_over_raw_direct": (
            base["cka_mean_r"] / raw_mean
            if base["cka_mean_r"] is not None and raw_mean not in (None, 0.0)
            else None),
        "w_pair_values": w_pairs,
        "v_each_caption": v_each,
        "c_each_caption": c_each,
        "b_matrix": b_matrix,
        "b_offdiag_mean": (sum(b_matrix[j][k] for j in range(r) for k in range(r)
                               if j != k) / (r * (r - 1))),
        "b_offdiag_min": min(b_matrix[j][k] for j in range(r) for k in range(r)
                             if j != k),
        "b_offdiag_max": max(b_matrix[j][k] for j in range(r) for k in range(r)
                             if j != k),
        "n": n, "r": r,
    })

    # 两观测 calibration（论文 §3.5）。
    b12 = float(hsic_unbiased(gy[0], gy[1]))
    v12 = float((hsic_unbiased(gy[0], gy[0]) + hsic_unbiased(gy[1], gy[1])) / 2.0)
    gd01 = gd_cache[(0, 1)]
    w12 = float(hsic_unbiased(gd01, gd01)) / 4.0
    g12 = mean_gram([0, 1])
    c12 = float(hsic_unbiased(gx, g12))
    curve = predict_curve(
        b12=b12, v12=v12, w12=w12, c12=c12, hx=hx,
        r_values=list(r_values))

    # 直接观测：前缀、全部等大小子集、以及（可行时）与 calibration 不相交的
    # 后三条 caption。r=4/5 在 R=5 时必然与前两条重叠，必须标 shared。
    from itertools import combinations
    obs = {}
    for rr in r_values:
        prefix_idx = tuple(range(rr))
        g_prefix = mean_gram(prefix_idx)
        o_prefix = observed_cka(gx, g_prefix)
        subset_vals = []
        for idx in combinations(range(r), rr):
            g_sub = mean_gram(idx)
            subset_vals.append(observed_cka(gx, g_sub))
        obs[str(rr)] = {
            "prefix_first_r": o_prefix,
            "subsets_mean": sum(subset_vals) / len(subset_vals),
            "subsets_values": subset_vals,
            "n_subsets": len(subset_vals),
            "every_subset_intersects_calibration01": rr > (r - 2),
        }
        pred = curve["r"][str(rr)]["p_matrix"]
        pred_sb = curve["r"][str(rr)]["p_sb"]
        obs[str(rr)]["e_subsets_mean"] = (
            obs[str(rr)]["subsets_mean"] - pred
            if pred is not None else None)
        obs[str(rr)]["e_sb_subsets_mean"] = (
            obs[str(rr)]["subsets_mean"] - pred_sb
            if pred_sb is not None else None)

    disjoint = None
    if disjoint_r is not None and 2 + disjoint_r <= r:
        idx = tuple(range(2, 2 + disjoint_r))
        g_dis = mean_gram(idx)
        o_dis = observed_cka(gx, g_dis)
        pred3 = curve["r"].get(str(disjoint_r), {}).get("p_matrix")
        pred3sb = curve["r"].get(str(disjoint_r), {}).get("p_sb")
        disjoint = {
            "r": disjoint_r,
            "caption_indices": list(idx),
            "observed": o_dis,
            "p_matrix": pred3,
            "p_sb": pred3sb,
            "e_matrix": o_dis - pred3 if pred3 is not None else None,
            "e_sb": o_dis - pred3sb if pred3sb is not None else None,
            "note": "prediction uses captions 0,1; observation uses disjoint captions",
        }

    # 所有有序的 (calibration 2 条, disjoint observation 3 条) 划分。
    # R=5 时共有 C(5,2)=10 对 calibration；每对的补集正好 3 条。
    partition_values = []
    if disjoint_r is not None and 2 + disjoint_r == r:
        from itertools import combinations as _comb
        for cal in _comb(range(r), 2):
            held = tuple(j for j in range(r) if j not in cal)
            if len(held) != disjoint_r:
                continue
            b_cal = float(hsic_unbiased(gy[cal[0]], gy[cal[1]]))
            v_cal = float((hsic_unbiased(gy[cal[0]], gy[cal[0]])
                           + hsic_unbiased(gy[cal[1]], gy[cal[1]])) / 2.0)
            gd_cal = gd_cache[tuple(sorted(cal))]
            w_cal = float(hsic_unbiased(gd_cal, gd_cal)) / 4.0
            g_cal = mean_gram(cal)
            c_cal = float(hsic_unbiased(gx, g_cal))
            pc = predict_curve(
                b12=b_cal, v12=v_cal, w12=w_cal, c12=c_cal, hx=hx,
                r_values=[disjoint_r])["r"][str(disjoint_r)]
            g_held = mean_gram(held)
            o_held = observed_cka(gx, g_held)
            pm, ps = pc["p_matrix"], pc["p_sb"]
            partition_values.append({
                "calibration": list(cal), "held_out": list(held),
                "observed": o_held, "p_matrix": pm, "p_sb": ps,
                "e_matrix": o_held - pm if pm is not None else None,
                "e_sb": o_held - ps if ps is not None else None,
                "b_cal": b_cal, "v_cal": v_cal, "w_cal": w_cal,
                "rho_cal": math.sqrt(b_cal / v_cal)
                if b_cal > 0 and v_cal > 0 else None,
            })
    curve["all_disjoint_partitions"] = {
        "r_obs": disjoint_r,
        "n_partitions": len(partition_values),
        "values": partition_values,
        "mae_matrix_mean": (
            sum(abs(v["e_matrix"]) for v in partition_values
                if v["e_matrix"] is not None)
            / max(1, sum(v["e_matrix"] is not None for v in partition_values))),
        "mean_e_matrix": (
            sum(v["e_matrix"] for v in partition_values if v["e_matrix"] is not None)
            / max(1, sum(v["e_matrix"] is not None for v in partition_values))),
        "mae_sb_mean": (
            sum(abs(v["e_sb"]) for v in partition_values if v["e_sb"] is not None)
            / max(1, sum(v["e_sb"] is not None for v in partition_values))),
    } if partition_values else None

    curve["observed"] = obs
    curve["disjoint_test"] = disjoint
    curve["calibration2"] = {"b12": b12, "v12": v12, "w12": w12, "c12": c12}

    # scene-level weighted bootstrap。只保留主判据需要的标量，避免巨大的
    # draw×subset 矩阵；子集观测的不确定性由 subsets 描述统计给出。
    boot = None
    if bootstrap and bootstrap > 0:
        gen = torch.Generator().manual_seed(seed)
        draws: dict[str, list[float]] = {
            "raw_model": [], "cka_star": [], "cka_mean_r": [],
            "reliability1": [], "star_over_raw_model": [],
        }
        if disjoint is not None:
            draws.update({"disjoint_observed": [], "disjoint_p": [],
                          "disjoint_e": [], "disjoint_e_sb": []})
        g_dis = mean_gram(tuple(range(2, 2 + disjoint_r))) if disjoint else None
        for _ in range(int(bootstrap)):
            idx = torch.multinomial(
                torch.ones(n, dtype=torch.float64), n, replacement=True,
                generator=gen)
            # multiplicity：每个原始 scene 被抽中的次数，长度 n、和为 n。
            omega = torch.bincount(idx, minlength=n).to(torch.float64)
            hx_w = float(hsic_weighted(gx, gx, omega))
            bw_w, vw_w = modality_components_fast(gy, omega=omega)
            bwf, vwf = float(bw_w), float(vw_w)
            c_w = float(hsic_weighted(gx, g_mean_all, omega))
            hy_w = float(hsic_weighted(g_mean_all, g_mean_all, omega))
            star = _cka_parts(c_w, hx_w, bwf)
            raw = _cka_parts(c_w, hx_w, vwf)
            avg = _cka_parts(c_w, hx_w, hy_w)
            draws["cka_star"].append(star if star is not None else float("nan"))
            draws["raw_model"].append(raw if raw is not None else float("nan"))
            draws["cka_mean_r"].append(avg if avg is not None else float("nan"))
            rho = math.sqrt(bwf / vwf) if bwf > 0 and vwf > 0 else float("nan")
            draws["reliability1"].append(rho)
            draws["star_over_raw_model"].append(
                star / raw if star is not None and raw not in (None, 0.0)
                else float("nan"))
            if disjoint is not None and g_dis is not None:
                hy_d = float(hsic_weighted(g_dis, g_dis, omega))
                c_d = float(hsic_weighted(gx, g_dis, omega))
                o_d = _cka_parts(c_d, hx_w, hy_d)
                b12w = float(hsic_weighted(gy[0], gy[1], omega))
                v12w = float((hsic_weighted(gy[0], gy[0], omega)
                              + hsic_weighted(gy[1], gy[1], omega)) / 2.0)
                w12w = float(hsic_weighted(gd01, gd01, omega)) / 4.0
                c12w = float(hsic_weighted(gx, g12, omega))
                s3w = curve_s_hat(b12w, v12w, w12w, disjoint_r)
                p_w = (c12w / math.sqrt(hx_w * s3w)
                       if hx_w > 0 and s3w > 0 else None)
                rho_w = math.sqrt(b12w / v12w) if b12w > 0 and v12w > 0 else None
                psb_w = None
                if rho_w is not None and hx_w > 0 and b12w > 0:
                    psb_w = (c12w / math.sqrt(hx_w * b12w)
                             * sb_reliability(rho_w, disjoint_r))
                draws["disjoint_observed"].append(
                    o_d if o_d is not None else float("nan"))
                draws["disjoint_p"].append(
                    p_w if p_w is not None else float("nan"))
                draws["disjoint_e"].append(
                    o_d - p_w if o_d is not None and p_w is not None
                    else float("nan"))
                draws["disjoint_e_sb"].append(
                    o_d - psb_w if o_d is not None and psb_w is not None
                    else float("nan"))
        boot = {k: {"ci95": percentile_ci(v), "valid": int(
            sum(math.isfinite(f) for f in v)), "n": len(v),
            "mean": (sum(f for f in v if math.isfinite(f))
                     / max(1, sum(math.isfinite(f) for f in v)))}
            for k, v in draws.items()}

    null = None
    if permutations and permutations > 0:
        gen = torch.Generator().manual_seed(seed + 17)
        # (1) pairing null：只置换图像 scene 行，文本 B/V 与 hy 保持不变。
        #     这样 CKA_star/raw null 使用各自观测到的分母，检验的是“图-文
        #     配对是否超过偶然”，而不是把 b 打散后制造无定义比值。
        c_pair, star_pair, raw_pair, avg_pair = [], [], [], []
        # (2) reliability null：整组 caption 随 scene 置换，破坏跨 caption
        #     同 scene 协方差，预期 b->0；只用于 sanity，不构造 star 比值。
        b_null = []
        for _ in range(int(permutations)):
            perm = torch.randperm(n, generator=gen)
            gx_p = linear_gram(x[perm])
            cp = float(hsic_unbiased(gx_p, g_mean_all))
            c_pair.append(cp)
            star_pair.append(_cka_parts(cp, hx, b) or float("nan"))
            raw_pair.append(_cka_parts(cp, hx, v) or float("nan"))
            avg_pair.append(_cka_parts(cp, hx, hy_all) or float("nan"))

            # 可靠性 null 必须对每条 caption **独立**重排 scene；整组一起
            # 置换只是同时重排所有 Gram 的行/列，不会改变任何 HSIC。
            gy_p = []
            for j in range(r):
                perm_j = torch.randperm(n, generator=gen)
                gy_p.append(linear_gram(y[perm_j, j, :]))
            bp, _vp = modality_components_fast(gy_p)
            b_null.append(float(bp))
        null = {
            "permutations": int(permutations),
            "pairing": {
                "c_mean": sum(c_pair) / len(c_pair),
                "c_values": c_pair,
                "cka_star_values": star_pair,
                "cka_star_ci95": percentile_ci(star_pair),
                "cka_star_p95": (float(torch.quantile(
                    torch.tensor(star_pair, dtype=torch.float64), 0.95))
                    if all(math.isfinite(v) for v in star_pair) else None),
                "cka_star_observed": base["cka_star"],
                "raw_values": raw_pair,
                "cka_mean_values": avg_pair,
                "note": "permute image scenes only; text reliability denominators fixed; one-sided pairing null",
            },
            "reliability": {
                "b_mean": sum(b_null) / len(b_null),
                "b_values": b_null,
                "b_observed": b,
                "note": "independent scene permutation per caption; cross-caption b should collapse toward 0 while each v_j is permutation-invariant",
            },
        }

    return {
        "components_all_r": base,
        "curve": curve,
        "bootstrap": boot,
        "permutation_null": null,
    }


def percentile_ci(values: list[float] | torch.Tensor, level: float = 0.95) -> list[float] | None:
    """忽略 NaN/None 的 percentile 区间；有效样本不足时返回 None。"""
    vals = []
    for v in values:
        if v is None:
            continue
        f = float(v)
        if math.isfinite(f):
            vals.append(f)
    if len(vals) < 20:
        return None
    t = torch.tensor(vals, dtype=torch.float64)
    alpha = (1.0 - level) / 2.0
    lo = torch.quantile(t, alpha).item()
    hi = torch.quantile(t, 1.0 - alpha).item()
    return [float(lo), float(hi)]
