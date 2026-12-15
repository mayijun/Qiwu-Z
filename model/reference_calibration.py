"""参考故障率的外部校准：Hoeffding 上界 + 二项分位 → `f_max`（DEV §2.2.124.2）。

G4 的多数规则要求 `R > 2·f_max`，而 `f_max` 必须是**部署时故障参考数**的上界。
独立假设下的两段校准（各用 `alpha/2`，总失败概率 ≤ `alpha`）：

1. 校准集（`n` 条带标签参考）给出故障比例上界
   `p_hi = p_hat + sqrt(ln(2/alpha)/(2n))`（Hoeffding）；
2. 部署集 `R` 个参考的故障数服从 `Bin(R, p)`，取 `p_hi` 下的
   `1-alpha/2` 分位 `f_max`，即 `P(Bin(R,p_hi) > f_max) <= alpha/2`。

再由计数引理（Lean `clean_majority_of_fmax`）
`f <= f_max ∧ 2·f_max < R ⇒ f < R - f`，多数派必为干净参考。
`certifiable=False` 时调用方必须 abstain（fail-closed）。

**三种校准口径（`dependence`）。**

- `"iid"`（默认，摘要统计）：`f_max` 取 Beta-二项分位，**要求 `rho = 0`**。
- `"cantelli"`（摘要统计 + 已知 ρ 上界）：分布无关的单侧 Cantelli 界
  `f_max = max(iid 分位, ceil(R·p_hi + sqrt(Var·(1-α)/α)) - 1)`；
  对任意依赖成立，但 ρ 稍大就只能拒绝（`correlation_budget`）。
- `"quantile"`（原始掩码，推荐给相关故障）：DKW 分位校准，
  直接取逐配置故障计数的经验 `1-α+eps` 分位，**不假设独立、相关结构或矩**；
  要求校准与部署同分布，且 `n_cfg >= ln(1/delta)/(2·alpha²)` 才能给非平凡界
  （v33：R=50、ρ=0.1、n_cfg=2000 时 `f_max`=17、coverage 0.993，
  而 Cantelli 在同格拒绝）。`rho_upper_bound` 只是诊断量：逐对乘积的
  有限样本界在 p 小时极松，不足以用于认证。

三种口径的守卫都是**原始计数** `R > 2·f_max`。不能用设计效应 `R_eff`
顶替它：`R_eff > 2·f_max` 通过时 `f_max` 仍可能被违反 10% 以上
（v32：R=50、ρ=0.02 时 coverage 0.907，而承诺是 1−α=0.95），
`R_eff` 只保留为**诊断量**（`effective_refs` / 字段 `n_eff`），不是认证判据。

本模块只做校准与计数，不估计帧、不参与前向；相关性只在 `cantelli`
（给定 ρ）与 `quantile`（绕过 ρ）两条路径上被处理。
"""

from __future__ import annotations

import math
from dataclasses import dataclass


@dataclass(frozen=True)
class FmaxCalibration:
    p_hat: float
    p_hi: float
    f_max: int
    certifiable: bool
    n_cal: int
    n_refs: int
    rho: float = 0.0
    n_eff: float = 0.0
    label_error: float = 0.0
    dependence: str = "iid"
    f_max_iid: int = -1
    f_max_cantelli: int = -1
    alpha: float = 0.05


def design_effect(n_refs: int, rho: float) -> float:
    """等相同时，`R` 个伯努利票的有效样本量膨胀因子 `1+(R-1)ρ`。"""
    if not (0.0 <= rho <= 1.0):
        raise ValueError(f"calibration: rho 必须在 [0,1]，收到 {rho}")
    return 1.0 + (n_refs - 1) * rho


def effective_refs(n_refs: int, rho: float) -> float:
    """等相同时的有效参考数 `R_eff = R / (1+(R-1)ρ)`（v12 的 ρ=1 ⇒ 1）。"""
    return n_refs / design_effect(n_refs, rho)


def hoeffding_upper(p_hat: float, n: int, alpha: float = 0.05) -> float:
    """故障比例的 Hoeffding 单侧上界（截断到 [0,1]）。"""
    if n < 0:
        raise ValueError(f"calibration: n 必须 >= 0，收到 {n}")
    if not (0.0 < alpha < 1.0):
        raise ValueError(f"calibration: alpha 必须在 (0,1)，收到 {alpha}")
    if not (0.0 <= p_hat <= 1.0):
        raise ValueError(f"calibration: p_hat 必须在 [0,1]，收到 {p_hat}")
    if n == 0:
        return 1.0
    return min(1.0, p_hat + math.sqrt(math.log(1.0 / alpha) / (2.0 * n)))


def binomial_upper_count(n: int, p: float, alpha: float) -> int:
    """最小的 `k` 使 `P(Bin(n,p) <= k) >= 1-alpha`。"""
    if n <= 0:
        return 0
    cdf = 0.0
    for k in range(n + 1):
        cdf += math.comb(n, k) * (p ** k) * ((1.0 - p) ** (n - k))
        if cdf >= 1.0 - alpha:
            return k
    return n


def beta_binomial_upper_count(n_refs: int, m_faulty: int, n_cal: int,
                              alpha: float = 0.05) -> int:
    """Beta-二项预测上界：`f_max` 使 `P(f_deploy > f_max) <= alpha`。

    校准集 `m_faulty/n_cal` 配均匀先验 `Beta(1,1)` 得后验
    `Beta(m+1, n-m+1)`；部署集 `R` 个参考的故障数服从 Beta-二项分布。
    比"先估比例再套二项分位"少一层保守性，且只用单侧 `alpha`。
    """
    if n_refs <= 0:
        return 0
    a = m_faulty + 1.0
    b = (n_cal - m_faulty) + 1.0
    log_norm = math.lgamma(a) + math.lgamma(b) - math.lgamma(a + b)
    cdf = 0.0
    for k in range(n_refs + 1):
        log_p = (math.log(math.comb(n_refs, k))
                 + math.lgamma(k + a) + math.lgamma(n_refs - k + b)
                 - math.lgamma(n_refs + a + b) - log_norm)
        cdf += math.exp(log_p)
        if cdf >= 1.0 - alpha:
            return k
    return n_refs


def cantelli_upper_count(n_refs: int, p: float, rho: float = 0.0,
                         alpha: float = 0.05) -> int:
    """分布无关的故障计数上界（单侧 Cantelli / Chebyshev）。

    设 `S = Σ X_i`、`P(X_i=1) ≤ p`、两两相关不超过 `rho`，则
    `E S ≤ R·p`、`Var S ≤ R·p_v·(1+(R-1)ρ)`，`p_v = max_{p'≤p} p'(1-p')`。
    对**任意依赖结构**，`P(S ≥ E S + t) ≤ Var/(Var+t²)`；取
    `t = sqrt(Var·(1-alpha)/alpha)` 即得 `P(S > f_max) ≤ alpha`，
    其中 `f_max = ceil(E S + t) - 1`（整数化后仍成立）。
    只用一阶与二阶矩，不假设独立、可交换或任何混合分布。
    """
    if n_refs < 0:
        raise ValueError(f"calibration: n_refs 必须 >= 0，收到 {n_refs}")
    if not (0.0 <= p <= 1.0):
        raise ValueError(f"calibration: p 必须在 [0,1]，收到 {p}")
    if not (0.0 < alpha < 1.0):
        raise ValueError(f"calibration: alpha 必须在 (0,1)，收到 {alpha}")
    if n_refs == 0:
        return 0
    p_var = 0.25 if p >= 0.5 else p * (1.0 - p)
    var = n_refs * p_var * design_effect(n_refs, rho)
    mu = n_refs * p
    if var <= 0.0:
        return min(n_refs, max(0, int(math.ceil(mu)) - 1))
    t = math.sqrt(var * (1.0 - alpha) / alpha)
    return min(n_refs, max(0, int(math.ceil(mu + t)) - 1))


def correlation_budget(p_hi: float, alpha: float = 0.05) -> float:
    """大 `R` 下仍可认证的相关性上界 `ρ_crit`（Cantelli 计数界 `< R/2`）。

    由 `f_max/R → p_hi + sqrt(p_v·ρ·(1-alpha)/alpha) < 1/2` 解出
    `ρ < (1/2-p_hi)²·alpha/((1-alpha)·p_v)`，`p_v = max_{p'≤p_hi} p'(1-p')`。
    该界与 `R` 无关：`p_hi ≥ 1/2` 或 `ρ ≥ ρ_crit` 时，加多少参考都无法认证。
    """
    if not (0.0 <= p_hi <= 1.0):
        raise ValueError(f"calibration: p_hi 必须在 [0,1]，收到 {p_hi}")
    if not (0.0 < alpha < 1.0):
        raise ValueError(f"calibration: alpha 必须在 (0,1)，收到 {alpha}")
    if p_hi >= 0.5:
        return 0.0
    p_var = p_hi * (1.0 - p_hi)
    if p_var <= 0.0:
        return 1.0
    return min(1.0, ((0.5 - p_hi) ** 2 * alpha) / ((1.0 - alpha) * p_var))


def _as_masks(masks) -> list:
    """校验并复制校准掩码：非空、等长、只含 0/1。"""
    rows = [[int(v) for v in row] for row in masks]
    if not rows:
        raise ValueError("calibration: masks 不能为空")
    width = len(rows[0])
    if width == 0:
        raise ValueError("calibration: masks 的每行必须非空")
    for row in rows:
        if len(row) != width:
            raise ValueError("calibration: masks 各行长度必须一致")
        if any(v not in (0, 1) for v in row):
            raise ValueError("calibration: masks 只能含 0/1")
    return rows


def profile_upper(masks, alpha: float = 0.05) -> tuple:
    """故障率的点估计与 Hoeffding 上界，按**配置**而非标签计有效样本量。

    每个配置的故障比例 `mean_i X_ki` 落在 [0,1] 且跨配置独立，故
    `p_hi = p_hat + sqrt(ln(1/alpha)/(2·n_cfg))`。相关掩码下 `n_cfg·R`
    个标签并不独立，用标签数会严重低估区间（v32）。
    """
    if not (0.0 < alpha < 1.0):
        raise ValueError(f"calibration: alpha 必须在 (0,1)，收到 {alpha}")
    rows = _as_masks(masks)
    n_cfg = len(rows)
    width = len(rows[0])
    p_hat = sum(sum(r) for r in rows) / (n_cfg * width)
    eps = math.sqrt(math.log(1.0 / alpha) / (2.0 * n_cfg))
    return p_hat, min(1.0, p_hat + eps)


def profile_interval(masks, alpha: float = 0.05) -> tuple:
    """故障率的双侧 Hoeffding 区间（按配置计有效样本量，各侧 `alpha/2`）。"""
    if not (0.0 < alpha < 1.0):
        raise ValueError(f"calibration: alpha 必须在 (0,1)，收到 {alpha}")
    rows = _as_masks(masks)
    n_cfg = len(rows)
    width = len(rows[0])
    p_hat = sum(sum(r) for r in rows) / (n_cfg * width)
    eps = math.sqrt(math.log(2.0 / alpha) / (2.0 * n_cfg))
    return p_hat, max(0.0, p_hat - eps), min(1.0, p_hat + eps)


def rho_upper_bound(masks, alpha: float = 0.05) -> float:
    """两两相关的一致上界（逐对 Hoeffding + `C(R,2)` 对并集界）。

    可交换性下 `ρ = (E[X_iX_j] - p²)/(p(1-p))`；对每对用 `Y_k = X_ki·X_kj`
    的 Hoeffding 上界 `mu_hi` 与 `p` 的下界 `p_lo` 代入。该比值对 `mu` 单调增、
    对 `p` 单调减（`p ≤ 1/2`），故 `(mu_hi - p_lo²)/(p_lo(1-p_lo))` 是上界。
    预算：`p` 与 `C(R,2)` 对并集各用 `alpha/2`。`p_lo = 0` 或 `p_hi ≥ 1/2`
    时返回 1（此时计数判据已不可能成立，fail-closed）。
    """
    if not (0.0 < alpha < 1.0):
        raise ValueError(f"calibration: alpha 必须在 (0,1)，收到 {alpha}")
    rows = _as_masks(masks)
    n_cfg = len(rows)
    width = len(rows[0])
    pairs = width * (width - 1) // 2
    if pairs == 0:
        return 0.0
    half = alpha / 2.0
    eps_pairs = math.sqrt(math.log(pairs / half) / (2.0 * n_cfg))
    p_hat, p_lo, p_hi = profile_interval(rows, alpha)
    if p_lo <= 0.0 or p_hi >= 0.5:
        return 1.0
    best = 0.0
    for i in range(width):
        for j in range(i + 1, width):
            mu_hat = sum(r[i] * r[j] for r in rows) / n_cfg
            mu_hi = min(1.0, mu_hat + eps_pairs)
            best = max(best, (mu_hi - p_lo * p_lo) / (p_lo * (1.0 - p_lo)))
    return min(1.0, max(0.0, best))


def quantile_fmax(masks, alpha: float = 0.04,
                  delta: float = 0.01) -> FmaxCalibration:
    """DKW 分位校准：`f_max` = 逐配置故障计数的经验 `1-alpha+eps` 分位。

    校准与部署配置同分布（可交换），`S_k = Σ_i X_ki`、`F_n` 为经验分布、
    `eps = sqrt(ln(1/delta)/(2n))`，取 `f_max = min{k : F_n(k) ≥ 1-alpha+eps}`。
    DKW 给出 `P(sup_k |F_n(k)-F(k)| > eps) ≤ delta`，故
    `P(F(f_max) < 1-alpha) ≤ delta`，再由 `F(f_max) ≥ 1-alpha` 得
    `P_deploy(S > f_max) ≤ alpha`；总失败 ≤ `alpha + delta`。

    关键：**不假设独立、可交换相关结构或任何矩**——计数分布本身已包含
    相关性，因此对相关故障同样成立（v33）。代价是要求校准与部署同分布，
    且分位分辨率受 `n_cfg` 限制。`rho` 不参与该口径（记 0，避免误用 ρ 守卫），
    `dependence="quantile"`。
    """
    rows = _as_masks(masks)
    return quantile_fmax_from_counts([sum(r) for r in rows], len(rows[0]),
                                     alpha=alpha, delta=delta)


def quantile_fmax_from_counts(counts, n_refs: int, alpha: float = 0.04,
                              delta: float = 0.01) -> FmaxCalibration:
    """`quantile_fmax` 的计数版：输入逐配置故障计数，不要求掩码。

    漂移后重新校准时只有计数（掩码可能已不在内存），因此把分位计算与
    掩码解析分开；语义与 `quantile_fmax` 完全一致。
    """
    if not (0.0 < alpha < 1.0) or not (0.0 < delta < 1.0):
        raise ValueError(
            f"calibration: alpha/delta 必须在 (0,1)，收到 {alpha}/{delta}")
    if alpha + delta >= 1.0:
        raise ValueError("calibration: alpha + delta 必须 < 1")
    if n_refs <= 0:
        raise ValueError(f"calibration: n_refs 必须 > 0，收到 {n_refs}")
    values = [int(c) for c in counts]
    if not values:
        raise ValueError("calibration: counts 不能为空")
    if any(c < 0 or c > n_refs for c in values):
        raise ValueError("calibration: counts 必须在 [0, n_refs]")
    n_cfg = len(values)
    ordered = sorted(values)
    eps = math.sqrt(math.log(1.0 / delta) / (2.0 * n_cfg))
    target = 1.0 - alpha + eps
    f_max = n_refs
    if target <= 1.0:
        need = int(math.ceil(target * n_cfg))
        f_max = ordered[min(max(need, 1), n_cfg) - 1]
    p_hat = sum(values) / (n_cfg * n_refs)
    p_hi = min(1.0, p_hat + math.sqrt(math.log(1.0 / alpha)
                                     / (2.0 * n_cfg)))
    return FmaxCalibration(p_hat=p_hat, p_hi=p_hi, f_max=f_max,
                           certifiable=bool(n_refs > 2 * f_max),
                           n_cal=n_cfg, n_refs=n_refs, rho=0.0,
                           n_eff=effective_refs(n_refs, 0.0),
                           dependence="quantile", f_max_iid=-1,
                           f_max_cantelli=-1, alpha=alpha + delta)


@dataclass(frozen=True)
class Recertification:
    """漂移后重新校准的结果：新 `f_max` + 独立留出验证。"""

    f_max: int
    certifiable: bool
    reopened: bool
    val_p_value: float
    val_exceedances: int
    n_cal: int
    n_val: int


def recertify_from_fresh(counts, n_refs: int, *, alpha: float = 0.04,
                         delta: float = 0.01,
                         val_fraction: float = 0.5) -> Recertification:
    """用**漂移后**的新鲜计数重新校准，并用独立留出集验证后才允许重开。

    前 `n_cal` 个计数做 DKW 分位（`alpha`/`delta` 各半预算），后 `n_val`
    个做单侧二项检验：`e_val = #{c > f_new}`、`p_val = P(Bin(n_val, alpha) ≥ e_val)`，
    只有 `p_val > delta`（无法拒绝"覆盖 ≥ 1−α"）且 `n_refs > 2·f_new` 才
    `reopened=True`。预算是 `δ_cal = δ/2`（校准）、`δ_val = δ`（验证误拒）：
    **以坏证书重开的概率 ≤ δ/2**（坏证书只能来自校准失效，验证不会创造
    有效性，只会减少重开）；代价是合格证书被误拒的概率 ≤ δ/2 + δ。
    计数必须来自**同一新分布**；混入旧 regime 的样本会让分位与验证同时失真。
    """
    if not (0.0 < val_fraction < 1.0):
        raise ValueError(
            f"calibration: val_fraction 必须在 (0,1)，收到 {val_fraction}")
    values = [int(c) for c in counts]
    if len(values) < 2:
        raise ValueError("calibration: 至少需要 2 个计数")
    if not (0.0 < alpha < 1.0) or not (0.0 < delta < 1.0):
        raise ValueError(
            f"calibration: alpha/delta 必须在 (0,1)，收到 {alpha}/{delta}")
    if alpha + delta >= 1.0:
        raise ValueError("calibration: alpha + delta 必须 < 1")
    n_cal = max(1, min(len(values) - 1, int(round(len(values) * val_fraction))))
    cal, val = values[:n_cal], values[n_cal:]
    calib = quantile_fmax_from_counts(cal, n_refs, alpha=alpha,
                                      delta=delta / 2.0)
    from .reference_monitor import binomial_tail
    e_val = sum(1 for c in val if c > calib.f_max)
    p_val = binomial_tail(len(val), alpha, e_val)
    reopened = bool(p_val > delta and calib.certifiable)
    return Recertification(f_max=calib.f_max,
                           certifiable=bool(calib.certifiable),
                           reopened=reopened, val_p_value=p_val,
                           val_exceedances=e_val, n_cal=n_cal,
                           n_val=len(val))


@dataclass(frozen=True)
class RecoveryDecision:
    """漂移后的恢复动作：重开 / 继续收集 / 退役。"""

    action: str
    reason: str
    f_max: int
    certifiable: bool


def decide_recovery(recert: Recertification, n_refs: int) -> RecoveryDecision:
    """把 `Recertification` 折成三选一动作（fail-closed 优先）。

    - `reopen`：留出验证通过且 `n_refs > 2·f_max`；
    - `retire`：`2·f_max >= n_refs`——新分布下数量规则已无法认证，
      继续收集也不会改变（`f_max` 由分布决定），应退役/换参考；
    - `keep_collecting`：可认证但留出验证未通过（样本不足或缓冲区混入
      旧 regime），继续收集并重试。
    """
    if n_refs <= 0:
        raise ValueError(f"calibration: n_refs 必须 > 0，收到 {n_refs}")
    if recert.reopened:
        return RecoveryDecision("reopen", "validated", recert.f_max,
                                bool(recert.certifiable))
    if not recert.certifiable or 2 * recert.f_max >= n_refs:
        return RecoveryDecision("retire", "not_certifiable_at_new_rate",
                                recert.f_max, False)
    return RecoveryDecision("keep_collecting", "validation_failed",
                            recert.f_max, True)


def certified_fmax(n_cal: int, m_faulty: int, n_refs: int,
                   alpha: float = 0.05, rho: float = 0.0,
                   label_error: float = 0.0,
                   dependence: str = "iid") -> FmaxCalibration:
    """由校准集给出 `f_max` 与是否满足 `R > 2·f_max`（原始计数）。

    `m_faulty` 为校准集中判为故障的参考数；`n_cal = 0` 视为无信息，
    返回 `p_hi = 1`、`f_max = R`、`certifiable = False`。
    `rho` 是参考间相关性估计：`iid` 模式要求它为 0（否则报错，避免把
    独立分位当相关情形的计数上界）；`cantelli` 模式把它放进方差，得到
    对任意依赖都成立的原始计数上界。两种模式的守卫都是 `R > 2·f_max`。
    `label_error` 是校准标签的最坏错误率（假阳+假阴上界）：先把
    `m` 上移 `ceil(label_error·n_cal)` 再算分位，得到稳健上界。
    """
    if m_faulty < 0 or m_faulty > n_cal:
        raise ValueError(
            f"calibration: m_faulty 必须在 [0,{n_cal}]，收到 {m_faulty}")
    if n_refs <= 0:
        raise ValueError(f"calibration: n_refs 必须 > 0，收到 {n_refs}")
    if not (0.0 <= label_error < 1.0):
        raise ValueError(
            f"calibration: label_error 必须在 [0,1)，收到 {label_error}")
    if dependence not in ("iid", "cantelli"):
        raise ValueError(
            f"calibration: dependence 必须是 iid/cantelli，收到 {dependence!r}")
    n_eff = effective_refs(n_refs, rho)
    m_eff = m_faulty
    if n_cal > 0 and label_error > 0.0:
        m_eff = min(n_cal, m_faulty + int(math.ceil(label_error * n_cal)))
    p_hat = (m_eff / n_cal) if n_cal > 0 else 1.0
    p_hi = hoeffding_upper(p_hat, n_cal, alpha / 2.0)
    f_iid = beta_binomial_upper_count(n_refs, m_eff, n_cal, alpha)
    if dependence == "iid":
        if rho != 0.0:
            raise ValueError(
                "calibration: iid 模式要求 rho=0；有相关性请用 "
                "dependence='cantelli'（设计效应 R_eff 不是计数上界）")
        f_cant = -1
        f_max = f_iid
    else:
        # p_hi 本身是 alpha/2 上界，计数界再用 alpha/2 ⇒ 总失败 ≤ alpha
        f_cant = cantelli_upper_count(n_refs, p_hi, rho, alpha / 2.0)
        f_max = max(f_iid, f_cant)
    certifiable = bool(n_refs > 2 * f_max)
    return FmaxCalibration(p_hat=p_hat, p_hi=p_hi, f_max=f_max,
                           certifiable=certifiable,
                           n_cal=n_cal, n_refs=n_refs, rho=rho, n_eff=n_eff,
                           label_error=label_error, dependence=dependence,
                           f_max_iid=f_iid, f_max_cantelli=f_cant, alpha=alpha)
