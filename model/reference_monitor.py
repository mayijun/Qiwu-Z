"""校准失效检测：对故障计数做分块二项检验（DEV §2.2.124.2；纯监控）。

`quantile_fmax` 的保证依赖"校准与部署同分布"。参考集变化（接入/退役、
域漂移、相关性变化）会让 `P(S > f_max)` 高于 `alpha`，而证书不会自己失效。
本模块只做**失效检测**，不修正 `f_max`：

- 取一个块内 `m` 个独立配置的故障计数，`e = #{S_k > f_max}`；
- 零假设 `H0: P(S > f_max) <= alpha`，`p_value = P(Bin(m, alpha) >= e)`；
- `p_value <= delta` 判漂移，证书作废（fail-closed，等重新校准）。

块互不重叠，所以每个块的误报率 `<= delta`；`K` 个块的长期误报率 `<= K·delta`
（union bound）。检测到漂移只做失效、不做自适应：漂移后的分布未知，
继续用旧 `f_max` 或现场外推都会破坏保证。

`EProcessMonitor` 是**随时有效**（anytime-valid）的替代：对超限指示
`X_t = 1{S_t > f_max}` 维护资本过程 `K_t = mean_j prod_s (1 + λ_j (X_s - alpha))`。
`H0` 下每个因子期望 `<= 1`，故 `K` 是非负上鞅；Ville 不等式给出
`P(sup_t K_t >= 1/delta) <= delta`，无需块边界或 α 花费即可每步都检验，
`p_value = min(1, 1/K_t)`。λ 网格避免依赖未知的漂移幅度。

`SwitchGate` 是热备接管的**切换门禁**：它把联合失效检验**条件化**在
"主集已经超限"的配置上（`P(B>f_b | A>f_a) <= alpha`），因此不受主集漂移
抬高联合率的干扰（v41）。无条件口径只在两边都健康时有效。

参考版本变化（接入/退役使参考集不再相同）直接判失效，不等计数检验。
本模块不参与前向、默认不被训练入口调用。
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import List, Sequence

REASONS = ("accumulating", "ok", "drift", "version_change", "already_invalid")


def binomial_tail(n: int, p: float, k: int) -> float:
    """`P(Bin(n, p) >= k)`；`n` 不超过几千时直接求和。"""
    if n < 0:
        raise ValueError(f"monitor: n 必须 >= 0，收到 {n}")
    if not (0.0 <= p <= 1.0):
        raise ValueError(f"monitor: p 必须在 [0,1]，收到 {p}")
    if k <= 0:
        return 1.0
    if k > n:
        return 0.0
    if p <= 0.0:
        return 0.0
    if p >= 1.0:
        return 1.0
    lp, lq = math.log(p), math.log1p(-p)
    lg = math.lgamma
    total = 0.0
    for j in range(k, n + 1):
        total += math.exp(lg(n + 1) - lg(j + 1) - lg(n - j + 1)
                          + j * lp + (n - j) * lq)
    return min(1.0, total)


@dataclass(frozen=True)
class DriftVerdict:
    drift: bool
    reason: str
    p_value: float
    exceedances: int
    window: int
    blocks_tested: int


def exceedance_test(counts: Sequence[int], f_max: int, *,
                    alpha: float = 0.05, delta: float = 0.01,
                    blocks_tested: int = 0) -> DriftVerdict:
    """单块单侧二项检验：`e` 个超过 `f_max` 的计数是否显著多于 `alpha·m`。"""
    if not (0.0 < alpha < 1.0) or not (0.0 < delta < 1.0):
        raise ValueError(
            f"monitor: alpha/delta 必须在 (0,1)，收到 {alpha}/{delta}")
    rows = [int(c) for c in counts]
    if not rows:
        raise ValueError("monitor: counts 不能为空")
    if any(c < 0 for c in rows):
        raise ValueError("monitor: counts 必须非负")
    m = len(rows)
    e = sum(1 for c in rows if c > int(f_max))
    p_value = binomial_tail(m, alpha, e)
    return DriftVerdict(drift=p_value <= delta,
                        reason="drift" if p_value <= delta else "ok",
                        p_value=p_value, exceedances=e, window=m,
                        blocks_tested=blocks_tested)


class CertificateMonitor:
    """分块监控：窗口满才检验，检验后清空；失效是吸收态。"""

    def __init__(self, f_max: int, *, alpha: float = 0.05,
                 delta: float = 0.01, window: int = 256,
                 reference_version: str = "") -> None:
        if window <= 0:
            raise ValueError(f"monitor: window 必须 > 0，收到 {window}")
        if not (0.0 < alpha < 1.0) or not (0.0 < delta < 1.0):
            raise ValueError(
                f"monitor: alpha/delta 必须在 (0,1)，收到 {alpha}/{delta}")
        self.f_max = int(f_max)
        self.alpha = float(alpha)
        self.delta = float(delta)
        self.window = int(window)
        self.reference_version = str(reference_version)
        self._buf: List[int] = []
        self._blocks = 0
        self._invalid = False

    @property
    def invalid(self) -> bool:
        return self._invalid

    @property
    def blocks_tested(self) -> int:
        return self._blocks

    def observe(self, counts: Sequence[int],
                reference_version: str | None = None) -> DriftVerdict:
        """喂入若干计数；窗口满时返回检验结果，否则返回 `accumulating`。"""
        if reference_version is not None and \
                str(reference_version) != self.reference_version:
            self._invalid = True
            return DriftVerdict(True, "version_change", 0.0, 0, 0, self._blocks)
        if self._invalid:
            return DriftVerdict(True, "already_invalid", 0.0, 0, 0,
                                self._blocks)
        for c in counts:
            value = int(c)
            if value < 0:
                raise ValueError("monitor: counts 必须非负")
            self._buf.append(value)
            if len(self._buf) >= self.window:
                verdict = exceedance_test(
                    self._buf, self.f_max, alpha=self.alpha,
                    delta=self.delta, blocks_tested=self._blocks + 1)
                self._blocks += 1
                self._buf = []
                if verdict.drift:
                    self._invalid = True
                return verdict
        seen = sum(1 for c in self._buf if c > self.f_max)
        return DriftVerdict(False, "accumulating", 1.0, seen, len(self._buf),
                            self._blocks)

    def reset(self, f_max: int, *, reference_version: str = "") -> None:
        """重新校准后解除失效并清空窗口。"""
        self.f_max = int(f_max)
        self.reference_version = str(reference_version)
        self._buf = []
        self._invalid = False


def default_lambdas(alpha: float, size: int = 8) -> tuple:
    """λ 网格：从 0.2 几何增长到 `0.95/alpha`（须 `< 1/alpha` 保证因子非负）。"""
    if not (0.0 < alpha < 1.0):
        raise ValueError(f"monitor: alpha 必须在 (0,1)，收到 {alpha}")
    lam_max = 0.95 / alpha
    lo = min(0.2, lam_max)
    if size <= 1 or lam_max <= lo * 1.5:
        return (lo,)
    ratio = (lam_max / lo) ** (1.0 / (size - 1))
    return tuple(lo * ratio ** i for i in range(size))


class EProcessMonitor:
    """Ville 型 anytime-valid 监控：`K_t >= 1/delta` 判漂移（吸收态）。

    对每个 λ 维护 `prod_s (1 + λ(X_s - alpha))` 的对数；报告用资本均值
    `K_t`（平均仍是上鞅）。`p_value = min(1, 1/K_t)`。
    """

    def __init__(self, f_max: int, *, alpha: float = 0.05,
                 delta: float = 0.01, lambdas: Sequence[float] | None = None,
                 epoch: int | None = None,
                 reference_version: str = "") -> None:
        if not (0.0 < alpha < 1.0) or not (0.0 < delta < 1.0):
            raise ValueError(
                f"monitor: alpha/delta 必须在 (0,1)，收到 {alpha}/{delta}")
        self.f_max = int(f_max)
        self.alpha = float(alpha)
        self.delta = float(delta)
        self.reference_version = str(reference_version)
        self._lams = tuple(float(v) for v in
                           (lambdas if lambdas else default_lambdas(alpha)))
        if not self._lams:
            raise ValueError("monitor: lambdas 不能为空")
        for lam in self._lams:
            if not (0.0 < lam < 1.0 / self.alpha):
                raise ValueError(
                    f"monitor: λ 必须在 (0, 1/alpha)，收到 {lam}")
        if epoch is not None and int(epoch) <= 0:
            raise ValueError(f"monitor: epoch 必须 > 0，收到 {epoch}")
        self.epoch = int(epoch) if epoch is not None else None
        self._logk: List[float] = [0.0] * len(self._lams)
        self._t = 0
        self._epoch_used = 0
        self._epoch_idx = 0
        # 无 epoch：常数 delta（纯 Ville）。有 epoch：第 k 段用
        # delta·6/(π²(k+1)²)，Σ_k = delta（多项式花费，比几何花费衰减慢）。
        self._delta_cur = self._spend(0) if self.epoch is not None \
            else float(delta)
        self._invalid = False

    def _spend(self, k: int) -> float:
        return self.delta * 6.0 / (math.pi ** 2 * (k + 1) ** 2)

    @property
    def invalid(self) -> bool:
        return self._invalid

    @property
    def steps(self) -> int:
        return self._t

    def _capital(self) -> float:
        peak = max(self._logk)
        if peak < -700.0:
            return 0.0
        mix = peak + math.log(sum(math.exp(v - peak) for v in self._logk)) \
            - math.log(len(self._lams))
        return math.exp(min(mix, 700.0))

    def observe(self, counts: Sequence[int],
                reference_version: str | None = None) -> DriftVerdict:
        if reference_version is not None and \
                str(reference_version) != self.reference_version:
            self._invalid = True
            return DriftVerdict(True, "version_change", 0.0, 0, self._t, 0)
        if self._invalid:
            return DriftVerdict(True, "already_invalid", 0.0, 0, self._t, 0)
        seen = 0
        for c in counts:
            value = int(c)
            if value < 0:
                raise ValueError("monitor: counts 必须非负")
            x = 1.0 if value > self.f_max else 0.0
            seen += int(x)
            for j, lam in enumerate(self._lams):
                self._logk[j] += math.log1p(lam * (x - self.alpha))
            self._t += 1
            self._epoch_used += 1
            capital = self._capital()
            if capital >= 1.0 / self._delta_cur:
                self._invalid = True
                window = self._epoch_used if self.epoch is not None else self._t
                return DriftVerdict(True, "drift",
                                    min(1.0, 1.0 / capital) if capital > 0 else 0.0,
                                    seen, window, 0)
            if self.epoch is not None and self._epoch_used >= self.epoch:
                self._epoch_idx += 1
                self._logk = [0.0] * len(self._lams)
                self._epoch_used = 0
                self._delta_cur = self._spend(self._epoch_idx)
                seen = 0
        capital = self._capital()
        p_value = 1.0 if capital <= 0.0 else min(1.0, 1.0 / capital)
        window = self._epoch_used if self.epoch is not None else self._t
        return DriftVerdict(False, "accumulating", p_value, seen, window, 0)

    def reset(self, f_max: int, *, reference_version: str = "") -> None:
        self.f_max = int(f_max)
        self.reference_version = str(reference_version)
        self._logk = [0.0] * len(self._lams)
        self._t = 0
        self._epoch_used = 0
        self._epoch_idx = 0
        self._delta_cur = self._spend(0) if self.epoch is not None \
            else self.delta
        self._invalid = False


class JointFailureMonitor:
    """监控两组参考是否**一起失效**（v39 的"证书不能共享失效源"）。

    观测 `Z_t = 1{A_t > f_a}·1{B_t > f_b}`；若两组独立且各自
    `P(A>f_a) <= alpha`、`P(B>f_b) <= alpha`，则 `E Z <= alpha^2`。
    把 `Z` 当作 0/1 观测喂给 `EProcessMonitor(f_max=0, alpha=alpha^2)`，
    即得 anytime-valid 的联合失效检测：报警 ⇒ 备用与主集相关，
    **它的证书不能当作独立证据使用**（切换前必须拒绝）。

    本类不估计相关系数，也不修改任何证书；只回答"能否把两组当独立"。
    """

    def __init__(self, f_max_a: int, f_max_b: int, *, alpha: float = 0.05,
                 delta: float = 0.01,
                 lambdas: Sequence[float] | None = None,
                 epoch: int | None = None) -> None:
        if not (0.0 < alpha < 1.0) or not (0.0 < delta < 1.0):
            raise ValueError(
                f"monitor: alpha/delta 必须在 (0,1)，收到 {alpha}/{delta}")
        self.f_max_a = int(f_max_a)
        self.f_max_b = int(f_max_b)
        self.null = float(alpha) ** 2
        self._mon = EProcessMonitor(0, alpha=self.null, delta=delta,
                                    lambdas=lambdas, epoch=epoch)

    @property
    def invalid(self) -> bool:
        return self._mon.invalid

    def observe(self, pairs: Sequence[Sequence[int]]) -> DriftVerdict:
        """喂入 (count_a, count_b) 对；返回联合失效检验结果。"""
        joint = []
        for pair in pairs:
            a, b = int(pair[0]), int(pair[1])
            if a < 0 or b < 0:
                raise ValueError("monitor: counts 必须非负")
            joint.append(1 if (a > self.f_max_a and b > self.f_max_b) else 0)
        return self._mon.observe(joint)


def lifetime_budget(delta: float, index: int) -> float:
    """无界切换次数下的逐次预算：`delta_k = delta · 6/(π²(k+1)²)`。

    `Σ_{k≥0} delta_k = delta`（与 v35 的 epoch 花费同款）。切换次数没有上界时，
    第 k 次切换用 `SwitchGate(delta=lifetime_budget(delta, k),
    beta=lifetime_budget(beta, k))`，总预算仍为 `delta`/`beta`；代价是越往后的
    切换阈值越松（检出更慢）。
    """
    if not (0.0 < delta < 1.0):
        raise ValueError(f"monitor: delta 必须在 (0,1)，收到 {delta}")
    if int(index) < 0:
        raise ValueError(f"monitor: index 必须 >= 0，收到 {index}")
    return delta * 6.0 / (math.pi ** 2 * (int(index) + 1) ** 2)


@dataclass(frozen=True)
class CouplingVerdict:
    verdict: str          # "independent" | "coupled" | "undecided"
    log_ratio: float
    informative: int
    p_value: float        # exp(-log_ratio)：耦合证据的 anytime p 值


@dataclass(frozen=True)
class SwitchDecision:
    allowed: bool
    reason: str
    informative: int
    log_ratio: float
    candidates: int


class SwitchGate:
    """热备接管的切换门禁：**条件化**联合失效的双侧 SPRT（DEV §2.2.124.2）。

    统计量只在主集超限的配置上取：`X_t = 1{B_t > f_b} | A_t > f_a`，
    条件率 `q = P(B>f_b | A>f_a)`。备用与主集失效源独立时 `q` 等于备用
    自己的边际超限率、仍 `<= alpha`；共享失效源时同一批坏配置让两组
    一起坏，`q -> 1`。

    为什么不用无条件联合率 `E[1{A}1{B}] <= alpha²`（`JointFailureMonitor`）：
    主集漂移后 `P(A>f_a)` 会从 `alpha` 升到 1/3 量级，即使备用完全独立，
    无条件联合率也被抬到 `alpha·P(A) ≫ alpha²`——监控会因为主集坏了而
    拒绝一个好备用，恰恰在需要切换的时刻误拒。条件化把这个因子除掉，
    代价是只有主集超限的配置提供信息（信息量 = 主集超限次数）。

    验收是双侧 SPRT（`H0: q<=alpha` 对 `H1: q>=q1`；`q1` 是**认证边界**，
    默认 0.5 表示"至少一半坏配置与主集共享"）。对数似然比
    ```
    L_t = sum_s [ x_s·log(q1/alpha) + (1-x_s)·log((1-q1)/(1-alpha)) ]
    ```
    （即 `q1` 对 `alpha` 的似然比）满足
    - `q<=alpha` 时单步因子期望 `<=1` ⇒ `P(L 触上界 | H0) <= delta`；
    - `q>=q1` 时对偶因子期望 `<=1` ⇒ `P(L 触下界 | H1) <= beta`。
    故 `L >= log(2K/delta)` 判 **coupled**（拒绝备用）、`L <= -log(K/beta)` 判
    **independent**（允许接管）、中间 **undecided**（fail-closed，继续闭环）。
    `(alpha, q1)` 之间的弱耦合落在无差别区，需要更多信息才判，**不会**被
    当成已认证的独立。

    `candidates` 个候选备用按 Bonferroni 把 `delta` 与 `beta` 各除以候选数；
    `lifetime_switches` 再按并集界把两者各除以预期切换次数（v48：逐次 1%
    在 20 次切换上累计到 4.3%/7.0%，除以 20 后回到 .3%/1.0%）。切换次数
    无界时不要预拆，改用 `lifetime_budget(delta, k)` 逐次发放（Σδ_k = δ）。

    门禁有两道独立的拒绝条件，任一条触发都 fail-closed：
    1. **备用自身边际漂移**：同一批配对也喂 `CertificateMonitor(f_max_standby)`，
       它查"备用自己是否漂移"（与主集无关）；
    2. **共享失效源**：上面的条件化 SPRT 查"备用是否只在主集已经坏的配置上坏"。
    第 1 道挡"备用独立漂移"（它的证书同样失效），第 2 道挡"同一批坏配置
    让两组一起坏"。`delta` 在两道之间对半分。

    本类只做统计判定：不检查证书、不改任何证书，`allowed=True` 只表示
    "在 `beta` 水平上未能认定与失效源共享，且未检出自身漂移"。`observe`
    只接受**同一配置**上配对的主/备计数——不同时刻或不同配置的计数不构成
    相关性证据。

    判定必须**绑定到 (备用, 帧版本)**：一旦判 `coupled` 就不能换一个新门禁
    对同一备用重掷（v49：K=100 次重掷把耦合备用的放行率从单次 ~0.3% 抬到
    **34%**；复用同一个门禁则保持吸收态）。
    """

    def __init__(self, *, f_max_primary: int, f_max_standby: int,
                 alpha: float = 0.05, q1: float = 0.5,
                 delta: float = 0.01, beta: float = 0.01,
                 candidates: int = 1, lifetime_switches: int = 1,
                 standby_window: int = 64) -> None:
        if int(f_max_primary) < 0 or int(f_max_standby) < 0:
            raise ValueError("monitor: f_max 必须 >= 0")
        if not (0.0 < alpha < q1 < 1.0):
            raise ValueError(
                f"monitor: 需要 0 < alpha < q1 < 1，收到 {alpha}/{q1}")
        if not (0.0 < delta < 1.0) or not (0.0 < beta < 1.0):
            raise ValueError(
                f"monitor: delta/beta 必须在 (0,1)，收到 {delta}/{beta}")
        if int(candidates) < 1:
            raise ValueError(
                f"monitor: candidates 必须 >= 1，收到 {candidates}")
        if int(lifetime_switches) < 1:
            raise ValueError(
                f"monitor: lifetime_switches 必须 >= 1，收到 {lifetime_switches}")
        if int(standby_window) <= 0:
            raise ValueError(
                f"monitor: standby_window 必须 > 0，收到 {standby_window}")
        self.f_max_primary = int(f_max_primary)
        self.f_max_standby = int(f_max_standby)
        self.alpha = float(alpha)
        self.q1 = float(q1)
        self.delta = float(delta)
        self.beta = float(beta)
        self.candidates = int(candidates)
        self.lifetime_switches = int(lifetime_switches)
        self._up = math.log(self.q1 / self.alpha)
        self._down = math.log((1.0 - self.q1) / (1.0 - self.alpha))
        # 生命周期并集界：S 次切换时每次只花 δ/S、β/S（v48）
        budget = self.candidates * self.lifetime_switches
        self._log_reject = math.log(2.0 * budget / self.delta)
        self._log_accept = math.log(budget / self.beta)
        self._log_ratio = 0.0
        self._informative = 0
        self._verdict = "undecided"
        self._standby = CertificateMonitor(
            self.f_max_standby, alpha=self.alpha,
            delta=self.delta / (2.0 * budget),
            window=int(standby_window))

    @property
    def informative(self) -> int:
        """已经进入检验的主集超限次数（门禁的信息量）。"""
        return self._informative

    @property
    def verdict(self) -> str:
        return self._verdict

    @property
    def log_ratio(self) -> float:
        return self._log_ratio

    @property
    def standby_drift(self) -> bool:
        """备用自身的超限率是否已被判为漂移（与主集无关）。"""
        return self._standby.invalid

    def observe(self, pairs: Sequence[Sequence[int]]) -> CouplingVerdict:
        """喂入 (主集计数, 备用计数) 对；只有主集超限的对进入耦合检验。"""
        for pair in pairs:
            a, b = int(pair[0]), int(pair[1])
            if a < 0 or b < 0:
                raise ValueError("monitor: counts 必须非负")
            # 备用自身的边际超限率：所有配对都算，不只主集超限的那些
            self._standby.observe([b])
            if a <= self.f_max_primary:
                continue
            self._informative += 1
            if self._verdict != "undecided":
                continue
            x = 1 if b > self.f_max_standby else 0
            self._log_ratio += self._up if x else self._down
            if self._log_ratio >= self._log_reject:
                self._verdict = "coupled"
            elif self._log_ratio <= -self._log_accept:
                self._verdict = "independent"
        return CouplingVerdict(self._verdict, self._log_ratio,
                               self._informative, self._p_value())

    def _p_value(self) -> float:
        if self._log_ratio >= 700.0:
            return 0.0
        return min(1.0, math.exp(-self._log_ratio))

    def decide(self, *, certificate_accepted: bool = True) -> SwitchDecision:
        """能否让备用接管：证书有效 ∧ 备用未漂移 ∧ 判为独立。"""
        if not certificate_accepted:
            return SwitchDecision(False, "certificate_rejected",
                                  self._informative, self._log_ratio,
                                  self.candidates)
        if self._standby.invalid:
            return SwitchDecision(False, "standby_drift",
                                  self._informative, self._log_ratio,
                                  self.candidates)
        if self._verdict == "coupled":
            return SwitchDecision(False, "joint_failure_evidence",
                                  self._informative, self._log_ratio,
                                  self.candidates)
        if self._verdict == "independent":
            return SwitchDecision(True, "ok", self._informative,
                                  self._log_ratio, self.candidates)
        return SwitchDecision(False, "undecided", self._informative,
                              self._log_ratio, self.candidates)
