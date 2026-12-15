r"""参考生命周期与恢复通道的决策优先级（DEV §2.2.124.2；纯规划，未接训练）。

注册表（`modality_registry`）只存状态，接入协议（`modality_access`）只回答
"某个动作是否合法"，本模块回答**下一步做什么**：把 v48–v61 的结论串成一条
可审计的优先级链。

优先级（严格按顺序，前一条成立就不看后面的）：

1. **有效证书** ⇒ `switch_valid`（`plan_switch`）。证书还新时不允许走降级
   路径——否则就是 v32 `R_eff` 的翻版（把有条件的估计伪装成有效证据）。
2. **探针不足** ⇒ `probe_more`：降级接管的上界 $\bar\sigma$ 需要至少
   `min_probes` 次稀疏探针（v61：$\nu_{\rm eff}$ 太小时卡方下分位把界撑到
   无意义；$K$=3 时 $k_{\rm med}$ 已到 1.96）。
3. **风险预算内** ⇒ `switch_degraded`（`plan_degraded_switch`）：判据是
   $\exp(-\theta^2/(2\bar\sigma^2\tau))\le\alpha$，与证书是否在有效期内无关
   （v60）；用上界 $\bar\sigma$ 是安全方向（Lean `risk_upper_bound_sound`）。
4. **超预算 / 其它拒绝** ⇒ `fail_closed`。超预算时额外标
   `needs_recalibration=True`：只有重签证书（$N^*$ 票，v59）能把它救回来，
   降级通道本身无解。

探针是**渐进**的：每 episode 只能新增一次观测，所以在攒够 `min_probes` 之前
系统必须空转——v62 把这段启动延迟的寿命代价量成
$\approx(\text{min\_probes}-1)/S$ 段空转。

本模块不读取时钟、不掷随机数、不改注册表；调用方负责把观测与门禁结论传进来。

多备用时先 `select_candidate`：有效证书优先、其余按 Šidák $\delta/n$ 各算
$\bar\sigma$ 取最小（v63：裸 $\delta$ 在 $n$=4 时覆盖率只有 .81–.84，
Lean `SelectionRisk.selection_risk_le` 给并集界）。
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence, Tuple

from .modality_access import (
    DegradedSwitchPlan,
    SwitchPlan,
    degraded_age_limit,
    drift_std_upper_bound,
    plan_degraded_switch,
    plan_switch,
)
from .modality_registry import FrameCertificate, ModalityRegistry
from .reference_monitor import SwitchDecision

ACTIONS = ("switch_valid", "probe_more", "switch_degraded", "fail_closed")


@dataclass(frozen=True)
class ProbeLedger:
    r"""稀疏帧探针的记录：每次给出 (年龄 $\tau_i$, 相对漂移 $\hat\varphi_i$)。

    只存观测、不存结论；$\bar\sigma$ 按 v61 的 Satterthwaite 上界现算。
    """
    ages: Tuple[float, ...] = ()
    drifts: Tuple[float, ...] = ()

    def record(self, age_frames: float, drift_deg: float) -> "ProbeLedger":
        return ProbeLedger(self.ages + (float(age_frames),),
                           self.drifts + (float(drift_deg),))

    def __len__(self) -> int:
        return len(self.ages)

    def sigma_point(self) -> float:
        r"""$\hat\sigma^2=\sum\hat\varphi^2/(2\sum\tau)$（v61，无偏）。"""
        if not self.ages:
            return float("nan")
        return (sum(d * d for d in self.drifts)
                / (2.0 * sum(self.ages))) ** 0.5

    def sigma_upper(self, delta: float = 0.05) -> float:
        r"""$\bar\sigma$；观测少于 2 次时返回 `inf`（不给上界）。"""
        if len(self.ages) < 2:
            return float("inf")
        return drift_std_upper_bound(self.drifts, self.ages, delta=delta)


@dataclass(frozen=True)
class RecoveryDecision:
    action: str
    reason: str
    degraded: bool
    probes: int
    sigma_upper: float
    risk_bound: float
    age_limit_frames: float
    needs_recalibration: bool = False
    plan: SwitchPlan | DegradedSwitchPlan | None = None


def plan_recovery(reg: ModalityRegistry, *, primary: str, standby: str,
                  certificate: FrameCertificate,
                  active_certificates: Sequence[FrameCertificate],
                  gate: SwitchDecision, age_frames: float,
                  drift_budget_deg: float, ledger: ProbeLedger,
                  alpha_risk: float = 0.05, delta: float = 0.05,
                  min_probes: int = 3) -> RecoveryDecision:
    r"""给出下一步动作（只读；`plan` 字段保留底层计划供审计）。

    `primary` 是当前生效的主参考节点（`active_certificates` 必须锚在它上面）。
    `drift_budget_deg` = $\theta$：击穿当前主参考的漂移量，也是"空转"的地板
    对应量（v60：盈亏平衡 $\varphi^\star=\theta$）。`age_frames` 是备用证书
    年龄，`ledger` 是到此刻为止的探针记录。
    """
    if min_probes < 2:
        raise ValueError("reference_lifecycle: min_probes 必须 >= 2")

    if certificate.accepted:
        plan = plan_switch(reg, from_node=primary, to_node=standby,
                           certificate=certificate, gate=gate,
                           active_certificates=active_certificates)
        if plan.allowed:
            return RecoveryDecision("switch_valid", "ok", False, len(ledger),
                                    float("nan"), 0.0, float("inf"), False, plan)
        return RecoveryDecision("fail_closed", plan.reason, False, len(ledger),
                                float("nan"), 0.0, 0.0, False, plan)

    if len(ledger) < min_probes:
        return RecoveryDecision("probe_more", "insufficient_probes", True,
                                len(ledger), float("inf"), 1.0, 0.0)

    sigma = ledger.sigma_upper(delta)
    plan = plan_degraded_switch(
        reg, from_node=primary, to_node=standby,
        certificate=certificate, gate=gate, age_frames=age_frames,
        drift_std_deg_per_frame=sigma, drift_budget_deg=drift_budget_deg,
        alpha_risk=alpha_risk, active_certificates=active_certificates)
    if plan.allowed:
        return RecoveryDecision("switch_degraded", "ok", True, len(ledger),
                                sigma, plan.risk_bound, plan.age_limit_frames,
                                False, plan)
    needs = plan.reason == "risk_exceeds_budget"
    return RecoveryDecision("fail_closed", plan.reason, True, len(ledger),
                            sigma, plan.risk_bound, plan.age_limit_frames,
                            needs, plan)


def probe_ages(count: int, gap_frames: float) -> Tuple[float, ...]:
    r"""等间隔探针年龄 $k\cdot g$（v61 的网格）；`count` 次从 1 开始。"""
    if count < 1:
        return ()
    return tuple(float(k * gap_frames) for k in range(1, count + 1))


def age_limit_frames(drift_budget_deg: float, sigma: float,
                     alpha_risk: float = 0.05) -> float:
    r"""$\tau^\star$ 的薄封装，方便调用方在**不建计划**时预算可用年龄。"""
    return degraded_age_limit(drift_budget_deg=drift_budget_deg,
                              drift_std_deg_per_frame=sigma,
                              alpha_risk=alpha_risk)


@dataclass(frozen=True)
class Candidate:
    """一个备用候选：节点、证书、证书年龄、它自己的探针记录。"""
    node: str
    certificate: FrameCertificate
    age_frames: float
    ledger: ProbeLedger


@dataclass(frozen=True)
class Selection:
    index: int
    node: str
    mode: str                 # "valid" | "degraded" | "none"
    delta_used: float
    sigma_upper: float


def select_candidate(candidates: Sequence[Candidate], *,
                     delta: float = 0.05,
                     require_evidence: bool = True) -> Selection:
    r"""从多个备用里选一个（v63：选最小的 $\hat\sigma$ 必须做多重比较修正）。

    规则（顺序固定）：

    1. 有 `accepted` 证书的候选优先，取年龄最小的（证书有效时不需要也不应该
       冒降级风险）；
    2. 否则只用"探针 $\ge2$ 次、能给上界"的候选，按 Šidák 修正
       $\delta/n$（$n$ = 可降级候选数）各算 $\bar\sigma$，取最小；
    3. 都不满足 ⇒ `mode="none"`（调用方转 `fail_closed`）。

    v63 实测：$n$=4 时裸 $\delta$ 的覆盖率从 .95 掉到 .81–.84，$\delta/n$ 回到
    .95–.98；Lean `SelectionRisk.selection_risk_le` 给出并集界。
    """
    if not candidates:
        return Selection(-1, "", "none", delta, float("inf"))

    valid = [i for i, c in enumerate(candidates) if c.certificate.accepted
             and (not require_evidence or c.certificate.has_evidence)]
    if valid:
        best = min(valid, key=lambda i: (candidates[i].age_frames,
                                         candidates[i].node))
        return Selection(best, candidates[best].node, "valid", delta,
                         float("inf"))

    eligible = [i for i, c in enumerate(candidates) if len(c.ledger) >= 2]
    if not eligible:
        return Selection(-1, "", "none", delta, float("inf"))
    d = delta / len(eligible)
    scored = []
    for i in eligible:
        sigma = candidates[i].ledger.sigma_upper(d)
        scored.append((sigma, candidates[i].node, i))
    sigma, node, idx = min(scored)
    return Selection(idx, node, "degraded", d, sigma)


def plan_multi_recovery(reg: ModalityRegistry, *, primary: str,
                        candidates: Sequence[Candidate],
                        active_certificates: Sequence[FrameCertificate],
                        gate: SwitchDecision, drift_budget_deg: float,
                        alpha_risk: float = 0.05, delta: float = 0.05,
                        min_probes: int = 3,
                        require_evidence: bool = True) -> RecoveryDecision:
    r"""多备用版本：先 `select_candidate`，再交给单备用 `plan_recovery`。

    无候选可降级时返回 `fail_closed / no_candidate`（不静默接管）。
    """
    sel = select_candidate(candidates, delta=delta,
                           require_evidence=require_evidence)
    if sel.mode == "none" or sel.index < 0:
        return RecoveryDecision("fail_closed", "no_candidate", False, 0,
                                float("inf"), 1.0, 0.0, True)
    cand = candidates[sel.index]
    dec = plan_recovery(reg, primary=primary, standby=cand.node,
                        certificate=cand.certificate,
                        active_certificates=active_certificates, gate=gate,
                        age_frames=cand.age_frames,
                        drift_budget_deg=drift_budget_deg,
                        ledger=cand.ledger, alpha_risk=alpha_risk,
                        delta=sel.delta_used, min_probes=min_probes)
    return dec


def selection_budget(base_delta: float, *, n: int, look: int, horizon: int,
                     schedule: str = "single") -> float:
    r"""第 `look` 次看（1-based）时**每个候选**可用的 $\delta$（v64）。

    - `naive`：$\delta/n$（不按 look 修正，**无**多次看的保证）；
    - `single`：$\delta/n$（只判一次，不需要 look 预算——v64 推荐）；
    - `bonferroni`：$\delta/(n\cdot \text{horizon})$（均匀摊到所有 look）；
    - `geometric`：$\delta\,2^{-t}/(1-2^{-H})/n$（和恰为 $\delta/n$）；
    - `telescoping`：$\delta/(n\,t(t+1))$（和 $\delta(1-\frac1{T+1})/n\le\delta/n$，
      前重后轻）。

    v64：按 look 发预算会把 $\sigma_d$=.2 的接管率从 .59 压到 .02–.14，
    所以生产上应把判定固化到单一时刻（`single`），而不是每 episode 重看。
    """
    if n < 1:
        raise ValueError("selection_budget: n 必须 >= 1")
    return (base_delta
            * look_weight(look=look, horizon=horizon, schedule=schedule) / n)


def look_weight(*, look: int, horizon: int, schedule: str = "single") -> float:
    r"""第 `look` 次看占总预算的权重；$\sum_{t\le H}w_t\le1$。

    `single`/`naive` 返回 1（前者因为只判一次，后者没有保证）。
    """
    if look < 1 or horizon < 1:
        raise ValueError("look_weight: look/horizon 必须 >= 1")
    if schedule in ("single", "naive"):
        return 1.0
    if schedule == "bonferroni":
        return 1.0 / horizon
    if schedule == "geometric":
        return 2.0 ** (-look) / (1.0 - 2.0 ** (-horizon))
    if schedule == "telescoping":
        return 1.0 / (look * (look + 1))
    raise ValueError(f"look_weight: 未知 schedule {schedule!r}")


def certify_and_plan(reg: ModalityRegistry, *, primary: str, standby: str,
                     votes, calib, anchors, frame_version: str, evidence,
                     consistency, active_certificates, gate: SwitchDecision,
                     age_frames: float, drift_budget_deg: float,
                     ledger: ProbeLedger, alpha_risk: float = 0.05,
                     delta: float = 0.05, min_probes: int = 3,
                     reference_version: str = "",
                     require_evidence: bool = True) -> RecoveryDecision:
    r"""单入口：先按三门出证书，再交给 `plan_recovery`（v75 组合契约）。

    证书需要同时过票数、`FrameEstimate.ok` 与环一致性；任一门失败即返回
    `fail_closed / certificate_rejected:<理由>`，不进入规划（避免"证书已拒但
    仍然接管"的错配）。
    """
    from .modality_registry import certify_frame

    if require_evidence and evidence is None:
        return RecoveryDecision("fail_closed", "certificate_rejected:no_evidence",
                                False, len(ledger), float("nan"), 0.0, 0.0,
                                True)
    cert = certify_frame(votes, calib, anchors=anchors,
                         reference_version=reference_version,
                         frame_version=frame_version,
                         evidence=evidence, consistency=consistency)
    if not cert.accepted:
        why = ",".join(cert.reasons) if cert.reasons else "not_accepted"
        return RecoveryDecision("fail_closed", f"certificate_rejected:{why}",
                                False, len(ledger), float("nan"), 0.0, 0.0,
                                True)
    return plan_recovery(reg, primary=primary, standby=standby,
                         certificate=cert,
                         active_certificates=active_certificates, gate=gate,
                         age_frames=age_frames,
                         drift_budget_deg=drift_budget_deg, ledger=ledger,
                         alpha_risk=alpha_risk, delta=delta,
                         min_probes=min_probes)
