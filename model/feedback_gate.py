"""闭环反馈门控策略（DEV §2.2.124.3；纯策略函数，默认无人调用）。

把 v27/v28 的结论写成可测试的运行时策略：

1. **帧认证是硬前提**：调用方必须先用 §2.2.124.2 的参考认证
   （`ModalityRegistry.majority_decision(...)["accept"]`）确认反馈通道的帧；
   未认证通道一律关闭（fail-closed），因为失帧反馈是塌缩算子（v27）。
2. **偏差用上界**：只有 `eta*(|b_hat|+delta) < (1-c)*E` 才开反馈
   （Lean `robust_gate_open`）；`eta*(|b_hat|-delta) >= (1-c)*E` 则关闭
   （`robust_gate_close`）。
3. **中间区间 abstain**：不改变状态、保持预测，等更多样本把 `delta` 压小。
4. **帧误差消耗收缩裕度（v95）**：证书给的帧误差上界 `frame_error_bound`
   （算子范数 $\varepsilon=\lVert\hat R-R\rVert$）会把真实收缩因子抬到
   $c_{\rm true}\le c+\eta\varepsilon a$（`a_norm` 是 $A$ 的范数，默认 1）。
   门用 $c_{\rm hi}=c+\eta\varepsilon a$ 判"开"、用
   $c_{\rm lo}=\max(c-\eta\varepsilon a,0)$ 判"关"，中间 abstain；
   $c_{\rm hi}\ge1$ 一律关闭——此时没有任何收缩裕度可言。
   Lean `FeedbackFrameSlack.contraction_bound` 给这条上界。

`c` 是闭环收缩因子 `||(1-eta*g)I + eta*g*R||`，`E` 是旁路预测误差，
`b_hat`/`delta` 是偏置的点估计与范数误差上界。策略不估计这些量，
也不写任何状态；本模块不参与前向、默认不被训练入口调用。
"""

from __future__ import annotations

from dataclasses import dataclass

OPEN = "open"
CLOSED = "closed"
ABSTAIN = "abstain"


@dataclass(frozen=True)
class GateDecision:
    action: str
    reason: str
    gain: float


def feedback_gate(*, frame_certified: bool, eta: float, c: float, E: float,
                  b_hat: float, delta: float,
                  frame_error_bound: float = 0.0,
                  a_norm: float = 1.0) -> GateDecision:
    """决定闭环反馈通道的开/关/弃权；`gain` 是实际使用的 `eta*g`。"""
    if eta < 0.0:
        raise ValueError(f"feedback_gate: eta 必须 >= 0，收到 {eta}")
    if delta < 0.0:
        raise ValueError(f"feedback_gate: delta 必须 >= 0，收到 {delta}")
    if frame_error_bound < 0.0:
        raise ValueError(
            f"feedback_gate: frame_error_bound 必须 >= 0，收到 {frame_error_bound}")
    if a_norm < 0.0:
        raise ValueError(f"feedback_gate: a_norm 必须 >= 0，收到 {a_norm}")
    if not frame_certified:
        return GateDecision(CLOSED, "frame_uncertified", 0.0)
    if eta == 0.0:
        return GateDecision(CLOSED, "zero_gain", 0.0)
    if E <= 0.0:
        return GateDecision(CLOSED, "no_prediction_error", 0.0)
    slack = eta * frame_error_bound * a_norm
    c_hi = c + slack
    c_lo = max(c - slack, 0.0)
    if c_hi >= 1.0:
        return GateDecision(CLOSED, "frame_slack_exceeds_contraction_margin", 0.0)
    b_hi = abs(b_hat) + delta
    b_lo = max(abs(b_hat) - delta, 0.0)
    if eta * b_hi < (1.0 - c_hi) * E:
        return GateDecision(OPEN, "bias_upper_bound_below_gain", eta)
    if eta * b_lo >= (1.0 - c_lo) * E:
        return GateDecision(CLOSED, "bias_lower_bound_not_below_gain", 0.0)
    return GateDecision(ABSTAIN, "bias_interval_straddles_gain", 0.0)
