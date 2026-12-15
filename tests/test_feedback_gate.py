"""闭环反馈门控策略的开/关/弃权不变量（框架能力「自反馈闭环门控」，DEV §2.2.124.3）。

只断言策略自身的判定区间与 fail-closed 语义（对应 Lean `ClosedLoopGate`
的 `robust_gate_open`/`robust_gate_close`），不涉及模型前向或训练。
"""

from __future__ import annotations

import pytest

from model.feedback_gate import ABSTAIN, CLOSED, OPEN, feedback_gate


def test_uncertified_frame_fail_closed():
    d = feedback_gate(frame_certified=False, eta=0.5, c=0.5, E=1.0,
                      b_hat=0.0, delta=0.0)
    assert d.action == CLOSED and d.reason == "frame_uncertified" and d.gain == 0.0


def test_open_when_upper_bound_below_gain():
    # eta*(0.1+0.05)=0.075 < (1-0.5)*1=0.5
    d = feedback_gate(frame_certified=True, eta=0.5, c=0.5, E=1.0,
                      b_hat=0.1, delta=0.05)
    assert d.action == OPEN and d.gain == 0.5


def test_closed_when_lower_bound_exceeds_gain():
    # eta*(0.8-0.1)=0.7 >= 0.5
    d = feedback_gate(frame_certified=True, eta=1.0, c=0.5, E=1.0,
                      b_hat=0.8, delta=0.1)
    assert d.action == CLOSED and d.gain == 0.0


def test_abstain_when_interval_straddles_gain():
    # hi=0.6*1=0.6 >= 0.5, lo=0.2*1=0.2 < 0.5
    d = feedback_gate(frame_certified=True, eta=1.0, c=0.5, E=1.0,
                      b_hat=0.4, delta=0.2)
    assert d.action == ABSTAIN and d.gain == 0.0


def test_c_equals_one_never_opens():
    # 正确帧：c=1 ⇒ (1-c)E=0，任何偏差区间都不满足严格小于
    d = feedback_gate(frame_certified=True, eta=1.0, c=1.0, E=1.0,
                      b_hat=0.0, delta=0.0)
    assert d.action == CLOSED
    d2 = feedback_gate(frame_certified=True, eta=1.0, c=1.0, E=1.0,
                       b_hat=0.3, delta=0.0)
    assert d2.action == CLOSED


def test_zero_gain_or_zero_error_closed():
    d = feedback_gate(frame_certified=True, eta=0.0, c=0.5, E=1.0, b_hat=0.0, delta=0.0)
    assert d.action == CLOSED and d.reason == "zero_gain"
    d2 = feedback_gate(frame_certified=True, eta=0.5, c=0.5, E=0.0, b_hat=0.0, delta=0.0)
    assert d2.action == CLOSED and d2.reason == "no_prediction_error"


def test_invalid_arguments_rejected():
    with pytest.raises(ValueError):
        feedback_gate(frame_certified=True, eta=-0.1, c=0.5, E=1.0, b_hat=0.0, delta=0.0)
    with pytest.raises(ValueError):
        feedback_gate(frame_certified=True, eta=0.5, c=0.5, E=1.0, b_hat=0.0, delta=-0.1)


def test_higher_uncertainty_cannot_open():
    """同一偏差点估计，delta 变大只能从 open 退化到 abstain/closed，不会反向。"""
    actions = []
    for delta in (0.0, 0.05, 0.2, 0.5):
        d = feedback_gate(frame_certified=True, eta=1.0, c=0.5, E=1.0,
                          b_hat=0.3, delta=delta)
        actions.append(d.action)
    assert actions[0] == OPEN
    assert CLOSED in actions or ABSTAIN in actions
    assert actions[-1] != OPEN


def test_frame_error_slack_consumes_margin():
    # v95：证书帧误差 eps 把真实收缩因子抬高 eta*eps*a，开判据随之收紧
    base = feedback_gate(frame_certified=True, eta=1.0, c=0.5, E=1.0,
                         b_hat=0.3, delta=0.0)
    assert base.action == OPEN
    tightened = feedback_gate(frame_certified=True, eta=1.0, c=0.5, E=1.0,
                              b_hat=0.3, delta=0.0,
                              frame_error_bound=0.3)
    assert tightened.action == ABSTAIN
    assert tightened.reason == "bias_interval_straddles_gain"


def test_frame_slack_above_one_closes():
    d = feedback_gate(frame_certified=True, eta=1.0, c=0.9, E=1.0,
                      b_hat=0.0, delta=0.0, frame_error_bound=0.2)
    assert d.action == CLOSED
    assert d.reason == "frame_slack_exceeds_contraction_margin"


def test_frame_error_slack_monotone_and_validation():
    actions = []
    for eps in (0.0, 0.1, 0.3, 0.6):
        actions.append(feedback_gate(frame_certified=True, eta=1.0, c=0.5,
                                     E=1.0, b_hat=0.3, delta=0.0,
                                     frame_error_bound=eps).action)
    assert actions[0] == OPEN
    assert actions[-1] != OPEN
    with pytest.raises(ValueError):
        feedback_gate(frame_certified=True, eta=1.0, c=0.5, E=1.0,
                      b_hat=0.0, delta=0.0, frame_error_bound=-0.1)
    with pytest.raises(ValueError):
        feedback_gate(frame_certified=True, eta=1.0, c=0.5, E=1.0,
                      b_hat=0.0, delta=0.0, a_norm=-1.0)
