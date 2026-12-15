"""校准失效检测：分块二项检验与证书失效（框架能力「参考认证与 fail-closed」，DEV §2.2.124.2）。

只断言检验的边界、单调性、分块与失效吸收语义，不涉及模型前向或训练。
"""

from __future__ import annotations

import pytest

import random

from model.reference_monitor import (
    CertificateMonitor,
    EProcessMonitor,
    JointFailureMonitor,
    SwitchGate,
    binomial_tail,
    default_lambdas,
    exceedance_test,
    lifetime_budget,
)


def test_binomial_tail_edges_and_monotonicity():
    assert binomial_tail(10, 0.2, 0) == 1.0
    assert binomial_tail(10, 0.2, 11) == 0.0
    assert binomial_tail(10, 0.0, 1) == 0.0
    assert binomial_tail(10, 1.0, 5) == 1.0
    # 尾部概率随阈值增大而减小
    seq = [binomial_tail(64, 0.05, k) for k in range(0, 12)]
    assert seq == sorted(seq, reverse=True)
    assert binomial_tail(64, 0.05, 0) == 1.0
    with pytest.raises(ValueError):
        binomial_tail(10, 1.2, 3)


def test_exceedance_test_flags_only_excess():
    # 200 个计数、alpha=0.05：5 个超限是正常波动，30 个是漂移
    calm = [0] * 195 + [1] * 5
    out = exceedance_test(calm, f_max=0, alpha=0.05, delta=0.01)
    assert not out.drift and out.reason == "ok" and out.exceedances == 5
    shifted = [0] * 170 + [1] * 30
    out = exceedance_test(shifted, f_max=0, alpha=0.05, delta=0.01)
    assert out.drift and out.reason == "drift" and out.p_value <= 0.01
    with pytest.raises(ValueError):
        exceedance_test([], f_max=0)
    with pytest.raises(ValueError):
        exceedance_test([-1, 0], f_max=0)


def test_exceedance_verdict_monotone_in_exceedances():
    verdicts = [exceedance_test([1] * e + [0] * (128 - e), f_max=0,
                                alpha=0.05, delta=0.01) for e in range(0, 30, 3)]
    p = [v.p_value for v in verdicts]
    assert p == sorted(p, reverse=True)
    flags = [v.drift for v in verdicts]
    assert flags == sorted(flags)


def test_monitor_accumulates_blocks_and_absorbs_drift():
    mon = CertificateMonitor(f_max=0, alpha=0.05, delta=0.01, window=64)
    out = mon.observe([0] * 63)
    assert out.reason == "accumulating" and out.window == 63
    out = mon.observe([0])
    assert out.reason == "ok" and out.blocks_tested == 1 and mon.blocks_tested == 1
    # 一块全是超限 ⇒ 漂移，并进入吸收态
    out = mon.observe([1] * 64)
    assert out.drift and mon.invalid
    out = mon.observe([0] * 64)
    assert out.reason == "already_invalid" and out.drift


def test_monitor_version_change_is_fail_closed():
    mon = CertificateMonitor(f_max=0, window=64, reference_version="ckpt-A")
    out = mon.observe([0] * 10, reference_version="ckpt-B")
    assert out.drift and out.reason == "version_change" and mon.invalid
    # 重新校准后可解除
    mon.reset(0, reference_version="ckpt-B")
    assert not mon.invalid
    assert mon.observe([0] * 64).reason == "ok"


def test_default_lambdas_stay_below_positivity_bound():
    lams = default_lambdas(0.05)
    assert len(lams) == 8 and lams == tuple(sorted(lams))
    assert all(0.0 < lam < 1.0 / 0.05 for lam in lams)
    with pytest.raises(ValueError):
        default_lambdas(0.0)


def test_eprocess_never_rejects_on_zeros_and_rejects_fast_on_ones():
    mon = EProcessMonitor(f_max=0, alpha=0.05, delta=0.01)
    out = mon.observe([0] * 500)
    assert not out.drift and not mon.invalid and out.p_value == 1.0
    mon = EProcessMonitor(f_max=0, alpha=0.05, delta=0.01)
    out = mon.observe([1] * 5)
    assert out.drift and mon.invalid and out.p_value <= 0.01
    assert mon.observe([0]).reason == "already_invalid"


def test_eprocess_detects_ten_percent_shift_quickly():
    mon = EProcessMonitor(f_max=0, alpha=0.05, delta=0.01)
    seq = ([1] + [0] * 9) * 50          # 500 步里 10% 超限
    out = mon.observe(seq)
    assert out.drift and out.window <= 500
    # 与分块检验相比不需要等满块：几百步内即可判
    assert out.window >= 20


def test_eprocess_version_change_and_reset():
    mon = EProcessMonitor(f_max=0, reference_version="ckpt-A")
    out = mon.observe([0], reference_version="ckpt-B")
    assert out.drift and out.reason == "version_change" and mon.invalid
    mon.reset(0, reference_version="ckpt-B")
    assert not mon.invalid and not mon.observe([0]).drift


def test_eprocess_epoch_restarts_bound_capital_decay():
    mon = EProcessMonitor(f_max=0, alpha=0.05, delta=0.01, epoch=16)
    out = mon.observe([0] * 800)
    assert not out.drift and not mon.invalid
    # 长时间无漂移后出现强漂移：段内资本不因历史而衰减，仍能在少量观测内检出
    out = mon.observe([1] * 16)
    assert out.drift and out.window <= 16


def test_eprocess_rejects_bad_lambda():
    with pytest.raises(ValueError):
        EProcessMonitor(f_max=0, alpha=0.05, lambdas=(21.0,))
    with pytest.raises(ValueError):
        EProcessMonitor(f_max=0, alpha=0.0)


def test_joint_monitor_ignores_independent_sets():
    mon = JointFailureMonitor(0, 0, alpha=0.05, delta=0.01)
    rng = random.Random(0)
    for _ in range(3000):
        a = 1 if rng.random() < 0.05 else 0
        b = 1 if rng.random() < 0.05 else 0
        assert not mon.observe([(a, b)]).drift
    assert not mon.invalid


def test_joint_monitor_flags_correlated_sets():
    mon = JointFailureMonitor(0, 0, alpha=0.05, delta=0.01)
    rng = random.Random(1)
    hit = -1
    for t in range(1, 400):
        x = 1 if rng.random() < 0.05 else 0
        if mon.observe([(x, x)]).drift:
            hit = t
            break
    assert 0 < hit < 400 and mon.invalid


def test_joint_monitor_rejects_bad_pairs():
    mon = JointFailureMonitor(0, 0)
    with pytest.raises(ValueError):
        mon.observe([(-1, 0)])
    with pytest.raises(ValueError):
        JointFailureMonitor(0, 0, alpha=0.0)


def test_joint_monitor_ignores_independent_sets():
    mon = JointFailureMonitor(0, 0, alpha=0.05, delta=0.01)
    rng = random.Random(0)
    for _ in range(3000):
        a = 1 if rng.random() < 0.05 else 0
        b = 1 if rng.random() < 0.05 else 0
        assert not mon.observe([(a, b)]).drift
    assert not mon.invalid


def test_joint_monitor_flags_correlated_sets():
    mon = JointFailureMonitor(0, 0, alpha=0.05, delta=0.01)
    rng = random.Random(1)
    hit = -1
    for t in range(1, 400):
        x = 1 if rng.random() < 0.05 else 0
        if mon.observe([(x, x)]).drift:
            hit = t
            break
    assert 0 < hit < 400 and mon.invalid


def test_joint_monitor_rejects_bad_pairs():
    mon = JointFailureMonitor(0, 0)
    with pytest.raises(ValueError):
        mon.observe([(-1, 0)])
    with pytest.raises(ValueError):
        JointFailureMonitor(0, 0, alpha=0.0)


def test_switch_gate_only_counts_primary_failures():
    gate = SwitchGate(f_max_primary=3, f_max_standby=3)
    # 主集未超限的对是**非信息**观测：不进检验、不移动似然比
    out = gate.observe([(0, 0)] * 50 + [(3, 3)] * 50)
    assert gate.informative == 0 and out.verdict == "undecided"
    assert gate.log_ratio == 0.0
    decision = gate.decide()
    assert not decision.allowed and decision.reason == "undecided"


def test_switch_gate_accepts_independent_standby():
    gate = SwitchGate(f_max_primary=3, f_max_standby=3)
    gate.observe([(4, 0)] * 3)
    assert gate.verdict == "undecided" and not gate.decide().allowed
    gate.observe([(4, 0)] * 20)
    decision = gate.decide()
    assert decision.allowed and decision.reason == "ok"
    assert gate.log_ratio < 0.0 and gate.verdict == "independent"


def test_switch_gate_flags_shared_failure_source_and_absorbs():
    gate = SwitchGate(f_max_primary=3, f_max_standby=3)
    out = gate.observe([(4, 4)] * 10)
    assert out.verdict == "coupled" and gate.verdict == "coupled"
    decision = gate.decide()
    assert not decision.allowed and decision.reason == "joint_failure_evidence"
    # 吸收态：之后的干净配对不能解除
    gate.observe([(4, 0)] * 100)
    assert gate.verdict == "coupled" and not gate.decide().allowed


def test_switch_gate_flags_standby_drift_independently():
    # 主集始终未超限：耦合检验拿不到信息，但备用自己的超限率已经漂移
    gate = SwitchGate(f_max_primary=3, f_max_standby=3, standby_window=16)
    out = gate.observe([(0, 4)] * 20)
    assert out.verdict == "undecided" and gate.informative == 0
    assert gate.standby_drift and not gate.decide().allowed
    assert gate.decide().reason == "standby_drift"


def test_switch_gate_certificate_rejection_is_fail_closed():
    gate = SwitchGate(f_max_primary=0, f_max_standby=0)
    gate.observe([(1, 0)] * 20)
    assert gate.verdict == "independent"
    assert not gate.decide(certificate_accepted=False).allowed
    assert gate.decide(certificate_accepted=False).reason == \
        "certificate_rejected"


def test_switch_gate_more_candidates_never_switch_sooner():
    hits = []
    for k in (1, 8):
        gate = SwitchGate(f_max_primary=3, f_max_standby=3, candidates=k)
        step = -1
        for i in range(1, 21):
            if gate.observe([(4, 4)] * i).verdict == "coupled":
                step = i
                break
        hits.append(step)
    assert hits[0] > 0 and (hits[1] < 0 or hits[1] >= hits[0])


def test_lifetime_budget_sums_to_delta_and_decays():
    total = sum(lifetime_budget(0.01, k) for k in range(400))
    assert 0.0099 < total <= 0.01
    first, second = lifetime_budget(0.01, 0), lifetime_budget(0.01, 1)
    assert first > second > 0.0
    with pytest.raises(ValueError):
        lifetime_budget(0.0, 0)
    with pytest.raises(ValueError):
        lifetime_budget(0.1, -1)


def test_switch_gate_lifetime_switches_delay_acceptance():
    def informatives(switches: int) -> int:
        gate = SwitchGate(f_max_primary=3, f_max_standby=3,
                          lifetime_switches=switches)
        for i in range(1, 200):
            gate.observe([(4, 0)] * 1)
            if gate.verdict != "undecided":
                return gate.informative
        return 10 ** 6

    assert informatives(1) < informatives(20)
    with pytest.raises(ValueError):
        SwitchGate(f_max_primary=0, f_max_standby=0, lifetime_switches=0)


def test_switch_gate_rejects_bad_arguments():
    with pytest.raises(ValueError):
        SwitchGate(f_max_primary=-1, f_max_standby=0)
    with pytest.raises(ValueError):
        SwitchGate(f_max_primary=0, f_max_standby=0, q1=0.01)
    with pytest.raises(ValueError):
        SwitchGate(f_max_primary=0, f_max_standby=0, candidates=0)
    with pytest.raises(ValueError):
        SwitchGate(f_max_primary=0, f_max_standby=0, alpha=1.0)
    gate = SwitchGate(f_max_primary=0, f_max_standby=0)
    with pytest.raises(ValueError):
        gate.observe([(0, -1)])


def test_monitor_rejects_bad_arguments():
    with pytest.raises(ValueError):
        CertificateMonitor(f_max=0, window=0)
    with pytest.raises(ValueError):
        CertificateMonitor(f_max=0, alpha=0.0)
    mon = CertificateMonitor(f_max=0, window=4)
    with pytest.raises(ValueError):
        mon.observe([-1])
