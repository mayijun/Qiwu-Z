r"""参考生命周期与恢复通道的决策优先级（框架能力「多模态动态接入与参考恢复」，DEV §2.2.124.2）。

只断言**决策顺序与边界**：有效证书优先、探针不足先探、风险预算内才降级、
超预算必须转重校准而非静默接管；不涉及模型前向或训练。

对应证据：v59（重签 $N^*$ 票）、v60（$\varphi^\star=\theta$、$\tau^\star$）、
v61（Satterthwaite 上界 $\bar\sigma$ 与 $k$）、v62（渐进探针的启动延迟）。
"""

from __future__ import annotations

import math

import pytest

from model.modality_access import drift_std_upper_bound
from model.modality_registry import ModalityRegistry, certify_frame
from model.reference_calibration import certified_fmax
from model.reference_lifecycle import (
    ProbeLedger,
    age_limit_frames,
    plan_recovery,
    probe_ages,
)
from model.reference_monitor import SwitchDecision


def _cert(anchors, version="", votes=None, n_refs=5, frame=""):
    calib = certified_fmax(200, 20, n_refs=n_refs)      # p=0.1 ⇒ 可认证
    return certify_frame(votes or {"agree": n_refs, "disagree": 0}, calib,
                         anchors=anchors, reference_version=version,
                         frame_version=frame)


def _gate(allowed=True, reason="ok", informative=8):
    return SwitchDecision(allowed=allowed, reason=reason,
                          informative=informative, log_ratio=-5.0,
                          candidates=1)


def _standby_registry():
    reg = ModalityRegistry()
    anchor = reg.add_modality("vision")
    s1 = reg.add_modality("touch", instance="1")
    s2 = reg.add_modality("touch", instance="2")
    reg.add_edge(anchor, s1, "paired", "ckpt-A")
    reg.add_edge(anchor, s2, "paired", "ckpt-B")
    c1 = _cert((anchor, s1), version="ckpt-A", frame="vision/v1")
    c2 = _cert((anchor, s2), version="ckpt-B", frame="vision/v1")
    expired = _cert((anchor, s2), votes={"agree": 1, "disagree": 4},
                    frame="vision/v1")
    return reg, anchor, s1, s2, c1, c2, expired


def _ledger(count=5, gap=190.0, drift_deg=1.4):
    """按 v61 的网格记 `count` 次探针（漂移随年龄增长）。"""
    led = ProbeLedger()
    for age in probe_ages(count, gap):
        led = led.record(age, drift_deg * math.sqrt(age / gap))
    return led


def _call(reg, anchor, standby, cert, ledger, *, age=500.0, gate=None,
          primary_certs=None, alpha=0.05, min_probes=3):
    return plan_recovery(reg, primary=anchor, standby=standby,
                         certificate=cert,
                         active_certificates=primary_certs or [],
                         gate=gate or _gate(), age_frames=age,
                         drift_budget_deg=20.0, ledger=ledger,
                         alpha_risk=alpha, min_probes=min_probes)


def test_recovery_prefers_valid_certificate():
    reg, anchor, s1, s2, c1, c2, _ = _standby_registry()
    dec = _call(reg, anchor, s2, c2, ProbeLedger(), primary_certs=[c1])
    assert dec.action == "switch_valid" and dec.degraded is False
    assert dec.plan is not None and dec.plan.allowed


def test_recovery_requires_probes_before_degrading():
    reg, anchor, s1, s2, c1, _, expired = _standby_registry()
    empty = _call(reg, anchor, s2, expired, ProbeLedger(), primary_certs=[c1])
    assert empty.action == "probe_more" and empty.probes == 0
    two = _call(reg, anchor, s2, expired, _ledger(2), primary_certs=[c1])
    assert two.action == "probe_more" and two.probes == 2
    three = _call(reg, anchor, s2, expired, _ledger(3), primary_certs=[c1])
    assert three.action in ("switch_degraded", "fail_closed")
    assert three.action != "probe_more"


def test_recovery_degrades_only_within_risk_budget():
    reg, anchor, s1, s2, c1, _, expired = _standby_registry()
    dec = _call(reg, anchor, s2, expired, _ledger(5), primary_certs=[c1])
    assert dec.action == "switch_degraded" and dec.degraded is True
    assert dec.risk_bound <= 0.05 + 1e-12
    assert dec.age_limit_frames > 500.0
    assert dec.sigma_upper == pytest.approx(
        drift_std_upper_bound(_ledger(5).drifts, _ledger(5).ages))


def test_recovery_marks_recalibration_when_age_exceeds_budget():
    reg, anchor, s1, s2, c1, _, expired = _standby_registry()
    dec = _call(reg, anchor, s2, expired, _ledger(5), age=20000.0,
                primary_certs=[c1])
    assert dec.action == "fail_closed"
    assert dec.reason == "risk_exceeds_budget"
    assert dec.needs_recalibration is True
    assert dec.risk_bound > 0.05


def test_recovery_fails_closed_on_gate_refusal():
    reg, anchor, s1, s2, c1, _, expired = _standby_registry()
    dec = _call(reg, anchor, s2, expired, _ledger(5), primary_certs=[c1],
                gate=_gate(False, "joint_failure_evidence", 3))
    assert dec.action == "fail_closed"
    assert dec.reason == "gate_joint_failure_evidence"
    assert dec.needs_recalibration is False
    # 有效证书 + 门禁拒绝同样 fail-closed，不降级
    valid = _call(reg, anchor, s2, _standby_registry()[5], ProbeLedger(),
                  primary_certs=[c1], gate=_gate(False, "joint_failure_evidence"))
    assert valid.action == "fail_closed" and valid.degraded is False


def test_probe_ledger_reports_bound_and_validation():
    led = _ledger(1)
    assert led.sigma_upper() == float("inf")       # 少于 2 次观测不给上界
    led3 = _ledger(3)
    assert math.isfinite(led3.sigma_upper())
    assert led3.sigma_upper() >= led3.sigma_point()
    with pytest.raises(ValueError):
        plan_recovery(ModalityRegistry(), primary="a", standby="b",
                      certificate=None, active_certificates=[], gate=_gate(),
                      age_frames=1.0, drift_budget_deg=20.0,
                      ledger=ProbeLedger(), min_probes=1)


def test_recovery_is_read_only():
    reg, anchor, s1, s2, c1, c2, expired = _standby_registry()
    before = reg.to_dict()
    _call(reg, anchor, s2, c2, ProbeLedger(), primary_certs=[c1])
    _call(reg, anchor, s2, expired, _ledger(5), primary_certs=[c1])
    assert reg.to_dict() == before


def test_age_limit_matches_degraded_gate():
    limit = age_limit_frames(20.0, 0.1, 0.05)
    assert limit == pytest.approx(20.0 ** 2 / (2 * 0.1 ** 2 * math.log(20.0)))
    # 上界 σ̄ > σ ⇒ 可用年龄按 1/k² 收缩
    assert age_limit_frames(20.0, 0.124, 0.05) < limit


def _cand(node, cert, age, ledger):
    from model.reference_lifecycle import Candidate
    return Candidate(node=node, certificate=cert, age_frames=age,
                     ledger=ledger)


def test_select_candidate_prefers_valid_certificate_over_lower_sigma():
    reg, anchor, s1, s2, c1, c2, expired = _standby_registry()
    small = _ledger(5, drift_deg=0.2)           # 上界很小（看似更优）
    from model.reference_lifecycle import select_candidate as sel
    # 本用例只测优先级（证书 vs 更小 sigma），显式豁免证据门以隔离变量
    out = sel([_cand(s2, expired, 500.0, small),
               _cand(s1, c2, 900.0, ProbeLedger())], require_evidence=False)
    assert out.mode == "valid" and out.node == s1
    assert out.delta_used == 0.05


def test_select_candidate_applies_sidak_correction():
    reg, anchor, s1, s2, c1, c2, expired = _standby_registry()
    cands = [_cand(s1, expired, 500.0, _ledger(5)),
             _cand(s2, expired, 500.0, _ledger(5, drift_deg=2.0))]
    from model.reference_lifecycle import select_candidate as sel
    out = sel(cands, delta=0.05)
    assert out.mode == "degraded"
    assert out.delta_used == pytest.approx(0.025)      # δ/n，n=2
    # 选中的是上界更小的那个（同分布下由噪声决定），且上界按 δ/n 算
    chosen = cands[out.index]
    assert out.sigma_upper == pytest.approx(
        chosen.ledger.sigma_upper(0.025))
    single = sel([_cand(s1, expired, 500.0, _ledger(5))], delta=0.05)
    assert single.delta_used == pytest.approx(0.05)     # n=1 不修正


def test_select_candidate_requires_two_probes_and_reports_none():
    reg, anchor, s1, s2, c1, c2, expired = _standby_registry()
    from model.reference_lifecycle import select_candidate as sel
    one = sel([_cand(s1, expired, 500.0, _ledger(1)),
               _cand(s2, expired, 500.0, _ledger(1))])
    assert one.mode == "none" and one.index == -1
    # 只有一个候选有 >=2 次探针 ⇒ n=1，不修正
    mixed = sel([_cand(s1, expired, 500.0, _ledger(5)),
                 _cand(s2, expired, 500.0, ProbeLedger())])
    assert mixed.mode == "degraded" and mixed.delta_used == pytest.approx(0.05)


def test_plan_multi_recovery_fails_closed_without_candidate():
    reg, anchor, s1, s2, c1, c2, expired = _standby_registry()
    from model.reference_lifecycle import plan_multi_recovery
    dec = plan_multi_recovery(reg, primary=anchor, candidates=[],
                              active_certificates=[c1], gate=_gate(),
                              drift_budget_deg=20.0)
    assert dec.action == "fail_closed" and dec.reason == "no_candidate"
    assert dec.needs_recalibration is True


def _cand(node, cert, age, ledger):
    from model.reference_lifecycle import Candidate
    return Candidate(node=node, certificate=cert, age_frames=age,
                     ledger=ledger)


def test_look_weight_sums_to_budget():
    from model.reference_lifecycle import look_weight, selection_budget
    H = 20
    assert look_weight(look=1, horizon=H, schedule="single") == 1.0
    assert look_weight(look=7, horizon=H, schedule="naive") == 1.0
    geo = sum(look_weight(look=t, horizon=H, schedule="geometric")
              for t in range(1, H + 1))
    bon = sum(look_weight(look=t, horizon=H, schedule="bonferroni")
              for t in range(1, H + 1))
    tel = sum(look_weight(look=t, horizon=H, schedule="telescoping")
              for t in range(1, H + 1))
    assert geo == pytest.approx(1.0)
    assert bon == pytest.approx(1.0)
    assert 0.9 < tel < 1.0                     # δ(1−1/(H+1))
    # 每候选预算 = δ·w/n
    assert selection_budget(0.05, n=4, look=5, horizon=H,
                            schedule="telescoping") == pytest.approx(
        0.05 / (4 * 5 * 6))
    with pytest.raises(ValueError):
        look_weight(look=0, horizon=H)
    with pytest.raises(ValueError):
        look_weight(look=1, horizon=H, schedule="nope")
    with pytest.raises(ValueError):
        selection_budget(0.05, n=0, look=1, horizon=H)


def test_end_to_end_evidence_consistency_certificate_recovery():
    """估计 → 环一致性 → 证书三门 → 恢复规划 的组合契约（v75）。"""
    import torch
    from model.frame_consistency import Localization
    from model.frame_estimator import estimate_relative_frame
    from model.modality_registry import certify_frame
    from model.reference_calibration import certified_fmax

    reg, anchor, s1, s2, c1, _, expired = _standby_registry()
    calib = certified_fmax(200, 20, n_refs=5)
    votes = {"agree": 4, "disagree": 1}
    g = torch.Generator().manual_seed(0)
    d, n = 8, 512
    z = torch.randn(n, d, generator=g, dtype=torch.float64)
    r = torch.linalg.qr(torch.randn(d, d, generator=g, dtype=torch.float64))[0]
    x = z.clone()
    est = estimate_relative_frame(x, x @ r)
    assert est.ok
    clean = Localization(False, (), 0, True)
    cert = certify_frame(votes, calib, anchors=(anchor, s1), frame_version="f1",
                         evidence=est, consistency=clean)
    assert cert.accepted
    dec = plan_recovery(reg, primary=anchor, standby=s1, certificate=cert,
                        active_certificates=[c1], gate=_gate(),
                        age_frames=500.0, drift_budget_deg=20.0,
                        ledger=_ledger(5))
    assert dec.action in ("switch_valid", "fail_closed")
    # 同样的票，但证据门失败（双方向病态）⇒ 证书拒绝 ⇒ 恢复只能走降级/失败
    lam = torch.ones(d, dtype=torch.float64)
    lam[-1] = lam[-2] = 0.01
    xb = z @ torch.diag(lam)
    bad_est = estimate_relative_frame(xb, xb @ r)
    bad_cert = certify_frame(votes, calib, anchors=(anchor, s1),
                             frame_version="f1", evidence=bad_est,
                             consistency=clean)
    assert not bad_cert.accepted
    assert "frame_evidence_rejected" in bad_cert.reasons
    dec2 = plan_recovery(reg, primary=anchor, standby=s1, certificate=bad_cert,
                         active_certificates=[c1], gate=_gate(),
                         age_frames=500.0, drift_budget_deg=20.0,
                         ledger=_ledger(5))
    assert dec2.action == "fail_closed"   # 降级路径也走不通（帧身份/预算）
    assert dec2.reason in ("frame_version_mismatch", "risk_exceeds_budget",
                           "certificate_anchors_mismatch")


def test_certify_and_plan_single_entry():
    from model.frame_consistency import Localization
    from model.reference_calibration import certified_fmax
    from model.reference_lifecycle import certify_and_plan

    reg, anchor, s1, s2, c1, _, _ = _standby_registry()
    calib = certified_fmax(200, 20, n_refs=5)
    votes = {"agree": 4, "disagree": 1}
    clean = Localization(False, (), 0, True)
    dec = certify_and_plan(reg, primary=anchor, standby=s1, votes=votes,
                           calib=calib, anchors=(anchor, s1),
                           frame_version="f1", evidence=None,
                           consistency=clean, active_certificates=[c1],
                           require_evidence=False,
                           gate=_gate(), age_frames=500.0,
                           drift_budget_deg=20.0, ledger=_ledger(5))
    assert dec.action != "fail_closed" or "certificate" not in dec.reason
    amb = Localization(True, (("a", "b"), ("b", "c")), 2, True)
    bad = certify_and_plan(reg, primary=anchor, standby=s1, votes=votes,
                           calib=calib, anchors=(anchor, s1),
                           frame_version="f1", evidence=None,
                           consistency=amb, active_certificates=[c1],
                           gate=_gate(), age_frames=500.0,
                           drift_budget_deg=20.0, ledger=_ledger(5))
    assert bad.action == "fail_closed" and bad.reason.startswith("certificate_rejected:")


def test_select_candidate_can_require_frame_evidence():
    from model.reference_lifecycle import select_candidate
    reg, anchor, s1, s2, c1, c2, expired = _standby_registry()
    assert c2.has_evidence is False
    bare = [_cand(s2, c2, 100.0, ProbeLedger())]
    # v89：默认要求帧证据；显式豁免是兼容旧证书的有意后门
    assert select_candidate(bare).mode == "none"
    assert select_candidate(bare, require_evidence=False).mode == "valid"


def test_plan_multi_recovery_forwards_require_evidence():
    from model.reference_lifecycle import plan_multi_recovery
    reg, anchor, s1, s2, c1, c2, expired = _standby_registry()
    cands = [_cand(s2, c2, 100.0, ProbeLedger())]
    dec = plan_multi_recovery(reg, primary=anchor, candidates=cands,
                              active_certificates=[c1], gate=_gate(),
                              drift_budget_deg=20.0)
    assert dec.action == "fail_closed" and dec.reason == "no_candidate"
    legacy = plan_multi_recovery(reg, primary=anchor, candidates=cands,
                                 active_certificates=[c1], gate=_gate(),
                                 drift_budget_deg=20.0,
                                 require_evidence=False)
    assert legacy.action != "fail_closed" or legacy.reason != "no_candidate"


def test_certify_and_plan_requires_evidence_by_default():
    from model.frame_consistency import Localization
    from model.reference_calibration import certified_fmax
    from model.reference_lifecycle import certify_and_plan
    reg, anchor, s1, s2, c1, _, _ = _standby_registry()
    calib = certified_fmax(200, 20, n_refs=5)
    clean = Localization(False, (), 0, True)
    dec = certify_and_plan(reg, primary=anchor, standby=s1,
                           votes={"agree": 4, "disagree": 1}, calib=calib,
                           anchors=(anchor, s1), frame_version="f1",
                           evidence=None, consistency=clean,
                           active_certificates=[c1], gate=_gate(),
                           age_frames=500.0, drift_budget_deg=20.0,
                           ledger=_ledger(5))
    assert dec.action == "fail_closed"
    assert dec.reason == "certificate_rejected:no_evidence"

