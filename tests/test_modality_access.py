"""模态接入/退役/热备接管协议的帧秩、桥接与重新认证不变量（框架能力「多模态规范与动态接入」，DEV §2.2.141）。

只断言规划结果（能否接、帧秩、合并、退役后谁失去参考、切换是否放行），
不涉及模型前向或训练。降级接管部分绑定 DEV §2.2.124.2 与 v60（Lean
`DegradedTakeover.tau_star_iff`）：证书过期仍可接管，条件是漂移后验的
尾质量不超过风险预算。
"""

from __future__ import annotations

import math

import pytest
import torch

from model.frame_estimator import estimate_relative_frame, required_rows

from model.modality_access import (
    AdapterEvidence,
    CorrespondenceEvidence,
    LinearAdapterEvidence,
    SupportOffer,
    degraded_age_limit,
    degraded_risk,
    drift_std_upper_bound,
    plan_attach,
    plan_degraded_switch,
    plan_promote,
    plan_retire,
    plan_semantic_attach,
    plan_switch,
    record_switch_outcome,
)
from model.modality_registry import ModalityRegistry, certify_frame
from model.reference_calibration import certified_fmax, quantile_fmax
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


def _chain():
    reg = ModalityRegistry()
    a = reg.add_modality("vision")
    b = reg.add_modality("text")
    c = reg.add_modality("touch")
    reg.add_edge(a, b, "paired", "ckpt-A")
    reg.add_edge(b, c, "paired", "ckpt-A")
    return reg, a, b, c


def test_attach_paired_increases_rank():
    reg, a, b, c = _chain()
    plan = plan_attach(reg, name="audio", supports=[SupportOffer(a, "paired")])
    assert plan.allowed and plan.calibration == "paired"
    assert plan.frame_rank_before == 2 and plan.frame_rank_after == 3
    assert plan.merges is False and plan.reference == (a,)


def test_attach_dynamics_requires_version():
    reg, a, _, _ = _chain()
    bad = plan_attach(reg, name="touch2", supports=[SupportOffer(a, "dynamics")])
    assert not bad.allowed and bad.reason.startswith("dynamics_without_version")
    ok = plan_attach(reg, name="touch2",
                     supports=[SupportOffer(a, "dynamics", "F-v1")])
    assert ok.allowed and ok.calibration == "dynamics" and ok.reference == ("F-v1",)


def test_attach_without_support_needs_explicit_uncalibrated():
    reg, a, _, _ = _chain()
    denied = plan_attach(reg, name="audio")
    assert not denied.allowed and denied.reason == "no_data_support"
    allowed = plan_attach(reg, name="audio", allow_uncalibrated=True)
    assert allowed.allowed and allowed.calibration == "uncalibrated"
    assert allowed.frame_rank_after == 0


def test_attach_rejects_duplicates_unknown_and_retired():
    reg, a, _, _ = _chain()
    assert not plan_attach(reg, name="vision", supports=[SupportOffer(a, "paired")]).allowed
    assert not plan_attach(reg, name="audio", supports=[SupportOffer("nope", "paired")]).allowed
    reg.retire(a)
    assert not plan_attach(reg, name="audio", supports=[SupportOffer(a, "paired")]).allowed


def _two_components():
    reg = ModalityRegistry()
    a = reg.add_modality("vision")
    b = reg.add_modality("text")
    reg.add_edge(a, b, "paired")
    c = reg.add_modality("touch")
    d = reg.add_modality("audio")
    reg.add_edge(c, d, "paired")
    return reg, a, c


def test_bridge_requires_certificate():
    reg, a, c = _two_components()
    offers = [SupportOffer(a, "paired"), SupportOffer(c, "sync")]
    denied = plan_attach(reg, name="joint", supports=offers)
    assert not denied.allowed and denied.reason == "bridge_uncertified"
    plan = plan_attach(reg, name="joint", supports=offers,
                       certificate=_cert((a, c), version="ckpt-A"))
    assert plan.allowed and plan.merges is True
    # 合并前两个分量各贡献 1 个相对帧；合并后 5 个节点 ⇒ 帧秩 4
    assert plan.frame_rank_before == 2
    assert plan.frame_rank_after == 4
    assert plan.calibration == "paired+sync"
    assert plan.certificate_version == "ckpt-A"


def test_bridge_certificate_must_be_accepted_and_cover_anchors():
    reg, a, c = _two_components()
    offers = [SupportOffer(a, "paired"), SupportOffer(c, "sync")]
    rejected = _cert((a, c), votes={"agree": 1, "disagree": 4})
    out = plan_attach(reg, name="joint", supports=offers, certificate=rejected)
    assert not out.allowed and out.reason == "bridge_certificate_rejected"
    partial = _cert((a,))
    out = plan_attach(reg, name="joint", supports=offers, certificate=partial)
    assert not out.allowed and out.reason == "bridge_certificate_anchors_mismatch"


def test_bridge_certificate_version_must_match_evidence():
    reg, a, c = _two_components()
    offers = [SupportOffer(a, "paired", "ckpt-A"), SupportOffer(c, "sync", "ckpt-B")]
    wrong = _cert((a, c), version="ckpt-C")
    out = plan_attach(reg, name="joint", supports=offers, certificate=wrong)
    assert not out.allowed and out.reason == "bridge_certificate_version_mismatch"
    ok = plan_attach(reg, name="joint", supports=offers,
                     certificate=_cert((a, c), version="ckpt-A"))
    assert ok.allowed and ok.certificate_version == "ckpt-A"


def test_dynamics_bridge_pins_frame_without_certificate():
    reg, a, c = _two_components()
    offers = [SupportOffer(a, "dynamics", "F-v1"), SupportOffer(c, "dynamics", "F-v1")]
    plan = plan_attach(reg, name="joint", supports=offers)
    assert plan.allowed and plan.merges is True and plan.calibration == "dynamics"
    # 不同 F 版本等于两个未认证的相对帧，仍要证书
    mixed = [SupportOffer(a, "dynamics", "F-v1"), SupportOffer(c, "dynamics", "F-v2")]
    assert plan_attach(reg, name="joint", supports=mixed).reason == "bridge_uncertified"


def test_bridge_certificate_from_quantile_calibration():
    # 掩码 → DKW 分位 → 证书 → 桥接：相关故障下也能走通整条链
    reg, a, c = _two_components()
    calib = quantile_fmax([[1, 0, 0, 0, 0]] * 2000, alpha=0.04, delta=0.01)
    assert calib.f_max == 1 and calib.certifiable
    cert = certify_frame({"agree": 5, "disagree": 0}, calib, anchors=(a, c))
    assert cert.accepted and cert.dependence == "quantile"
    plan = plan_attach(reg, name="joint",
                       supports=[SupportOffer(a, "paired"),
                                 SupportOffer(c, "sync")],
                       certificate=cert)
    assert plan.allowed and plan.merges is True


def test_single_anchor_attach_rejects_explicit_rejected_certificate():
    reg, a, _, _ = _chain()
    offered = [SupportOffer(a, "paired")]
    bad = _cert((a,), votes={"agree": 1, "disagree": 4})
    out = plan_attach(reg, name="audio", supports=offered, certificate=bad)
    assert not out.allowed and out.reason == "certificate_rejected"
    ok = plan_attach(reg, name="audio", supports=offered, certificate=_cert((a,)))
    assert ok.allowed and not ok.merges


def test_retire_invalidates_certificates_citing_node():
    reg = ModalityRegistry()
    a = reg.add_modality("vision")
    b = reg.add_modality("text")
    reg.add_edge(a, b, "paired", "ckpt-A")
    cert = _cert((a, b), version="ckpt-A")
    plan = plan_retire(reg, b, certificates=[cert])
    assert plan.allowed and plan.stale_certificates == ("ckpt-A",)
    assert plan.requires_recertification
    # 唯一的邻居退役后 a 变成孤立分量：既失去参考，也依赖过该证书
    assert plan.newly_uncalibrated == (a,)
    # 与退役节点无关的证书不受影响
    other = plan_retire(reg, a, certificates=[_cert(("x#0",), version="ckpt-X")])
    assert other.stale_certificates == ()


def test_retire_bridge_requires_recertification():
    reg, a, b, c = _chain()
    plan = plan_retire(reg, b)
    assert plan.allowed and plan.requires_recertification
    assert plan.newly_uncalibrated == tuple(sorted((a, c)))
    assert sorted(tuple(g) for g in plan.components_after) == sorted([(a,), (c,)])


def test_retire_leaf_keeps_calibration():
    reg, a, b, c = _chain()
    plan = plan_retire(reg, c)
    assert plan.allowed and not plan.requires_recertification
    assert plan.newly_uncalibrated == ()
    assert sorted(tuple(sorted(g)) for g in plan.components_after) == [tuple(sorted((a, b)))]


def test_record_switch_outcome_binds_verdict():
    reg, _, s1, s2, c1, c2 = _standby_registry()
    ok = plan_switch(reg, from_node=s1, to_node=s2, certificate=c2,
                     gate=_gate(), active_certificates=[c1])
    assert record_switch_outcome(reg, ok) == "independent"
    assert reg.gate_verdict(s2, "vision/v1") == "independent"

    refused = plan_switch(reg, from_node=s1, to_node=s2, certificate=c2,
                          gate=_gate(False, "joint_failure_evidence", 3),
                          active_certificates=[c1])
    assert record_switch_outcome(reg, refused) == "coupled"
    # 吸收态：之后即使新门禁放行也会被注册表拒绝
    again = plan_switch(reg, from_node=s1, to_node=s2, certificate=c2,
                        gate=_gate(), active_certificates=[c1])
    assert again.reason == "gate_coupled_persisted"

    # 证书类拒绝不写判定
    reg3, anchor, s1b, s2b, c1b, _ = _standby_registry()
    partial = _cert((anchor,), frame="vision/v1")
    bad = plan_switch(reg3, from_node=s1b, to_node=s2b, certificate=partial,
                      gate=_gate(), active_certificates=[c1b])
    assert record_switch_outcome(reg3, bad) == ""
    assert not bad.gate_tested
    assert reg3.gate_verdict(s2b, "vision/v1") == ""


def test_gate_budget_reenables_declared_retries():
    """v50：预提交拒绝预算 >1 时允许重试，用尽后回到吸收态。"""
    reg, _, s1, s2, c1, c2 = _standby_registry()
    reg.set_gate_budget(s2, "vision/v1", 2)
    refused = plan_switch(reg, from_node=s1, to_node=s2, certificate=c2,
                          gate=_gate(False, "joint_failure_evidence", 3),
                          active_certificates=[c1])
    assert refused.gate_tested and not refused.allowed
    assert record_switch_outcome(reg, refused) == "coupled"
    assert reg.gate_record(s2, "vision/v1").rejects == 1
    # 预算还剩一次 ⇒ 允许用拆过的 β/2、δ/2 重试
    retry = plan_switch(reg, from_node=s1, to_node=s2, certificate=c2,
                        gate=_gate(), active_certificates=[c1])
    assert retry.allowed and retry.reason == "ok"
    assert record_switch_outcome(reg, retry) == "independent"
    # 接管成功不消耗拒绝预算
    assert reg.gate_record(s2, "vision/v1").rejects == 1
    # 再被拒一次即用尽
    third = plan_switch(reg, from_node=s1, to_node=s2, certificate=c2,
                        gate=_gate(False, "joint_failure_evidence", 3),
                        active_certificates=[c1])
    assert record_switch_outcome(reg, third) == "coupled"
    final = plan_switch(reg, from_node=s1, to_node=s2, certificate=c2,
                        gate=_gate(), active_certificates=[c1])
    assert not final.allowed and final.reason == "gate_coupled_persisted"
    assert not final.gate_tested


def test_switch_refuses_persisted_coupled_verdict():
    reg, _, s1, s2, c1, c2 = _standby_registry()
    reg.set_gate_verdict(s2, "vision/v1", "coupled")
    out = plan_switch(reg, from_node=s1, to_node=s2, certificate=c2,
                      gate=_gate(), active_certificates=[c1])
    assert not out.allowed and out.reason == "gate_coupled_persisted"
    # 判定随注册表序列化保留，且只对同一帧版本生效
    reg2 = ModalityRegistry.from_dict(reg.to_dict())
    assert reg2.gate_verdict(s2, "vision/v1") == "coupled"
    other = plan_switch(reg, from_node=s1, to_node=s2, certificate=c2,
                        gate=_gate(True, "ok", 10), active_certificates=[c1])
    assert other.reason == "gate_coupled_persisted"
    # 不同帧版本的结论不生效
    reg3, _, s1b, s2b, c1b, c2b = _standby_registry()
    reg3.set_gate_verdict(s2b, "vision/v0", "coupled")
    ok = plan_switch(reg3, from_node=s1b, to_node=s2b, certificate=c2b,
                     gate=_gate(), active_certificates=[c1b])
    assert ok.allowed and ok.reason == "ok"


def test_attach_requires_zero_state_init():
    reg, a, _, _ = _chain()
    ok = plan_attach(reg, name="audio", supports=[SupportOffer(a, "paired")])
    assert ok.requires_state_init and ok.state_init_policy == "zero"
    unc = plan_attach(reg, name="lidar", allow_uncalibrated=True)
    assert unc.requires_state_init and unc.state_init_policy == "zero"
    denied = plan_attach(reg, name="audio")
    assert not denied.requires_state_init and denied.state_init_policy == ""


def test_retire_reports_state_clear_policy():
    reg, _, _, c = _chain()
    shared = plan_retire(reg, c)
    assert shared.allowed and shared.requires_state_clear
    assert shared.state_clear_policy == "subtract_shadow"
    segmented = plan_retire(reg, c, state_is_segmented=True)
    assert segmented.requires_state_clear
    assert segmented.state_clear_policy == "drop_segment"
    denied = plan_retire(reg, "nope")
    assert not denied.requires_state_clear and denied.state_clear_policy == ""


def test_retire_rejects_unknown_and_already_retired():
    reg, a, b, c = _chain()
    assert not plan_retire(reg, "nope").allowed
    reg.retire(c)
    plan = plan_retire(reg, c)
    assert not plan.allowed and plan.reason == "already_retired"


def _standby_registry():
    """vision 锚 + 主参考 touch#1 + 预签发备用 touch#2，同一分量。"""
    reg = ModalityRegistry()
    anchor = reg.add_modality("vision")
    s1 = reg.add_modality("touch", instance="1")
    s2 = reg.add_modality("touch", instance="2")
    reg.add_edge(anchor, s1, "paired", "ckpt-A")
    reg.add_edge(anchor, s2, "paired", "ckpt-B")
    c1 = _cert((anchor, s1), version="ckpt-A", frame="vision/v1")
    c2 = _cert((anchor, s2), version="ckpt-B", frame="vision/v1")
    return reg, anchor, s1, s2, c1, c2


def test_switch_allowed_supersedes_primary_certificate():
    reg, _, s1, s2, c1, c2 = _standby_registry()
    plan = plan_switch(reg, from_node=s1, to_node=s2, certificate=c2,
                       gate=_gate(), active_certificates=[c1])
    assert plan.allowed and plan.reason == "ok"
    assert plan.same_component and plan.frame_version == "vision/v1"
    assert plan.superseded_certificates == ("ckpt-A",)
    assert plan.certificate_version == "ckpt-B"


def test_switch_requires_gate_clearance():
    reg, _, s1, s2, c1, c2 = _standby_registry()
    plan = plan_switch(reg, from_node=s1, to_node=s2, certificate=c2,
                       gate=_gate(False, "joint_failure_evidence", 3),
                       active_certificates=[c1])
    assert not plan.allowed and plan.reason == "gate_joint_failure_evidence"
    assert plan.gate_informative == 3


def test_switch_requires_valid_certificate_covering_standby():
    reg, anchor, s1, s2, c1, _ = _standby_registry()
    rejected = _cert((anchor, s2), votes={"agree": 1, "disagree": 4},
                     frame="vision/v1")
    assert plan_switch(reg, from_node=s1, to_node=s2,
                       certificate=rejected, gate=_gate(),
                       active_certificates=[c1]).reason == "certificate_rejected"
    partial = _cert((anchor,), frame="vision/v1")
    out = plan_switch(reg, from_node=s1, to_node=s2, certificate=partial,
                      gate=_gate(), active_certificates=[c1])
    assert out.reason == "certificate_anchors_mismatch"


def test_switch_requires_frame_identity_match():
    reg, anchor, s1, s2, c1, _ = _standby_registry()
    unframed = _cert((anchor, s2), version="ckpt-B")
    out = plan_switch(reg, from_node=s1, to_node=s2, certificate=unframed,
                      gate=_gate(), active_certificates=[c1])
    assert out.reason == "certificate_without_frame_version"
    other_frame = _cert((anchor, s2), version="ckpt-B", frame="vision/v2")
    out = plan_switch(reg, from_node=s1, to_node=s2, certificate=other_frame,
                      gate=_gate(), active_certificates=[c1])
    assert out.reason == "frame_version_mismatch"


def test_switch_requires_active_certificate_and_same_component():
    reg, _, s1, s2, _, c2 = _standby_registry()
    out = plan_switch(reg, from_node=s1, to_node=s2, certificate=c2,
                      gate=_gate())
    assert out.reason == "missing_active_certificate"

    reg2 = ModalityRegistry()
    a = reg2.add_modality("vision")
    x = reg2.add_modality("touch", instance="1")
    reg2.add_edge(a, x, "paired", "ckpt-A")
    y = reg2.add_modality("audio", instance="1")      # 孤立分量
    c1 = _cert((a, x), version="ckpt-A", frame="vision/v1")
    cy = _cert((y,), version="ckpt-Y", frame="vision/v1")
    out = plan_switch(reg2, from_node=x, to_node=y, certificate=cy,
                      gate=_gate(), active_certificates=[c1])
    assert not out.allowed and out.reason == "cross_component_switch"
    assert out.same_component is False


def test_switch_rejects_unknown_and_retired_nodes():
    reg, _, s1, s2, c1, c2 = _standby_registry()
    assert plan_switch(reg, from_node="nope", to_node=s2, certificate=c2,
                       gate=_gate(), active_certificates=[c1]).reason == \
        "unknown_from_node"
    assert plan_switch(reg, from_node=s1, to_node="nope", certificate=c2,
                       gate=_gate(), active_certificates=[c1]).reason == \
        "unknown_node"
    reg.retire(s1)
    assert plan_switch(reg, from_node=s1, to_node=s2, certificate=c2,
                       gate=_gate(), active_certificates=[c1]).reason == \
        "from_retired"
    reg2, _, s1b, s2b, c1b, c2b = _standby_registry()
    reg2.retire(s2b)
    assert plan_switch(reg2, from_node=s1b, to_node=s2b, certificate=c2b,
                       gate=_gate(), active_certificates=[c1b]).reason == \
        "already_retired"


def test_degraded_age_limit_matches_risk_budget():
    lim = degraded_age_limit(drift_budget_deg=20.0,
                             drift_std_deg_per_frame=0.1, alpha_risk=0.05)
    assert lim == pytest.approx(20.0 ** 2 / (2 * 0.1 ** 2 * math.log(20.0)))
    assert degraded_risk(age_frames=lim, drift_budget_deg=20.0,
                         drift_std_deg_per_frame=0.1) == pytest.approx(0.05)
    # 漂移率低估 1 倍 ⇒ 同一 τ* 处的实际风险升到 α^{1/4}（v60 P5）
    assert degraded_risk(age_frames=lim, drift_budget_deg=20.0,
                         drift_std_deg_per_frame=0.2) == pytest.approx(
        0.05 ** 0.25, rel=1e-9)
    # 年龄单调：更老的证书风险更高
    assert degraded_risk(age_frames=lim / 2, drift_budget_deg=20.0,
                         drift_std_deg_per_frame=0.1) < 0.05
    assert degraded_risk(age_frames=lim * 2, drift_budget_deg=20.0,
                         drift_std_deg_per_frame=0.1) > 0.05
    # 退化输入
    assert degraded_age_limit(drift_budget_deg=20.0,
                              drift_std_deg_per_frame=0.0,
                              alpha_risk=0.05) == float("inf")
    assert degraded_age_limit(drift_budget_deg=0.0,
                              drift_std_deg_per_frame=0.1,
                              alpha_risk=0.05) == 0.0


def test_degraded_switch_allows_expired_certificate_within_budget():
    reg, anchor, s1, s2, c1, _ = _standby_registry()
    expired = _cert((anchor, s2), votes={"agree": 1, "disagree": 4},
                    frame="vision/v1")
    assert not expired.accepted
    plan = plan_degraded_switch(reg, from_node=s1, to_node=s2,
                                certificate=expired, gate=_gate(),
                                age_frames=1000.0,
                                drift_std_deg_per_frame=0.1,
                                drift_budget_deg=20.0, alpha_risk=0.05,
                                active_certificates=[c1])
    assert plan.allowed and plan.reason == "ok" and plan.degraded is True
    assert plan.risk_bound <= 0.05
    assert plan.age_limit_frames > 1000.0
    assert plan.frame_version == "vision/v1"
    assert plan.superseded_certificates == ("ckpt-A",)


def test_degraded_switch_rejects_beyond_risk_budget():
    reg, anchor, s1, s2, c1, _ = _standby_registry()
    expired = _cert((anchor, s2), votes={"agree": 1, "disagree": 4},
                    frame="vision/v1")
    plan = plan_degraded_switch(reg, from_node=s1, to_node=s2,
                                certificate=expired, gate=_gate(),
                                age_frames=20000.0,
                                drift_std_deg_per_frame=0.1,
                                drift_budget_deg=20.0, alpha_risk=0.05,
                                active_certificates=[c1])
    assert not plan.allowed and plan.reason == "risk_exceeds_budget"
    assert plan.risk_bound > 0.05 and plan.degraded is True
    assert plan.superseded_certificates == ()


def test_degraded_switch_keeps_frame_and_component_guards():
    reg, anchor, s1, s2, c1, _ = _standby_registry()
    expired = _cert((anchor, s2), votes={"agree": 1, "disagree": 4},
                    frame="vision/v1")
    common = dict(from_node=s1, to_node=s2, gate=_gate(), age_frames=500.0,
                  drift_std_deg_per_frame=0.1, drift_budget_deg=20.0)
    assert plan_degraded_switch(
        reg, certificate=expired, active_certificates=[], **common
    ).reason == "missing_active_certificate"
    other_frame = _cert((anchor, s2), votes={"agree": 1, "disagree": 4},
                        frame="vision/v2")
    assert plan_degraded_switch(
        reg, certificate=other_frame, active_certificates=[c1], **common
    ).reason == "frame_version_mismatch"
    partial = _cert((anchor,), votes={"agree": 1, "disagree": 4},
                    frame="vision/v1")
    assert plan_degraded_switch(
        reg, certificate=partial, active_certificates=[c1], **common
    ).reason == "certificate_anchors_mismatch"
    unframed = _cert((anchor, s2), votes={"agree": 1, "disagree": 4})
    assert plan_degraded_switch(
        reg, certificate=unframed, active_certificates=[c1], **common
    ).reason == "certificate_without_frame_version"

    reg2 = ModalityRegistry()
    a = reg2.add_modality("vision")
    x = reg2.add_modality("touch", instance="1")
    reg2.add_edge(a, x, "paired", "ckpt-A")
    y = reg2.add_modality("audio", instance="1")
    c1b = _cert((a, x), version="ckpt-A", frame="vision/v1")
    cy = _cert((y,), votes={"agree": 1, "disagree": 4}, frame="vision/v1")
    out = plan_degraded_switch(reg2, from_node=x, to_node=y, certificate=cy,
                               gate=_gate(), age_frames=500.0,
                               drift_std_deg_per_frame=0.1,
                               drift_budget_deg=20.0,
                               active_certificates=[c1b])
    assert not out.allowed and out.reason == "cross_component_switch"
    assert out.same_component is False


def test_degraded_switch_gate_and_argument_validation():
    reg, anchor, s1, s2, c1, _ = _standby_registry()
    expired = _cert((anchor, s2), votes={"agree": 1, "disagree": 4},
                    frame="vision/v1")
    refused = plan_degraded_switch(reg, from_node=s1, to_node=s2,
                                   certificate=expired,
                                   gate=_gate(False, "joint_failure_evidence", 3),
                                   age_frames=500.0,
                                   drift_std_deg_per_frame=0.1,
                                   drift_budget_deg=20.0,
                                   active_certificates=[c1])
    assert not refused.allowed
    assert refused.reason == "gate_joint_failure_evidence"
    assert refused.gate_reason == "joint_failure_evidence"

    def run(**over):
        kw = dict(from_node=s1, to_node=s2, certificate=expired, gate=_gate(),
                  age_frames=500.0, drift_std_deg_per_frame=0.1,
                  drift_budget_deg=20.0, alpha_risk=0.05,
                  active_certificates=[c1])
        kw.update(over)
        return plan_degraded_switch(reg, **kw)

    assert run(age_frames=0.0).reason == "no_age"
    assert run(drift_budget_deg=0.0).reason == "bad_drift_budget"
    assert run(drift_std_deg_per_frame=-0.1).reason == "bad_drift_std"
    assert run(alpha_risk=1.0).reason == "bad_alpha"
    assert run(alpha_risk=0.0).reason == "bad_alpha"
    assert run(to_node="nope").reason == "unknown_node"


def test_degraded_switch_records_coupled_verdict_and_budget():
    reg, anchor, s1, s2, c1, _ = _standby_registry()
    expired = _cert((anchor, s2), votes={"agree": 1, "disagree": 4},
                    frame="vision/v1")
    plan = plan_degraded_switch(reg, from_node=s1, to_node=s2,
                                certificate=expired,
                                gate=_gate(False, "joint_failure_evidence"),
                                age_frames=500.0,
                                drift_std_deg_per_frame=0.1,
                                drift_budget_deg=20.0,
                                active_certificates=[c1])
    assert record_switch_outcome(reg, plan) == "coupled"
    again = plan_degraded_switch(reg, from_node=s1, to_node=s2,
                                 certificate=expired, gate=_gate(),
                                 age_frames=500.0,
                                 drift_std_deg_per_frame=0.1,
                                 drift_budget_deg=20.0,
                                 active_certificates=[c1])
    assert again.reason == "gate_coupled_persisted"


def test_drift_std_upper_bound_matches_chi2_and_satterthwaite():
    ages = [190.0 * (i + 1) for i in range(20)]
    obs = [1.727 * math.sqrt(i + 1) for i in range(20)]
    satt = drift_std_upper_bound(obs, ages, delta=0.05)
    naive = drift_std_upper_bound(obs, ages, delta=0.05,
                                  satterthwaite=False)
    # 等年龄时两种自由度相等
    flat = drift_std_upper_bound([2.0] * 20, [190.0] * 20, delta=0.05)
    flat_naive = drift_std_upper_bound([2.0] * 20, [190.0] * 20, delta=0.05,
                                       satterthwaite=False)
    assert flat == pytest.approx(flat_naive)
    # 年龄递增 ⇒ 有效自由度 30.7 < 2K=40 ⇒ 上界更大（K=20 约 1.03×）
    assert satt == pytest.approx(1.03 * naive, rel=0.02)
    # 尺度线性、delta 越小平界越保守
    assert drift_std_upper_bound([4.0] * 20, [190.0] * 20) == pytest.approx(
        2.0 * flat)
    assert drift_std_upper_bound([2.0] * 20, [190.0] * 20, delta=0.025) > flat


def test_drift_std_upper_bound_validates_inputs():
    with pytest.raises(ValueError):
        drift_std_upper_bound([], [])
    with pytest.raises(ValueError):
        drift_std_upper_bound([1.0, 2.0], [190.0])
    with pytest.raises(ValueError):
        drift_std_upper_bound([1.0], [0.0])
    with pytest.raises(ValueError):
        drift_std_upper_bound([-1.0], [190.0])
    with pytest.raises(ValueError):
        drift_std_upper_bound([1.0], [190.0], delta=1.0)


def test_degraded_switch_uses_upper_bound_conservatively():
    reg, anchor, s1, s2, c1, _ = _standby_registry()
    expired = _cert((anchor, s2), votes={"agree": 1, "disagree": 4},
                    frame="vision/v1")
    ages = [190.0 * (i + 1) for i in range(20)]
    obs = [1.727 * math.sqrt(i + 1) for i in range(20)]     # ~σ=0.1 的真值
    point = math.sqrt(sum(o * o for o in obs) / (2.0 * sum(ages)))
    bound = drift_std_upper_bound(obs, ages, delta=0.05)
    assert bound > point
    # 在"点估计刚好卡住预算"的年龄上，用上界会被拒（安全方向）
    age = 0.99 * degraded_age_limit(drift_budget_deg=20.0,
                                    drift_std_deg_per_frame=point,
                                    alpha_risk=0.05)
    ok = plan_degraded_switch(reg, from_node=s1, to_node=s2,
                              certificate=expired, gate=_gate(),
                              age_frames=age, drift_std_deg_per_frame=point,
                              drift_budget_deg=20.0, alpha_risk=0.05,
                              active_certificates=[c1])
    denied = plan_degraded_switch(reg, from_node=s1, to_node=s2,
                                  certificate=expired, gate=_gate(),
                                  age_frames=age, drift_std_deg_per_frame=bound,
                                  drift_budget_deg=20.0, alpha_risk=0.05,
                                  active_certificates=[c1])
    assert ok.allowed and not denied.allowed
    assert denied.reason == "risk_exceeds_budget"
    assert denied.risk_bound > 0.05


def test_attach_default_freezes_shared_trunk():
    # v81：默认冻结共享主干，旧模态零漂移、无需重认证
    reg, a, b, c = _chain()
    plan = plan_attach(reg, name="audio", supports=[SupportOffer(a, "paired")])
    assert plan.allowed and plan.shared_trunk_update is False
    assert plan.requires_recertification == ()
    assert plan.recertification_evidence == ""


def test_attach_trunk_update_requires_old_probes():
    # v81：更新共享主干 = 所有旧模态重定帧；没有旧探针无法重认证 ⇒ fail-closed
    reg, a, b, c = _chain()
    plan = plan_attach(reg, name="audio", supports=[SupportOffer(a, "paired")],
                       shared_trunk_update=True)
    assert not plan.allowed
    assert plan.reason == "trunk_update_without_probes"
    assert plan.shared_trunk_update is True


def test_attach_trunk_update_with_probes_lists_recertification():
    reg, a, b, c = _chain()
    plan = plan_attach(reg, name="audio", supports=[SupportOffer(a, "paired")],
                       shared_trunk_update=True, recertification_probes=True)
    assert plan.allowed
    assert plan.requires_recertification == tuple(sorted([a, b, c]))
    assert plan.recertification_evidence == "probes"


def test_attach_trunk_update_on_empty_registry_needs_no_recertification():
    reg = ModalityRegistry()
    plan = plan_attach(reg, name="vision", allow_uncalibrated=True,
                       shared_trunk_update=True)
    assert plan.allowed and plan.requires_recertification == ()


def test_attach_trunk_update_uncalibrated_still_needs_probes():
    reg, a, b, c = _chain()
    plan = plan_attach(reg, name="audio", allow_uncalibrated=True,
                       shared_trunk_update=True)
    assert not plan.allowed
    assert plan.reason == "trunk_update_without_probes"


def _adapter_evidence(rows=512, dim=4, rank=None, version="adapt-v1", cond=None,
                      y_scale=None, preprocessing=""):
    g = torch.Generator().manual_seed(7)
    x = torch.randn(rows, dim, generator=g)
    if cond is not None:
        scale = torch.ones(dim)
        scale[-1] = 1.0 / float(cond)
        x = x * scale
    q, _ = torch.linalg.qr(torch.randn(dim, dim, generator=g))
    y = x @ q + 0.01 * torch.randn(rows, dim, generator=g)
    if y_scale is not None:
        y = y.clone()
        y[:, -1] *= float(y_scale)
    if rank is not None:
        y = y.clone()
        y[:, rank:] = 0.0
    est = estimate_relative_frame(x, y)
    return AdapterEvidence(est, frame_version=version, rows=rows,
                           preprocessing=preprocessing)


def test_bridge_accepts_adapter_evidence_with_full_rank_frame():
    # v83：适配器路由也要帧证据；满秩 + 残差小才放行
    reg, a, c = _two_components()
    offers = [SupportOffer(a, "paired"), SupportOffer(c, "sync")]
    ev = _adapter_evidence()
    assert ev.frame.ok is True
    plan = plan_attach(reg, name="joint", supports=offers, adapter=ev)
    assert plan.allowed and plan.merges is True
    assert plan.calibration == "adapter"
    assert plan.certificate_version == "adapt-v1"
    assert plan.reference == ("adapt-v1",)
    assert plan.adapter_rows == 512


def test_bridge_rejects_rank_deficient_adapter_evidence():
    # 秩亏时残差照样小，但帧不可辨识（v65/v71）⇒ 必须拒绝
    reg, a, c = _two_components()
    offers = [SupportOffer(a, "paired"), SupportOffer(c, "sync")]
    ev = _adapter_evidence(rank=2)
    assert ev.frame.ok is False
    plan = plan_attach(reg, name="joint", supports=offers, adapter=ev)
    assert not plan.allowed and plan.reason == "adapter_evidence_rejected"


def test_bridge_prefers_certificate_over_adapter():
    reg, a, c = _two_components()
    offers = [SupportOffer(a, "paired"), SupportOffer(c, "sync")]
    rejected = _cert((a, c), votes={"agree": 1, "disagree": 4})
    plan = plan_attach(reg, name="joint", supports=offers,
                       certificate=rejected, adapter=_adapter_evidence())
    assert not plan.allowed and plan.reason == "bridge_certificate_rejected"


def test_adapter_evidence_ignored_when_no_bridge():
    reg, a, b, c = _chain()
    ev = _adapter_evidence()
    plan = plan_attach(reg, name="audio", supports=[SupportOffer(a, "paired")],
                       adapter=ev)
    assert plan.allowed and plan.calibration == "paired"
    assert plan.certificate_version == "" and plan.adapter_rows == 0


def test_bridge_rejects_underpowered_adapter():
    # v84：ok 只说明可辨识；配对数不够把旋转误差压进预算时必须拒绝
    reg, a, c = _two_components()
    offers = [SupportOffer(a, "paired"), SupportOffer(c, "sync")]
    ev = _adapter_evidence()
    need = required_rows(ev.frame, max_error=0.001)
    assert need > ev.rows
    plan = plan_attach(reg, name="joint", supports=offers, adapter=ev,
                       adapter_max_error=0.001)
    assert not plan.allowed and plan.reason == "adapter_underpowered"
    assert plan.adapter_min_rows == need


def test_bridge_adapter_records_min_rows_when_powered():
    reg, a, c = _two_components()
    offers = [SupportOffer(a, "paired"), SupportOffer(c, "sync")]
    ev = _adapter_evidence()
    need = required_rows(ev.frame)
    assert ev.rows >= need
    plan = plan_attach(reg, name="joint", supports=offers, adapter=ev)
    assert plan.allowed and plan.adapter_min_rows == need
    assert plan.calibration == "adapter"


def test_anisotropic_adapter_needs_more_rows():    # v85：预算按 cond 放大；同样的配对数在 κ≈20 时不够
    reg, a, c = _two_components()
    offers = [SupportOffer(a, "paired"), SupportOffer(c, "sync")]
    iso = _adapter_evidence(rows=64)
    aniso = _adapter_evidence(rows=64, cond=20.0)
    assert iso.frame.ok and aniso.frame.ok
    assert aniso.frame.cond > 10.0
    need_iso = required_rows(iso.frame, max_error=0.01)
    need_aniso = required_rows(aniso.frame, max_error=0.01)
    assert need_aniso > need_iso
    ok = plan_attach(reg, name="joint", supports=offers, adapter=iso,
                     adapter_max_error=0.01)
    assert ok.allowed and ok.adapter_min_rows == need_iso
    denied = plan_attach(reg, name="joint", supports=offers, adapter=aniso,
                         adapter_max_error=0.01)
    assert not denied.allowed and denied.reason == "adapter_underpowered"
    assert denied.adapter_min_rows == need_aniso


def test_nonorthogonal_adapter_must_be_documented():
    # v88：残差超过正交预算 ⇒ 必须声明前处理与帧版本，白化不能事后补
    reg, a, c = _two_components()
    offers = [SupportOffer(a, "paired"), SupportOffer(c, "sync")]
    ev = _adapter_evidence(y_scale=1.08)
    assert ev.frame.ok and ev.frame.residual_rel > 0.02
    denied = plan_attach(reg, name="joint", supports=offers, adapter=ev)
    assert not denied.allowed
    assert denied.reason == "adapter_nonorthogonal_undocumented"
    ok = plan_attach(reg, name="joint", supports=offers,
                     adapter=AdapterEvidence(ev.frame, "zca-v1", ev.rows,
                                             preprocessing="zca"))
    assert ok.allowed and ok.adapter_preprocessing == "zca"


def test_orthogonal_adapter_needs_no_preprocessing_declaration():
    reg, a, c = _two_components()
    offers = [SupportOffer(a, "paired"), SupportOffer(c, "sync")]
    ev = _adapter_evidence()
    assert ev.frame.residual_rel <= 0.02
    plan = plan_attach(reg, name="joint", supports=offers, adapter=ev)
    assert plan.allowed and plan.adapter_preprocessing == ""


def _free_adapter(rows=64, dim=8, residual=0.02, version="free-v1",
                  calibrated=True):
    return LinearAdapterEvidence(heldout_residual=residual, rows=rows, dim=dim,
                                 frame_version=version, calibrated=calibrated)


def test_bridge_accepts_free_adapter_with_parameter_budget():
    # v94：自由线性适配器要 rows >= dim²（v87）与留出残差
    reg, a, c = _two_components()
    offers = [SupportOffer(a, "paired"), SupportOffer(c, "sync")]
    plan = plan_attach(reg, name="joint", supports=offers,
                       linear_adapter=_free_adapter())
    assert plan.allowed and plan.calibration == "adapter_free"
    assert plan.adapter_class == "free"
    assert plan.linear_adapter_rows == 64
    assert plan.linear_adapter_min_rows == 64
    assert plan.certificate_version == "free-v1"
    assert plan.reference == ("free-v1",)


def test_bridge_free_adapter_underpowered():
    reg, a, c = _two_components()
    offers = [SupportOffer(a, "paired"), SupportOffer(c, "sync")]
    plan = plan_attach(reg, name="joint", supports=offers,
                       linear_adapter=_free_adapter(rows=63))
    assert not plan.allowed and plan.reason == "linear_adapter_underpowered"
    assert plan.adapter_min_rows == 64


def test_bridge_free_adapter_residual_and_calibration_guards():
    reg, a, c = _two_components()
    offers = [SupportOffer(a, "paired"), SupportOffer(c, "sync")]
    high = plan_attach(reg, name="joint", supports=offers,
                       linear_adapter=_free_adapter(residual=0.06))
    assert high.reason == "linear_adapter_residual_too_large"
    uncal = plan_attach(reg, name="joint", supports=offers,
                        linear_adapter=_free_adapter(calibrated=False))
    assert uncal.reason == "linear_adapter_uncertified"


def test_bridge_prefers_orth_adapter_over_free():
    reg, a, c = _two_components()
    offers = [SupportOffer(a, "paired"), SupportOffer(c, "sync")]
    plan = plan_attach(reg, name="joint", supports=offers,
                       adapter=_adapter_evidence(),
                       linear_adapter=_free_adapter())
    assert plan.allowed and plan.adapter_class == "orth"
    assert plan.linear_adapter_rows == 0
    bad_cert = _cert((a, c), votes={"agree": 1, "disagree": 4})
    out = plan_attach(reg, name="joint", supports=offers,
                      certificate=bad_cert, linear_adapter=_free_adapter())
    assert not out.allowed and out.reason == "bridge_certificate_rejected"


def _corr(top1=0.839, null_q95=0.0029, n_pairs=1024, frame_gap=1.365):
    return CorrespondenceEvidence(top1=top1, null_q95=null_q95,
                                  n_pairs=n_pairs, frame_gap=frame_gap)


def _good_estimate(d=4, n=64, seed=21):
    g = torch.Generator().manual_seed(seed)
    x = torch.randn(n, d, generator=g, dtype=torch.float64)
    q, _ = torch.linalg.qr(torch.randn(d, d, generator=g, dtype=torch.float64))
    y = x @ q + 0.01 * torch.randn(n, d, generator=g, dtype=torch.float64)
    return estimate_relative_frame(x, y)


def _corr_ok():
    return CorrespondenceEvidence(top1=0.84, null_q95=0.003, n_pairs=1024,
                                  frame_gap=1.36)


def test_promote_semantic_node_to_shared_frame_readout():
    """对应型接入的节点在拿到带证据的证书后可以提升为共享读出（§2.2.141.3 / v106）。"""
    reg, a, _, _ = _chain()
    node = reg.add_modality("audio")
    reg.add_edge(a, node, "paired")
    est = _good_estimate()
    cert = certify_frame({"agree": 5, "disagree": 0},
                         certified_fmax(200, 20, n_refs=5),
                         anchors=(node,), reference_version="ckpt-A",
                         frame_version="f1", evidence=est)
    plan = plan_promote(reg, node_id=node, current_calibration="correspondence",
                        certificate=cert, correspondence=_corr_ok(),
                        readout_refit_rows=128)
    assert plan.allowed and plan.to_calibration == "frame"
    assert plan.requires_readout_recertification
    assert plan.stale_readouts == (node,)
    assert plan.readout_refit_rows == 128
    assert plan.frame_version == "f1"
    assert plan.correspondence_top1 == pytest.approx(0.84)


def test_promote_requires_frame_evidence_and_coverage():
    """裸票证书不能提升；证书必须覆盖本节点；帧身份必须一致（v65/v71/v77）。"""
    reg, a, _, _ = _chain()
    node = reg.add_modality("audio")
    reg.add_edge(a, node, "paired")
    bare = _cert((node,), version="ckpt-A", frame="f1")
    out = plan_promote(reg, node_id=node, current_calibration="correspondence",
                       certificate=bare, correspondence=_corr_ok(),
                       readout_refit_rows=128)
    assert not out.allowed and out.reason == "promotion_requires_frame_evidence"
    est = _good_estimate()
    elsewhere = certify_frame({"agree": 5, "disagree": 0},
                              certified_fmax(200, 20, n_refs=5),
                              anchors=(a,), reference_version="ckpt-A",
                              frame_version="f1", evidence=est)
    out = plan_promote(reg, node_id=node, current_calibration="correspondence",
                       certificate=elsewhere, correspondence=_corr_ok(),
                       readout_refit_rows=128)
    assert not out.allowed and out.reason == "certificate_anchors_mismatch"
    good = certify_frame({"agree": 5, "disagree": 0},
                         certified_fmax(200, 20, n_refs=5),
                         anchors=(node,), reference_version="ckpt-A",
                         frame_version="f1", evidence=est)
    out = plan_promote(reg, node_id=node, current_calibration="correspondence",
                       certificate=good, correspondence=_corr_ok(),
                       frame_version="f2", readout_refit_rows=128)
    assert not out.allowed and out.reason == "frame_version_mismatch"
    rejected = certify_frame({"agree": 1, "disagree": 4},
                             certified_fmax(200, 20, n_refs=5),
                             anchors=(node,), reference_version="ckpt-A",
                             frame_version="f1", evidence=est)
    out = plan_promote(reg, node_id=node, current_calibration="correspondence",
                       certificate=rejected, correspondence=_corr_ok(),
                       readout_refit_rows=128)
    assert not out.allowed and out.reason == "certificate_rejected"


def test_promote_shared_readout_route_needs_only_calibration_rows():
    """shared 路线只需要帧标定预算（v107：正交帧下 n_cal=32 回到地板）。"""
    reg, a, _, _ = _chain()
    node = reg.add_modality("audio")
    reg.add_edge(a, node, "paired")
    est = _good_estimate()
    cert = certify_frame({"agree": 5, "disagree": 0},
                         certified_fmax(200, 20, n_refs=5),
                         anchors=(node,), reference_version="ckpt-A",
                         frame_version="f1", evidence=est)
    plan = plan_promote(reg, node_id=node, current_calibration="correspondence",
                        certificate=cert, correspondence=_corr_ok(),
                        readout_route="shared", calibration_rows=64)
    assert plan.allowed and plan.readout_route == "shared"
    assert plan.calibration_rows == 64 and plan.readout_refit_rows == 0
    out = plan_promote(reg, node_id=node, current_calibration="correspondence",
                       certificate=cert, correspondence=_corr_ok(),
                       readout_route="shared")
    assert not out.allowed and out.reason == "calibration_budget_missing"
    out = plan_promote(reg, node_id=node, current_calibration="correspondence",
                       certificate=cert, correspondence=_corr_ok(),
                       readout_route="magic", calibration_rows=64)
    assert not out.allowed and out.reason == "bad_readout_route"


def test_promote_fails_closed_on_lost_correspondence_and_missing_budget():
    """提升后共享读出仍要保持对应；换帧必须给重拟合预算（v81/v103）。"""
    reg, a, _, _ = _chain()
    node = reg.add_modality("audio")
    reg.add_edge(a, node, "paired")
    est = _good_estimate()
    cert = certify_frame({"agree": 5, "disagree": 0},
                         certified_fmax(200, 20, n_refs=5),
                         anchors=(node,), reference_version="ckpt-A",
                         frame_version="f1", evidence=est)
    lost = CorrespondenceEvidence(top1=0.002, null_q95=0.003, n_pairs=1024,
                                  frame_gap=1.36)
    out = plan_promote(reg, node_id=node, current_calibration="correspondence",
                       certificate=cert, correspondence=lost,
                       readout_refit_rows=128)
    assert not out.allowed and out.reason == "correspondence_lost"
    out = plan_promote(reg, node_id=node, current_calibration="correspondence",
                       certificate=cert, correspondence=_corr_ok())
    assert not out.allowed and out.reason == "readout_budget_missing"
    out = plan_promote(reg, node_id=node, current_calibration="correspondence",
                       certificate=cert, correspondence=None,
                       readout_refit_rows=128)
    assert not out.allowed and out.reason == "no_correspondence_evidence"
    out = plan_promote(reg, node_id=node, current_calibration="frame",
                       certificate=cert, correspondence=_corr_ok(),
                       readout_refit_rows=128)
    assert not out.allowed and out.reason == "already_framed"
    out = plan_promote(reg, node_id="missing#0", current_calibration="uncalibrated",
                       certificate=cert, readout_refit_rows=128)
    assert not out.allowed and out.reason == "unknown_node"


def test_semantic_attach_requires_correspondence_evidence():
    """语义接入必须出示对应型证据，且只在**不桥接**时可用（§2.2.141.2 / v103）。"""
    reg, a, b, _ = _chain()
    offers = [SupportOffer(a, "paired")]
    assert plan_semantic_attach(reg, name="audio", supports=offers).reason == \
        "no_correspondence_evidence"
    plan = plan_semantic_attach(reg, name="audio", supports=offers,
                                correspondence=_corr())
    assert plan.allowed and plan.calibration == "correspondence"
    assert plan.readout_policy == "private_until_frame"
    assert plan.requires_state_init and plan.state_init_policy == "zero"
    assert plan.correspondence_pairs == 1024
    assert plan.frame_gap == pytest.approx(1.365)
    assert not plan.merges


def test_semantic_attach_rejects_bridge_and_trunk_update():
    """桥接=断言同帧，对应型证据做不到；语义路径也不许更新共享主干。"""
    reg, a, c = _two_components()
    offers = [SupportOffer(a, "paired"), SupportOffer(c, "sync")]
    out = plan_semantic_attach(reg, name="joint", supports=offers,
                               correspondence=_corr())
    assert not out.allowed and out.reason == "bridge_requires_frame"
    single = [SupportOffer(a, "paired")]
    # 语义路径没有 shared_trunk_update 开关：它恒为 False
    ok = plan_semantic_attach(reg, name="joint", supports=single,
                              correspondence=_corr())
    assert ok.allowed and ok.shared_trunk_update is False


def test_semantic_attach_fails_closed_on_weak_evidence():
    """低于置换零、配对不足、已有帧关系都 fail-closed（v103 标定）。"""
    reg, a, _, _ = _chain()
    offers = [SupportOffer(a, "paired")]
    below = plan_semantic_attach(reg, name="audio", supports=offers,
                                 correspondence=_corr(top1=0.002))
    assert not below.allowed and below.reason == "correspondence_below_null"
    under = plan_semantic_attach(reg, name="audio", supports=offers,
                                 correspondence=_corr(n_pairs=64))
    assert not under.allowed and under.reason == "correspondence_underpowered"
    framed = plan_semantic_attach(reg, name="audio", supports=offers,
                                  correspondence=_corr(frame_gap=0.05))
    assert not framed.allowed and framed.reason == "frame_present_use_frame_path"
    weak = plan_semantic_attach(reg, name="audio", supports=offers,
                                correspondence=_corr(top1=0.003, null_q95=0.003))
    assert not weak.allowed and weak.reason == "correspondence_below_null"




def test_registry_epoch_binding_rejects_cross_generation_evidence():
    r"""证书/适配器绑定世代后，换表重建的同 id 证据必须被拒（§2.2.141.4 / v109）。"""
    reg = ModalityRegistry(epoch="gen-1")
    a = reg.add_modality("vision")
    b = reg.add_modality("text")
    reg.add_edge(a, b, "paired", "ckpt-A")
    c = reg.add_modality("touch")
    d = reg.add_modality("audio")
    reg.add_edge(c, d, "paired", "ckpt-A")
    offers = [SupportOffer(a, "paired"), SupportOffer(c, "sync")]
    est = _good_estimate()
    calib = certified_fmax(200, 20, n_refs=5)
    good = certify_frame({"agree": 5, "disagree": 0}, calib, anchors=(a, c),
                         reference_version="ckpt-A", frame_version="f1",
                         evidence=est, registry_epoch="gen-1")
    old = certify_frame({"agree": 5, "disagree": 0}, calib, anchors=(a, c),
                        reference_version="ckpt-A", frame_version="f1",
                        evidence=est, registry_epoch="gen-2")
    assert good.registry_epoch == "gen-1" and old.registry_epoch == "gen-2"
    ok = plan_attach(reg, name="joint", supports=offers, certificate=good)
    assert ok.allowed
    out = plan_attach(reg, name="joint", supports=offers, certificate=old)
    assert not out.allowed and out.reason == "certificate_registry_mismatch"
    ad_ok = AdapterEvidence(frame=est, frame_version="f1", rows=512,
                            registry_epoch="gen-1")
    ad_old = AdapterEvidence(frame=est, frame_version="f1", rows=512,
                             registry_epoch="gen-2")
    assert plan_attach(reg, name="joint", supports=offers, adapter=ad_ok).allowed
    out = plan_attach(reg, name="joint", supports=offers, adapter=ad_old)
    assert not out.allowed and out.reason == "adapter_registry_mismatch"


def test_epoch_binding_applies_to_promote_and_switch():
    r"""提升与切换同样核对世代绑定（§2.2.141.4 / v109）。"""
    reg = ModalityRegistry(epoch="gen-1")
    v = reg.add_modality("vision")
    t = reg.add_modality("text")
    reg.add_edge(v, t, "paired", "ckpt-A")
    node = reg.add_modality("audio")
    reg.add_edge(v, node, "paired", "ckpt-A")
    est = _good_estimate()
    calib = certified_fmax(200, 20, n_refs=5)
    old = certify_frame({"agree": 5, "disagree": 0}, calib, anchors=(node,),
                        reference_version="ckpt-A", frame_version="f1",
                        evidence=est, registry_epoch="gen-2")
    out = plan_promote(reg, node_id=node, current_calibration="correspondence",
                       certificate=old, correspondence=_corr(),
                       readout_refit_rows=128)
    assert not out.allowed and out.reason == "certificate_registry_mismatch"
    active = certify_frame({"agree": 5, "disagree": 0}, calib, anchors=(v, t),
                           reference_version="ckpt-A", frame_version="f1",
                           evidence=est, registry_epoch="gen-1")
    standby = certify_frame({"agree": 5, "disagree": 0}, calib, anchors=(v, node),
                            reference_version="ckpt-A", frame_version="f1",
                            evidence=est, registry_epoch="gen-2")
    sw = plan_switch(reg, from_node=t, to_node=node, certificate=standby,
                     gate=SwitchDecision(True, "ok", 8, -5.0, 1),
                     active_certificates=[active])
    assert not sw.allowed and sw.reason == "certificate_registry_mismatch"


def test_registry_epoch_binding_rejects_cross_generation_evidence():
    r"""证书/适配器绑定世代后，换表重建的同 id 证据必须被拒（§2.2.141.4 / v109）。"""
    reg = ModalityRegistry(epoch="gen-1")
    a = reg.add_modality("vision")
    b = reg.add_modality("text")
    reg.add_edge(a, b, "paired", "ckpt-A")
    c = reg.add_modality("touch")
    d = reg.add_modality("audio")
    reg.add_edge(c, d, "paired", "ckpt-A")
    offers = [SupportOffer(a, "paired"), SupportOffer(c, "sync")]
    est = _good_estimate()
    calib = certified_fmax(200, 20, n_refs=5)
    good = certify_frame({"agree": 5, "disagree": 0}, calib, anchors=(a, c),
                         reference_version="ckpt-A", frame_version="f1",
                         evidence=est, registry_epoch="gen-1")
    old = certify_frame({"agree": 5, "disagree": 0}, calib, anchors=(a, c),
                        reference_version="ckpt-A", frame_version="f1",
                        evidence=est, registry_epoch="gen-2")
    assert good.registry_epoch == "gen-1" and old.registry_epoch == "gen-2"
    ok = plan_attach(reg, name="joint", supports=offers, certificate=good)
    assert ok.allowed
    out = plan_attach(reg, name="joint", supports=offers, certificate=old)
    assert not out.allowed and out.reason == "certificate_registry_mismatch"
    ad_ok = AdapterEvidence(frame=est, frame_version="f1", rows=512,
                            registry_epoch="gen-1")
    ad_old = AdapterEvidence(frame=est, frame_version="f1", rows=512,
                             registry_epoch="gen-2")
    assert plan_attach(reg, name="joint", supports=offers, adapter=ad_ok).allowed
    out = plan_attach(reg, name="joint", supports=offers, adapter=ad_old)
    assert not out.allowed and out.reason == "adapter_registry_mismatch"


def test_epoch_binding_applies_to_promote_and_switch():
    r"""提升与切换同样核对世代绑定（§2.2.141.4 / v109）。"""
    reg = ModalityRegistry(epoch="gen-1")
    v = reg.add_modality("vision")
    t = reg.add_modality("text")
    reg.add_edge(v, t, "paired", "ckpt-A")
    node = reg.add_modality("audio")
    reg.add_edge(v, node, "paired", "ckpt-A")
    est = _good_estimate()
    calib = certified_fmax(200, 20, n_refs=5)
    old = certify_frame({"agree": 5, "disagree": 0}, calib, anchors=(node,),
                        reference_version="ckpt-A", frame_version="f1",
                        evidence=est, registry_epoch="gen-2")
    out = plan_promote(reg, node_id=node, current_calibration="correspondence",
                       certificate=old, correspondence=_corr(),
                       readout_refit_rows=128)
    assert not out.allowed and out.reason == "certificate_registry_mismatch"
    active = certify_frame({"agree": 5, "disagree": 0}, calib, anchors=(v, t),
                           reference_version="ckpt-A", frame_version="f1",
                           evidence=est, registry_epoch="gen-1")
    standby = certify_frame({"agree": 5, "disagree": 0}, calib, anchors=(v, node),
                            reference_version="ckpt-A", frame_version="f1",
                            evidence=est, registry_epoch="gen-2")
    sw = plan_switch(reg, from_node=t, to_node=node, certificate=standby,
                     gate=SwitchDecision(True, "ok", 8, -5.0, 1),
                     active_certificates=[active])
    assert not sw.allowed and sw.reason == "certificate_registry_mismatch"
