"""模态/参考注册表的组件、帧秩与 fail-closed 不变量（框架能力「多模态规范与动态接入」，DEV §2.2.124.2）。

只断言注册表自身的不变量与计数规则（对应 Lean `ReferenceMajority`），
不涉及模型前向、训练或任何数值现象。
"""

from __future__ import annotations

import pytest

from model.modality_registry import (
    ModalityRegistry,
    certify_agreement,
    certify_frame,
)
from model.reference_calibration import certified_fmax


def _graph():
    reg = ModalityRegistry()
    a = reg.add_modality("vision")
    b = reg.add_modality("text")
    c = reg.add_modality("touch")
    reg.add_edge(a, b, "paired", "ckpt-A")
    reg.add_edge(b, c, "dynamics", "F-v1")
    return reg, a, b, c


def test_components_and_frame_rank():
    reg, a, b, c = _graph()
    d = reg.add_modality("audio")
    comps = reg.components()
    assert sorted(sorted(g) for g in comps) == sorted(sorted(g) for g in ([a, b, c], [d]))
    big = next(g for g in comps if len(g) == 3)
    small = next(g for g in comps if len(g) == 1)
    assert reg.frame_rank(big) == 2
    assert reg.frame_rank(small) == 0
    # 无支持边的单节点分量只能标 uncalibrated
    assert reg.uncalibrated() == [[d]]


def test_retire_drops_edges():
    reg, a, b, c = _graph()
    reg.retire(b)
    assert reg.edges() == []
    assert sorted(sorted(g) for g in reg.components()) == sorted(sorted(g) for g in ([a], [c]))
    assert reg.frame_rank([a]) == 0


def test_retired_node_rejects_edge():
    reg, a, b, c = _graph()
    reg.retire(a)
    reg2 = ModalityRegistry()
    x = reg2.add_modality("vision")
    y = reg2.add_modality("text")
    reg2.retire(x)
    with pytest.raises(ValueError):
        reg2.add_edge(x, y, "paired")


def test_dynamics_edge_requires_version():
    reg = ModalityRegistry()
    a = reg.add_modality("vision")
    b = reg.add_modality("touch")
    with pytest.raises(ValueError):
        reg.add_edge(a, b, "dynamics")
    reg.add_edge(a, b, "dynamics", "F-v1")
    assert len(reg.edges()) == 1


def test_bad_edges_rejected():
    reg = ModalityRegistry()
    a = reg.add_modality("vision")
    b = reg.add_modality("text")
    with pytest.raises(ValueError):
        reg.add_edge(a, a, "paired")
    with pytest.raises(ValueError):
        reg.add_edge(a, b, "guess")
    reg.add_edge(a, b, "paired")
    with pytest.raises(ValueError):
        reg.add_edge(b, a, "paired")


def test_majority_accept_requires_more_than_2f():
    reg = ModalityRegistry()
    ok = reg.majority_decision({"v1": 4, "v2": 1}, f_max=2, rho=0.0)
    assert ok["accept"] is True and ok["value"] == "v1"
    # n = 2f 时 Lean tie_witness 允许平局：必须 abstain
    tie = reg.majority_decision({"v1": 2, "v2": 2}, f_max=2, rho=0.0)
    assert tie["accept"] is False
    assert "certified_refs_not_gt_2f" in tie["reasons"]
    assert "no_strict_majority" in tie["reasons"]


def test_majority_correlation_fail_closed():
    reg = ModalityRegistry()
    out = reg.majority_decision({"v1": 5}, f_max=1, rho=0.8, rho_max=0.5)
    assert out["accept"] is False
    assert out["reasons"] == ["reference_correlation"]
    assert out["value"] is None


def test_majority_no_strict_majority():
    reg = ModalityRegistry()
    out = reg.majority_decision({"v1": 3, "v2": 3}, f_max=1, rho=0.0)
    assert out["accept"] is False
    assert "no_strict_majority" in out["reasons"]


def test_certified_references_exclude_unfrozen_and_common_mode():
    reg = ModalityRegistry()
    reg.add_reference("ema", "v1", frozen=True, failure_mode="independent")
    reg.add_reference("teacher", "v2", frozen=False)
    reg.add_reference("mirror", "v3", failure_mode="common_mode")
    names = [r.name for r in reg.certified_references()]
    assert names == ["ema"]


def test_certify_agreement_requires_agree_majority():
    assert certify_agreement({"agree": 2, "disagree": 1}, f_max=1)["certified"] is True
    # "disagree" 严格多数也算 majority 获胜，但不是认证
    bad = certify_agreement({"agree": 1, "disagree": 2}, f_max=1)
    assert bad["accept"] is True and bad["certified"] is False
    tie = certify_agreement({"agree": 1, "disagree": 1}, f_max=0)
    assert tie["certified"] is False and "no_strict_majority" in tie["reasons"]
    # R > 2f 守卫：5 票同意在 f_max=3 时拒绝认证
    assert certify_agreement({"agree": 5}, f_max=2)["certified"] is True
    assert certify_agreement({"agree": 5}, f_max=3)["certified"] is False
    # 相关性超阈：abstain
    assert certify_agreement({"agree": 5}, f_max=1, rho=0.8)["certified"] is False


def test_certify_frame_binds_calibration_and_anchors():
    calib = certified_fmax(200, 20, n_refs=5)          # p=0.1 ⇒ f_max=2、可认证
    cert = certify_frame({"agree": 5, "disagree": 0}, calib,
                         anchors=("b#0", "a#0"), reference_version="ckpt-A")
    assert cert.accepted and cert.reasons == ()
    assert cert.anchors == ("a#0", "b#0")
    assert cert.covers(("a#0",)) and not cert.covers(("c#0",))
    assert cert.votes == (("agree", 5), ("disagree", 0))
    assert cert.f_max == calib.f_max and cert.alpha == calib.alpha
    assert cert.dependence == "iid"


def test_certify_frame_fail_closed_on_uncertifiable_calibration():
    # p=0.2、R=5 ⇒ f_max=3，5 > 6 不成立：票再多也不能认证
    calib = certified_fmax(200, 40, n_refs=5)
    assert not calib.certifiable
    cert = certify_frame({"agree": 5, "disagree": 0}, calib, anchors=("a#0",))
    assert not cert.accepted
    assert "calibration_not_certifiable" in cert.reasons


def test_certify_frame_disagree_majority_is_not_certified():
    calib = certified_fmax(200, 20, n_refs=5)
    cert = certify_frame({"agree": 2, "disagree": 3}, calib, anchors=("a#0",))
    # majority_decision 会接受 "disagree" 获胜，但认证必须是 agree
    assert not cert.accepted and cert.reasons == ()


def test_registry_round_trip():
    reg, a, b, c = _graph()
    reg.add_reference("ema", "v1")
    data = reg.to_dict()
    back = ModalityRegistry.from_dict(data)
    assert back.components() == reg.components()
    assert [e.support for e in back.edges()] == ["paired", "dynamics"]
    assert [r.name for r in back.certified_references()] == ["ema"]
    assert back.to_dict() == data


def test_registry_epoch_survives_round_trip():
    """`epoch` 必须随表持久化：否则忠实保存/重载后所有绑定世代的证书都被误拒（§2.2.141.7 / v115）。"""
    reg = ModalityRegistry(epoch="gen-1")
    v = reg.add_modality("vision")
    t = reg.add_modality("text")
    c = reg.add_modality("touch")
    reg.add_edge(v, t, "paired", "ckpt-A")
    cert = certify_frame({"agree": 5, "disagree": 0},
                         certified_fmax(200, 20, n_refs=5),
                         anchors=(v, c), reference_version="ckpt-A",
                         frame_version="f1", registry_epoch="gen-1")
    back = ModalityRegistry.from_dict(reg.to_dict())
    assert back.epoch == "gen-1"
    from model.modality_access import SupportOffer, plan_attach
    offers = [SupportOffer(v, "paired"), SupportOffer(c, "paired")]
    # 同世代重载 ⇒ 证书仍可用（桥接两个分量）；换世代重载 ⇒ 被拒
    assert plan_attach(back, name="joint", supports=offers,
                       certificate=cert).allowed
    other = ModalityRegistry.from_dict({**reg.to_dict(), "epoch": "gen-2"})
    out = plan_attach(other, name="joint", supports=offers, certificate=cert)
    assert not out.allowed and out.reason == "certificate_registry_mismatch"


def test_gate_budget_limits_rejections_and_survives_round_trip():
    """v50：拒绝预算必须预先声明，`coupled` 累加、`independent` 不消耗。"""
    reg, a, _, _ = _graph()
    assert reg.gate_record(a, "vision/v1").max_rejects == 1      # 默认吸收态
    reg.set_gate_budget(a, "vision/v1", 3)
    reg.set_gate_verdict(a, "vision/v1", "coupled")
    assert reg.gate_record(a, "vision/v1").rejects == 1
    reg.set_gate_verdict(a, "vision/v1", "independent")
    assert reg.gate_record(a, "vision/v1").rejects == 1
    reg.set_gate_verdict(a, "vision/v1", "coupled")
    reg.set_gate_verdict(a, "vision/v1", "coupled")
    assert reg.gate_record(a, "vision/v1").rejects == 3
    with pytest.raises(ValueError):                             # 用尽后不得再记
        reg.set_gate_verdict(a, "vision/v1", "coupled")
    with pytest.raises(ValueError):                             # 上限不能事后缩小
        reg.set_gate_budget(a, "vision/v1", 2)

    back = ModalityRegistry.from_dict(reg.to_dict())
    assert back.gate_record(a, "vision/v1").rejects == 3
    assert back.gate_record(a, "vision/v1").max_rejects == 3


def test_certify_frame_requires_frame_evidence_when_given():
    from model.frame_estimator import estimate_relative_frame
    import torch
    calib = certified_fmax(200, 20, n_refs=5)
    votes = {"agree": 4, "disagree": 1}
    g = torch.Generator().manual_seed(0)
    d, n, kappa = 8, 512, 100.0
    z = torch.randn(n, d, generator=g, dtype=torch.float64)
    r = torch.linalg.qr(torch.randn(d, d, generator=g, dtype=torch.float64))[0]
    lam = torch.ones(d, dtype=torch.float64)
    lam[-1] = 1.0 / kappa
    x1 = z @ torch.diag(lam)
    ok_est = estimate_relative_frame(x1, x1 @ r)
    lam2 = lam.clone()
    lam2[-2] = 1.0 / kappa
    x2 = z @ torch.diag(lam2)
    bad_est = estimate_relative_frame(x2, x2 @ r)
    assert ok_est.ok and not bad_est.ok
    base = certify_frame(votes, calib, anchors=("a",), frame_version="f1")
    assert base.accepted
    good = certify_frame(votes, calib, anchors=("a",), frame_version="f1",
                         evidence=ok_est)
    assert good.accepted
    bad = certify_frame(votes, calib, anchors=("a",), frame_version="f1",
                        evidence=bad_est)
    assert not bad.accepted
    assert "frame_evidence_rejected" in bad.reasons


def test_certify_frame_requires_consistency_when_given():
    from model.frame_consistency import Localization
    calib = certified_fmax(200, 20, n_refs=5)
    votes = {"agree": 4, "disagree": 1}
    amb = Localization(True, (("a", "b"), ("b", "c")), 2, True)
    out = certify_frame(votes, calib, anchors=("a",), frame_version="f1",
                        consistency=amb)
    assert not out.accepted and "frame_consistency_ambiguous" in out.reasons
    # 唯一嫌疑不在证书锚上 ⇒ 放行
    ok = Localization(True, (("a", "b"),), 1, False)
    assert certify_frame(votes, calib, anchors=("a",), frame_version="f1",
                         consistency=ok).accepted
    # 唯一嫌疑正好落在证书锚内 ⇒ 拒绝（本证书自身不自洽）
    bad = certify_frame(votes, calib, anchors=("a", "b"), frame_version="f1",
                        consistency=ok)
    assert not bad.accepted and "frame_inconsistent" in bad.reasons
    # 未检出 ⇒ 不干预
    clean = Localization(False, (), 0, True)
    assert certify_frame(votes, calib, anchors=("a",), frame_version="f1",
                         consistency=clean).accepted
