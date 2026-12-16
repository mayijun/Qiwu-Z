r"""读出作用域路由：`private_until_frame` 必须可执行（框架能力「多模态规范与动态接入」，DEV §2.2.141.5）。

只断言**访问控制**：私有读出不能被当作共享读出、提升后旧私有读出必须失效、
共享读必须帧身份与注册表世代一致、批量读不允许部分聚合两套坐标系。不涉及模型
前向、训练或真实数据；不断言任何误差数值（v107 的 29× 是标定证据，不是不变量）。

对应证据：v103（语义接入的自留读出）、v106/v107（提升与读出路线）、
v41（帧身份不可互换）、v109（世代绑定）、v133（声明帧正确但预处理协议不同时
代价同级、分数只识破一半，故声明必须覆盖帧+协议+tap）。
"""

from __future__ import annotations

import pytest
import torch

from model.frame_estimator import estimate_relative_frame
from model.modality_access import (CorrespondenceEvidence, SupportOffer,
                                   plan_attach, plan_promote,
                                   plan_semantic_attach)
from model.modality_registry import ModalityRegistry, certify_frame
from model.readout_routing import FrameClaim, ReadoutRouter
from model.reference_calibration import certified_fmax


def _estimate(d=4, n=64, seed=3):
    g = torch.Generator().manual_seed(seed)
    x = torch.randn(n, d, generator=g, dtype=torch.float64)
    q, _ = torch.linalg.qr(torch.randn(d, d, generator=g, dtype=torch.float64))
    y = x @ q + 0.01 * torch.randn(n, d, generator=g, dtype=torch.float64)
    return estimate_relative_frame(x, y)


def _cert(anchors, frame="f1", epoch=""):
    return certify_frame({"agree": 5, "disagree": 0},
                         certified_fmax(200, 20, n_refs=5),
                         anchors=anchors, reference_version="ckpt-A",
                         frame_version=frame, evidence=_estimate(),
                         registry_epoch=epoch)


def _corr(top1=0.84):
    return CorrespondenceEvidence(top1=top1, null_q95=0.003, n_pairs=1024,
                                  frame_gap=1.36)


def _registry_with_text():
    reg = ModalityRegistry()
    reg.add_modality("vision")
    reg.add_modality("text")
    reg.add_edge("vision#0", "text#0", "paired", "ckpt-A")
    return reg


def _attach_plan(reg):
    return plan_semantic_attach(reg, name="audio",
                                supports=[SupportOffer("vision#0", "paired")],
                                correspondence=_corr())


def test_private_readout_cannot_be_read_as_shared():
    """语义接入的私有读出被共享读请求拒绝；批量共享读整批拒绝（§2.2.141.5 / v103）。"""
    reg = _registry_with_text()
    plan = _attach_plan(reg)
    assert plan.allowed
    router = ReadoutRouter(registry_epoch="gen-1", frame_version="f1")
    router.bind("text#0", "text#0/shared:v1", "shared", frame_version="f1")
    router.apply_attach(plan, "audio#0/private:v1")
    assert router.route("audio#0", "private").allowed
    denied = router.route("audio#0", "shared")
    assert not denied.allowed and denied.reason == "private_scope_blocked"
    batch = router.route_batch(["text#0", "audio#0"], "shared")
    assert not batch.allowed and batch.blocked == ("audio#0",)
    assert router.route_batch(["text#0"], "shared").allowed


def test_promote_stales_private_readout_and_requires_frame_identity():
    """提升后旧私有读出立即失效；共享读要求帧身份一致（§2.2.141.5 / v106/v107）。"""
    reg = _registry_with_text()
    node = reg.add_modality("audio")
    reg.add_edge("vision#0", node, "paired", "ckpt-A")
    router = ReadoutRouter(registry_epoch="gen-1", frame_version="f2")
    router.bind(node, "audio#0/private:v1", "private")
    promote = plan_promote(reg, node_id=node, current_calibration="correspondence",
                           certificate=_cert((node,), frame="f2"),
                           correspondence=_corr(), readout_refit_rows=128)
    assert promote.allowed
    router.apply_promote(promote, "audio#0/refit:v2")
    assert router.stale_readouts(node) == ("audio#0/private:v1",)
    stale = router.route(node, "private")
    assert not stale.allowed and stale.reason == "shared_readout_not_private"
    assert router.route(node, "shared").allowed
    # 旧读出标识即使被重新登记也会被 stale 拦下（同一读出不得复活）
    router.bind(node, "audio#0/private:v1", "shared", frame_version="f2")
    revived = router.route(node, "shared")
    assert not revived.allowed and revived.reason == "stale_readout"


def test_shared_read_requires_frame_and_epoch_match():
    """共享绑定的帧身份与世代必须与当前一致；空串=未绑定（§2.2.141.5 / v41/v109）。"""
    router = ReadoutRouter(registry_epoch="gen-2", frame_version="f2")
    router.bind("a#0", "a#0/readout:v1", "shared", frame_version="f1")
    assert router.route("a#0", "shared").reason == "frame_version_mismatch"
    router.bind("b#0", "b#0/readout:v1", "shared")
    assert router.route("b#0", "shared").reason == "missing_frame_version"
    router.bind("c#0", "c#0/readout:v1", "shared", frame_version="f2",
                registry_epoch="gen-1")
    assert router.route("c#0", "shared").reason == "registry_epoch_mismatch"
    router.bind("d#0", "d#0/readout:v1", "shared", frame_version="f2",
                registry_epoch="")
    assert router.route("d#0", "shared").allowed


def test_retired_and_unknown_nodes_fail_closed():
    """退役/未知节点一律拒绝；退役后不得重新绑定（§2.2.141.5）。"""
    router = ReadoutRouter(frame_version="f1")
    assert router.route("ghost#0", "shared").reason == "unknown_node"
    router.bind("a#0", "a#0/readout:v1", "shared", frame_version="f1")
    router.retire("a#0")
    assert router.route("a#0", "shared").reason == "retired_node"
    with pytest.raises(ValueError):
        router.bind("a#0", "a#0/readout:v2", "shared", frame_version="f1")


def test_plan_gate_mismatch_is_rejected_at_bind_time():
    """只有放行的语义接入才允许登记私有读出；帧路线的计划不得走这条写侧（§2.2.141.5）。"""
    reg = _registry_with_text()
    router = ReadoutRouter()
    denied = plan_semantic_attach(reg, name="audio",
                                  supports=[SupportOffer("vision#0", "paired")],
                                  correspondence=CorrespondenceEvidence(
                                      top1=0.001, null_q95=0.003, n_pairs=1024,
                                      frame_gap=1.36))
    assert not denied.allowed
    with pytest.raises(ValueError):
        router.apply_attach(denied, "audio#0/private:v1")
    frame_path = plan_attach(reg, name="audio",
                             supports=[SupportOffer("vision#0", "paired")])
    assert frame_path.readout_policy == ""      # 帧路线没有私有读出策略
    with pytest.raises(ValueError):
        router.apply_attach(frame_path, "audio#0/private:v1")


def _claim(frame="f1", prep="nomask", tap="image_final_mean", **kw):
    fields = {"frame_version": frame, "preprocessing": prep, "tap": tap}
    fields.update(kw)
    return FrameClaim(**fields)


def _router_with_declared_binding():
    router = ReadoutRouter(frame_version="f1")
    router.bind("vision", "vision/shared:v1", "shared", frame_version="f1",
                preprocessing="nomask", tap="image_final_mean")
    return router


def test_frame_claim_complete_and_matching_is_allowed():
    """帧 + 预处理协议 + tap 三者齐备且与绑定一致时放行（v133 声明式身份）。"""
    router = _router_with_declared_binding()
    decision = router.route_with_claim("vision", _claim())
    assert decision.allowed and decision.reason == "ok"
    assert decision.frame_version == "f1"


@pytest.mark.parametrize("missing", ["frame_version", "preprocessing", "tap"])
def test_frame_claim_missing_any_field_fails_closed(missing):
    """声明缺任一项都不能验证，必须拒绝（v132：缺帧不许猜）。"""
    router = _router_with_declared_binding()
    claim = _claim(**{missing: ""})
    decision = router.route_with_claim("vision", claim)
    assert not decision.allowed and decision.reason == "frame_claim_incomplete"


@pytest.mark.parametrize("field,value,reason", [
    ("frame_version", "f2", "frame_claim_mismatch"),
    ("preprocessing", "masked", "preprocessing_claim_mismatch"),
    ("tap", "text_pool", "tap_claim_mismatch"),
])
def test_frame_claim_mismatch_on_each_field(field, value, reason):
    """帧/协议/tap 任一不符都拒绝；协议不符即 v133 的 masked-vs-nomask 故障。"""
    router = _router_with_declared_binding()
    decision = router.route_with_claim("vision", _claim(**{field: value}))
    assert not decision.allowed and decision.reason == reason


@pytest.mark.parametrize("prep,tap", [("", "image_final_mean"),
                                      ("nomask", "")])
def test_binding_without_protocol_or_tap_cannot_verify(prep, tap):
    """绑定侧缺协议/tap 时无法验证声明，同样 fail-closed（不允许"验证不了就放行"）。"""
    router = ReadoutRouter(frame_version="f1")
    router.bind("vision", "vision/shared:v1", "shared", frame_version="f1",
                preprocessing=prep, tap=tap)
    decision = router.route_with_claim("vision", _claim())
    assert not decision.allowed and decision.reason == "binding_undeclared"


def test_evidence_sourced_claim_must_be_verified():
    """推断来源的声明必须通过二段归位验证（v132 已证开放集判帧只识破一半）。"""
    router = _router_with_declared_binding()
    raw = _claim(source="evidence")
    denied = router.route_with_claim("vision", raw)
    assert not denied.allowed and denied.reason == "frame_claim_unverified"
    ok = router.route_with_claim("vision", _claim(source="evidence", verified=True))
    assert ok.allowed


def test_claim_check_does_not_bypass_scope_rules():
    """声明齐全也不能绕过私有/共享作用域：先走原有 route 规则（v103）。"""
    router = ReadoutRouter(frame_version="f1")
    router.bind("audio", "audio/private:v1", "private", frame_version="f1",
                preprocessing="nomask", tap="image_final_mean")
    decision = router.route_with_claim("audio", _claim())
    assert not decision.allowed and decision.reason == "private_scope_blocked"


def _claim(frame="f1", prep="nomask", tap="image_final_mean", **kw):
    fields = {"frame_version": frame, "preprocessing": prep, "tap": tap}
    fields.update(kw)
    return FrameClaim(**fields)


def _router_with_declared_binding():
    router = ReadoutRouter(frame_version="f1")
    router.bind("vision", "vision/shared:v1", "shared", frame_version="f1",
                preprocessing="nomask", tap="image_final_mean")
    return router


def test_frame_claim_complete_and_matching_is_allowed():
    """帧 + 预处理协议 + tap 三者齐备且与绑定一致时放行（v133 声明式身份）。"""
    router = _router_with_declared_binding()
    decision = router.route_with_claim("vision", _claim())
    assert decision.allowed and decision.reason == "ok"
    assert decision.frame_version == "f1"


@pytest.mark.parametrize("missing", ["frame_version", "preprocessing", "tap"])
def test_frame_claim_missing_any_field_fails_closed(missing):
    """声明缺任一项都不能验证，必须拒绝（v132：缺帧不许猜）。"""
    router = _router_with_declared_binding()
    claim = _claim(**{missing: ""})
    decision = router.route_with_claim("vision", claim)
    assert not decision.allowed and decision.reason == "frame_claim_incomplete"


@pytest.mark.parametrize("field,value,reason", [
    ("frame_version", "f2", "frame_claim_mismatch"),
    ("preprocessing", "masked", "preprocessing_claim_mismatch"),
    ("tap", "text_pool", "tap_claim_mismatch"),
])
def test_frame_claim_mismatch_on_each_field(field, value, reason):
    """帧/协议/tap 任一不符都拒绝；协议不符即 v133 的 masked-vs-nomask 故障。"""
    router = _router_with_declared_binding()
    decision = router.route_with_claim("vision", _claim(**{field: value}))
    assert not decision.allowed and decision.reason == reason


@pytest.mark.parametrize("prep,tap", [("", "image_final_mean"),
                                      ("nomask", "")])
def test_binding_without_protocol_or_tap_cannot_verify(prep, tap):
    """绑定侧缺协议/tap 时无法验证声明，同样 fail-closed（不允许"验证不了就放行"）。"""
    router = ReadoutRouter(frame_version="f1")
    router.bind("vision", "vision/shared:v1", "shared", frame_version="f1",
                preprocessing=prep, tap=tap)
    decision = router.route_with_claim("vision", _claim())
    assert not decision.allowed and decision.reason == "binding_undeclared"


def test_evidence_sourced_claim_must_be_verified():
    """推断来源的声明必须通过二段归位验证（v132 已证开放集判帧只识破一半）。"""
    router = _router_with_declared_binding()
    raw = _claim(source="evidence")
    denied = router.route_with_claim("vision", raw)
    assert not denied.allowed and denied.reason == "frame_claim_unverified"
    ok = router.route_with_claim("vision", _claim(source="evidence", verified=True))
    assert ok.allowed


def test_claim_check_does_not_bypass_scope_rules():
    """声明齐全也不能绕过私有/共享作用域：先走原有 route 规则（v103）。"""
    router = ReadoutRouter(frame_version="f1")
    router.bind("audio", "audio/private:v1", "private", frame_version="f1",
                preprocessing="nomask", tap="image_final_mean")
    decision = router.route_with_claim("audio", _claim())
    assert not decision.allowed and decision.reason == "private_scope_blocked"
