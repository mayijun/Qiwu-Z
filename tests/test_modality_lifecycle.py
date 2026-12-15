r"""模态生命周期组合契约：接入 → 提升 → 切换 → 退役 → 重签 → 批量预演（框架能力「多模态规范与动态接入」，DEV §2.2.141.4 / §2.2.141.7 / §2.2.141.8）。

只断言**计划之间的交互**：某一步执行后，后续计划必须按注册表实况 fail-closed
（桥接要证书、退役使证书失效、提升后不能再提升、切换要同分量同帧与门禁放行、
局部版本升级使旧证书失效且重签后恢复）。不涉及模型前向、训练或真实数据。

对应证据：v65/v71/v77（帧证据门）、v81（换帧使读出失效）、v103（对应型接入）、
v106/v107（提升与读出路线）、v41/v49（切换门控与判定绑定）、v109（世代绑定）、
v114（节点版本绑定与重签预演）。
"""

from __future__ import annotations

import pytest
import torch

from model.frame_estimator import estimate_relative_frame
from model.modality_access import (CorrespondenceEvidence, SupportOffer,
                                   plan_attach, plan_promote, plan_resign,
                                   plan_retire, plan_semantic_attach,
                                   plan_sequence, plan_switch,
                                   record_switch_outcome)
from model.modality_registry import ModalityRegistry, certify_frame
from model.reference_calibration import certified_fmax
from model.reference_monitor import SwitchDecision


def _estimate(d=4, n=64, seed=3):
    g = torch.Generator().manual_seed(seed)
    x = torch.randn(n, d, generator=g, dtype=torch.float64)
    q, _ = torch.linalg.qr(torch.randn(d, d, generator=g, dtype=torch.float64))
    y = x @ q + 0.01 * torch.randn(n, d, generator=g, dtype=torch.float64)
    return estimate_relative_frame(x, y)


def _cert(anchors, frame="f1", votes=None, epoch="", versions=None):
    return certify_frame(votes or {"agree": 5, "disagree": 0},
                         certified_fmax(200, 20, n_refs=5),
                         anchors=anchors, reference_version="ckpt-A",
                         frame_version=frame, evidence=_estimate(),
                         registry_epoch=epoch, node_versions=versions)


def _corr(top1=0.84):
    return CorrespondenceEvidence(top1=top1, null_q95=0.003, n_pairs=1024,
                                  frame_gap=1.36)


def _gate(allowed=True, reason="ok"):
    return SwitchDecision(allowed=allowed, reason=reason, informative=8,
                          log_ratio=-5.0, candidates=1)


def _chain():
    reg = ModalityRegistry()
    v = reg.add_modality("vision")
    t = reg.add_modality("text")
    reg.add_edge(v, t, "paired", "ckpt-A")
    return reg, v, t


def test_lifecycle_retire_splits_component_and_bridge_needs_certificate():
    """退役拆出的单点失去参考，重新桥接必须出示覆盖两端的证书（§2.2.141.4 / v65）。"""
    reg, v, t = _chain()
    audio = reg.add_modality("audio")
    reg.add_edge(t, audio, "paired", "ckpt-A")
    retire = plan_retire(reg, t, certificates=[_cert((v, t))])
    assert retire.requires_recertification
    assert retire.stale_certificates                 # 锚含 t 的证书失效
    reg.retire(t)
    assert sorted(map(len, reg.components())) == [1, 1]
    joint = [SupportOffer(v, "paired"), SupportOffer(audio, "paired")]
    out = plan_attach(reg, name="joint", supports=joint)
    assert not out.allowed and out.reason == "bridge_uncertified"
    ok = plan_attach(reg, name="joint", supports=joint,
                     certificate=_cert((v, audio)))
    assert ok.allowed and ok.merges and ok.frame_rank_after == 2


def test_lifecycle_semantic_attach_then_promote():
    """语义接入（私有读出）→ 提升（共享帧读出）→ 不能重复提升（v103/v106）。"""
    reg, v, _ = _chain()
    attach = plan_semantic_attach(reg, name="audio",
                                  supports=[SupportOffer(v, "paired")],
                                  correspondence=_corr())
    assert attach.allowed and attach.readout_policy == "private_until_frame"
    node = reg.add_modality("audio")
    reg.add_edge(v, node, "paired", "ckpt-A")
    promote = plan_promote(reg, node_id=node, current_calibration="correspondence",
                           certificate=_cert((node,)), correspondence=_corr(),
                           readout_refit_rows=128)
    assert promote.allowed and promote.to_calibration == "frame"
    assert promote.stale_readouts == (node,)
    again = plan_promote(reg, node_id=node, current_calibration="frame",
                         certificate=_cert((node,)), correspondence=_corr(),
                         readout_refit_rows=128)
    assert not again.allowed and again.reason == "already_framed"
    retired = plan_promote(reg, node_id=node, current_calibration="correspondence",
                           certificate=_cert((node,)), correspondence=_corr(),
                           readout_refit_rows=128)
    assert retired.allowed                    # 状态是调用方快照，未退役时仍可提升
    reg.retire(node)
    after = plan_promote(reg, node_id=node, current_calibration="correspondence",
                         certificate=_cert((node,)), correspondence=_corr(),
                         readout_refit_rows=128)
    assert not after.allowed and after.reason == "retired_node"


def test_lifecycle_switch_requires_same_component_frame_and_gate():
    """热备切换：同分量 + 同帧身份 + 门禁放行；失败判定按 (备用, 帧) 绑定（v41/v49）。"""
    reg, v, t = _chain()
    audio = reg.add_modality("audio")
    reg.add_edge(v, audio, "paired", "ckpt-A")
    active = _cert((v, t))
    standby = _cert((v, audio))
    ok = plan_switch(reg, from_node=t, to_node=audio, certificate=standby,
                     gate=_gate(), active_certificates=[active])
    assert ok.allowed and t in active.anchors
    assert ok.superseded_certificates == ("ckpt-A",)
    denied = plan_switch(reg, from_node=t, to_node=audio, certificate=standby,
                         gate=_gate(False, "joint_failure_evidence"),
                         active_certificates=[active])
    assert not denied.allowed and denied.reason == "gate_joint_failure_evidence"
    assert record_switch_outcome(reg, denied) == "coupled"
    replay = plan_switch(reg, from_node=t, to_node=audio, certificate=standby,
                         gate=_gate(), active_certificates=[active])
    assert not replay.allowed and replay.reason == "gate_coupled_persisted"
    mismatch = plan_switch(reg, from_node=t, to_node=audio,
                           certificate=_cert((v, audio), frame="f2"),
                           gate=_gate(), active_certificates=[active])
    assert not mismatch.allowed and mismatch.reason == "frame_version_mismatch"
    ghost = plan_switch(reg, from_node=t, to_node=audio,
                        certificate=_cert(("ghost#0",), frame="f1"),
                        gate=_gate(), active_certificates=[active])
    assert not ghost.allowed and ghost.reason == "certificate_anchors_mismatch"


def test_lifecycle_rebuild_epoch_blocks_stale_certificates():
    """换 ckpt 重建注册表后，同 id + 同帧身份的旧证书必须被世代绑定拒绝（§2.2.141.4 / v109）。"""
    reg = ModalityRegistry(epoch="gen-1")
    v = reg.add_modality("vision")
    t = reg.add_modality("text")
    reg.add_edge(v, t, "paired", "ckpt-A")
    stale = _cert((v, t), epoch="gen-1")
    rebuilt = ModalityRegistry(epoch="gen-2")
    rv = rebuilt.add_modality("vision")
    rt = rebuilt.add_modality("text")
    rebuilt.add_edge(rv, rt, "paired", "ckpt-A")
    rc = rebuilt.add_modality("touch")
    rd = rebuilt.add_modality("audio")
    rebuilt.add_edge(rc, rd, "paired", "ckpt-A")
    offers = [SupportOffer(rv, "paired"), SupportOffer(rc, "sync")]
    out = plan_attach(rebuilt, name="joint", supports=offers, certificate=stale)
    assert not out.allowed and out.reason == "certificate_registry_mismatch"
    fresh = _cert((rv, rc), epoch="gen-2")
    assert plan_attach(rebuilt, name="joint", supports=offers,
                       certificate=fresh).allowed


def test_certificate_node_versions_block_stale_evidence():
    """局部版本升级（epoch 不变）必须使旧证书失效：提升与桥接都拒绝（§2.2.141.7 / v114）。"""
    reg = ModalityRegistry(epoch="gen-1")
    node = reg.add_modality("audio", version="1")
    reg.add_modality("vision", version="1")
    reg.add_edge("vision#0", node, "paired", "ckpt-A")
    cert = _cert((node,), epoch="gen-1", versions={node: "1"})
    assert cert.node_versions == ((node, "1"),)
    ok = plan_promote(reg, node_id=node, current_calibration="correspondence",
                      certificate=cert, frame_version="f1",
                      correspondence=_corr(), readout_refit_rows=128)
    assert ok.allowed
    # 同一 epoch 下把 audio 升到 version 2：id/帧身份/世代都没变，但证据已失效
    reg2 = ModalityRegistry(epoch="gen-1")
    a2 = reg2.add_modality("audio", version="2")
    reg2.add_modality("vision", version="1")
    reg2.add_edge("vision#0", a2, "paired", "ckpt-A")
    stale = plan_promote(reg2, node_id=a2, current_calibration="correspondence",
                         certificate=cert, frame_version="f1",
                         correspondence=_corr(), readout_refit_rows=128)
    assert not stale.allowed and stale.reason == "certificate_node_version_mismatch"


def test_certificate_node_versions_block_bridge_and_resign_restores():
    """桥接同样受版本绑定约束；`plan_resign` 列出 stale 锚并给出新证书应绑的版本（§2.2.141.7 / v114）。"""
    reg = ModalityRegistry(epoch="gen-1")
    v = reg.add_modality("vision", version="1")
    a = reg.add_modality("audio", version="1")
    reg.add_modality("text", version="1")
    reg.add_edge(v, "text#0", "paired", "ckpt-A")
    cert = _cert((v, a), epoch="gen-1", versions={v: "1", a: "1"})
    offers = [SupportOffer(v, "paired"), SupportOffer(a, "paired")]
    ok = plan_attach(reg, name="joint", supports=offers, certificate=cert)
    assert ok.allowed and ok.merges and ok.frame_rank_after == 3
    resign = plan_resign(reg, cert)
    assert not resign.needed and resign.reason == "up_to_date"
    # 只把 audio 升到 version 2
    reg2 = ModalityRegistry(epoch="gen-1")
    rv = reg2.add_modality("vision", version="1")
    ra = reg2.add_modality("audio", version="2")
    reg2.add_modality("text", version="1")
    reg2.add_edge(rv, "text#0", "paired", "ckpt-A")
    stale = plan_attach(reg2, name="joint", supports=offers, certificate=cert)
    assert not stale.allowed and stale.reason == "certificate_node_version_mismatch"
    plan = plan_resign(reg2, cert)
    assert plan.needed and plan.reason == "node_version_changed"
    assert plan.stale_nodes == (ra,) and plan.unchanged_nodes == (rv,)
    assert plan.must_reframe and dict(plan.bind_versions)[ra] == "2"
    # 按计划重签（新证据 + 新版本）后放行；证书只能给锚内节点绑版本
    renewed = _cert((rv, ra), epoch="gen-1", versions=dict(plan.bind_versions))
    assert plan_attach(reg2, name="joint", supports=offers,
                       certificate=renewed).allowed
    with pytest.raises(ValueError):
        _cert((rv,), versions={rv: "1", ra: "2"})


def test_unbound_certificate_still_accepted_but_resign_flags_it():
    """旧证书没有版本绑定：计划保持旧行为，但重签预演必须报 `certificate_unbound`（§2.2.141.7 / v114）。"""
    reg, v, t = _chain()
    legacy = _cert((v, t))
    assert legacy.node_versions == ()
    assert plan_resign(reg, legacy).reason == "certificate_unbound"
    assert plan_attach(reg, name="audio", supports=[SupportOffer(v, "paired")],
                       certificate=legacy).allowed


def test_sequence_preview_catches_order_dependence():
    """各自合法的计划连在一起可能非法：先退役再接入必须被序列预演拦下（§2.2.141.8 / v117）。"""
    reg = ModalityRegistry(epoch="gen-1")
    v = reg.add_modality("vision")
    t = reg.add_modality("text")
    a = reg.add_modality("audio")
    reg.add_edge(v, t, "paired", "ckpt-A")
    offers = [SupportOffer(v, "paired"), SupportOffer(a, "paired")]
    attach = plan_attach(reg, name="joint", supports=offers,
                         certificate=_cert((v, a)))
    retire = plan_retire(reg, a)
    assert attach.allowed and retire.allowed
    ok = plan_sequence(reg, [attach, retire])
    assert ok.allowed and ok.applied == 2
    assert len(ok.components_before) == 2 and len(ok.components_after) == 1
    # 顺序反过来：支持边指向已退役节点 ⇒ 第二个计划在模拟表上应用失败
    bad = plan_sequence(reg, [retire, attach])
    assert not bad.allowed and bad.reason == "conflict"
    assert bad.failed_index == 1 and bad.applied == 1


def test_sequence_preview_catches_duplicate_attach():
    """两个各自合法的接入计划针对同一 id：第二个在应用时才炸，预演必须提前报告（§2.2.141.8 / v117）。"""
    reg = ModalityRegistry()
    v = reg.add_modality("vision")
    one = plan_attach(reg, name="audio", supports=[SupportOffer(v, "paired")])
    two = plan_attach(reg, name="audio", supports=[SupportOffer(v, "paired")])
    assert one.allowed and two.allowed
    out = plan_sequence(reg, [one, two])
    assert not out.allowed and out.reason == "conflict" and out.failed_index == 1


def test_sequence_preview_rejects_denied_and_unsupported_steps():
    """被拒的计划直接报 `step_rejected`；没有注册表写回的计划（提升/切换）fail-closed（§2.2.141.8 / v117）。"""
    reg = ModalityRegistry()
    v = reg.add_modality("vision")
    reg.add_modality("text")
    reg.add_modality("audio")
    denied = plan_attach(reg, name="joint",
                         supports=[SupportOffer(v, "paired"),
                                   SupportOffer("audio#0", "paired")])
    assert not denied.allowed
    out = plan_sequence(reg, [denied])
    assert out.reason == "step_rejected" and out.failed_reason == "bridge_uncertified"
    node = reg.add_modality("touch")
    reg.add_edge(v, node, "paired", "ckpt-A")
    promote = plan_promote(reg, node_id=node,
                           current_calibration="correspondence",
                           certificate=_cert((node,)), correspondence=_corr(),
                           readout_refit_rows=128)
    assert promote.allowed
    out2 = plan_sequence(reg, [promote])
    assert out2.reason == "unsupported_step"
    assert plan_sequence(reg, []).reason == "empty"
