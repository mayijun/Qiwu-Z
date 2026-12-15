r"""对应型证据的统计原语（框架能力「语义新模态接入证据」，DEV §2.2.141.2 / §2.2.141.6 / v103–v113）。

只断言统计口径的不变量：恒等配对 top1=1、行置换后回到机会水平、零分位随
置换次数稳定、证据打包字段与 `plan_semantic_attach` 的判据一致、拟合读出的零
必须与拟合流程同源。不训练、不涉及真实数据或语义正确性。

对应证据：v103（真实 eval1024 的置换零：均值 .0009、$q_{.95}$ .0020–.0029）、
v104（功效曲线：10% 正确配对在 $n$=128 功效 1.00）、v112（student Z 的对应只在
有监督线性读出下可见：raw .001 vs 去共模岭 .125/.113）、v113（拟合读出 + 行置换零
⇒ `correspondence_null_mismatch`）。
"""

from __future__ import annotations

import pytest
import torch

from model.correspondence import (correspondence_evidence, permutation_null_top1,
                                  retrieval_top1, similarity)
from model.modality_access import plan_semantic_attach, SupportOffer
from model.modality_registry import ModalityRegistry


def _blob(n=256, d=32, seed=0, noise=0.0):
    g = torch.Generator().manual_seed(seed)
    x = torch.randn(n, d, generator=g, dtype=torch.float64)
    y = x + noise * torch.randn(n, d, generator=g, dtype=torch.float64)
    return x, y


def test_identity_pairs_have_perfect_top1():
    x, y = _blob()
    assert retrieval_top1(x, y) == pytest.approx(1.0)
    sim = similarity(x, y)
    assert sim.shape == (256, 256)
    assert torch.allclose(torch.diagonal(sim), torch.ones(256, dtype=torch.float64))


def test_shuffled_pairs_return_to_chance():
    x, _ = _blob()
    g = torch.Generator().manual_seed(1)
    y = x[torch.randperm(x.shape[0], generator=g)]
    t1 = retrieval_top1(x, y)
    assert t1 < 0.05                  # 1/256 ≈ .0039，留出抽样余量
    mean, q = permutation_null_top1(x, y, shuffles=50, alpha=0.05)
    assert mean < 0.02 and q < 0.05


def test_null_quantile_monotone_in_alpha():
    x, y = _blob(noise=0.02)
    _, q95 = permutation_null_top1(x, y, shuffles=80, alpha=0.05)
    _, q50 = permutation_null_top1(x, y, shuffles=80, alpha=0.5)
    assert q50 <= q95
    # 同 seed 可复现
    _, again = permutation_null_top1(x, y, shuffles=80, alpha=0.05)
    assert again == pytest.approx(q95)


def test_evidence_feeds_semantic_attach_gate():
    reg = ModalityRegistry()
    a = reg.add_modality("vision")
    offers = [SupportOffer(a, "paired")]
    x, y = _blob()
    ev = correspondence_evidence(x, y, frame_gap=1.36, shuffles=40)
    assert ev.n_pairs == 256 and ev.top1 == pytest.approx(1.0)
    plan = plan_semantic_attach(reg, name="audio", supports=offers,
                                correspondence=ev)
    assert plan.allowed and plan.calibration == "correspondence"
    # 同一批特征但配对换成随机 ⇒ 证据不足，拒绝
    g = torch.Generator().manual_seed(2)
    bad = correspondence_evidence(x, y[torch.randperm(y.shape[0], generator=g)],
                                  frame_gap=1.36, shuffles=40)
    out = plan_semantic_attach(reg, name="audio", supports=offers,
                               correspondence=bad)
    assert not out.allowed and out.reason == "correspondence_below_null"


def test_evidence_rejects_bad_frame_gap_and_short_pairs():
    x, y = _blob(n=32)
    with pytest.raises(ValueError):
        correspondence_evidence(x, y, frame_gap=float("nan"))
    ev = correspondence_evidence(x, y, frame_gap=1.0, shuffles=20)
    assert ev.n_pairs == 32
    reg = ModalityRegistry()
    a = reg.add_modality("vision")
    out = plan_semantic_attach(reg, name="audio",
                               supports=[SupportOffer(a, "paired")],
                               correspondence=ev)
    assert not out.allowed and out.reason == "correspondence_underpowered"


def test_multi_candidate_correction_is_enforced():
    r"""多候选筛选用 Šidák 水平，且规划器核对证据已折算的候选数（§2.2.141.2 / v105）。"""
    reg = ModalityRegistry()
    a = reg.add_modality("vision")
    offers = [SupportOffer(a, "paired")]
    x, y = _blob()
    ev2 = correspondence_evidence(x, y, frame_gap=1.36, shuffles=40, candidates=2)
    assert ev2.candidates == 2
    assert ev2.alpha == pytest.approx(1.0 - 0.95 ** 0.5, rel=1e-12)
    # 同一份证据：筛 2 个候选放行，筛 4 个候选拒绝（未折算到 4）
    ok = plan_semantic_attach(reg, name="audio", supports=offers,
                              correspondence=ev2, candidates=2)
    assert ok.allowed and ok.correspondence_candidates == 2
    bad = plan_semantic_attach(reg, name="audio", supports=offers,
                               correspondence=ev2, candidates=4)
    assert not bad.allowed and bad.reason == "correspondence_level_mismatch"
    # 单候选证据（alpha=.05）不能拿去筛 2 个候选
    ev1 = correspondence_evidence(x, y, frame_gap=1.36, shuffles=40)
    out = plan_semantic_attach(reg, name="audio", supports=offers,
                               correspondence=ev1, candidates=2)
    assert not out.allowed and out.reason == "correspondence_level_mismatch"
    assert plan_semantic_attach(reg, name="audio", supports=offers,
                                correspondence=ev1).allowed


def test_fitted_readout_requires_shuffled_fit_null():
    r"""用配对拟合的读出必须配"打乱配对后重拟合"的零，否则规划器 fail-closed（§2.2.141.6 / v113）。

    v112 实测：student Z 的 raw/去共模余弦 top1 都是 .001，而有监督线性读出能把 eval
    检索抬到 .125——用行置换零去评这种读出，测到的是映射容量而不是节点对应。
    """
    reg = ModalityRegistry()
    a = reg.add_modality("vision")
    offers = [SupportOffer(a, "paired")]
    x, y = _blob()
    # 固定变换（未用配对拟合）⇒ 行置换零就是对的
    fixed = correspondence_evidence(x, y, frame_gap=1.36, shuffles=40)
    assert fixed.readout_fit_pairs == 0
    assert fixed.null_source == "row_permutation"
    assert plan_semantic_attach(reg, name="audio", supports=offers,
                                correspondence=fixed).allowed
    # 声明"读出用配对拟合过"但零仍来自行置换 ⇒ 拒绝
    fitted = correspondence_evidence(x, y, frame_gap=1.36, shuffles=40,
                                     readout_fit_pairs=4096)
    mismatch = plan_semantic_attach(reg, name="audio", supports=offers,
                                    correspondence=fitted)
    assert not mismatch.allowed and mismatch.reason == "correspondence_null_mismatch"
    # 换成打乱配对重拟合的零 ⇒ 放行
    honest = correspondence_evidence(x, y, frame_gap=1.36, shuffles=40,
                                     readout_fit_pairs=4096,
                                     null_source="shuffled_fit")
    assert plan_semantic_attach(reg, name="audio", supports=offers,
                                correspondence=honest).allowed
    with pytest.raises(ValueError):
        correspondence_evidence(x, y, frame_gap=1.36, shuffles=40,
                                null_source="bootstrap")


def test_fitted_readout_null_mismatch_blocks_promote():
    r"""同一守卫覆盖提升路径：拟合读出 + 行置换零不得用来提升（§2.2.141.6 / v113）。"""
    from model.frame_estimator import estimate_relative_frame
    from model.modality_access import plan_promote
    from model.modality_registry import certify_frame
    from model.reference_calibration import certified_fmax

    reg = ModalityRegistry()
    v = reg.add_modality("vision")
    node = reg.add_modality("audio")
    reg.add_edge(v, node, "paired", "ckpt-A")
    g = torch.Generator().manual_seed(4)
    x = torch.randn(64, 4, generator=g, dtype=torch.float64)
    q, _ = torch.linalg.qr(torch.randn(4, 4, generator=g, dtype=torch.float64))
    est = estimate_relative_frame(x, x @ q + 0.01 * torch.randn(
        64, 4, generator=g, dtype=torch.float64))
    cert = certify_frame({"agree": 5, "disagree": 0},
                         certified_fmax(200, 20, n_refs=5),
                         anchors=(node,), reference_version="ckpt-A",
                         frame_version="f1", evidence=est)
    xc, yc = _blob()
    fitted = correspondence_evidence(xc, yc, frame_gap=1.36, shuffles=40,
                                     readout_fit_pairs=4096)
    out = plan_promote(reg, node_id=node, current_calibration="correspondence",
                       certificate=cert, frame_version="f1",
                       correspondence=fitted, readout_refit_rows=128)
    assert not out.allowed and out.reason == "correspondence_null_mismatch"
    honest = correspondence_evidence(xc, yc, frame_gap=1.36, shuffles=40,
                                     readout_fit_pairs=4096,
                                     null_source="shuffled_fit")
    ok = plan_promote(reg, node_id=node, current_calibration="correspondence",
                      certificate=cert, frame_version="f1",
                      correspondence=honest, readout_refit_rows=128)
    assert ok.allowed
