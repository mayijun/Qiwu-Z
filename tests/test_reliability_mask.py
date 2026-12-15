r"""G3 组级可靠性掩码决策（框架能力「故障隔离与动态输入输出」，DEV §2.2.124.4）。

只断言**决策不变量**：κ 阈值与"掩码期望误差 < 不掩"等价、κ 的三条单调性、
端点支配、$[L][G]$ 列恒定与整组 × 全 head 展开、未标定 / 缺失 / 非法单元
fail-closed。不涉及模型前向、训练或任何具体误差曲线。

对应证据：v26（全 head）、v37（GQA 组粒度）、v42（每层都掩）、v43（κ 规则
与端点支配）、v44（逐组异构）、v45（多故障可分解）；Lean `MaskCost`。
"""

from __future__ import annotations

import math

import pytest

from model.reliability_mask import (
    MaskUnit,
    decide_mask,
    expected_error,
    mask_threshold,
    to_attention_mask,
)


PI = 0.2
P_FP = 0.05
P_FN = 0.1


def test_threshold_matches_error_comparison():
    # κ 规则必须与"掩码期望误差严格更小"等价（v43 的两行模型）
    kappa = mask_threshold(PI, P_FP, P_FN)
    for leak in (0.0, 0.5, 1.0, 5.0, 50.0):
        for cost in (0.25, 1.0, 4.0):
            plan = decide_mask([MaskUnit(0, leak, cost)], layers=1, groups=1,
                               pi=PI, p_fp=P_FP, p_fn=P_FN)
            err_mask = expected_error(leak=leak, cost=cost, pi=PI, p_fp=P_FP,
                                      p_fn=P_FN, masked_units=1, units=1)
            err_none = expected_error(leak=leak, cost=cost, pi=PI, p_fp=P_FP,
                                      p_fn=P_FN, masked_units=0, units=1)
            assert plan.mask[0][0] == (err_mask < err_none)
            assert plan.mask[0][0] == (leak > kappa * cost)


def test_threshold_monotone_in_prevalence_and_detector():
    # 故障更常见更容易掩；误报 / 漏检越高越难掩（Lean 三条单调性）
    base = mask_threshold(0.1, P_FP, P_FN)
    assert mask_threshold(0.5, P_FP, P_FN) < base
    assert mask_threshold(0.1, 0.2, P_FN) > base
    assert mask_threshold(0.1, P_FP, 0.3) > base


def test_invalid_config_rejected():
    for pi, p_fp, p_fn in ((0.0, 0.05, 0.1), (1.2, 0.05, 0.1),
                           (0.2, 1.0, 0.1), (0.2, 0.05, 1.0),
                           (0.2, -0.1, 0.1)):
        with pytest.raises(ValueError):
            mask_threshold(pi, p_fp, p_fn)


def test_per_group_decisions_are_independent_and_columns_constant():
    # v44：leak/cost 比值逐组差 10–30 倍 ⇒ 只掩超阈值的组
    units = [MaskUnit(0, leak=40.0, cost=1.0),
             MaskUnit(1, leak=2.0, cost=2.0),
             MaskUnit(2, leak=1.0, cost=1.0)]
    plan = decide_mask(units, layers=3, groups=3, pi=PI, p_fp=P_FP, p_fn=P_FN)
    assert plan.masked_groups() == (0,)
    assert all(row[0] and not row[1] and not row[2] for row in plan.mask)
    assert all(len(set(col)) == 1 for col in zip(*plan.mask))   # 每列恒定
    assert plan.ok is True
    assert plan.threshold == mask_threshold(PI, P_FP, P_FN)


def test_endpoint_dominance_for_partial_masking():
    # 部分掩码被端点支配：E(k) ≥ min(E(0), E(G))，v43 / Lean endpoint_dominance
    groups = 6
    leak, cost = 12.0, 1.0
    errs = [expected_error(leak=leak, cost=cost, pi=PI, p_fp=P_FP,
                           p_fn=P_FN, masked_units=k, units=groups)
            for k in range(groups + 1)]
    assert min(errs) == min(errs[0], errs[-1])
    for k, e in enumerate(errs):
        assert e >= min(errs[0], errs[-1]) - 1e-12


def test_uncalibrated_unit_fails_closed():
    plan = decide_mask([MaskUnit(0, leak=1e-6, cost=1.0, calibrated=False)],
                       layers=2, groups=1, pi=PI, p_fp=P_FP, p_fn=P_FN)
    assert plan.mask == ((True,), (True,))
    assert plan.ok is False
    assert plan.reasons == ("uncalibrated_unit:0",)
    assert plan.decisions[0].reason == "uncalibrated_unit_masked"

    # 显式豁免（有意的后门）后按阈值判：leak 很小 ⇒ 不掩
    plan = decide_mask([MaskUnit(0, leak=1e-6, cost=1.0, calibrated=False)],
                       layers=1, groups=1, pi=PI, p_fp=P_FP, p_fn=P_FN,
                       require_calibrated=False)
    assert plan.mask == ((False,),)
    assert plan.ok is True


def test_missing_and_invalid_units_fail_closed():
    plan = decide_mask([MaskUnit(0, leak=50.0, cost=1.0)], layers=1, groups=2,
                       pi=PI, p_fp=P_FP, p_fn=P_FN)
    assert plan.mask == ((True, True),)
    assert "missing_unit:1" in plan.reasons
    assert plan.ok is False
    assert plan.decisions[0].masked is True                 # 组 0 仍按 κ 判

    bad = decide_mask([MaskUnit(0, leak=float("nan"), cost=1.0),
                       MaskUnit(1, leak=-1.0, cost=1.0)], layers=1, groups=2,
                      pi=PI, p_fp=P_FP, p_fn=P_FN)
    assert bad.mask == ((True, True),)
    assert bad.reasons == ("invalid_unit:0", "invalid_unit:1")


def test_duplicate_and_out_of_range_units_rejected():
    with pytest.raises(ValueError):
        decide_mask([MaskUnit(0, 1.0, 1.0), MaskUnit(0, 2.0, 1.0)],
                    layers=1, groups=2, pi=PI, p_fp=P_FP, p_fn=P_FN)
    with pytest.raises(ValueError):
        decide_mask([MaskUnit(2, 1.0, 1.0)], layers=1, groups=2,
                    pi=PI, p_fp=P_FP, p_fn=P_FN)
    with pytest.raises(ValueError):
        decide_mask([], layers=0, groups=1, pi=PI, p_fp=P_FP, p_fn=P_FN)


def test_attention_mask_expands_whole_group_and_rejects_split_layers():
    mask = ((True, False), (True, False), (True, False))
    heads = to_attention_mask(mask, heads_per_group=2)
    assert heads == ((True, True, False, False),) * 3

    with pytest.raises(ValueError):
        to_attention_mask(((True, False), (False, False)), heads_per_group=2)
    with pytest.raises(ValueError):
        to_attention_mask((), heads_per_group=2)


def test_expected_error_rejects_out_of_range_counts():
    with pytest.raises(ValueError):
        expected_error(leak=1.0, cost=1.0, pi=PI, p_fp=P_FP, p_fn=P_FN,
                       masked_units=3, units=2)
    assert expected_error(leak=1.0, cost=1.0, pi=PI, p_fp=P_FP, p_fn=P_FN,
                          masked_units=0, units=0) == 0.0
    assert math.isfinite(expected_error(leak=1.0, cost=1.0, pi=PI, p_fp=P_FP,
                                        p_fn=P_FN, masked_units=2, units=2))
