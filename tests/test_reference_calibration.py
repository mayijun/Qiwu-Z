"""参考故障率的 Beta-二项校准与 `f_max` 守卫不变量（框架能力「参考认证与 fail-closed」，DEV §2.2.124.2）。

只断言校准函数的单调性、边界与计数守卫，不涉及模型前向或训练。
"""

from __future__ import annotations

import pytest

from model.reference_calibration import (
    beta_binomial_upper_count,
    cantelli_upper_count,
    certified_fmax,
    correlation_budget,
    design_effect,
    effective_refs,
    hoeffding_upper,
    profile_interval,
    profile_upper,
    quantile_fmax,
    quantile_fmax_from_counts,
    recertify_from_fresh,
    Recertification,
    decide_recovery,
    rho_upper_bound,
)


def test_hoeffding_monotone_and_clamped():
    assert hoeffding_upper(0.2, 10) > hoeffding_upper(0.2, 100)
    assert hoeffding_upper(0.2, 100, alpha=0.01) > hoeffding_upper(0.2, 100, alpha=0.05)
    assert hoeffding_upper(0.99, 10) == 1.0
    assert hoeffding_upper(0.2, 0) == 1.0


def test_no_calibration_is_fail_closed():
    out = certified_fmax(0, 0, n_refs=5)
    assert out.p_hi == 1.0 and out.f_max == 5 and not out.certifiable


def test_beta_binomial_monotone_in_data():
    # 同样 10% 故障率：样本越多，f_max 不增
    few = beta_binomial_upper_count(5, 5, 50, 0.05)
    many = beta_binomial_upper_count(5, 20, 200, 0.05)
    assert many <= few
    assert beta_binomial_upper_count(5, 0, 400, 0.05) <= 2


def test_certification_frontier():
    # p=0.1、n=200、R=5：可认证
    ok = certified_fmax(200, 20, n_refs=5)
    assert ok.f_max == 2 and ok.certifiable
    # p=0.2、R=5：95% 下不可认证
    bad = certified_fmax(200, 40, n_refs=5)
    assert bad.f_max == 3 and not bad.certifiable
    # 同一 p 下 R=9 可认证
    wide = certified_fmax(200, 40, n_refs=9)
    assert wide.f_max == 4 and wide.certifiable
    # 小校准集不可认证
    small = certified_fmax(10, 2, n_refs=5)
    assert small.f_max == 3 and not small.certifiable
    # α 随结果一起返回，供证书审计
    assert certified_fmax(200, 20, n_refs=5, alpha=0.01).alpha == 0.01


def test_rho_shrinks_effective_refs():
    assert design_effect(5, 0.0) == 1.0
    assert effective_refs(5, 0.0) == 5.0
    assert effective_refs(5, 1.0) == 1.0
    assert effective_refs(15, 0.5) == pytest.approx(15 / 8)
    # ρ=1 时 cantelli 给出 f_max=R ⇒ 任何多数都不可认证
    assert not certified_fmax(200, 20, n_refs=5, rho=1.0,
                              dependence="cantelli").certifiable


def test_rho_never_enters_iid_mode():
    # iid 模式只允许 rho=0：有相关性必须显式改口径，不能沿用独立分位
    with pytest.raises(ValueError):
        certified_fmax(200, 20, n_refs=15, rho=0.05)
    with pytest.raises(ValueError):
        certified_fmax(200, 20, n_refs=15, rho=0.05, dependence="iid")
    # 两种口径的守卫都是原始计数 R > 2·f_max
    for dep in ("iid", "cantelli"):
        out = certified_fmax(200, 20, n_refs=15, dependence=dep)
        assert out.certifiable == (15 > 2 * out.f_max)


def test_label_error_inflates_and_can_break_certification():
    base = certified_fmax(800, 80, n_refs=5)          # p=0.1, f_max=2
    assert base.certifiable
    noisy = certified_fmax(800, 80, n_refs=5, label_error=0.05)
    assert noisy.p_hat == pytest.approx(0.15)
    assert noisy.f_max >= base.f_max
    # 单调：标签错误率越大，f_max 不降
    seq = [certified_fmax(800, 80, n_refs=5, label_error=e).f_max
           for e in (0.0, 0.02, 0.05, 0.1)]
    assert seq == sorted(seq)
    with pytest.raises(ValueError):
        certified_fmax(10, 1, n_refs=5, label_error=1.0)


def test_cantelli_bound_is_distribution_free_and_clamped():
    # p=0 时没有故障；p=1 时全部故障；ρ=1 的半故障率无信息 ⇒ 上界饱和到 R
    assert cantelli_upper_count(10, 0.0) == 0
    assert cantelli_upper_count(10, 1.0) == 10
    assert cantelli_upper_count(9, 0.5, rho=1.0) == 9
    # 单调：ρ 越大、α 越小，上界不减
    by_rho = [cantelli_upper_count(20, 0.2, rho=r)
              for r in (0.0, 0.05, 0.2, 0.5, 1.0)]
    assert by_rho == sorted(by_rho)
    by_alpha = [cantelli_upper_count(20, 0.2, rho=0.2, alpha=a)
                for a in (0.2, 0.1, 0.05, 0.01)]
    assert by_alpha == sorted(by_alpha)
    with pytest.raises(ValueError):
        cantelli_upper_count(5, 0.2, rho=1.5)
    with pytest.raises(ValueError):
        cantelli_upper_count(5, 1.2)


def test_correlation_budget_is_r_independent_threshold():
    # p_hi ≥ 1/2 时任何参考数量都无法认证
    assert correlation_budget(0.5) == 0.0
    assert correlation_budget(0.9) == 0.0
    # 故障率越高，可容忍的相关性越小
    assert correlation_budget(0.05) > correlation_budget(0.2) > 0.0
    assert 0.0 < correlation_budget(0.1) < 1.0


def test_cantelli_mode_uses_raw_counts_and_never_looser_than_iid():
    iid = certified_fmax(800, 80, n_refs=15)
    cant = certified_fmax(800, 80, n_refs=15, rho=0.05, dependence="cantelli")
    assert cant.f_max >= iid.f_max
    assert cant.dependence == "cantelli"
    # 相关性超过预算 ⇒ 拒绝认证；小故障率 + 大校准集则可认证
    assert not certified_fmax(800, 80, n_refs=15, rho=0.3,
                              dependence="cantelli").certifiable
    ok = certified_fmax(16000, 160, n_refs=15, dependence="cantelli")
    assert ok.certifiable and 2 * ok.f_max < ok.n_refs
    with pytest.raises(ValueError):
        certified_fmax(100, 10, n_refs=5, dependence="unknown")


def test_label_error_composes_with_cantelli_mode():
    seq = [certified_fmax(4000, 200, n_refs=21, rho=0.05, label_error=e,
                          dependence="cantelli").f_max
           for e in (0.0, 0.02, 0.05, 0.1)]
    assert seq == sorted(seq)


def test_quantile_fmax_takes_empirical_count_quantile():
    rows = [[1, 0, 1, 0, 0] for _ in range(800)]        # 每个配置 2/5 故障
    out = quantile_fmax(rows, alpha=0.1, delta=0.1)
    assert out.dependence == "quantile" and out.f_max == 2
    assert out.n_cal == 800 and out.n_refs == 5
    # α 越小 f_max 不减；α+δ≥1 拒绝
    seq = [quantile_fmax(rows, alpha=a, delta=0.1).f_max
           for a in (0.2, 0.1, 0.05)]
    assert seq == sorted(seq)
    with pytest.raises(ValueError):
        quantile_fmax(rows, alpha=0.6, delta=0.5)
    with pytest.raises(ValueError):
        quantile_fmax([], alpha=0.1, delta=0.1)


def test_quantile_fmax_fail_closed_when_n_too_small():
    # n=50、alpha=0.05、delta=0.01 ⇒ eps=0.09>alpha，目标分位 >1 ⇒ f_max=R
    rows = [[1, 1, 1] for _ in range(50)]
    out = quantile_fmax(rows, alpha=0.05, delta=0.01)
    assert out.f_max == 3 and not out.certifiable
    # n 足够时同一分布给出非平凡界（ln(1/δ)/(2α²) ≈ 921）
    big = [[1, 1, 1] for _ in range(1000)]
    assert quantile_fmax(big, alpha=0.05, delta=0.01).f_max == 3


def test_rho_upper_bound_is_only_a_diagnostic():
    # 同生同灭：真 ρ=1 ⇒ 上界饱和；全 0 掩码无信息；R=1 没有对
    all_same = [[1] * 6 if k % 2 else [0] * 6 for k in range(2000)]
    assert rho_upper_bound(all_same, 0.05) == 1.0
    assert rho_upper_bound([[0, 0, 0]] * 100, 0.05) == 1.0
    assert rho_upper_bound([[0], [1]] * 50, 0.05) == 0.0
    with pytest.raises(ValueError):
        rho_upper_bound([[0, 1], [1]], 0.05)
    # 小 p 时逐对乘积界极松：独立数据也可能返回 1（因此不能用于认证）
    assert rho_upper_bound([[0] * 49 + [1] for _ in range(2000)], 0.05) == 1.0


def test_profile_upper_scales_with_configurations_not_labels():
    rows = [[1, 1, 0, 0] for _ in range(400)]
    p_hat, p_hi = profile_upper(rows, 0.05)
    assert p_hat == pytest.approx(0.5)
    p_hat2, p_lo, p_hi2 = profile_interval(rows, 0.05)
    assert p_hat2 == p_hat and p_lo <= p_hat <= p_hi2
    # 同一比例下配置越多区间越窄
    more = [[1, 1, 0, 0] for _ in range(1600)]
    assert profile_upper(more, 0.05)[1] < p_hi


def test_quantile_fmax_from_counts_matches_masks():
    rows = [[1, 1, 0, 0, 0]] * 300 + [[0, 0, 0, 0, 0]] * 200
    from_masks = quantile_fmax(rows, alpha=0.1, delta=0.1)
    from_counts = quantile_fmax_from_counts([sum(r) for r in rows], 5,
                                            alpha=0.1, delta=0.1)
    assert from_masks.f_max == from_counts.f_max == 2
    assert from_masks.certifiable == from_counts.certifiable
    with pytest.raises(ValueError):
        quantile_fmax_from_counts([], 5)
    with pytest.raises(ValueError):
        quantile_fmax_from_counts([6], 5)


def test_recertify_reopens_only_on_stable_stream():
    # 稳态新分布（0/1 各半）：校准 + 留出验证都通过
    stable = [0, 1] * 2000
    out = recertify_from_fresh(stable, 5, alpha=0.1, delta=0.1)
    assert out.reopened and out.certifiable and out.n_cal + out.n_val == 4000
    # 前半稳定、后半突发：留出验证必须拒绝重开
    burst = [0, 1] * 1000 + [5] * 2000
    out = recertify_from_fresh(burst, 5, alpha=0.1, delta=0.1)
    assert not out.reopened and out.val_p_value <= 0.1
    # 校准给出 f_max >= R/2 时即使验证通过也不能重开
    heavy = [4] * 4000
    out = recertify_from_fresh(heavy, 5, alpha=0.2, delta=0.2)
    assert not out.reopened and not out.certifiable
    with pytest.raises(ValueError):
        recertify_from_fresh([1], 5)
    with pytest.raises(ValueError):
        recertify_from_fresh([1, 2], 5, val_fraction=1.0)


def test_recovery_decision_three_way():
    ok = Recertification(f_max=3, certifiable=True, reopened=True,
                         val_p_value=0.9, val_exceedances=1,
                         n_cal=2000, n_val=2000)
    assert decide_recovery(ok, 50).action == "reopen"
    # 新分布下 2f >= R：数量规则已无法认证，继续收集也不会变
    bad = Recertification(f_max=30, certifiable=False, reopened=False,
                          val_p_value=0.9, val_exceedances=1,
                          n_cal=2000, n_val=2000)
    out = decide_recovery(bad, 50)
    assert out.action == "retire" and out.reason == "not_certifiable_at_new_rate"
    # 可认证但留出验证失败：继续收集
    retry = Recertification(f_max=5, certifiable=True, reopened=False,
                            val_p_value=0.0, val_exceedances=900,
                            n_cal=2000, n_val=2000)
    assert decide_recovery(retry, 50).action == "keep_collecting"
    with pytest.raises(ValueError):
        decide_recovery(ok, 0)


def test_recovery_decision_three_way():
    ok = Recertification(f_max=3, certifiable=True, reopened=True,
                         val_p_value=0.9, val_exceedances=1,
                         n_cal=2000, n_val=2000)
    assert decide_recovery(ok, 50).action == "reopen"
    # 新分布下 2f >= R：数量规则已无法认证，继续收集也不会变
    bad = Recertification(f_max=30, certifiable=False, reopened=False,
                          val_p_value=0.9, val_exceedances=1,
                          n_cal=2000, n_val=2000)
    out = decide_recovery(bad, 50)
    assert out.action == "retire" and out.reason == "not_certifiable_at_new_rate"
    # 可认证但留出验证失败：继续收集
    retry = Recertification(f_max=5, certifiable=True, reopened=False,
                            val_p_value=0.0, val_exceedances=900,
                            n_cal=2000, n_val=2000)
    assert decide_recovery(retry, 50).action == "keep_collecting"
    with pytest.raises(ValueError):
        decide_recovery(ok, 0)


def test_invalid_arguments_rejected():
    with pytest.raises(ValueError):
        hoeffding_upper(0.2, 10, alpha=0.0)
    with pytest.raises(ValueError):
        hoeffding_upper(-0.1, 10)
    with pytest.raises(ValueError):
        certified_fmax(10, 11, n_refs=5)
    with pytest.raises(ValueError):
        certified_fmax(10, 1, n_refs=0)
    with pytest.raises(ValueError):
        effective_refs(5, 1.5)
    with pytest.raises(ValueError):
        effective_refs(5, 1.5)
