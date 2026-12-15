r"""相对帧估计的 Procrustes 解与可辨识性诊断（框架能力「多模态定帧」，DEV §2.2.141）。

只断言代数与数值不变量：满秩时精确恢复、秩亏时残差不变而 ``ok=False``、
噪声升高使残差超限；不涉及训练、真实数据或副语言语义。

对应证据：v3/v19（部分重合只在共享子空间定帧）、v55（残差对正交漂移不变）、
Lean ``FrameNonIdentifiability.coset_solution`` / ``unique_of_orthonormal_rows``、
v65（残差-only 验证在 r<d 时 100% 误放）。
"""

from __future__ import annotations

import math

import pytest
import torch

from model.frame_estimator import (FrameEstimate, estimate_relative_frame,
                                   required_rows, rotation_error_bound)


def _orth(d, seed):
    g = torch.Generator().manual_seed(seed)
    q, _ = torch.linalg.qr(torch.randn(d, d, generator=g, dtype=torch.float64))
    return q


def test_exact_full_rank_recovery():
    g = torch.Generator().manual_seed(0)
    d, n = 4, 64
    x = torch.randn(n, d, generator=g, dtype=torch.float64)
    r = _orth(d, 1)
    est = estimate_relative_frame(x, x @ r)
    assert est.ok and est.rank_shared == d and est.dim == d
    assert est.residual_rel < 1e-10
    assert torch.allclose(est.rotation, r, atol=1e-8)


def test_rank_deficient_is_flagged_despite_zero_residual():
    g = torch.Generator().manual_seed(0)
    d, n = 4, 64
    x = torch.randn(n, d, generator=g, dtype=torch.float64)
    x[:, 2:] = 0.0                                  # 行空间只有 2 维
    r = _orth(d, 1)
    y = x @ r
    est = estimate_relative_frame(x, y)
    assert est.rank_shared == 2
    assert est.residual_rel < 1e-10                # 残差照样是 0
    assert not est.ok and "rank_deficient" in est.reasons
    # 另一个"差一个补集旋转"的解给出逐位相同的 y（Lean coset_solution）
    theta = 0.7
    c, s = math.cos(theta), math.sin(theta)
    q2 = torch.eye(d, dtype=torch.float64)
    q2[2:, 2:] = torch.tensor([[c, -s], [s, c]], dtype=torch.float64)
    assert torch.allclose(x @ (q2 @ r), y, atol=1e-12)
    # 估出来的 R̂ 与真实 R 在补集上不同，但残差一致
    alt = estimate_relative_frame(x, x @ (q2 @ r))
    assert alt.residual_rel == pytest.approx(est.residual_rel, abs=1e-12)


def test_residual_tolerance_and_opt_out():
    g = torch.Generator().manual_seed(0)
    d, n = 4, 256
    x = torch.randn(n, d, generator=g, dtype=torch.float64)
    r = _orth(d, 2)
    clean = estimate_relative_frame(x, x @ r)
    assert clean.ok
    noisy = x @ r + 0.05 * torch.randn(n, d, generator=g, dtype=torch.float64)
    big = estimate_relative_frame(x, noisy, residual_tol=1e-3)
    assert not big.ok and "residual_too_large" in big.reasons
    loose = estimate_relative_frame(x, noisy, residual_tol=0.2)
    assert loose.ok
    # 秩亏时默认 fail-closed，显式 opt-out 才放行
    xd = x.clone()
    xd[:, -1] = 0.0
    assert not estimate_relative_frame(xd, xd @ r).ok
    assert estimate_relative_frame(xd, xd @ r, require_full_rank=False).ok


def test_input_validation():
    x = torch.zeros(8, 3, dtype=torch.float64)
    with pytest.raises(ValueError):
        estimate_relative_frame(x[None], x[None])
    with pytest.raises(ValueError):
        estimate_relative_frame(x, torch.zeros(9, 3, dtype=torch.float64))
    bad = x.clone()
    bad[0, 0] = float("nan")
    with pytest.raises(ValueError):
        estimate_relative_frame(bad, x)
    with pytest.raises(ValueError):
        estimate_relative_frame(torch.zeros(0, 3), torch.zeros(0, 3))


def test_bad_direction_gate_matches_v70():
    g = torch.Generator().manual_seed(0)
    d, n, kappa = 8, 512, 100.0
    z = torch.randn(n, d, generator=g, dtype=torch.float64)
    r = _orth(d, 1)
    # 单方向病态：v70 显示正交约束能补齐 ⇒ 允许（bad_dirs=1）
    lam = torch.ones(d, dtype=torch.float64)
    lam[-1] = 1.0 / kappa
    x1 = z @ torch.diag(lam)
    e1 = estimate_relative_frame(x1, x1 @ r)
    assert e1.bad_dirs == 1 and e1.ok
    # 两个方向病态：误差按 κ^0.58 放大 ⇒ fail-closed
    lam2 = lam.clone()
    lam2[-2] = 1.0 / kappa
    x2 = z @ torch.diag(lam2)
    e2 = estimate_relative_frame(x2, x2 @ r)
    assert e2.bad_dirs == 2 and not e2.ok
    assert "too_many_ill_conditioned" in e2.reasons
    assert estimate_relative_frame(x2, x2 @ r, max_bad_dirs=2).ok


def test_required_rows_inverts_error_budget():
    # v84：n ≥ (c·σ·d/ε)² 是误差预算的闭式反解（Lean err_scale_le_iff）
    g = torch.Generator().manual_seed(3)
    d, n = 4, 128
    x = torch.randn(n, d, generator=g, dtype=torch.float64)
    y = x + 0.01 * torch.randn(n, d, generator=g, dtype=torch.float64)
    est = estimate_relative_frame(x, y)
    assert est.ok and est.residual_rel > 0
    for max_error in (0.05, 0.02, 0.01):
        need = required_rows(est, max_error=max_error)
        k = est.cond
        scale = 0.64 * k * est.residual_rel * d / math.sqrt(need)
        assert scale <= max_error
        if need > 1:
            looser = 0.64 * k * est.residual_rel * d / math.sqrt(need - 1)
            assert looser > max_error
        assert required_rows(est, max_error=max_error * 2) <= need


def test_required_rows_validates_and_handles_zero_residual():
    # 数值零残差（无噪声）只需 1 对；非法预算直接报错
    zero = FrameEstimate(rotation=torch.eye(4, dtype=torch.float64),
                         rank_shared=4, dim=4, residual_rel=0.0, ok=True)
    assert required_rows(zero) == 1
    with pytest.raises(ValueError):
        required_rows(zero, max_error=0.0)
    with pytest.raises(ValueError):
        required_rows(zero, max_error=1.0)
    with pytest.raises(ValueError):
        required_rows(zero, c=0.0)


def test_cond_enters_sample_budget():
    # v85：条件数按线性上界进入预算 ⇒ 同样的残差，各向异性需要更多配对
    g = torch.Generator().manual_seed(5)
    d, n = 4, 256
    x = torch.randn(n, d, generator=g, dtype=torch.float64)
    y = x + 0.01 * torch.randn(n, d, generator=g, dtype=torch.float64)
    iso = estimate_relative_frame(x, y)
    assert iso.ok and abs(iso.cond - 1.0) < 0.5
    need_iso = required_rows(iso, max_error=0.01, kappa=1.0)

    scale = torch.ones(d, dtype=torch.float64)
    scale[-1] = 0.1
    aniso = estimate_relative_frame(x * scale, y * scale)
    assert aniso.ok and aniso.cond > 5.0
    need_aniso = required_rows(aniso, max_error=0.01)
    assert need_aniso > need_iso
    # 显式 kappa 覆盖时与按 cond 自动取值一致
    assert required_rows(aniso, max_error=0.01, kappa=aniso.cond) == need_aniso
    with pytest.raises(ValueError):
        required_rows(aniso, kappa=0.5)
    with pytest.raises(ValueError):
        required_rows(aniso, alpha=0.0)


def test_rotation_error_bound_inverts_required_rows():
    # v96：正向估计与 required_rows 严格互逆（Lean err_scale_le_iff）
    g = torch.Generator().manual_seed(6)
    d, n = 4, 256
    x = torch.randn(n, d, generator=g, dtype=torch.float64)
    y = x + 0.01 * torch.randn(n, d, generator=g, dtype=torch.float64)
    est = estimate_relative_frame(x, y)
    for max_error in (0.1, 0.05, 0.02):
        need = required_rows(est, max_error=max_error)
        for rows in (1, need, need + 1, need * 4):
            bound = rotation_error_bound(est, rows=rows)
            assert (bound <= max_error) == (rows >= need)
    with pytest.raises(ValueError):
        rotation_error_bound(est, rows=0)
    with pytest.raises(ValueError):
        rotation_error_bound(est, rows=8, kappa=0.5)


def test_rotation_error_bound_monotone_and_zero_residual():
    zero = FrameEstimate(rotation=torch.eye(4, dtype=torch.float64),
                         rank_shared=4, dim=4, residual_rel=0.0, ok=True)
    assert rotation_error_bound(zero, rows=8) == 0.0
    g = torch.Generator().manual_seed(8)
    x = torch.randn(64, 4, generator=g, dtype=torch.float64)
    y = x + 0.02 * torch.randn(64, 4, generator=g, dtype=torch.float64)
    est = estimate_relative_frame(x, y)
    assert rotation_error_bound(est, rows=256) < rotation_error_bound(est, rows=16)
    assert (rotation_error_bound(est, rows=16, kappa=10.0)
            > rotation_error_bound(est, rows=16))


def test_scale_floor_attained_by_pure_scaling():
    r"""尺度下界可达（§2.2.141.1 / v102；Lean ``ScaleFrameFloor.scaled_residual_eq``）。

    $Y=s\bullet XQ$ 时最优正交帧就是 $Q$，残差恰为 $|s-1|/s$，`scale` 报 $s$。
    """
    g = torch.Generator().manual_seed(11)
    d, n = 6, 512
    x = torch.randn(n, d, generator=g, dtype=torch.float64)
    q = _orth(d, 12)
    for s in (0.5, 0.8, 1.0, 1.25, 3.0):
        est = estimate_relative_frame(x, s * (x @ q))
        assert est.scale == pytest.approx(s, rel=1e-9)
        assert est.scale_floor_rel == pytest.approx(abs(s - 1) / s, rel=1e-9)
        assert est.residual_rel == pytest.approx(abs(s - 1) / s, rel=1e-7)


def test_residual_never_below_scale_floor():
    r"""任意正交解都满足 $\text{residual}\ge|s-1|/s$（§2.2.141.1 / v102；``rel_floor``）。"""
    g = torch.Generator().manual_seed(13)
    d, n = 8, 256
    for scale in (0.6, 1.0, 1.7, 4.0):
        x = torch.randn(n, d, generator=g, dtype=torch.float64)
        y = scale * x + 0.3 * torch.randn(n, d, generator=g, dtype=torch.float64)
        est = estimate_relative_frame(x, y)
        assert est.residual_rel >= est.scale_floor_rel - 1e-12


def test_scale_floor_zero_only_at_unit_scale():
    r"""下界为零 $\iff$ 尺度为 1（§2.2.141.1 / v102；``scaleFloor_eq_zero_iff``）。"""
    g = torch.Generator().manual_seed(15)
    x = torch.randn(128, 4, generator=g, dtype=torch.float64)
    q = _orth(4, 16)
    unit = estimate_relative_frame(x, x @ q)
    assert unit.scale_floor_rel == pytest.approx(0.0, abs=1e-12)
    stretched = estimate_relative_frame(x, 2.0 * (x @ q))
    assert stretched.scale_floor_rel == pytest.approx(0.5, rel=1e-9)
    assert stretched.ok is False or stretched.residual_rel > 0.05





