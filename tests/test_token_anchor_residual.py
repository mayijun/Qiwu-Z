"""DEV §2.2.96 冻结 token 锚 + 有界残差：径向投影的球不变性与梯度。

只测投影算子本身（`model.token_cloze.radial_project`）：球外缩到 ε、球内不动、
`ε<=0` 逐位恒等、valid 外置零、球外梯度有限且切向。锚/谱的数学命题在
`lean-math/LeanMath/Encoder/TokenAnchorResidual.lean`。
"""
from __future__ import annotations

import torch

from model.token_cloze import bounded_residual, radial_project


def test_bounded_residual_clamps_relative_to_anchor():
    base = torch.zeros(1, 1, 2)
    src = torch.tensor([[[3.0, 4.0]]])  # 距锚 5，ε=1
    valid = torch.tensor([[True]])
    out = bounded_residual(src, valid, base, 1.0)
    assert torch.allclose(out.norm(dim=-1), torch.tensor([[1.0]]), atol=1e-6)


def test_bounded_residual_inside_ball_is_identity():
    base = torch.zeros(1, 1, 2)
    src = torch.tensor([[[0.3, 0.4]]])
    valid = torch.tensor([[True]])
    assert torch.equal(bounded_residual(src, valid, base, 1.0), src)


def test_bounded_residual_none_or_zero_eps_is_identity():
    base = torch.randn(2, 3, 4)
    src = torch.randn(2, 3, 4)
    valid = torch.ones(2, 3, dtype=torch.bool)
    assert torch.equal(bounded_residual(src, valid, None, 1.0), src)
    assert torch.equal(bounded_residual(src, valid, base, 0.0), src)


def test_bounded_residual_invalid_tokens_take_anchor():
    base = torch.zeros(1, 2, 2)
    src = torch.tensor([[[3.0, 4.0], [9.0, 9.0]]])
    valid = torch.tensor([[True, False]])
    out = bounded_residual(src, valid, base, 1.0)
    assert torch.allclose(out[0, 1], torch.zeros(2))


def test_outside_ball_is_clamped_and_direction_kept():
    d = torch.tensor([[[3.0, 4.0]]])
    out = radial_project(d, 1.0)
    assert torch.allclose(out.norm(dim=-1), torch.tensor([[1.0]]), atol=1e-6)
    # 方向不变：与输入的余弦为 1
    cos = torch.nn.functional.cosine_similarity(out, d, dim=-1)
    assert torch.allclose(cos, torch.ones_like(cos), atol=1e-6)


def test_inside_ball_is_identity():
    d = torch.tensor([[[0.3, 0.4]]])
    assert torch.equal(radial_project(d, 1.0), d)


def test_saturated_mse_is_eps_squared_over_dim():
    """C376：日志里的 elementwise MSE = ε²/d，不是 (ε×0.006)²。

    ``radial_project`` 的 ε 是**逐 token L2 范数**上限；MSE 对 B*S*d 个元素求均值，
    所以球面上的位移满足 ``MSE = ε²/d``。C370–C373 曾把 sqrt(MSE)（逐坐标 rms）
    误当成逐 token 位移，得出“只用了 ε 的 0.6%”的错误结论。
    """
    d = 256
    eps = 0.095
    delta = torch.randn(4, 7, d) * 10.0  # 全部在球外
    out = radial_project(delta, eps)
    per_token_l2 = out.norm(dim=-1)
    assert torch.allclose(per_token_l2, torch.full_like(per_token_l2, eps), atol=1e-5)
    mse = out.square().mean()
    assert abs(float(mse) - eps * eps / d) < 1e-8


def test_nonpositive_eps_is_bitwise_identity():
    d = torch.randn(2, 5, 8)
    assert torch.equal(radial_project(d, 0.0), d)
    assert torch.equal(radial_project(d, -1.0), d)


def test_invalid_rows_are_zeroed():
    d = torch.randn(1, 4, 6)
    valid = torch.tensor([[True, False, True, False]])
    out = radial_project(d, 0.1, valid)
    assert torch.equal(out[0, 1], torch.zeros(6))
    assert torch.equal(out[0, 3], torch.zeros(6))
    assert torch.all(out[0][valid[0]].norm(dim=-1) <= 0.1 + 1e-6)


def test_gradient_exists_and_is_tangent_outside_ball():
    delta = torch.tensor([[[3.0, 4.0]]], requires_grad=True)
    out = radial_project(delta, 1.0)
    out.sum().backward()
    g = delta.grad
    assert g is not None and torch.isfinite(g).all()
    # 球外梯度只保留切向分量：与径向 δ 的内积为 0
    radial = torch.tensor([3.0, 4.0]) / 5.0
    assert torch.allclose((g[0, 0] * radial).sum(), torch.tensor(0.0), atol=1e-6)


def test_norm_at_ball_does_not_exceed_eps_for_random_inputs():
    torch.manual_seed(0)
    d = torch.randn(4, 16, 32) * 3.0
    out = radial_project(d, 0.7)
    assert torch.all(out.norm(dim=-1) <= 0.7 + 1e-6)
