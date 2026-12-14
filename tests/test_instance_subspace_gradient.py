import torch

from dev.build_ridge_subspace import subspace_energy
from dev.common.optimizer_state import (
    adamw_counterfactual_update, dequantize_adam8bit_state)
from dev.probe_instance_subspace_gradient import (
    band_summary, effective_head_weight_gradient)


def test_weight_and_activation_projection_axes_are_distinct():
    # U spans source output coordinates: weight gradients use U^T G while
    # row-vector token gradients use G U.
    u = torch.eye(256)
    u[:32] = torch.roll(u[:32], shifts=1, dims=1)
    g = torch.zeros(256, 1024)
    g[0, 0] = 3.0
    gs = band_summary(g, u, kind="weight")
    assert gs["top32"]["sq"] == 9.0

    a = torch.zeros(2, 5, 256)
    a[0, 0, 0] = 4.0
    a[0, 1, 0] = 3.0
    ass = band_summary(a, u, kind="activation")
    assert ass["top32"]["sq"] == 25.0


def test_subspace_energy_matches_explicit_projection():
    u = torch.eye(256)
    v = torch.zeros(3, 256)
    v[:, 0] = 2.0
    v[:, 100] = 3.0
    v[:, 200] = 4.0
    out = subspace_energy(v, u, {"a": (0, 32), "b": (32, 128), "c": (128, 256)})
    assert out["a"]["energy"] == 12.0
    assert out["b"]["energy"] == 27.0
    assert out["c"]["energy"] == 48.0


def test_adam_counterfactual_uses_bias_correction_and_weight_decay():
    p = torch.tensor([2.0])
    g = torch.tensor([1.0])
    state = {"state1": torch.tensor([0.0]), "state2": torch.tensor([0.0]),
             "step": 0}
    group = {"lr": 0.1, "betas": (0.9, 0.999), "eps": 1e-8,
             "weight_decay": 0.01}
    out = adamw_counterfactual_update(g, p, state, group)
    # First update: m_hat=1, v_hat=1, so adaptive=1; decoupled decay is separate.
    expected = -0.1 - 0.1 * 0.01 * 2.0
    assert torch.allclose(out["delta"], torch.tensor([expected]), atol=1e-7)
    assert out["update_step"] == 1

    state["step"] = 1
    out = adamw_counterfactual_update(g, p, state, group)
    # At t=2 with zero saved moments, m_hat=.1/(1-.9**2),
    # v_hat=.001/(1-.999**2); the ratio is not one.
    m_hat = 0.1 / (1.0 - 0.9 ** 2)
    v_hat = 0.001 / (1.0 - 0.999 ** 2)
    expected = -0.1 * m_hat / (v_hat ** 0.5 + 1e-8) - 0.002
    assert torch.allclose(out["delta"], torch.tensor([expected]), atol=1e-7)
    assert out["update_step"] == 2


def test_effective_uv_head_gradient_uses_product_rule():
    class UVHead:
        u = torch.tensor([[1.0], [2.0]])
        v = torch.tensor([[3.0]])

    # W = u v^T.  dW = gu v^T + u gv^T, with shapes [2,1].
    gw = effective_head_weight_gradient(
        UVHead(), {"u": torch.tensor([[4.0], [5.0]]),
                   "v": torch.tensor([[6.0]])})
    expected = torch.tensor([[12.0], [15.0]]) + torch.tensor([[6.0], [12.0]])
    assert torch.allclose(gw, expected)


def test_dense_adam_state_passthrough():
    state = {"state1": torch.tensor([1.0], dtype=torch.bfloat16),
             "state2": torch.tensor([2.0], dtype=torch.bfloat16), "step": 7}
    out = dequantize_adam8bit_state(state, None)
    assert out["step"] == 7
    assert out["state1"].dtype == torch.float32
    assert out["state2"].tolist() == [2.0]


def test_adam8bit_requires_exact_block_metadata_and_fp32_inputs():
    q = torch.zeros(512, dtype=torch.uint8)
    state = {
        "state1": q, "state2": q,
        "absmax1": torch.ones(2, dtype=torch.bfloat16),
        "absmax2": torch.ones(2, dtype=torch.bfloat16),
        "qmap1": torch.zeros(256, dtype=torch.bfloat16),
        "qmap2": torch.zeros(256, dtype=torch.bfloat16),
        "step": 400,
    }
    if not torch.cuda.is_available():
        # CPU-only hosts fail before calling an injected decoder, even if a
        # test double would otherwise return plausible values.
        try:
            dequantize_adam8bit_state(state, lambda *a, **k: None)
        except ValueError as exc:
            assert "requires CUDA" in str(exc)
        else:
            raise AssertionError("CPU quantized state should fail closed")
    else:
        seen = {}

        def fake_decode(value, *, absmax, code, blocksize):
            seen["absmax_dtype"] = absmax.dtype
            seen["code_dtype"] = code.dtype
            seen["blocksize"] = blocksize
            return value.float().reshape(-1, 1) * absmax.repeat_interleave(blocksize)

        out = dequantize_adam8bit_state(state, fake_decode)
        assert seen["absmax_dtype"] == torch.float32
        assert seen["code_dtype"] == torch.float32
        assert seen["blocksize"] == 256
        assert out["state1"].shape == (512,)

        try:
            dequantize_adam8bit_state(state, fake_decode, blocksize=4096)
        except ValueError as exc:
            assert "does not match saved absmax" in str(exc)
        else:
            raise AssertionError("wrong blocksize should fail closed")
