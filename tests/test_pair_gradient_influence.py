"""C278 配对梯度影响诊断的纯函数与状态恢复测试（无 GPU / 无 checkpoint）。"""
import math

import torch
import torch.nn as nn

from dev.probe_pair_gradient_influence import (
    ALIGNMENT_KEYS,
    COMPONENTS,
    ReadOnlyState,
    _norm,
    _add,
    _scaled,
    jaccard,
    leave_one_out_residual,
    spearman,
)


def _vec(*values):
    return [torch.tensor(values, dtype=torch.float32)]


def test_leave_one_out_zero_when_all_gradients_equal():
    grads = [_vec(1.0, -2.0, 0.5) for _ in range(4)]
    mean = _scaled(_add(_add(grads[0], grads[1]), _add(grads[2], grads[3])), 0.25)
    residual, loo_norm, cos, res_norm, ratio = leave_one_out_residual(
        grads[2], mean, 4)
    assert loo_norm > 0.0
    assert abs(cos - 1.0) < 1e-6
    assert res_norm < 1e-6
    assert ratio < 1e-6
    assert _norm(residual) < 1e-6


def test_leave_one_out_residual_is_orthogonal_to_loo_mean():
    g1, g2, g3 = _vec(1.0, 0.0), _vec(0.0, 1.0), _vec(1.0, 1.0)
    mean = _scaled(_add(_add(g1, g2), g3), 1.0 / 3.0)
    residual, loo_norm, cos, res_norm, ratio = leave_one_out_residual(g1, mean, 3)
    loo = [(3.0 * m - g) / 2.0 for m, g in zip(mean, g1)]
    assert loo_norm > 0.0
    assert abs(float((residual[0] * loo[0]).sum())) < 1e-6
    assert res_norm > 0.0
    assert 0.0 <= ratio <= 1.0
    assert abs(cos) <= 1.0


def test_spearman_perfect_and_reverse():
    assert abs(spearman([1, 2, 3, 4], [10, 20, 30, 40]) - 1.0) < 1e-9
    assert abs(spearman([1, 2, 3, 4], [4, 3, 2, 1]) + 1.0) < 1e-9
    assert math.isnan(spearman([1, 1, 1], [1, 2, 3]) or float("nan"))


def test_jaccard():
    assert jaccard([1, 2, 3], [1, 2, 3]) == 1.0
    assert jaccard([1, 2, 3], [3, 4, 5]) == 0.2
    assert jaccard([1], [2]) == 0.0


def test_readonly_state_restores_pending_and_queue_buffer():
    class Dummy(nn.Module):
        def __init__(self):
            super().__init__()
            self.register_buffer("sample_queue_rows", torch.zeros(2, 3))
            self._sample_pending = {"image": [torch.tensor([1.0])]}

    model = Dummy()
    state = ReadOnlyState(model)
    state.capture()
    model.sample_queue_rows.fill_(7.0)
    model._sample_pending["image"].append(torch.tensor([2.0]))
    state.restore()
    assert torch.equal(model.sample_queue_rows, torch.zeros(2, 3))
    assert len(model._sample_pending["image"]) == 1
    assert float(model._sample_pending["image"][0]) == 1.0


def test_alignment_keys_are_a_strict_subset_of_components():
    assert set(ALIGNMENT_KEYS) < set(COMPONENTS)
    assert "jepa" in ALIGNMENT_KEYS
    assert "cross_pred" in ALIGNMENT_KEYS
    assert "frozen_bank" in ALIGNMENT_KEYS
    assert "recon_img" not in ALIGNMENT_KEYS
    assert "cross_img" not in ALIGNMENT_KEYS
