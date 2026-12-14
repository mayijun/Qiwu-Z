"""C283 mathematical controls for common-direction gradient diagnostics."""
import importlib.util
import unittest
from pathlib import Path

import torch

_PATH = (Path(__file__).resolve().parents[1]
         / "experiments/2026-12-13_c283-sadl-common-gradient-p0h"
         / "probe_common_gradient.py")
_SPEC = importlib.util.spec_from_file_location("c283_common_gradient", _PATH)
assert _SPEC is not None and _SPEC.loader is not None
probe = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(probe)


class CommonDirectionGradientTests(unittest.TestCase):
    def test_rowspace_and_kernel_projection_distinguish_common_direction(self):
        w = torch.tensor([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]], dtype=torch.float64)
        geometry, basis = probe.rowspace_projector(w)
        self.assertEqual(geometry["rank"], 2)
        kernel = probe.kernel_projection(torch.tensor([0.0, 0.0, 3.0]), basis)
        self.assertEqual(kernel["kernel_energy_fraction"], 1.0)
        row = probe.kernel_projection(torch.tensor([2.0, 3.0, 0.0]), basis)
        self.assertEqual(row["kernel_norm"], 0.0)
        self.assertAlmostEqual(row["row_norm"], 13 ** 0.5, places=5)

    def test_pooled_gradient_is_common_directional_derivative(self):
        h = torch.randn(1, 4, 5, dtype=torch.float64, requires_grad=True)
        valid = torch.tensor([[True, True, False, False]])
        pooled = ((h * valid.unsqueeze(-1)).sum(1)
                  / valid.sum(1, keepdim=True).unsqueeze(-1))
        loss = pooled.square().sum()
        g = torch.autograd.grad(loss, h)[0]
        q = probe.pooled_gradient(g, valid)
        self.assertLess(probe.token_residual_ratio(g, valid, q), 1e-12)
        direction = torch.randn(5, dtype=torch.float64)
        expected_directional = float(q @ direction)

        def loss_at_shift(eps):
            shifted = h.detach() + eps * valid.unsqueeze(-1) * direction
            pooled_shifted = ((shifted * valid.unsqueeze(-1)).sum(1)
                              / valid.sum(1, keepdim=True).unsqueeze(-1))
            return float(pooled_shifted.square().sum())

        eps = 1e-5
        finite_difference = (loss_at_shift(eps) - loss_at_shift(-eps)) / (2 * eps)
        self.assertAlmostEqual(expected_directional, finite_difference, places=5)

    def test_cross_sample_common_energy_decomposition(self):
        summary = probe.common_decomposition([
            torch.tensor([1.0, 0.0]), torch.tensor([3.0, 0.0])])
        self.assertAlmostEqual(
            summary["cross_sample_common_energy_fraction"], 0.8, places=6)
        self.assertEqual(summary["qbar_norm"], 2.0)
        self.assertFalse(probe.common_decomposition([None, None])["available"])


if __name__ == "__main__":
    unittest.main()
