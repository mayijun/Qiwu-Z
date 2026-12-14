import unittest
from types import SimpleNamespace

import torch

from dev.probe_crossmodal_source import (
    paired_bootstrap,
    teacher_global_projection,
    teacher_global_token,
)


class TeacherGSourceProbeTests(unittest.TestCase):
    def test_projection_matches_fixed_jl_recipe_and_layernorm_token(self):
        cfg = SimpleNamespace(dim=8, teacher_global_token_seed=20261211)
        w = teacher_global_projection(cfg, 16, torch.device("cpu"))
        self.assertEqual(tuple(w.shape), (8, 16))
        torch.testing.assert_close(w @ w.t(), 2.0 * torch.eye(8), atol=1e-5, rtol=1e-5)
        g = teacher_global_token(torch.randn(3, 16), w, 8, torch.float32)
        self.assertEqual(tuple(g.shape), (3, 1, 8))
        torch.testing.assert_close(g.mean(-1), torch.zeros(3, 1), atol=1e-5, rtol=1e-5)
        torch.testing.assert_close(
            g.square().mean(-1), torch.ones(3, 1), atol=1e-5, rtol=1e-5)

    def test_paired_bootstrap_uses_other_minus_own(self):
        rows = [
            {"own": 2.0, "other": 2.5},
            {"own": 2.2, "other": 2.1},
            {"own": 1.9, "other": 2.4},
        ]
        out = paired_bootstrap(rows, "own", "other", bootstrap=100, seed=7)
        self.assertTrue(out["valid"])
        self.assertEqual(out["n"], 3)
        self.assertAlmostEqual(out["other_minus_own_mean"], 0.3)
        self.assertEqual(out["other_worse_count"], 2)
        self.assertEqual(out["own_better_count"], 1)
        self.assertEqual(len(out["paired_bootstrap95"]), 2)

    def test_empty_and_single_row_do_not_fabricate_interval(self):
        empty = paired_bootstrap([], "own", "other")
        self.assertFalse(empty["valid"])
        one = paired_bootstrap([{"own": 1.0, "other": 2.0}], "own", "other")
        self.assertTrue(one["valid"])
        self.assertIsNone(one["paired_bootstrap95"])


if __name__ == "__main__":
    unittest.main()
