import unittest

import torch

from dev.eval_paired_memory_bridge_budget import evaluate_direction


class PairedMemoryBridgeBudgetTests(unittest.TestCase):
    def test_linear_signal_beats_mean_and_permutation(self):
        gen = torch.Generator().manual_seed(7)
        x = torch.randn(512, 8, generator=gen)
        w = torch.randn(8, 6, generator=gen)
        y = x @ w + 0.01 * torch.randn(512, 6, generator=gen)
        result = evaluate_direction(
            x[:256], y[:256], x[256:], y[256:],
            lam=0.01, permutations=3, seed=1)
        self.assertLess(result["ratio_to_mean"], 0.2)
        self.assertGreater(result["top1"], 100)
        self.assertLess(result["mse_std"], min(result["permutation_mse_std"]))

    def test_independent_target_does_not_create_strong_bridge(self):
        gen = torch.Generator().manual_seed(11)
        x = torch.randn(512, 8, generator=gen)
        y = torch.randn(512, 6, generator=gen)
        result = evaluate_direction(
            x[:256], y[:256], x[256:], y[256:],
            lam=1000.0, permutations=3, seed=2)
        # Strong regularization should keep the ratio near one, not prove
        # independence; this is a sanity check on scale and intercept handling.
        self.assertGreater(result["ratio_to_mean"], 0.9)
        self.assertLess(result["ratio_to_mean"], 1.15)


if __name__ == "__main__":
    unittest.main()
