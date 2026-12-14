import unittest

import torch

from dev.analyze_masked_query_reader_readout import (
    flatten,
    paired_bootstrap_data,
    fit_ridge,
    ridge_logits,
)


class MaskedQueryReadoutTests(unittest.TestCase):
    def _rows(self):
        return [{
            "source_index": 7,
            "stream_index": 0,
            "token_ids": torch.tensor([10, 235310]),
            "positions": torch.tensor([1, 3]),
            "query_z": torch.randn(2, 4),
            "h_own": torch.randn(2, 4),
            "z_own": torch.randn(2, 4),
        }]

    def test_flatten_maps_noneligible_large_token_ids_to_negative(self):
        rows = self._rows()
        data = flatten(rows, "z_own", torch.tensor([10]), vocab_size=235311)
        self.assertEqual(data["y"].tolist(), [0])
        self.assertEqual(data["x"].shape, (1, 4))
        self.assertEqual(data["positions"].tolist(), [1])

    def test_ridge_solves_and_predicts_with_feature_by_class_dimensions(self):
        x = torch.randn(12, 4)
        y = torch.arange(12) % 3
        ridge = fit_ridge(x, y, 3, [10.0])
        logits = ridge_logits(ridge, x, 0)
        self.assertEqual(tuple(logits.shape), (12, 3))
        self.assertTrue(torch.isfinite(logits).all())

    def test_paired_bootstrap_uses_sequence_totals(self):
        a = torch.tensor([2, 1, 0])
        b = torch.tensor([1, 1, 1])
        total = torch.tensor([2, 2, 0])
        result = paired_bootstrap_data(a, b, total, [1, 2, 3], rounds=50, seed=302)
        # Only first two sequences have eligible totals: pooled delta=(1+0)/4.
        self.assertAlmostEqual(result["observed_micro_delta"], 0.25)
        self.assertEqual(result["n_sequences"], 2)
        self.assertEqual(len(result["ci95"]), 2)


if __name__ == "__main__":
    unittest.main()
