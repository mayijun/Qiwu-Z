import unittest

import torch

from dev.probe_crossmodal_source import (
    categorical_nll_from_counts,
    finalize_image_z_prior,
    sparse_top1,
)


class ImageZSourcePriorTests(unittest.TestCase):
    def test_global_and_position_means_use_declared_accumulators(self):
        pooled_sum = torch.tensor([2.0, 4.0])
        position_sum = torch.tensor([[1.0, 2.0], [3.0, 6.0], [0.0, 0.0]])
        counts = torch.tensor([2.0, 1.0, 0.0])
        prior = finalize_image_z_prior(
            n=2, pooled_sum=pooled_sum, position_sum=position_sum,
            position_count=counts, dim=2, max_positions=3)
        self.assertEqual(prior["n"], 2)
        torch.testing.assert_close(prior["global"][0, 0], torch.tensor([1.0, 2.0]))
        torch.testing.assert_close(prior["position"][0, 0], torch.tensor([0.5, 1.0]))
        torch.testing.assert_close(prior["position"][0, 1], torch.tensor([3.0, 6.0]))
        self.assertFalse(prior["position_valid"][0, 2].item())
        self.assertEqual(prior["position"].shape, (1, 3, 2))

    def test_invalid_accumulators_fail_closed(self):
        with self.assertRaises(ValueError):
            finalize_image_z_prior(
                n=0, pooled_sum=torch.zeros(2),
                position_sum=torch.zeros(1, 2), position_count=torch.ones(1),
                dim=2, max_positions=1)
        with self.assertRaises(ValueError):
            finalize_image_z_prior(
                n=1, pooled_sum=torch.zeros(3),
                position_sum=torch.zeros(1, 2), position_count=torch.ones(1),
                dim=2, max_positions=1)

    def test_categorical_prior_uses_smoothed_counts(self):
        counts = torch.tensor([8.0, 2.0, 0.0])
        result = categorical_nll_from_counts(
            counts, torch.tensor([0, 0]), smoothing=0.1)
        expected_probability = 8.1 / 10.3
        self.assertAlmostEqual(
            result["ce"], -torch.log(torch.tensor(expected_probability)).item(),
            places=6)
        self.assertEqual(result["prediction_token_id"], 0)
        self.assertAlmostEqual(result["top1"], 1.0)
        with self.assertRaises(ValueError):
            categorical_nll_from_counts(torch.zeros(3), torch.tensor([0]))

    def test_sparse_top1_matches_target_rows(self):
        logits = torch.tensor([[0.0, 2.0], [3.0, 0.0], [0.0, 4.0]])
        targets = torch.tensor([1, 1, 0])
        self.assertAlmostEqual(sparse_top1(logits, targets), 1.0 / 3.0)
        self.assertIsNone(sparse_top1(logits[:0], targets[:0]))
        with self.assertRaises(ValueError):
            sparse_top1(logits, targets[:2])


if __name__ == "__main__":
    unittest.main()
