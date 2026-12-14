import unittest

import torch

from dev.probe_reader_delta_intervention import matched_random_direction


class ReaderDeltaInterventionTests(unittest.TestCase):
    def test_random_direction_is_norm_matched_and_deterministic(self):
        delta = torch.randn(3, 5)
        a = matched_random_direction(delta, 290)
        b = matched_random_direction(delta, 290)
        self.assertTrue(torch.equal(a, b))
        self.assertAlmostEqual(float(a.norm()), float(delta.norm()), places=5)
        c = matched_random_direction(delta, 291)
        self.assertFalse(torch.equal(a, c))

    def test_zero_delta_does_not_produce_nan(self):
        delta = torch.zeros(2, 4)
        out = matched_random_direction(delta, 1)
        self.assertTrue(torch.isfinite(out).all())
        self.assertEqual(float(out.norm()), 0.0)


if __name__ == "__main__":
    unittest.main()
