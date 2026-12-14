import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch

from dev.eval_multicaption_text_image import (
    paired_rr_bootstrap,
    retrieval,
    summarize,
)


class MultiCaptionTextImageTests(unittest.TestCase):
    def test_paired_rr_direction(self):
        out = paired_rr_bootstrap([10, 2], [1, 2], samples=100, seed=3)
        self.assertEqual(out["n"], 2)
        self.assertAlmostEqual(out["mean_rr_cap0"], 0.3)
        self.assertAlmostEqual(out["mean_rr_ensemble"], 0.75)
        self.assertAlmostEqual(out["mean_rr_delta"], 0.45)

    def test_retrieval_diagonal_and_rank(self):
        x = torch.eye(4)
        out = retrieval(x, x, torch.zeros(4))
        self.assertEqual(out["top1"], 4)
        self.assertEqual(out["ranks"], [1, 1, 1, 1])
        self.assertAlmostEqual(out["mrr"], 1.0)

    def test_summarize_keeps_ranks_without_score_matrix(self):
        out = retrieval(torch.eye(3), torch.eye(3), torch.zeros(3))
        small = summarize(out)
        self.assertIn("ranks", small)
        self.assertNotIn("scores", small)


if __name__ == "__main__":
    unittest.main()
