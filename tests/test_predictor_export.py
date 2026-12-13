import sys
import unittest
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from dev.export_predictor_pair_features import PredictorCapture, pool_prediction


class PredictorExportTests(unittest.TestCase):
    def test_capture_labels_explicit_cross_outputs(self):
        capture = PredictorCapture()
        x = torch.zeros(1, 4, 3)
        valid = torch.ones(1, 4, dtype=torch.bool)
        capture("image", x + 1, valid)
        capture("text", x + 2, valid)
        pi, pt, vi, vt = capture.pair(text_length=4)
        self.assertTrue(torch.equal(pi, x + 1))
        self.assertTrue(torch.equal(pt, x + 2))
        self.assertTrue(vi.all() and vt.all())

    def test_pool_uses_valid_rows(self):
        x = torch.tensor([[[1.0, 2.0], [3.0, 4.0], [100.0, 100.0]]])
        valid = torch.tensor([[True, True, False]])
        pooled, count = pool_prediction(x, valid)
        self.assertEqual(count.tolist(), [2])
        self.assertTrue(torch.allclose(pooled, torch.tensor([[2.0, 3.0]])))


if __name__ == "__main__":
    unittest.main()
