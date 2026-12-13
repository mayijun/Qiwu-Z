import sys
import unittest
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from dev.eval_multicaption_ridge import (
    evaluate_gallery,
    evaluate_score_matrix,
    random_five_partition,
)


class MultiCaptionGalleryTests(unittest.TestCase):
    def test_holdout_group_and_exact_caption_ranks(self):
        # Two query images, two gallery groups, five captions each.  Pred for
        # row0 is closest to caption3 of image0; row1 closest to caption1.
        center = torch.zeros(3)
        caps = torch.zeros(4, 3)
        caps[0] = torch.tensor([1.0, 0.0, 0.0])
        caps[1] = torch.tensor([0.0, 1.0, 0.0])
        caps[2] = torch.tensor([0.0, 0.0, 1.0])
        caps[3] = torch.tensor([1.0, 1.0, 0.0])
        pred = torch.tensor([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]])
        caps10 = torch.zeros(10, 3)
        rows = torch.tensor([0] * 5 + [1] * 5)
        cap_idx = torch.arange(5).repeat(2)
        caps10[0] = torch.tensor([1.0, 0.0, 0.0])
        caps10[3] = torch.tensor([2.0, 0.0, 0.0])
        caps10[5] = torch.tensor([0.0, 1.0, 0.0])
        caps10[6] = torch.tensor([0.0, 2.0, 0.0])
        result = evaluate_gallery(
            pred, caps10, torch.tensor([0, 1]), rows, cap_idx, center)
        self.assertEqual(result["n_images"], 2)
        self.assertEqual(result["n_captions"], 10)
        self.assertEqual(result["exact_caption0"]["exact0_top1"], 0.0)
        self.assertEqual(result["any_same_image"]["any_top1"], 1.0)
        self.assertEqual(result["image_group"]["group_top1"], 1.0)
        self.assertEqual(result["best_positive_caption_index"], [3, 1])

    def test_global_query_rows_select_correct_positive_group(self):
        caps = torch.nn.functional.normalize(torch.randn(10, 4), dim=-1)
        rows = torch.tensor([2] * 5 + [7] * 5)
        idx = torch.arange(5).repeat(2)
        pred = caps[[0, 5]]
        result = evaluate_gallery(
            pred, caps, torch.tensor([2, 7]), rows, idx, torch.zeros(4))
        self.assertEqual(result["image_group"]["group_top1"], 1.0)
        self.assertEqual(result["n_images"], 2)

    def test_per_caption_mapping_when_caption_columns_are_interleaved(self):
        # caption1 rows precede caption0 rows; group IDs are deliberately sparse.
        scores = torch.tensor([[9.0, 7.0, 0.0, 8.0],
                               [0.0, 8.0, 7.0, 9.0]])
        rows = torch.tensor([9, 9, 3, 3])
        idx = torch.tensor([1, 0, 1, 0])
        result = evaluate_score_matrix(
            scores, torch.tensor([9, 3]), rows, idx)
        self.assertEqual(result["per_caption_gallery"]["0"]["caption0_top1"], 0.5)
        self.assertEqual(result["per_caption_gallery"]["1"]["caption1_top1"], 1.0)

    def test_random_five_partition_has_exact_disjoint_groups(self):
        labels = random_five_partition(30, torch.arange(10, 30), 4, 7)
        self.assertTrue((labels[:10] == -1).all())
        assigned = labels[10:]
        self.assertEqual(int((assigned < 0).sum()), 0)
        counts = torch.bincount(assigned, minlength=4)
        self.assertEqual(counts.tolist(), [5, 5, 5, 5])
        self.assertEqual(len(torch.unique(assigned)), 4)


if __name__ == "__main__":
    unittest.main()
