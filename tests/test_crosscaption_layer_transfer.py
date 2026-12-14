import unittest

import numpy as np

from dev.eval_crosscaption_layer_transfer import (
    paired_caption_delta,
    validate_gallery,
)


class CrossCaptionLayerTransferTests(unittest.TestCase):
    def test_paired_delta_direction_and_top1(self):
        out = paired_caption_delta([1, 10], [2, 1], samples=100, seed=3)
        self.assertEqual(out["n"], 2)
        self.assertAlmostEqual(out["rr_cap0"], 0.55)
        self.assertAlmostEqual(out["rr_other"], 0.75)
        self.assertAlmostEqual(out["delta_rr"], 0.2)
        self.assertEqual(out["top1_cap0"], 1)
        self.assertEqual(out["top1_other"], 1)
        self.assertEqual(out["top1_delta"], 0)
        self.assertEqual(out["cap0_better_count"], 1)
        self.assertEqual(out["other_better_count"], 1)

    def test_gallery_accepts_image_major_five_captions(self):
        gallery = {
            "image_row": np.repeat(np.arange(3), 5),
            "caption_index": np.tile(np.arange(5), 3),
        }
        validate_gallery(gallery, 3, 5)

    def test_gallery_rejects_wrong_caption_order(self):
        gallery = {
            "image_row": np.repeat(np.arange(3), 5),
            "caption_index": np.tile(np.arange(1, 6), 3),
        }
        with self.assertRaises(ValueError):
            validate_gallery(gallery, 3, 5)


if __name__ == "__main__":
    unittest.main()
