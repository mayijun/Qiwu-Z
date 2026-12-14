import unittest

import torch

from dev.fit_text_decoder_clean_z import (
    content_target_mask,
    paired_delta,
    summarize_records,
    validate_cache_stage,
)


class _Tokenizer:
    # text_content_mask reads the wrapped HF tokenizer and mask_id.
    mask_id = 4

    class _Tok:
        all_special_ids = [0, 1, 2, 3, 4]

    tok = _Tok()


class TextDecoderFitProbeTests(unittest.TestCase):
    def test_content_targets_exclude_pad_and_follow_content_position(self):
        ids = torch.tensor([[0, 10, 11, 12, 13, 0, 0, 0]])
        valid, odd = content_target_mask(ids, _Tokenizer(), pad_id=0)
        # Four non-pad content ids 10-13.
        self.assertEqual(valid.sum().item(), 4)
        # Odd zero-based content positions 1 and 3 are physical indices 2 and 4.
        self.assertEqual(odd.sum().item(), 2)
        self.assertTrue(odd[0, 2].item())
        self.assertTrue(odd[0, 4].item())

    def test_summary_weights_and_empty_rows(self):
        summary = summarize_records([
            {"index": 0, "n_targets": 2, "ce": 1.0, "top1": 0.5},
            {"index": 1, "n_targets": 6, "ce": 3.0, "top1": 0.0},
        ])
        self.assertAlmostEqual(summary["ce_sequence_macro"], 2.0)
        self.assertAlmostEqual(summary["ce_token_weighted"], 2.5)
        self.assertFalse(summarize_records([])["valid"])

    def test_cache_stage_rejects_mismatch_and_defaults_old_cache(self):
        self.assertEqual(validate_cache_stage({}, train_head=False), "final_z")
        self.assertEqual(
            validate_cache_stage({"cache_stage": "head_input"}, True), "head_input")
        with self.assertRaises(ValueError):
            validate_cache_stage({"cache_stage": "final_z"}, True)
        self.assertEqual(
            validate_cache_stage({"cache_stage": "head_input"}, False, True),
            "head_input")
        with self.assertRaises(ValueError):
            validate_cache_stage({"cache_stage": "head_input"}, False)

    def test_paired_delta_uses_same_sequence_indices(self):
        before = summarize_records([
            {"index": 0, "n_targets": 1, "ce": 3.0, "top1": 0.0},
            {"index": 1, "n_targets": 1, "ce": 5.0, "top1": 0.0},
        ])
        after = summarize_records([
            {"index": 1, "n_targets": 1, "ce": 4.0, "top1": 1.0},
            {"index": 0, "n_targets": 1, "ce": 2.5, "top1": 1.0},
        ])
        delta = paired_delta(before, after, bootstrap=0)
        self.assertEqual(delta["n"], 2)
        self.assertAlmostEqual(delta["after_minus_before_mean"], -0.75)


if __name__ == "__main__":
    unittest.main()
