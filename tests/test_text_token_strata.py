import json
import tempfile
import unittest
from pathlib import Path

import torch

from dev.analyze_text_token_strata import (
    classify_surface,
    frequency_stratum,
    make_bootstrap,
    position_stratum,
    summarize_groups,
    validate_token_pair,
)
from dev.replay_text_ridge_predictions import archive_targets


class _Identity:
    @staticmethod
    def prepare_targets(ids, layout, class_ids):
        y = torch.searchsorted(class_ids, ids)
        matched = y.lt(class_ids.numel()) & class_ids[y.clamp_max(class_ids.numel() - 1)].eq(ids)
        y = torch.where(matched, y, torch.full_like(y, -1))
        eligible = layout["mask"] & y.ge(0)
        return {
            "base_mask": layout["mask"],
            "positions": layout["positions"],
            "y": y,
            "eligible": eligible,
            "total_by_seq": eligible.sum(1),
            "all_by_seq": layout["mask"].sum(1),
        }


class TextTokenStrataTests(unittest.TestCase):
    def test_surface_precedence_and_bound_pieces(self):
        spec = {
            "numeric_words": ["one", "two"],
            "function_words": ["the", "there"],
            "bound_pieces": ["s", "t"],
        }
        cases = [
            (1, "<eos>", "special"),
            (999, "▁", "whitespace"),
            (999, ".", "punctuation_or_symbol"),
            (999, "two", "number"),
            (999, "▁the", "function_word"),
            (999, "s", "subword_fragment"),
            (999, "▁t", "subword_fragment"),
            (999, "▁glasses", "open_class_word"),
            (999, "Glasses", "open_class_word"),
        ]
        for token_id, surface, expected in cases:
            with self.subTest(surface=surface):
                self.assertEqual(
                    classify_surface(token_id, surface, spec, {1}), expected)

    def test_frequency_and_position_bands_are_total(self):
        spec = {"frequency_bins_all_valid_fit_count": {
            "high_ge100": [100, None], "medium_25_99": [25, 99],
            "low_10_24": [10, 24]}}
        self.assertEqual(frequency_stratum(10, spec), "low_10_24")
        self.assertEqual(frequency_stratum(24, spec), "low_10_24")
        self.assertEqual(frequency_stratum(25, spec), "medium_25_99")
        self.assertEqual(frequency_stratum(100, spec), "high_ge100")
        self.assertEqual(position_stratum(0, "all_valid", {}), "0-3")
        self.assertEqual(position_stratum(31, "all_valid", {}), "16-31")
        self.assertEqual(position_stratum(63, "all_valid", {}), "32-63")
        self.assertEqual(position_stratum(1, "odd_content", {}), "1-5")
        self.assertEqual(position_stratum(15, "odd_content", {}), "7-15")
        self.assertEqual(position_stratum(17, "odd_content", {}), "17+")

    def test_archive_targets_preserve_compact_positions_and_odd_mask(self):
        rows = [{
            "ids": torch.tensor([10, 11, 12]),
            "physical_position": torch.tensor([2, 5, 9]),
            "content_position": torch.tensor([0, 1, 2]),
            "odd_content": torch.tensor([False, True, False]),
        }]
        ids, targets = archive_targets(rows, torch.tensor([11, 12]), _Identity())
        self.assertEqual(ids[0].tolist(), [10, 11, 12])
        self.assertEqual(targets["all_valid"]["total_by_seq"].tolist(), [2])
        self.assertEqual(targets["odd_content"]["total_by_seq"].tolist(), [1])
        self.assertEqual(targets["odd_content"]["positions"][0, 1].item(), 1)

    def test_validate_token_pair_rejects_label_or_position_drift(self):
        base = {
            "sequence_index": 0, "source_index": 0, "token_id": 11,
            "target_col": 0, "pred_col": 0, "physical_position": 1,
            "content_position": 1,
        }
        with self.assertRaisesRegex(RuntimeError, "token alignment"):
            validate_token_pair([base], [dict(base, token_id=12)], [11], [0], "eval0")
        rows = validate_token_pair([base], [dict(base, pred_col=1)], [11, 12], [0], "eval0")
        self.assertEqual(rows[0]["linear_correct"], 1)
        self.assertEqual(rows[0]["mlp_correct"], 0)

    def test_groups_add_to_overall_gain_and_bootstrap_uses_sequences(self):
        rows = [
            {"sequence_index": 0, "linear_correct": 1, "mlp_correct": 1},
            {"sequence_index": 0, "linear_correct": 0, "mlp_correct": 1},
            {"sequence_index": 1, "linear_correct": 0, "mlp_correct": 0},
            {"sequence_index": 3, "linear_correct": 0, "mlp_correct": 1},
        ]
        labels = ["a", "b", "a", "b"]
        active = torch.tensor([0, 1, 3])
        bootstrap = make_bootstrap(100)
        groups = summarize_groups(
            rows, labels, 4, active, bootstrap, seed=294, samples=100)
        self.assertEqual(sum(g["tokens"] for g in groups.values()), 4)
        self.assertEqual(
            sum(g["mlp_correct"] - g["linear_correct"] for g in groups.values()), 2)
        self.assertAlmostEqual(
            sum(g["contribution_to_overall_gain"] for g in groups.values()), 0.5)
        interval_a = groups["a"]["paired_bootstrap95_micro_gain"]
        self.assertEqual(
            interval_a["defined_replicates"] + interval_a["zero_denominator_replicates"], 100)
        self.assertIsNotNone(interval_a["ci95"])
        self.assertEqual(groups["b"]["paired_bootstrap95_micro_gain"]["observed"], 1.0)

    def test_sparse_bootstrap_is_not_reported_as_zero_gain(self):
        rows = [{"sequence_index": 0, "linear_correct": 0, "mlp_correct": 1}]
        active = torch.tensor([0] + list(range(1, 128)))
        result = summarize_groups(
            rows, ["rare"], 128, active, make_bootstrap(100),
            seed=294, samples=100)["rare"]
        interval = result["paired_bootstrap95_micro_gain"]
        self.assertIsNone(interval["ci95"])
        self.assertEqual(interval["reason"], "sparse_stratum")
        self.assertGreater(interval["zero_denominator_replicates"], 5)


if __name__ == "__main__":
    unittest.main()
