import unittest

import torch

from dev.analyze_reader_message_probe import (
    matched_token_deltas,
    sequence_energy,
    token_index,
    vector_position_geometry,
)


class ReaderPositionMessageGeometryTests(unittest.TestCase):
    def test_common_and_within_energy_identity(self):
        x = torch.tensor([[1.0, 0.0], [3.0, 0.0]])
        e = sequence_energy(x)
        self.assertAlmostEqual(e["total_energy"], 10.0)
        self.assertAlmostEqual(e["common_energy"], 8.0)
        self.assertAlmostEqual(e["position_energy"], 2.0)

    def test_single_position_has_no_defined_within_term(self):
        with self.assertRaisesRegex(ValueError, "P>=2"):
            sequence_energy(torch.zeros(1, 4))
        records = [{
            "window": "skip0", "index": 0, "row": 0,
            "h_own": torch.zeros(1, 4), "h_other": torch.ones(1, 4),
        }]
        out = vector_position_geometry(
            records, "h", "other", delta=True, bootstrap=0, seed=1)
        self.assertFalse(out["available"])
        self.assertEqual(out["n_excluded_single_position"], 1)

    def test_zero_h_is_not_zero_attention_intervention(self):
        records = [{
            "h_own": torch.zeros(2, 4), "h_zero": torch.ones(2, 4),
        }]
        out = vector_position_geometry(
            records, "h", "zero", delta=True, bootstrap=0, seed=1)
        self.assertFalse(out["available"])
        self.assertIn("pre-zero", out["reason"])

    def test_token_join_checks_position_and_token_identity(self):
        messages = [{
            "index": 3,
            "positions": torch.tensor([7, 11]),
            "token_ids": torch.tensor([42, 43]),
        }]
        rows = [
            {"index": 3, "position": 7, "token_id": 42,
             "ce_other_minus_own": 0.1, "target_logit_other_minus_own": -0.2},
            {"index": 3, "position": 11, "token_id": 43,
             "ce_other_minus_own": 0.3, "target_logit_other_minus_own": -0.4},
        ]
        matched = matched_token_deltas(messages, token_index(rows), "other")
        self.assertEqual(matched[0]["ce"], [0.1, 0.3])
        self.assertEqual(matched[0]["logit"], [-0.2, -0.4])
        bad = [dict(r) for r in rows]
        bad[1]["token_id"] = 999
        with self.assertRaisesRegex(ValueError, "token ID mismatch"):
            matched_token_deltas(messages, token_index(bad), "other")

    def test_duplicate_token_position_rejected(self):
        row = {"index": 0, "position": 2, "token_id": 1}
        with self.assertRaisesRegex(ValueError, "duplicate token key"):
            token_index([row, row])


if __name__ == "__main__":
    unittest.main()
