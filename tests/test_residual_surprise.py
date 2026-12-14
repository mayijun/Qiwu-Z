import unittest

import torch

from dev.common.surprise import (
    cross_window_whitening,
    reducibility,
    residual_rows,
)
from dev.diag_residual_surprise import ContextBuilder, make_query_masks


def window(energy=1.0, wid=0):
    # Two-dimensional normalized residual rows; energy is supplied separately
    # only through actual pred/target in residual_rows, so use unit vectors.
    target = torch.tensor([[[1.0, 0.0], [0.0, 1.0]]])
    pred = torch.tensor([[[0.8, 0.6], [0.0, 1.0]]])
    row = residual_rows(pred, target, torch.ones(1, 2, dtype=torch.bool))
    row["window"] = wid
    return row


class ContextBuilderTests(unittest.TestCase):
    def setUp(self):
        # Two rows: six content positions + pads, plus a native mask token.
        self.txt = torch.tensor([
            [11, 12, 13, 14, 15, 0, 4],
            [21, 22, 23, 24, 25, 26, 0],
        ])
        self.valid_t = self.txt != 0
        self.valid_i = torch.ones(2, 4, dtype=torch.bool)
        gen = torch.Generator().manual_seed(5)
        self.image_query, self.text_query = make_query_masks(
            self.valid_i, self.valid_t, self.txt, mask_id=4,
            ratio=0.4, generator=gen)

    def builder(self, protocol="visible-fraction"):
        gen = torch.Generator().manual_seed(9)
        return ContextBuilder(
            self.txt, self.valid_i, self.valid_t,
            self.image_query, self.text_query,
            mask_id=4, pad_id=0, generator=gen, protocol=protocol)

    def test_level_zero_masks_all_unselected_text_not_only_queries(self):
        b = self.builder()
        _mask, ids, oracle, _ = b.build(0.0)
        self.assertFalse(oracle)
        for row in range(2):
            for col in range(self.txt.size(1)):
                original = int(self.txt[row, col])
                if original in (0, 4):
                    self.assertEqual(int(ids[row, col]), original)
                else:
                    # Both query and all unselected content are masked.
                    self.assertEqual(int(ids[row, col]), 4)

    def test_level_one_restores_nonquery_content_but_keeps_queries_masked(self):
        b = self.builder()
        _mask, ids, _, _ = b.build(1.0)
        self.assertTrue(torch.equal(
            ids[b.text_candidates], self.txt[b.text_candidates]))
        self.assertTrue(torch.equal(
            ids[self.text_query], torch.full_like(ids[self.text_query], 4)))
        self.assertTrue(torch.equal(ids[self.txt == 0], self.txt[self.txt == 0]))

    def test_query_set_is_fixed_and_context_only_changes_candidates(self):
        b = self.builder()
        _m0, ids0, _, _ = b.build(0.0)
        _m1, ids1, _, _ = b.build(0.5)
        self.assertTrue(torch.equal(ids0[self.text_query],
                                    torch.full_like(ids0[self.text_query], 4)))
        self.assertTrue(torch.equal(ids1[self.text_query],
                                    torch.full_like(ids1[self.text_query], 4)))
        self.assertTrue(torch.equal(ids0[self.txt == 0], self.txt[self.txt == 0]))
        self.assertTrue(torch.equal(ids1[self.txt == 0], self.txt[self.txt == 0]))
        changed = (ids0 != ids1) & ~self.text_query & b.text_candidates
        self.assertTrue(bool(changed.any()))

    def test_within_row_permutation_preserves_keep_positions_and_multiset(self):
        clean = self.builder()
        gen = torch.Generator().manual_seed(9)
        permuted = ContextBuilder(
            self.txt, self.valid_i, self.valid_t,
            self.image_query, self.text_query,
            mask_id=4, pad_id=0, generator=gen,
            protocol="visible-fraction",
            context_mode="text_within_row_permute", permutation_seed=284)
        for level in (0.0, 0.5, 1.0):
            im0, ids0, _, _ = clean.build(level)
            im1, ids1, _, _ = permuted.build(level)
            self.assertTrue(torch.equal(im0, im1))
            self.assertTrue(torch.equal(ids0 == 4, ids1 == 4))
            self.assertTrue(torch.equal(ids0 == 0, ids1 == 0))
            visible = clean.text_candidates & ~self.text_query
            # At level1 all candidates are visible; at level0 none.  For the
            # nontrivial level, compare each row's non-mask token multiset.
            for row in range(self.txt.size(0)):
                a = ids0[row][ids0[row] != 4]
                b = ids1[row][ids1[row] != 4]
                self.assertEqual(sorted(a.tolist()), sorted(b.tolist()))
            if level == 1.0:
                self.assertFalse(torch.equal(ids0, ids1))

    def test_oracle_level_one_explicitly_exposes_clean_text(self):
        b = self.builder(protocol="clean-oracle")
        _m0, ids0, leak0, _ = b.build(0.0)
        _m1, ids1, leak1, _ = b.build(1.0)
        self.assertFalse(leak0)
        self.assertTrue(leak1)
        self.assertTrue(torch.equal(ids1, self.txt))
        self.assertTrue(torch.equal(ids0[self.text_query],
                                    torch.full_like(ids0[self.text_query], 4)))


class SurpriseStatsTests(unittest.TestCase):
    def test_single_window_whitening_rejected_to_avoid_self_confirmation(self):
        out = cross_window_whitening([window(wid=0)])
        self.assertFalse(out["valid"])
        self.assertEqual(out["reason"], "NEED_AT_LEAST_2_NONEMPTY_WINDOWS")

    def test_two_window_leave_one_out_has_two_folds(self):
        out = cross_window_whitening([window(wid=0), window(wid=1)])
        self.assertTrue(out["valid"], out)
        self.assertEqual(out["n_scored_windows"], 2)
        self.assertEqual(len(out["folds"]), 2)
        self.assertGreater(out["folds"][0]["score_mean"], 0.0)

    def test_empty_rows_are_nonfinite_safe_but_not_calibratable(self):
        pred = torch.randn(2, 3, 4)
        target = torch.randn(2, 3, 4)
        valid = torch.zeros(2, 3, dtype=torch.bool)
        row = residual_rows(pred, target, valid)
        self.assertEqual(row["n_rows"], 0)
        self.assertFalse(row["nonfinite"])
        out = cross_window_whitening([row, row])
        self.assertFalse(out["valid"])

    def test_reducibility_pairs_by_window_id_and_skips_empty(self):
        first = [window(wid=0), window(wid=1), window(wid=2)]
        last = [window(wid=0), window(wid=1), window(wid=2)]
        # Make window 1 empty in the last list; it must not shift window 2.
        last[1]["n_rows"] = 0
        last[1]["energy"] = torch.empty(0)
        out = reducibility(first, last)
        self.assertTrue(out["valid"])
        self.assertEqual(out["n_paired_windows"], 2)
        self.assertIsNone(out["window_rho"][1])
        self.assertIsNotNone(out["window_rho"][2])
        self.assertEqual(out["window_ids"], [0, 1, 2])

    def test_zero_less_context_energy_does_not_divide_by_zero(self):
        first = [window(wid=0), window(wid=1)]
        for w in first:
            w["energy"] = torch.zeros(2)
        last = [window(wid=0), window(wid=1)]
        out = reducibility(first, last)
        self.assertFalse(out["valid"])
        self.assertEqual(out["reason"], "ZERO_LESS_CONTEXT_ENERGY")


if __name__ == "__main__":
    unittest.main()
