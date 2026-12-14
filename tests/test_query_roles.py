import unittest

import torch

from dev.common.query_roles import (
    aggregate_rows, paired_bootstrap_delta, role_masks, role_values,
)
from dev.diag_residual_surprise import ContextBuilder


class RoleAccountingTests(unittest.TestCase):
    def test_qvh_contributions_sum_to_all_and_empty_role_is_none(self):
        query = torch.tensor([[True, False, False, False]])
        visible = torch.tensor([[False, True, False, False]])
        eligible = torch.ones(1, 4, dtype=torch.bool)
        masks = role_masks(query, visible, eligible)
        energy = torch.tensor([[0.2, 0.4, 0.6, 0.8]])
        rows = role_values(energy, masks)
        agg = aggregate_rows(rows)
        self.assertEqual(agg["n_Q"], 1)
        self.assertEqual(agg["n_V"], 1)
        self.assertEqual(agg["n_H"], 2)
        self.assertAlmostEqual(agg["mean_Q"], 0.2)
        self.assertAlmostEqual(agg["mean_V"], 0.4)
        self.assertAlmostEqual(agg["mean_H"], 0.7)
        self.assertAlmostEqual(agg["L_all"], 0.5)
        self.assertAlmostEqual(agg["contribution_Q"], 0.05)
        self.assertAlmostEqual(agg["contribution_V"], 0.1)
        self.assertAlmostEqual(agg["contribution_H"], 0.35)
        self.assertLess(agg["reconciliation_abs"], 1e-7)

        no_v = role_masks(query, torch.zeros_like(visible), eligible)
        empty = aggregate_rows(role_values(energy, no_v))
        self.assertIsNone(empty["mean_V"])
        self.assertEqual(empty["contribution_V"], 0.0)

    def test_empty_all_is_invalid_not_zero_loss(self):
        masks = role_masks(torch.zeros(1, 3, dtype=torch.bool),
                           torch.zeros(1, 3, dtype=torch.bool),
                           torch.zeros(1, 3, dtype=torch.bool))
        agg = aggregate_rows(role_values(torch.zeros(1, 3), masks))
        self.assertIsNone(agg["L_all"])
        self.assertEqual(agg["n_all"], 0)

    def test_paired_bootstrap_direction(self):
        clean = [0.1, 0.2, None]
        permuted = [0.3, 0.4, 0.5]
        out = paired_bootstrap_delta(clean, permuted, replicates=100)
        self.assertTrue(out["valid"])
        self.assertEqual(out["n"], 2)
        self.assertAlmostEqual(out["delta_mean"], 0.2)
        self.assertEqual(out["worse_by_perturbation"], 2)
        self.assertEqual(out["improved_by_perturbation"], 0)


class PermuteContractTests(unittest.TestCase):
    def test_permutation_preserves_queries_pads_and_token_multiset(self):
        txt = torch.tensor([[5, 6, 7, 8, 0, 4]])
        valid_i = torch.ones(1, 4, dtype=torch.bool)
        valid_t = txt != 0
        q_i = torch.tensor([[True, False, False, False]])
        q_t = torch.tensor([[False, True, False, False, False, False]])
        gen = torch.Generator().manual_seed(3)
        clean = ContextBuilder(txt, valid_i, valid_t, q_i, q_t, 4, 0, gen,
                               "visible-fraction", context_mode="clean")
        perm = ContextBuilder(txt, valid_i, valid_t, q_i, q_t, 4, 0, gen,
                              "visible-fraction",
                              context_mode="text_within_row_permute",
                              permutation_seed=9)
        m0, c0, _, _ = clean.build(1.0)
        p0, v0, _, _ = perm.build(1.0)
        self.assertTrue((c0[q_t] == 4).all())
        self.assertTrue(torch.equal(c0[txt == 0], txt[txt == 0]))
        self.assertTrue(torch.equal(v0[q_t], c0[q_t]))
        self.assertTrue(torch.equal(v0[txt == 0], txt[txt == 0]))
        visible = clean.text_candidates
        self.assertEqual(sorted(c0[visible].tolist()), sorted(v0[visible].tolist()))
        self.assertTrue(torch.equal(m0, p0))


if __name__ == "__main__":
    unittest.main()
