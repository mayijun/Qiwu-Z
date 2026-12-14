import unittest

import torch

from dev.audit_context_specificity import (
    _ce_at_query, _content_ce_from_query_logits, _pair_summary,
    bernoulli_text_query,
)
from dev.common.context_interventions import (
    apply_text_intervention, build_unigram_pool, content_valid,
    without_current_ids_unigram,
)


class ContextInterventionTests(unittest.TestCase):
    def setUp(self):
        self.ids = torch.tensor([
            [5, 6, 7, 8, 0],
            [9, 10, 11, 12, 13],
            [14, 15, 16, 17, 18],
        ])
        self.content = self.ids != 0
        self.captions = ["a red cat", "a blue dog", "a green bird"]
        self.pool = build_unigram_pool(
            self.ids, pad_id=0, mask_id=4, special_ids=())

    def test_unigram_excludes_all_current_ids_and_protects_queries(self):
        original = self.ids[0:1]
        visible = torch.tensor([[False, True, True, False, False]])
        base = original.clone()
        base[0, 0] = 4
        base[0, 3] = 4
        row_pool = without_current_ids_unigram(
            self.pool, original[0], self.content[0])
        self.assertFalse(set(original[0].tolist()) & set(row_pool["ids"].tolist()))
        out, info = apply_text_intervention(
            base, original, visible, mask_id=4, mode="unigram-replace", row_index=0,
            archive_ids=self.ids, archive_content=self.content,
            captions=self.captions, unigram=row_pool,
            generator=torch.Generator().manual_seed(31))
        self.assertTrue(torch.equal(out[~visible], base[~visible]))
        self.assertTrue(torch.equal(out[0, :1], base[0, :1]))
        self.assertEqual(info["changed_tokens"], 2)

    def test_masked_arm_hides_visible_without_touching_query(self):
        original = self.ids[0:1]
        visible = torch.tensor([[False, True, True, False, False]])
        base = original.clone()
        base[0, 0] = 4
        out, _ = apply_text_intervention(
            base, original, visible, mask_id=4, mode="masked", row_index=0,
            archive_ids=self.ids, archive_content=self.content,
            captions=self.captions, unigram=self.pool,
            generator=torch.Generator().manual_seed(35))
        self.assertTrue(torch.equal(out[0, 1:3], torch.full((2,), 4)))
        self.assertTrue(torch.equal(out[~visible], base[~visible]))

    def test_permutation_preserves_multiset_and_protected_positions(self):
        original = self.ids[0:1]
        visible = torch.tensor([[False, True, True, False, False]])
        base = original.clone()
        base[0, 0] = 4
        out, _ = apply_text_intervention(
            base, original, visible, mask_id=4, mode="within-row-permute", row_index=0,
            archive_ids=self.ids, archive_content=self.content,
            captions=self.captions, unigram=self.pool,
            generator=torch.Generator().manual_seed(32))
        self.assertEqual(sorted(out[0, visible[0]].tolist()),
                         sorted(original[0, visible[0]].tolist()))
        self.assertTrue(torch.equal(out[~visible], base[~visible]))

    def test_donor_uses_other_caption_and_same_slots(self):
        original = self.ids[0:1]
        visible = torch.tensor([[False, True, True, True, False]])
        base = original.clone()
        base[0, 0] = 4
        out, info = apply_text_intervention(
            base, original, visible, mask_id=4, mode="matched-donor", row_index=0,
            archive_ids=self.ids, archive_content=self.content,
            captions=self.captions, unigram=self.pool,
            generator=torch.Generator().manual_seed(33),
            digests=["a", "b", "c"])
        self.assertNotEqual(info["donor_row"], 0)
        self.assertIn(info["donor_row"], (1, 2))
        self.assertTrue(torch.equal(out[~visible], base[~visible]))
        self.assertEqual(info["n_visible"], 3)

    def test_donor_rejects_duplicate_caption_and_image(self):
        ids = self.ids.clone()
        ids[1] = ids[2]
        content = ids != 0
        captions = ["same", "same", "same"]
        visible = torch.tensor([[False, True, True, False, False]])
        with self.assertRaises(ValueError):
            apply_text_intervention(
                ids[0:1], ids[0:1], visible, mask_id=4,
                mode="matched-donor", row_index=0,
                archive_ids=ids, archive_content=content, captions=captions,
                unigram=self.pool,
                generator=torch.Generator().manual_seed(34),
                digests=["same", "same", "other"])

    def test_content_valid_excludes_special_and_native_mask(self):
        ids = torch.tensor([[5, 4, 6, 99, 0]])
        valid = content_valid(ids, 0, 4, (99,))
        self.assertEqual(valid[0].tolist(), [True, False, True, False, False])


class QueryProtocolTests(unittest.TestCase):
    def test_bernoulli_query_matches_mask_text_and_includes_special(self):
        from training.losses import mask_text
        ids = torch.tensor([[106, 5, 6, 107, 0, 0], [106, 7, 107, 0, 0, 0]])
        g1 = torch.Generator().manual_seed(41)
        query = bernoulli_text_query(ids, 0, 0.5, g1)
        torch.manual_seed(41)  # mask_text uses global torch.rand, not a generator
        masked = mask_text(ids, 4, 0.5, torch.device("cpu"), pad_id=0)
        self.assertTrue(torch.equal(query, masked == 4))
        self.assertFalse(bool(query[ids == 0].any()))
        all_query = bernoulli_text_query(
            ids, 0, 1.0, torch.Generator().manual_seed(42))
        self.assertTrue(bool(all_query[ids == 106].all()))
        self.assertTrue(bool(all_query[ids == 107].all()))

    def test_content_ce_empty_subset_is_na(self):
        logits = torch.zeros(2, 7)
        ids = torch.tensor([[5, 6]])
        ce_valid = torch.tensor([[True, True]])
        content = torch.tensor([[False, False]])
        value, n = _content_ce_from_query_logits(logits, ids, ce_valid, content)
        self.assertIsNone(value)
        self.assertEqual(n, 0)


class DecoderProtocolTests(unittest.TestCase):
    def test_text_source_requires_valid_mask(self):
        with self.assertRaises(ValueError):
            _ce_at_query(None, torch.zeros(1, 2, 4), torch.tensor([[5, 6]]),
                         0, torch.tensor([[True, False]]),
                         source_is_text=True, source_valid=None)


class PairByIdTests(unittest.TestCase):
    def test_missing_donor_does_not_shift_pairs(self):
        records = [
            {"sample_id": 10, "arms": {
                "clean": {"ce": 1.0}, "donor": {"ce": 1.5}}},
            {"sample_id": 20, "arms": {
                "clean": {"ce": 2.0}, "donor": {"valid": False}}},
            {"sample_id": 30, "arms": {
                "clean": {"ce": 3.0}, "donor": {"ce": 3.7}}},
        ]
        out = _pair_summary(records, "clean", "donor", "ce")
        self.assertEqual(out["n"], 2)
        self.assertEqual(out["sample_ids"], [10, 30])
        self.assertEqual(out["excluded_sample_ids"], [20])
        self.assertAlmostEqual(out["delta_mean"], 0.6)


if __name__ == "__main__":
    unittest.main()
