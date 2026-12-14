import unittest

import torch

from dev.eval_source_candidate_ranking import (
    choose_lexical,
    choose_random,
    eligible_rows,
    own_rank,
    strict_own_rank,
    tie_aware_scores,
    summarize_records,
)


class SourceCandidateRankingTests(unittest.TestCase):
    def setUp(self):
        self.captions = [
            "A red circle on the left",
            "A red square on the right",
            "A blue circle on the left",
            "A red circle on the left",  # exact duplicate caption
            "Unrelated dogs running",
        ]
        self.digests = ["a", "b", "c", "d", "e"]

    def test_excludes_query_exact_caption_and_image(self):
        eligible = eligible_rows(0, self.captions, self.digests)
        self.assertNotIn(0, eligible)
        self.assertNotIn(3, eligible)
        self.assertEqual(eligible, [1, 2, 4])
        same_image = eligible_rows(0, self.captions, ["a", "b", "c", "d", "e"])
        self.assertNotIn(0, same_image)
        eligible_image_dup = eligible_rows(0, self.captions, ["a", "b", "c", "a", "e"])
        self.assertNotIn(3, eligible_image_dup)

    def test_random_is_deterministic_distinct_and_seed_sensitive(self):
        eligible = list(range(20))
        a = choose_random(eligible, 5, 289)
        b = choose_random(eligible, 5, 289)
        c = choose_random(eligible, 5, 290)
        self.assertEqual(a, b)
        self.assertEqual(len(a), len(set(a)))
        self.assertNotEqual(a, c)
        with self.assertRaises(ValueError):
            choose_random([1, 2], 3, 1)

    def test_lexical_prefers_shared_content_words(self):
        eligible = [1, 2, 4]
        chosen = choose_lexical(0, self.captions, eligible, 2)
        self.assertEqual(chosen[0], 1)  # red + circle, despite position words
        self.assertEqual(len(chosen), 2)

    def test_rank_counts_equal_donor_as_ahead_conservatively(self):
        self.assertEqual(own_rank(2.0, [3.0, 4.0]), 1)
        self.assertEqual(own_rank(2.0, [2.0]), 2)
        self.assertEqual(own_rank(2.0, [2.0, 1.9]), 3)
        self.assertEqual(own_rank(2.0, [1.0, 1.5]), 3)
        self.assertEqual(strict_own_rank(2.0, [2.0, 1.9]), 2)
        tied = tie_aware_scores(2.0, [2.0, 2.0])
        self.assertAlmostEqual(tied["tie_top1"], 1 / 3)
        self.assertAlmostEqual(tied["tie_mrr"], (1 + 1 / 2 + 1 / 3) / 3)
        self.assertEqual(tied["tie_group_size_including_own"], 3)
        behind = tie_aware_scores(2.0, [1.0, 2.0])
        self.assertEqual(behind["tie_top1"], 0.0)
        self.assertAlmostEqual(behind["tie_mrr"], (1 / 2 + 1 / 3) / 2)

    def test_summary_uses_one_based_rr_and_own_minus_best_donor(self):
        records = [
            {"own_ce": 1.0, "methods": {"random": {
                "rank": 1, "strict_rank": 1, "n_equal_donors": 0,
                "tie_top1": 1.0, "tie_mrr": 1.0,
                "donors": [{"ce": 1.5}], "best_donor_ce": 1.5}}},
            {"own_ce": 2.0, "methods": {"random": {
                "rank": 2, "strict_rank": 2, "n_equal_donors": 0,
                "tie_top1": 0.0, "tie_mrr": 0.5,
                "donors": [{"ce": 1.0}], "best_donor_ce": 1.0}}},
        ]
        s = summarize_records(records, "random", bootstrap=0, seed=1)
        self.assertEqual(s["n"], 2)
        self.assertEqual(s["top1"], 0.5)
        self.assertAlmostEqual(s["mrr"], 0.75)
        self.assertEqual(s["mean_rank_1based"], 1.5)
        self.assertAlmostEqual(s["own_minus_best_donor_ce_mean"], 0.25)
        self.assertEqual(s["own_better_than_best_donor_count"], 1)

    def test_image_digest_uses_exact_uint8_bytes(self):
        from dev.eval_source_candidate_ranking import image_digest
        a = torch.zeros(3, 2, 2, dtype=torch.uint8)
        b = a.clone()
        self.assertEqual(image_digest(a), image_digest(b))
        b[0, 0, 0] = 1
        self.assertNotEqual(image_digest(a), image_digest(b))


if __name__ == "__main__":
    unittest.main()
