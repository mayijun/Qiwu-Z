import unittest

import torch

from dev.eval_multipositive_semantic_retrieval import ranking_metrics


class MultiPositiveRetrievalTests(unittest.TestCase):
    def test_self_exclusion_removes_only_diagonal_positive(self):
        scores = torch.tensor([[2.0, 1.0, 0.0], [0.0, 2.0, 1.0], [1.0, 0.0, 2.0]])
        rel = torch.eye(3, dtype=torch.bool)
        out = ranking_metrics(scores, rel, exclude_self=True)
        self.assertEqual(out["n_queries_with_positive"], 0)
        self.assertIsNone(out["map_excluding_self"])
        included = ranking_metrics(scores, rel, exclude_self=False)
        self.assertEqual(included["n_queries_with_positive"], 3)
        self.assertEqual(included["top1_relevant_excluding_self"], 1.0)

    def test_other_positive_ap_and_recall(self):
        scores = torch.tensor([[3.0, 1.0, 2.0], [0.0, 3.0, 2.0], [2.0, 0.0, 3.0]])
        rel = torch.tensor([[True, True, False], [False, True, True], [True, False, True]])
        out = ranking_metrics(scores, rel, exclude_self=True)
        self.assertEqual(out["n_queries_with_positive"], 3)
        # Query0 ranks self first then the only other positive at rank2.
        self.assertAlmostEqual(out["recall_at10_excluding_self"], 1.0)
        self.assertLess(out["map_excluding_self"], 1.0)

    def test_no_positive_query_is_skipped_not_counted_as_zero(self):
        scores = torch.eye(2)
        rel = torch.zeros(2, 2, dtype=torch.bool)
        out = ranking_metrics(scores, rel)
        self.assertEqual(out["n_queries_with_positive"], 0)
        self.assertIsNone(out["ndcg_at10_excluding_self"])


if __name__ == "__main__":
    unittest.main()
