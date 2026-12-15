"""两臂 pooled 对照与 class-RSA 的代数不变量（DEV §2.2.108 O6/O7）。

只验证"读数在什么变换下不变"，不验证训练收益：
- 两侧同时正交旋转保持余弦/秩/MRR；
- 正缩放保持余弦与 PR/d；
- 加共模改余弦（因此改 MRR）但保持 centered PR/d；
- RSA 在单侧正交旋转下不变（学生 Gram 由余弦构成）。
"""
import unittest

import torch

from dev.common.retrieval_geometry import (
    cosine_scores,
    energy_diagnostics,
    retrieval_metrics,
)
from dev.compare_paired_pooled_retrieval import per_row_values, subspace_overlap
from dev.eval_anchor_gate import class_rsa
from dev.probe import (
    _hard_candidate_metrics,
    hard_candidate_galleries,
    hard_rank_matrices,
)


def _rows(n=96, d=16, seed=7):
    g = torch.Generator().manual_seed(seed)
    return torch.randn(n, d, generator=g)


def _random_orthogonal(d, seed=11):
    g = torch.Generator().manual_seed(seed)
    q, _ = torch.linalg.qr(torch.randn(d, d, generator=g))
    return q


class PairedPooledInvarianceTest(unittest.TestCase):
    def test_orthogonal_rotation_preserves_cosine_ranks_and_rsa(self):
        x, t = _rows(), _rows(seed=8)
        q = _random_orthogonal(x.size(1))
        base = retrieval_metrics(cosine_scores(x, t), include_ranks=True)
        rot = retrieval_metrics(cosine_scores(x @ q, t @ q), include_ranks=True)
        self.assertEqual(base["i2t"]["ranks"], rot["i2t"]["ranks"])
        self.assertAlmostEqual(base["mean_mrr"], rot["mean_mrr"], places=12)
        ov = subspace_overlap(x, 2.5 * x, [4])
        self.assertAlmostEqual(ov["4"]["overlap"], 1.0, places=10)
        gold = torch.arange(6).repeat_interleave(16)
        active = torch.ones(96, dtype=torch.bool)
        w6 = _rows(seed=9)[:6]
        rsa_a = class_rsa(x, gold, active, w6, min_rows=2, permutations=20)
        rsa_b = class_rsa(x @ q, gold, active, w6, min_rows=2, permutations=20)
        self.assertAlmostEqual(rsa_a["spearman"], rsa_b["spearman"], places=10)
        self.assertGreater(rsa_a["classes"], 0)

    def test_positive_scaling_preserves_ranks_and_pr(self):
        x, t = _rows(), _rows(seed=13)
        base = retrieval_metrics(cosine_scores(x, t), include_ranks=True)
        scaled = retrieval_metrics(cosine_scores(2.5 * x, t), include_ranks=True)
        self.assertEqual(base["i2t"]["ranks"], scaled["i2t"]["ranks"])
        e0 = energy_diagnostics(x)["centered_pr_over_d"]
        e1 = energy_diagnostics(2.5 * x)["centered_pr_over_d"]
        self.assertAlmostEqual(e0, e1, places=6)

    def test_common_mode_preserves_centered_pr_but_changes_cosine(self):
        x, t = _rows(), _rows(seed=17)
        m = torch.full((1, x.size(1)), 8.0)
        e0 = energy_diagnostics(x)
        e1 = energy_diagnostics(x + m)
        self.assertAlmostEqual(e0["centered_pr_over_d"], e1["centered_pr_over_d"], places=6)
        self.assertGreater(e1["common_mean_energy_fraction"], e0["common_mean_energy_fraction"])
        base = retrieval_metrics(cosine_scores(x, t), include_ranks=True)
        shifted = retrieval_metrics(cosine_scores(x + m, t), include_ranks=True)
        self.assertNotEqual(base["i2t"]["ranks"], shifted["i2t"]["ranks"])

    def test_per_row_values_match_aggregate_metrics(self):
        x, t = _rows(), _rows(seed=19)
        m = retrieval_metrics(cosine_scores(x, t), include_ranks=True)
        mrr, top1 = per_row_values(m)
        self.assertAlmostEqual(float(mrr.mean()), m["mean_mrr"], places=12)
        self.assertAlmostEqual(float(top1.mean()), m["mean_top1"], places=12)


class HardCandidateGalleryTest(unittest.TestCase):
    def test_galleries_exclude_self_keep_gold_and_are_deterministic(self):
        rows = [10, 20, 30, 40, 50]
        caps = {r: "a b" for r in rows}
        ti = torch.eye(5)
        tt = torch.eye(5)
        a = hard_candidate_galleries(rows, caps, [3, 2, 1, 4, 5], ti, tt,
                                     "length", "i2t", 3, seed=9)
        b = hard_candidate_galleries(rows, caps, [3, 2, 1, 4, 5], ti, tt,
                                     "length", "i2t", 3, seed=9)
        self.assertEqual(a, b)
        for i, gallery in enumerate(a):
            self.assertEqual(gallery[0], i)
            self.assertEqual(len(gallery), 3)
            self.assertEqual(len(set(gallery)), 3)
            self.assertNotIn(i, gallery[1:])
        lexical = hard_candidate_galleries(rows, caps, None, ti, tt,
                                           "lexical", "t2i", 4, seed=9)
        self.assertTrue(all(len(g) == 4 and g[0] == i for i, g in enumerate(lexical)))

    def test_average_ties_and_pseudo_gold_rank(self):
        # For row 0 scores [0.9, 0.8, 0.8]: gold 0 is unique first.  If either
        # 0.8 candidate is designated gold, the two second-place scores tie.
        # Row 1 has three equal maxima, so each candidate gets 1/3 top1 credit.
        s = torch.tensor([[0.9, 0.8, 0.8], [0.5, 0.5, 0.5]], dtype=torch.float64)
        rr, top1 = hard_rank_matrices(s)
        self.assertAlmostEqual(float(rr[0, 0]), 1.0)
        self.assertAlmostEqual(float(rr[0, 1]), 1 / 2.5)
        self.assertAlmostEqual(float(top1[0, 0]), 1.0)
        self.assertAlmostEqual(float(top1[0, 1]), 0.0)
        self.assertTrue(torch.allclose(rr[1], torch.full((3,), 1 / 2.0, dtype=rr.dtype)))
        self.assertTrue(torch.allclose(top1[1], torch.full((3,), 1 / 3.0, dtype=top1.dtype)))

    def test_exact_null_for_perfect_and_constant_scores(self):
        perfect = torch.tensor([[3.0, 2.0, 1.0], [3.0, 2.0, 1.0]])
        m = _hard_candidate_metrics(perfect, reps=20, bootstrap=0)
        self.assertAlmostEqual(m["mrr"], 1.0)
        self.assertAlmostEqual(m["mrr_exact_null_mean"], (1 + 1 / 2 + 1 / 3) / 3)
        self.assertAlmostEqual(m["mrr_permutation_p"], 1 / 21)
        constant = torch.zeros(4, 5)
        m0 = _hard_candidate_metrics(constant, reps=20, bootstrap=0)
        self.assertAlmostEqual(m0["mrr"], 1 / 3)
        self.assertAlmostEqual(m0["mrr_exact_null_mean"], 1 / 3)
        self.assertAlmostEqual(m0["top1"], 1 / 5)
        self.assertAlmostEqual(m0["top1_exact_null_mean"], 1 / 5)


if __name__ == "__main__":
    unittest.main()
