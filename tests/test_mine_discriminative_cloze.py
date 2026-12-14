"""判别性 cloze 挖掘工具的纯函数测试（不下载数据、不加载真实 tokenizer）。"""

import argparse
import sys
import unittest
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from dev.mine_discriminative_cloze import (  # noqa: E402
    image_ngram_counts,
    interpolated_prob,
    mine_rows,
    ngram_counts,
    posterior_from_counts,
)


class FakeTokenizer:
    """按空格切词的玩具 tokenizer：id 0 为 pad，其余按词表顺序分配。"""

    pad_id = 0
    mask_id = 99

    def __init__(self, words):
        self.vocab = {w: i + 1 for i, w in enumerate(words)}
        self.inv = {i + 1: w for i, w in enumerate(words)}

    def encode(self, text, length):
        ids = [self.vocab[w] for w in text.lower().split() if w in self.vocab]
        return ids[:length] + [0] * (length - len(ids))

    def decode(self, ids):
        return " ".join(self.inv.get(int(i), "") for i in ids if int(i) != 0)


def make_args(**kw):
    base = dict(
        seed=7, text_len=16, df_min=2, df_max=30, min_chars=3, k=4,
        df_ratio=4.0, context_window=2, ngram_max_prob=1.0,
        max_targets_per_image=1, max_samples=0, no_stopword_filter=False,
        target_mode="df", target_lexicon=None,
    )
    base.update(kw)
    return argparse.Namespace(**base)


def make_rows():
    words = ["shirt", "jacket", "table", "chair", "garden", "street", "dog", "cat"]
    rows = []
    for i in range(12):
        a = words[i % len(words)]
        b = words[(i + 3) % len(words)]
        rows.append({"row": i, "captions": [
            f"a man wears a {a} outside",
            f"a {b} is near the door",
        ]})
    return rows


class MineClozeTest(unittest.TestCase):
    def test_ngram_leave_one_image_out_removes_counts(self):
        captions = [[1, 2, 3], [1, 4]]
        uni, bi, tri = ngram_counts(captions)
        img_u, img_b, img_t = image_ngram_counts([[1, 2, 3]])
        totals = (sum(uni.values()), sum(bi.values()), sum(tri.values()))
        sub = (sum(img_u.values()), sum(img_b.values()), sum(img_t.values()))
        full = posterior_from_counts(
            uni, bi, tri, -1, 1, [2, 4], totals=totals)
        loo = posterior_from_counts(
            uni, bi, tri, -1, 1, [2, 4],
            sub_uni=img_u, sub_bi=img_b, sub_tri=img_t,
            totals=totals, sub_totals=sub)
        self.assertGreater(full[2], loo[2])
        self.assertAlmostEqual(sum(loo.values()), 1.0, places=6)

    def test_interpolated_prob_normalizes_on_candidates(self):
        uni, bi, tri = ngram_counts([[1, 2, 3], [1, 2, 4]])
        probs = interpolated_prob(uni, bi, tri, -1, 1, [2, 3, 4])
        self.assertEqual(set(probs), {2, 3, 4})
        self.assertAlmostEqual(sum(probs.values()), 1.0, places=6)

    def test_mine_rows_produces_balanced_candidates(self):
        tok = FakeTokenizer(
            ["shirt", "jacket", "table", "chair", "garden", "street", "dog", "cat",
             "man", "wears", "outside", "near", "door"])
        rows = make_rows()
        out = mine_rows(make_args(), tok, rows)
        samples = out["samples"]
        self.assertTrue(samples)
        for s in samples:
            self.assertEqual(len(s["candidate_ids"]), 4)
            self.assertIn(s["target_id"], s["candidate_ids"])
            self.assertGreaterEqual(s["context_p_gold"], 0.0)
            self.assertLessEqual(s["context_p_gold"], 1.0)
            self.assertLessEqual(s["context_p_max"], 1.0)
        summary = out["summary"]
        self.assertEqual(summary["k"], 4)
        self.assertGreater(summary["samples"], 0)
        self.assertGreater(summary["candidate_vocab"], 0)

    def test_context_threshold_can_reject_all(self):
        tok = FakeTokenizer(
            ["shirt", "jacket", "table", "chair", "garden", "street", "dog", "cat",
             "man", "wears", "outside", "near", "door"])
        with self.assertRaises(SystemExit):
            mine_rows(make_args(ngram_max_prob=0.0), tok, make_rows())

    def test_stopword_filter_is_applied(self):
        tok = FakeTokenizer(
            ["shirt", "jacket", "table", "chair", "garden", "street", "dog", "cat",
             "man", "wears", "outside", "near", "door"])
        out = mine_rows(make_args(), tok, make_rows())
        targets = {s["target_str"] for s in out["samples"]}
        self.assertNotIn("wears", targets)

    def test_template_mode_shares_visible_context(self):
        tok = FakeTokenizer(
            ["red", "blue", "green", "shirt", "jacket", "man", "wears", "a",
             "outside", "near", "door"])
        rows = [
            {"row": 0, "captions": ["a man wears a red shirt outside"]},
            {"row": 1, "captions": ["a man wears a blue shirt outside"]},
            {"row": 2, "captions": ["a man wears a green shirt outside"]},
            {"row": 3, "captions": ["a man wears a red jacket outside"]},
            {"row": 4, "captions": ["a man wears a blue jacket outside"]},
            {"row": 5, "captions": ["a man wears a green jacket outside"]},
        ]
        lexicon = {"color": ["red", "blue", "green"],
                   "cloth": ["shirt", "jacket"]}
        args = make_args(target_mode="template", df_min=1, k=3,
                         template_min_values=2, template_min_images=3,
                         balance_cap=2)
        out = mine_rows(args, tok, rows)
        samples = out["samples"]
        self.assertTrue(samples)
        color_ids = {tok.vocab[w] for w in ("red", "blue", "green")}
        by_template = {}
        for s in samples:
            self.assertTrue(set(s["candidate_ids"]) <= color_ids)
            self.assertIn(s["target_id"], s["candidate_ids"])
            by_template.setdefault(s["template"], set()).add(
                tuple(sorted(s["candidate_ids"])))
        for template, cand_sets in by_template.items():
            self.assertTrue("shirt" in template or "jacket" in template)
            self.assertEqual(len(cand_sets), 1)
        self.assertEqual(out["summary"]["target_mode"], "template")
        self.assertGreaterEqual(out["summary"]["usable_clusters"], 1)

    def test_gold_entropy_is_finite(self):
        tok = FakeTokenizer(
            ["shirt", "jacket", "table", "chair", "garden", "street", "dog", "cat",
             "man", "wears", "outside", "near", "door"])
        out = mine_rows(make_args(max_targets_per_image=2), tok, make_rows())
        counts = Counter(s["target_id"] for s in out["samples"])
        self.assertGreater(len(counts), 1)
        self.assertGreaterEqual(out["summary"]["gold_entropy_bits"], 0.0)

    def test_visual_mode_uses_same_group_distractors(self):
        tok = FakeTokenizer(
            ["red", "blue", "green", "shirt", "jacket", "coat", "man", "wears",
             "outside", "near", "door", "garden"])
        rows = [
            {"row": 0, "captions": ["a man wears a red shirt outside"]},
            {"row": 1, "captions": ["a man wears a blue jacket outside"]},
            {"row": 2, "captions": ["a man wears a green coat outside"]},
            {"row": 3, "captions": ["a red coat is near the door"]},
        ]
        lexicon = {"color": ["red", "blue", "green"],
                   "cloth": ["shirt", "jacket", "coat"]}
        args = make_args(target_mode="visual", df_min=1, k=3)
        out = mine_rows(args, tok, rows)
        samples = out["samples"]
        self.assertTrue(samples)
        color_ids = {tok.vocab[w] for w in ("red", "blue", "green")}
        cloth_ids = {tok.vocab[w] for w in ("shirt", "jacket", "coat")}
        for s in samples:
            cands = set(s["candidate_ids"])
            self.assertTrue(cands <= color_ids or cands <= cloth_ids)
            self.assertIn(s["target_id"], cands)
            self.assertLessEqual(len(cands), 3)
        self.assertIn("color", out["summary"]["lexicon_groups"])
        self.assertEqual(out["summary"]["target_mode"], "visual")

    def test_fixed_mode_constant_query_and_shared_candidates(self):
        tok = FakeTokenizer(
            ["dog", "cat", "horse", "bird", "man", "runs", "outside", "grass"])
        rows = [
            {"row": 0, "captions": ["a dog runs outside"]},
            {"row": 1, "captions": ["a cat runs outside"]},
            {"row": 2, "captions": ["a horse runs outside"]},
            {"row": 3, "captions": ["a bird runs outside"]},
            {"row": 4, "captions": ["a dog and a cat outside"]},
            {"row": 5, "captions": ["a horse runs in the grass"]},
        ]
        args = make_args(target_mode="fixed", df_min=1, balance_cap=0,
                         fixed_group="animal", fixed_query_len=6)
        out = mine_rows(args, tok, rows)
        samples = out["samples"]
        self.assertTrue(samples)
        candidate_sets = {tuple(s["candidate_ids"]) for s in samples}
        self.assertEqual(len(candidate_sets), 1)
        cands = next(iter(candidate_sets))
        self.assertEqual(set(cands), {tok.vocab[w] for w in
                                      ("dog", "cat", "horse", "bird")})
        queries = {tuple(s["query_ids"]) for s in samples}
        self.assertEqual(len(queries), 1)
        query = next(iter(queries))
        self.assertEqual(query[0], tok.mask_id)
        self.assertEqual(len(query), 6)
        self.assertTrue(all(t == tok.pad_id for t in query[1:]))
        for s in samples:
            self.assertIn(s["target_id"], s["candidate_ids"])
        counts = Counter(s["target_id"] for s in samples)
        self.assertEqual(set(counts.values()), {out["summary"]["balance_cap"]})
        self.assertAlmostEqual(out["summary"]["source_independent_accuracy"], 0.25)
        self.assertTrue(out["summary"]["query_constant"])
        self.assertEqual(out["summary"]["samples"], 4)

    def test_fixed_k_draws_per_sample_candidates(self):
        tok = FakeTokenizer(
            ["dog", "cat", "horse", "bird", "man", "runs", "outside", "grass"])
        rows = [{"row": i, "captions": [f"a {w} runs outside"]}
                for i, w in enumerate(["dog", "cat", "horse", "bird"])]
        args = make_args(target_mode="fixed", df_min=1, balance_cap=0,
                         fixed_group="animal", fixed_k=2, fixed_query_len=4)
        out = mine_rows(args, tok, rows)
        samples = out["samples"]
        self.assertTrue(samples)
        for s in samples:
            self.assertEqual(len(s["candidate_ids"]), 2)
            self.assertIn(s["target_id"], s["candidate_ids"])
            self.assertEqual(len(s["candidate_strs"]), 2)
        self.assertEqual(out["summary"]["k"], 2)
        self.assertAlmostEqual(out["summary"]["source_independent_accuracy"], 0.5)

    def test_fixed_group_all_flattens_groups(self):
        tok = FakeTokenizer(
            ["red", "blue", "dog", "cat", "runs", "outside", "grass"])
        rows = [
            {"row": 0, "captions": ["a red dog runs outside"]},
            {"row": 1, "captions": ["a blue cat runs outside"]},
        ]
        args = make_args(target_mode="fixed", df_min=1, balance_cap=0,
                         fixed_group="all", fixed_query_len=4)
        out = mine_rows(args, tok, rows)
        samples = out["samples"]
        self.assertTrue(samples)
        for s in samples:
            self.assertEqual(len(s["candidate_ids"]), 4)
            self.assertIn(s["target_id"], s["candidate_ids"])
        self.assertEqual(out["summary"]["candidate_vocab"], 4)

    def test_fixed_groups_merges_lexicons(self):
        tok = FakeTokenizer(
            ["red", "blue", "dog", "cat", "runs", "outside", "grass"])
        rows = [
            {"row": 0, "captions": ["a red dog runs outside"]},
            {"row": 1, "captions": ["a blue cat runs outside"]},
        ]
        args = make_args(target_mode="fixed", df_min=1, balance_cap=0,
                         fixed_groups="animal,color", fixed_query_len=4)
        out = mine_rows(args, tok, rows)
        samples = out["samples"]
        self.assertTrue(samples)
        for s in samples:
            self.assertEqual(len(s["candidate_ids"]), 4)
            self.assertIn(s["target_id"], s["candidate_ids"])
        self.assertEqual(out["summary"]["candidate_vocab"], 4)

    def test_fixed_mode_exclusive_drops_multi_word_images(self):
        tok = FakeTokenizer(
            ["dog", "cat", "horse", "bird", "man", "runs", "outside", "grass"])
        rows = [
            {"row": 0, "captions": ["a dog runs outside"]},
            {"row": 1, "captions": ["a cat runs outside"]},
            {"row": 2, "captions": ["a horse runs outside"]},
            {"row": 3, "captions": ["a bird runs outside"]},
            {"row": 4, "captions": ["a dog and a cat outside"]},
        ]
        args = make_args(target_mode="fixed", df_min=1, balance_cap=0,
                         fixed_group="animal", fixed_query_len=4,
                         fixed_exclusive=True)
        out = mine_rows(args, tok, rows)
        self.assertEqual(out["summary"]["images_with_multiple_candidates"], 1)
        self.assertEqual(out["summary"]["images_with_any_candidate"], 4)
        self.assertTrue(all(s["n_present"] == 1 for s in out["samples"]))



if __name__ == "__main__":
    unittest.main()
