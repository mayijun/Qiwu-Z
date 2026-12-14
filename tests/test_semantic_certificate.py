"""C340 语义审计与证书工具的 CPU 单测：标签构造、宏/微口径、映射恒等。"""

import importlib.util
import sys
import unittest
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]


def _load(name: str, rel: str):
    spec = importlib.util.spec_from_file_location(name, ROOT / rel)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


ceiling = _load("audit_semantic_label_ceiling", "dev/audit_semantic_label_ceiling.py")
certify = _load("certify_crossmodal_transfer", "dev/certify_crossmodal_transfer.py")


class _Tok:
    """最小 tokenizer 替身：按空格切分并映射到固定 id。"""

    def __init__(self, mapping):
        self.mapping = mapping

    def encode(self, text, add_special_tokens=True):
        class _E:
            pass

        e = _E()
        e.ids = [self.mapping[w] for w in text.split() if w in self.mapping]
        return e


class TestMakeLabels(unittest.TestCase):
    def test_first_lexicon_word_wins(self):
        tok = _Tok({"red": 11, "dog": 22, "man": 33})
        gold = ceiling.make_labels(["a red dog", "two men", "a dog and red"], tok, [11, 22])
        self.assertEqual(gold.tolist(), [0, -1, 1])

    def test_missing_word_is_inactive(self):
        tok = _Tok({"dog": 22})
        gold = ceiling.make_labels(["no lexicon here"], tok, [11, 22])
        self.assertEqual(gold.tolist(), [-1])


class TestMacroMicro(unittest.TestCase):
    def test_majority_predictor_is_prior_inflated(self):
        # 类 0 有 8 行、类 1 有 2 行；恒预测类 0 => micro 0.8，macro 0.5。
        gold = torch.tensor([0] * 8 + [1] * 2)
        pred = torch.zeros_like(gold)
        cols = torch.tensor([0, 1])
        res = ceiling.macro_micro(pred, gold, cols)
        self.assertAlmostEqual(res["micro"], 0.8, places=6)
        self.assertAlmostEqual(res["macro"], 0.5, places=6)

    def test_uniform_class_accuracy_gives_chance_micro(self):
        # 每类各 1/2 正确 => 任意先验下 micro 都是 1/2。
        gold = torch.tensor([0, 0, 1, 1])
        pred = torch.tensor([0, 1, 0, 1])
        cols = torch.tensor([0, 1])
        res = ceiling.macro_micro(pred, gold, cols)
        self.assertAlmostEqual(res["micro"], 0.5, places=6)
        self.assertAlmostEqual(res["macro"], 0.5, places=6)

    def test_class_prior_max_share(self):
        gold = torch.tensor([0] * 8 + [1] * 2)
        prior = ceiling.class_prior(gold, torch.tensor([0, 1]))
        self.assertAlmostEqual(prior["max_share"], 0.8, places=6)
        self.assertEqual(prior["max_share_class"], 0)


class TestCertificate(unittest.TestCase):
    def test_ridge_recovers_exact_linear_relation(self):
        torch.manual_seed(0)
        src = torch.randn(64, 8)
        a = torch.randn(8, 8)
        dst = src @ a
        m, mu_s, mu_d = certify.ridge_fit(src, dst, 1e-8)
        rec = (src - mu_s) @ m + mu_d
        self.assertLess(float((rec - dst).abs().max()), 1e-3)

    def test_mapped_beats_identity_under_rotation(self):
        torch.manual_seed(0)
        n_cls, per, d = 5, 40, 12
        y = torch.arange(n_cls).repeat_interleave(per)
        # 文本空间：类均值清晰可分，且携带逐样本噪声。
        centres_t = torch.randn(n_cls, d) * 3.0
        text = centres_t[y] + 0.3 * torch.randn(n_cls * per, d)
        # 图像空间是文本空间的一个可逆线性变换（模拟"同一语义、不同坐标"）。
        a, _ = torch.linalg.qr(torch.randn(d, d))  # 随机正交旋转：恒等坐标应失效
        image = text @ a.T
        perm = torch.randperm(n_cls * per, generator=torch.Generator().manual_seed(1))
        train_idx, eval_idx = perm[: n_cls * per // 2], perm[n_cls * per // 2:]
        res = certify.evaluate(image, text, y, train_idx.sort().values,
                               eval_idx.sort().values, n_cls,
                               [1e-3, 1e-2], fixed_lam=1e-3)
        self.assertGreater(res["mapped_primary"]["macro"], res["identity"]["macro"])
        self.assertGreater(res["mapped_primary"]["macro"], 0.9)

    def test_identity_when_map_is_identity(self):
        torch.manual_seed(0)
        n_cls, per, d = 4, 30, 10
        y = torch.arange(n_cls).repeat_interleave(per)
        centres = torch.randn(n_cls, d) * 3.0
        text = centres[y] + 0.2 * torch.randn(n_cls * per, d)
        image = text.clone()
        perm = torch.randperm(n_cls * per, generator=torch.Generator().manual_seed(2))
        tr, ev = perm[:60], perm[60:]
        res = certify.evaluate(image, text, y, tr.sort().values, ev.sort().values,
                               n_cls, [1e-3], fixed_lam=1e-3)
        # 同一坐标时，映射不应把宏准确率显著改坏。
        self.assertGreater(res["mapped_primary"]["macro"], 0.9 * res["identity"]["macro"])


class TestEvalPtMode(unittest.TestCase):
    """--eval-pt + --lexicon 模式下自带标签与切分，避免每臂手写标签 json。"""

    def test_main_runs_with_eval_pt(self):
        import json
        import tempfile
        from unittest import mock

        torch.manual_seed(0)
        n_cls, per, d = 4, 40, 10
        y = torch.arange(n_cls).repeat_interleave(per)
        centres = torch.randn(n_cls, d) * 3.0
        text = centres[y] + 0.2 * torch.randn(n_cls * per, d)
        a, _ = torch.linalg.qr(torch.randn(d, d))  # 随机正交旋转：恒等坐标应失效
        image = text @ a.T
        words = ["", "red", "blue", "green", "black"]

        class _E:
            def __init__(self, ids):
                self.ids = ids

        class _Tok:
            def encode(self, text, add_special_tokens=True):
                return _E([j + 1 for j, w in enumerate(words) if w and w in text.split()])

        with tempfile.TemporaryDirectory() as td:
            feat = Path(td) / "feat.pt"
            torch.save({"image_final_mean": image, "text_final_mean": text}, feat)
            caps = [f"a {words[int(c) + 1]} thing" for c in y.tolist()]
            eval_pt = Path(td) / "eval.pt"
            torch.save({"images": torch.zeros(n_cls * per, 1), "captions": caps}, eval_pt)
            lex = Path(td) / "lex.json"
            lex.write_text(json.dumps({"words": words[1:], "ids": [1, 2, 3, 4]}))
            out = Path(td) / "out.json"
            with mock.patch.object(certify, "ceiling_load_tokenizer",
                                   lambda *a, **k: _Tok()):
                rc = certify.main(["--features", str(feat), "--eval-pt", str(eval_pt),
                                   "--lexicon", str(lex), "--output", str(out),
                                   "--holdout-frac", "0.25", "--lam", "1e-3"])
            self.assertEqual(rc, 0)
            res = json.loads(out.read_text())
            arm = next(iter(res["arms"].values()))
            self.assertGreater(arm["mapped_primary"]["macro"], 0.9)
            self.assertGreater(arm["mapped_primary"]["macro"],
                               arm["identity"]["macro"])


class TestLightTokenizer(unittest.TestCase):
    """轻量 SigLIP 分词器：不依赖 transformers，定长右填充。"""

    def test_load_and_pad(self):
        from dev.common.siglip_tokenizer import encode_fixed, load_siglip_tokenizer

        tok, pad = load_siglip_tokenizer("google/siglip2-base-patch16-224")
        self.assertEqual(pad, 0)
        rows = encode_fixed(tok, pad, ["a red dog", "blue"], 8)
        self.assertEqual(len(rows), 2)
        for r in rows:
            self.assertEqual(len(r), 8)
            self.assertEqual(r[-1], pad)
        self.assertIn(3118, rows[0])  # ▁red

    def test_anchor_tokenize_path_avoids_transformers(self):
        tool = _load("eval_concept_anchor_features",
                     "dev/eval_concept_anchor_features.py")
        ids, pad = tool._tokenize("siglip_text", "google/siglip2-base-patch16-224",
                                  ["a red dog"], 8)
        self.assertEqual(tuple(ids.shape), (1, 8))
        self.assertEqual(int(ids[0, -1]), pad)


if __name__ == "__main__":
    unittest.main()
