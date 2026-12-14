import dataclasses
import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import torch

from dev.common.surprise import (
    cross_window_whitening, energy_summary, fit_diagonal_noise,
    quadrant_counts, reducibility, residual_rows,
)
from dev.diag_residual_surprise import ContextBuilder, make_query_masks
from model.config import build_config
from model.jepa import MultimodalJEPA


class ResidualSurpriseStatsTests(unittest.TestCase):
    def test_in_sample_diagonal_whitening_is_exactly_d(self):
        torch.manual_seed(3)
        rows = torch.randn(32, 7, dtype=torch.float64) + 0.4
        scales, info = fit_diagonal_noise(rows, ridge=0.0, floor=0.0)
        self.assertTrue(info["valid"])
        score = (rows.square() / scales.unsqueeze(0)).sum(dim=1).mean()
        self.assertAlmostEqual(float(score), 7.0, places=10)

    def test_leave_one_window_out_requires_two_windows(self):
        row = {"r": torch.randn(8, 4), "energy": torch.rand(8),
               "n_rows": 8, "d": 4, "window": 0}
        result = cross_window_whitening([row])
        self.assertFalse(result["valid"])
        self.assertEqual(result["reason"], "NEED_AT_LEAST_2_NONEMPTY_WINDOWS")

        other = dict(row)
        other.update(r=torch.randn(8, 4), window=1)
        result = cross_window_whitening([row, other], ridge=0.1)
        self.assertTrue(result["valid"])
        self.assertEqual(result["n_scored_windows"], 2)
        self.assertEqual({f["window"] for f in result["folds"]}, {0, 1})

    def test_empty_windows_do_not_break_paired_reducibility(self):
        empty = {"energy": torch.empty(0), "n_rows": 0}
        first = [
            {**empty, "window": 0},
            {"energy": torch.tensor([0.4, 0.6]), "n_rows": 2, "window": 1},
        ]
        last = [
            {**empty, "window": 0},
            {"energy": torch.tensor([0.2, 0.2]), "n_rows": 2, "window": 1},
        ]
        reduction = reducibility(first, last)
        self.assertTrue(reduction["valid"])
        self.assertEqual(reduction["n_paired_windows"], 1)
        self.assertAlmostEqual(reduction["less_context_energy"], 0.5)
        self.assertAlmostEqual(reduction["more_context_energy"], 0.2)
        self.assertAlmostEqual(reduction["rho"], 0.6)
        self.assertIsNone(reduction["window_rho"][0])
        self.assertAlmostEqual(reduction["window_rho"][1], 0.6)

    def test_quadrant_uses_original_window_ids(self):
        white = {"valid": True, "folds": [
            {"window": 1, "score_mean": 9.0, "excess_over_d_mean": 2.0},
        ]}
        reduction = {"valid": True, "window_ids": [0, 1],
                     "window_rho": [None, 0.3]}
        quad = quadrant_counts(white, reduction)
        self.assertTrue(quad["valid"])
        self.assertEqual(quad["counts"]["learnable_surprise"], 1)

    def test_residual_rows_exclude_invalid_positions(self):
        pred = torch.tensor([[[1.0, 0.0], [0.0, 2.0], [3.0, 0.0]]])
        target = torch.tensor([[[1.0, 0.0], [0.0, 1.0], [0.0, 3.0]]])
        valid = torch.tensor([[True, False, True]])
        row = residual_rows(pred, target, valid)
        self.assertEqual(row["n_rows"], 2)
        self.assertEqual(row["r"].shape, (2, 2))
        self.assertTrue(torch.equal(row["batch_ids"], torch.zeros(2, dtype=torch.long)))


class ContextBuilderTests(unittest.TestCase):
    def setUp(self):
        self.txt = torch.tensor([[5, 6, 7, 0, 0], [8, 9, 10, 11, 0]])
        self.valid_t = self.txt != 0
        self.valid_i = torch.ones(2, 4, dtype=torch.bool)
        self.image_query = torch.tensor([[True, False, False, False],
                                         [False, True, False, False]])
        self.text_query = torch.tensor([[False, True, False, False, False],
                                        [False, False, True, False, False]])

    def build(self, protocol="visible-fraction"):
        generator = torch.Generator().manual_seed(19)
        return ContextBuilder(
            self.txt, self.valid_i, self.valid_t, self.image_query,
            self.text_query, mask_id=1, pad_id=0,
            generator=generator, protocol=protocol)

    def test_nested_visibility_and_fixed_queries(self):
        builder = self.build()
        masks = []
        for level in (0.0, 0.5, 1.0):
            image_mask, ids, oracle, _visible = builder.build(level)
            self.assertFalse(oracle)
            self.assertTrue((image_mask[self.image_query]).all())
            self.assertTrue((ids[self.text_query] == 1).all())
            self.assertTrue((ids[~self.valid_t] == 0).all())
            masks.append(image_mask)
            if level == 0.0:
                self.assertTrue(image_mask[self.valid_i].all())
                eligible = self.valid_t & ~self.text_query
                self.assertTrue((ids[eligible] == 1).all())
            if level == 1.0:
                self.assertTrue((image_mask == self.image_query).all())
                eligible = self.valid_t & ~self.text_query
                self.assertTrue(torch.equal(ids[eligible], self.txt[eligible]))
        # 更多可见上下文意味着 mask 集合单调缩小。
        self.assertTrue((masks[0] >= masks[1]).all())
        self.assertTrue((masks[1] >= masks[2]).all())

    def test_clean_oracle_exposes_answer_only_at_level_one(self):
        builder = self.build("clean-oracle")
        mask0, ids0, oracle0, _v0 = builder.build(0.0)
        self.assertFalse(oracle0)
        self.assertTrue(mask0.all())
        self.assertTrue((ids0[self.valid_t] == 1).all())
        mask1, ids1, oracle1, _v1 = builder.build(1.0)
        self.assertIsNone(mask1)
        self.assertTrue(oracle1)
        self.assertTrue(torch.equal(ids1, self.txt))

    def test_query_mask_nonempty_for_each_nonempty_sequence(self):
        generator = torch.Generator().manual_seed(23)
        qi, qt = make_query_masks(self.valid_i, self.valid_t, self.txt, 1,
                                  0.5, generator)
        self.assertTrue((qi.sum(1) > 0).all())
        self.assertTrue((qt.sum(1) > 0).all())
        empty_text = torch.zeros_like(self.txt, dtype=torch.bool)
        qi2, qt2 = make_query_masks(self.valid_i, empty_text, self.txt, 1,
                                   0.5, generator)
        self.assertEqual(int(qt2.sum()), 0)


class DiagnosticCliTests(unittest.TestCase):
    def test_tiny_checkpoint_end_to_end(self):
        from data_prepare.synthetic import build_dataset

        cfg = build_config(
            "tiny", dim=16, hidden_dim=16, depth=1, heads=4,
            image_size=16, patch_size=8, flow_heads=2, flow_depth=1,
            psi_enabled=False, anchor_frozen=False, cross_mask=False)
        images, ids, _captions, tok = build_dataset(6, 16, 10, seed=5)
        torch.manual_seed(7)
        model = MultimodalJEPA(cfg, tok.vocab_size)
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            ckpt = root / "ckpt.pt"
            eval_pt = root / "eval.pt"
            out = root / "report.json"
            torch.save({
                "cfg": dataclasses.asdict(cfg),
                "vocab_size": tok.vocab_size,
                "model": model.state_dict_for_save(),
                "tokenizer_meta": {"type": "char", "itos": tok.itos},
                "step": 1,
            }, ckpt)
            torch.save({
                "images": (images[:2].clamp(0, 1) * 255).round().to(torch.uint8),
                "text_ids": ids[:2],
                "captions": _captions[:2], "meta": {},
            }, eval_pt)
            proc = subprocess.run([
                sys.executable, "dev/diag_residual_surprise.py", str(ckpt),
                "--eval-pt", str(eval_pt), "--batch-size", "1",
                "--levels", "0,1", "--spectral-k", "2",
                "--permutations", "1", "--device", "cpu",
                "--json", str(out),
            ], cwd=Path(__file__).resolve().parents[1],
                env={"PYTHONPATH": ".", "PATH": sys.executable.rsplit("/", 1)[0]},
                text=True, capture_output=True, timeout=180)
            self.assertEqual(proc.returncode, 0, proc.stdout + proc.stderr)
            report = json.loads(out.read_text())
            self.assertEqual(report["n_batches"], 2)
            for modality in ("image", "text"):
                entry = report["modalities"][modality]
                self.assertTrue(entry["reducibility"]["valid"])
                self.assertEqual(len(entry["energy"]), 2)
                self.assertEqual(len(entry["whitening_by_level"]), 2)


if __name__ == "__main__":
    unittest.main()
