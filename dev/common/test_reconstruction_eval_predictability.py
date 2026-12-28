"""reconstruction_eval 可预测性分层/条件矩阵工具级不变量测试。

覆盖阈值分层、role fallback、P1/P2 端点汇总、零源 prior 与 query_only 分离、
软权重 manifest 加载，以及 tiny 模型上的 2x2 条件矩阵输出结构。
"""
from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

import torch

from dev.common import reconstruction_eval as rec


class ReconstructionEvalPredictabilityTest(unittest.TestCase):
    def test_strata_thresholds_and_fallback(self):
        record = {
            "id": "r",
            "spans": [
                {"role": "source_decidable", "positions": [1, 2]},
                {"role": "query_context", "positions": [3, 4]},
                {"role": "undetermined", "positions": [5]},
            ],
        }
        weights = {
            "positions": [1, 2, 3, 4, 5],
            "p_cross": [0.20, 0.01, 0.01, 0.03, 0.0],
            "p_same": [0.0, 0.0, 0.04, 0.01, 0.0],
        }
        pos = rec._compute_strata_positions(record, [1, 2, 3, 4, 5], weights)
        # pos1 shared; pos2 source_decidable but low p_cross -> unassigned;
        # pos3 private (p_cross<tau_lo & p_same>=0.03); pos4 p_same too low; pos5 resid.
        self.assertEqual(pos, {"shared": [1], "private": [3], "resid": [5]})
        fallback = rec._compute_strata_positions(record, [1, 2, 3, 4, 5], None)
        self.assertEqual(fallback, {"shared": [1, 2], "private": [3, 4], "resid": [5]})
        with self.assertRaises(ValueError):
            rec._compute_strata_positions(
                record, [1, 2, 3, 4, 5],
                {"positions": [1], "p_cross": [0.2], "p_same": [0.0]},
            )

    def test_endpoint_summary_zero_vs_query_only(self):
        records = []
        for i, (own, donor, zero, qo) in enumerate([
                (1.0, 2.0, 1.5, 10.0),
                (2.0, 3.0, 2.5, 11.0),
                (1.5, 2.5, 2.0, 12.0)]):
            records.append({
                "id": f"r{i}",
                "strata": {"image_id": f"img{i}"},
                "C": {"strata": {
                    "source": "predictability_weights",
                    "thresholds": rec.DEFAULT_PREDICTABILITY_THRESHOLDS,
                    "strata": {"shared": {
                        "n_positions": 1,
                        "branches": {
                            "own": {"ce": own, "support_log_odds": 1.0},
                            "donor": {"ce": donor, "support_log_odds": 0.0},
                            "zero": {"ce": zero, "support_log_odds": 0.2},
                            "query_only": {"ce": qo, "support_log_odds": 0.3},
                        },
                    }},
                }},
            })
        out = rec._summarize_predictability_strata(records, seed=0, bootstrap_reps=30)
        ep = out["strata"]["shared"]["endpoints"]
        self.assertAlmostEqual(ep["P1_dspec_ce"]["mean"], 1.0)
        self.assertAlmostEqual(ep["P2_dprior_ce"]["mean"], 0.5)
        self.assertAlmostEqual(ep["P2_dprior_query_only_ce"]["mean"], 9.5)
        self.assertAlmostEqual(ep["P1_dspec_support"]["mean"], 1.0)
        self.assertAlmostEqual(ep["P2_dprior_support"]["mean"], 0.8)
        self.assertEqual(ep["P1_dspec_ce"]["clusters"], 3)
        self.assertIsNotNone(ep["P1_dspec_ce"]["mde80"])
        self.assertEqual(out["strata_source"], "predictability_weights")

    def test_load_predictability_manifest(self):
        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / "weights.jsonl"
            p.write_text(
                json.dumps({"id": "a", "positions": [1, 2], "p_cross": [0.2, 0.0],
                            "p_same": [0.0, 0.05]}) + "\n",
                encoding="utf-8",
            )
            loaded = rec.load_predictability_manifest(p)
            self.assertEqual(loaded["weights_by_id"]["a"]["p_same"], [0.0, 0.05])
            self.assertIn("tau_hi_shared", loaded["thresholds"])
            self.assertEqual(len(loaded["sha256"]), 64)
            bad = Path(td) / "bad.jsonl"
            bad.write_text(json.dumps({"id": "a", "positions": [1], "p_cross": [0.1],
                                       "p_same": [0.0, 0.1]}) + "\n", encoding="utf-8")
            with self.assertRaises(ValueError):
                rec.load_predictability_manifest(bad)

    def test_condition_matrix_tiny_structure(self):
        from dev.common.ckpt import build_preset_model

        cfg, model = build_preset_model("tiny", vocab_size=32, device="cpu", seed=7)
        records = [
            {"id": "a", "variant_id": "v1", "subtype": "color",
             "tokens": [1, 2, 3, 4, 0], "target_positions": [1, 2, 3],
             "spans": [
                 {"role": "source_decidable", "positions": [1, 2],
                  "allowed_token_ids": [2, 3], "contradiction_token_ids": [9]},
                 {"role": "query_context", "positions": [3], "allowed_token_ids": [4]},
             ],
             "_img": torch.rand(1, 3, 32, 32, generator=torch.Generator().manual_seed(1))},
            {"id": "b", "variant_id": "v2", "subtype": "object",
             "tokens": [1, 2, 3, 4, 0], "target_positions": [1, 2, 3],
             "spans": [
                 {"role": "source_decidable", "positions": [1, 2],
                  "allowed_token_ids": [2, 3], "contradiction_token_ids": [9]},
                 {"role": "query_context", "positions": [3], "allowed_token_ids": [4]},
             ],
             "_img": torch.rand(1, 3, 32, 32, generator=torch.Generator().manual_seed(2))},
        ]
        decl = {"input_set": "text_query+image_source", "target_modality": "text",
                "target_distribution": "multimodal_conditional_controlled"}
        loader = lambda r: r["_img"]
        out = rec.evaluate_condition_matrix(
            model, cfg,
            {"CM-NP": records, "CM-P": records, "CV-NP": records, "CV-P": records},
            decl, tokenizer=None, image_loader=loader, donor_policy="cyclic",
            seed=0, bootstrap_reps=20,
        )
        cm = out["summary"]["condition_matrix"]
        self.assertEqual(cm["contract"], rec.PREDICTABILITY_GATE_CONTRACT)
        self.assertEqual(set(cm["endpoints"]), set(rec.CONDITION_CELLS))
        self.assertEqual(cm["cells"]["CM-P"]["strata_source"], "roles_fallback")
        self.assertTrue(cm["strata_source_consistent"])
        for cell in rec.CONDITION_CELLS:
            for key in ("P1_dspec_ce", "P2_dprior_ce", "P1_dspec_support", "P2_dprior_support"):
                self.assertIn(key, cm["endpoints"][cell]["shared"])
        self.assertIn("G1_context_shortcut", cm["guards"])
        with self.assertRaises(ValueError):
            rec.evaluate_condition_matrix(
                model, cfg, {"CM-P": records}, decl,
                tokenizer=None, image_loader=loader, donor_policy="cyclic",
            )


if __name__ == "__main__":
    unittest.main()
