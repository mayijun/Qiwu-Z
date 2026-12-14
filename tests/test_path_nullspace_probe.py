"""CPU structural tests for dev/probe_path_nullspace.py."""
import json
import tempfile
import unittest
from pathlib import Path

import torch

from dev.probe_path_nullspace import (
    classify_gradient,
    direction_response,
    finite_difference_jvp,
    linear_map_report,
    run_cpu_structure,
)
from model.representation import LinearSourceReader


class PathNullspaceStructureTests(unittest.TestCase):
    def test_all_real_module_structural_controls(self):
        result = run_cpu_structure()
        failed = [c for c in result["checks"] if not c["passed"]]
        self.assertEqual(failed, [])
        self.assertTrue(result["passed"])
        self.assertEqual(len(result["checks"]), 8)

    def test_gradient_status_distinguishes_frozen_none_zero_and_nonfinite(self):
        x = torch.zeros(2)
        self.assertEqual(classify_gradient(None, requires_grad=False),
                         "frozen_requires_grad_false")
        self.assertEqual(classify_gradient(None, requires_grad=True),
                         "unused_grad_none")
        self.assertEqual(classify_gradient(x, requires_grad=True),
                         "used_exact_zero")
        self.assertEqual(classify_gradient(torch.ones(2), requires_grad=True),
                         "nonzero_finite")
        self.assertEqual(classify_gradient(torch.tensor([float("nan")])),
                         "nonfinite")

    def test_direction_projection_does_not_claim_null_from_orthogonality(self):
        g = torch.zeros(1, 2, 4)
        g[0, 0, 0] = 3.0
        response = direction_response(g, [torch.tensor([0.0, 1.0, 0.0, 0.0]),
                                           torch.tensor([1.0, 0.0, 0.0, 0.0])])
        self.assertAlmostEqual(response["grad_norm"], 3.0)
        orthogonal, aligned = response["directions"]
        self.assertEqual(orthogonal["common_derivative"], 0.0)
        self.assertEqual(orthogonal["row_projected_energy_fraction"], 0.0)
        self.assertAlmostEqual(aligned["row_projected_energy_fraction"], 1.0)

    def test_linear_map_rank_and_linear_reader_jvp(self):
        low = torch.randn(32, 2, dtype=torch.float64) @ torch.randn(2, 8, dtype=torch.float64)
        report = linear_map_report(low)
        self.assertEqual(report["numerical_rank"], 2)
        self.assertEqual(report["structural_or_numerical_nullity"], 6)

        torch.manual_seed(3)
        reader = LinearSourceReader(8).double().eval()
        q = torch.randn(1, 3, 8, dtype=torch.float64)
        source = torch.randn(1, 5, 8, dtype=torch.float64)
        valid = torch.ones(1, 5, dtype=torch.bool)
        direction = torch.randn(8, dtype=torch.float64)
        jvp = finite_difference_jvp(
            reader, (q, source), {"source_valid": valid}, 1, direction,
            eps_rel=1e-4)
        self.assertTrue(jvp["available"], jvp.get("reason"))
        self.assertLess(jvp["relative_jvp_over_input_relative_rms"], 1.0)
        # Source perturbation affects only the pooled source message; q main
        # residual keeps the output response finite and bounded.
        self.assertGreater(jvp["finite_difference_half_change_over_output_norm"], 0.0)


class PathNullspaceTinyCliTests(unittest.TestCase):
    def test_tiny_checkpoint_forward_hooks_and_serialization(self):
        from model import MultimodalJEPA
        from model.config import build_config
        from dev.probe_path_nullspace import main

        cfg = build_config(
            "tiny", dim=16, hidden_dim=16, depth=1, heads=4, image_size=8,
            patch_size=8, text_max_len=4, flow_heads=2, flow_depth=1,
            psi_enabled=False, anchor_frozen=False, cross_mask=False,
            flow_enabled=False, score_enabled=False, token_spectral_weight=0.0,
            escape_loss_weight=0.0, higher_order_weight=0.0,
            gram_anchor_weight=0.0, curriculum_enabled=False,
            pac_enabled=False, sample_contrast_weight=0.0,
            frozen_bank_weight=0.0, native_pool_distill_weight=0.0,
            native_pool_residual_weight=0.0, token_center_anchor_weight=0.0,
            token_frontend_center_anchor_weight=0.0, paired_contrast_weight=0.0)
        model = MultimodalJEPA(cfg, 32)
        with tempfile.TemporaryDirectory() as td:
            ckpt = Path(td) / "tiny.pt"
            eval_pt = Path(td) / "eval.pt"
            output = Path(td) / "audit.json"
            torch.save({"model": model.state_dict(), "cfg": cfg.__dict__,
                        "vocab_size": 32, "step": 1,
                        "tokenizer_meta": {"type": "char", "itos": [str(i) for i in range(32)]}},
                       ckpt)
            torch.save({"images": torch.randint(0, 256, (1, 3, 8, 8), dtype=torch.uint8),
                        "text_ids": torch.tensor([[1, 2, 3, 4]]),
                        "captions": ["tiny"], "meta": {"test": True}}, eval_pt)
            code = main([
                str(ckpt), "--eval-pt", str(eval_pt), "--output", str(output),
                "--samples", "1", "--device", "cpu", "--float32", "--no-autocast",
                "--directions", "2", "--max-calls", "2",
                "--module-pattern", r"txt_from_img$|text_decoder$|shared_online$",
                "--loss-term", "recon_txt_cross", "--jvp-module", r"txt_from_img$",
                "--jvp-input-index", "0", "--jvp-eps", "0.01",
                "--jvp-max-modules", "1"])
            self.assertEqual(code, 0)
            result = json.loads(output.read_text())
            self.assertEqual(len(result["windows"]), 1)
            self.assertIn("total", result["windows"][0]["requested_term_status"])
            reports = result["windows"][0]["losses"]
            self.assertEqual(reports[0]["loss"], "total")
            self.assertTrue(any(a["module"] == "txt_from_img"
                                 for a in reports[0]["activations"]))
            self.assertTrue(any(a["jvp"] and a["jvp"][0]["available"]
                                 for a in reports[0]["activations"]))
            statuses = {p["status"] for p in reports[0]["parameters"]}
            self.assertTrue(statuses <= {
                "frozen_requires_grad_false", "unused_grad_none",
                "used_exact_zero", "nonzero_finite", "nonfinite", "not_watched"})
            self.assertTrue(result["lm_head_rank"])


if __name__ == "__main__":
    unittest.main()
