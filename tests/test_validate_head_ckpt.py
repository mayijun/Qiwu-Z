"""C304 controls for the read-only head checkpoint audit."""
import unittest

import torch

from dev.validate_head_ckpt import head_report, head_weights, same_map
from model.config import build_config
from model.jepa import MultimodalJEPA


def _cfg(**overrides):
    values = dict(dim=8, hidden_dim=16, depth=1, heads=4, image_size=16, patch_size=8,
                  text_max_len=8, flow_heads=2, flow_depth=1, psi_enabled=False,
                  anchor_frozen=True, cross_mask=False, flow_enabled=False,
                  score_enabled=False, token_spectral_weight=0.0,
                  escape_loss_weight=0.0, higher_order_weight=0.0,
                  gram_anchor_weight=0.0, curriculum_enabled=False, pac_enabled=False,
                  token_center_anchor_weight=0.0, freeze_frontend_txt=False,
                  freeze_frontend_img=False, block_mask=False,
                  share_trunk=False, text_head_lowrank_rank=16)
    values.update(overrides)
    return build_config("tiny", **values)


def _blob(model, cfg):
    return {"model": model.state_dict_for_save(), "cfg": cfg.__dict__, "vocab_size": 32}


class HeadAuditTests(unittest.TestCase):
    def test_dense_zero_delta_reports_full_rank_and_zero_residual(self):
        cfg = _cfg(text_head_dense_residual=True)
        report = head_report(_blob(MultimodalJEPA(cfg, 32), cfg))
        self.assertEqual(report["head_kind"], "dense")
        self.assertTrue(report["cfg_dense_residual"])
        self.assertFalse(report["migration_required"])
        self.assertEqual(report["shape"], [8, 16])
        self.assertEqual(report["rank"], 8)
        self.assertAlmostEqual(report["analytic_null"], 0.5, places=12)
        self.assertEqual(report["delta_over_base"], 0.0)
        self.assertLess(report["base_orthonormality_error"], 1e-5)

    def test_lowrank_ckpt_requires_migration_and_matches_dense_map(self):
        low_cfg = _cfg(text_head_dense_residual=False)
        low = MultimodalJEPA(low_cfg, 32)
        low_blob = _blob(low, low_cfg)
        report = head_report(low_blob)
        self.assertEqual(report["head_kind"], "lowrank")
        self.assertFalse(report["migration_required"])
        dense_cfg = _cfg(text_head_dense_residual=True)
        dense = MultimodalJEPA(dense_cfg, 32)
        dense_blob = _blob(dense, dense_cfg)
        got = head_report({**low_blob, "cfg": dense_cfg.__dict__})
        self.assertEqual(got["head_kind"], "lowrank")
        self.assertTrue(got["migration_required"])
        self.assertTrue(same_map(dense_blob, low_blob)["same_map"])

    def test_nonzero_delta_is_reported_in_the_residual_ratio(self):
        cfg = _cfg(text_head_dense_residual=True)
        model = MultimodalJEPA(cfg, 32)
        with torch.no_grad():
            model.text_online.head.delta.normal_(std=0.01)
        report = head_report(_blob(model, cfg))
        self.assertGreater(report["delta_over_base"], 0.0)
        self.assertEqual(report["rank"], 8)
        weights = head_weights(_blob(model, cfg))
        self.assertEqual(weights["kind"], "dense")
        torch.testing.assert_close(
            weights["W"], (weights["base"].double() + weights["delta"]).float().double())


if __name__ == "__main__":
    unittest.main()
