import tempfile
import unittest

import torch

from model.config import build_config
from model.encoder import (
    SSMBlock,
    SSMBranchReadout,
    SelectiveSSMBlock,
    build_backbone,
)
from model.jepa import MultimodalJEPA


class _FakeAction:
    def __init__(self, dest, options):
        self.dest = dest
        self.option_strings = options


class _FakeParser:
    _actions = [
        _FakeAction("ssm_readout", ["--ssm-readout"]),
        _FakeAction("steps", ["--steps"]),
        _FakeAction("freeze_vision", ["--freeze-vision"]),
    ]


class SSMReadoutTests(unittest.TestCase):
    def test_state_has_no_new_parameters_and_matches_legacy_formula(self):
        torch.manual_seed(282)
        block = SSMBlock(16, mlp_ratio=2, ssm_readout="state").eval()
        self.assertEqual(list(block.readout.parameters()), [])
        x = torch.randn(2, 7, 16)
        valid = torch.tensor([[1, 1, 1, 1, 0, 0, 0], [1, 1, 1, 1, 1, 1, 1]],
                             dtype=torch.bool)
        with torch.no_grad():
            h = block.norm1(x)
            state = block._scan(h, valid=valid)
            expected = x + block.scan_residual_scale * state
            expected = expected + block.mlp(block.norm2(expected))
            actual = block(x, valid=valid)
        torch.testing.assert_close(actual, expected, atol=0.0, rtol=0.0)
    def test_zero_gates_reproduce_state_for_both_scan_backends(self):
        torch.manual_seed(283)
        x = torch.randn(2, 6, 16)
        valid = torch.tensor([[1, 1, 1, 1, 0, 0], [1, 1, 1, 1, 1, 1]],
                             dtype=torch.bool)
        for cls, kwargs in (
            (SSMBlock, {}),
            (SelectiveSSMBlock, {}),
        ):
            with self.subTest(cls=cls.__name__):
                legacy = cls(16, mlp_ratio=2, ssm_readout="state", **kwargs).eval()
                upgraded = cls(16, mlp_ratio=2, ssm_readout="cd_rms", **kwargs).eval()
                missing = upgraded.load_state_dict(legacy.state_dict(), strict=False)
                self.assertFalse(missing.unexpected_keys)
                self.assertTrue(all("readout." in key for key in missing.missing_keys),
                                missing.missing_keys)
                with torch.no_grad():
                    # c=2*sigmoid(0)=1, d=gamma=0: exact old readout.
                    c = 2.0 * torch.sigmoid(upgraded.readout.c_proj(torch.zeros(1, 1, 16)))
                    torch.testing.assert_close(c, torch.ones_like(c), atol=0.0, rtol=0.0)
                    old = legacy(x, valid=valid)
                    new = upgraded(x, valid=valid)
                torch.testing.assert_close(new, old, atol=0.0, rtol=0.0)
    def test_pad_rows_and_all_pad_sequence_are_finite(self):
        readout = SSMBranchReadout(8, "cd_rms")
        state = torch.randn(2, 5, 8)
        local = torch.randn_like(state)
        h = torch.randn_like(state)
        out = readout(state, local, h)
        self.assertTrue(torch.isfinite(out).all())
        block = SSMBlock(8, mlp_ratio=2, ssm_readout="cd_rms").eval()
        x = torch.randn(2, 5, 8)
        valid = torch.tensor([[1, 1, 1, 0, 0], [0, 0, 0, 0, 0]], dtype=torch.bool)
        with torch.no_grad():
            y = block(x, valid=valid)
        self.assertTrue(torch.isfinite(y).all())
    def test_backbone_wires_only_ssm_blocks(self):
        backbone = build_backbone(
            "hybrid", 16, 4, 3, mlp_ratio=2, attn_layers=1,
            ssm_readout="cd_rms")
        self.assertFalse(hasattr(backbone.blocks[0], "readout"))
        for block in backbone.blocks[1:]:
            self.assertEqual(block.readout.kind, "cd_rms")
        with self.assertRaises(ValueError):
            build_config("tiny", ssm_readout="unknown")
    def _cfg(self, readout):
        return build_config(
            "tiny", dim=16, hidden_dim=16, depth=1, heads=4,
            image_size=8, patch_size=8, text_max_len=4, flow_heads=2,
            flow_depth=1, psi_enabled=False, anchor_frozen=False,
            cross_mask=False, flow_enabled=False, score_enabled=False,
            token_spectral_weight=0.0, escape_loss_weight=0.0,
            higher_order_weight=0.0, gram_anchor_weight=0.0,
            curriculum_enabled=False, pac_enabled=False, share_trunk=True,
            encoder='hybrid', trunk_backbone='hybrid', decoder='hybrid',
            core_depth=1, core_attn_layers=0, frontend_depth=1,
            attn_layers=0, ssm_selective=False, ssm_readout=readout)
    def test_resume_guard_rejects_structure_switch(self):
        from training.train import apply_ssm_readout_resume_guard
        cfg = self._cfg("state")
        self.assertEqual(apply_ssm_readout_resume_guard(cfg, None), "state")
        self.assertEqual(apply_ssm_readout_resume_guard(cfg, "state"), "state")
        with self.assertRaises(ValueError):
            apply_ssm_readout_resume_guard(cfg, "cd_rms")

if __name__ == '__main__':
    unittest.main()
