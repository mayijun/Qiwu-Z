"""Tests for generic ckpt_audit probe."""
from __future__ import annotations

import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

import torch

from dev.common import ckpt_audit as ca


class CkptAuditTest(unittest.TestCase):
    def test_pass_and_mismatch(self):
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / "ckpt.pt"
            torch.save({
                "step": 6600,
                "cfg": SimpleNamespace(decoder_source_cross_attn=True,
                                       decoder_cross_attn_source_dot_alpha=1.0,
                                       flag=False),
                "model": {"w": torch.ones(2, 2), "spt.x": torch.tensor([1.0])},
            }, p)
            ok = ca.audit_ckpt(
                p, expect_step=6600,
                expect=["decoder_source_cross_attn=true",
                        "decoder_cross_attn_source_dot_alpha=1.0",
                        "flag=false"],
                require_prefixes=["spt."], require_nonzero_prefixes=["spt."],
                forbid_substrings=["source_dot"])
            self.assertTrue(ok["pass"])
            self.assertEqual(ok["model_total_numel"], 5)
            bad = ca.audit_ckpt(
                p, expect_step=6500, expect=["decoder_source_cross_attn=false"],
                forbid_substrings=["w"])
            self.assertFalse(bad["pass"])
            self.assertFalse(bad["step_ok"])
            self.assertTrue(bad["cfg_mismatch"])
            self.assertFalse(bad["forbidden_ok"])
            no_nonzero = ca.audit_ckpt(
                p, require_prefixes=["spt."], require_nonzero_prefixes=["missing."])
            self.assertFalse(no_nonzero["pass"])
            self.assertFalse(no_nonzero["prefix_ok"])


if __name__ == "__main__":
    unittest.main(verbosity=2)
