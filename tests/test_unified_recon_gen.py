import unittest

import torch

from model.config import build_config
from model import MultimodalJEPA
from training.losses import unified_gen_weights


class UnifiedGenSchedulerTests(unittest.TestCase):
    """DEV §2.2.75 权重调度的有限代数边界（对齐 Lean UnifiedReconGen U1/U3）。"""

    def _cfg(self):
        cfg = build_config("tiny")
        cfg.unified_gen_curriculum = True
        cfg.gen_ramp_start = 0.55
        cfg.gen_ramp_end = 0.85
        cfg.source_gate_max_frac = 0.9
        return cfg

    def test_disabled_is_identity(self):
        cfg = build_config("tiny")
        self.assertFalse(cfg.unified_gen_curriculum)
        self.assertEqual(unified_gen_weights(0, 100, cfg), (1.0, 1.0, True))

    def test_before_ramp_cross_and_gen_closed(self):
        cfg = self._cfg()
        self.assertEqual(unified_gen_weights(10, 100, cfg), (0.0, 0.0, False))

    def test_cross_opens_before_generation(self):
        cfg = self._cfg()
        w_cross, w_gen, gate = unified_gen_weights(70, 100, cfg)
        self.assertAlmostEqual(w_cross, 0.5)
        self.assertEqual(w_gen, 0.0)
        self.assertFalse(gate)

    def test_gate_passed_opens_generation(self):
        cfg = self._cfg()
        w_cross, w_gen, gate = unified_gen_weights(70, 100, cfg, source_gate=True)
        self.assertAlmostEqual(w_gen, w_cross)
        self.assertTrue(gate)

    def test_forward_progress_at_max_frac(self):
        cfg = self._cfg()
        self.assertEqual(unified_gen_weights(90, 100, cfg, source_gate=False), (1.0, 1.0, True))

    def test_degenerate_ramp_is_full(self):
        cfg = self._cfg()
        cfg.gen_ramp_end = cfg.gen_ramp_start
        self.assertEqual(unified_gen_weights(10, 100, cfg, source_gate=True)[:2], (1.0, 1.0))


class UnifiedGenWiringTests(unittest.TestCase):
    """cfg.source_gate_value 必须真的经 model(...) 传入 forward_losses（只缩放 w_gen）。"""

    def test_cfg_gate_scales_generation_only(self):
        cfg = build_config("tiny")
        cfg.unified_gen_curriculum = True
        model = MultimodalJEPA(cfg, 11)
        model.eval()
        img = torch.randn(1, 3, cfg.image_size, cfg.image_size)
        txt = torch.tensor([[1, 2, 3, 4, 5, 6, 0, 0]])

        def contrib():
            torch.manual_seed(0)
            with torch.no_grad():
                out = model(img, txt, pad_id=0, mask_id=10, step=70,
                            total_steps=100, diagnostics=False,
                            return_contrib=True)
            return out

        _, _, _, closed = contrib()
        cfg.source_gate_value = True
        _, _, _, opened = contrib()
        # w_gen 只缩放生成项：门闭合时生成贡献精确为 0，开门后非零。
        self.assertEqual(float(closed["loss_contrib_psi_gen"]), 0.0)
        self.assertNotEqual(float(opened["loss_contrib_psi_gen"]), 0.0)
        # 等同模态路径不受 gate 影响。
        self.assertAlmostEqual(float(closed["loss_contrib_jepa"]),
                               float(opened["loss_contrib_jepa"]), places=6)


if __name__ == "__main__":
    unittest.main()
