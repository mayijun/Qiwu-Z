"""DEV §2.2.106 谱带地板接线测试：默认关闭逐位不变、开启满足 PR≥ρ²、无新参数。"""

import unittest

import torch

from model.config import build_config
from model.jepa import MultimodalJEPA


def _pr_over_d_tokens(z: torch.Tensor) -> float:
    """z: [J,d] → 去中心 PR/d。"""
    c = z.float() - z.float().mean(0, keepdim=True)
    lam = torch.linalg.svdvals(c).pow(2)
    s = float(lam.sum())
    return float(s * s / (lam.pow(2).sum() * c.size(1))) if s > 0 else 0.0


def _cfg(**kw):
    base = dict(dim=16, hidden_dim=16, depth=1, heads=4, image_size=16,
                patch_size=8, text_max_len=6)
    base.update(kw)
    return build_config("tiny", **base)


class SpectralFloorWiringTests(unittest.TestCase):
    def test_default_off_leaves_no_info_attribute(self):
        cfg = _cfg()
        model = MultimodalJEPA(cfg, 32)
        img = torch.randn(1, 3, 16, 16)
        model.image_online(img)
        self.assertFalse(hasattr(model.image_online, "last_spectral_floor_info"))

    def test_enabled_guarantees_pr_floor_and_syncs_target(self):
        rel = 0.25
        cfg = _cfg(token_spectral_floor_rel=rel)
        model = MultimodalJEPA(cfg, 32)
        self.assertAlmostEqual(model.image_online.spectral_floor_rel, rel)
        self.assertAlmostEqual(model.image_target.spectral_floor_rel, rel)
        img = torch.randn(1, 3, 16, 16)
        model.eval()
        with torch.no_grad():
            z, valid = model.image_online(img)
        self.assertTrue(bool(valid.all()))
        pr = _pr_over_d_tokens(z[0])
        self.assertGreaterEqual(pr, rel ** 2 - 1e-5)
        info = model.image_online.last_spectral_floor_info
        self.assertTrue(info["enabled"])
        self.assertGreaterEqual(info["pr_after"], rel ** 2 - 1e-5)

    def test_no_new_parameters_or_buffers(self):
        m0 = MultimodalJEPA(_cfg(), 32)
        m1 = MultimodalJEPA(_cfg(token_spectral_floor_rel=0.25), 32)
        self.assertEqual(set(m0.state_dict()), set(m1.state_dict()))

    def test_invalid_rel_is_rejected(self):
        with self.assertRaises(ValueError):
            _cfg(token_spectral_floor_rel=1.0)
        with self.assertRaises(ValueError):
            _cfg(token_spectral_floor_rel=-0.1)

    def test_forward_losses_still_runs(self):
        cfg = _cfg(token_spectral_floor_rel=0.25)
        model = MultimodalJEPA(cfg, 32)
        model.train()
        img = torch.randn(1, 3, 16, 16)
        txt = torch.tensor([[1, 4, 5, 2, 0, 0]])
        loss, _parts, stats = model(img, txt, pad_id=0, mask_id=10,
                                    step=1, total_steps=10, diagnostics=True)
        self.assertTrue(torch.isfinite(loss))
        if stats:  # 诊断可能被裁剪为空
            keys = [k for k in stats if k.startswith("token_spectral_floor_")]
            self.assertTrue(keys, "开启地板时应写入 token_spectral_floor_* 诊断")


if __name__ == "__main__":
    unittest.main()
