"""DEV §2.2.111 池化谱带接线：默认关闭、开启后 commit/solve/apply 生效。"""

import unittest

import torch

from model.config import build_config
from model.jepa import MultimodalJEPA
from training.losses import sample_pooled


def _cfg(**kw):
    base = dict(dim=16, hidden_dim=16, depth=1, heads=4, image_size=16,
                patch_size=8, text_max_len=6)
    base.update(kw)
    return build_config("tiny", **base)


class PooledBandWiringTests(unittest.TestCase):
    def test_default_off_creates_no_module(self):
        model = MultimodalJEPA(_cfg(), 32)
        self.assertIsNone(model.pooled_spectral_band)
        img = torch.randn(1, 3, 16, 16)
        model.train()
        tokens, valid = model.image_online(img)
        pooled = sample_pooled(model, tokens, valid)
        self.assertTrue(torch.isfinite(pooled).all())

    def test_no_new_state_dict_entries_when_off(self):
        base = MultimodalJEPA(_cfg(), 32)
        self.assertFalse(any(k.startswith("pooled_spectral_band")
                             for k in base.state_dict()))

    def test_enabled_band_solves_and_changes_pooled_output(self):
        cfg = _cfg(pooled_spectral_band_target=0.5, pooled_spectral_band_min_rows=2,
                   pooled_spectral_band_solve_every=1, pooled_spectral_band_ridge_rel=0.0)
        model = MultimodalJEPA(cfg, 32)
        self.assertIsNotNone(model.pooled_spectral_band)
        self.assertTrue(any(k.startswith("pooled_spectral_band")
                            for k in model.state_dict()))
        model.train()
        img = torch.randn(1, 3, 16, 16)
        txt = torch.tensor([[1, 4, 5, 2, 0, 0]])
        loss, _parts, _stats = model(img, txt, pad_id=0, mask_id=10,
                                     step=1, total_steps=10, diagnostics=True)
        self.assertTrue(torch.isfinite(loss))
        # 新进程内第一次 forward 只排队，commit 在 train.py；这里再补一批低秩行，
        # 让目标 0.5 高于当前 PR（否则 t=0，映射为恒等）。
        g = torch.Generator().manual_seed(0)
        base = torch.randn(16, generator=g)
        rows = torch.outer(torch.randn(128, generator=g), base) + 0.01 * torch.randn(128, 16, generator=g)
        model.pooled_spectral_band.observe(rows)
        info = model.commit_pooled_spectral_band(1)
        self.assertTrue(info.get("ready"))
        self.assertGreater(info["t"], 0.0)
        tokens, valid = model.image_online(img)
        pooled = sample_pooled(model, tokens, valid)
        self.assertTrue(torch.isfinite(pooled).all())
        # 与恒等映射的差应非零（谱被收缩）
        raw = torch.nn.functional.normalize(
            (tokens.float() * valid.unsqueeze(-1)).sum(1) / valid.sum(1, keepdim=True).clamp_min(1),
            dim=-1)
        mapped = torch.nn.functional.normalize(pooled, dim=-1)
        self.assertGreater(float((mapped - raw).abs().max()), 1e-4)

    def test_invalid_target_rejected(self):
        with self.assertRaises(ValueError):
            _cfg(pooled_spectral_band_target=1.5)
        with self.assertRaises(ValueError):
            _cfg(pooled_spectral_band_target=-0.1)

    def test_old_ckpt_missing_band_buffers_restores(self):
        """旧 ckpt（无 pooled_spectral_band.*）必须能恢复：它们是运行状态。"""
        model = MultimodalJEPA(_cfg(pooled_spectral_band_target=0.5), 32)
        sd = {k: v for k, v in model.state_dict().items()
              if not k.startswith("pooled_spectral_band")}
        model.load_state_dict_for_restore(sd)   # 不应抛 RuntimeError
        self.assertFalse(bool(model.pooled_spectral_band.ready))

    def test_commit_without_rows_is_safe(self):
        cfg = _cfg(pooled_spectral_band_target=0.5, pooled_spectral_band_min_rows=2,
                   pooled_spectral_band_solve_every=1)
        model = MultimodalJEPA(cfg, 32)
        info = model.commit_pooled_spectral_band(1)
        self.assertFalse(info.get("ready", False))


if __name__ == "__main__":
    unittest.main()
