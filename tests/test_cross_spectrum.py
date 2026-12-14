"""DEV §2.2.93：白化跨模态谱目标 + 跨 step 协方差记忆的单元测试。"""

import unittest

import torch

from model.config import build_config
from model.cross_spectrum import CrossSpectrumMemory
from model.jepa import MultimodalJEPA


def _unit(x):
    return x / x.norm(dim=-1, keepdim=True).clamp_min(1e-6)


class CrossSpectrumMemoryTests(unittest.TestCase):
    def test_not_ready_returns_zero_without_grad(self):
        mem = CrossSpectrumMemory(8, beta=0.5, eps_rel=1e-2, min_rows=4)
        x = torch.randn(4, 8)
        y = torch.randn(4, 8)
        loss, info = mem.loss(x, y)
        self.assertEqual(float(loss), 0.0)
        self.assertFalse(info["ready"])
        loss.backward() if loss.requires_grad else None  # 不抛错即可

    def test_orthogonal_relation_reaches_full_spectrum(self):
        """y = Qx（正交 Q）时白化跨协方差是等距，J 应接近 d（命题 S1/S2）。"""
        torch.manual_seed(0)
        d = 8
        q, _ = torch.linalg.qr(torch.randn(d, d))
        mem = CrossSpectrumMemory(d, beta=0.5, eps_rel=1e-2, min_rows=1)
        for _ in range(400):
            x = torch.randn(64, d)
            y = x @ q.t()
            mem.commit(x, y)
        spec = mem.spectrum()
        self.assertTrue(spec["ready"])
        self.assertGreater(spec["J"], 0.9)
        self.assertLess(float(mem.loss(torch.randn(4, d), torch.randn(4, d))[0]),
                        1.0)

    def test_collapse_gives_minimal_objective(self):
        """两模态一起塌缩到常数：J = rank/d = 1/d，是目标的最小端（命题 S2）。

        秩 1 的表示最多能有一个典范相关为 1，因此 J=1/d 而不是 0；
        "塌缩点最差"因此表现为 J 取**最小**、损失 1-J/d 取最大。
        """
        d = 8
        mem = CrossSpectrumMemory(d, beta=0.5, eps_rel=1e-2, min_rows=1)
        const = torch.ones(32, d)
        for _ in range(50):
            mem.commit(const, const)
        spec = mem.spectrum()
        self.assertLessEqual(spec["J"], 1.0 / d + 1e-3)
        self.assertGreater(float(mem.loss(const, const)[0]), 0.8)  # 1 - 1/d

    def test_common_mode_only_has_no_cross_signal(self):
        """两模态共享大共模、样本特异部分独立：中心化后 J 应小。

        不中心化的实现会把共模当成 rank-1 对齐，J≈1/d；中心化后
        （数学 §2.2.93 的 x,y）只剩独立噪声的伪相关，J 远小于 1/d。
        """
        torch.manual_seed(3)
        d = 8
        common = torch.randn(d)
        mem = CrossSpectrumMemory(d, beta=0.005, eps_rel=1e-2, min_rows=1)
        for _ in range(200):
            x = common + 0.01 * torch.randn(16, d)
            y = common + 0.01 * torch.randn(16, d)
            mem.commit(x, y)
        spec = mem.spectrum()
        self.assertLess(spec["J"], 0.05)

    def test_gradient_flows_to_current_features_only(self):
        mem = CrossSpectrumMemory(8, beta=0.5, eps_rel=1e-2, min_rows=1)
        torch.manual_seed(1)
        for _ in range(32):
            mem.commit(torch.randn(16, 8), torch.randn(16, 8))
        x = torch.randn(4, 8, requires_grad=True)
        y = torch.randn(4, 8, requires_grad=True)
        loss, info = mem.loss(x, y)
        self.assertTrue(info["ready"])
        loss.backward()
        self.assertIsNotNone(x.grad)
        self.assertGreater(float(x.grad.abs().sum()), 0.0)
        self.assertGreater(float(y.grad.abs().sum()), 0.0)

    def test_commit_updates_ema_and_counter(self):
        mem = CrossSpectrumMemory(8, beta=0.25, eps_rel=1e-2, min_rows=2)
        x = torch.randn(4, 8)
        y = torch.randn(4, 8)
        rows = mem.commit(x, y)
        self.assertEqual(rows, 4)
        self.assertEqual(int(mem.seen), 1)
        # 首次提交时 warmup 让 beta_eff=1：μ=本步均值，协方差是**中心化**外积均值。
        want = ((x - x.mean(0)).t() @ (x - x.mean(0))) / 4.0
        self.assertTrue(torch.allclose(mem.sigma_xx, want, atol=1e-6))
        self.assertTrue(torch.allclose(mem.mu_x, x.mean(0), atol=1e-6))
        mem.commit(x, y)  # 第二次：beta_eff = 0.5（max(0.25, 1/2)）
        want2 = 0.5 * want + 0.5 * want
        self.assertTrue(torch.allclose(mem.sigma_xx, want2, atol=1e-6))

    def test_valid_mask_filters_rows(self):
        mem = CrossSpectrumMemory(8, beta=0.5, eps_rel=1e-2, min_rows=1)
        x = torch.randn(4, 8)
        y = torch.randn(4, 8)
        mask = torch.tensor([True, False, True, False])
        loss, info = mem.loss(x, y, mask)
        self.assertEqual(info["rows"], 2)
        rows = mem.commit(x, y, mask)
        self.assertEqual(rows, 2)

    def test_rejects_bad_shapes_and_hyperparams(self):
        with self.assertRaises(ValueError):
            CrossSpectrumMemory(0)
        with self.assertRaises(ValueError):
            CrossSpectrumMemory(4, beta=0.0)
        with self.assertRaises(ValueError):
            CrossSpectrumMemory(4, eps_rel=1.0)
        mem = CrossSpectrumMemory(4)
        with self.assertRaises(ValueError):
            mem.loss(torch.randn(3, 4), torch.randn(4, 4))
        with self.assertRaises(ValueError):
            mem.loss(torch.randn(3, 4), torch.randn(3, 4), torch.ones(4, dtype=torch.bool))


class CrossSpectrumModelTests(unittest.TestCase):
    def _cfg(self, **kw):
        base = dict(dim=8, hidden_dim=8, depth=1, heads=2, image_size=16,
                    patch_size=8, text_max_len=8, flow_heads=2, flow_depth=1,
                    psi_enabled=False, anchor_frozen=False, flow_enabled=False,
                    score_enabled=False, token_spectral_weight=0.0,
                    escape_loss_weight=0.0, higher_order_weight=0.0,
                    gram_anchor_weight=0.0, curriculum_enabled=False,
                    pac_enabled=False, cross_mask=False,
                    sample_contrast_weight=0.0)
        base.update(kw)
        return build_config("tiny", **base)

    def test_default_off_creates_no_module(self):
        cfg = self._cfg()
        model = MultimodalJEPA(cfg, 32)
        self.assertIsNone(model.cross_spectrum)
        self.assertFalse(any("cross_spectrum" in k for k in model.state_dict()))

    def test_enabled_module_roundtrips_state(self):
        cfg = self._cfg(cross_spectrum_weight=0.1)
        model = MultimodalJEPA(cfg, 32)
        self.assertIsNotNone(model.cross_spectrum)
        sd = model.state_dict()
        self.assertIn("cross_spectrum.sigma_xx", sd)
        self.assertIn("cross_spectrum.seen", sd)
        dst = MultimodalJEPA(cfg, 32)
        dst.load_state_dict_for_restore(sd, strict=False)
        self.assertTrue(torch.equal(dst.cross_spectrum.sigma_xy,
                                    model.cross_spectrum.sigma_xy))

    def test_config_rejects_bad_values(self):
        with self.assertRaises(ValueError):
            self._cfg(cross_spectrum_weight=-0.1)
        with self.assertRaises(ValueError):
            self._cfg(cross_spectrum_weight=0.1, cross_spectrum_beta=0.0)
        with self.assertRaises(ValueError):
            self._cfg(cross_spectrum_weight=0.1, cross_spectrum_eps_rel=1.5)
        with self.assertRaises(ValueError):
            self._cfg(cross_spectrum_weight=0.1, cross_spectrum_min_rows=0)


class CrossSpectrumTrainingTests(unittest.TestCase):
    """B=1/g=4 的 pending/commit 时序与损失接线。"""

    def _model(self, **overrides):
        cfg = build_config(
            "tiny", image_size=16, patch_size=8, text_max_len=8, heads=2, dim=8,
            hidden_dim=8, depth=1, core_depth=1, core_attn_layers=1,
            share_trunk=True, anchor_frozen=False, flow_enabled=False,
            score_enabled=False, psi_enabled=False, curriculum_enabled=False,
            **overrides)
        model = MultimodalJEPA(cfg, 32)
        model.train()
        return cfg, model

    def _batch(self):
        return (torch.randn(1, 3, 16, 16),
                torch.tensor([[2, 5, 6, 7, 3, 0, 0, 0]]))

    def test_pending_then_commit_enables_objective(self):
        # min_rows 计的是**提交次数**（每个 optimizer step 提交一次），不是行数。
        cfg, model = self._model(cross_spectrum_weight=0.1,
                                 cross_spectrum_min_rows=2)
        opt = torch.optim.SGD([p for p in model.parameters() if p.requires_grad],
                              lr=0.01)

        def step_cycle(step):
            readies, losses = [], []
            for _ in range(4):
                img, ids = self._batch()
                total, parts, stats = model(
                    img, ids, pad_id=0, mask_id=4, step=step,
                    total_steps=10, diagnostics=True)
                self.assertTrue(torch.isfinite(total))
                self.assertTrue(torch.isfinite(parts["cross_spectrum"]))
                readies.append(bool(stats["cross_spectrum_ready"]))
                losses.append(float(parts["cross_spectrum"]))
                (total / 4).backward()
            self.assertEqual(len(model._cross_spectrum_pending), 4)
            opt.step()
            opt.zero_grad(set_to_none=True)
            model.commit_cross_spectrum()
            self.assertEqual(len(model._cross_spectrum_pending), 0)
            return readies, losses

        r1, l1 = step_cycle(1)
        self.assertEqual(r1, [False] * 4)      # 未就绪：目标项恒 0，不产生梯度
        self.assertEqual(l1, [0.0] * 4)
        self.assertEqual(int(model.cross_spectrum.seen), 1)

        r2, _ = step_cycle(2)
        self.assertEqual(r2, [False] * 4)      # 仍需第二次提交才就绪
        self.assertEqual(int(model.cross_spectrum.seen), 2)

        img, ids = self._batch()
        total, parts, stats = model(img, ids, pad_id=0, mask_id=4,
                                    step=3, total_steps=10, diagnostics=True)
        self.assertTrue(bool(stats["cross_spectrum_ready"]))
        # 有限样本 + 相对谱下限时 J 可略超 1（损失为负），只要求有限且量级可控。
        self.assertTrue(torch.isfinite(parts["cross_spectrum"]))
        self.assertLess(abs(float(parts["cross_spectrum"])), 10.0)
        total.backward()
        for name in ("sigma_xx", "sigma_xy", "sigma_yy"):
            self.assertIsNone(getattr(model.cross_spectrum, name).grad)


if __name__ == "__main__":
    unittest.main()
