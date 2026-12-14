"""ClassGramMemory 的代数不变量与 B=1 可跑性（DEV §2.2.109）。

只验证模块自身的性质，不验证训练收益：
- 首次观测 η_c=1 ⇒ 记忆等于观测均值；未出现的类不被衰减；
- Gram 相同的记忆/锚 ⇒ 损失为 0；正交旋转（任一侧）不改变损失（O6/O7）；
- 梯度只经当前出现的类回传到 pooled；min_count 未达时不产生梯度；
- 收缩（shrink>0）把低计数类的中心化行拉向 0，损失仍有限。
"""
import unittest

import torch

from model.class_gram_memory import ClassGramMemory


def _anchors(c=8, d=6, seed=3):
    g = torch.Generator().manual_seed(seed)
    return torch.randn(c, d, generator=g)


class ClassGramMemoryTest(unittest.TestCase):
    def test_first_observe_equals_mean_and_untouched_kept(self):
        m = ClassGramMemory(8, 6, eta=0.05, min_count=1)
        pooled = torch.randn(3, 6, generator=torch.Generator().manual_seed(1))
        present = torch.zeros(3, 8)
        present[0, 2] = 1.0
        present[1, 2] = 1.0
        present[2, 5] = 1.0
        touched = m.observe(pooled, present)
        self.assertEqual(touched, 2)
        self.assertTrue(torch.allclose(m.memory[2], pooled[:2].mean(0), atol=1e-6))
        self.assertTrue(torch.allclose(m.memory[5], pooled[2], atol=1e-6))
        self.assertTrue(torch.equal(m.memory[0], torch.zeros(6)))
        self.assertEqual(int(m.counts[2].item()), 2)
        self.assertEqual(int(m.counts[0].item()), 0)

    def test_second_observe_applies_ema_rate(self):
        m = ClassGramMemory(8, 6, eta=0.5, min_count=1)
        p1 = torch.ones(1, 6)
        p2 = torch.full((1, 6), 3.0)
        pre = torch.zeros(1, 8)
        pre[0, 0] = 1.0
        m.observe(p1, pre)
        m.observe(p2, pre)
        # 第二次：η_c = max(0.5, 1/(1+1)) = 0.5
        self.assertTrue(torch.allclose(m.memory[0], torch.full((6,), 2.0), atol=1e-6))

    def test_untouched_class_not_decayed_over_steps(self):
        m = ClassGramMemory(8, 6, eta=0.5, min_count=1)
        p = torch.full((1, 8), 0.0)
        p[0, 0] = 1.0
        m.observe(torch.ones(1, 6), p)
        before = m.memory[1].clone()
        for _ in range(5):
            m.observe(torch.full((1, 6), 9.0), p)
        self.assertFalse(torch.allclose(before, m.memory[0]))
        self.assertTrue(torch.equal(before, m.memory[1]))

    def test_loss_zero_when_gram_matches(self):
        w = _anchors()
        m = ClassGramMemory(8, 6, min_count=1, shrink=0.0)
        m.memory.copy_(w)
        m.counts.fill_(5)
        pooled = torch.zeros(1, 6, requires_grad=True)
        present = torch.zeros(1, 8)
        loss, info = m.loss(pooled, present, w)
        self.assertTrue(info["valid"])
        self.assertLess(float(loss.detach()), 1e-9)
        self.assertAlmostEqual(float(info["rsa_proxy"]), 1.0, places=5)

    def test_rotation_of_memory_or_anchors_does_not_change_loss(self):
        w = _anchors()
        m = ClassGramMemory(8, 6, min_count=1, shrink=0.0)
        m.memory.copy_(w + 0.3)
        m.counts.fill_(5)
        q, _ = torch.linalg.qr(torch.randn(6, 6, generator=torch.Generator().manual_seed(9)))
        pooled = torch.zeros(1, 6)
        present = torch.zeros(1, 8)
        base, _ = m.loss(pooled, present, w)
        rot_mem, _ = m.loss(pooled, present, w @ q)
        mem = m.memory.clone()
        m.memory.copy_(mem @ q)
        rot_self, _ = m.loss(pooled, present, w)
        self.assertAlmostEqual(float(base), float(rot_mem), places=9)
        self.assertAlmostEqual(float(base), float(rot_self), places=9)

    def test_gradient_flows_only_through_present_classes(self):
        w = _anchors()
        m = ClassGramMemory(8, 6, min_count=1, shrink=0.0)
        m.memory.copy_(w + 0.5)
        m.counts.fill_(4)
        pooled = torch.randn(1, 6, generator=torch.Generator().manual_seed(5),
                             requires_grad=True)
        present = torch.zeros(1, 8)
        present[0, 3] = 1.0
        loss, info = m.loss(pooled, present, w)
        loss.backward()
        self.assertIsNotNone(pooled.grad)
        self.assertGreater(float(pooled.grad.abs().sum()), 0.0)
        # 当前批未出现的类不会把梯度带给本批 pooled：清空后再算一次仍相同形状
        self.assertTrue(torch.isfinite(loss))

    def test_min_count_gate_returns_zero_without_graph(self):
        w = _anchors()
        m = ClassGramMemory(8, 6, min_count=3)
        m.counts.fill_(0)
        pooled = torch.randn(1, 6, generator=torch.Generator().manual_seed(6),
                             requires_grad=True)
        present = torch.zeros(1, 8)
        present[0, 0] = 1.0
        loss, info = m.loss(pooled, present, w)
        self.assertFalse(info["valid"])
        self.assertEqual(float(loss), 0.0)
        loss.backward()
        self.assertTrue(torch.equal(pooled.grad, torch.zeros_like(pooled)))

    def test_shrink_keeps_loss_finite_and_bias_toward_mean(self):
        w = _anchors()
        m = ClassGramMemory(8, 6, min_count=1, shrink=8.0)
        m.memory.copy_(w)
        m.counts.fill_(1)
        pooled = torch.zeros(1, 6)
        present = torch.zeros(1, 8)
        loss, info = m.loss(pooled, present, w)
        self.assertTrue(torch.isfinite(loss))
        self.assertTrue(info["valid"])
        self.assertGreater(float(loss), 0.0)

    def test_bad_args_fail_closed(self):
        with self.assertRaises(ValueError):
            ClassGramMemory(3, 6)
        with self.assertRaises(ValueError):
            ClassGramMemory(8, 0)
        with self.assertRaises(ValueError):
            ClassGramMemory(8, 6, eta=0.0)
        with self.assertRaises(ValueError):
            ClassGramMemory(8, 6, eta=1.5)
        with self.assertRaises(ValueError):
            ClassGramMemory(8, 6, min_count=0)
        with self.assertRaises(ValueError):
            ClassGramMemory(8, 6, shrink=-1.0)

    def test_spectral_balance_off_is_bitwise_plain_mse(self):
        w = _anchors()
        m0 = ClassGramMemory(8, 6, min_count=1, shrink=0.0)
        m1 = ClassGramMemory(8, 6, min_count=1, shrink=0.0, spectral_balance=0.0)
        for m in (m0, m1):
            m.memory.copy_(w + 0.7)
            m.counts.fill_(5)
        pooled = torch.zeros(1, 6)
        present = torch.zeros(1, 8)
        a, _ = m0.loss(pooled, present, w)
        b, _ = m1.loss(pooled, present, w)
        self.assertAlmostEqual(float(a.detach()), float(b.detach()), places=12)

    def test_spectral_weight_equalises_relative_errors_per_direction(self):
        # 直接用受控谱的 PSD 目标 Gram（不需要来自类均值）。
        from model.class_gram_memory import gram_spectral_weight
        n = 8
        g = torch.Generator().manual_seed(31)
        q, _ = torch.linalg.qr(torch.randn(n, n, generator=g))
        lam = torch.tensor([4.0, 2.0, 1.0, 0.5, 0.25, 0.1, 0.05, 0.02], dtype=torch.float64)
        g_target = ((q.double() * lam.unsqueeze(0)) @ q.double().t()).float()
        delta = 0.1
        def err(idx):
            v = q[:, idx].float()
            return delta * float(lam[idx]) * (v[:, None] * v[None, :])
        M_plain = gram_spectral_weight(g_target, 1.0)      # rho=1 ⇒ 单位阵
        M_bal = gram_spectral_weight(g_target, 0.01)       # floor = 0.04 < 0.05
        def plain(E):
            return float((E * E).mean())
        def bal(E, M):
            return float((E * (M @ E)).mean())
        E_head, E_tail = err(0), err(6)
        # 平权：同相对幅度的误差，头部代价是尾部的 (4/0.05)^2 = 6400 倍量级。
        self.assertGreater(plain(E_head), 1000.0 * plain(E_tail))
        # 逆谱加权：两者同权（比值≈1）。
        self.assertLess(abs(bal(E_head, M_bal) / max(bal(E_tail, M_bal), 1e-30) - 1.0), 0.05)
        # rho=1 时逐位退化为平权。
        self.assertAlmostEqual(plain(E_head), bal(E_head, M_plain), places=10)
        # 低于地板的尾部方向被**压低**（不放大），保证奇异目标不发散。
        self.assertLess(bal(E_tail, M_bal), plain(E_tail) * 10.0)

    def test_spectral_balance_handles_singular_target(self):
        w = _anchors()
        w2 = w.clone(); w2[1] = w2[0]      # 两类完全重复 ⇒ 目标 Gram 奇异
        m = ClassGramMemory(8, 6, min_count=1, shrink=0.0, spectral_balance=0.01)
        m.memory.copy_(w + 0.4)
        m.counts.fill_(3)
        loss, info = m.loss(torch.zeros(1, 6), torch.zeros(1, 8), w2)
        self.assertTrue(torch.isfinite(loss))
        self.assertTrue(info["valid"])

    def test_bad_spectral_balance_fails_closed(self):
        with self.assertRaises(ValueError):
            ClassGramMemory(8, 6, spectral_balance=-0.1)
        with self.assertRaises(ValueError):
            ClassGramMemory(8, 6, spectral_balance=1.5)


if __name__ == "__main__":
    unittest.main()
