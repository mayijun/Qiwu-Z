"""DEV §2.2.101：无标签正交跨模态桥（矩记忆 + Procrustes 旋转）单元测试。"""

import unittest

import torch

from model.cross_modal_bridge import CrossModalBridge


def _paired(n=512, d=16, seed=0, noise=0.05):
    """共享信号 s、两模态各自私有 nuisance，再各过一个随机正交基。"""
    g = torch.Generator().manual_seed(seed)
    qx, _ = torch.linalg.qr(torch.randn(d, d, generator=g))
    qy, _ = torch.linalg.qr(torch.randn(d, d, generator=g))
    s = torch.randn(n, d, generator=g)
    nx = noise * torch.randn(n, d, generator=g)
    ny = noise * torch.randn(n, d, generator=g)
    return s @ qx + nx, s @ qy + ny


class CrossModalBridgeTests(unittest.TestCase):
    def test_observe_matches_plain_moments(self):
        b = CrossModalBridge(8, beta=0.0, min_rows=1000, solve_every=1)
        x = torch.randn(32, 8)
        y = torch.randn(32, 8)
        b.observe(x, y)
        self.assertAlmostEqual(float(b.rows), 32.0)
        self.assertLess(float((b.mu_x - x.mean(0)).abs().max()), 1e-6)
        self.assertLess(float((b.m_xx - (x.t() @ x) / 32).abs().max()), 1e-6)
        self.assertLess(float((b.m_xy - (x.t() @ y) / 32).abs().max()), 1e-6)
        # 未就绪时 apply 是恒等
        self.assertLess(float((b.apply(x) - x).abs().max()), 1e-7)
        self.assertFalse(bool(b.ready))

    def test_valid_mask_excludes_rows(self):
        b = CrossModalBridge(4, beta=0.0, min_rows=1000, solve_every=1)
        x = torch.tensor([[1.0, 2.0, 3.0, 4.0], [9.0, 9.0, 9.0, 9.0]])
        y = torch.tensor([[1.0, 0.0, 0.0, 0.0], [9.0, 9.0, 9.0, 9.0]])
        b.observe(x, y, valid=torch.tensor([True, False]))
        self.assertEqual(int(b.rows), 1)
        self.assertLess(float((b.mu_x - x[0]).abs().max()), 1e-6)

    def test_rotation_is_orthogonal_and_isometric(self):
        x, y = _paired(seed=1)
        b = CrossModalBridge(16, beta=0.0, min_rows=8, solve_every=1)
        b.observe(x, y)
        info = b.solve()
        self.assertTrue(info["ready"])
        self.assertLess(info["ortho_defect"], 1e-5)
        r = b.rotation
        self.assertLess(float((r.t() @ r - torch.eye(16)).abs().max()), 1e-5)
        out = b.apply(x)
        # 范数与谱守恒（正交映射，不可能塌缩或放大）
        self.assertLess(float((out.norm(dim=1) - b.center_image(x).norm(dim=1)).abs().max()), 1e-5)
        s_before = torch.linalg.svdvals(b.center_image(x))
        s_after = torch.linalg.svdvals(out)
        self.assertLess(float((s_before - s_after).abs().max()), 1e-4)
        self.assertGreater(info["rho"], 0.5)  # 强共享信号
        self.assertLessEqual(info["rho"], 1.0)

    def test_bridge_reduces_paired_residual(self):
        x, y = _paired(seed=2, noise=0.05)
        b = CrossModalBridge(16, beta=0.0, min_rows=8, solve_every=1)
        b.observe(x, y)
        b.solve()
        ident = (b.center_image(x) - b.center_text(y)).norm()
        bridged = (b.apply(x) - b.center_text(y)).norm()
        self.assertLess(float(bridged), 0.5 * float(ident))

    def test_fixed_anchor_readout_improves(self):
        """固定锚（只用文本侧拟合）读图像：桥后必须显著高于桥前。"""
        x, y = _paired(n=1024, d=16, seed=3, noise=0.05)
        train = slice(0, 512)
        test = slice(512, 1024)
        # 类锚：把文本特征按第一主方向分 4 组当"类"，只用文本侧标签拟合类均值。
        proj = torch.linalg.svd(y[train] - y[train].mean(0), full_matrices=False)[2][0]
        labels = torch.quantile(y[train] @ proj, torch.tensor([0.25, 0.5, 0.75]))
        gold = torch.bucketize(y @ proj, labels)
        anchor = torch.zeros(4, 16)
        for c in range(4):
            m = gold[train] == c
            anchor[c] = y[train][m].mean(0)

        def macro(feat):
            feat = feat[test]
            g = gold[test]
            lg = (torch.nn.functional.normalize(feat, dim=-1)
                  @ torch.nn.functional.normalize(anchor, dim=-1).t())
            pred = lg.argmax(1)
            return float(torch.stack([(pred[g == c] == c).float().mean()
                                      for c in range(4)]).mean())

        b = CrossModalBridge(16, beta=0.0, min_rows=8, solve_every=1)
        b.observe(x[train], y[train])
        b.solve()
        before = macro(b.center_image(x))
        after = macro(b.apply(x))
        self.assertGreater(after, before + 0.05)

    def test_shuffled_pairs_give_no_alignment(self):
        """零假设：配对被打乱时旋转不携带对应关系，rho 应显著下降。"""
        x, y = _paired(seed=4)
        g = torch.Generator().manual_seed(0)
        y_null = y[torch.randperm(y.size(0), generator=g)]
        b0 = CrossModalBridge(16, beta=0.0, min_rows=8, solve_every=1)
        b0.observe(x, y)
        rho_true = b0.solve()["rho"]
        b1 = CrossModalBridge(16, beta=0.0, min_rows=8, solve_every=1)
        b1.observe(x, y_null)
        rho_null = b1.solve()["rho"]
        self.assertLess(rho_null, 0.5 * rho_true)

    def test_should_solve_respects_schedule_and_min_rows(self):
        b = CrossModalBridge(4, beta=0.0, min_rows=16, solve_every=5)
        b.observe(torch.randn(8, 4), torch.randn(8, 4))
        self.assertFalse(b.should_solve(5))   # 行数不足
        b.observe(torch.randn(8, 4), torch.randn(8, 4))
        self.assertFalse(b.should_solve(3))   # 未到周期
        self.assertTrue(b.should_solve(5))    # 到周期
        b.solve()
        self.assertFalse(b.should_solve(7))
        self.assertTrue(b.should_solve(10))

    def test_buffers_roundtrip_in_state_dict(self):
        b = CrossModalBridge(4, beta=0.0, min_rows=2, solve_every=1)
        x, y = _paired(n=64, d=4, seed=5)
        b.observe(x, y)
        b.solve()
        c = CrossModalBridge(4, beta=0.0, min_rows=2, solve_every=1)
        c.load_state_dict(b.state_dict())
        self.assertTrue(bool(c.ready))
        self.assertLess(float((c.rotation - b.rotation).abs().max()), 1e-7)
        self.assertLess(float((c.apply(x) - b.apply(x)).abs().max()), 1e-7)

    def test_constructed_rotation_is_identity(self):
        b = CrossModalBridge(4)
        self.assertLessEqual(float((b.rotation - torch.eye(4)).abs().max()), 0.0)
        self.assertEqual(int(b.solves), 0)


class ReadoutInterfaceTests(unittest.TestCase):
    """§2.2.101 的读出接口钩子：中心化 / 图像映射必须可选且默认逐位不变。"""

    def _inputs(self, seed=0):
        g = torch.Generator().manual_seed(seed)
        b, k, d = 4, 6, 8
        head = torch.nn.Linear(d, k, bias=False)
        img = torch.randn(b, 5, d, generator=g, requires_grad=True)
        txt = torch.randn(b, 5, d, generator=g, requires_grad=True)
        valid = torch.ones(b, 5, dtype=torch.bool)
        ids = torch.tensor([1, 2, 3, 4, 5, 6])
        txt_ids = torch.zeros(b, 5, dtype=torch.long)
        txt_ids[:, 0] = torch.tensor([1, 2, 3, 4])  # 每行一个词表词
        return head, img, txt, valid, txt_ids, ids

    def _loss(self, head, img, txt, valid, txt_ids, ids, **kw):
        from model.shared_concept import shared_concept_loss
        return shared_concept_loss(
            head, img, txt, valid, valid, txt_ids, ids,
            tau=0.07, image_weight=1.0, text_weight=0.0, **kw)

    def test_default_is_bit_identical(self):
        head, img, txt, valid, txt_ids, ids = self._inputs()
        a = self._loss(head, img, txt, valid, txt_ids, ids)
        b = self._loss(head, img, txt, valid, txt_ids, ids,
                       center=None, center_text=None, image_map=None)
        self.assertEqual(float(a[0]), float(b[0]))
        self.assertEqual(float(a[1]), float(b[1]))

    def test_center_matches_manual_shift(self):
        head, img, txt, valid, txt_ids, ids = self._inputs(seed=1)
        c = img.detach().mean(dim=(0, 1))
        with_center = self._loss(head, img, txt, valid, txt_ids, ids, center=c)
        # 手工把输入整体平移后按旧路径算，应与给 center 等价
        shifted = (img - c).detach().requires_grad_(True)
        _loss_shifted = self._loss(head, shifted, txt, valid, txt_ids, ids)
        self.assertLess(abs(float(with_center[0]) - float(_loss_shifted[0])), 1e-5)

    def test_image_map_receives_pooled_and_keeps_grad(self):
        head, img, txt, valid, txt_ids, ids = self._inputs(seed=2)
        seen = {}

        def mapper(x):
            seen["shape"] = tuple(x.shape)
            return x * 2.0

        total, loss_i, _, _ = self._loss(
            head, img, txt, valid, txt_ids, ids, image_map=mapper)
        self.assertEqual(seen["shape"][0], 4)
        loss_i.backward()
        self.assertIsNotNone(img.grad)
        self.assertGreater(float(img.grad.abs().sum()), 0.0)
        self.assertIsNone(head.weight.grad)  # 头始终 detach（D2：冻结读出）


class BridgeConfigTests(unittest.TestCase):
    """§2.2.101 的 opt-in 开关：默认关闭、非法组合必须在 build_config 拒绝。"""

    def test_default_off(self):
        from model.config import build_config
        cfg = build_config("tiny")
        self.assertFalse(cfg.cross_modal_bridge_enabled)
        self.assertFalse(cfg.cross_modal_bridge_readout)
        self.assertFalse(cfg.shared_concept_center)

    def test_readout_requires_shared_concept_weight(self):
        from model.config import build_config
        with self.assertRaises(ValueError):
            build_config("tiny", cross_modal_bridge_enabled=True,
                         cross_modal_bridge_readout=True)

    def test_center_requires_bridge(self):
        from model.config import build_config
        with self.assertRaises(ValueError):
            build_config("tiny", shared_concept_center=True)

    def test_model_creates_bridge_when_enabled(self):
        from model.config import build_config
        from model.jepa import MultimodalJEPA
        cfg = build_config(
            "tiny", cross_modal_bridge_enabled=True,
            cross_modal_bridge_min_rows=4, cross_modal_bridge_solve_every=1,
            shared_concept_weight=0.1,
            shared_concept_lexicon_ids=tuple(range(1, 7)))
        model = MultimodalJEPA(cfg, vocab_size=32)
        self.assertIsNotNone(model.cross_modal_bridge)
        self.assertLessEqual(
            float((model.cross_modal_bridge.rotation
                   - torch.eye(cfg.dim)).abs().max()), 0.0)


    def test_solve_never_creates_cpu_tensors(self):
        """CUDA 回归：solve 里 torch.eye 必须显式带 device（C354 首跑在此崩溃）。"""
        b = CrossModalBridge(8, min_rows=4, solve_every=1)
        b.observe(torch.randn(8, 8), torch.randn(8, 8))
        real_eye = torch.eye
        devices = []

        def spy(n, *args, **kwargs):
            devices.append(kwargs.get("device"))
            return real_eye(n, *args, **kwargs)

        torch.eye = spy
        try:
            info = b.solve()
        finally:
            torch.eye = real_eye
        self.assertTrue(info["ready"])
        self.assertTrue(devices)
        self.assertTrue(all(d is not None for d in devices),
                        f"solve 内的 torch.eye 缺少 device: {devices}")


class BridgeDeviceTests(unittest.TestCase):
    """CUDA 路径回归：solve 的正交自检曾在 CUDA 上因 CPU eye 崩溃（C358 实测）。"""

    @unittest.skipUnless(torch.cuda.is_available(), "需要 CUDA")
    def test_cuda_solve_and_apply(self):
        dev = torch.device("cuda")
        b = CrossModalBridge(16, beta=0.0, min_rows=8, solve_every=1).to(dev)
        x, y = _paired(n=64, d=16, seed=6)
        b.observe(x.to(dev), y.to(dev))
        info = b.solve()
        self.assertTrue(info["ready"])
        self.assertLess(info["ortho_defect"], 1e-4)
        out = b.apply(x.to(dev))
        self.assertEqual(out.device.type, "cuda")
        # 设备异构输入：CPU 输入也必须按输入设备计算
        out_cpu = b.apply(x)
        self.assertEqual(out_cpu.device.type, "cpu")
        self.assertLess(float((out_cpu - b.apply(x.to(dev)).cpu()).abs().max()), 1e-5)


class BridgeFifoConfigTests(unittest.TestCase):
    """§2.2.140：FIFO / CCA 开关的配置校验与模型接线。"""

    def test_fifo_requires_capacity_ge_min_rows(self):
        from model.config import build_config
        with self.assertRaises(ValueError):
            build_config("tiny", cross_modal_bridge_enabled=True,
                         cross_modal_bridge_min_rows=64,
                         cross_modal_bridge_fifo_capacity=16)

    def test_cca_k_cannot_exceed_dim(self):
        from model.config import build_config
        with self.assertRaises(ValueError):
            build_config("tiny", cross_modal_bridge_enabled=True,
                         cross_modal_bridge_cca_k=100000)

    def test_cca_ridge_must_be_finite_nonnegative(self):
        from model.config import build_config
        with self.assertRaises(ValueError):
            build_config("tiny", cross_modal_bridge_enabled=True,
                         cross_modal_bridge_cca_ridge=-1.0)

    def test_model_wires_fifo_and_cca(self):
        from model.config import build_config
        from model.jepa import MultimodalJEPA
        cfg = build_config(
            "tiny", cross_modal_bridge_enabled=True,
            cross_modal_bridge_min_rows=4, cross_modal_bridge_solve_every=1,
            cross_modal_bridge_fifo_capacity=8,
            cross_modal_bridge_cca_k=2,
            shared_concept_weight=0.1,
            shared_concept_lexicon_ids=tuple(range(1, 7)))
        model = MultimodalJEPA(cfg, vocab_size=32)
        bridge = model.cross_modal_bridge
        self.assertEqual(bridge.fifo_capacity, 8)
        self.assertEqual(bridge.cca_k, 2)
        self.assertEqual(bridge.fifo_filled, 0)


class PairedCrossMomentTests(unittest.TestCase):
    """DEV §2.2.140：精确行 FIFO 与岭化 CCA 校准。"""

    def test_fifo_matches_ema_when_no_eviction(self):
        """P1：不驱逐时，从行重算与 beta=0 的累积矩是同一个估计量。"""
        x, y = _paired(n=128, d=8, seed=11)
        a = CrossModalBridge(8, beta=0.0, min_rows=8, solve_every=1,
                             fifo_capacity=128)
        b = CrossModalBridge(8, beta=0.0, min_rows=8, solve_every=1)
        a.observe(x, y)
        b.observe(x, y)
        ia = a.solve()
        ib = b.solve()
        self.assertTrue(ia["from_fifo"])
        self.assertFalse(ib["from_fifo"])
        self.assertEqual(ia["fit_rows"], 128)
        self.assertLess(float((a.rotation - b.rotation).abs().max()), 1e-6)
        self.assertAlmostEqual(ia["rho"], ib["rho"], places=6)

    def test_fifo_window_tracks_latest_rows(self):
        """驱逐后窗口只含最新行：旋转必须与「只喂最后 cap 行」逐位一致。"""
        x, y = _paired(n=64, d=8, seed=12)
        cap = 8
        a = CrossModalBridge(8, beta=0.0, min_rows=cap, solve_every=1,
                             fifo_capacity=cap)
        a.observe(x, y)
        info = a.solve()
        self.assertEqual(info["fit_rows"], cap)
        b = CrossModalBridge(8, beta=0.0, min_rows=cap, solve_every=1,
                             fifo_capacity=cap)
        b.observe(x[-cap:], y[-cap:])
        b.solve()
        self.assertLess(float((a.rotation - b.rotation).abs().max()), 1e-6)

    def test_cca_recovers_shared_directions(self):
        g = torch.Generator().manual_seed(13)
        n, d, r = 512, 8, 3
        latent = torch.randn(n, r, generator=g)
        ax = torch.randn(r, d, generator=g)
        ay = torch.randn(r, d, generator=g)
        x = latent @ ax + 0.02 * torch.randn(n, d, generator=g)
        y = latent @ ay + 0.02 * torch.randn(n, d, generator=g)
        b = CrossModalBridge(d, beta=0.0, min_rows=n, solve_every=1,
                             fifo_capacity=n, cca_k=r, cca_ridge=0.01)
        b.observe(x, y)
        info = b.solve()
        self.assertTrue(info["cca_ready"])
        self.assertTrue(info["cca_valid"])
        self.assertGreater(info["cca_top"], 0.8)
        cx = b.canonical_image(x)
        cy = b.canonical_text(y)
        self.assertIsNotNone(cx)
        self.assertIsNotNone(cy)
        self.assertEqual(tuple(cx.shape), (n, r))
        cc = (cx.t() @ cy) / n
        off = cc - torch.diag(torch.diagonal(cc))
        self.assertLess(float(off.abs().max()), 0.05)
        self.assertGreater(float(torch.diagonal(cc).min()), 0.7)

    def test_cca_disabled_is_noop(self):
        x, y = _paired(n=64, d=8, seed=14)
        b = CrossModalBridge(8, min_rows=8, solve_every=1, cca_k=0)
        b.observe(x, y)
        info = b.solve()
        self.assertFalse(info["cca_ready"])
        self.assertIsNone(b.canonical_image(x))
        self.assertIsNone(b.canonical_text(y))
        self.assertEqual(float(b.cca_proj_x.abs().sum()), 0.0)

    def test_fifo_state_roundtrip(self):
        x, y = _paired(n=32, d=8, seed=15)
        a = CrossModalBridge(8, min_rows=16, solve_every=1, fifo_capacity=16)
        a.observe(x[:20], y[:20])
        a.observe(x[20:], y[20:])
        a.solve()
        b = CrossModalBridge(8, min_rows=16, solve_every=1, fifo_capacity=16)
        b.load_state_dict(a.state_dict())
        self.assertEqual(b.fifo_filled, a.fifo_filled)
        self.assertLessEqual(float((b.rows_x - a.rows_x).abs().max()), 0.0)
        self.assertLessEqual(float((b.rows_y - a.rows_y).abs().max()), 0.0)
        self.assertLess(float((b.rotation - a.rotation).abs().max()), 1e-7)

    def test_b1_microbatch_accumulation(self):
        """B=1/g=4：四个单样本微批后 FIFO 记 4 行；g=1 逐行累积也可解。"""
        b = CrossModalBridge(8, min_rows=4, solve_every=1, fifo_capacity=8,
                             cca_k=2)
        for _ in range(4):
            b.observe(torch.randn(1, 8), torch.randn(1, 8))
        self.assertEqual(b.fifo_filled, 4)
        info = b.solve()
        self.assertTrue(info["from_fifo"])
        self.assertEqual(info["fit_rows"], 4)
        # g=1 严格单行累积：先不够 min_rows，再补一行后可用
        c = CrossModalBridge(8, min_rows=2, solve_every=1, fifo_capacity=4)
        c.observe(torch.randn(1, 8), torch.randn(1, 8))
        self.assertFalse(c.solve()["ready"])
        c.observe(torch.randn(1, 8), torch.randn(1, 8))
        self.assertTrue(c.solve()["ready"])


if __name__ == "__main__":
    unittest.main()
