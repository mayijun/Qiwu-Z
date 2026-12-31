"""DEV §2.2.332 共享语义读出 style/meta 反事实不变性（SMI）CPU 测试。

覆盖：默认关闭无键/无额外损失、权重配置校验与 CLI 接线、handler 代数核心
（非负/同向零损失/detail 忽略/stop-grad/tangent 梯度/零范数/active 掩码/正尺度），
以及模型 opt-in 前向（parts/stats/contrib 对账、loss_scope 隔离、detail 排除、
B=1 连续 4 个 microbatch 反向与更新）。
"""
from __future__ import annotations

import argparse
import json
import math
import tempfile
import unittest
from pathlib import Path

import torch
from PIL import Image

from data_prepare.hf_datasets import (
    DEFAULT_CHAT_TEMPLATE,
    _make_stream,
    load_style_meta_pair_table,
    real_batch_fn,
)
from model.config import build_config
from model import MultimodalJEPA
from model.encoder import SemanticAttentionPool
from model.optin.style_meta_invariance import (
    reference_anchor_loss,
    sap_trust_region_sum_sq,
    scale_gradient,
    semantic_pool_capture_params,
    semantic_pool_readout_with_params,
    smi_state_from_checkpoint,
    smi_state_to_checkpoint,
    style_meta_invariance_loss,
)
from training import losses as losses_mod
from training.optin.cli import add_optin_arguments, optin_config_kwargs

BASE_KW = dict(
    dim=16, hidden_dim=16, depth=1, heads=4, image_size=16, patch_size=8,
    text_max_len=8, flow_heads=2, flow_depth=1, psi_enabled=False,
    flow_enabled=False, score_enabled=False,
)


class StyleMetaInvarianceHelperTests(unittest.TestCase):
    def test_detail_excluded_and_pair_sum(self):
        base = torch.tensor([[1.0, 0.0]], requires_grad=True)
        style = torch.tensor([[1.0, 0.0]], requires_grad=True)
        meta = torch.tensor([[0.0, 1.0]], requires_grad=True)
        detail = torch.tensor([[-1.0, 0.0]], requires_grad=True)
        loss, info = style_meta_invariance_loss(
            base, {"style": style, "meta": meta, "detail": detail})
        # 单样本：style 损失 0 + meta 损失 1；detail 不参与。
        self.assertAlmostEqual(float(loss.detach()), 1.0, places=6)
        self.assertEqual(int(info["active_rows"]), 1)
        self.assertEqual(int(info["style_pairs"]), 1)
        self.assertEqual(int(info["meta_pairs"]), 1)
        self.assertAlmostEqual(float(info["style_cos"].detach()), 1.0, places=6)
        self.assertAlmostEqual(float(info["meta_cos"].detach()), 0.0, places=6)
        self.assertTrue(bool(info["detail_ignored"]))
        loss.backward()
        self.assertIsNone(base.grad)
        self.assertIsNone(detail.grad)
        self.assertIsNotNone(style.grad)
        self.assertIsNotNone(meta.grad)
        self.assertTrue(torch.isfinite(style.grad).all())
        self.assertTrue(torch.isfinite(meta.grad).all())

    def test_positive_scale_and_active_masks(self):
        base = torch.tensor([[1.0, 0.0]])
        style = torch.tensor([[0.0, 1.0]])
        meta = torch.tensor([[1.0, 0.0]])
        l1, _ = style_meta_invariance_loss(
            base, {"style": style, "meta": meta})
        l2, _ = style_meta_invariance_loss(
            base, {"style": 3.0 * style, "meta": meta})
        self.assertAlmostEqual(float(l1), 1.0, places=6)
        self.assertAlmostEqual(float(l2), float(l1), places=6)
        l_only_meta, info = style_meta_invariance_loss(
            base, {"style": style, "meta": meta},
            active={"style": torch.tensor([False]),
                    "meta": torch.tensor([True])},
        )
        self.assertEqual(int(info["style_pairs"]), 0)
        self.assertEqual(int(info["meta_pairs"]), 1)
        self.assertAlmostEqual(float(l_only_meta), 0.0, places=6)
        l_empty, info2 = style_meta_invariance_loss(
            base, {"style": style, "meta": meta},
            active={"style": torch.tensor([False]),
                    "meta": torch.tensor([False])},
        )
        self.assertEqual(int(info2["active_rows"]), 0)
        self.assertAlmostEqual(float(l_empty), 0.0, places=6)

    def test_zero_norm_guard_and_anchor_override(self):
        base = torch.tensor([[1.0, 0.0]])
        zero_style = torch.zeros(1, 2)
        good_meta = torch.tensor([[1.0, 0.0]])
        loss, info = style_meta_invariance_loss(
            base, {"style": zero_style, "meta": good_meta})
        self.assertTrue(torch.isfinite(loss))
        self.assertAlmostEqual(float(loss), 0.0, places=6)
        self.assertEqual(int(info["skipped_zero_norm"]), 1)
        self.assertEqual(int(info["style_pairs"]), 0)
        self.assertEqual(int(info["meta_pairs"]), 1)

        base_leaf = torch.tensor([[0.0, 1.0]], requires_grad=True)
        anchor_leaf = torch.tensor([[1.0, 0.0]], requires_grad=True)
        variant = torch.tensor([[0.0, 1.0]], requires_grad=True)
        loss2, _ = style_meta_invariance_loss(
            base_leaf, {"style": variant}, anchor_q=anchor_leaf)
        self.assertAlmostEqual(float(loss2.detach()), 1.0, places=6)
        loss2.backward()
        self.assertIsNone(base_leaf.grad)
        self.assertIsNone(anchor_leaf.grad)
        self.assertIsNotNone(variant.grad)

    def test_gradient_tangent_and_stopgrad(self):
        base = torch.tensor([[1.0, 0.0]])
        variant = torch.tensor([[0.0, 1.0]], requires_grad=True)
        loss, _ = style_meta_invariance_loss(base, {"style": variant})
        self.assertAlmostEqual(float(loss.detach()), 1.0, places=6)
        loss.backward()
        g = variant.grad[0]
        self.assertTrue(torch.isfinite(g).all())
        self.assertGreater(float(g.norm()), 0.0)
        self.assertAlmostEqual(
            float(torch.dot(g.detach(), variant[0].detach())), 0.0, places=6)

    def test_no_style_meta_variants(self):
        base = torch.tensor([[1.0, 0.0]], requires_grad=True)
        detail = torch.tensor([[0.0, 1.0]], requires_grad=True)
        loss, info = style_meta_invariance_loss(base, {"detail": detail})
        self.assertAlmostEqual(float(loss.detach()), 0.0, places=6)
        self.assertEqual(int(info["active_rows"]), 0)
        self.assertTrue(bool(info["detail_ignored"]))
        loss.backward()
        self.assertIsNone(detail.grad)
        # 无 style/meta 时返回零图，base 最多得到零梯度（stop-grad 语义）。
        self.assertTrue(base.grad is None or float(base.grad.abs().max()) == 0.0)


class StyleMetaGeometryHelperTests(unittest.TestCase):
    def test_reference_anchor_loss_algebra_and_stopgrad(self):
        # 零损失 iff x == r（beta>0, x!=0）；偏离参考时严格为正。
        x_same = torch.tensor([[1.0, 2.0]], requires_grad=True)
        r_same = torch.tensor([[1.0, 2.0]], requires_grad=True)
        l0, info0 = reference_anchor_loss(x_same, r_same, beta=0.5)
        self.assertAlmostEqual(float(l0.detach()), 0.0, places=6)
        self.assertEqual(int(info0["rows"]), 1)
        self.assertAlmostEqual(float(info0["cos_mean"].detach()), 1.0, places=6)
        self.assertAlmostEqual(float(info0["sq_mean"].detach()), 0.0, places=6)

        x = torch.tensor([[0.0, 1.0]], requires_grad=True)
        r = torch.tensor([[1.0, 0.0]], requires_grad=True)
        loss, info = reference_anchor_loss(x, r, beta=0.5)
        # 1 - cos(=0) + 0.5 * ||(-1,1)||^2(=2) = 2.0
        self.assertAlmostEqual(float(loss.detach()), 2.0, places=6)
        self.assertGreater(float(loss.detach()), 0.0)
        loss.backward()
        self.assertIsNotNone(x.grad)
        self.assertTrue(torch.isfinite(x.grad).all())
        self.assertIsNone(r.grad)  # 参考读出 stop-grad
        # 零范数行跳过且不产生 NaN。
        z = torch.zeros(1, 2, requires_grad=True)
        lz, iz = reference_anchor_loss(z, r.detach(), beta=0.5)
        self.assertEqual(int(iz["rows"]), 0)
        self.assertEqual(int(iz["skipped"]), 1)
        self.assertAlmostEqual(float(lz.detach()), 0.0, places=6)

    def test_sep_hinge_queue_short_and_collapse(self):
        # 队列不足 2 条：分离项跳过，只余余弦不变性。
        base = torch.tensor([[1.0, 0.0]], requires_grad=True)
        variant = torch.tensor([[0.8, 0.6]], requires_grad=True)
        short_q = torch.tensor([[0.0, 1.0]])
        l_short, info_short = style_meta_invariance_loss(
            base, {"style": variant}, sep_queue=short_q,
            sep_weight=0.5, sep_margin=0.5, sep_min_queue=2)
        self.assertAlmostEqual(float(l_short.detach()), 0.2, places=6)
        self.assertEqual(int(info_short["sep_style_pairs"]), 0)
        self.assertEqual(int(info_short["sep_skipped_short_queue"]), 1)
        self.assertEqual(int(info_short["queue_count"]), 1)

        # 队列 >=2：负例 max cos=0.6，hinge=relu(0.6-0.8+0.5)=0.3；
        # loss = (1-0.8) + 0.5*0.3 = 0.35。
        q = torch.tensor([[0.0, 1.0], [0.0, -1.0]])
        loss, info = style_meta_invariance_loss(
            base, {"style": variant}, sep_queue=q,
            sep_weight=0.5, sep_margin=0.5, sep_min_queue=2)
        self.assertAlmostEqual(float(loss.detach()), 0.35, places=6)
        self.assertEqual(int(info["sep_style_pairs"]), 1)
        self.assertEqual(int(info["sep_skipped_short_queue"]), 0)
        self.assertAlmostEqual(float(info["sep_style_hinge"].detach()), 0.3, places=6)
        loss.backward()
        self.assertIsNotNone(variant.grad)
        self.assertTrue(torch.isfinite(variant.grad).all())
        self.assertIsNone(base.grad)

        # 全塌缩见证：variant=base=queue 同向时 hinge=m>0（Lean L-SMI-13c/14）。
        collapse_q = torch.tensor([[1.0, 0.0], [1.0, 0.0]])
        l_col, info_col = style_meta_invariance_loss(
            base, {"style": base}, sep_queue=collapse_q,
            sep_weight=0.5, sep_margin=0.1, sep_min_queue=2)
        self.assertAlmostEqual(float(l_col.detach()), 0.05, places=6)
        self.assertAlmostEqual(
            float(info_col["sep_style_hinge"].detach()), 0.1, places=6)

    def test_scale_gradient_and_trust_region(self):
        x = torch.tensor([2.0, 3.0], requires_grad=True)
        u = x * x
        y = scale_gradient(u, 0.25)
        # 前向不变。
        self.assertTrue(torch.allclose(y.detach(), u.detach()))
        y.sum().backward()
        self.assertTrue(torch.allclose(x.grad, 0.5 * x.detach()))

        p = torch.tensor([1.0, 2.0], requires_grad=True)
        ref = {"w": torch.tensor([1.0, 2.0])}
        ssq0, n0 = sap_trust_region_sum_sq([p], ref, ["w"])
        self.assertAlmostEqual(float(ssq0.detach()), 0.0, places=8)
        self.assertEqual(n0, 2)
        with torch.no_grad():
            p.add_(torch.tensor([0.5, 0.0]))
        ssq1, _ = sap_trust_region_sum_sq([p], ref, ["w"])
        self.assertAlmostEqual(float(ssq1.detach()), 0.25, places=8)
        ssq1.backward()
        self.assertTrue(torch.allclose(p.grad, torch.tensor([1.0, 0.0])))
        self.assertFalse(ref["w"].requires_grad)
        with self.assertRaises(ValueError):
            sap_trust_region_sum_sq([p], ref, ["missing"])

    def test_semantic_pool_capture_matches_module(self):
        torch.manual_seed(7)
        sap = SemanticAttentionPool(8, 4)
        feat = torch.randn(2, 5, 8)
        mask = torch.tensor([[1, 1, 1, 0, 0], [1, 1, 1, 1, 1]], dtype=torch.bool)
        params = semantic_pool_capture_params(sap)
        with torch.no_grad():
            q_mod = sap(feat, mask=mask)
            q_ref = semantic_pool_readout_with_params(feat, mask, params)
            self.assertTrue(torch.allclose(q_mod, q_ref, atol=1e-6))
            q_mod_none = sap(feat, mask=None)
            q_ref_none = semantic_pool_readout_with_params(feat, None, params)
            self.assertTrue(torch.allclose(q_mod_none, q_ref_none, atol=1e-6))
            # 修改当前 SAP 参数后，冻结快照读出保持不变（参考不随在线参数漂移）。
            with torch.no_grad():
                sap.query.add_(1.0)
            q_mod_after = sap(feat, mask=mask)
            q_ref_after = semantic_pool_readout_with_params(feat, mask, params)
        self.assertTrue(torch.allclose(q_ref_after, q_ref, atol=1e-6))
        self.assertFalse(torch.allclose(q_mod_after, q_ref_after, atol=1e-4))

    def test_readout_device_dtype_migration(self):
        torch.manual_seed(9)
        sap = SemanticAttentionPool(8, 4)
        params = semantic_pool_capture_params(sap)
        feat = torch.randn(2, 5, 8)
        mask = torch.tensor([[1, 1, 1, 0, 0], [1, 1, 1, 1, 1]], dtype=torch.bool)
        with torch.no_grad():
            q32 = semantic_pool_readout_with_params(feat, mask, params)
            # 参数快照保持 fp32，特征为 float64 时读出仍自动对齐 dtype。
            q64 = semantic_pool_readout_with_params(feat.double(), mask, params)
        self.assertEqual(q64.dtype, torch.float64)
        self.assertTrue(torch.isfinite(q64).all())
        self.assertTrue(torch.allclose(q64.float(), q32, atol=1e-4))

    def test_smi_state_checkpoint_roundtrip_and_migration(self):
        torch.manual_seed(11)
        sap = SemanticAttentionPool(8, 4)
        params = semantic_pool_capture_params(sap)
        # 模拟存档前被移到 CPU/float64 的参考与队列。
        params64 = {k: v.double() for k, v in params.items()}
        buf = torch.arange(12, dtype=torch.float64).reshape(4, 3) / 10.0
        state = {
            "sap_params": params64,
            "queue_buf": buf,
            "queue_ptr": 2,
            "queue_count": 3,
        }
        blob = smi_state_to_checkpoint(state)
        self.assertIsNotNone(blob)
        self.assertIn("sap_params", blob)
        for value in blob["sap_params"].values():
            self.assertEqual(value.dtype, torch.float32)
            self.assertEqual(value.device.type, "cpu")
            self.assertFalse(value.requires_grad)
        self.assertEqual(blob["queue_buf"].dtype, torch.float32)
        self.assertEqual(blob["queue_ptr"], 2)
        self.assertEqual(blob["queue_count"], 3)

        restored = smi_state_from_checkpoint(
            blob, device="cpu", q_dim=3, queue_size=4, module=sap)
        self.assertEqual(set(restored["sap_params"]), set(params))
        for name, value in params.items():
            self.assertTrue(torch.allclose(
                restored["sap_params"][name], value.float(), atol=1e-6))
        self.assertTrue(torch.allclose(
            restored["queue_buf"], buf.float(), atol=1e-6))
        self.assertEqual(restored["queue_ptr"], 2)
        self.assertEqual(restored["queue_count"], 3)

        # 模块参数形状不匹配：丢弃 SAP 快照，但保留形状匹配的队列。
        other = SemanticAttentionPool(6, 4)
        mismatch = smi_state_from_checkpoint(
            blob, device="cpu", q_dim=3, queue_size=4, module=other)
        self.assertNotIn("sap_params", mismatch)
        self.assertIn("queue_buf", mismatch)
        # 队列容量/维度不匹配：丢弃队列，保留匹配的 SAP 快照。
        no_queue = smi_state_from_checkpoint(
            blob, device="cpu", q_dim=5, queue_size=8, module=sap)
        self.assertIn("sap_params", no_queue)
        self.assertNotIn("queue_buf", no_queue)
        # 空/缺键 → {}；非法类型显式报错。
        self.assertEqual(smi_state_to_checkpoint(None), None)
        self.assertEqual(smi_state_to_checkpoint({}), None)
        self.assertEqual(smi_state_from_checkpoint(None, device="cpu"), {})
        with self.assertRaises(ValueError):
            smi_state_from_checkpoint(["bad"], device="cpu")


class StyleMetaInvarianceModelTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(0)
        self.img = torch.randn(1, 3, 16, 16)
        self.txt = torch.tensor([[1, 4, 5, 6, 7, 2, 0, 0]])
        self.style = torch.tensor([[1, 6, 5, 4, 7, 2, 0, 0]])
        self.meta = torch.tensor([[1, 3, 8, 5, 6, 2, 0, 0]])
        self.detail = torch.tensor([[1, 9, 9, 9, 9, 2, 0, 0]])

    def _cfg(self, **kw):
        return build_config("tiny", **BASE_KW, **kw)

    def test_default_off_path_has_no_smi_keys(self):
        cfg = self._cfg()
        self.assertEqual(float(cfg.style_meta_invariance_weight), 0.0)
        model = MultimodalJEPA(cfg, 11)
        model.train()
        torch.manual_seed(1)
        total, parts, stats = losses_mod.forward_losses(
            model, self.img, self.txt, pad_id=0, mask_id=10, step=1,
            total_steps=10, diagnostics=False,
            style_meta_pairs={
                "style": {"txt": self.style},
                "meta": {"txt": self.meta},
                "detail": {"txt": self.detail},
            })
        self.assertTrue(torch.isfinite(total))
        self.assertNotIn("style_meta_invariance", parts)
        self.assertFalse(any(k.startswith("style_meta_invariance")
                             for k in stats))

    def test_optin_forward_parts_stats_contrib_and_backward(self):
        cfg = self._cfg(style_meta_invariance_weight=0.5)
        model = MultimodalJEPA(cfg, 11)
        model.train()
        torch.manual_seed(123)
        total, parts, stats, contrib = losses_mod.forward_losses(
            model, self.img, self.txt, pad_id=0, mask_id=10, step=1,
            total_steps=10, diagnostics=False, return_contrib=True,
            style_meta_pairs={
                "style": {"txt": self.style},
                "meta": {"txt": self.meta},
                "detail": {"txt": self.detail},
            })
        self.assertTrue(torch.isfinite(total))
        smi = parts["style_meta_invariance"]
        self.assertTrue(torch.isfinite(smi))
        self.assertGreaterEqual(float(smi.detach()), 0.0)
        self.assertAlmostEqual(
            stats["style_meta_invariance_loss"], float(smi.detach()), places=6)
        self.assertEqual(stats["style_meta_invariance_active_rows"], 1.0)
        self.assertEqual(stats["style_meta_invariance_style_pairs"], 1.0)
        self.assertEqual(stats["style_meta_invariance_meta_pairs"], 1.0)
        self.assertEqual(stats["style_meta_invariance_detail_ignored"], 1.0)
        self.assertEqual(stats["style_meta_invariance_skipped_zero_norm"], 0.0)
        self.assertIn("loss_contrib_style_meta_invariance", contrib)
        self.assertAlmostEqual(
            float(contrib["loss_contrib_style_meta_invariance"]),
            0.5 * float(smi.detach()), places=5)
        total.backward()
        grads = [p.grad for p in model.parameters() if p.grad is not None]
        self.assertTrue(grads)
        self.assertTrue(all(torch.isfinite(g).all() for g in grads))
        self.assertTrue(any(g.abs().sum() > 0 for g in grads))

    def test_loss_scope_isolation_and_detail_exclusion(self):
        cfg = self._cfg(style_meta_invariance_weight=0.5)
        cfg.loss_scope = "style_meta_invariance"
        model = MultimodalJEPA(cfg, 11)
        model.train()
        torch.manual_seed(123)
        total, parts, stats = losses_mod.forward_losses(
            model, self.img, self.txt, pad_id=0, mask_id=10, step=1,
            total_steps=10, diagnostics=False,
            style_meta_pairs={
                "style": {"txt": self.style},
                "meta": {"txt": self.meta},
                "detail": {"txt": self.detail},
            })
        self.assertAlmostEqual(
            float(total.detach()), 0.5 * float(parts["style_meta_invariance"].detach()),
            places=5)
        self.assertAlmostEqual(
            float(total.detach()), 0.5 * stats["style_meta_invariance_loss"],
            places=5)

        # 仅 detail 配对：不进入 SMI，损失精确为 0，且不消费 detail 张量做反向。
        torch.manual_seed(124)
        total_d, parts_d, stats_d = losses_mod.forward_losses(
            model, self.img, self.txt, pad_id=0, mask_id=10, step=1,
            total_steps=10, diagnostics=False,
            style_meta_pairs={"detail": {"txt": self.detail}})
        self.assertTrue(torch.isfinite(total_d))
        self.assertEqual(float(parts_d["style_meta_invariance"].detach()), 0.0)
        self.assertEqual(stats_d["style_meta_invariance_active_rows"], 0.0)
        self.assertEqual(stats_d["style_meta_invariance_detail_ignored"], 1.0)

    def test_active_mask_and_validation(self):
        cfg = self._cfg(style_meta_invariance_weight=0.5)
        model = MultimodalJEPA(cfg, 11)
        model.train()
        torch.manual_seed(2)
        _, parts, stats = losses_mod.forward_losses(
            model, self.img, self.txt, pad_id=0, mask_id=10, step=1,
            total_steps=10, diagnostics=False,
            style_meta_pairs={
                "style": {"txt": self.style, "active": torch.tensor([False])},
                "meta": self.meta,
            })
        self.assertEqual(stats["style_meta_invariance_style_pairs"], 0.0)
        self.assertEqual(stats["style_meta_invariance_meta_pairs"], 1.0)
        self.assertEqual(stats["style_meta_invariance_active_rows"], 1.0)
        self.assertTrue(torch.isfinite(parts["style_meta_invariance"]))

        with self.assertRaises(ValueError):
            losses_mod.forward_losses(
                model, self.img, self.txt, pad_id=0, mask_id=10, step=1,
                total_steps=10, diagnostics=False, style_meta_pairs=None)
        with self.assertRaises(ValueError):
            losses_mod.forward_losses(
                model, self.img, self.txt, pad_id=0, mask_id=10, step=1,
                total_steps=10, diagnostics=False,
                style_meta_pairs={"style": {"txt": torch.zeros(2, 8, dtype=torch.long)}})

    def test_b1_four_microbatches_backward_update(self):
        cfg = self._cfg(style_meta_invariance_weight=0.5,
                        loss_scope="style_meta_invariance")
        model = MultimodalJEPA(cfg, 11)
        model.train()
        opt = torch.optim.SGD(model.parameters(), lr=1e-3)
        for i in range(4):
            opt.zero_grad()
            torch.manual_seed(200 + i)
            total, parts, stats = losses_mod.forward_losses(
                model, self.img, self.txt, pad_id=0, mask_id=10, step=i + 1,
                total_steps=10, diagnostics=False,
                style_meta_pairs={
                    "style": {"txt": self.style},
                    "meta": {"txt": self.meta},
                    "detail": {"txt": self.detail},
                })
            self.assertTrue(torch.isfinite(total))
            self.assertTrue(torch.isfinite(parts["style_meta_invariance"]))
            self.assertEqual(stats["style_meta_invariance_active_rows"], 1.0)
            total.backward()
            grads = [p.grad for p in model.parameters() if p.grad is not None]
            self.assertTrue(grads)
            self.assertTrue(all(torch.isfinite(g).all() for g in grads))
            opt.step()

    def test_config_validation_and_cli_wiring(self):
        for bad in (-1.0, float("nan"), float("inf")):
            with self.subTest(bad=bad):
                with self.assertRaises(ValueError):
                    build_config("tiny", style_meta_invariance_weight=bad)
        parser = argparse.ArgumentParser()
        add_optin_arguments(parser)
        args = parser.parse_args(["--style-meta-invariance-weight", "0.3"])
        kw = optin_config_kwargs(args)
        self.assertEqual(kw["style_meta_invariance_weight"], 0.3)
        cfg = build_config("tiny", **kw)
        self.assertEqual(cfg.style_meta_invariance_weight, 0.3)

    def test_geometry_config_validation_and_cli(self):
        parser = argparse.ArgumentParser()
        add_optin_arguments(parser)
        args = parser.parse_args([
            "--style-meta-invariance-weight", "1.0",
            "--style-meta-invariance-ref-weight", "1.0",
            "--style-meta-invariance-ref-beta", "0.02",
            "--style-meta-invariance-sep-weight", "0.5",
            "--style-meta-invariance-sep-margin", "0.1",
            "--style-meta-invariance-queue-size", "16",
            "--style-meta-invariance-trust-weight", "0.001",
            "--style-meta-invariance-sap-grad-scale", "0.1",
        ])
        kw = optin_config_kwargs(args)
        self.assertEqual(kw["style_meta_invariance_ref_weight"], 1.0)
        self.assertEqual(kw["style_meta_invariance_queue_size"], 16)
        cfg = build_config("tiny", **kw)
        self.assertAlmostEqual(float(cfg.style_meta_invariance_ref_weight), 1.0)
        self.assertAlmostEqual(float(cfg.style_meta_invariance_sap_grad_scale), 0.1)
        for bad_kw in (
                {"style_meta_invariance_sep_weight": 0.5,
                 "style_meta_invariance_queue_size": 1},
                {"style_meta_invariance_sep_weight": 0.5},
                {"style_meta_invariance_ref_weight": 1.0},
                {"style_meta_invariance_trust_weight": 1.0},
                {"style_meta_invariance_ref_weight": -1.0},
                {"style_meta_invariance_weight": 1.0,
                 "style_meta_invariance_ref_weight": 1.0,
                 "style_meta_invariance_ref_beta": 0.0},
                {"style_meta_invariance_weight": 1.0,
                 "style_meta_invariance_sep_weight": 0.5,
                 "style_meta_invariance_sep_margin": 0.1,
                 "style_meta_invariance_queue_size": 4,
                 "style_meta_invariance_sap_grad_scale": -0.1},
        ):
            with self.subTest(bad_kw=bad_kw):
                with self.assertRaises(ValueError):
                    build_config("tiny", **bad_kw)

    def test_sep_queue_state_and_b1_microbatches(self):
        cfg = self._cfg(
            style_meta_invariance_weight=0.5,
            style_meta_invariance_sep_weight=0.5,
            style_meta_invariance_sep_margin=0.1,
            style_meta_invariance_queue_size=4,
            loss_scope="style_meta_invariance")
        model = MultimodalJEPA(cfg, 11)
        model.train()
        pairs = {
            "base": {"txt": self.txt},
            "style": {"txt": self.style},
            "meta": {"txt": self.meta},
            "detail": {"txt": self.detail},
        }
        opt = torch.optim.SGD(model.parameters(), lr=1e-3)
        queue_counts = []
        sep_pairs = []
        for i in range(4):
            opt.zero_grad()
            torch.manual_seed(300 + i)
            total, _parts, stats = losses_mod.forward_losses(
                model, self.img, self.txt, pad_id=0, mask_id=10, step=i + 1,
                total_steps=10, diagnostics=False, style_meta_pairs=pairs)
            self.assertTrue(torch.isfinite(total))
            self.assertTrue(math.isfinite(stats["style_meta_invariance_loss"]))
            queue_counts.append(stats["style_meta_invariance_queue_count"])
            sep_pairs.append(stats["style_meta_invariance_sep_pairs"])
            total.backward()
            grads = [p.grad for p in model.parameters() if p.grad is not None]
            self.assertTrue(grads)
            self.assertTrue(all(torch.isfinite(g).all() for g in grads))
            opt.step()
        # 第 1/2 次 forward 前队列不足 2 条 → 分离项跳过；第 3 次起可用。
        self.assertEqual(queue_counts, [0.0, 1.0, 2.0, 3.0])
        self.assertEqual(sep_pairs[0], 0.0)
        self.assertEqual(sep_pairs[1], 0.0)
        self.assertGreater(sep_pairs[2], 0.0)
        self.assertGreater(sep_pairs[3], 0.0)
        buf = model._smi_state["queue_buf"]
        self.assertEqual(tuple(buf.shape), (4, int(model.cfg.dim)))
        self.assertFalse(buf.requires_grad)
        self.assertFalse(any(k.startswith("_smi_state")
                             for k in model.state_dict().keys()))

    def test_unpaired_microbatch_full_geometry_no_crash(self):
        cfg = self._cfg(
            style_meta_invariance_weight=1.0,
            style_meta_invariance_ref_weight=1.0,
            style_meta_invariance_ref_beta=0.02,
            style_meta_invariance_sep_weight=0.5,
            style_meta_invariance_sep_margin=0.1,
            style_meta_invariance_queue_size=4,
            style_meta_invariance_trust_weight=1e-3,
            style_meta_invariance_sap_grad_scale=0.1,
            loss_scope="style_meta_invariance")
        model = MultimodalJEPA(cfg, 11)
        model.train()
        # 测试用：挂接 SAP 形状子模块使 ref/trust 校验通过（主前向不含语义塔）。
        model.text_online.semantic_pool = SemanticAttentionPool(
            cfg.dim, cfg.dim)
        # 无配对 microbatch（E074 首轮失败场景）：ref/variant 项贡献 0，仅 trust 生效。
        torch.manual_seed(400)
        total, parts, stats = losses_mod.forward_losses(
            model, self.img, self.txt, pad_id=0, mask_id=10, step=1,
            total_steps=10, diagnostics=False, style_meta_pairs={})
        self.assertTrue(torch.isfinite(total))
        self.assertTrue(torch.isfinite(parts["style_meta_invariance"]))
        self.assertEqual(stats["style_meta_invariance_active_rows"], 0.0)
        self.assertEqual(stats["style_meta_invariance_style_pairs"], 0.0)
        self.assertEqual(stats["style_meta_invariance_ref_rows"], 0.0)
        self.assertGreaterEqual(
            stats["style_meta_invariance_trust_rms"], 0.0)
        self.assertIn("sap_params", model._smi_state)
        total.backward()
        self.assertTrue(all(
            torch.isfinite(p.grad).all()
            for p in model.parameters() if p.grad is not None))

        # 队列 warmup 在无配对 microbatch 后仍从 0 起步并逐次增长；第 3 次启用分离项。
        pairs = {
            "base": {"txt": self.txt},
            "style": {"txt": self.style},
        }
        queue_counts, sep_pairs = [], []
        for i in range(3):
            model.zero_grad(set_to_none=True)
            torch.manual_seed(410 + i)
            total, _parts, stats = losses_mod.forward_losses(
                model, self.img, self.txt, pad_id=0, mask_id=10, step=i + 2,
                total_steps=10, diagnostics=False, style_meta_pairs=pairs)
            self.assertTrue(torch.isfinite(total))
            queue_counts.append(stats["style_meta_invariance_queue_count"])
            sep_pairs.append(stats["style_meta_invariance_sep_pairs"])
            total.backward()
            self.assertTrue(all(
                torch.isfinite(p.grad).all()
                for p in model.parameters() if p.grad is not None))
        self.assertEqual(queue_counts, [0.0, 1.0, 2.0])
        self.assertEqual(sep_pairs[0], 0.0)
        self.assertEqual(sep_pairs[1], 0.0)
        self.assertGreater(sep_pairs[2], 0.0)

    def test_smi_state_resume_continuity_and_checkpoint_field(self):
        cfg = self._cfg(
            style_meta_invariance_weight=0.5,
            style_meta_invariance_ref_weight=1.0,
            style_meta_invariance_ref_beta=0.02,
            style_meta_invariance_sep_weight=0.5,
            style_meta_invariance_sep_margin=0.1,
            style_meta_invariance_queue_size=4,
            style_meta_invariance_trust_weight=1e-3,
            style_meta_invariance_sap_grad_scale=0.1,
            loss_scope="style_meta_invariance")
        pairs = {
            "base": {"txt": self.txt},
            "style": {"txt": self.style},
        }
        model = MultimodalJEPA(cfg, 11)
        model.train()
        model.text_online.semantic_pool = SemanticAttentionPool(
            cfg.dim, cfg.dim)
        for i in range(2):
            torch.manual_seed(500 + i)
            total, _parts, stats = losses_mod.forward_losses(
                model, self.img, self.txt, pad_id=0, mask_id=10, step=i + 1,
                total_steps=10, diagnostics=False, style_meta_pairs=pairs)
            self.assertTrue(torch.isfinite(total))
        self.assertEqual(int(model._smi_state["queue_count"]), 2)
        self.assertEqual(int(model._smi_state["queue_ptr"]), 2)
        self.assertIn("sap_params", model._smi_state)

        blob = smi_state_to_checkpoint(model._smi_state)
        # 模拟 checkpoint 落盘/加载（经 torch.save→load 张量拷贝）。
        with tempfile.TemporaryDirectory() as td:
            ckpt = Path(td) / "tiny_ckpt.pt"
            from training.train import save_checkpoint
            save_checkpoint(
                str(ckpt), model, cfg, 11, tokenizer_meta={"type": "char"},
                step=2, global_micro_step=8)
            loaded = torch.load(ckpt, map_location="cpu", weights_only=False)
        self.assertIn("smi_state", loaded)
        self.assertIsNotNone(loaded["smi_state"])
        self.assertEqual(loaded["smi_state"]["queue_count"], 2)
        self.assertEqual(loaded["smi_state"]["queue_ptr"], 2)
        self.assertEqual(
            [v.dtype for v in loaded["smi_state"]["sap_params"].values()],
            [torch.float32] * len(loaded["smi_state"]["sap_params"]))

        # 新模型恢复状态后第一步即队列可用（不重新 warmup），游标从 2 继续。
        model2 = MultimodalJEPA(cfg, 11)
        model2.train()
        model2.text_online.semantic_pool = SemanticAttentionPool(
            cfg.dim, cfg.dim)
        restored = smi_state_from_checkpoint(
            loaded["smi_state"], device="cpu", q_dim=int(cfg.dim),
            queue_size=4, module=model2.text_online.semantic_pool)
        self.assertIn("sap_params", restored)
        self.assertTrue(torch.allclose(
            restored["queue_buf"], blob["queue_buf"], atol=1e-6))
        model2._smi_state = restored
        torch.manual_seed(510)
        total, _parts, stats = losses_mod.forward_losses(
            model2, self.img, self.txt, pad_id=0, mask_id=10, step=3,
            total_steps=10, diagnostics=False, style_meta_pairs=pairs)
        self.assertTrue(torch.isfinite(total))
        self.assertEqual(stats["style_meta_invariance_queue_count"], 2.0)
        self.assertGreater(stats["style_meta_invariance_sep_pairs"], 0.0)
        self.assertEqual(int(model2._smi_state["queue_count"]), 3)

    def test_ref_trust_require_semantic_pool(self):
        for kw in (
                {"style_meta_invariance_ref_weight": 1.0,
                 "style_meta_invariance_ref_beta": 0.02},
                {"style_meta_invariance_trust_weight": 1e-3},
        ):
            with self.subTest(kw=kw):
                cfg = self._cfg(style_meta_invariance_weight=0.5, **kw)
                model = MultimodalJEPA(cfg, 11)
                model.train()
                with self.assertRaisesRegex(ValueError, "semantic_pool"):
                    losses_mod.forward_losses(
                        model, self.img, self.txt, pad_id=0, mask_id=10, step=1,
                        total_steps=10, diagnostics=False,
                        style_meta_pairs={
                            "base": {"txt": self.txt},
                            "style": {"txt": self.style},
                        })

    def test_base_anchor_with_augmented_main_text(self):
        cfg = self._cfg(style_meta_invariance_weight=0.5)
        cfg.loss_scope = "style_meta_invariance"
        model = MultimodalJEPA(cfg, 11)
        model.train()
        special = tuple(getattr(cfg, "text_special_token_ids", ()) or ())

        def _q(ids):
            with torch.no_grad():
                tokens, valid = model.text_online(ids, pad_id=0)
                sem = (ids != 0) & valid
                if special:
                    sem = losses_mod.semantic_text_mask(
                        ids, ids != 0, special) & valid
                return losses_mod.sample_pooled(model, tokens, sem).float()

        q_base = _q(self.txt)
        q_style = _q(self.style)
        q_meta = _q(self.meta)
        exp_style_cos = float(torch.nn.functional.cosine_similarity(
            q_style, q_base, dim=-1)[0])
        exp_meta_cos = float(torch.nn.functional.cosine_similarity(
            q_meta, q_base, dim=-1)[0])
        torch.manual_seed(123)
        total, parts, stats = losses_mod.forward_losses(
            model, self.img, self.style, pad_id=0, mask_id=10, step=1,
            total_steps=10, diagnostics=False,
            style_meta_pairs={
                "base": {"txt": self.txt, "active": torch.tensor([True])},
                "style": {"txt": self.style},
                "meta": {"txt": self.meta},
            })
        # 主文本为 style 增强视图时，anchor 必须取 base 读出而非主文本自身。
        self.assertAlmostEqual(
            stats["style_meta_invariance_style_cos"], exp_style_cos, places=4)
        self.assertAlmostEqual(
            stats["style_meta_invariance_meta_cos"], exp_meta_cos, places=4)
        expected_loss = 0.5 * ((1.0 - exp_style_cos) + (1.0 - exp_meta_cos))
        self.assertAlmostEqual(
            float(total.detach()), expected_loss, places=4)
        self.assertEqual(float(stats["style_meta_invariance_active_rows"]), 1.0)
        total.backward()
        grads = [p.grad for p in model.parameters() if p.grad is not None]
        self.assertTrue(grads)
        self.assertTrue(all(torch.isfinite(g).all() for g in grads))


class _FakeChatTokenizer:
    pad_id = 0
    eos_id = 1
    mask_id = 2
    vocab_size = 256
    all_special_ids = [1]
    eos_token_id = 1
    pad_token_id = 0
    mask_token_id = 2
    bos_token_id = None

    class _Tok:
        unk_token_id = 3
        all_special_ids = [1]
        all_special_tokens = []

        def convert_tokens_to_ids(self, _s):
            return None

    tok = _Tok()

    def encode_unpadded(self, text, add_special_tokens=False):
        return [20 + (ord(c) % 200) for c in str(text)]


class _FakePairDataset:
    features = None

    def __init__(self, rows):
        self.rows = list(rows)

    def __iter__(self):
        while True:
            for row in self.rows:
                yield {
                    "image": Image.new("RGB", (8, 8)),
                    "caption": row["caption"],
                    "image_path": row["image_path"],
                }


class StyleMetaPairDataTests(unittest.TestCase):
    def _write_pairs(self, tmpdir):
        pairs = Path(tmpdir) / "pairs.jsonl"
        pairs.write_text(
            json.dumps({
                "image_path": "img_train.jpg",
                "base": "a red dog",
                "style": ["It appears that a red dog.",
                          "In this image a red dog."],
                "meta": ["a red dog. This was taken in 2018."],
            }) + "\n", encoding="utf-8")
        return pairs

    def test_pair_table_loader_validation(self):
        with tempfile.TemporaryDirectory() as td:
            pairs = self._write_pairs(td)
            table = load_style_meta_pair_table(pairs)
            self.assertIn("img_train.jpg", table)
            self.assertEqual(len(table["img_train.jpg"]["style"]), 2)
            dup = Path(td) / "dup.jsonl"
            dup.write_text(pairs.read_text() * 2, encoding="utf-8")
            with self.assertRaises(ValueError):
                load_style_meta_pair_table(dup)
            with self.assertRaises(FileNotFoundError):
                load_style_meta_pair_table(Path(td) / "missing.jsonl")

    def test_stream_augmentation_and_batch_stacking(self):
        text_len = 256
        tok = _FakeChatTokenizer()
        with tempfile.TemporaryDirectory() as td:
            pairs = self._write_pairs(td)
            table = load_style_meta_pair_table(pairs)
            ds = _FakePairDataset([
                {"caption": ["a red dog", "other"], "image_path": "img_train.jpg"}])
            base_stream = _make_stream(
                ds, "image", "caption", tok, 0, text_len, 8, augment=False,
                text_selection="first", chat_template=DEFAULT_CHAT_TEMPLATE)
            pair_stream = _make_stream(
                ds, "image", "caption", tok, 0, text_len, 8, augment=False,
                text_selection="first", chat_template=DEFAULT_CHAT_TEMPLATE,
                style_meta_pairs=table, style_meta_augment_prob=1.0)
            base_item = next(base_stream)
            pair_items = [next(pair_stream) for _ in range(4)]
            base_store = _FakePairDataset([
                {"caption": ["a red dog", "other"], "image_path": "img_other.jpg"},
            ])
            pair_missing = next(_make_stream(
                base_store, "image", "caption", tok, 0, text_len, 8, augment=False,
                text_selection="first", chat_template=DEFAULT_CHAT_TEMPLATE,
                style_meta_pairs=table, style_meta_augment_prob=0.0))
            for item in pair_items:
                extras = [e for e in item[2:] if isinstance(e, dict)]
                pair_extra = [e["style_meta_pairs"] for e in extras
                              if "style_meta_pairs" in e][0]
                self.assertEqual(set(pair_extra), {"base", "style", "meta"})
                # 主文本被增强为 variant（与 base 逐 token 不同）。
                self.assertNotEqual(item[1], pair_extra["base"]["txt"])
                self.assertEqual(
                    pair_extra["base"]["txt"], base_item[1])
                for kind in ("style", "meta"):
                    self.assertEqual(len(pair_extra[kind]["txt"]), text_len)
                    self.assertTrue(any(pair_extra[kind]["semantic_mask"]))
            missing_extra = [e["style_meta_pairs"] for e in pair_missing[2:]
                             if isinstance(e, dict) and "style_meta_pairs" in e][0]
            self.assertEqual(missing_extra, {})

            paired_gen = iter(pair_items + [pair_missing])
            fn = real_batch_fn(paired_gen, 2, torch.device("cpu"))
            img, txt = fn()
            sm = fn.last_style_meta_pairs
            self.assertEqual(tuple(img.shape), (2, 3, 8, 8))
            self.assertEqual(tuple(txt.shape), (2, text_len))
            for kind in ("base", "style", "meta"):
                self.assertEqual(tuple(sm[kind]["txt"].shape), (2, text_len))
                self.assertEqual(
                    tuple(sm[kind]["semantic_mask"].shape), (2, text_len))
                self.assertTrue(bool(sm[kind]["active"].all()))
            # 下一批含无配对样本：active=False 且不残留上一批真实 pairing。
            fn2 = real_batch_fn(iter(pair_items[:1] + [pair_missing]),
                                2, torch.device("cpu"))
            fn2()
            sm2 = fn2.last_style_meta_pairs
            self.assertEqual(sm2["style"]["active"].tolist(), [True, False])
            self.assertFalse(bool(sm2["style"]["semantic_mask"][1].any()))
            # 普通流（无 key）必须清空为 None。
            plain_stream = _make_stream(
                ds, "image", "caption", tok, 0, text_len, 8, augment=False,
                text_selection="first", chat_template=DEFAULT_CHAT_TEMPLATE)
            fn3 = real_batch_fn(iter([next(plain_stream)]), 1, torch.device("cpu"))
            fn3()
            self.assertIsNone(fn3.last_style_meta_pairs)


if __name__ == "__main__":
    unittest.main()
