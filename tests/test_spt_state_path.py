"""SPT 无噪状态路径输运（DEV §4.1.14）的结构/损失不变量与 opt-in 接线测试。"""

import unittest

import torch
import torch.nn.functional as F

from model.config import build_config, config_from_checkpoint
from model.jepa import MultimodalJEPA
from model.optin.spt import SPTStatePath
from training.optin.spt_losses import (
    spt_gate_loss,
    spt_loss,
    spt_region_residual,
)


def _tiny_cfg(**overrides):
    base = dict(
        dim=16, hidden_dim=16, depth=1, heads=4, image_size=16,
        patch_size=8, text_max_len=6, flow_heads=2, flow_depth=1,
        psi_enabled=False, flow_enabled=False, score_enabled=False,
        pac_enabled=False, curriculum_enabled=False,
    )
    return build_config("tiny", **base, **overrides)


class SPTStatePathTests(unittest.TestCase):
    def _spt(self, **kw):
        torch.manual_seed(0)
        defaults = dict(
            dim=8, depth=2, heads=2, mlp_ratio=2.0, max_steps=3,
            step_min=0.1, step_max=0.8, stop_threshold=0.5,
            gate_enabled=True, gate_temperature=1.0, gate_init_bias=-3.0,
        )
        defaults.update(kw)
        return SPTStatePath(**defaults)

    def test_zero_step_and_identity_masks_preserve_fixed_point(self):
        spt = self._spt()
        z0 = torch.randn(2, 4, 8)
        c = torch.randn(2, 3, 8)
        valid = torch.tensor([[1, 1, 1, 1], [1, 1, 0, 0]], dtype=torch.bool)
        sv = torch.tensor([[1, 1, 1], [1, 1, 0]], dtype=torch.bool)
        z0_keep = z0.clone()
        out0 = spt(z0, c=c, steps=0, source_valid=sv, target_valid=valid)
        torch.testing.assert_close(out0["z_final"], z0_keep)
        self.assertEqual(tuple(out0["trajectory"].shape), (0, 2, 4, 8))

        # active_mask=0 的样本：步长严格 0、z_final 保持 z0（无噪、无泄漏）。
        out = spt(z0_keep, c=c, steps=3, source_valid=sv, target_valid=valid,
                  active_mask=torch.tensor([1.0, 0.0]))
        torch.testing.assert_close(out["z_final"][1], z0_keep[1])
        self.assertTrue(torch.equal(out["step_sizes"][:, 1], torch.zeros(3)))
        self.assertEqual(tuple(out["trajectory"].shape), (3, 2, 4, 8))
        # 无效 token 位置不更新（update_mask=valid）。
        torch.testing.assert_close(out["z_final"][1, 2:], z0_keep[1, 2:])
        # 步长受 [0, step_max] 和门控约束，路径能量非负。
        self.assertTrue((out["step_sizes"] >= 0.0).all())
        self.assertTrue((out["step_sizes"] <= 0.8 + 1e-6).all())
        self.assertTrue((out["step_energy"] >= 0.0).all())

    def test_gate_off_and_determinism(self):
        spt = self._spt(gate_enabled=False)
        z0 = torch.randn(1, 3, 8)
        out = spt(z0, c=None, steps=3, target_valid=torch.ones(1, 3, dtype=torch.bool))
        # gate_enabled=False 语义：无学习门控，全样本按固定步长区间输运（gate_probs≡1）。
        torch.testing.assert_close(out["gate_probs"], torch.ones(1))
        self.assertTrue((out["step_sizes"] >= 0.1 - 1e-6).all())
        self.assertTrue((out["step_sizes"] <= 0.8 + 1e-6).all())
        self.assertFalse(torch.equal(out["z_final"], z0))
        # T41 方向单位化：每 token 单步位移 L2 范数严格等于标量步长 Δ_k。
        traj = out["trajectory"]
        prev = torch.cat([z0.unsqueeze(0), traj[:-1]], dim=0)
        delta_norm = (traj - prev).norm(dim=-1)
        torch.testing.assert_close(
            delta_norm,
            out["step_sizes"].unsqueeze(-1).expand_as(delta_norm),
            atol=1e-5, rtol=1e-5)

        spt2 = self._spt()
        spt2.eval()
        torch.manual_seed(1)
        c_fixed = torch.randn(1, 2, 8)
        out_a = spt2(z0, c=c_fixed, steps=3,
                     target_valid=torch.ones(1, 3, dtype=torch.bool))
        out_b = spt2(z0, c=c_fixed, steps=3,
                     target_valid=torch.ones(1, 3, dtype=torch.bool))
        self.assertTrue(torch.equal(out_a["z_final"], out_b["z_final"]))

    def test_auto_z0_blend_gate_convex_and_grad(self):
        # DEV §4.1.17：auto z0 凸组合，初始 α=σ(0)=0.5；显式固定模式不接受 z0_alt。
        torch.manual_seed(3)
        spt = self._spt(z0_blend=True)
        zq = torch.randn(2, 4, 8)
        zr = torch.randn(2, 4, 8)
        tv = torch.tensor([[1, 1, 1, 1], [1, 1, 0, 0]], dtype=torch.bool)
        sv = torch.tensor([[1, 1, 1], [1, 1, 0]], dtype=torch.bool)
        c = torch.randn(2, 3, 8)
        out = spt(zq, c=c, z0_alt=zr, steps=2,
                  source_valid=sv, target_valid=tv)
        alpha = out["z0_alpha"]
        self.assertEqual(tuple(alpha.shape), (2, 1))
        self.assertTrue(bool(((alpha > 0.0) & (alpha < 1.0)).all()))
        torch.testing.assert_close(alpha, torch.full_like(alpha, 0.5))
        torch.testing.assert_close(out["z0_eff"], 0.5 * zq + 0.5 * zr)
        self.assertTrue(torch.isfinite(out["z_final"]).all())

        # 两端相等时凸组合恒等（steps=0 精确返回 bbox 内同一状态）。
        out_eq = spt(zq, c=c, z0_alt=zq.clone(), steps=0, target_valid=tv)
        torch.testing.assert_close(out_eq["z_final"], zq)

        # 梯度：末层 zero-init 时首步末层权重/偏置梯度非零且全部有限。
        out["z_final"].pow(2).mean().backward()
        grads = [p.grad for p in spt.z0_gate.parameters() if p.grad is not None]
        self.assertTrue(grads)
        self.assertTrue(all(bool(torch.isfinite(g).all()) for g in grads))
        self.assertTrue(any(float(g.abs().max()) > 0.0 for g in grads))
        # 一步更新后 α 可偏离 0.5，且所有 gate 参数梯度有限。
        opt = torch.optim.SGD(spt.parameters(), lr=0.1)
        opt.step(); opt.zero_grad()
        out2 = spt(zq, c=c, z0_alt=zr, steps=2, source_valid=sv, target_valid=tv)
        self.assertFalse(torch.equal(out2["z0_alpha"], alpha.detach()))
        out2["z_final"].pow(2).mean().backward()
        for p in spt.z0_gate.parameters():
            if p.grad is not None:
                self.assertTrue(bool(torch.isfinite(p.grad).all()))

        # 无跨样本统计：eval 下 B=2 第一行与 B=1 单独前向一致。
        spt.eval()
        with torch.no_grad():
            a_batch = spt(zq, c=c, z0_alt=zr, steps=2,
                          source_valid=sv, target_valid=tv)["z_final"][0]
            a_one = spt(zq[:1], c=c[:1], z0_alt=zr[:1], steps=2,
                        source_valid=sv[:1], target_valid=tv[:1])["z_final"][0]
        torch.testing.assert_close(a_batch, a_one, atol=1e-6, rtol=1e-6)

        # 显式固定模式不建 z0_gate，且拒绝 z0_alt（fail-closed）。
        fixed = self._spt()
        self.assertIsNone(fixed.z0_gate)
        with self.assertRaises(ValueError):
            fixed(zq, c=c, z0_alt=zr, steps=2, target_valid=tv)

    def test_loss_components_and_boundaries(self):
        spt = self._spt(gate_init_bias=0.5)
        torch.manual_seed(2)
        z0 = torch.randn(2, 3, 8)
        c = torch.randn(2, 4, 8)
        sv = torch.tensor([[1, 1, 1, 1], [1, 1, 1, 0]], dtype=torch.bool)
        tv = torch.tensor([[1, 1, 1], [1, 1, 0]], dtype=torch.bool)
        zt = torch.randn(2, 3, 8)
        out = spt(z0, c=c, steps=3, source_valid=sv, target_valid=tv)

        # 区域残差：箱内为 0、箱外为正；B=1 与 [B] 形状。
        inside = torch.zeros(1, 2, 4)
        self.assertEqual(float(spt_region_residual(inside, box_low=-0.5, box_high=0.5).sum()), 0.0)
        outside = torch.ones(1, 2, 4) * 2.0
        self.assertGreater(float(spt_region_residual(outside, box_low=-0.5, box_high=0.5).max()), 0.0)
        r_box = spt_region_residual(z0, box_low=-0.1, box_high=0.1,
                                   weight=tv)
        self.assertEqual(tuple(r_box.shape), (2,))
        self.assertTrue(torch.isfinite(r_box).all())

        comp = spt_loss(
            out, z0, z_target=zt, target_valid=tv,
            shared_mask=torch.ones_like(z0), alignment_mask=tv,
            active_mask=torch.tensor([1.0, 0.5]),
            path_energy_weight=0.2, free_mask=torch.tensor(
                [[1, 0, 1], [0, 1, 0]], dtype=torch.bool),
            free_weight=0.1, return_components=True,
        )
        expected_keys = {"total", "endpoint", "path_cost", "path_energy",
                         "intermediate", "stop", "free", "gate", "id"}
        self.assertEqual(set(comp), expected_keys)
        self.assertGreater(float(comp["endpoint"].detach()), 0.0)
        self.assertGreater(float(comp["path_energy"].detach()), 0.0)
        self.assertGreater(float(comp["free"].detach()), 0.0)
        self.assertGreater(float(comp["path_cost"].detach()), 0.0)
        comp["total"].backward()
        grads = [p.grad for p in spt.parameters() if p.grad is not None]
        self.assertTrue(grads)
        self.assertTrue(all(bool(torch.isfinite(g).all()) for g in grads))

        # 门控目标与伪标签（阈值 + 忽略带）以及 closed 样本恒等正则。
        gl = torch.zeros(2, requires_grad=True)
        self.assertAlmostEqual(
            float(spt_gate_loss(gl, torch.tensor([0.0, 1.0])).detach()),
            float(F.binary_cross_entropy_with_logits(
                torch.zeros(2), torch.tensor([0.0, 1.0]))), places=6)
        self.assertEqual(float(spt_gate_loss(gl, torch.tensor([0.0, 1.0]),
                                             sample_weight=torch.zeros(2)).detach()), 0.0)
        g_comp = spt_loss(
            out, z0, z_target=zt, target_valid=tv,
            gate_weight=0.5, gate_residual_threshold=0.1,
            gate_margin=0.05, id_weight=0.2, return_components=True)
        self.assertGreater(float(g_comp["gate"]), 0.0)
        self.assertGreaterEqual(float(g_comp["id"]), 0.0)
        self.assertTrue(torch.isfinite(g_comp["total"]))

        # active 全 0 时所有样本闭合：路径/能量/门控项精确 0。
        zero_comp = spt_loss(out, z0, active_mask=torch.zeros(2),
                             path_energy_weight=1.0, return_components=True)
        self.assertEqual(float(zero_comp["total"]), 0.0)
        # 无 active 且 steps=0：恒等路径辅助项为 0，无 NaN。
        out_id = spt(z0, c=c, steps=0, source_valid=sv, target_valid=tv)
        id_comp = spt_loss(out_id, z0, active_mask=None, return_components=True)
        self.assertEqual(float(id_comp["total"]), 0.0)

    def test_model_optin_default_off_and_enabled_forward(self):
        cfg = _tiny_cfg()
        model = MultimodalJEPA(cfg, 11)
        self.assertIsNone(model.spt)
        self.assertFalse(any(k.startswith("spt.") for k in model.state_dict()))
        self.assertFalse(config_from_checkpoint({"dim": 16}).spt_enabled)
        # spt_input_mode 人工模式默认关闭：缺省 auto（自动 z0 门控）；query/reader 仅诊断覆盖。
        self.assertEqual(config_from_checkpoint({"dim": 16}).spt_input_mode, "auto")

        img = torch.randn(1, 3, 16, 16)
        txt = torch.tensor([[1, 4, 5, 2, 0, 0]])
        for mode in ("auto", "query", "reader"):
            cfg_on = _tiny_cfg(
                spt_enabled=True, spt_input_mode=mode, spt_max_steps=3,
                spt_depth=1, spt_path_energy_weight=0.1)
            torch.manual_seed(0)
            model_on = MultimodalJEPA(cfg_on, 11)
            model_on.train()
            self.assertIsNotNone(model_on.spt)
            gate_keys = [k for k in model_on.state_dict()
                         if k.startswith("spt.z0_gate.")]
            self.assertEqual(bool(gate_keys), mode == "auto")
            total, parts, stats = model_on(
                img, txt, pad_id=0, mask_id=10, step=1, total_steps=10,
                diagnostics=False)
            self.assertTrue(torch.isfinite(total))
            self.assertIn("spt", parts)
            self.assertIn("spt_gate_mean", stats)
            self.assertIn("spt_disp_rmse", stats)
            total.backward()
            grads = [p.grad for p in model_on.spt.parameters() if p.grad is not None]
            self.assertTrue(grads)
            self.assertTrue(all(bool(torch.isfinite(g).all()) for g in grads))

        # 默认关闭时两次同配置构建的前向结果逐位一致（不引入额外随机性/参数）。
        torch.manual_seed(1)
        model_a = MultimodalJEPA(cfg, 11)
        model_b = MultimodalJEPA(cfg, 11)
        model_b.load_state_dict(model_a.state_dict())
        torch.manual_seed(2)
        loss_a, _, _ = model_a(img, txt, pad_id=0, mask_id=10, step=1,
                               total_steps=10, diagnostics=False)
        torch.manual_seed(2)
        loss_b, _, _ = model_b(img, txt, pad_id=0, mask_id=10, step=1,
                               total_steps=10, diagnostics=False)
        self.assertTrue(torch.equal(loss_a, loss_b))


if __name__ == "__main__":
    unittest.main()
