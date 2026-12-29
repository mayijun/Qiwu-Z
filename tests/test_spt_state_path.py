"""SPT 无噪状态路径输运（DEV §4.1.14）的结构/损失不变量与 opt-in 接线测试。"""

import unittest

import torch
import torch.nn.functional as F

from model.config import build_config, config_from_checkpoint
from model.jepa import MultimodalJEPA
from model.optin.spt import SPTStatePath
from training.losses import text_reconstruction_loss
from training.optin.spt_losses import (
    spt_gate_loss,
    spt_loss,
    spt_region_residual,
    spt_step_box_penalty,
)


def _tiny_cfg(**overrides):
    base = dict(
        dim=16, hidden_dim=16, depth=1, heads=4, image_size=16,
        patch_size=8, text_max_len=6, flow_heads=2, flow_depth=1,
        psi_enabled=False, flow_enabled=False, score_enabled=False,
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

    def test_linear_step_param_unit_response_and_box_penalty(self):
        # DEV §2.2.319 L-G2：linear 步长 = raw_step（斜率恒 1，无 sigmoid 饱和），
        # 初始化 bias 在盒中点；盒惩罚盒内 0、盒外二次正。
        spt = self._spt(gate_enabled=False, step_min=0.1, step_max=0.8,
                        step_param="linear")
        self.assertEqual(spt.step_param, "linear")
        self.assertAlmostEqual(float(spt.step_head[-1].bias), 0.45, places=6)
        z0 = torch.randn(1, 3, 8)
        valid = torch.ones(1, 3, dtype=torch.bool)
        out = spt(z0, c=None, steps=2, target_valid=valid)
        self.assertTrue(torch.isfinite(out["z_final"]).all())
        # raw_step = bias（weight=0）⇒ delta = 0.45；gate off ⇒ 无门控缩放。
        torch.testing.assert_close(
            out["step_sizes"], torch.full_like(out["step_sizes"], 0.45),
            atol=1e-6, rtol=1e-6)
        # 单位响应：bias +0.1 ⇒ step_sizes +0.1（线性斜率 1）。
        with torch.no_grad():
            spt.step_head[-1].bias.add_(0.1)
        out2 = spt(z0, c=None, steps=2, target_valid=valid)
        torch.testing.assert_close(
            out2["step_sizes"], torch.full_like(out2["step_sizes"], 0.55),
            atol=1e-6, rtol=1e-6)
        # 盒惩罚：盒内 0；越界二次正；越界后对 raw_step 梯度非零。
        inside = torch.tensor([0.1, 0.45, 0.8])
        self.assertAlmostEqual(float(spt_step_box_penalty(inside, 0.1, 0.8)), 0.0)
        outside = torch.tensor([-0.1, 1.0, 0.45])
        pen = spt_step_box_penalty(outside, 0.1, 0.8)
        self.assertGreater(float(pen), 0.0)
        spt.zero_grad()
        z = torch.tensor([[[0.0] * 8]], requires_grad=True)
        o = spt(z, c=None, steps=1, target_valid=torch.ones(1, 1, dtype=torch.bool))
        (o["step_sizes"].sum() + 10.0 * spt_step_box_penalty(
            o["step_sizes"], 0.1, 0.8)).backward()
        self.assertIsNotNone(spt.step_head[-1].bias.grad)
        self.assertTrue(torch.isfinite(spt.step_head[-1].bias.grad).all())
        # reset_step_head 回到盒中点；默认 sigmoid 行为不变。
        spt.reset_step_head()
        self.assertAlmostEqual(float(spt.step_head[-1].bias), 0.45, places=6)
        default_spt = self._spt()
        self.assertEqual(default_spt.step_param, "sigmoid")
        self.assertAlmostEqual(float(default_spt.step_head[-1].bias), 0.0, places=6)

    def test_apply_img_cross_optin_smoke(self):
        # DEV §2.2.320：spt_apply_img_cross 默认关闭；开启后 T2I 路径也走同一 SPT，
        # 前向/反向有限且统计键独立。
        img = torch.randn(1, 3, 16, 16)
        txt = torch.tensor([[1, 4, 5, 2, 0, 0]])
        cfg_off = _tiny_cfg(
            spt_enabled=True, spt_input_mode="auto", spt_max_steps=3,
            spt_depth=1, spt_step_param="linear", spt_step_box_penalty=1.0,
            spt_gate_enabled=False)
        self.assertFalse(cfg_off.spt_apply_img_cross)
        torch.manual_seed(0)
        model_off = MultimodalJEPA(cfg_off, 11)
        model_off.train()
        total_off, _, stats_off = model_off(
            img, txt, pad_id=0, mask_id=10, step=1, total_steps=10,
            diagnostics=False)
        self.assertTrue(torch.isfinite(total_off))
        self.assertNotIn("spt_img_step_mean", stats_off)

        cfg_on = _tiny_cfg(
            spt_enabled=True, spt_input_mode="auto", spt_max_steps=3,
            spt_depth=1, spt_step_param="linear", spt_step_box_penalty=1.0,
            spt_apply_img_cross=True, spt_gate_enabled=False)
        torch.manual_seed(0)
        model_on = MultimodalJEPA(cfg_on, 11)
        model_on.train()
        total_on, parts, stats_on = model_on(
            img, txt, pad_id=0, mask_id=10, step=1, total_steps=10,
            diagnostics=False)
        self.assertTrue(torch.isfinite(total_on))
        self.assertIn("spt_img_step_mean", stats_on)
        self.assertIn("spt_img_disp_rmse", stats_on)
        self.assertIn("spt_img_step_box_penalty", stats_on)
        self.assertIn("spt", parts)
        total_on.backward()
        grads = [p.grad for p in model_on.spt.parameters() if p.grad is not None]
        self.assertTrue(grads)
        self.assertTrue(all(bool(torch.isfinite(g).all()) for g in grads))

    def test_cross_img_weight_optin_default_and_override(self):
        # DEV §2.2.322：cross_img_weight 默认 None=沿用 cross_weight；
        # 显式权重只改 T2I 重建系数，前向/反向有限。
        img = torch.randn(1, 3, 16, 16)
        txt = torch.tensor([[1, 4, 5, 2, 0, 0]])
        cfg_default = _tiny_cfg(cross_weight=0.5)
        self.assertIsNone(cfg_default.cross_img_weight)
        torch.manual_seed(0)
        m_default = MultimodalJEPA(cfg_default, 11)
        m_default.train()
        total_d, parts_d, _ = m_default(
            img, txt, pad_id=0, mask_id=10, step=1, total_steps=10,
            diagnostics=False)
        self.assertTrue(torch.isfinite(total_d))
        self.assertIn("cross_img", parts_d)

        cfg_explicit = _tiny_cfg(cross_weight=0.5, cross_img_weight=0.5)
        torch.manual_seed(0)
        m_explicit = MultimodalJEPA(cfg_explicit, 11)
        m_explicit.train()
        total_e, parts_e, _ = m_explicit(
            img, txt, pad_id=0, mask_id=10, step=1, total_steps=10,
            diagnostics=False)
        torch.testing.assert_close(parts_d["cross_img"], parts_e["cross_img"])
        torch.testing.assert_close(total_d, total_e)

        cfg_up = _tiny_cfg(cross_weight=0.5, cross_img_weight=5.0)
        torch.manual_seed(0)
        m_up = MultimodalJEPA(cfg_up, 11)
        m_up.train()
        total_u, parts_u, _ = m_up(
            img, txt, pad_id=0, mask_id=10, step=1, total_steps=10,
            diagnostics=False)
        self.assertTrue(torch.isfinite(total_u))
        self.assertAlmostEqual(cfg_up.cross_img_weight, 5.0)
        self.assertGreater(float(total_u.detach()), float(total_d.detach()))
        total_u.backward()
        self.assertTrue(all(bool(torch.isfinite(p.grad).all())
                            for p in m_up.parameters() if p.grad is not None))

    def test_text_comp_split_token_id_suffix_mask(self):
        # DEV §2.2.323：split_token_id>=0 时 suffix 仅取分隔 token 之后（不含分隔符）
        # 的语义 token；默认 -1 仍按 ratio 切分。
        img = torch.randn(1, 3, 16, 16)
        txt = torch.tensor([[1, 4, 5, 2, 0, 0]])  # 非 pad=4 个 token，token id=5 在位置 2
        cfg_ratio = _tiny_cfg(text_comp_weight=0.5, text_comp_ratio=0.5)
        self.assertEqual(cfg_ratio.text_comp_split_token_id, -1)
        torch.manual_seed(0)
        m_ratio = MultimodalJEPA(cfg_ratio, 11)
        m_ratio.train()
        total_r, _, stats_r = m_ratio(
            img, txt, pad_id=0, mask_id=10, step=1, total_steps=10,
            diagnostics=False)
        self.assertTrue(torch.isfinite(total_r))
        self.assertAlmostEqual(float(stats_r["text_comp_suffix_tokens"]), 2.0)

        cfg_split = _tiny_cfg(text_comp_weight=0.5, text_comp_split_token_id=5)
        self.assertEqual(cfg_split.text_comp_split_token_id, 5)
        torch.manual_seed(0)
        m_split = MultimodalJEPA(cfg_split, 11)
        m_split.train()
        total_s, _, stats_s = m_split(
            img, txt, pad_id=0, mask_id=10, step=1, total_steps=10,
            diagnostics=False)
        self.assertTrue(torch.isfinite(total_s))
        # 分隔符之后仅剩位置 3 的 token 2；分隔符自身不进入 suffix。
        self.assertAlmostEqual(float(stats_s["text_comp_suffix_tokens"]), 1.0)
        total_s.backward()
        self.assertTrue(all(bool(torch.isfinite(p.grad).all())
                            for p in m_split.parameters() if p.grad is not None))
        # DEV §2.2.324：无分隔 token 的样本回退 ratio mask（suffix 非空且=2）。
        txt_no_sep = torch.tensor([[1, 4, 3, 2, 0, 0]])
        total_f, _, stats_f = m_split(
            img, txt_no_sep, pad_id=0, mask_id=10, step=1, total_steps=10,
            diagnostics=False)
        self.assertTrue(torch.isfinite(total_f))
        self.assertAlmostEqual(float(stats_f["text_comp_suffix_tokens"]), 2.0)

    def test_text_comp_two_view_primary_isolates_target(self):
        # DEV §2.2.325：标准损失只用 109 前主视图；仅 109 之后 token 不同的样本
        # 在 text_comp_weight=0 时标准损失必须完全一致（target B 不泄漏）。
        img = torch.randn(1, 3, 16, 16)
        cfg = _tiny_cfg(text_comp_weight=0.0, text_comp_split_token_id=5)
        torch.manual_seed(0)
        m_a = MultimodalJEPA(cfg, 11)
        m_a.train()
        torch.manual_seed(0)
        m_b = MultimodalJEPA(cfg, 11)
        m_b.train()
        torch.manual_seed(1)
        total_a, _, _ = m_a(
            img, torch.tensor([[1, 4, 5, 2, 0, 0]]), pad_id=0, mask_id=10,
            step=1, total_steps=10, diagnostics=False)
        torch.manual_seed(1)
        total_b, _, _ = m_b(
            img, torch.tensor([[1, 4, 5, 3, 0, 0]]), pad_id=0, mask_id=10,
            step=1, total_steps=10, diagnostics=False)
        self.assertTrue(torch.isfinite(total_a))
        self.assertAlmostEqual(float(total_a.detach()), float(total_b.detach()),
                               places=6)

    def test_t2t_freeze_rewrite_decoder_stopgrad_boundary(self):
        # DEV §2.2.326：冻结 decoder 参数时 rewrite CE 仍对输入 Z 有梯度，
        # 但 decoder 参数自身无梯度；配置 flag 默认 False、opt-in True 可前向/反向。
        cfg0 = _tiny_cfg()
        self.assertFalse(cfg0.t2t_freeze_rewrite_decoder)
        cfg = _tiny_cfg(text_comp_weight=0.5, text_comp_split_token_id=5,
                        t2t_freeze_rewrite_decoder=True)
        self.assertTrue(cfg.t2t_freeze_rewrite_decoder)
        torch.manual_seed(0)
        m = MultimodalJEPA(cfg, 11)
        z = torch.randn(1, 6, cfg.dim, requires_grad=True)
        for p in m.text_decoder.parameters():
            p.requires_grad_(False)
        loss, _, _ = text_reconstruction_loss(
            m.text_decoder, z, torch.tensor([[1, 4, 2, 0, 0, 0]]), 0,
            source_is_text=True, valid=torch.ones(1, 6, dtype=torch.bool),
            loss_valid=torch.tensor([[False, False, True, True, False, False]]))
        loss.backward()
        self.assertIsNotNone(z.grad)
        self.assertTrue(bool(torch.isfinite(z.grad).all()))
        self.assertTrue(all(p.grad is None for p in m.text_decoder.parameters()))

        torch.manual_seed(0)
        m2 = MultimodalJEPA(cfg, 11)
        m2.train()
        img = torch.randn(1, 3, 16, 16)
        total, _, _ = m2(
            img, torch.tensor([[1, 4, 5, 2, 0, 0]]), pad_id=0, mask_id=10,
            step=1, total_steps=10, diagnostics=False)
        self.assertTrue(torch.isfinite(total))
        total.backward()
        self.assertTrue(any(p.grad is not None and bool(torch.isfinite(p.grad).all())
                            for p in m2.text_online.parameters()))

    def test_t2t_rewrite_adapter_zero_init_and_stopgrad(self):
        # DEV §2.2.327：零初始化残差适配器恒等；detach 输入阻断 encoder 梯度、
        # 仅适配器参数接收梯度；默认 False 不创建适配器。
        cfg_off = _tiny_cfg()
        self.assertFalse(cfg_off.t2t_rewrite_adapter)
        torch.manual_seed(0)
        m_off = MultimodalJEPA(cfg_off, 11)
        self.assertIsNone(m_off.t2t_adapter)

        cfg = _tiny_cfg(text_comp_weight=0.5, text_comp_split_token_id=5,
                        t2t_freeze_rewrite_decoder=True, t2t_rewrite_adapter=True)
        self.assertTrue(cfg.t2t_rewrite_adapter)
        torch.manual_seed(0)
        m = MultimodalJEPA(cfg, 11)
        self.assertIsNotNone(m.t2t_adapter)
        self.assertTrue(bool((m.t2t_adapter.weight == 0).all()))
        self.assertTrue(bool((m.t2t_adapter.bias == 0).all()))
        z = torch.randn(1, 6, cfg.dim, requires_grad=True)
        z_det = z.detach()
        out = z_det + m.t2t_adapter(z_det)
        torch.testing.assert_close(out, z_det)
        out.sum().backward()
        self.assertIsNone(z.grad)
        self.assertIsNotNone(m.t2t_adapter.weight.grad)
        self.assertTrue(bool(torch.isfinite(m.t2t_adapter.weight.grad).all()))

        torch.manual_seed(0)
        m2 = MultimodalJEPA(cfg, 11)
        m2.train()
        img = torch.randn(1, 3, 16, 16)
        total, _, _ = m2(
            img, torch.tensor([[1, 4, 5, 2, 0, 0]]), pad_id=0, mask_id=10,
            step=1, total_steps=10, diagnostics=False)
        self.assertTrue(torch.isfinite(total))
        total.backward()
        self.assertTrue(any(p.grad is not None and bool(torch.isfinite(p.grad).all())
                            for p in m2.t2t_adapter.parameters()))

    def test_t2t_keep_primary_text_comp_dual_branch(self):
        # DEV §2.2.328：双 caption 样本同时保留主视图 ratio text_comp（suffix=1）
        # + rewrite suffix（suffix=1），统计 suffix_tokens=2；默认 False 仅 rewrite=1。
        img = torch.randn(1, 3, 16, 16)
        txt = torch.tensor([[1, 4, 5, 2, 0, 0]])
        cfg_base = _tiny_cfg(text_comp_weight=0.5, text_comp_split_token_id=5,
                             t2t_freeze_rewrite_decoder=True, t2t_rewrite_adapter=True)
        self.assertFalse(cfg_base.t2t_keep_primary_text_comp)
        cfg_dual = _tiny_cfg(text_comp_weight=0.5, text_comp_split_token_id=5,
                             t2t_freeze_rewrite_decoder=True, t2t_rewrite_adapter=True,
                             t2t_keep_primary_text_comp=True)
        self.assertTrue(cfg_dual.t2t_keep_primary_text_comp)
        for cfg, expect in ((cfg_base, 1.0), (cfg_dual, 2.0)):
            torch.manual_seed(0)
            m = MultimodalJEPA(cfg, 11)
            m.train()
            total, _, stats = m(img, txt, pad_id=0, mask_id=10, step=1,
                                total_steps=10, diagnostics=False)
            self.assertTrue(torch.isfinite(total))
            self.assertAlmostEqual(float(stats["text_comp_suffix_tokens"]), expect)
            total.backward()
            self.assertTrue(any(p.grad is not None and bool(torch.isfinite(p.grad).all())
                                for p in m.parameters()))

    def test_cross_text_no_prompt_aux(self):
        # DEV §2.2.330：condition prompt token 被移除重排；λ=0 旁路，λ>0 产生
        # 有限辅助 CE 与梯度；默认 flag 为 0.0。
        img = torch.randn(1, 3, 16, 16)
        txt = torch.tensor([[1, 4, 5, 2, 0, 0]])
        cond = torch.tensor([[False, False, True, False, False, False]])
        cfg0 = _tiny_cfg()
        self.assertEqual(float(cfg0.cross_text_no_prompt_weight), 0.0)
        cfg = _tiny_cfg(cross_text_no_prompt_weight=0.25)
        self.assertAlmostEqual(float(cfg.cross_text_no_prompt_weight), 0.25)
        outs = []
        for c in (cfg0, cfg):
            torch.manual_seed(0)
            m = MultimodalJEPA(c, 11)
            m.train()
            total, _, stats = m(img, txt, pad_id=0, mask_id=10, step=1,
                                total_steps=10, diagnostics=True,
                                text_condition_mask=cond)
            self.assertTrue(torch.isfinite(total))
            total.backward()
            self.assertTrue(any(p.grad is not None and bool(torch.isfinite(p.grad).all())
                                for p in m.parameters()))
            outs.append(stats.get("cross_txt_no_prompt_ce"))
        self.assertIsNone(outs[0])
        self.assertIsNotNone(outs[1])
        self.assertTrue(float(outs[1]) == float(outs[1]) and outs[1] > 0.0)


if __name__ == "__main__":
    unittest.main()
