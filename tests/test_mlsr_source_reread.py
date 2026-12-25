"""DEV §4.1.16 / C984：MLSR 主树 opt-in 实现的 CPU 不变量测试。

只断言不变量，不断言数值曲线：
- flag 关闭不建参数、默认与旧 ckpt 迁移为 False；
- 开启初始化外层门=0，前向与 ctrl 逐位恒等；
- 初始化旧参数梯度 = ctrl、新消息参数梯度 = 0、outer gate 梯度 finite 且至少一门非零；
- optimizer 分组：旧 final source_cross_attn 保持 25× lr，新 block_source_attn 走 base lr；
- 旧 ckpt resume 允许缺失 block_source_attn.* 前缀且加载旧权重；
- B=1/g=4 与 B=1/g=1 前向/反向/一步更新/保存恢复 finite；
- 无 batch 统计（单样本 vs batch 同结果）、checkpoint key/参数计数断言。
"""
from __future__ import annotations

import math
import os
import tempfile
import unittest
from dataclasses import asdict

import torch
import torch.nn.functional as F

from model.config import MJEPAConfig, build_config, config_from_checkpoint
from model.jepa import MultimodalJEPA
from model.optin.source_reread import MLSR_CAP, MLSR_INNER_GATE


def _tiny_cfg(**overrides):
    base = dict(
        dim=16, hidden_dim=16, depth=2, heads=4, image_size=16,
        patch_size=8, text_max_len=6, flow_heads=2, flow_depth=1,
        psi_enabled=False, flow_enabled=False, score_enabled=False,
        pac_enabled=False, curriculum_enabled=False,
        decoder_source_cross_attn=True,
        decoder_block_source_attn=False,
        decoder_cross_attn_qk_norm="cosine",
        decoder_cross_attn_bound_out_unit=True,
        decoder_cross_attn_gate_learnable=False,
        decoder_source_adaln=False,
        spt_enabled=False,
    )
    base.update(overrides)
    return build_config("tiny", **base)


def _tiny_inputs():
    img = torch.randn(1, 3, 16, 16)
    txt = torch.tensor([[1, 4, 5, 2, 0, 0]])
    return img, txt


def _decoder_inputs(dim=16, T=6, L=5, seed=7):
    g = torch.Generator().manual_seed(seed)
    z = torch.randn(1, T, dim, generator=g)
    source = torch.randn(1, L, dim, generator=g)
    sv = torch.ones(1, L, dtype=torch.bool)
    return z, source, sv


class MLSRSourceReReadTests(unittest.TestCase):
    def test_flag_off_default_and_old_config_migration(self):
        # 2026-12-25 用户指示：MLSR 默认开启，保证未来远程实验统一使用。
        self.assertTrue(bool(MJEPAConfig().decoder_block_source_attn))
        self.assertTrue(bool(build_config("tiny").decoder_block_source_attn))
        cfg = _tiny_cfg()
        self.assertFalse(bool(cfg.decoder_block_source_attn))
        # 旧 ckpt 缺字段：启用 source cross-attn 时按新默认迁移为 True；
        # 未启用 source cross-attn 时保持 False（依赖约束）。
        old_plain = config_from_checkpoint({"dim": 16, "depth": 2})
        self.assertFalse(bool(old_plain.decoder_block_source_attn))
        old_cross = config_from_checkpoint(
            {"dim": 16, "depth": 2, "decoder_source_cross_attn": True})
        self.assertTrue(bool(old_cross.decoder_block_source_attn))
        torch.manual_seed(0)
        model = MultimodalJEPA(cfg, 11)
        self.assertIsNone(model.block_source_attn)
        self.assertIsNone(model.text_decoder._block_source_attn_ref)
        self.assertFalse(any(k.startswith("block_source_attn.")
                             for k in model.state_dict()))
        # 校验依赖：MLSR 需要 decoder_source_cross_attn=True。
        with self.assertRaises(ValueError):
            _tiny_cfg(decoder_block_source_attn=True,
                      decoder_source_cross_attn=False)

    def test_enabled_param_count_init_identity_and_old_state_resume(self):
        cfg_off = _tiny_cfg()
        cfg_on = _tiny_cfg(decoder_block_source_attn=True)
        torch.manual_seed(0)
        ctrl = MultimodalJEPA(cfg_off, 11)
        torch.manual_seed(0)
        mlsr = MultimodalJEPA(cfg_on, 11)
        self.assertIsNotNone(mlsr.block_source_attn)
        self.assertIs(mlsr.text_decoder._block_source_attn_ref[0],
                      mlsr.block_source_attn)
        self.assertEqual(len(mlsr.block_source_attn.block_sca), 2)
        self.assertEqual(len(mlsr.block_source_attn.outer_gates), 2)
        # 每 block 4d²+6d+2（含固定内 gate 与 outer gate）；d=16 -> 1122。
        d = 16
        expected_all = 2 * (4 * d * d + 6 * d + 2)
        expected_train = 2 * (4 * d * d + 6 * d + 1)
        got_all = sum(p.numel() for p in mlsr.block_source_attn.parameters())
        got_train = sum(p.numel() for p in mlsr.block_source_attn.parameters()
                        if p.requires_grad)
        self.assertEqual(got_all, expected_all)
        self.assertEqual(got_train, expected_train)
        new_keys = [k for k in mlsr.state_dict()
                    if k.startswith("block_source_attn.")]
        self.assertEqual(len(new_keys), 2 * 10)  # 9 个 SCA 参数 + 1 outer gate
        self.assertTrue(all(abs(float(v.detach())) == 0.0
                            for v in mlsr.block_source_attn.outer_gates))
        self.assertTrue(all(not m.gate.requires_grad
                            for m in mlsr.block_source_attn.block_sca))
        self.assertAlmostEqual(float(mlsr.block_source_attn.block_sca[0].gate),
                               MLSR_INNER_GATE, places=7)
        self.assertEqual(MLSR_CAP, 0.5)
        # 旧参数逐位相同（新模块在 __init__ 末尾创建，不消耗旧模块 RNG）。
        ctrl_old = {k: v for k, v in ctrl.state_dict().items()
                    if not k.startswith("block_source_attn.")}
        mlsr_old = {k: v for k, v in mlsr.state_dict().items()
                    if not k.startswith("block_source_attn.")}
        self.assertEqual(set(ctrl_old), set(mlsr_old))
        for k in ctrl_old:
            self.assertTrue(torch.equal(ctrl_old[k], mlsr_old[k]),
                            f"old param mismatch: {k}")
        # 直接用 text_decoder 对比初始化前向（hidden 与 logits 逐位一致）。
        z, source, sv = _decoder_inputs()
        model_off = ctrl
        with torch.no_grad():
            h_off = model_off.text_decoder(z, source=source, source_valid=sv,
                                           return_logits=False)
            h_on = mlsr.text_decoder(z, source=source, source_valid=sv,
                                     return_logits=False)
            l_off = model_off.text_decoder(z, source=source, source_valid=sv)
            l_on = mlsr.text_decoder(z, source=source, source_valid=sv)
        self.assertTrue(torch.equal(h_off, h_on))
        self.assertTrue(torch.equal(l_off, l_on))
        # 整体 loss 初始化也逐位一致。
        img, txt = _tiny_inputs()
        torch.manual_seed(2)
        total_off, _, _ = ctrl(img, txt, pad_id=0, mask_id=10, step=1,
                               total_steps=10, diagnostics=False)
        torch.manual_seed(2)
        total_on, _, _ = mlsr(img, txt, pad_id=0, mask_id=10, step=1,
                              total_steps=10, diagnostics=False)
        self.assertTrue(torch.equal(total_off, total_on))
        # resume 旧 ckpt：缺失 block_source_attn.* 前缀应被允许，旧键恢复。
        torch.manual_seed(3)
        ctrl2 = MultimodalJEPA(cfg_off, 11)
        torch.manual_seed(4)
        mlsr2 = MultimodalJEPA(cfg_on, 11)
        mlsr2.load_state_dict_for_restore(ctrl2.state_dict())
        for k, v in ctrl2.state_dict().items():
            self.assertTrue(torch.equal(v, mlsr2.state_dict()[k]),
                            f"resume mismatch: {k}")

    def test_init_gradients_old_equal_ctrl_new_msg_zero_gate_nonzero(self):
        cfg_off = _tiny_cfg()
        cfg_on = _tiny_cfg(decoder_block_source_attn=True)
        torch.manual_seed(0)
        ctrl = MultimodalJEPA(cfg_off, 11)
        torch.manual_seed(0)
        mlsr = MultimodalJEPA(cfg_on, 11)
        img, txt = _tiny_inputs()
        ctrl.zero_grad(set_to_none=True)
        mlsr.zero_grad(set_to_none=True)
        torch.manual_seed(2)
        total_c, _, _ = ctrl(img, txt, pad_id=0, mask_id=10, step=1,
                             total_steps=10, diagnostics=False)
        torch.manual_seed(2)
        total_m, _, _ = mlsr(img, txt, pad_id=0, mask_id=10, step=1,
                             total_steps=10, diagnostics=False)
        self.assertTrue(torch.equal(total_c, total_m))
        total_c.backward()
        total_m.backward()
        ctrl_params = dict(ctrl.named_parameters())
        mlsr_params = dict(mlsr.named_parameters())
        compared = 0
        max_diff = 0.0
        for name, pc in ctrl_params.items():
            if not pc.requires_grad:
                continue
            pm = mlsr_params[name]
            if pc.grad is None and pm.grad is None:
                continue
            self.assertIsNotNone(pc.grad, name)
            self.assertIsNotNone(pm.grad, name)
            compared += 1
            diff = float((pc.grad - pm.grad).abs().max().item())
            max_diff = max(max_diff, diff)
        self.assertGreater(compared, 0)
        self.assertLessEqual(max_diff, 1e-7)
        # 新消息参数在初始化点梯度为 0（或未使用 None）。
        msg_params = [p for n, p in mlsr.named_parameters()
                      if n.startswith("block_source_attn.block_sca.")
                      and p.requires_grad]
        self.assertTrue(msg_params)
        for p in msg_params:
            if p.grad is not None:
                self.assertEqual(float(p.grad.abs().max().item()), 0.0)
        gates = list(mlsr.block_source_attn.outer_gates)
        gate_grads = []
        for v in gates:
            self.assertIsNotNone(v.grad)
            self.assertTrue(bool(torch.isfinite(v.grad).all()))
            gate_grads.append(float(v.grad.item()))
        self.assertTrue(any(abs(g) > 0.0 for g in gate_grads),
                        "at least one outer gate grad must be nonzero at init")
        # 有界门公式验证：|gamma| <= cap（初始为 0）。
        with torch.no_grad():
            for i, v in enumerate(gates):
                self.assertLessEqual(abs(float(mlsr.block_source_attn.gamma(i))),
                                     MLSR_CAP + 1e-7)

    def test_optimizer_grouping_old_sca_25x_new_base_lr(self):
        from training.train import make_optimizer
        cfg = _tiny_cfg(decoder_block_source_attn=True)
        torch.manual_seed(0)
        model = MultimodalJEPA(cfg, 11)
        lr = 2e-4
        opt = make_optimizer(model, lr=lr, optim="adamw", weight_decay=0.0)
        def group_of(param):
            for g in opt.param_groups:
                if any(p is param for p in g["params"]):
                    return g
            return None
        old_sca = next(p for p in model.text_decoder.source_cross_attn.parameters()
                       if p.requires_grad)
        new_q = model.block_source_attn.block_sca[0].q_proj.weight
        new_gate = model.block_source_attn.outer_gates[0]
        g_old = group_of(old_sca)
        g_new = group_of(new_q)
        g_gate = group_of(new_gate)
        self.assertIsNotNone(g_old)
        self.assertIsNotNone(g_new)
        self.assertIsNotNone(g_gate)
        scale = float(cfg.decoder_cross_attn_lr_scale)
        self.assertAlmostEqual(float(g_old["lr"]), lr * scale, places=9)
        self.assertAlmostEqual(float(g_new["lr"]), lr, places=9)
        self.assertAlmostEqual(float(g_gate["lr"]), lr, places=9)
        self.assertIsNot(g_new, g_old)

    def test_b1_g4_and_g1_forward_backward_step_save_restore_finite(self):
        cfg = _tiny_cfg(decoder_block_source_attn=True)
        torch.manual_seed(0)
        model = MultimodalJEPA(cfg, 11)
        model.train()
        td = model.text_decoder
        d = 16
        vocab = int(td.head.out_features)
        T, L = 6, 5
        gen = torch.Generator().manual_seed(11)
        micros = []
        for _ in range(4):
            z = torch.randn(1, T, d, generator=gen)
            source = torch.randn(1, L, d, generator=gen)
            target = torch.randint(0, vocab, (1, T), generator=gen)
            micros.append((z, source, target))

        def _check_finite_grads(m):
            checked = 0
            for p in m.parameters():
                if not p.requires_grad:
                    continue
                if p.grad is None:
                    continue
                checked += 1
                self.assertTrue(bool(torch.isfinite(p.grad).all()))
            self.assertGreater(checked, 0)
            for p in m.parameters():
                self.assertTrue(bool(torch.isfinite(p).all()))

        def _loss(decoder, z, source, target):
            logits = decoder(z, source=source,
                             source_valid=torch.ones(1, L, dtype=torch.bool))
            return F.cross_entropy(logits.reshape(-1, vocab), target.reshape(-1))

        # B=1/g=4 累积 + 一步更新 + 保存恢复。
        model.zero_grad(set_to_none=True)
        losses = []
        for i in range(4):
            z, source, target = micros[i]
            loss = _loss(td, z, source, target)
            losses.append(float(loss.item()))
            (loss / 4.0).backward()
        self.assertTrue(all(math.isfinite(v) for v in losses))
        _check_finite_grads(model)
        opt = torch.optim.SGD([p for p in model.parameters() if p.requires_grad], lr=1e-4)
        opt.step()
        opt.zero_grad(set_to_none=True)
        for p in model.parameters():
            self.assertTrue(bool(torch.isfinite(p).all()))
        with tempfile.TemporaryDirectory() as tmpdir:
            path = os.path.join(tmpdir, "c984_stage_checkpoint.pt")
            torch.save({"model": model.state_dict(), "cfg": asdict(cfg)}, path)
            blob = torch.load(path, map_location="cpu", weights_only=False)
        torch.manual_seed(5)
        model2 = MultimodalJEPA(cfg, 11)
        model2.load_state_dict_for_restore(blob["model"])
        self.assertEqual(set(model.state_dict()), set(model2.state_dict()))
        for k, v in model.state_dict().items():
            self.assertTrue(torch.equal(v, model2.state_dict()[k]),
                            f"restore mismatch: {k}")
        self.assertGreaterEqual(
            sum(1 for k in model2.state_dict()
                if k.startswith("block_source_attn.")), 20)

        # B=1/g=1 前向/反向/一步更新 finite。
        model2.zero_grad(set_to_none=True)
        z, source, target = micros[0]
        loss1 = _loss(model2.text_decoder, z, source, target)
        self.assertTrue(math.isfinite(float(loss1.item())))
        loss1.backward()
        _check_finite_grads(model2)
        opt2 = torch.optim.SGD([p for p in model2.parameters() if p.requires_grad], lr=1e-4)
        opt2.step()
        opt2.zero_grad(set_to_none=True)
        for p in model2.parameters():
            self.assertTrue(bool(torch.isfinite(p).all()))

    def test_no_batch_stats_and_cross_sample_independence(self):
        cfg = _tiny_cfg(decoder_block_source_attn=True)
        torch.manual_seed(0)
        model = MultimodalJEPA(cfg, 11)
        td = model.text_decoder
        self.assertEqual(list(model.block_source_attn.buffers()), [])
        d, T, L = 16, 6, 5
        gen = torch.Generator().manual_seed(21)
        z = torch.randn(2, T, d, generator=gen)
        source = torch.randn(2, L, d, generator=gen)
        sv = torch.ones(2, L, dtype=torch.bool)
        sv[1, 2:] = False
        with torch.no_grad():
            out_batch = td(z, source=source, source_valid=sv)
            out_single = td(z[:1], source=source[:1], source_valid=sv[:1])
        torch.testing.assert_close(out_batch[0], out_single[0], atol=1e-6, rtol=1e-6)


if __name__ == "__main__":
    unittest.main()
