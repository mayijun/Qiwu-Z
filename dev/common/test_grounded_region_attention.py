"""DEV §2.2.343 GRA（Grounded Region Attention Supervision）不变量测试。"""
from __future__ import annotations

import argparse
import unittest

import torch

from model import MultimodalJEPA
from model.config import build_config
from model.decoder import SourceCrossAttention
from model.representation import CrossModalReader
from training import losses as losses_mod
from training.optin.cli import add_optin_arguments, optin_config_kwargs
from training.optin.grounded_phrase import grounded_phrase_batch

BASE_KW = dict(
    dim=16, hidden_dim=16, depth=1, heads=4, image_size=16, patch_size=8,
    text_max_len=8, flow_heads=2, flow_depth=1, psi_enabled=False,
    flow_enabled=False, score_enabled=False,
)


class RegionAttentionLossTests(unittest.TestCase):
    def test_analytic_region_logloss_and_invalid_mask(self):
        torch.manual_seed(1)
        reader = CrossModalReader(dim=8, heads=2, mlp_ratio=2.0)
        q = torch.randn(1, 4, 8)
        src = torch.randn(1, 5, 8)
        valid = torch.tensor([[True, True, True, False, True]])
        groups = [[{"token_positions": [1, 3], "patch_indices": [0, 2]}]]
        loss, info = reader.region_attention_loss(
            q, src, source_valid=valid, region_groups=groups)
        # 手算同口径 logits（区域 0,2；invalid 3 被 mask）
        d = 8
        qp = torch.nn.functional.linear(q, reader.qkv.weight[:d], reader.qkv.bias[:d])
        kp = torch.nn.functional.linear(
            src, reader.qkv.weight[d:2 * d], reader.qkv.bias[d:2 * d])
        qv = qp.view(1, 4, 2, 4).transpose(1, 2)
        kv = kp.view(1, 5, 2, 4).transpose(1, 2)
        logits = torch.matmul(qv[0][:, [1, 3], :],
                              kv[0].transpose(-1, -2)) / 2.0
        logits = logits.masked_fill(~valid[0].view(1, 1, 5), float("-inf"))
        p = torch.softmax(logits, dim=-1)
        expected = -(p[..., [0, 2]].sum(-1).clamp_min(1e-30).log()).mean()
        self.assertTrue(torch.isfinite(loss))
        self.assertAlmostEqual(float(loss.detach()), float(expected), places=5)
        self.assertEqual(info["n_terms"], 2 * 2)
        self.assertGreater(info["region_mass_mean"], 0.0)
        self.assertLessEqual(info["region_mass_mean"], 1.0)
        # 全部 source invalid -> 与图连通的零，不产生 NaN
        zero, zinfo = reader.region_attention_loss(
            q, src, source_valid=torch.zeros_like(valid), region_groups=groups)
        self.assertEqual(float(zero), 0.0)
        self.assertEqual(zinfo["n_terms"], 0)

    def test_invalid_keys_do_not_change_loss(self):
        torch.manual_seed(2)
        reader = CrossModalReader(dim=8, heads=2, mlp_ratio=2.0)
        q = torch.randn(2, 4, 8)
        src = torch.randn(2, 5, 8)
        valid = torch.tensor([[True, True, True, True, True],
                              [True, True, True, True, True]])
        groups = [[{"token_positions": [0, 2], "patch_indices": [0, 2]}],
                  [{"token_positions": [1], "patch_indices": [4]}]]
        l1, _ = reader.region_attention_loss(
            q, src, source_valid=valid, region_groups=groups)
        # 把第 1、4 行 invalid（区域不依赖它们）应保持 loss 不变
        valid2 = valid.clone()
        valid2[0, [1, 4]] = False
        # 对第 0 样本区域仅 [0,2]，所以不变；第 1 样本区域 [4] 变 invalid 会跳过
        l2, info2 = reader.region_attention_loss(
            q, src, source_valid=valid2, region_groups=groups[:1] + [[]])
        # 第 1 样本被跳过，loss 只取第 0 样本；检查与手算第 0 样本一致
        l0_only, _ = reader.region_attention_loss(
            q[:1], src[:1], source_valid=valid2[:1], region_groups=groups[:1])
        self.assertAlmostEqual(float(l2), float(l0_only), places=6)
        self.assertTrue(torch.isfinite(l1))
        self.assertEqual(info2["n_terms"], 2 * 2)

    def test_decoder_sca_region_loss_matches_forward_attention(self):
        torch.manual_seed(3)
        sca = SourceCrossAttention(dim=8, heads=2, qk_norm="cosine")
        h = torch.randn(1, 4, 8)
        src = torch.randn(1, 5, 8)
        valid = torch.tensor([[True, True, True, False, True]])
        groups = [[{"token_positions": [1, 3], "patch_indices": [0, 2]}]]
        loss, info = sca.region_attention_loss(
            h, src, source_valid=valid, region_groups=groups)
        q = sca.q_proj(sca.norm(h)).view(1, 4, 2, 4).transpose(1, 2)
        k = sca.kv_proj(src).chunk(2, dim=-1)[0].view(1, 5, 2, 4).transpose(1, 2)
        qn = torch.nn.functional.normalize(q.float(), p=2, dim=-1, eps=1e-6)
        kn = torch.nn.functional.normalize(k.float(), p=2, dim=-1, eps=1e-6)
        logits = torch.matmul(qn[0][:, [1, 3], :], kn[0].transpose(-1, -2))
        logits = logits.masked_fill(~valid[0].view(1, 1, 5), float("-inf"))
        p = torch.softmax(logits, dim=-1)
        expected = -(p[..., [0, 2]].sum(-1).clamp_min(1e-30).log()).mean()
        self.assertTrue(torch.isfinite(loss))
        self.assertAlmostEqual(float(loss.detach()), float(expected), places=5)
        self.assertEqual(info["n_terms"], 2 * 2)
        self.assertGreater(info["region_mass_mean"], 0.0)
        self.assertLessEqual(info["region_mass_mean"], 1.0)
        # 全 invalid source -> 与图连通的零
        z, zi = sca.region_attention_loss(
            h, src, source_valid=torch.zeros_like(valid), region_groups=groups)
        self.assertEqual(float(z), 0.0)
        self.assertEqual(zi["n_terms"], 0)

    def test_grounded_phrase_batch_masks_only_targets(self):
        txt = torch.tensor([[1, 4, 5, 6, 2, 0]])
        valid = torch.tensor([[True, True, True, True, True, False]])
        meta = ({"image_id": "x", "groups": [
            {"token_positions": [2, 3], "patch_indices": [0, 1]},
            {"token_positions": [9], "patch_indices": [2]},
        ]},)
        query, mask, groups, count = grounded_phrase_batch(
            txt, meta, pad_id=0, mask_id=10, valid_t=valid, device=txt.device)
        self.assertEqual(mask.tolist(), [[False, False, True, True, False, False]])
        self.assertEqual(query.tolist(), [[1, 4, 10, 10, 2, 0]])
        self.assertEqual(count, 2)
        self.assertEqual(groups[0][0]["token_positions"], [2, 3])
        # 空 groups / 空 meta 返回 None
        self.assertIsNone(grounded_phrase_batch(
            txt, ({"groups": []},), 0, 10, valid, txt.device))
        self.assertIsNone(grounded_phrase_batch(
            txt, (None,), 0, 10, valid, txt.device))


class GroundedRegionAttentionLossTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(0)
        self.img = torch.randn(1, 3, 16, 16)
        self.txt = torch.tensor([[1, 4, 5, 6, 7, 2, 0, 0]])
        self.align = torch.tensor(
            [[False, False, True, True, True, True, False, False]])
        self.cond = torch.tensor(
            [[False, True, False, False, False, False, False, False]])
        self.meta = ({"image_id": "x", "groups": [
            {"occurrence_index": 0, "chain_id": "1",
             "token_positions": [2, 3], "patch_indices": [0, 1],
             "phrase": "a"},
        ]},)

    def _cfg(self, **kw):
        return build_config("tiny", **BASE_KW, **kw)

    def test_default_off_path_has_no_gra_keys(self):
        cfg = self._cfg()
        self.assertEqual(cfg.grounded_region_attn_weight, 0.0)
        self.assertEqual(cfg.grounded_phrase_ce_weight, 0.0)
        model = MultimodalJEPA(cfg, 11)
        model.train()
        total, parts, stats = model(
            self.img, self.txt, pad_id=0, mask_id=10, step=1, total_steps=10,
            diagnostics=False, text_alignment_mask=self.align,
            text_condition_mask=self.cond, region_meta=self.meta)
        self.assertTrue(torch.isfinite(total))
        self.assertNotIn("grounded_phrase_ce", parts)
        self.assertNotIn("grounded_region_attn", parts)
        self.assertNotIn("decoder_region_attn", parts)
        self.assertNotIn("grounded_phrase_ce", stats)
        self.assertNotIn("grounded_region_attn_loss", stats)
        self.assertNotIn("decoder_region_attn_loss", stats)

    def test_lambda_zero_arm_has_phrase_ce_but_no_gra_term(self):
        cfg = self._cfg(grounded_phrase_ce_weight=1.0,
                        grounded_region_attn_weight=0.0)
        model = MultimodalJEPA(cfg, 11)
        model.train()
        total, parts, stats, contrib = losses_mod.forward_losses(
            model, self.img, self.txt, pad_id=0, mask_id=10, step=1,
            total_steps=10, diagnostics=False, return_contrib=True,
            text_alignment_mask=self.align, text_condition_mask=self.cond,
            region_meta=self.meta)
        self.assertTrue(torch.isfinite(total))
        self.assertIn("grounded_phrase_ce", parts)
        self.assertNotIn("grounded_region_attn", parts)
        self.assertNotIn("loss_contrib_grounded_region_attn", contrib)
        self.assertIn("loss_contrib_grounded_phrase_ce", contrib)
        self.assertAlmostEqual(stats["grounded_phrase_target_tokens"], 2.0,
                               places=6)
        self.assertAlmostEqual(
            parts["grounded_phrase_ce"].detach().item(),
            stats["grounded_phrase_ce"], places=5)
        total.backward()
        grads = [p.grad for p in model.parameters() if p.grad is not None]
        self.assertTrue(grads)
        self.assertTrue(all(torch.isfinite(g).all() for g in grads))

    def test_gra_optin_parts_stats_contrib_and_finite_b1_g1(self):
        cfg = self._cfg(grounded_phrase_ce_weight=1.0,
                        grounded_region_attn_weight=0.1)
        model = MultimodalJEPA(cfg, 11)
        model.train()
        total, parts, stats, contrib = losses_mod.forward_losses(
            model, self.img, self.txt, pad_id=0, mask_id=10, step=1,
            total_steps=10, diagnostics=False, return_contrib=True,
            text_alignment_mask=self.align, text_condition_mask=self.cond,
            region_meta=self.meta)
        self.assertTrue(torch.isfinite(total))
        self.assertTrue(torch.isfinite(parts["grounded_region_attn"]))
        self.assertAlmostEqual(
            parts["grounded_region_attn"].detach().item(),
            stats["grounded_region_attn_loss"], places=5)
        self.assertGreater(stats["grounded_region_attn_terms"], 0.0)
        self.assertGreaterEqual(stats["grounded_region_attn_region_mass_mean"], 0.0)
        self.assertLessEqual(stats["grounded_region_attn_region_mass_mean"], 1.0)
        self.assertAlmostEqual(
            float(contrib["loss_contrib_grounded_region_attn"]),
            0.1 * stats["grounded_region_attn_loss"], places=5)
        total.backward()
        grads = [p.grad for p in model.parameters() if p.grad is not None]
        self.assertTrue(grads)
        self.assertTrue(all(torch.isfinite(g).all() for g in grads))
        self.assertTrue(any(g.abs().sum() > 0 for g in grads))

    def test_no_region_meta_is_bypass(self):
        cfg = self._cfg(grounded_phrase_ce_weight=1.0,
                        grounded_region_attn_weight=0.1)
        model = MultimodalJEPA(cfg, 11)
        model.train()
        total, parts, stats = model(
            self.img, self.txt, pad_id=0, mask_id=10, step=1, total_steps=10,
            diagnostics=False, text_alignment_mask=self.align,
            text_condition_mask=self.cond, region_meta=None)
        self.assertTrue(torch.isfinite(total))
        self.assertIn("grounded_phrase_ce", parts)
        self.assertIn("grounded_region_attn", parts)
        self.assertEqual(stats["grounded_region_attn_terms"], 0.0)

    def test_dgra_optin_parts_stats_contrib_and_finite_b1_g1(self):
        cfg = self._cfg(decoder_region_attn_weight=0.1)
        model = MultimodalJEPA(cfg, 11)
        model.train()
        total, parts, stats, contrib = losses_mod.forward_losses(
            model, self.img, self.txt, pad_id=0, mask_id=10, step=1,
            total_steps=10, diagnostics=False, return_contrib=True,
            text_alignment_mask=self.align, text_condition_mask=self.cond,
            region_meta=self.meta)
        self.assertTrue(torch.isfinite(total))
        self.assertTrue(torch.isfinite(parts["decoder_region_attn"]))
        self.assertAlmostEqual(
            parts["decoder_region_attn"].detach().item(),
            stats["decoder_region_attn_loss"], places=5)
        self.assertGreater(stats["decoder_region_attn_terms"], 0.0)
        self.assertGreaterEqual(stats["decoder_region_attn_region_mass_mean"], 0.0)
        self.assertLessEqual(stats["decoder_region_attn_region_mass_mean"], 1.0)
        self.assertAlmostEqual(
            float(contrib["loss_contrib_decoder_region_attn"]),
            0.1 * stats["decoder_region_attn_loss"], places=5)
        total.backward()
        grads = [p.grad for p in model.parameters() if p.grad is not None]
        self.assertTrue(grads)
        self.assertTrue(all(torch.isfinite(g).all() for g in grads))
        self.assertTrue(any(g.abs().sum() > 0 for g in grads))

    def test_dgra_no_region_meta_is_bypass(self):
        cfg = self._cfg(decoder_region_attn_weight=0.1)
        model = MultimodalJEPA(cfg, 11)
        model.train()
        total, parts, stats = model(
            self.img, self.txt, pad_id=0, mask_id=10, step=1, total_steps=10,
            diagnostics=False, text_alignment_mask=self.align,
            text_condition_mask=self.cond, region_meta=None)
        self.assertTrue(torch.isfinite(total))
        self.assertIn("decoder_region_attn", parts)
        self.assertEqual(stats["decoder_region_attn_terms"], 0.0)

    def test_config_validation_and_cli_wiring(self):
        with self.assertRaises(ValueError):
            self._cfg(grounded_region_attn_weight=-0.1)
        with self.assertRaises(ValueError):
            self._cfg(grounded_phrase_ce_weight=float("nan"))
        with self.assertRaises(ValueError):
            self._cfg(decoder_region_attn_weight=-0.1)
        with self.assertRaises(ValueError):
            self._cfg(decoder_region_attn_weight=0.1,
                      decoder_source_cross_attn=False)
        parser = argparse.ArgumentParser()
        add_optin_arguments(parser)
        args = parser.parse_args([
            "--grounded-phrase-ce-weight", "1.0",
            "--grounded-region-attn-weight", "0.1",
            "--decoder-region-attn-weight", "0.2"])
        kw = optin_config_kwargs(args)
        self.assertEqual(kw["grounded_phrase_ce_weight"], 1.0)
        self.assertEqual(kw["grounded_region_attn_weight"], 0.1)
        self.assertEqual(kw["decoder_region_attn_weight"], 0.2)


if __name__ == "__main__":
    unittest.main()
