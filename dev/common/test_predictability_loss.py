"""DEV §2.2.312 PSO-Loss v1 A1a 工具级不变量测试。

覆盖离线 manifest fail-closed 校验、归一化权重构造、加权 CE 公式、tiny 模型
forward_losses 的 A1a 集成（含空目标/B=1 单样本）与 config 校验边界。
"""
from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

import torch
import torch.nn.functional as F

from model.config import build_config
from model import MultimodalJEPA
from training import losses as losses_mod
from training.optin import predictability as pso


def _write_manifest(path: Path, records: list[dict], a_mean: float = 0.5) -> None:
    meta = {"type": "meta", "schema": pso.SCHEMA, "a_mean": a_mean,
            "calibration_sha": "calib" * 12}
    lines = [json.dumps(meta, ensure_ascii=False)]
    lines += [json.dumps(r, ensure_ascii=False) for r in records]
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


class PredictabilityLossTest(unittest.TestCase):
    def test_manifest_and_shared_weights(self):
        with tempfile.TemporaryDirectory() as td:
            mp = Path(td) / "weights.jsonl"
            _write_manifest(mp, [
                {"image_path": "imgA", "positions": [1, 2], "p_cross": [0.25, 1.0]},
                {"image_path": "imgB", "positions": [1, 2], "p_cross": [0.5, 0.0]},
            ], a_mean=0.5)
            cfg = type("C", (), {
                "predictability_weights_manifest": str(mp),
                "predictability_manifest_sha": "",
                "predictability_weight_cap": 10.0,
            })()
            target_mask = torch.tensor([[False, True, True, False],
                                        [False, True, True, False]])
            w, info = pso.build_shared_weights(cfg, ("imgA", "imgB"), target_mask, 4, torch.device("cpu"))
            torch.testing.assert_close(w[0], torch.tensor([0.0, 0.5, 2.0, 0.0]))
            torch.testing.assert_close(w[1], torch.tensor([0.0, 1.0, 0.0, 0.0]))
            self.assertAlmostEqual(info["predictability_manifest_a_mean"], 0.5)
            self.assertAlmostEqual(info["predictability_weight_mean"], (0.5 + 2.0 + 1.0 + 0.0) / 4)
            self.assertAlmostEqual(info["predictability_weight_max"], 2.0)
            self.assertAlmostEqual(info["predictability_weight_zero_frac"], 0.25)
            # cap 截断
            cfg.predictability_weight_cap = 1.5
            w2, _ = pso.build_shared_weights(cfg, ("imgA",), target_mask[:1], 4, torch.device("cpu"))
            torch.testing.assert_close(w2[0], torch.tensor([0.0, 0.5, 1.5, 0.0]))
            # 缺失 key / 位置错位 / SHA 错 / a_mean 非正 fail-closed
            with self.assertRaises(ValueError):
                pso.build_shared_weights(cfg, ("missing",), target_mask[:1], 4, torch.device("cpu"))
            with self.assertRaises(ValueError):
                pso.build_shared_weights(cfg, ("imgA",), torch.tensor([[False, True, False, True]]), 4, torch.device("cpu"))
            # 子集目标位（E008 dense_ce=0 随机 50% 目标）允许；只取 manifest 中对应位置
            w_sub, _ = pso.build_shared_weights(
                cfg, ("imgA",), torch.tensor([[False, True, False, False]]), 4, torch.device("cpu"))
            torch.testing.assert_close(w_sub[0], torch.tensor([0.0, 0.5, 0.0, 0.0]))
            cfg.predictability_manifest_sha = "0" * 64
            with self.assertRaises(ValueError):
                pso.build_shared_weights(cfg, ("imgA",), target_mask[:1], 4, torch.device("cpu"))
            bad = Path(td) / "bad.jsonl"
            _write_manifest(bad, [{"image_path": "imgA", "positions": [1], "p_cross": [0.5]}], a_mean=0.0)
            cfg2 = type("C", (), {
                "predictability_weights_manifest": str(bad),
                "predictability_manifest_sha": "",
                "predictability_weight_cap": 10.0,
            })()
            with self.assertRaises(ValueError):
                pso.build_shared_weights(cfg2, ("imgA",), torch.tensor([[False, True, False, False]]), 4, torch.device("cpu"))

    def test_weighted_ce_formula_and_empty_target(self):
        cfg = build_config("tiny", dim=16, hidden_dim=16, depth=1, heads=4,
                           image_size=8, patch_size=8, text_max_len=4, flow_heads=2,
                           flow_depth=1, psi_enabled=False, anchor_frozen=False,
                           cross_mask=False, flow_enabled=False, score_enabled=False,
                           token_spectral_weight=0.0, escape_loss_weight=0.0,
                           higher_order_weight=0.0, gram_anchor_weight=0.0)
        model = MultimodalJEPA(cfg, 32)
        model.eval()
        torch.manual_seed(0)
        z = torch.randn(2, 4, cfg.dim)
        targets = torch.tensor([[2, 3, 4, 0], [5, 6, 0, 0]])
        weights = torch.tensor([[1.0, 2.0, 3.0, 0.0], [0.0, 4.0, 0.0, 0.0]])
        loss_w, logits, valid = losses_mod.text_reconstruction_loss(
            model.text_decoder, z, targets, pad_id=0, loss_valid=targets != 0,
            loss_weights=weights)
        per = F.cross_entropy(logits, targets[valid], reduction="none")
        expected = (per * weights[valid]).sum() / valid.sum()
        torch.testing.assert_close(loss_w, expected)
        loss_1, logits_1, valid_1 = losses_mod.text_reconstruction_loss(
            model.text_decoder, z, targets, pad_id=0, loss_valid=targets != 0,
            loss_weights=torch.ones_like(weights))
        loss_u, _, _ = losses_mod.text_reconstruction_loss(
            model.text_decoder, z, targets, pad_id=0, loss_valid=targets != 0)
        torch.testing.assert_close(loss_1, loss_u)
        # 空有效目标返回连接零，不 NaN
        empty = torch.zeros_like(targets)
        loss_e, _, valid_e = losses_mod.text_reconstruction_loss(
            model.text_decoder, z, empty, pad_id=0, loss_valid=empty != 0,
            loss_weights=weights)
        self.assertEqual(float(loss_e.detach()), 0.0)
        self.assertFalse(bool(valid_e.any()))
        # 非法权重 fail-closed
        with self.assertRaises(ValueError):
            losses_mod.text_reconstruction_loss(
                model.text_decoder, z, targets, pad_id=0, loss_weights=-weights)
        with self.assertRaises(ValueError):
            losses_mod.text_reconstruction_loss(
                model.text_decoder, z, targets, pad_id=0,
                loss_weights=torch.full_like(weights, float("nan")))

    def test_config_validation_boundaries(self):
        with tempfile.TemporaryDirectory() as td:
            mp = Path(td) / "w.jsonl"
            _write_manifest(mp, [{"image_path": "imgA", "positions": [1, 2], "p_cross": [0.5, 1.0]}])
            base = dict(
                dim=16, hidden_dim=16, depth=1, heads=4, image_size=8, patch_size=8,
                text_max_len=4, flow_heads=2, flow_depth=1, psi_enabled=False,
                anchor_frozen=False, cross_mask=False, flow_enabled=False,
                score_enabled=False, token_spectral_weight=0.0, escape_loss_weight=0.0,
                higher_order_weight=0.0, gram_anchor_weight=0.0,
                cross_text_all_mask_query=True, cross_text_dense_ce=True,
                predictability_stratified_loss=True,
                predictability_weights_manifest=str(mp),
            )
            cfg = build_config("tiny", **base)
            self.assertTrue(cfg.predictability_stratified_loss)
            self.assertFalse(cfg.predictability_residual_stopgrad)
            with self.assertRaises(ValueError):
                build_config("tiny", **{**base, "predictability_residual_stopgrad": True})
            with self.assertRaises(ValueError):
                build_config("tiny", **{**base, "predictability_apply_jepa": True})
            # dense_ce 可关闭（E008 原配方，单变量只改权重）；仍必须 all_mask_query
            cfg_dense_off = build_config("tiny", **{**base, "cross_text_dense_ce": False})
            self.assertFalse(cfg_dense_off.cross_text_dense_ce)
            with self.assertRaises(ValueError):
                build_config("tiny", **{**base, "cross_text_query_mask_choices": ("single",)})
            with self.assertRaises(ValueError):
                build_config("tiny", **{**base, "cross_text_all_mask_query": False})
            with self.assertRaises(ValueError):
                build_config("tiny", **{**base, "predictability_weights_manifest": ""})
            with self.assertRaises(ValueError):
                build_config("tiny", **{**base, "pgsa_nrs_enabled": True})

    def test_forward_losses_a1a_tiny(self):
        with tempfile.TemporaryDirectory() as td:
            mp = Path(td) / "w.jsonl"
            _write_manifest(mp, [
                {"image_path": "imgA", "positions": [1, 2], "p_cross": [0.5, 1.0]},
            ], a_mean=0.5)
            base = dict(
                dim=16, hidden_dim=16, depth=1, heads=4, image_size=8, patch_size=8,
                text_max_len=4, flow_heads=2, flow_depth=1, psi_enabled=False,
                anchor_frozen=False, cross_mask=False, flow_enabled=False,
                score_enabled=False, token_spectral_weight=0.0, escape_loss_weight=0.0,
                higher_order_weight=0.0, gram_anchor_weight=0.0,
                cross_text_all_mask_query=True, cross_text_dense_ce=True,
                predictability_stratified_loss=True,
                predictability_weights_manifest=str(mp),
                predictability_shared_weight=0.5, predictability_weight_cap=10.0,
            )
            cfg = build_config("tiny", **base)
            model = MultimodalJEPA(cfg, 32)
            model.eval()
            torch.manual_seed(1)
            img = torch.randn(1, 3, 8, 8)
            ids = torch.tensor([[1, 2, 3, 4]])
            amask = torch.tensor([[False, True, True, False]])
            with torch.no_grad():
                total, parts, stats = losses_mod.forward_losses(
                    model, img, ids, pad_id=0, mask_id=10, step=1, total_steps=10,
                    diagnostics=False, image_keys=("imgA",), text_alignment_mask=amask)
            self.assertTrue(bool(torch.isfinite(total)))
            # B=1 单样本反向：加权 CE 对参数梯度有限且非全零
            model.train()
            total_b, _, _ = losses_mod.forward_losses(
                model, img, ids, pad_id=0, mask_id=10, step=1, total_steps=10,
                diagnostics=False, image_keys=("imgA",), text_alignment_mask=amask)
            total_b.backward()
            grads = [p.grad for p in model.parameters() if p.grad is not None]
            self.assertTrue(grads)
            self.assertTrue(all(bool(torch.isfinite(g).all()) for g in grads))
            self.assertTrue(any(float(g.abs().sum()) > 0.0 for g in grads))
            model.zero_grad(set_to_none=True)
            model.eval()
            self.assertAlmostEqual(stats["predictability_manifest_a_mean"], 0.5)
            self.assertAlmostEqual(stats["predictability_weight_mean"], 1.5)
            self.assertAlmostEqual(stats["predictability_shared_weight"], 0.5)
            self.assertIn("predictability_cross_ce_weighted", stats)
            self.assertIn("predictability_cross_ce_unweighted", stats)
            self.assertGreater(float(parts["cross_txt"]), 0.0)
            # 默认关闭路径不产生 pso stats
            cfg_off = build_config("tiny", **{**base, "predictability_stratified_loss": False})
            model_off = MultimodalJEPA(cfg_off, 32)
            model_off.eval()
            with torch.no_grad():
                _, _, stats_off = losses_mod.forward_losses(
                    model_off, img, ids, pad_id=0, mask_id=10, step=1, total_steps=10,
                    diagnostics=False, text_alignment_mask=amask)
            self.assertNotIn("predictability_weight_mean", stats_off)
            # 缺 image_keys fail-closed
            with self.assertRaises(ValueError):
                losses_mod.forward_losses(
                    model, img, ids, pad_id=0, mask_id=10, step=1, total_steps=10,
                    diagnostics=False, text_alignment_mask=amask)


if __name__ == "__main__":
    unittest.main()
