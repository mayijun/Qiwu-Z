"""DEV §2.2.72：K 模态预测边归一化的独立参考实现与训练接线测试。"""

import json
import os
import tempfile
import unittest
from dataclasses import asdict

import torch

from model.config import build_config, config_from_checkpoint
from model.jepa import MultimodalJEPA
from training import losses as losses_mod
from training.losses import layered_cross_pred_normalize
from training.train import save_checkpoint, train


def edge(q, s, values, valid=None, present=True, weight=1.0):
    if torch.is_tensor(values):
        values = values.detach().clone().to(dtype=torch.float64)
    else:
        values = torch.tensor(values, dtype=torch.float64)
    if values.ndim == 0:
        values = values.reshape(1, 1)
    elif values.ndim == 1:
        values = values.reshape(1, -1)
    if valid is None:
        valid = torch.ones_like(values, dtype=torch.bool)
    elif not torch.is_tensor(valid):
        valid = torch.tensor(valid, dtype=torch.bool)
    if valid.ndim == 0:
        valid = valid.reshape(1, 1)
    return {"target": q, "source": s, "per_pos": values, "valid": valid,
            "source_present": present, "weight": weight}


def reference(edges, *, source_norm="mean", target_norm="mean",
              row_weight="instance", missing="renormalize", coeff=None,
              weights=None, scale=2.0, pair_scale=None, schema=None):
    """直接按文档公式用 Python 标量重算，不复用被测实现的归约结构。"""
    coeff = coeff or {}
    weights = weights or {}
    if pair_scale is not None:
        scale = pair_scale
    qs = list(schema or [])
    for e in edges:
        if e["target"] not in qs:
            qs.append(e["target"])
    qvals = {}
    for q in qs:
        es = [e for e in edges if e["target"] == q]
        if not es:
            qvals[q] = 0.0
            continue
        n = [int(v.sum()) for v in es[0]["valid"]]
        rows = len(n)
        row_losses, row_weights = [], []
        for b in range(rows):
            if n[b] == 0:
                row_losses.append(0.0)
                row_weights.append(0.0)
                continue
            total, wsum = 0.0, 0.0
            for e in es:
                present = e["source_present"]
                if torch.is_tensor(present):
                    present = bool(present.reshape(-1)[b])
                elif isinstance(present, (list, tuple)):
                    present = bool(present[b])
                else:
                    present = bool(present)
                active = present or missing == "legacy_target_only"
                value = float((e["per_pos"][b] * e["valid"][b]).sum()) / n[b]
                ew = float(e.get("weight", 1.0))
                if missing == "fixed_k":
                    total += ew * (value if present else 0.0)
                    wsum += ew
                elif active:
                    total += ew * value
                    wsum += ew
            eligible = n[b] > 0 and (
                missing in ("fixed_k", "legacy_target_only") or wsum > 0)
            if not eligible:
                row_losses.append(0.0)
                row_weights.append(0.0)
                continue
            if source_norm == "mean":
                row_losses.append(total / wsum if wsum > 0 else 0.0)
            else:
                row_losses.append(total)
            if row_weight == "token":
                row_weights.append(float(n[b]))
            else:
                row_weights.append(1.0)
        den = sum(row_weights)
        qvals[q] = (sum(x * w for x, w in zip(row_losses, row_weights)) / den
                    if den > 0 else 0.0)
    if target_norm == "mean":
        if missing == "fixed_k":
            den = len(qs)
        else:
            den = 0
            for q in qs:
                es = [e for e in edges if e["target"] == q]
                if any(bool(e["valid"].any()) for e in es):
                    # 至少一个有效 target 行且 renormalize 时有 source。
                    if missing != "renormalize" or any(
                            bool(p) for e in es
                            for p in (e["source_present"].reshape(-1).tolist()
                                      if torch.is_tensor(e["source_present"])
                                      else (e["source_present"]
                                            if isinstance(e["source_present"], (list, tuple))
                                            else [e["source_present"]]))):
                        den += 1
        total = sum(qvals[q] * coeff.get(q, 1.0) * weights.get(q, 1.0)
                    for q in qs) / max(den, 1)
    else:
        total = sum(qvals[q] * coeff.get(q, 1.0) * weights.get(q, 1.0)
                    for q in qs)
    return total * scale


class NormalizationReferenceTests(unittest.TestCase):
    def assertReference(self, edges, **kw):
        expected = reference(edges, **kw)
        impl_kw = dict(kw)
        if "coeff" in impl_kw:
            impl_kw["target_coeff"] = impl_kw.pop("coeff")
        if "weights" in impl_kw:
            impl_kw["target_weights"] = impl_kw.pop("weights")
        if "schema" in impl_kw:
            impl_kw["target_schema"] = impl_kw.pop("schema")
        actual, info = layered_cross_pred_normalize(edges, **impl_kw)
        self.assertEqual(actual.dtype, torch.float64)
        torch.testing.assert_close(actual, torch.tensor(expected, dtype=torch.float64))
        return actual, info

    def test_k3_six_constant_edges_have_sixth_coefficients(self):
        vals = [1.0, 2.0, 3.0, 4.0, 5.0, 6.0]
        edges = [
            edge("image", "text", vals[0]), edge("image", "audio", vals[1]),
            edge("text", "image", vals[2]), edge("text", "audio", vals[3]),
            edge("audio", "image", vals[4]), edge("audio", "text", vals[5]),
        ]
        loss, _ = self.assertReference(edges, row_weight="instance")
        self.assertEqual(float(loss), sum(vals) / 6 * 2)
        each, _ = layered_cross_pred_normalize(
            edges, row_weight="instance", pair_scale=1.0)
        self.assertEqual(float(each), sum(vals) / 6)
        for source_norm in ("mean", "sum"):
            for target_norm in ("mean", "sum"):
                for row_weight in ("instance", "token"):
                    for missing in ("renormalize", "fixed_k", "legacy_target_only"):
                        with self.subTest(source_norm=source_norm, target_norm=target_norm,
                                          row_weight=row_weight, missing=missing):
                            self.assertReference(
                                edges, source_norm=source_norm, target_norm=target_norm,
                                row_weight=row_weight, missing=missing)

    def test_missing_source_renormalize_fixed_and_legacy(self):
        edges = [edge("image", "text", [[2.0], [4.0]], present=[True, False]),
                 edge("image", "audio", [[6.0], [8.0]], present=[False, False])]
        _, info = self.assertReference(edges, row_weight="instance",
                                       missing="renormalize")
        self.assertEqual(info["targets"]["image"]["active_rows"].item(), 1)
        self.assertIs(info["targets"]["image"]["edges"]["text"]["valid"], True)
        self.assertIs(info["targets"]["image"]["edges"]["audio"]["valid"], False)
        self.assertReference(edges, row_weight="token", missing="fixed_k",
                             schema=["image", "text"])
        self.assertReference(edges, row_weight="token", missing="legacy_target_only")

    def test_b_rows_token_vs_instance_and_padding(self):
        per_pos = torch.tensor([[0.0, 100.0], [1.0, 1.0]], dtype=torch.float64)
        valid = torch.tensor([[True, False], [True, True]])
        edges = [edge("image", "text", per_pos, valid=valid)]
        inst, _ = self.assertReference(edges, row_weight="instance", pair_scale=1.0)
        tok, _ = self.assertReference(edges, row_weight="token", pair_scale=1.0)
        self.assertEqual(float(inst), 0.5)  # 行均值 0 与 1 等权
        self.assertEqual(float(tok), 2.0 / 3.0)
        changed = per_pos.clone(); changed[~valid] = 12345.0
        actual, _ = layered_cross_pred_normalize(
            [edge("image", "text", changed, valid=valid)],
            row_weight="token", pair_scale=1.0)
        self.assertEqual(float(actual), float(tok))

    def test_target_coeff_not_in_mean_denominator(self):
        edges = [edge("image", "text", 2.0), edge("text", "image", 4.0)]
        actual, _ = self.assertReference(
            edges, coeff={"image": 0.0, "text": 1.0}, pair_scale=1.0)
        # 分母仍是两个 active target，图像零门控不把文本放大成 4。
        self.assertEqual(float(actual), 2.0)
        info = layered_cross_pred_normalize(
            edges, target_coeff={"image": 0.0, "text": 1.0},
            pair_scale=1.0)[1]
        self.assertTrue(info["targets"]["image"]["active"])
        self.assertEqual(info["active_targets"], ["image", "text"])

    def test_fixed_k_absent_target_and_empty_schema_slot(self):
        edges = [edge("image", "text", 2.0), edge("text", "image", 4.0)]
        valid = {"audio": torch.zeros(1, 3, dtype=torch.bool)}
        actual, info = layered_cross_pred_normalize(
            edges, missing="fixed_k", target_schema=["image", "text", "audio"],
            target_valid=valid, row_weight="instance", pair_scale=1.0)
        self.assertEqual(float(actual), 2.0)  # (2+4+0)/3
        self.assertFalse(info["targets"]["audio"]["active"])
        self.assertReference(edges, missing="fixed_k", row_weight="instance",
                             schema=["image", "text"])

    def test_renormalize_skips_declared_target_without_edges(self):
        edges = [edge("image", "text", 2.0)]
        loss, info = layered_cross_pred_normalize(
            edges, missing="renormalize", target_schema=["image", "text"],
            row_weight="instance", target_norm="mean", pair_scale=1.0)
        self.assertEqual(float(loss), 2.0)
        self.assertNotIn("text", info["targets"])

    def test_empty_target_connected_zero_and_no_grad(self):
        pred = torch.randn(1, 2, 4, requires_grad=True)
        per_pos = 1.0 - torch.nn.functional.cosine_similarity(
            pred, torch.zeros_like(pred), dim=-1)
        e = edge("image", "text", per_pos.detach().requires_grad_(True),
                 valid=torch.zeros(1, 2, dtype=torch.bool))
        e["per_pos"] = per_pos
        loss, info = layered_cross_pred_normalize([e], pair_scale=2.0)
        self.assertEqual(float(loss), 0.0)
        self.assertFalse(info["targets"]["image"]["active"])
        loss.backward()
        self.assertIsNotNone(pred.grad)
        torch.testing.assert_close(pred.grad, torch.zeros_like(pred))

    def test_gradients_only_active_edges(self):
        a = torch.tensor([[3.0]], dtype=torch.float64, requires_grad=True)
        b = torch.tensor([[5.0]], dtype=torch.float64, requires_grad=True)
        edges = [edge("image", "text", 3.0, present=True),
                 edge("image", "audio", 5.0, present=False)]
        edges[0]["per_pos"] = a
        edges[1]["per_pos"] = b
        loss, _ = layered_cross_pred_normalize(
            edges, missing="renormalize", source_norm="mean", pair_scale=1.0)
        loss.backward()
        self.assertIsNotNone(a.grad)
        self.assertGreater(float(a.grad.abs().sum()), 0.0)
        self.assertEqual(float(b.grad.abs().sum()), 0.0)

    def test_invalid_inputs(self):
        with self.assertRaises(ValueError):
            layered_cross_pred_normalize([])
        with self.assertRaises(ValueError):
            layered_cross_pred_normalize(
                [edge("image", "text", 1.0)], source_norm="bad")
        with self.assertRaises(ValueError):
            layered_cross_pred_normalize(
                [edge("image", "text", 1.0), edge("audio", "image", 2.0)],
                target_schema=["image"], missing="renormalize")


def tiny_cfg(**overrides):
    values = dict(
        dim=16, hidden_dim=16, depth=1, heads=4, image_size=8, patch_size=8,
        text_max_len=4, flow_heads=2, flow_depth=1, psi_enabled=False,
        anchor_frozen=False, flow_enabled=False, score_enabled=False,
        token_spectral_weight=0.0, escape_loss_weight=0.0,
        higher_order_weight=0.0, gram_anchor_weight=0.0,
        curriculum_enabled=False, pac_enabled=False,
        cross_text_all_mask_query=False, cross_mask=True,
    )
    values.update(overrides)
    return build_config("tiny", **values)


class ModelIntegrationTests(unittest.TestCase):
    """forward_losses 读取 model.cfg，因此每个配置必须各自建模。

    只比较损失归一化配置时，这些字段不改变参数形状；第二个模型加载同一份
    state_dict，保证差异只来自归一化口径，而不是两份随机初始化。
    """

    @staticmethod
    def _model(cfg, ref=None):
        model = MultimodalJEPA(cfg, 32).eval()
        if ref is not None:
            model.load_state_dict(ref.state_dict())
        return model

    def _run(self, model, image, ids):
        first_text = ids.clone()
        first_text[:, 1] = 10
        second_text = ids.clone()
        second_text[:, 2] = 10
        with torch.no_grad(), unittest.mock.patch.object(
                losses_mod, "mask_text", side_effect=[first_text, second_text]), \
                unittest.mock.patch.object(
                    losses_mod, "mask_patches",
                    return_value=torch.zeros(1, 1, dtype=torch.bool)):
            return losses_mod.forward_losses(
                model, image, ids, pad_id=7, mask_id=10, step=1,
                total_steps=10, diagnostics=False)

    def test_layered_k2_token_sum_scale_one_matches_legacy(self):
        torch.manual_seed(771)
        image = torch.randn(2, 3, 8, 8)
        ids = torch.tensor([[1, 2, 3, 7], [1, 2, 3, 4]])
        legacy_cfg = tiny_cfg()
        layered_cfg = tiny_cfg(
            cross_pred_normalization="layered",
            cross_pred_source_norm="mean",
            cross_pred_target_norm="sum",
            cross_pred_row_weight="token",
            cross_pred_missing="legacy_target_only",
            cross_pred_pair_scale=1.0,
        )
        ref = self._model(legacy_cfg)
        legacy_loss, legacy_parts, _ = self._run(ref, image, ids)
        layered_loss, layered_parts, _ = self._run(
            self._model(layered_cfg, ref), image, ids)
        torch.testing.assert_close(
            layered_parts["cross_pred_img"], legacy_parts["cross_pred_img"],
            rtol=1e-5, atol=1e-6)
        torch.testing.assert_close(
            layered_parts["cross_pred_txt"], legacy_parts["cross_pred_txt"],
            rtol=1e-5, atol=1e-6)
        torch.testing.assert_close(
            layered_parts["cross_pred"], legacy_parts["cross_pred"],
            rtol=1e-5, atol=1e-6)
        # PAC 关闭时两门控均为 1；总 cross_pred 加权项也必须相同。
        torch.testing.assert_close(
            layered_loss, legacy_loss, rtol=1e-5, atol=1e-5)

    def test_layered_k2_l1_matches_legacy(self):
        torch.manual_seed(773)
        image = torch.randn(1, 3, 8, 8)
        ids = torch.tensor([[1, 2, 3, 7]])
        legacy_cfg = tiny_cfg(cross_pred_loss="l1")
        layered_cfg = tiny_cfg(
            cross_pred_loss="l1", cross_pred_normalization="layered",
            cross_pred_target_norm="sum", cross_pred_row_weight="token",
            cross_pred_missing="legacy_target_only", cross_pred_pair_scale=1.0)
        ref = self._model(legacy_cfg)
        legacy_loss, legacy_parts, _ = self._run(ref, image, ids)
        layered_loss, layered_parts, _ = self._run(
            self._model(layered_cfg, ref), image, ids)
        torch.testing.assert_close(layered_parts["cross_pred"], legacy_parts["cross_pred"],
                                   rtol=1e-5, atol=1e-6)
        torch.testing.assert_close(layered_loss, legacy_loss, rtol=1e-5, atol=1e-5)

    def test_b1_recommended_layered_is_algebraically_identical_to_legacy(self):
        """B=1 且两模态齐全时，推荐 layered 配置与 legacy 完全等价。

        source mean 在单 source 时不改变边值；target mean 除以 2 后由
        pair_scale=2 还原；B=1 只有一行，instance 与 token 行权相同。
        因此该配置下做远程 A/B 只会得到逐值相同的曲线。
        """
        torch.manual_seed(774)
        image = torch.randn(1, 3, 8, 8)
        ids = torch.tensor([[1, 2, 3, 7]])
        ref = self._model(tiny_cfg())
        legacy_loss, legacy_parts, _ = self._run(ref, image, ids)
        layered_cfg = tiny_cfg(
            cross_pred_normalization="layered",
            cross_pred_source_norm="mean",
            cross_pred_target_norm="mean",
            cross_pred_row_weight="instance",
            cross_pred_missing="renormalize",
            cross_pred_pair_scale=2.0)
        layered_loss, layered_parts, _ = self._run(
            self._model(layered_cfg, ref), image, ids)
        torch.testing.assert_close(
            layered_parts["cross_pred"], legacy_parts["cross_pred"],
            rtol=1e-6, atol=1e-7)
        torch.testing.assert_close(
            layered_loss, legacy_loss, rtol=1e-6, atol=1e-6)

    def test_b2_unequal_token_counts_instance_differs_from_token(self):
        """B>1 且各行有效长度不同时，instance 与 token 行权必然分叉。

        这是当前唯一能被远程训练观测到的归一化差异（前提是允许 B>1）。
        """
        torch.manual_seed(775)
        cfg = tiny_cfg(cross_pred_normalization="layered",
                       cross_pred_source_norm="mean",
                       cross_pred_target_norm="mean",
                       cross_pred_missing="renormalize",
                       cross_pred_pair_scale=2.0)
        image = torch.randn(2, 3, 8, 8)
        # 掩码后两行有效文本长度分别为 3 与 2，token 行权与 instance 行权才会分叉。
        ids = torch.tensor([[1, 2, 3, 7], [1, 7, 7, 7]])
        token_cfg = tiny_cfg(cross_pred_normalization="layered",
                             cross_pred_source_norm="mean",
                             cross_pred_target_norm="mean",
                             cross_pred_row_weight="token",
                             cross_pred_missing="renormalize",
                             cross_pred_pair_scale=2.0)
        ref = self._model(cfg)
        _, inst_parts, _ = self._run(ref, image, ids)
        _, tok_parts, _ = self._run(self._model(token_cfg, ref), image, ids)
        self.assertFalse(torch.allclose(
            inst_parts["cross_pred"], tok_parts["cross_pred"],
            rtol=1e-6, atol=1e-7))

    def test_b1_g1_g4_update_and_checkpoint_roundtrip(self):
        for accum in (1, 4):
            with self.subTest(accum=accum):
                cfg = tiny_cfg(
                    anchor_frozen=True,
                    cross_pred_normalization="layered",
                    cross_pred_source_norm="mean",
                    cross_pred_target_norm="mean",
                    cross_pred_row_weight="instance",
                    cross_pred_missing="renormalize",
                    cross_pred_pair_scale=2.0,
                )
                torch.manual_seed(772 + accum)
                model = MultimodalJEPA(cfg, 32)
                param = next(p for p in model.text_online.core.parameters()
                             if p.ndim == 2 and p.requires_grad)
                before = param.detach().clone()
                sample = (torch.randn(1, 3, 8, 8),
                          torch.tensor([[1, 2, 3, 7]]))
                train(model, lambda: sample, pad_id=7, mask_id=10,
                      device=torch.device("cpu"), steps=1, lr=1e-4,
                      optim="adamw", max_grad_norm=1.0, grad_accum=accum,
                      diag_every=1, schedule_steps=1)
                self.assertFalse(torch.equal(before, param.detach()))
                self.assertTrue(torch.isfinite(param.detach()).all())
                with tempfile.TemporaryDirectory() as d:
                    path = os.path.join(d, "cp_layered.pt")
                    save_checkpoint(path, model, cfg, 32, step=1)
                    blob = torch.load(path, map_location="cpu", weights_only=False)
                    restored_cfg = config_from_checkpoint(blob["cfg"])
                    self.assertEqual(restored_cfg.cross_pred_normalization, "layered")
                    self.assertEqual(restored_cfg.cross_pred_row_weight, "instance")
                    self.assertEqual(restored_cfg.cross_pred_missing, "renormalize")
                    restored = MultimodalJEPA(restored_cfg, 32)
                    result = restored.load_state_dict_for_restore(blob["model"])
                    self.assertEqual(result.unexpected_keys, [])


class ConfigTests(unittest.TestCase):
    def test_legacy_checkpoint_migration_and_roundtrip(self):
        cfg = build_config("tiny")
        raw = asdict(cfg)
        for key in ("cross_pred_normalization", "cross_pred_source_norm",
                    "cross_pred_target_norm", "cross_pred_row_weight",
                    "cross_pred_missing", "cross_pred_pair_scale",
                    "cross_pred_target_weights"):
            raw.pop(key, None)
        restored = config_from_checkpoint(raw)
        self.assertEqual(restored.cross_pred_normalization, "legacy")
        self.assertEqual(restored.cross_pred_missing, "legacy_target_only")
        layered = build_config("tiny", cross_pred_normalization="layered",
                               cross_pred_missing="renormalize",
                               cross_pred_target_weights=json.dumps({"image": 0.5}))
        again = config_from_checkpoint(asdict(layered))
        self.assertEqual(again.cross_pred_normalization, "layered")
        self.assertEqual(again.cross_pred_pair_scale, 2.0)
        with self.assertRaises(ValueError):
            build_config("tiny", cross_pred_normalization="bad")
        with self.assertRaises(ValueError):
            build_config("tiny", cross_pred_target_weights="[]")
        with self.assertRaises(ValueError):
            build_config("tiny", cross_pred_pair_scale=0.0)


if __name__ == "__main__":
    unittest.main()
