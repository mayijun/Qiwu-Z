"""§2.2.54 C253：同图 phrase–region margin 的损失代数与训练接入。"""
import unittest

import torch

from dev.probe_region_margin import _pair_metrics
from model.config import build_config, config_from_checkpoint
from model.jepa import MultimodalJEPA
from training.losses import region_phrase_margin_loss


def _cfg(**overrides):
    values = dict(
        dim=8, hidden_dim=8, depth=1, heads=2, image_size=16, patch_size=8,
        text_max_len=8, flow_heads=2, flow_depth=1, psi_enabled=False,
        anchor_frozen=False, flow_enabled=False, score_enabled=False,
        token_spectral_weight=0.0, escape_loss_weight=0.0,
        higher_order_weight=0.0, gram_anchor_weight=0.0,
        curriculum_enabled=False, pac_enabled=False, cross_mask=False,
        region_phrase_margin_weight=0.1, region_phrase_margin=0.1)
    values.update(overrides)
    return build_config("tiny", **values)


def _tokens(rows):
    """rows: list of per-token vectors -> [1, N, d] float tensor."""
    return torch.stack([torch.stack(row) for row in [rows]], dim=0)


def _group(patch_indices, token_positions, phrase):
    return {"patch_indices": list(patch_indices),
            "token_positions": list(token_positions),
            "phrase": phrase}


def _inputs():
    e0 = torch.tensor([1.0, 0.0, 0.0, 0.0])
    e1 = torch.tensor([0.0, 1.0, 0.0, 0.0])
    zero = torch.zeros(4)
    image = _tokens([e0, e1, e0, e1, zero, zero, zero, zero])
    text = _tokens([e0, e1, e0, e1, zero, zero, zero, zero])
    valid = torch.ones(1, 8, dtype=torch.bool)
    meta = [{"groups": [
        _group([0, 2], [0, 2], "a man"),
        _group([1, 3], [1, 3], "a woman"),
    ]}]
    return image, text, valid, valid, meta


class RegionPhraseMarginTests(unittest.TestCase):
    def setUp(self):
        self.cfg = _cfg()

    def test_default_off_and_old_checkpoint_compat(self):
        off = _cfg(region_phrase_margin_weight=0.0)
        self.assertEqual(off.region_phrase_margin_weight, 0.0)
        restored = config_from_checkpoint(
            {k: v for k, v in vars(off).items()
             if k != "region_phrase_margin_weight"})
        self.assertEqual(restored.region_phrase_margin_weight, 0.0)
        self.assertEqual(restored.region_phrase_margin, 0.1)

    def test_aligned_pairs_have_zero_loss(self):
        image, text, iv, tv, meta = _inputs()
        loss, info = region_phrase_margin_loss(
            image, text, iv, tv, meta, self.cfg)
        self.assertTrue(info["valid"])
        self.assertEqual(info["images"], 1)
        self.assertEqual(info["pairs"], 2)
        self.assertEqual(float(loss), 0.0)
        self.assertAlmostEqual(info["gap"], 1.0, places=5)

    def test_constant_scores_give_margin(self):
        image = torch.ones(1, 4, 4)
        text = torch.ones(1, 4, 4)
        valid = torch.ones(1, 4, dtype=torch.bool)
        meta = [{"groups": [
            _group([0], [0], "a"),
            _group([1], [1], "b"),
        ]}]
        loss, info = region_phrase_margin_loss(
            image, text, valid, valid, meta, self.cfg)
        self.assertTrue(info["valid"])
        self.assertAlmostEqual(float(loss), 0.1, places=6)

    def test_single_group_and_overlapping_regions_are_invalid(self):
        image, text, valid, _, _ = _inputs()
        single = [{"groups": [_group([0], [0], "a")]}]
        loss, info = region_phrase_margin_loss(
            image, text, valid, valid, single, self.cfg)
        self.assertEqual(float(loss), 0.0)
        self.assertFalse(info["valid"])
        overlap = [{"groups": [
            _group([0, 2], [0, 2], "a"),
            _group([0, 2], [1, 3], "b"),
        ]}]
        loss, info = region_phrase_margin_loss(
            image, text, valid, valid, overlap, self.cfg)
        self.assertEqual(float(loss), 0.0)
        self.assertFalse(info["valid"])

    def test_permutation_invariance(self):
        image, text, iv, tv, meta = _inputs()
        loss_a, _ = region_phrase_margin_loss(
            image, text, iv, tv, meta, self.cfg)
        swapped = [{"groups": list(reversed(meta[0]["groups"]))}]
        loss_b, _ = region_phrase_margin_loss(
            image, text, iv, tv, swapped, self.cfg)
        self.assertAlmostEqual(float(loss_a), float(loss_b), places=6)

    def test_misaligned_pairs_backward(self):
        e0 = torch.tensor([1.0, 0.0, 0.0, 0.0])
        e1 = torch.tensor([0.0, 1.0, 0.0, 0.0])
        image = _tokens([e0, e1, e0, e1]).requires_grad_(True)
        text = _tokens([e1, e0, e1, e0]).requires_grad_(True)
        valid = torch.ones(1, 4, dtype=torch.bool)
        meta = [{"groups": [
            _group([0, 2], [0, 2], "a"),
            _group([1, 3], [1, 3], "b"),
        ]}]
        loss, info = region_phrase_margin_loss(
            image, text, valid, valid, meta, self.cfg)
        self.assertTrue(info["valid"])
        self.assertGreater(float(loss.detach()), 1.0)
        loss.backward()
        for grad in (image.grad, text.grad):
            self.assertIsNotNone(grad)
            self.assertTrue(torch.isfinite(grad).all())

    def test_probe_pair_metrics(self):
        e0 = torch.tensor([1.0, 0.0, 0.0, 0.0])
        e1 = torch.tensor([0.0, 1.0, 0.0, 0.0])
        groups = [
            {"phrase": "a", "patch_indices": [0], "token_positions": [0]},
            {"phrase": "b", "patch_indices": [1], "token_positions": [1]},
        ]
        metrics = _pair_metrics(
            groups, torch.stack([e0, e1]), torch.stack([e0, e1]))
        self.assertEqual(metrics["n_queries"], 2)
        self.assertEqual(metrics["top1"], 1.0)
        self.assertAlmostEqual(metrics["margin"], 1.0, places=6)
        overlap = [
            {"phrase": "a", "patch_indices": [0], "token_positions": [0]},
            {"phrase": "b", "patch_indices": [0], "token_positions": [1]},
        ]
        self.assertIsNone(_pair_metrics(
            overlap, torch.stack([e0, e1]), torch.stack([e0, e1])))

    def test_negative_margin_rejected(self):
        image, text, iv, tv, meta = _inputs()
        bad = _cfg(region_phrase_margin=-0.1)
        with self.assertRaises(ValueError):
            region_phrase_margin_loss(image, text, iv, tv, meta, bad)

    def test_b1_g4_training_update(self):
        from training.train import train
        torch.manual_seed(253)
        model = MultimodalJEPA(_cfg(), 32)
        before = model.img_from_txt.out.weight.detach().clone()
        image = torch.randn(1, 3, 16, 16)
        text = torch.tensor([[1, 2, 3, 4, 0, 0, 0, 0]])
        meta = ({"groups": [
            _group([0, 1], [1, 2], "a"),
            _group([2, 3], [3], "b"),
        ]},)

        def batch():
            batch.last_regions = meta
            return image, text

        train(model, batch, pad_id=0, mask_id=10, device=torch.device("cpu"),
              steps=1, lr=1e-4, optim="adamw", max_grad_norm=1.0,
              grad_accum=4, diag_every=1, schedule_steps=1)
        self.assertFalse(torch.equal(
            before, model.img_from_txt.out.weight.detach()))


if __name__ == "__main__":
    unittest.main()
