import tempfile
import unittest

import torch

from model.config import build_config, config_from_checkpoint, validate_cross_modal_config
from model.jepa import MultimodalJEPA
from model.shared_concept import (
    class_balance_weights, concept_labels, shared_concept_loss,
    token_set_mil_loss,
)


class SharedConceptLabelTests(unittest.TestCase):
    def test_present_gold_and_active(self):
        txt = torch.tensor([[4, 5, 0, 0], [6, 0, 0, 0], [1, 2, 3, 0]])
        present, gold, active = concept_labels(
            txt, txt != 0, torch.tensor([4, 5, 6, 7, 8, 9]))
        self.assertEqual(present.sum().item(), 3)
        self.assertEqual(gold.tolist(), [0, 2, 0])
        self.assertEqual(active.tolist(), [True, True, False])
        self.assertEqual(present[0].nonzero().flatten().tolist(), [0, 1])
        self.assertEqual(present[1].nonzero().flatten().tolist(), [2])

    def test_duplicate_caption_word_is_one_present(self):
        txt = torch.tensor([[4, 4, 0]])
        present, gold, active = concept_labels(
            txt, txt != 0, torch.tensor([4, 5, 6]))
        self.assertEqual(present[0].nonzero().flatten().tolist(), [0])
        self.assertEqual(int(gold[0]), 0)
        self.assertTrue(bool(active[0]))


class SharedConceptLossTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(7)
        self.head = torch.nn.Linear(6, 6, bias=False)
        self.img = torch.randn(3, 4, 6, requires_grad=True)
        self.txt = torch.randn(3, 5, 6, requires_grad=True)
        self.valid_i = torch.ones(3, 4, dtype=torch.bool)
        self.txt_ids = torch.tensor([[4, 5, 0, 0, 0], [6, 0, 0, 0, 0], [1, 2, 3, 0, 0]])
        self.valid_t = self.txt_ids != 0
        self.lex = torch.tensor([4, 5, 6, 7, 8, 9])

    def test_text_anchor_updates_head_image_path_updates_tokens(self):
        total, li, lt, info = shared_concept_loss(
            self.head, self.img, self.txt, self.valid_i, self.valid_t,
            self.txt_ids, self.lex)
        self.assertTrue(torch.isfinite(total))
        self.assertGreater(float(li), 0.0)
        self.assertGreater(float(lt), 0.0)
        total.backward()
        self.assertIsNotNone(self.img.grad)
        self.assertGreater(float(self.img.grad.abs().sum()), 0.0)
        self.assertIsNotNone(self.head.weight.grad)
        self.assertGreater(float(self.head.weight.grad.abs().sum()), 0.0)
        # 文本表示 detach：文本编码器本身不接收本项梯度。
        self.assertIsNone(self.txt.grad)
        self.assertEqual(int(info["text_rows"]), 2)
        self.assertEqual(int(info["image_rows"]), 2)

    def test_text_weight_zero_leaves_head_grad_none(self):
        total, _, _, _ = shared_concept_loss(
            self.head, self.img, self.txt, self.valid_i, self.valid_t,
            self.txt_ids, self.lex, text_weight=0.0)
        total.backward()
        self.assertIsNone(self.head.weight.grad)
        self.assertIsNotNone(self.img.grad)

    def test_image_weight_zero_leaves_image_grad_zero(self):
        total, _, _, _ = shared_concept_loss(
            self.head, self.img, self.txt, self.valid_i, self.valid_t,
            self.txt_ids, self.lex, image_weight=0.0)
        total.backward()
        self.assertIsNotNone(self.head.weight.grad)
        self.assertIsNone(self.img.grad)

    def test_no_lexicon_row_returns_connected_zero(self):
        txt_ids = torch.tensor([[1, 2, 3, 0, 0]])
        valid_t = txt_ids != 0
        total, li, lt, info = shared_concept_loss(
            self.head, self.img[:1], self.txt[:1], self.valid_i[:1], valid_t,
            txt_ids, self.lex)
        self.assertEqual(float(total.detach()), 0.0)
        self.assertEqual(int(info["active_rows"]), 0)
        total.backward()
        self.assertTrue(torch.equal(
            self.img.grad, torch.zeros_like(self.img)))

    def test_other_present_word_is_masked_not_negative(self):
        # 行 0 同时出现 4 和 5；若 5 未被 mask，把 5 当预测会与 gold=4 竞争。
        # 用只把 5 方向抬高的 head，loss 不应因该方向无限增大；这里只验证
        # 有限性与有效行计数，不把有限性当作语义正确性。
        with torch.no_grad():
            self.head.weight.zero_()
            self.head.weight[1, 0] = 10.0  # class 5 方向
        total, _, _, info = shared_concept_loss(
            self.head, self.img, self.txt, self.valid_i, self.valid_t,
            self.txt_ids, self.lex)
        self.assertTrue(torch.isfinite(total))
        self.assertEqual(int(info["active_rows"]), 2)

    def test_class_balance_zero_is_identity(self):
        a = shared_concept_loss(
            self.head, self.img, self.txt, self.valid_i, self.valid_t,
            self.txt_ids, self.lex, text_weight=0.0)
        b = shared_concept_loss(
            self.head, self.img, self.txt, self.valid_i, self.valid_t,
            self.txt_ids, self.lex, text_weight=0.0,
            class_prior=torch.full((6,), 1.0 / 6.0), class_balance=0.0)
        self.assertTrue(torch.equal(a[0].detach(), b[0].detach()))
        self.assertTrue(torch.equal(a[1].detach(), b[1].detach()))

    def test_class_balance_weights_normalize_and_upweight_rare(self):
        prior = torch.tensor([0.9, 0.05, 0.05])
        w = class_balance_weights(prior, 1.0)
        self.assertIsNotNone(w)
        self.assertAlmostEqual(float((prior * w).sum()), 1.0, places=6)
        self.assertAlmostEqual(float(w[0]), 1.0 / (3.0 * 0.9), places=5)
        self.assertAlmostEqual(float(w[1]), 1.0 / (3.0 * 0.05), places=5)
        self.assertGreater(float(w[1]), float(w[0]))
        # β=0 不进入加权路径。
        self.assertIsNone(class_balance_weights(prior, 0.0))

    def test_class_balance_absent_class_gets_zero_weight(self):
        prior = torch.tensor([0.6, 0.4, 0.0])
        w = class_balance_weights(prior, 1.0)
        self.assertEqual(float(w[2]), 0.0)
        self.assertAlmostEqual(float((prior * w).sum()), 1.0, places=6)

    def test_class_balance_cap_bounds_weight_and_mass(self):
        prior = torch.tensor([0.9, 0.05, 0.05])
        w = class_balance_weights(prior, 1.0, max_weight=1.0)
        self.assertLessEqual(float(w.max()), 1.0)
        self.assertAlmostEqual(float(w[0]), 1.0 / (3.0 * 0.9), places=5)
        self.assertAlmostEqual(float(w[1]), 1.0, places=6)
        mass = float((prior * w).sum())
        self.assertLess(mass, 1.0)
        self.assertGreater(mass, 0.0)
        with self.assertRaises(ValueError):
            shared_concept_loss(
                self.head, self.img, self.txt, self.valid_i, self.valid_t,
                self.txt_ids, self.lex, class_balance_cap=1.0,
                class_prior=torch.full((6,), 1.0 / 6.0))

    def test_class_balance_requires_prior_and_matching_length(self):
        with self.assertRaises(ValueError):
            shared_concept_loss(
                self.head, self.img, self.txt, self.valid_i, self.valid_t,
                self.txt_ids, self.lex, class_balance=1.0)
        with self.assertRaises(ValueError):
            shared_concept_loss(
                self.head, self.img, self.txt, self.valid_i, self.valid_t,
                self.txt_ids, self.lex, class_balance=1.0,
                class_prior=torch.full((5,), 0.2))
        with self.assertRaises(ValueError):
            shared_concept_loss(
                self.head, self.img, self.txt, self.valid_i, self.valid_t,
                self.txt_ids, self.lex, class_balance=-1.0,
                class_prior=torch.full((6,), 1.0 / 6.0))

    def test_logit_bias_zero_is_identity_and_shift_changes_loss(self):
        base = shared_concept_loss(
            self.head, self.img, self.txt, self.valid_i, self.valid_t,
            self.txt_ids, self.lex, text_weight=0.0)
        zero = shared_concept_loss(
            self.head, self.img, self.txt, self.valid_i, self.valid_t,
            self.txt_ids, self.lex, text_weight=0.0,
            logit_bias=torch.zeros(6))
        self.assertTrue(torch.allclose(base[0], zero[0], atol=1e-7))
        # gold=class 0 的行（row 0）抬高 class 0 logit 后 loss 应下降。
        bias = torch.zeros(6)
        bias[0] = -10.0
        shifted = shared_concept_loss(
            self.head, self.img, self.txt, self.valid_i, self.valid_t,
            self.txt_ids, self.lex, text_weight=0.0, logit_bias=bias)
        self.assertLess(float(shifted[1].detach()), float(base[1].detach()))
        self.assertEqual(float(shifted[3]["logit_bias_norm"]), 10.0)

    def test_logit_bias_length_validation(self):
        with self.assertRaises(ValueError):
            shared_concept_loss(
                self.head, self.img, self.txt, self.valid_i, self.valid_t,
                self.txt_ids, self.lex, text_weight=0.0,
                logit_bias=torch.zeros(5))

    def test_multi_positive_single_word_matches_single_target(self):
        txt_ids = torch.tensor([[4, 0, 0, 0, 0], [6, 0, 0, 0, 0], [8, 0, 0, 0, 0]])
        valid_t = txt_ids != 0
        single = shared_concept_loss(
            self.head, self.img, self.txt, self.valid_i, valid_t,
            txt_ids, self.lex, text_weight=0.0)
        multi = shared_concept_loss(
            self.head, self.img, self.txt, self.valid_i, valid_t,
            txt_ids, self.lex, text_weight=0.0, multi_positive=True)
        self.assertTrue(torch.allclose(single[0], multi[0], atol=1e-6))
        self.assertTrue(torch.allclose(single[1], multi[1], atol=1e-6))

    def test_multi_positive_soft_target_value_and_info(self):
        total, li, _, info = shared_concept_loss(
            self.head, self.img, self.txt, self.valid_i, self.valid_t,
            self.txt_ids, self.lex, text_weight=0.0, multi_positive=True)
        self.assertTrue(torch.isfinite(total))
        self.assertGreater(float(info["multi_words_mean"]), 1.0)
        self.assertGreater(float(info["multi_target_entropy"]), 0.0)
        # 手工重算：同句所有 present 词均匀目标。
        present, _, active = concept_labels(self.txt_ids, self.valid_t, self.lex)
        weight = self.head.weight.detach()
        with torch.no_grad():
            pooled = self.img.mean(dim=1)
            z = torch.nn.functional.normalize(pooled.float(), dim=-1)
            w = torch.nn.functional.normalize(weight.float(), dim=-1)
            logits = (z @ w.t()) / 0.07
            logp = torch.nn.functional.log_softmax(logits, dim=-1)
            target = present.float() / present.float().sum(dim=1, keepdim=True)
            expected = -(target[active] * logp[active]).sum(-1).mean()
        self.assertTrue(torch.allclose(li.detach(), expected, atol=1e-5))

    def test_multi_positive_rejects_class_balance(self):
        with self.assertRaises(ValueError):
            shared_concept_loss(
                self.head, self.img, self.txt, self.valid_i, self.valid_t,
                self.txt_ids, self.lex, text_weight=0.0,
                multi_positive=True, class_balance=1.0,
                class_prior=torch.full((6,), 1.0 / 6.0))

    def test_class_balance_b1_returns_finite_and_logs_weight(self):
        total, li, _, info = shared_concept_loss(
            self.head, self.img[:1], self.txt[:1], self.valid_i[:1],
            self.valid_t[:1], self.txt_ids[:1], self.lex,
            text_weight=0.0, class_balance=1.0,
            class_prior=torch.tensor([0.5, 0.1, 0.1, 0.1, 0.1, 0.1]))
        self.assertTrue(torch.isfinite(total))
        self.assertGreater(float(li.detach()), 0.0)
        self.assertEqual(int(info["prior_classes"]), 6)
        self.assertGreater(float(info["image_weight_mean"]), 0.0)
        total.backward()
        self.assertIsNotNone(self.img.grad)


class SharedConceptModelTests(unittest.TestCase):
    def _cfg(self, **kw):
        values = dict(
            dim=16, hidden_dim=32, depth=1, heads=4, image_size=16, patch_size=8,
            text_max_len=8, flow_heads=2, flow_depth=1, psi_enabled=False,
            anchor_frozen=True, cross_mask=False, flow_enabled=False,
            score_enabled=False, token_spectral_weight=0.0,
            escape_loss_weight=0.0, higher_order_weight=0.0,
            gram_anchor_weight=0.0, curriculum_enabled=False, pac_enabled=False,
            token_center_anchor_weight=0.0, freeze_frontend_txt=False,
            freeze_frontend_img=False, block_mask=False)
        values.update(kw)
        return build_config("tiny", **values)

    def test_default_off_and_validation(self):
        cfg = self._cfg()
        self.assertEqual(cfg.shared_concept_weight, 0.0)
        self.assertIsNone(MultimodalJEPA(cfg, 32).shared_concept_head)
        restored = config_from_checkpoint(dict(cfg.__dict__))
        self.assertEqual(restored.shared_concept_weight, 0.0)
        with self.assertRaises(ValueError):
            validate_cross_modal_config(
                self._cfg(shared_concept_weight=1.0,
                          shared_concept_lexicon_ids=(4,)),
                require_content_ids=True)
        with self.assertRaises(ValueError):
            validate_cross_modal_config(
                self._cfg(shared_concept_weight=1.0,
                          shared_concept_lexicon_ids=(4, 4)),
                require_content_ids=True)
        with self.assertRaises(ValueError):
            self._cfg(shared_concept_class_balance=1.0)
        with self.assertRaises(ValueError):
            self._cfg(shared_concept_class_prior=(0.5, 0.2))
        with self.assertRaises(ValueError):
            self._cfg(shared_concept_class_prior=(-0.1, 1.1))
        with self.assertRaises(ValueError):
            self._cfg(shared_concept_class_balance_cap=1.0)
        ok = self._cfg(shared_concept_class_prior=(0.7, 0.3),
                       shared_concept_class_balance=1.0,
                       shared_concept_class_balance_cap=1.0)
        self.assertAlmostEqual(sum(ok.shared_concept_class_prior), 1.0)
        with self.assertRaises(ValueError):
            self._cfg(shared_concept_logit_bias=(float("nan"),))
        with self.assertRaises(ValueError):
            validate_cross_modal_config(
                self._cfg(shared_concept_weight=0.1,
                          shared_concept_lexicon_ids=(4, 5),
                          shared_concept_logit_bias=(0.0,)),
                require_content_ids=True)
        with self.assertRaises(ValueError):
            self._cfg(shared_concept_multi_positive=True,
                      shared_concept_class_balance=1.0,
                      shared_concept_class_prior=(0.7, 0.3))

    def test_head_and_lexicon_save_restore(self):
        cfg = self._cfg(shared_concept_weight=0.1,
                        shared_concept_lexicon_ids=(4, 5, 6, 7, 8, 9, 10, 11))
        model = MultimodalJEPA(cfg, 32)
        self.assertIsNotNone(model.shared_concept_head)
        self.assertEqual(tuple(model.shared_concept_lexicon_ids.tolist()),
                         (4, 5, 6, 7, 8, 9, 10, 11))
        with torch.no_grad():
            model.shared_concept_head.weight.fill_(0.125)
        with tempfile.TemporaryDirectory() as td:
            path = f"{td}/sc.pt"
            torch.save({"model": model.state_dict(), "cfg": cfg.__dict__,
                        "step": 1, "vocab_size": 32}, path)
            blob = torch.load(path, map_location="cpu", weights_only=False)
            other = MultimodalJEPA(cfg, 32)
            other.load_state_dict_for_restore(blob["model"])
            self.assertTrue(torch.allclose(
                other.shared_concept_head.weight,
                model.shared_concept_head.weight))
            old = {k: v for k, v in blob["model"].items()
                   if not k.startswith("shared_concept_head.")
                   and k != "shared_concept_lexicon_ids"}
            fresh = MultimodalJEPA(cfg, 32)
            fresh.load_state_dict_for_restore(old)

    def test_old_checkpoint_missing_ema_bias_buffers_restores(self):
        # C331: p0h and earlier checkpoints predate the optional cross-step EMA
        # buffers. They must restore with the configured initialization instead
        # of failing the strict missing-key audit.
        ids = (4, 5, 6, 7, 8, 9, 10, 11)
        cfg = self._cfg(shared_concept_weight=0.1,
                        shared_concept_lexicon_ids=ids,
                        shared_concept_logit_bias=(0.2,) * len(ids))
        model = MultimodalJEPA(cfg, 32)
        old = {k: v for k, v in model.state_dict().items()
               if not k.startswith("shared_concept_bias_ema")}
        fresh = MultimodalJEPA(cfg, 32)
        fresh.load_state_dict_for_restore(old)
        self.assertTrue(torch.allclose(
            fresh.shared_concept_bias_ema,
            torch.full((len(ids),), 0.2, dtype=fresh.shared_concept_bias_ema.dtype)))
        self.assertTrue(bool(fresh.shared_concept_bias_ema_ready))

    def test_frozen_anchor_loads_and_freezes(self):
        ids = (4, 5, 6, 7, 8, 9, 10, 11)
        cfg = self._cfg(shared_concept_weight=0.1,
                        shared_concept_lexicon_ids=ids)
        src = MultimodalJEPA(cfg, 32)
        with tempfile.TemporaryDirectory() as td:
            path = f"{td}/anchor.pt"
            torch.save({"weight": src.shared_concept_head.weight.detach().clone(),
                        "ids": list(ids), "tau": cfg.shared_concept_tau}, path)
            cfg2 = self._cfg(
                shared_concept_weight=0.1, shared_concept_lexicon_ids=ids,
                shared_concept_anchor_ckpt=path)
            loaded = MultimodalJEPA(cfg2, 32)
            self.assertTrue(torch.allclose(
                loaded.shared_concept_head.weight,
                src.shared_concept_head.weight))
            self.assertFalse(loaded.shared_concept_head.weight.requires_grad)

    def test_b1_g4_train_step_finite_and_head_updates(self):
        from training.train import train

        cfg = self._cfg(shared_concept_weight=0.05,
                        shared_concept_lexicon_ids=(4, 5, 6, 7, 8, 9, 10, 11))
        model = MultimodalJEPA(cfg, 32)
        before = model.shared_concept_head.weight.detach().clone()
        samples = iter([
            (torch.randn(1, 3, 16, 16), torch.tensor([[4, 5, 6, 7, 0, 0, 0, 0]])),
            (torch.randn(1, 3, 16, 16), torch.tensor([[4, 6, 7, 5, 0, 0, 0, 0]])),
            (torch.randn(1, 3, 16, 16), torch.tensor([[5, 6, 7, 4, 0, 0, 0, 0]])),
            (torch.randn(1, 3, 16, 16), torch.tensor([[6, 7, 4, 5, 0, 0, 0, 0]])),
        ])

        class Writer:
            def __init__(self):
                self.scalars = {}

            def add_scalar(self, key, value, step):
                self.scalars[key, step] = value

            def flush(self):
                pass

        writer = Writer()
        train(model, lambda: next(samples), pad_id=0, mask_id=31,
              device=torch.device("cpu"), steps=1, lr=1e-4, optim="adamw",
              writer=writer, max_grad_norm=1.0, grad_accum=4,
              diag_every=1, schedule_steps=1)
        self.assertTrue(torch.isfinite(torch.tensor(writer.scalars["train/loss", 1])))
        self.assertGreater(writer.scalars["train/shared_concept", 1], 0.0)
        self.assertFalse(torch.equal(before, model.shared_concept_head.weight))

    def test_b1_g4_class_balanced_train_step_finite(self):
        from training.train import train

        ids = (4, 5, 6, 7, 8, 9, 10, 11)
        prior = (0.4, 0.2, 0.1, 0.1, 0.1, 0.05, 0.025, 0.025)
        cfg = self._cfg(shared_concept_weight=0.05,
                        shared_concept_lexicon_ids=ids,
                        shared_concept_class_prior=prior,
                        shared_concept_class_balance=1.0,
                        shared_concept_class_balance_cap=1.0,
                        shared_concept_logit_bias=(0.5,) * 8)
        model = MultimodalJEPA(cfg, 32)
        samples = iter([
            (torch.randn(1, 3, 16, 16), torch.tensor([[4, 5, 6, 7, 0, 0, 0, 0]])),
            (torch.randn(1, 3, 16, 16), torch.tensor([[4, 6, 7, 5, 0, 0, 0, 0]])),
            (torch.randn(1, 3, 16, 16), torch.tensor([[5, 6, 7, 4, 0, 0, 0, 0]])),
            (torch.randn(1, 3, 16, 16), torch.tensor([[10, 11, 4, 5, 0, 0, 0, 0]])),
        ])

        class Writer:
            def __init__(self):
                self.scalars = {}

            def add_scalar(self, key, value, step):
                self.scalars[key, step] = value

            def flush(self):
                pass

        writer = Writer()
        train(model, lambda: next(samples), pad_id=0, mask_id=31,
              device=torch.device("cpu"), steps=1, lr=1e-4, optim="adamw",
              writer=writer, max_grad_norm=1.0, grad_accum=4,
              diag_every=1, schedule_steps=1)
        loss = writer.scalars["train/loss", 1]
        self.assertTrue(torch.isfinite(torch.tensor(loss)))
        self.assertGreater(writer.scalars["train/shared_concept", 1], 0.0)
        self.assertEqual(writer.scalars["train/shared_concept_prior_classes", 1], 8)
        self.assertGreater(
            writer.scalars["train/shared_concept_image_weight_mean", 1], 0.0)
        self.assertLessEqual(
            writer.scalars["train/shared_concept_weight_mass", 1], 1.0)
        self.assertLessEqual(
            writer.scalars["train/shared_concept_weight_max", 1], 1.0)
        self.assertGreater(
            writer.scalars["train/shared_concept_logit_bias_norm", 1], 0.0)

    def test_b1_g4_multi_positive_train_step_finite(self):
        from training.train import train

        ids = (4, 5, 6, 7, 8, 9, 10, 11)
        cfg = self._cfg(shared_concept_weight=0.05,
                        shared_concept_lexicon_ids=ids,
                        shared_concept_multi_positive=True)
        model = MultimodalJEPA(cfg, 32)
        samples = iter([
            (torch.randn(1, 3, 16, 16), torch.tensor([[4, 5, 7, 0, 0, 0, 0, 0]])),
            (torch.randn(1, 3, 16, 16), torch.tensor([[6, 8, 10, 0, 0, 0, 0, 0]])),
            (torch.randn(1, 3, 16, 16), torch.tensor([[9, 11, 4, 6, 0, 0, 0, 0]])),
            (torch.randn(1, 3, 16, 16), torch.tensor([[5, 7, 9, 11, 0, 0, 0, 0]])),
        ])

        class Writer:
            def __init__(self):
                self.scalars = {}

            def add_scalar(self, key, value, step):
                self.scalars[key, step] = value

            def flush(self):
                pass

        writer = Writer()
        train(model, lambda: next(samples), pad_id=0, mask_id=31,
              device=torch.device("cpu"), steps=1, lr=1e-4, optim="adamw",
              writer=writer, max_grad_norm=1.0, grad_accum=4,
              diag_every=1, schedule_steps=1)
        self.assertTrue(torch.isfinite(torch.tensor(writer.scalars["train/loss", 1])))
        self.assertGreater(writer.scalars["train/shared_concept", 1], 0.0)
        self.assertGreater(
            writer.scalars["train/shared_concept_multi_words_mean", 1], 1.0)
        self.assertGreater(
            writer.scalars["train/shared_concept_multi_target_entropy", 1], 0.0)

    def test_b1_g4_token_set_mil_train_step_finite(self):
        from training.train import train

        ids = (4, 5, 6, 7, 8, 9, 10, 11)
        cfg = self._cfg(shared_concept_token_weight=0.05,
                        shared_concept_token_class_ce=True,
                        shared_concept_lexicon_ids=ids)
        model = MultimodalJEPA(cfg, 32)
        self.assertIsNotNone(model.shared_concept_head)
        samples = iter([
            (torch.randn(1, 3, 16, 16), torch.tensor([[4, 5, 7, 0, 0, 0, 0, 0]])),
            (torch.randn(1, 3, 16, 16), torch.tensor([[6, 8, 10, 0, 0, 0, 0, 0]])),
            (torch.randn(1, 3, 16, 16), torch.tensor([[9, 11, 4, 6, 0, 0, 0, 0]])),
            (torch.randn(1, 3, 16, 16), torch.tensor([[5, 7, 9, 11, 0, 0, 0, 0]])),
        ])

        class Writer:
            def __init__(self):
                self.scalars = {}

            def add_scalar(self, key, value, step):
                self.scalars[key, step] = value

            def flush(self):
                pass

        writer = Writer()
        train(model, lambda: next(samples), pad_id=0, mask_id=31,
              device=torch.device("cpu"), steps=1, lr=1e-4, optim="adamw",
              writer=writer, max_grad_norm=1.0, grad_accum=4,
              diag_every=1, schedule_steps=1)
        self.assertTrue(torch.isfinite(torch.tensor(writer.scalars["train/loss", 1])))
        self.assertGreater(
            abs(writer.scalars["train/shared_concept_token", 1]), 0.0)
        self.assertGreater(
            writer.scalars["train/shared_concept_token_active_rows", 1], 0.0)


class TokenSetMilLossTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(11)
        self.head = torch.nn.Linear(6, 6, bias=False)
        self.img = torch.randn(2, 4, 6, requires_grad=True)
        self.txt = torch.randn(2, 5, 6, requires_grad=True)
        self.valid_i = torch.tensor(
            [[True, True, True, False], [True, True, True, True]])
        self.txt_ids = torch.tensor([[4, 5, 0, 0, 0], [6, 0, 0, 0, 0]])
        self.valid_t = self.txt_ids != 0
        self.lex = torch.tensor([4, 5, 6, 7, 8, 9])

    def test_loss_grad_and_anchor_detach(self):
        total, mil, info = token_set_mil_loss(
            self.head, self.img, self.valid_i, self.txt_ids, self.valid_t,
            self.lex)
        self.assertTrue(torch.isfinite(total))
        self.assertTrue(torch.isfinite(mil))
        self.assertEqual(int(info["active_rows"]), 2)
        self.assertAlmostEqual(float(info["words_mean"]), 1.5, places=6)
        total.backward()
        self.assertIsNotNone(self.img.grad)
        self.assertGreater(float(self.img.grad.abs().sum()), 0.0)
        self.assertIsNone(self.head.weight.grad)
        self.assertIsNone(self.txt.grad)

    def test_invalid_tokens_are_masked(self):
        img1 = self.img[:1].detach().clone().requires_grad_(True)
        valid = self.valid_i[:1]
        txt_ids = self.txt_ids[:1]
        valid_t = self.valid_t[:1]
        total1, mil1, _ = token_set_mil_loss(
            self.head, img1, valid, txt_ids, valid_t, self.lex)
        img2 = img1.detach().clone()
        with torch.no_grad():
            img2[:, 3, :] += 5.0
        img2.requires_grad_(True)
        total2, mil2, _ = token_set_mil_loss(
            self.head, img2, valid, txt_ids, valid_t, self.lex)
        self.assertTrue(torch.allclose(total1, total2, atol=1e-6))
        self.assertTrue(torch.allclose(mil1, mil2, atol=1e-6))

    def test_empty_rows_return_connected_zero(self):
        txt_ids = torch.tensor([[1, 2, 3, 0, 0], [1, 2, 3, 0, 0]])
        valid_t = txt_ids != 0
        img = self.img.detach().clone().requires_grad_(True)
        total, _, info = token_set_mil_loss(
            self.head, img, self.valid_i, txt_ids, valid_t, self.lex)
        self.assertEqual(float(total.detach()), 0.0)
        self.assertEqual(int(info["active_rows"]), 0)
        total.backward()
        self.assertTrue(torch.equal(img.grad, torch.zeros_like(img)))

    def test_coverage_nonnegative_and_argument_validation(self):
        total, _, info = token_set_mil_loss(
            self.head, self.img, self.valid_i, self.txt_ids, self.valid_t,
            self.lex, coverage_weight=0.5, coverage_gamma=0.5)
        self.assertGreaterEqual(float(info["coverage"]), 0.0)
        self.assertTrue(torch.isfinite(total))
        with self.assertRaises(ValueError):
            token_set_mil_loss(
                self.head, self.img, self.valid_i, self.txt_ids, self.valid_t,
                self.lex, coverage_gamma=0.0)
        with self.assertRaises(ValueError):
            token_set_mil_loss(
                self.head, self.img, self.valid_i, self.txt_ids, self.valid_t,
                self.lex, tau=0.0)

    def test_class_ce_uses_class_denominator_and_preserves_old_default(self):
        # 单行单正词：class-CE 必须等于 token-LSE logits 的标准 CE。
        img = self.img[1:2].detach().clone().requires_grad_(True)
        valid = self.valid_i[1:2]
        ids = self.txt_ids[1:2]
        valid_t = self.valid_t[1:2]
        total, mil, info = token_set_mil_loss(
            self.head, img, valid, ids, valid_t, self.lex,
            center_tokens=False, class_ce=True)
        z = torch.nn.functional.normalize(img.float(), dim=-1)
        w = torch.nn.functional.normalize(self.head.weight.detach().float(), dim=-1)
        logits = torch.logsumexp(torch.einsum("bld,md->blm", z, w) / 0.07, dim=1)
        expected = torch.nn.functional.cross_entropy(logits, torch.tensor([2]))
        self.assertTrue(torch.allclose(total, expected, atol=1e-6))
        self.assertEqual(info["objective_class_ce"], 1)
        self.assertAlmostEqual(info["class_ce"], float(expected.detach()), places=5)
        # 默认仍是原 token 维覆盖目标，不暗中切换损失。
        old_total, _, old_info = token_set_mil_loss(
            self.head, img, valid, ids, valid_t, self.lex,
            center_tokens=False)
        self.assertEqual(old_info["objective_class_ce"], 0)
        expected_mil = -logits[0, 2]
        self.assertTrue(torch.allclose(old_total, expected_mil, atol=1e-6))
        self.assertGreater(float(abs(old_total - total).detach()), 1e-4)

    def test_config_requires_lexicon_for_token_weight(self):
        cfg = build_config("tiny", dim=16, hidden_dim=32, depth=1, heads=4,
                           image_size=16, patch_size=8, text_max_len=8,
                           shared_concept_token_weight=0.1)
        with self.assertRaises(ValueError):
            validate_cross_modal_config(cfg, require_content_ids=True)
        cfg2 = build_config("tiny", dim=16, hidden_dim=32, depth=1, heads=4,
                            image_size=16, patch_size=8, text_max_len=8,
                            shared_concept_token_weight=0.1,
                            shared_concept_lexicon_ids=(4, 5))
        validate_cross_modal_config(cfg2, require_content_ids=True)
        with self.assertRaises(ValueError):
            build_config("tiny", dim=16, hidden_dim=32, depth=1, heads=4,
                         image_size=16, patch_size=8, text_max_len=8,
                         shared_concept_token_weight=0.1,
                         shared_concept_lexicon_ids=(4, 5),
                         shared_concept_token_coverage_weight=0.1,
                         shared_concept_token_coverage_gamma=0.0)


if __name__ == "__main__":
    unittest.main()
