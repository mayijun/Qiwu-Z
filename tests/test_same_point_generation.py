import os
import tempfile
import unittest

import torch

from model.config import build_config, config_from_checkpoint
from model.jepa import MultimodalJEPA
from training.losses import forward_losses, text_reconstruction_loss
from training.train import apply_c111_resume_overrides, save_checkpoint, train


def tiny_cfg(**overrides):
    values = dict(
        dim=16, hidden_dim=16, depth=1, heads=4, image_size=16,
        patch_size=8, text_max_len=8, flow_heads=2, flow_depth=1,
        psi_enabled=False, anchor_frozen=False, flow_enabled=False,
        score_enabled=False, token_spectral_weight=0.0,
        escape_loss_weight=0.0, higher_order_weight=0.0,
        gram_anchor_weight=0.0, curriculum_enabled=False,
        pac_enabled=False, cross_mask=True, cross_mask_weight=0.5,
        cross_text_all_mask_query=True, cross_text_dense_ce=True,
        cross_pred_query_mode="legacy", good_view_enabled=False,
        native_pool_distill_weight=0.0, native_pool_residual_weight=0.0,
        sample_contrast_weight=0.0, paired_contrast_weight=0.0,
        frozen_bank_weight=0.0, teacher_key_contrast_weight=0.0,
        cross_pred_pool_residual_weight=0.0, stat_pred_weight=0.0,
        stat_pred_img_weight=0.0, region_jepa_weight=0.0,
        region_phrase_margin_weight=0.0, asv_verifier_weight=0.0,
        cross_cf_weight=0.0, cross_target_logit_weight=0.0,
        cross_ms_weight=0.0, cross_zero_util_weight=0.0,
    )
    values.update(overrides)
    return build_config("tiny", **values)


class SamePointGenerationTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(302)
        self.cfg = tiny_cfg(cross_text_gen_point="predictor")
        self.model = MultimodalJEPA(self.cfg, 32)
        self.model.train()
        self.img = torch.randn(1, 3, 16, 16)
        self.txt = torch.tensor([[1, 2, 3, 4, 5, 6, 0, 0]])

    def _forward(self, txt=None, capture=None):
        return forward_losses(
            self.model, self.img, self.txt if txt is None else txt,
            pad_id=0, mask_id=10, step=1, total_steps=1,
            diagnostics=False, _predictor_capture=capture)

    def test_default_and_old_checkpoint_keep_reader(self):
        self.assertEqual(tiny_cfg().cross_text_gen_point, "reader")
        raw = dict(vars(self.cfg))
        raw.pop("cross_text_gen_point")
        migrated = config_from_checkpoint(raw)
        self.assertEqual(migrated.cross_text_gen_point, "reader")
        with self.assertRaisesRegex(ValueError, "cross_text_all_mask_query"):
            tiny_cfg(cross_text_gen_point="predictor",
                     cross_text_all_mask_query=False)
        with self.assertRaisesRegex(ValueError, "cross_mask_weight"):
            tiny_cfg(cross_text_gen_point="predictor", cross_mask_weight=0.0)
        with self.assertRaisesRegex(ValueError, "cross_cf_weight"):
            tiny_cfg(cross_text_gen_point="predictor", cross_cf_weight=0.1)
        with self.assertRaisesRegex(ValueError, "文本 cross CE"):
            tiny_cfg(cross_text_gen_point="predictor", cross_weight=0.0)

        class ResumeArgs:
            cross_text_gen_point = "predictor"

        resumed = apply_c111_resume_overrides(tiny_cfg(), ResumeArgs())
        self.assertEqual(resumed.cross_text_gen_point, "predictor")

    def test_ce_and_latent_share_predictor_and_both_receive_gradient(self):
        captured = {}

        def capture(modality, tokens, valid):
            if modality == "text":
                captured["pred"] = tokens

        decoder_inputs = []
        original_forward = self.model.text_decoder.forward

        def capture_decoder_input(tokens, *args, **kwargs):
            decoder_inputs.append(tokens)
            return original_forward(tokens, *args, **kwargs)

        self.model.text_decoder.forward = capture_decoder_input
        try:
            total, losses, _ = self._forward(capture=capture)
        finally:
            self.model.text_decoder.forward = original_forward

        pred = captured["pred"]
        self.assertTrue(any(h is pred for h in decoder_inputs),
                        "cross CE must read the captured predictor tensor")
        ce = losses["cross_txt"]
        latent = losses["cross_pred"]
        g_ce = torch.autograd.grad(ce, pred, retain_graph=True)[0]
        g_z = torch.autograd.grad(latent, pred, retain_graph=True)[0]
        self.assertTrue(torch.isfinite(g_ce).all())
        self.assertTrue(torch.isfinite(g_z).all())
        self.assertGreater(float(g_ce.abs().sum()), 0.0)
        self.assertGreater(float(g_z.abs().sum()), 0.0)
        pred.retain_grad()
        total.backward()
        self.assertIsNotNone(pred.grad)
        self.assertTrue(torch.isfinite(pred.grad).all())
        self.assertGreater(float(pred.grad.abs().sum()), 0.0)

    def test_i2t_reader_is_reused_with_independent_masked_source(self):
        image_outputs = []
        original_image_online = self.model.image_online.forward

        def capture_image_online(img, *args, **kwargs):
            output = original_image_online(img, *args, **kwargs)
            image_outputs.append(output[0])
            return output

        image_queries = []
        text_sources = []
        original_img_reader = self.model.img_from_txt.forward
        original_txt_reader = self.model.txt_from_img.forward

        def capture_img_reader(q, *args, **kwargs):
            image_queries.append(q)
            return original_img_reader(q, *args, **kwargs)

        def capture_txt_reader(q, source, *args, **kwargs):
            text_sources.append(source)
            return original_txt_reader(q, source, *args, **kwargs)

        self.model.image_online.forward = capture_image_online
        self.model.img_from_txt.forward = capture_img_reader
        self.model.txt_from_img.forward = capture_txt_reader
        try:
            self._forward()
        finally:
            self.model.image_online.forward = original_image_online
            self.model.img_from_txt.forward = original_img_reader
            self.model.txt_from_img.forward = original_txt_reader

        self.assertEqual(len(image_queries), 2)
        self.assertEqual(len(text_sources), 1)
        # Under all-mask text query, both T→I calls use the original all-mask
        # image query. C302 creates one additional masked image source and
        # reuses the single I→T reader output for CE and cross-prediction.
        self.assertIs(image_queries[0], image_queries[1])
        self.assertIsNot(image_queries[0], image_outputs[0])
        self.assertEqual(len(image_outputs), 4)
        self.assertIs(text_sources[0], image_outputs[3])
        self.assertIsNot(text_sources[0], image_outputs[0])

    def test_all_mask_query_is_independent_of_original_content(self):
        self.model.eval()
        calls = []
        original_forward = self.model.text_online.forward

        def wrapped(input_ids, *args, **kwargs):
            output = original_forward(input_ids, *args, **kwargs)
            calls.append((input_ids.detach().clone(), output[0]))
            return output

        self.model.text_online.forward = wrapped
        try:
            self._forward()
            first = self._all_mask_call(calls)
            calls.clear()
            changed = self.txt.clone()
            changed[0, 2:6] = torch.tensor([7, 8, 9, 11])
            self._forward(txt=changed)
            second = self._all_mask_call(calls)
        finally:
            self.model.text_online.forward = original_forward

        self.assertTrue(torch.equal(first[0], second[0]))
        self.assertTrue(torch.equal(first[1], second[1]))

    @staticmethod
    def _all_mask_call(calls):
        selected = []
        for input_ids, output in calls:
            # Test sequences have pad=0 and every non-pad position replaced by 10.
            is_all_mask = ((input_ids == 0) | (input_ids == 10)).all(dim=1)
            if bool(is_all_mask.all()):
                selected.append((input_ids, output))
        if not selected:
            raise AssertionError("expected the CE all-mask query call")
        # The first matching call is the CE query; a later independent cross-pred
        # text mask may randomly cover every content position as well.
        return selected[0]

    def test_empty_ce_targets_return_connected_exact_zero(self):
        z = torch.randn(1, 8, 16, requires_grad=True)
        no_targets = torch.zeros(1, 8, dtype=torch.bool)
        loss, logits, valid = text_reconstruction_loss(
            self.model.text_decoder, z, self.txt, 0,
            source_is_text=False, loss_valid=no_targets)
        self.assertEqual(int(valid.sum()), 0)
        self.assertEqual(int(logits.shape[0]), 0)
        self.assertEqual(float(loss.detach()), 0.0)
        loss.backward()
        self.assertIsNotNone(z.grad)
        self.assertTrue(torch.equal(z.grad, torch.zeros_like(z)))

    def test_b1_g4_train_step_and_checkpoint_roundtrip(self):
        opt = torch.optim.AdamW(self.model.parameters(), lr=1e-4)
        reader_before = self.model.txt_from_img.out.weight.detach().clone()
        predictor_before = next(self.model.predictor.parameters()).detach().clone()
        samples = iter([(self.img, self.txt) for _ in range(4)])
        train(self.model, lambda: next(samples), pad_id=0, mask_id=10,
              device=torch.device("cpu"), steps=1, lr=1e-4, optim="adamw",
              max_grad_norm=1.0, grad_accum=4, diag_every=1,
              schedule_steps=1, optimizer=opt)
        self.assertFalse(torch.equal(
            reader_before, self.model.txt_from_img.out.weight.detach()))
        self.assertFalse(torch.equal(
            predictor_before, next(self.model.predictor.parameters()).detach()))
        with tempfile.TemporaryDirectory() as td:
            path = os.path.join(td, "same-point.pt")
            save_checkpoint(path, self.model, self.cfg, 32, step=1)
            blob = torch.load(path, map_location="cpu", weights_only=False)
            restored_cfg = config_from_checkpoint(blob["cfg"])
            self.assertEqual(restored_cfg.cross_text_gen_point, "predictor")
            restored = MultimodalJEPA(restored_cfg, 32)
            result = restored.load_state_dict_for_restore(blob["model"])
            self.assertEqual(result.unexpected_keys, [])


if __name__ == "__main__":
    unittest.main()
