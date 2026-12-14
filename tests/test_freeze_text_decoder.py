import os
import tempfile
import unittest
from types import SimpleNamespace

import torch

from model.config import build_config, config_from_checkpoint
from model.jepa import MultimodalJEPA
from training.train import save_checkpoint, train


def tiny_cfg(**overrides):
    values = dict(
        dim=16, hidden_dim=16, depth=1, heads=4, image_size=16,
        patch_size=8, text_max_len=8, flow_heads=2, flow_depth=1,
        psi_enabled=False, anchor_frozen=False, flow_enabled=False,
        score_enabled=False, token_spectral_weight=0.0,
        escape_loss_weight=0.0, higher_order_weight=0.0,
        gram_anchor_weight=0.0, curriculum_enabled=False,
        pac_enabled=False, cross_mask=False,
        native_pool_distill_weight=0.0, native_pool_residual_weight=0.0,
    )
    values.update(overrides)
    return build_config("tiny", **values)


class FreezeTextDecoderTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(291)
        self.cfg = tiny_cfg(freeze_text_decoder=True)
        self.model = MultimodalJEPA(self.cfg, 32)
        self.model.train()
        self.img = torch.randn(1, 3, 16, 16)
        self.txt = torch.tensor([[1, 2, 3, 4, 3, 3, 3, 3]])

    def test_default_off_and_old_checkpoint_migration(self):
        self.assertFalse(tiny_cfg().freeze_text_decoder)
        raw = {k: v for k, v in vars(self.cfg).items()
               if k != "freeze_text_decoder"}
        migrated = config_from_checkpoint(raw)
        self.assertFalse(migrated.freeze_text_decoder)
        # Fields introduced after an old checkpoint must acquire the declared
        # legacy default without failing the legacy-vs-layered validation.
        self.assertEqual(migrated.cross_pred_missing, "legacy_target_only")

    def test_b1_g4_decoder_unchanged_but_reader_and_encoder_update(self):
        from training.train import make_optimizer
        for p in self.model.text_decoder.parameters():
            p.requires_grad_(False)
        opt = make_optimizer(self.model, 1e-4, "adamw")
        decoder_before = {
            n: p.detach().clone()
            for n, p in self.model.text_decoder.named_parameters()
        }
        reader_before = self.model.txt_from_img.out.weight.detach().clone()
        text_param_before = next(
            (n, p.detach().clone()) for n, p in self.model.text_online.named_parameters()
            if p.requires_grad and "patch_embed" not in n)
        samples = iter([(self.img, self.txt) for _ in range(4)])
        train(self.model, lambda: next(samples), pad_id=0, mask_id=10,
              device=torch.device("cpu"), steps=1, lr=1e-4, optim="adamw",
              max_grad_norm=1.0, grad_accum=4, diag_every=1,
              schedule_steps=1, optimizer=opt)
        for name, p in self.model.text_decoder.named_parameters():
            self.assertTrue(torch.equal(p.detach(), decoder_before[name]), name)
        self.assertFalse(torch.equal(
            reader_before, self.model.txt_from_img.out.weight.detach()))
        text_name, text_before = text_param_before
        text_after = dict(self.model.text_online.named_parameters())[text_name].detach()
        self.assertFalse(torch.equal(text_before, text_after), text_name)
        # Decoder optimizer state must not acquire a first/second moment or
        # decoupled decay from a None gradient.
        for group in opt.param_groups:
            for p in group["params"]:
                if not p.requires_grad:
                    self.assertNotIn(p, opt.state)

    def test_strict_b1_g1_update_keeps_decoder_frozen(self):
        from training.train import make_optimizer
        for p in self.model.text_decoder.parameters():
            p.requires_grad_(False)
        opt = make_optimizer(self.model, 1e-4, "adamw")
        before = self.model.text_decoder.head.weight.detach().clone()
        reader_before = self.model.txt_from_img.out.weight.detach().clone()
        samples = iter([(self.img, self.txt)])
        train(self.model, lambda: next(samples), pad_id=0, mask_id=10,
              device=torch.device("cpu"), steps=1, lr=1e-4, optim="adamw",
              max_grad_norm=1.0, grad_accum=1, diag_every=1,
              schedule_steps=1, optimizer=opt)
        self.assertTrue(torch.equal(
            before, self.model.text_decoder.head.weight.detach()))
        self.assertFalse(torch.equal(
            reader_before, self.model.txt_from_img.out.weight.detach()))

    def test_save_restore_config_and_weights(self):
        with tempfile.TemporaryDirectory() as td:
            path = os.path.join(td, "freeze.pt")
            save_checkpoint(path, self.model, self.cfg, 32, step=1)
            blob = torch.load(path, map_location="cpu", weights_only=False)
            restored_cfg = config_from_checkpoint(blob["cfg"])
            self.assertTrue(restored_cfg.freeze_text_decoder)
            restored = MultimodalJEPA(restored_cfg, 32)
            result = restored.load_state_dict_for_restore(blob["model"])
            self.assertEqual(result.unexpected_keys, [])


if __name__ == "__main__":
    unittest.main()
