import tempfile
import unittest

import torch

from model.config import build_config
from model.encoder import (
    SSMBlock,
    SSMBranchReadout,
    SelectiveSSMBlock,
    build_backbone,
)
from model.jepa import MultimodalJEPA


class _FakeAction:
    def __init__(self, dest, options):
        self.dest = dest
        self.option_strings = options


class _FakeParser:
    _actions = [
        _FakeAction("ssm_readout", ["--ssm-readout"]),
        _FakeAction("steps", ["--steps"]),
        _FakeAction("freeze_vision", ["--freeze-vision"]),
    ]


class SSMReadoutTests(unittest.TestCase):
    def test_state_has_no_new_parameters_and_matches_legacy_formula(self):
        torch.manual_seed(282)
        block = SSMBlock(16, mlp_ratio=2, ssm_readout="state").eval()
        self.assertEqual(list(block.readout.parameters()), [])
        x = torch.randn(2, 7, 16)
        valid = torch.tensor([[1, 1, 1, 1, 0, 0, 0], [1, 1, 1, 1, 1, 1, 1]],
                             dtype=torch.bool)
        with torch.no_grad():
            h = block.norm1(x)
            state = block._scan(h, valid=valid)
            expected = x + block.scan_residual_scale * state
            expected = expected + block.mlp(block.norm2(expected))
            actual = block(x, valid=valid)
        torch.testing.assert_close(actual, expected, atol=0.0, rtol=0.0)

    def test_readout_construction_does_not_consume_global_rng(self):
        torch.manual_seed(2825)
        SSMBranchReadout(16, "state")
        after_state = torch.randn(4)
        torch.manual_seed(2825)
        SSMBranchReadout(16, "cd_rms")
        after_cd = torch.randn(4)
        torch.testing.assert_close(after_state, after_cd, atol=0.0, rtol=0.0)

    def test_nonzero_init_only_randomizes_d_and_gamma_without_global_rng(self):
        torch.manual_seed(307)
        readout = SSMBranchReadout(16, "cd_rms", init_std=0.1)
        self.assertEqual(float(readout.c_proj.weight.detach().abs().sum()), 0.0)
        self.assertEqual(float(readout.c_proj.bias.detach().abs().sum()), 0.0)
        self.assertTrue(torch.isfinite(readout.d).all())
        self.assertTrue(torch.isfinite(readout.gamma).all())
        self.assertGreater(float(readout.d.detach().abs().sum()), 0.0)
        self.assertGreater(float(readout.gamma.detach().abs().sum()), 0.0)
        self.assertAlmostEqual(float(readout.d.detach().std()), 0.1, delta=0.06)

        torch.manual_seed(3071)
        SSMBranchReadout(16, "cd_rms", init_std=0.0)
        zero_init_next = torch.randn(4)
        torch.manual_seed(3071)
        SSMBranchReadout(16, "cd_rms", init_std=0.1)
        nonzero_init_next = torch.randn(4)
        torch.testing.assert_close(zero_init_next, nonzero_init_next, atol=0.0, rtol=0.0)

    def test_init_std_and_readout_are_wired_through_both_backbones(self):
        for backbone in ("mamba", "hybrid"):
            with self.subTest(backbone=backbone):
                torch.manual_seed(3072)
                model = build_backbone(
                    backbone, 16, 4, 2, mlp_ratio=2, attn_layers=0,
                    ssm_readout="cd_rms", ssm_readout_init_std=0.01)
                ds = []
                for block in model.blocks:
                    self.assertEqual(block.readout.kind, "cd_rms")
                    self.assertGreater(float(block.readout.d.detach().abs().sum()), 0.0)
                    self.assertGreater(float(block.readout.gamma.detach().abs().sum()), 0.0)
                    self.assertEqual(float(block.readout.c_proj.weight.detach().abs().sum()), 0.0)
                    ds.append(block.readout.d.detach())
                self.assertFalse(torch.equal(ds[0], ds[1]))

    def test_zero_gates_reproduce_state_for_both_scan_backends(self):
        torch.manual_seed(283)
        x = torch.randn(2, 6, 16)
        valid = torch.tensor([[1, 1, 1, 1, 0, 0], [1, 1, 1, 1, 1, 1]],
                             dtype=torch.bool)
        for cls, kwargs in (
            (SSMBlock, {}),
            (SelectiveSSMBlock, {}),
        ):
            with self.subTest(cls=cls.__name__):
                legacy = cls(16, mlp_ratio=2, ssm_readout="state", **kwargs).eval()
                upgraded = cls(16, mlp_ratio=2, ssm_readout="cd_rms", **kwargs).eval()
                missing = upgraded.load_state_dict(legacy.state_dict(), strict=False)
                self.assertFalse(missing.unexpected_keys)
                self.assertTrue(all("readout." in key for key in missing.missing_keys),
                                missing.missing_keys)
                with torch.no_grad():
                    # c=2*sigmoid(0)=1, d=gamma=0: exact old readout.
                    c = 2.0 * torch.sigmoid(upgraded.readout.c_proj(torch.zeros(1, 1, 16)))
                    torch.testing.assert_close(c, torch.ones_like(c), atol=0.0, rtol=0.0)
                    old = legacy(x, valid=valid)
                    new = upgraded(x, valid=valid)
                torch.testing.assert_close(new, old, atol=0.0, rtol=0.0)

    def test_zero_init_new_parameters_receive_nonzero_gradients(self):
        torch.manual_seed(2831)
        block = SSMBlock(16, mlp_ratio=2, ssm_readout="cd_rms")
        x = torch.randn(1, 5, 16)
        out = block(x)
        out.sum().backward()
        for param in (block.readout.c_proj.weight, block.readout.c_proj.bias,
                      block.readout.d, block.readout.gamma):
            self.assertIsNotNone(param.grad)
            self.assertTrue(torch.isfinite(param.grad).all())
            self.assertGreater(float(param.grad.abs().sum()), 0.0)

    def test_nonzero_readout_changes_output_and_all_new_params_get_grad(self):
        torch.manual_seed(284)
        block = SelectiveSSMBlock(16, mlp_ratio=2, ssm_readout="cd_rms")
        with torch.no_grad():
            block.readout.d.normal_(std=0.1)
            block.readout.gamma.normal_(std=0.1)
            block.readout.c_proj.weight.normal_(std=0.02)
        x = torch.randn(1, 5, 16, requires_grad=True)
        valid = torch.ones(1, 5, dtype=torch.bool)
        out = block(x, valid=valid)
        loss = out.square().mean() + block.spec_loss
        loss.backward()
        for name in ("c_proj.weight", "c_proj.bias", "d", "gamma"):
            grad = getattr(block.readout, name.split(".")[0])
            if name.startswith("c_proj"):
                grad = getattr(block.readout.c_proj, name.split(".")[1])
            self.assertIsNotNone(grad.grad, name)
            self.assertTrue(torch.isfinite(grad.grad).all(), name)
            self.assertGreater(float(grad.grad.abs().sum()), 0.0, name)
        self.assertIsNotNone(x.grad)
        self.assertTrue(torch.isfinite(x.grad).all())

    def test_pad_rows_and_all_pad_sequence_are_finite(self):
        readout = SSMBranchReadout(8, "cd_rms")
        state = torch.randn(2, 5, 8)
        local = torch.randn_like(state)
        h = torch.randn_like(state)
        out = readout(state, local, h)
        self.assertTrue(torch.isfinite(out).all())
        block = SSMBlock(8, mlp_ratio=2, ssm_readout="cd_rms").eval()
        x = torch.randn(2, 5, 8)
        valid = torch.tensor([[1, 1, 1, 0, 0], [0, 0, 0, 0, 0]], dtype=torch.bool)
        with torch.no_grad():
            y = block(x, valid=valid)
        self.assertTrue(torch.isfinite(y).all())
        # The scan itself preserves invalid state; full-block equality on pad
        # rows is not asserted because the shared MLP still acts on them.

    def test_backbone_wires_only_ssm_blocks(self):
        backbone = build_backbone(
            "hybrid", 16, 4, 3, mlp_ratio=2, attn_layers=1,
            ssm_readout="cd_rms")
        self.assertFalse(hasattr(backbone.blocks[0], "readout"))
        for block in backbone.blocks[1:]:
            self.assertEqual(block.readout.kind, "cd_rms")
        with self.assertRaises(ValueError):
            build_config("tiny", ssm_readout="unknown")

    def _cfg(self, readout):
        return build_config(
            "tiny", dim=16, hidden_dim=16, depth=1, heads=4,
            image_size=8, patch_size=8, text_max_len=4, flow_heads=2,
            flow_depth=1, psi_enabled=False, anchor_frozen=False,
            cross_mask=False, flow_enabled=False, score_enabled=False,
            token_spectral_weight=0.0, escape_loss_weight=0.0,
            higher_order_weight=0.0, gram_anchor_weight=0.0,
            curriculum_enabled=False, pac_enabled=False, share_trunk=True,
            encoder='hybrid', trunk_backbone='hybrid', decoder='hybrid',
            core_depth=1, core_attn_layers=0, frontend_depth=1,
            attn_layers=0, ssm_selective=False, ssm_readout=readout)

    def test_full_model_old_ckpt_init_b1_g4_update_save_restore(self):
        torch.manual_seed(285)
        old = MultimodalJEPA(self._cfg("state"), 11)
        torch.manual_seed(286)
        new = MultimodalJEPA(self._cfg("cd_rms"), 11)
        result = new.load_state_dict_for_restore(old.state_dict_for_save())
        self.assertEqual(result.unexpected_keys, [])

        def allowed_raw_missing(key):
            # 原始 load_state_dict 还会列出 share_trunk 的 core 别名；它们与
            # shared_online/shared_target 是同一对象，项目层已显式放行。
            return ("readout." in key or key.startswith((
                "image_online.core.", "text_online.core.",
                "image_target.core.", "text_target.core.")))

        self.assertTrue(all(allowed_raw_missing(k) for k in result.missing_keys),
                        result.missing_keys)

        new.train()
        opt = torch.optim.AdamW(
            [p for p in new.parameters() if p.requires_grad], lr=1e-4)
        img = torch.rand(1, 3, 8, 8)
        ids = torch.tensor([[1, 4, 5, 2]])
        for _ in range(4):
            total, _parts, _stats = new(
                img, ids, pad_id=0, mask_id=10, step=1, total_steps=1,
                diagnostics=False)
            self.assertTrue(torch.isfinite(total))
            (total / 4).backward()
        torch.nn.utils.clip_grad_norm_(new.parameters(), 1.0)
        opt.step()
        state = new.state_dict_for_save()
        self.assertTrue(any(".readout.c_proj.weight" in key for key in state))
        with tempfile.NamedTemporaryFile(suffix=".pt") as f:
            torch.save({"model": state, "cfg": self._cfg("cd_rms").__dict__,
                        "vocab_size": 11}, f.name)
            blob = torch.load(f.name, map_location="cpu", weights_only=False)
        restored = MultimodalJEPA(self._cfg("cd_rms"), 11)
        loaded = restored.load_state_dict_for_restore(blob["model"], strict=True)
        # share_trunk 保存时有意省略模态 core 别名；strict=True 已通过项目级
        # 缺失门，原始结果中的这些别名不是未恢复权重。
        self.assertTrue(all(k.startswith((
            "image_online.core.", "text_online.core.",
            "image_target.core.", "text_target.core."))
            for k in loaded.missing_keys), loaded.missing_keys)
        self.assertEqual(loaded.unexpected_keys, [])

    def test_strict_b1_g1_full_forward_backward_and_step(self):
        torch.manual_seed(287)
        model = MultimodalJEPA(self._cfg("cd_rms"), 11)
        model.train()
        opt = torch.optim.AdamW(model.parameters(), lr=1e-4)
        total, _parts, _stats = model(
            torch.rand(1, 3, 8, 8), torch.tensor([[1, 4, 5, 2]]),
            pad_id=0, mask_id=10, step=1, total_steps=1,
            diagnostics=False)
        total.backward()
        core_block = model.shared_online.blocks[0]
        self.assertIsNotNone(core_block.readout.d.grad)
        self.assertGreater(float(core_block.readout.d.grad.abs().sum()), 0.0)
        opt.step()
        self.assertTrue(torch.isfinite(total))

    def test_init_config_inheritance_only_explicit_model_overrides(self):
        from training.train import apply_init_config_overrides, explicit_cli_dests
        base = self._cfg("cd_rms")
        init_cfg = self._cfg("state")
        init_cfg.sample_contrast_weight = 0.0
        init_cfg.native_pool_distill_weight = 0.05
        init_blob = {"cfg": init_cfg.__dict__}
        base.sample_contrast_weight = 1.0
        base.native_pool_distill_weight = 0.0
        explicit = {"ssm_readout", "sample_contrast_weight"}
        out = apply_init_config_overrides(base, init_blob, explicit)
        self.assertEqual(out.ssm_readout, "cd_rms")
        self.assertEqual(out.sample_contrast_weight, 1.0)
        self.assertEqual(out.native_pool_distill_weight, 0.05)
        self.assertEqual(out.text_head_lowrank_rank, init_cfg.text_head_lowrank_rank)
        dests = explicit_cli_dests(
            ["--ssm-readout=cd_rms", "--steps", "2", "--freeze-vision", "1"],
            _FakeParser())
        self.assertEqual(dests, {"ssm_readout", "steps", "freeze_vision"})
        with self.assertRaises(ValueError):
            apply_init_config_overrides(base, None, explicit)

    def test_pac_cli_dest_overrides_inherited_true(self):
        from training.train import apply_init_config_overrides
        # 防止真实入口的 --pac 隐式 dest 退回 args.pac（配置字段是 pac_enabled）。
        import ast
        from pathlib import Path
        source = Path(__file__).resolve().parents[1] / "training" / "train.py"
        tree = ast.parse(source.read_text(encoding="utf-8"))
        found = False
        for node in ast.walk(tree):
            if not isinstance(node, ast.Call):
                continue
            if not any(isinstance(a, ast.Constant) and a.value == "--pac"
                       for a in node.args):
                continue
            for kw in node.keywords:
                if kw.arg == "dest" and isinstance(kw.value, ast.Constant):
                    found = kw.value.value == "pac_enabled"
        self.assertTrue(found)
        uses_pac_enabled = any(
            isinstance(node, ast.Attribute) and node.attr == "pac_enabled"
            and isinstance(node.value, ast.Name) and node.value.id == "args"
            for node in ast.walk(tree))
        self.assertTrue(uses_pac_enabled)
        base = self._cfg("state")
        base.pac_enabled = False
        init_cfg = self._cfg("state")
        init_cfg.pac_enabled = True
        out = apply_init_config_overrides(
            base, {"cfg": init_cfg.__dict__}, {"pac_enabled"})
        self.assertFalse(out.pac_enabled)

    def test_enabled_switch_dests_override_inherited_true(self):
        from training.train import apply_init_config_overrides, explicit_cli_dests
        # --psi/--flow/--flow-cond/--score 的 cfg 字段名是 *_enabled；若 argparse
        # dest 不对齐，explicit_cli_dests 按字段名比对时会漏掉它们，使
        # --init-config-from init 静默沿用 ckpt 的 enabled=True。
        import ast
        from pathlib import Path

        class _Action:
            def __init__(self, dest, option_strings):
                self.dest = dest
                self.option_strings = option_strings

        class _Parser:
            _actions = [
                _Action("psi_enabled", ["--psi"]),
                _Action("flow_enabled", ["--flow"]),
                _Action("flow_cond_enabled", ["--flow-cond"]),
                _Action("score_enabled", ["--score"]),
            ]

        source = Path(__file__).resolve().parents[1] / "training" / "train.py"
        tree = ast.parse(source.read_text(encoding="utf-8"))
        dests = {}
        for node in ast.walk(tree):
            if not isinstance(node, ast.Call):
                continue
            opts = [a.value for a in node.args
                    if isinstance(a, ast.Constant) and isinstance(a.value, str)]
            for opt in ("--psi", "--flow", "--flow-cond", "--score"):
                if opt in opts:
                    dests[opt] = next(
                        (kw.value.value for kw in node.keywords
                         if kw.arg == "dest" and isinstance(kw.value, ast.Constant)),
                        None)
        self.assertEqual(dests, {"--psi": "psi_enabled", "--flow": "flow_enabled",
                                 "--flow-cond": "flow_cond_enabled",
                                 "--score": "score_enabled"})
        explicit = explicit_cli_dests(
            ["--psi", "0", "--flow", "0", "--score", "0", "--flow-cond", "0"],
            _Parser())
        self.assertEqual(explicit, {"psi_enabled", "flow_enabled",
                                    "flow_cond_enabled", "score_enabled"})
        base = self._cfg("state")
        for field in explicit:
            setattr(base, field, False)
        init_cfg = self._cfg("state")
        for field in explicit:
            setattr(init_cfg, field, True)
        out = apply_init_config_overrides(
            base, {"cfg": init_cfg.__dict__}, explicit)
        for field in explicit:
            self.assertFalse(getattr(out, field), field)

    def test_readout_lr_groups_preserve_source_pac_scale_and_schedule(self):
        from training.train import apply_pac_schedule, build_param_groups
        cfg = self._cfg("cd_rms")
        cfg.pac_enabled = True
        cfg.pac_new_lr_scale = 3.0
        cfg.pac_z_lr_scale = 0.1
        cfg.ssm_readout_lr_scale = 10.0
        cfg.psi_enabled = True
        model = MultimodalJEPA(cfg, 11)
        groups = build_param_groups(model, 1e-4)
        by_name = {g["name"]: g for g in groups}
        readout_names = {name for name in by_name if name.startswith("readout_")}
        self.assertTrue(readout_names)
        readout_ids = {
            id(p) for name, group in by_name.items() if name.startswith("readout_")
            for p in group["params"]
        }
        self.assertTrue(readout_ids)
        for name, group in by_name.items():
            if not name.startswith("readout_"):
                self.assertFalse(any(id(p) in readout_ids for p in group["params"]), name)
        psi_readout_ids = {id(p) for p in model.psi_layer.readout.parameters()}
        self.assertTrue(psi_readout_ids)
        self.assertFalse(psi_readout_ids & readout_ids)
        self.assertIn("readout_shared", by_name)
        self.assertAlmostEqual(by_name["readout_shared"]["base_lr"], 1e-3)
        if "readout_new" in by_name:
            self.assertAlmostEqual(by_name["readout_new"]["base_lr"], 3e-3)
        if "readout_new_decoder" in by_name:
            self.assertAlmostEqual(by_name["readout_new_decoder"]["base_lr"], 3e-3)

        class _Optimizer:
            param_groups = groups

        apply_pac_schedule(_Optimizer(), 50, 100, cfg)
        self.assertAlmostEqual(by_name["readout_shared"]["lr"], 1e-4)
        for name in ("readout_new", "readout_new_decoder"):
            if name in by_name:
                self.assertAlmostEqual(by_name[name]["lr"], by_name[name]["base_lr"])

    def test_old_ckpt_nonzero_readout_initializes_targets_from_online_only_once(self):
        cfg = self._cfg("cd_rms")
        cfg.ssm_readout_init_std = 0.1
        torch.manual_seed(3073)
        model = MultimodalJEPA(cfg, 11)
        old_state = model.state_dict_for_save()
        readout_keys = [k for k in old_state if ".readout." in k]
        self.assertTrue(readout_keys)
        old_state = {k: v for k, v in old_state.items() if ".readout." not in k}

        restored = MultimodalJEPA(cfg, 11)
        restored.load_state_dict_for_restore(old_state, strict=True)

        online = dict(restored.named_parameters(remove_duplicate=False))
        for target_prefix, online_prefix in (
            ("shared_target.", "shared_online."),
            ("image_target.", "image_online."),
            ("text_target.", "text_online."),
            ("anchor_image.", "image_online."),
            ("anchor_text.", "text_online."),
        ):
            for key, param in restored.named_parameters(remove_duplicate=False):
                if not key.startswith(target_prefix) or ".readout." not in key:
                    continue
                source_key = online_prefix + key[len(target_prefix):]
                if source_key in online:
                    torch.testing.assert_close(param, online[source_key], atol=0.0, rtol=0.0)

        # 已保存的 target/anchor 读出必须原样恢复，不能再次被 online 覆盖。
        resumed_state = model.state_dict_for_save()
        marker_state = {k: v.clone() for k, v in resumed_state.items() if ".readout." in k}
        for key in list(marker_state):
            if key.startswith(("shared_target.", "image_target.", "text_target.",
                               "anchor_image.", "anchor_text.")):
                marker_state[key].add_(0.25)
        resumed_state.update(marker_state)
        resumed = MultimodalJEPA(cfg, 11)
        resumed.load_state_dict_for_restore(resumed_state, strict=True)
        resumed_params = dict(resumed.named_parameters(remove_duplicate=False))
        for key, value in marker_state.items():
            torch.testing.assert_close(resumed_params[key], value, atol=0.0, rtol=0.0)

    def test_resume_guard_rejects_structure_switch(self):
        from training.train import apply_ssm_readout_resume_guard
        cfg = self._cfg("state")
        self.assertEqual(apply_ssm_readout_resume_guard(cfg, None), "state")
        self.assertEqual(apply_ssm_readout_resume_guard(cfg, "state"), "state")
        with self.assertRaises(ValueError):
            apply_ssm_readout_resume_guard(cfg, "cd_rms")


if __name__ == "__main__":
    unittest.main()
