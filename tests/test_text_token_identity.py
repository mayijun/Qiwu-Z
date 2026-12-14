import unittest

import torch

from dev.probe_text_token_identity import (
    accumulate_fit,
    build_baseline_spec,
    encode_labels,
    input_control_correct,
    make_fit_accumulator,
    metric_from_counts,
    prepare_targets,
    select_class_ids,
    solve_ridges,
    target_layout,
    text_layer_hooks,
    forward_text_layers,
)


class _Tokenizer:
    mask_id = 4

    class _Tok:
        all_special_ids = [1, 2, 3, 4]

    tok = _Tok()


class TextTokenIdentityTests(unittest.TestCase):
    def test_class_mapping_and_frequency_cap_use_only_fit_ids(self):
        ids = torch.tensor([10, 10, 11, 11, 12, 99])
        mask = torch.ones_like(ids, dtype=torch.bool)
        classes, info = select_class_ids(ids, mask, min_count=2, max_classes=1)
        self.assertEqual(classes.tolist(), [10])
        self.assertEqual(info["n_frequent_before_cap"], 2)
        y = encode_labels(torch.tensor([10, 11, 99]), classes)
        self.assertEqual(y.tolist(), [0, -1, -1])

    def test_content_mask_matches_c260_odd_positions(self):
        ids = torch.tensor([[2, 10, 11, 12, 13, 1, 0, 0]])
        layout = target_layout(ids, _Tokenizer(), pad_id=0)
        self.assertEqual(layout["all_valid"]["mask"].sum().item(), 6)
        odd = layout["odd_content"]["mask"]
        self.assertEqual(odd.sum().item(), 2)
        self.assertTrue(odd[0, 2].item())
        self.assertTrue(odd[0, 4].item())
        self.assertEqual(layout["odd_content"]["positions"][0, 2].item(), 1)
        self.assertEqual(layout["odd_content"]["positions"][0, 4].item(), 3)

        short = torch.tensor([[2, 10, 11, 12, 1, 0, 0, 0]])
        short_layout = target_layout(short, _Tokenizer(), 0)
        self.assertFalse(short_layout["odd_content"]["mask"].any())

    def test_sufficient_statistics_match_explicit_centered_onehot_ridge(self):
        generator = torch.Generator().manual_seed(19)
        x = torch.randn(9, 3, generator=generator, dtype=torch.float64)
        y = torch.tensor([0, 1, 2, 0, 1, 2, 0, 1, 2])
        null_y = y[torch.randperm(9, generator=generator)]
        acc = make_fit_accumulator(3, 3, torch.device("cpu"), torch.float64)
        # Two chunks also check that accumulation is additive.
        accumulate_fit(acc, x[:4], y[:4], null_y[:4])
        accumulate_fit(acc, x[4:], y[4:], null_y[4:])
        ridge = solve_ridges(acc, [0.7], null=False)

        mean = x.mean(0)
        std = x.std(0, unbiased=False).clamp_min(1e-6)
        xs = (x - mean) / std
        onehot = torch.nn.functional.one_hot(y, 3).to(torch.float64)
        prior = onehot.mean(0)
        yc = onehot - prior
        expected = torch.linalg.solve(
            xs.t() @ xs + 0.7 * torch.eye(3, dtype=torch.float64),
            xs.t() @ yc,
        )
        self.assertTrue(torch.allclose(ridge["coefficients"][0], expected, atol=1e-10))
        self.assertTrue(torch.allclose(ridge["prior"], prior))

        null_ridge = solve_ridges(acc, [0.7], null=True)
        null_onehot = torch.nn.functional.one_hot(null_y, 3).to(torch.float64)
        null_expected = torch.linalg.solve(
            xs.t() @ xs + 0.7 * torch.eye(3, dtype=torch.float64),
            xs.t() @ (null_onehot - null_onehot.mean(0)),
        )
        self.assertTrue(torch.allclose(
            null_ridge["coefficients"][0], null_expected, atol=1e-10))

    def test_baselines_and_metrics_share_eligible_denominator(self):
        # Physical positions 0,1,2,3; token 10 occurs at pos0 twice, 11 at pos1.
        ids = torch.tensor([
            [10, 11, 12, 0],
            [10, 11, 12, 0],
        ])
        classes = torch.tensor([10, 11])
        layout = target_layout(ids, _Tokenizer(), 0)
        target = prepare_targets(ids, layout["all_valid"], classes)
        spec = build_baseline_spec(target, classes)
        controls = input_control_correct(ids, target, classes, spec, pad_id=0)

        # Eligible targets are four: 10/11 in each sequence. 12 is OOV and
        # remains in all_target_positions but not total.
        self.assertEqual(int(target["total_by_seq"].sum()), 4)
        self.assertEqual(int(target["all_by_seq"].sum()), 6)
        self.assertEqual(controls["global_majority"].tolist(), [1, 1])
        self.assertEqual(controls["position_majority"].tolist(), [2, 2])
        self.assertEqual(controls["input_current_token_copy"].tolist(), [2, 2])
        # Previous physical ids are pad at pos0 and 10 at pos1; neither
        # predicts current eligible 10/11 under the same class mapping.
        self.assertEqual(controls["previous_physical_token"].tolist(), [0, 0])

        metric = metric_from_counts(
            controls["position_majority"], target, source_indices=[7, 9])
        self.assertEqual(metric["correct"], 4)
        self.assertEqual(metric["eligible_targets"], 4)
        self.assertEqual(metric["all_target_positions"], 6)
        self.assertEqual(metric["top1"], 1.0)
        self.assertAlmostEqual(metric["eligible_coverage"], 4 / 6)
        self.assertEqual(metric["per_sequence"][0]["source_index"], 7)
        self.assertEqual(metric["per_sequence"][1]["total"], 2)

    def test_layer_capture_uses_pre_frontend_embed_and_core_output(self):
        class _Frontend(torch.nn.Module):
            def forward(self, x, valid=None):
                return x + 1.0

        class _Head(torch.nn.Module):
            def forward(self, x):
                return x * 2.0

        class _Core(torch.nn.Module):
            def forward(self, x, valid=None):
                return x + 3.0

        class _Encoder(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.frontend = _Frontend()
                self.head = _Head()
                self.core = _Core()
                self.calls = 0

            def forward(self, ids, pad_id=None):
                self.calls += 1
                valid = ids.ne(pad_id)
                x = ids.float().unsqueeze(-1)
                h = self.frontend(x, valid=valid)
                z = self.core(self.head(h), valid=valid)
                return z, valid

        encoder = _Encoder()
        ids = torch.tensor([[4.0, 5.0, 0.0]])
        with text_layer_hooks(encoder) as captured:
            outputs = forward_text_layers(encoder, ids, 0, captured)
        self.assertEqual(encoder.calls, 1)
        self.assertEqual(outputs["embed"].flatten().tolist(), [4.0, 5.0, 0.0])
        self.assertEqual(outputs["frontend"].flatten().tolist(), [5.0, 6.0, 1.0])
        self.assertEqual(outputs["head"].flatten().tolist(), [10.0, 12.0, 2.0])
        self.assertEqual(outputs["final"].flatten().tolist(), [13.0, 15.0, 5.0])


if __name__ == "__main__":
    unittest.main()
