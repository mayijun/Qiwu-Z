"""固定模型语义对齐检测（dev/common/semantic_alignment_probe.py）工具级自检。"""
from __future__ import annotations

import unittest
from argparse import Namespace

import torch

from dev.common import semantic_alignment_probe as sap


class SemanticAlignmentProbeTest(unittest.TestCase):
    def test_self_test_passes(self):
        result = sap.self_test(0)
        self.assertEqual(result['self_test'], 'PASS')
        self.assertTrue(all(result['checks'].values()), result['checks'])
        self.assertGreater(result['native_visual']['pair_change_cos'], result['native_neutral']['pair_change_cos'])
        self.assertGreater(result['native_visual']['margin_diff'], 0.0)
        self.assertGreater(result['sample_level_mean_top1'], result['chance_top1'])

    def test_jl_layer_norm_deterministic(self):
        torch.manual_seed(0)
        pool = torch.randn(5, 16)
        a = sap.jl_layer_norm(pool, dim=8, seed=123)
        b = sap.jl_layer_norm(pool, dim=8, seed=123)
        c = sap.jl_layer_norm(pool, dim=8, seed=124)
        self.assertEqual(tuple(a.shape), (5, 8))
        self.assertTrue(torch.isfinite(a).all())
        self.assertTrue(torch.allclose(a, b, atol=1e-6))
        self.assertFalse(torch.allclose(a, c, atol=1e-4))

    def test_pair_bundle_truncation_and_incomplete_excluded(self):
        blob = {
            'text_final_mean': torch.randn(5, 8),
            'image_index': torch.tensor([0, 0, 1, 1, 2]),
            'variant_id': ['p0|A', 'p0|B', 'p1|A', 'p1|B', 'p2|A'],
            'category': ['visual_detail'] * 5,
            'subtype': ['detail_color'] * 5,
            'text_length': torch.tensor([10, 10, 10, 64, 10]),
        }
        prep = sap.prepare_pair_bundle(blob, text_len=64)
        self.assertEqual(len(prep['pairs']), 1)
        self.assertEqual(prep['excluded'].get('truncated'), 1)
        self.assertEqual(prep['excluded'].get('incomplete'), 1)
        self.assertEqual(prep['pairs'][0]['pair_id'], 'p0')

    def test_run_probe_requires_an_input(self):
        args = Namespace(features=[], pairs=[])
        with self.assertRaises(ValueError):
            sap.run_probe(args)

    def test_ckpt_check_manifest_registered(self):
        manifest = sap.ckpt_check_manifest()
        self.assertTrue(manifest['mandatory'])
        self.assertEqual(manifest['id'], sap.CKPT_CHECK_ID)
        self.assertEqual(manifest['entrypoint'], 'dev/probe.py semantic_alignment')
        for cat in ('visual_detail', 'era', 'exact_year', 'situational', 'social', 'subjective', 'evidential', 'style', 'neutral'):
            self.assertIn(cat, manifest['required_pair_categories'])
        for sub in ('detail_color', 'detail_number', 'era_2018_vs_1988', 'year_2018_vs_2019', 'memorable_vs_ordinary', 'neutral_photo_picture'):
            self.assertIn(sub, manifest['required_pair_subtypes'])

    def test_pair_coverage_flags_missing(self):
        pairs = [
            {'category': 'visual_detail', 'subtype': 'detail_color'},
            {'category': 'neutral', 'subtype': 'neutral_photo_picture'},
        ]
        cov = sap.pair_coverage(pairs)
        self.assertFalse(cov['coverage_ok'])
        self.assertIn('subjective', cov['missing_categories'])
        self.assertIn('era_2018_vs_1988', cov['missing_subtypes'])

    def test_paired_group_diff_ignores_absent_images(self):
        values = torch.tensor([1.0, 3.0, 5.0, 7.0, 9.0, 11.0])
        img_idx = torch.tensor([0, 1, 1, 2, 2, 3])
        mask_a = torch.tensor([True, True, False, True, False, False])
        mask_b = torch.tensor([False, False, True, False, True, True])
        # img0: A=1; img1: A=3,B=5; img2: A=7,B=9; img3: B=11; common img1,img2 -> diff -2,-2
        res = sap._paired_group_diff(values, img_idx, mask_a, mask_b, 4, reps=0, seed=0)
        self.assertAlmostEqual(res['delta'], -2.0, places=6)
        self.assertEqual(res['n_images'], 2)


if __name__ == '__main__':
    unittest.main()
