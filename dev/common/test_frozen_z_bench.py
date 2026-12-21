"""Tests for dev.common.frozen_z_bench (dev-tool unit tests, not capability tests).

Run: python -m unittest dev.common.test_frozen_z_bench -v
These cover the generic multi-track bench statistics only; they do not train,
load checkpoints, or assert model capability invariants.
"""
from __future__ import annotations

import json
import tempfile
import unittest
from argparse import Namespace
from pathlib import Path

import torch

from dev.common import frozen_z_bench as bench


class FrozenZBenchTest(unittest.TestCase):
    def test_self_test_end_to_end(self):
        result = bench.self_test(seed=0)
        self.assertTrue(result['ok'], msg=json.dumps(result, ensure_ascii=False, indent=1))

    def test_bootstrap_diff_direction(self):
        a = torch.zeros(64)
        b = torch.ones(64)
        out = bench._bootstrap_diff(a, b, replicates=100, seed=0)
        self.assertAlmostEqual(out['delta'], 1.0, places=6)
        self.assertIsNotNone(out['ci95'])
        self.assertTrue(out['ci_excludes_zero'])

    def test_group_labels_and_missing_keys(self):
        labels = ['b', 'a', None, 10, 2, 'a']
        groups = bench._group_labels(labels)
        self.assertEqual(list(groups), ['2', '10', '<null>', 'a', 'b'])
        self.assertEqual(groups['a'].tolist(), [1, 5])

        g = torch.Generator().manual_seed(0)
        n, d = 16, 8
        zi = torch.randn(n, d, generator=g)
        zt = torch.randn(n, d, generator=g)
        args = Namespace(
            image_key='image_final_mean', text_key='text_final_mean',
            teacher_image_key='image_pool', teacher_text_key='text_pool',
            text_length_key='text_length', text_tokens_key='text_z', text_valid_key='text_valid',
            eval_pt='', slices_json='', contrast=[], csls_k=4, length_bins=3,
            frame_ks='', frame_fit_frac=0.5, frame_max_rows=16, frame_ridge=0.001,
            slice_min_n=4, bootstrap=0, seed=0, max_rows=0, max_token_rows=100,
            caption_min_df=1, caption_max_df=1.0, caption_top_words=10, external_json=[], output='',
        )
        with tempfile.TemporaryDirectory(prefix='frozen_z_bench_unit_') as td:
            p = Path(td) / 'feat.pt'
            torch.save({'image_final_mean': zi, 'text_final_mean': zt}, p)
            args.features = [f'arm={p}']
            report = bench.run_bench(args)
        self.assertEqual(report['schema'], bench.SCHEMA)
        self.assertEqual(report['track_status']['length_boundary'], 'unavailable')
        self.assertEqual(report['track_status']['metadata_slices'], 'unavailable')
        self.assertEqual(report['track_status']['frame_calibration'], 'skipped')
        sem = report['tracks']['semantic_alignment']['arms']['arm']
        self.assertEqual(sem['status'], 'ok')
        self.assertIn('uncertainty', sem['variants']['raw'])
        self.assertIsNotNone(sem['variants']['raw']['uncertainty']['mean_top1']['value'])
        self.assertFalse(sem['caption_overlap']['valid'])
        self.assertFalse(sem['teacher_ceiling']['valid'])


if __name__ == '__main__':
    unittest.main()
