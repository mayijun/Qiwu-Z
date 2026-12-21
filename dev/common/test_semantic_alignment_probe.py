"""固定模型语义对齐检测（dev/common/semantic_alignment_probe.py）工具级自检。"""
from __future__ import annotations

import tempfile
import unittest
from argparse import Namespace
from pathlib import Path

import torch

from dev.common import semantic_alignment_probe as sap


def _all_subtype_pairs(n_pairs_per_subtype=16, n_images=8):
    """构造覆盖全部必检 subtype、每 subtype 达最小样本量的最小对 bundle。"""
    sub_to_cat = {
        'detail_object': 'visual_detail', 'detail_color': 'visual_detail',
        'detail_number': 'visual_detail', 'detail_action': 'visual_detail',
        'era_2018_vs_1988': 'era', 'year_2018_vs_2019': 'exact_year',
        'trip_vs_party': 'situational', 'friend_vs_stranger': 'social',
        'memorable_vs_ordinary': 'subjective', 'loved_vs_disliked': 'subjective',
        'reportedly_vs_plain': 'evidential', 'style_appears_seems': 'style',
        'neutral_photo_picture': 'neutral',
    }
    d = 8
    rows_text, rows_pool = [], []
    img_index, pair_id, member, category, subtype, lengths = [], [], [], [], [], []
    cross_pred, same_pred = [], []
    for sub in sap.MANDATORY_PAIR_SUBTYPES:
        cat = sub_to_cat[sub]
        for i in range(n_pairs_per_subtype):
            img = i % n_images
            pid = f'{sub}_{i}'
            for mem in ('A', 'B'):
                rows_text.append(torch.randn(d))
                rows_pool.append(torch.randn(d))
                img_index.append(img)
                pair_id.append(pid)
                member.append(mem)
                category.append(cat)
                subtype.append(sub)
                lengths.append(12)
                cross_pred.append(0.9 if sub.startswith('detail_') else 0.1)
                same_pred.append(0.9)
    n = len(rows_text)
    return {
        'text_final_mean': torch.stack(rows_text),
        'text_pool': torch.stack(rows_pool),
        'image_final_mean': torch.randn(n_images, d),
        'image_pool': torch.randn(n_images, d),
        'base_text_final_mean': torch.randn(n_images, d),
        'base_text_pool': torch.randn(n_images, d),
        'image_index': torch.tensor(img_index, dtype=torch.long),
        'pair_id': pair_id, 'member': member,
        'category': category, 'subtype': subtype,
        'text_length': torch.tensor(lengths, dtype=torch.long),
        'cross_modal_predictability': torch.tensor(cross_pred, dtype=torch.float32),
        'same_modal_predictability': torch.tensor(same_pred, dtype=torch.float32),
    }


class SemanticAlignmentProbeTest(unittest.TestCase):
    def test_self_test_passes(self):
        result = sap.self_test(0)
        self.assertEqual(result['self_test'], 'PASS')
        self.assertTrue(all(result['checks'].values()), result['checks'])
        self.assertGreater(result['native_visual']['pair_change_cos'], result['native_neutral']['pair_change_cos'])
        self.assertGreater(result['native_visual']['margin_diff'], 0.0)
        self.assertGreater(result['sample_level_mean_top1'], result['chance_top1'])
        self.assertGreater(result['same_modal_overall']['readout_cos'], 0.3)
        self.assertLess(result['same_modal_overall']['decoder_ce_delta'], 0.0)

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
        self.assertEqual(set(manifest['required_tracks']), {
            'sample_level_semantic_alignment', 'counterfactual_alignment', 'same_modal_alignment',
            'decoder_retention', 'modality_drop',
        })
        self.assertEqual(set(manifest['required_axes']), {'same_modal_retention', 'predictability_inferability'})
        self.assertTrue(any('--same-modal' in s for s in manifest['required_inputs']))
        self.assertTrue(any('--modality-drop' in s for s in manifest['required_inputs']))
        self.assertIn('coverage_requirements', manifest)
        self.assertIn('same_modal_metrics', manifest)
        self.assertIn('predictability_score_fields', manifest)
        self.assertIn('modal_private_subtypes', manifest)
        self.assertIn('decoder_retention_metrics', manifest)
        self.assertIn('modality_drop_metrics', manifest)
        self.assertIn('modality_drop_conditions', manifest)

    def test_predictability_axes_and_z_admission_scopes(self):
        manifest = sap.ckpt_check_manifest()
        self.assertIn('same_modal', manifest['predictability_axes'])
        self.assertIn('cross_modal', manifest['predictability_axes'])
        self.assertIn('模糊', manifest['predictability_boundary_note'])
        self.assertIn('continuous_score_definitions', manifest)
        self.assertIn('same_modal_continuous_score_definitions', manifest)
        self.assertIn('unmeasured_axes', manifest)
        self.assertIn('uncertainty_method', manifest)
        self.assertIn('expected_role_prior', manifest)
        self.assertEqual(set(manifest['z_admission_scopes']), {'shared_aligned', 'modal_private', 'decoder_prior'})
        self.assertEqual(sap.z_admission_scope(True, True), 'shared_aligned')
        self.assertEqual(sap.z_admission_scope(False, True), 'shared_aligned')
        self.assertEqual(sap.z_admission_scope(True, False), 'modal_private')
        self.assertEqual(sap.z_admission_scope(False, False), 'decoder_prior')
        self.assertEqual(sap.expected_role_for_subtype('year_2018_vs_2019'), 'modal_private')
        self.assertEqual(sap.expected_role_for_subtype('detail_color'), 'shared_aligned')
        self.assertEqual(sap.expected_role_for_subtype('unknown_subtype'), 'unknown')
        p0 = manifest['predictability_tiers']['P0_visual_groundable']
        p2 = manifest['predictability_tiers']['P2_subjective_text']
        self.assertEqual(p0['z_admission'], 'shared_aligned')
        self.assertEqual(p2['alignment_expected'], 'no_cross_modal_alignment')
        self.assertIn('same_modal_predictability', p2)

    def test_pair_coverage_flags_missing(self):
        pairs = [
            {'category': 'visual_detail', 'subtype': 'detail_color'},
            {'category': 'neutral', 'subtype': 'neutral_photo_picture'},
        ]
        cov = sap.pair_coverage(pairs)
        self.assertFalse(cov['coverage_ok'])
        self.assertIn('subjective', cov['missing_categories'])
        self.assertIn('era_2018_vs_1988', cov['missing_subtypes'])

    def test_pair_coverage_requires_minimum_counts(self):
        # 全 subtype 各 1 pair：覆盖齐全但样本量不足
        blob = _all_subtype_pairs(n_pairs_per_subtype=1, n_images=1)
        prep = sap.prepare_pair_bundle(blob, text_len=0)
        cov = sap.pair_coverage(prep['pairs'])
        self.assertTrue(cov['missing_categories'] == [])
        self.assertTrue(cov['missing_subtypes'] == [])
        self.assertFalse(cov['coverage_ok'])
        self.assertTrue(cov['insufficient_subtypes'])
        # 达到最小 n_pairs/n_images
        blob = _all_subtype_pairs(n_pairs_per_subtype=16, n_images=8)
        prep = sap.prepare_pair_bundle(blob, text_len=0)
        cov = sap.pair_coverage(prep['pairs'])
        self.assertTrue(cov['coverage_ok'], cov)
        self.assertEqual(cov['insufficient_subtypes'], [])

    def test_pair_role_summary_measured_roles(self):
        pairs = [
            {'subtype': 'detail_color', 'cross_modal_predictability': 0.9, 'same_modal_predictability': 0.9},
            {'subtype': 'year_2018_vs_2019', 'cross_modal_predictability': 0.1, 'same_modal_predictability': 0.9},
            {'subtype': 'reportedly_vs_plain', 'cross_modal_predictability': 0.1, 'same_modal_predictability': 0.9},
        ]
        summary = sap._pair_role_summary(pairs)
        self.assertEqual(summary['predictability_scores_status'], 'measured')
        self.assertEqual(summary['n_measured'], 3)
        self.assertAlmostEqual(summary['agreement_rate'], 1.0)
        measured = {row['measured_role'] for row in summary['counts']}
        self.assertEqual(measured, {'shared_aligned', 'modal_private'})

    def test_temporal_2018_2019_and_2018_1988_cases(self):
        n_pairs_per_case, n_images, d = 16, 8, 8
        cases = (
            # subtype, category, cross-modal score, same-modal score, expected admission role
            ('year_2018_vs_2019', 'exact_year', 0.1, 0.9, 'modal_private'),
            ('era_2018_vs_1988', 'era', 0.7, 0.8, 'shared_aligned'),
        )
        g = torch.Generator().manual_seed(20261221)
        rows_text, rows_pool = [], []
        img_index, pair_id, member, category, subtype = [], [], [], [], []
        cross_pred, same_pred, lengths = [], [], []
        for sub, cat, cross_score, same_score, _ in cases:
            for i in range(n_pairs_per_case):
                img = i % n_images
                pid = f'{sub}_{i}'
                for mem in ('A', 'B'):
                    rows_text.append(torch.randn(d, generator=g))
                    rows_pool.append(torch.randn(d, generator=g))
                    img_index.append(img)
                    pair_id.append(pid)
                    member.append(mem)
                    category.append(cat)
                    subtype.append(sub)
                    lengths.append(12)
                    cross_pred.append(cross_score)
                    same_pred.append(same_score)
        blob = {
            'text_final_mean': torch.stack(rows_text),
            'text_pool': torch.stack(rows_pool),
            'image_final_mean': torch.randn(n_images, d, generator=g),
            'image_pool': torch.randn(n_images, d, generator=g),
            'base_text_final_mean': torch.randn(n_images, d, generator=g),
            'base_text_pool': torch.randn(n_images, d, generator=g),
            'image_index': torch.tensor(img_index, dtype=torch.long),
            'pair_id': pair_id,
            'member': member,
            'category': category,
            'subtype': subtype,
            'text_length': torch.tensor(lengths, dtype=torch.long),
            'cross_modal_predictability': torch.tensor(cross_pred, dtype=torch.float32),
            'same_modal_predictability': torch.tensor(same_pred, dtype=torch.float32),
        }
        with tempfile.TemporaryDirectory(prefix='temporal_pair_probe_') as td:
            path = Path(td) / 'temporal_pairs.pt'
            torch.save(blob, path)
            args = Namespace(
                text_len=0, jl_dim=0, teacher_jl_seed=20261211,
                seeds='123', cca_rank=4, cca_lambda=1.0, shared_k=2,
                bootstrap=20, seed=0, contrast=[],
            )
            res = sap.run_pair_probe(path, args)

        self.assertEqual(res['status'], 'ok')
        self.assertEqual(res['n_pairs'], n_pairs_per_case * len(cases))
        native = res['representations']['native_z']
        rows = {row['subtype']: row for row in native['by_subtype']}
        self.assertEqual(set(rows), {case[0] for case in cases})
        self.assertEqual(
            {row['category'] for row in native['by_category']},
            {case[1] for case in cases},
        )
        role_counts = {
            (item['expected_role'], item['measured_role']): item['n_pairs']
            for item in res['role_summary']['counts']
        }
        self.assertEqual(res['role_summary']['predictability_scores_status'], 'measured')
        self.assertEqual(res['role_summary']['agreement_rate'], 1.0)
        for sub, cat, _, _, expected_role in cases:
            with self.subTest(subtype=sub):
                row = rows[sub]
                self.assertEqual(row['category'], cat)
                self.assertEqual(row['n_pairs'], n_pairs_per_case)
                self.assertEqual(row['n_images'], n_images)
                self.assertEqual(role_counts[(expected_role, expected_role)], n_pairs_per_case)
                margin = row['continuous_scores']['cross_modal_alignment_margin']
                self.assertIsNotNone(margin['value'])
                self.assertIsNotNone(margin['uncertainty']['ci95'])
                self.assertEqual(margin['uncertainty']['n_pairs'], n_pairs_per_case)
                self.assertEqual(margin['uncertainty']['n_images'], n_images)

    def test_same_modal_probe_readout_and_decoder(self):
        n, d = 32, 8
        g = torch.Generator().manual_seed(0)
        u = torch.randn(n, 2, generator=g)
        a = torch.randn(d, 2, generator=g)
        ctx = u @ a.t() + 0.02 * torch.randn(n, d, generator=g)
        tgt = u @ (a + 0.1 * torch.randn(d, 2, generator=g)).t() + 0.02 * torch.randn(n, d, generator=g)
        blob = {
            'context_final_mean': ctx,
            'target_final_mean': tgt,
            'base_final_mean': ctx,
            'image_index': torch.arange(n, dtype=torch.long),
            'modality': ['text'] * n,
            'category': ['subjective'] * n,
            'subtype': ['memorable_vs_ordinary'] * n,
            'same_modal_predictability': torch.full((n,), 0.9),
            'cross_modal_predictability': torch.full((n,), 0.1),
            'decoder_ce': torch.full((n,), 1.0),
            'decoder_ce_base': torch.full((n,), 1.2),
            'decoder_top1': torch.full((n,), 0.8),
            'decoder_top1_base': torch.full((n,), 0.7),
        }
        with tempfile.TemporaryDirectory(prefix='same_modal_probe_') as td:
            path = Path(td) / 'same_modal.pt'
            torch.save(blob, path)
            args = Namespace(seeds='123,124', bootstrap=50, seed=0, cca_lambda=1.0)
            res = sap.run_same_modal_probe(path, args)
        self.assertEqual(res['status'], 'ok')
        self.assertEqual(res['predictability_scores_status'], 'measured')
        self.assertGreater(res['overall']['readout_cos'], 0.3)
        self.assertAlmostEqual(res['overall']['decoder_ce_delta'], -0.2, places=5)
        self.assertAlmostEqual(res['overall']['decoder_top1_delta'], 0.1, places=5)
        self.assertIn('memorable_vs_ordinary', {r['subtype'] for r in res['by_subtype']})

    def test_ckpt_check_incomplete_without_same_modal_and_axes(self):
        blob = _all_subtype_pairs(n_pairs_per_subtype=16, n_images=8)
        with tempfile.TemporaryDirectory(prefix='ckpt_check_') as td:
            path = Path(td) / 'pairs.pt'
            torch.save(blob, path)
            args = Namespace(
                features=[], pairs=[f'a={path}'], same_modal=[],
                image_key='image_final_mean', text_key='text_final_mean',
                teacher_image_key='image_pool', teacher_text_key='text_pool',
                text_length_key='text_length', text_tokens_key='text_z', text_valid_key='text_valid',
                csls_k=8, bootstrap=20, seed=0, max_rows=0,
                caption_min_df=4, caption_max_df=0.8, caption_top_words=20,
                seeds='123,124', cca_rank=4, cca_lambda=1.0, shared_k=2,
                teacher_jl_seed=20261211, jl_dim=0, text_len=64, contrast=[],
                threads=2, output='', self_test=False,
            )
            report = sap.run_probe(args)
        cc = report['ckpt_check']
        self.assertEqual(cc['status'], 'incomplete')
        self.assertFalse(cc['same_modal_ok'])
        self.assertFalse(cc['decoder_retention_ok'])
        self.assertFalse(cc['modality_drop_ok'])
        self.assertEqual(cc['axes_status']['same_modal_retention'], 'not_measured')
        self.assertEqual(cc['axes_status']['predictability_inferability'], 'not_measured')
        self.assertIn('same_modal_alignment', cc['missing_tracks'])
        self.assertIn('decoder_retention', cc['missing_tracks'])
        self.assertIn('modality_drop', cc['missing_tracks'])
        self.assertEqual(cc['semantic_verdict'], 'not_evaluated_continuous_only')

    def test_decoder_retention_stratified(self):
        rows = []
        for sub in sap.MODAL_PRIVATE_SUBTYPES:
            rows.append({
                'subtype': sub, 'category': 'x', 'n_rows': 10, 'n_images': 10,
                'decoder_ce': 1.0, 'decoder_ce_base': 1.2, 'decoder_ce_delta': -0.2,
                'decoder_top1': 0.8, 'decoder_top1_base': 0.7, 'decoder_top1_delta': 0.1,
            })
        res = sap._build_decoder_retention({'a': {'status': 'ok', 'by_subtype': rows}})
        self.assertEqual(res['status'], 'ok')
        self.assertEqual(res['gate_status'], 'ok')
        self.assertTrue(res['direction_ok'])
        self.assertEqual(res['missing_subtypes'], [])
        self.assertEqual(len(res['by_subtype']), len(sap.MODAL_PRIVATE_SUBTYPES))
        partial = sap._build_decoder_retention({'a': {'status': 'ok', 'by_subtype': rows[:-1]}})
        self.assertEqual(partial['status'], 'partial')
        self.assertEqual(partial['missing_subtypes'], [rows[-1]['subtype']])
        self.assertIsNone(partial['direction_ok'])

    def test_modality_drop_probe_gate_and_contrasts(self):
        n, d = 16, 8
        g = torch.Generator().manual_seed(0)
        u = torch.randn(n, 2, generator=g)
        a = torch.randn(d, 2, generator=g)
        ctx = u @ a.t() + 0.02 * torch.randn(n, d, generator=g)
        tgt = u @ (a + 0.1 * torch.randn(d, 2, generator=g)).t() + 0.02 * torch.randn(n, d, generator=g)
        rows_ctx, rows_tgt = [], []
        img, cond, task, mod, cat, sub = [], [], [], [], [], []
        for i in range(n):
            entries = [
                ('cross_modal', 'text', 'full', ctx[i]),
                ('cross_modal', 'text', 'drop_text', 0.3 * ctx[i]),
                ('same_modal', 'text', 'full', ctx[i]),
                ('same_modal', 'text', 'mask_text', 0.5 * ctx[i]),
            ]
            for t, m, c, x in entries:
                rows_ctx.append(x)
                rows_tgt.append(tgt[i])
                img.append(i)
                cond.append(c)
                task.append(t)
                mod.append(m)
                cat.append('exact_year' if t == 'cross_modal' else 'subjective')
                sub.append('year_2018_vs_2019' if t == 'cross_modal' else 'memorable_vs_ordinary')
        blob = {
            'context_final_mean': torch.stack(rows_ctx),
            'target_final_mean': torch.stack(rows_tgt),
            'image_index': torch.tensor(img, dtype=torch.long),
            'condition': cond, 'task': task, 'modality': mod,
            'category': cat, 'subtype': sub,
        }
        with tempfile.TemporaryDirectory(prefix='modality_drop_probe_') as td:
            path = Path(td) / 'modality_drop.pt'
            torch.save(blob, path)
            args = Namespace(seeds='123,124', bootstrap=50, seed=0, cca_lambda=1.0)
            res = sap.run_modality_drop_probe(path, args)
        self.assertEqual(res['status'], 'ok')
        self.assertEqual(res['gate_status'], 'ok')
        self.assertTrue(res['full_present'])
        self.assertTrue(res['tasks_complete'])
        self.assertIn('drop_text', res['drop_conditions'])
        self.assertIn('mask_text', res['drop_conditions'])
        self.assertTrue(res['contrasts'])
        self.assertIn('cross_modal:text:full:drop_text:readout_cos', res['contrasts'])
        self.assertIn('same_modal:text:full:mask_text:readout_cos', res['contrasts'])
        self.assertGreater(res['overall']['readout_cos'], 0.3)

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
