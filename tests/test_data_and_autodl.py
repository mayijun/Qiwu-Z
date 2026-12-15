import contextlib; import io; import os; import tempfile; import unittest; from pathlib import Path; from unittest.mock import patch
from data_prepare.ledger import Ledger; from data_prepare import medium; from data_prepare.hf_datasets import _make_stream, mixture_iterator, prefetch_iterator, real_batch_fn, trim_ids_prefix
from scripts.train_on_AutoDL import run_train, select_coco_train_files
class LedgerTests(unittest.TestCase):
    def test_duplicate_shard_consumption_not_double_counted(self):
        with tempfile.TemporaryDirectory() as d:
            with Ledger(os.path.join(d, 'ledger.db')) as ledger:
                ds = ledger.mark_dataset(name='x', split='train'); ledger.mark_shard_consumed(ds, 'shard://a'); ledger.mark_shard_consumed(ds, 'shard://a')
                count = ledger.conn.execute('SELECT consumed_shards FROM datasets WHERE dataset_id=?', (ds,)).fetchone()[0]; self.assertEqual(count, 1)
                ledger.mark_shard_consumed(ds, 'shard://b', skipped=True)
                count = ledger.conn.execute('SELECT consumed_shards FROM datasets WHERE dataset_id=?', (ds,)).fetchone()[0]; self.assertEqual(count, 1)
                ledger.mark_shard_consumed(ds, 'shard://b')
                count = ledger.conn.execute('SELECT consumed_shards FROM datasets WHERE dataset_id=?', (ds,)).fetchone()[0]; self.assertEqual(count, 2)
class ManifestTests(unittest.TestCase):
    def test_downloaded_paths_are_written_to_manifest(self):
        with tempfile.TemporaryDirectory() as d:
            out = Path(d) / 'manifest.json'; path = Path(d) / 'train-00000.parquet'; path.write_bytes(b'parquet'); paths = [str(path)]
            manifest = medium.build_manifest('tiny', quick=True); manifest['train'][0]['data_files'] = paths; import json
            out.write_text(json.dumps(manifest), encoding='utf-8'); loaded = json.loads(out.read_text())
            self.assertEqual(loaded['train'][0]['data_files'], [str(path)]); self.assertTrue(Path(loaded['train'][0]['data_files'][0]).is_file())
class RowAllowlistTests(unittest.TestCase):
    def test_rows_file_filters_before_shuffle(self):
        import json
        from data_prepare.hf_datasets import _load_spec_dataset

        class DS:
            def __init__(self):
                self.calls = []
            def filter(self, fn, with_indices=False):
                self.calls.append(("filter", with_indices))
                assert with_indices is True
                assert [i for i in range(8) if fn(None, i)] == [2, 5]
                return self
            def shuffle(self, seed, buffer_size):
                self.calls.append(("shuffle", seed, buffer_size))
                return self

        with tempfile.TemporaryDirectory() as d:
            rows = Path(d) / "rows.json"
            rows.write_text(json.dumps({"rows": [5, 2, 5]}), encoding="utf-8")
            ds = DS()
            import datasets
            with patch.object(datasets, "load_dataset", return_value=ds):
                out = _load_spec_dataset(
                    {"data_files": ["unused.parquet"], "rows_file": str(rows)},
                    seed=42, shuffle_buffer=7)
            self.assertIs(out, ds)
            self.assertEqual(ds.calls, [("filter", True), ("shuffle", 42, 7)])

    def test_missing_rows_file_fails_closed(self):
        from data_prepare.hf_datasets import _load_spec_dataset
        with tempfile.TemporaryDirectory() as d:
            missing = str(Path(d) / "missing.json")
            with self.assertRaises(FileNotFoundError):
                _load_spec_dataset({"data_files": ["x"], "rows_file": missing},
                                   seed=1, shuffle_buffer=0)


class PrefetchTests(unittest.TestCase):
    def test_prefetch_preserves_order(self):
        gen = ((i, [i]) for i in range(20)); self.assertEqual(list(prefetch_iterator(gen, 2)), [(i, [i]) for i in range(20)])
    def test_prefetch_propagates_worker_exception(self):
        def gen():
            yield 1; raise RuntimeError('decode failed')
        it = prefetch_iterator(gen(), 1); self.assertEqual(next(it), 1)
        with self.assertRaisesRegex(RuntimeError, 'decode failed'):
            next(it)
class RealBatchTests(unittest.TestCase):
    def test_legacy_two_item_stream_unchanged(self):
        import torch; gen = iter([(torch.zeros(3, 4, 4), [1, 2, 0, 0])]); batch = real_batch_fn(gen, 1, torch.device('cpu'))(); self.assertEqual(len(batch), 2)
        self.assertEqual(batch[1].tolist(), [[1, 2, 0, 0]])
    def test_optional_source_labels_do_not_change_batch_contract(self):
        import torch; gen = iter([(torch.zeros(3, 4, 4), [1, 2, 0, 0], 'coco'), (torch.ones(3, 4, 4), [3, 4, 5, 0], 'imagenet')])
        fn = real_batch_fn(gen, 2, torch.device('cpu')); images, text = fn(); self.assertEqual(tuple(images.shape), (2, 3, 4, 4))
        self.assertEqual(text.shape, (2, 4)); self.assertEqual(fn.last_sources, ('coco', 'imagenet'))
class GoodViewDataTests(unittest.TestCase):
    class Tokenizer:
        pad_id = 0
        def encode(self, text, add_special_tokens=False):
            return [len(text), sum(ord(c) for c in text) % 97, 1, 2]
    def _stream(self, captions):
        from PIL import Image; import numpy as np
        img = Image.fromarray(np.zeros((16, 16, 3), dtype=np.uint8))
        ds = [{'image': img, 'caption': captions}]
        return _make_stream(ds, image_key='image', text_key='caption', tokenizer=self.Tokenizer(),
                            pad_id=0, text_len=8, image_size=8, good_view=True,
                            good_view_data=True, good_view_target=True, seed=7)
    def test_stream_returns_crop_and_target_views(self):
        item = next(self._stream(['a cat', 'a dog', 'a pet', 'an animal', 'a furry thing']))
        self.assertEqual(len(item), 3)
        image_src, ids_a, extra = item
        self.assertEqual(tuple(image_src.shape), (3, 8, 8))
        self.assertIn('good_view', extra)
        good = extra['good_view']
        self.assertEqual(tuple(good['image'].shape), (3, 8, 8))
        self.assertEqual(len(good['text']), 8)
        self.assertTrue(good['distinct'])
        self.assertNotEqual(ids_a, good['text'])
    def test_single_caption_falls_back_to_same_target(self):
        item = next(self._stream(['only caption']))
        good = item[2]['good_view']
        self.assertFalse(good['distinct'])
        self.assertEqual(item[1], good['text'])
    def test_mixture_iterator_keeps_source_and_good_view(self):
        from PIL import Image; import numpy as np
        from unittest.mock import patch
        img = Image.fromarray(np.zeros((16, 16, 3), dtype=np.uint8))
        ds = [{'image': img, 'caption': ['a cat', 'a dog']}]
        specs = [{'name': 'x', 'data_files': ['dummy'], 'image_key': 'image',
                  'text_key': 'caption', 'weight': 1.0}]
        with patch('data_prepare.hf_datasets._load_spec_dataset', return_value=ds):
            item = next(mixture_iterator(specs, self.Tokenizer(), 0, 8, 8, seed=1,
                                         include_source=True, good_view=True))
        self.assertEqual(len(item), 4)
        self.assertEqual(item[2], 'x')
        self.assertIn('good_view', item[3])
    def test_real_batch_fn_sets_good_view_side_effect(self):
        import torch
        fn = real_batch_fn(self._stream(['a cat', 'a dog']), 2, torch.device('cpu'))
        images, text = fn()
        self.assertEqual(tuple(images.shape), (2, 3, 8, 8))
        self.assertEqual(tuple(text.shape), (2, 8))
        self.assertIsNotNone(fn.last_good_view)
        good = fn.last_good_view
        self.assertEqual(tuple(good['image'].shape), (2, 3, 8, 8))
        self.assertEqual(tuple(good['text'].shape), (2, 8))
        self.assertEqual(good['distinct'].tolist(), [True, True])
        self.assertEqual(good['use_image'].tolist(), [True, True])
        self.assertEqual(good['use_text'].tolist(), [True, True])
    def test_target_only_keeps_first_source_and_disables_crop(self):
        stream = _make_stream(
            [{'image': __import__('PIL.Image', fromlist=['Image']).fromarray(
                __import__('numpy').zeros((16, 16, 3), dtype='uint8')),
              'caption': ['a cat', 'a dog']}],
            image_key='image', text_key='caption', tokenizer=self.Tokenizer(),
            pad_id=0, text_len=8, image_size=8, good_view=True,
            good_view_data=False, good_view_target=True, seed=7)
        item = next(stream)
        self.assertEqual(item[1][:4], self.Tokenizer().encode('a cat', 8))
        self.assertTrue(item[2]['good_view']['use_image'])
    def test_data_only_marks_target_disabled(self):
        stream = _make_stream(
            [{'image': __import__('PIL.Image', fromlist=['Image']).fromarray(
                __import__('numpy').zeros((16, 16, 3), dtype='uint8')),
              'caption': ['a cat', 'a dog']}],
            image_key='image', text_key='caption', tokenizer=self.Tokenizer(),
            pad_id=0, text_len=8, image_size=8, good_view=True,
            good_view_data=True, good_view_target=False, seed=7)
        good = next(stream)[2]['good_view']
        self.assertFalse(good['use_image'])
        self.assertFalse(good['use_text'])
class PrefixTrimTests(unittest.TestCase):
    def test_trim_ids_prefix_keeps_exact_prefix_and_pads(self):
        ids = [7, 8, 9, 10, 1, 0]
        self.assertEqual(trim_ids_prefix(ids, 3, 0), [7, 8, 9, 0, 0, 0])
        self.assertEqual(
            trim_ids_prefix(ids, 3, 0, eos_id=1, keep_eos=True),
            [7, 8, 1, 0, 0, 0])
        self.assertEqual(trim_ids_prefix(ids, 99, 0), ids)
        self.assertEqual(trim_ids_prefix(ids, 0, 0), ids)
    def test_trim_first_stream_is_two_tuple_and_uses_donor_length(self):
        from PIL import Image; import numpy as np
        class T:
            pad_id = 0; mask_id = 4; eos_id = 9
            def encode(self, text, length):
                ids = [i + 1 for i in range(min(len(text), length))]
                return ids + [0] * (length - len(ids))
        img = Image.fromarray(np.zeros((16, 16, 3), dtype='uint8'))
        ds = [{'image': img, 'caption': ['x' * 20, 'yy']}]
        for selection, expected in (
                ('trim_first', [1, 2]),
                ('trim_first_keep_eos', [1, 9])):
            gen = _make_stream(ds, image_key='image', text_key='caption', tokenizer=T(),
                               pad_id=0, text_len=32, image_size=8,
                               text_selection=selection, seed=7)
            saw_trim = False
            for _ in range(8):
                item = next(gen)
                self.assertEqual(len(item), 2)
                valid = [i for i in item[1] if i != 0]
                if len(valid) == 2:
                    saw_trim = True
                    self.assertEqual(valid, expected)
            self.assertTrue(saw_trim)
class DeterministicProbeStreamTests(unittest.TestCase):
    def test_augment_false_uses_same_image_transform_across_reads(self):
        from PIL import Image; import numpy as np; import torch; import data_prepare.hf_datasets as hf_datasets
        img = Image.fromarray(np.zeros((8, 8, 3), dtype=np.uint8)); ds = [{'image': img, 'caption': ['a caption']}]
        class Tokenizer:
            pad_id = 0
            def encode(self, text, add_special_tokens=False):
                return [1, 2, 3, 4]
        kwargs = dict(image_key='image', text_key='caption', tokenizer=Tokenizer(), pad_id=0, text_len=8, image_size=8)
        default_stream = _make_stream(ds, **kwargs); deterministic_stream = _make_stream(ds, augment=False, **kwargs); image_default, _ = next(default_stream)
        image_det, _ = next(deterministic_stream); self.assertEqual(tuple(image_det.shape), (3, 8, 8))
        with patch('data_prepare.hf_datasets.image_transform', wraps=hf_datasets.image_transform) as transform:
            next(_make_stream(ds, augment=False, **kwargs)); self.assertFalse(transform.call_args.kwargs['train'])
        self.assertTrue(torch.isfinite(image_det).all()); self.assertEqual(image_default.shape, image_det.shape)
class RobotDefaultTests(unittest.TestCase):
    def test_single_sample_forward_and_accumulated_update_defaults(self):
        from model.config import DEFAULTS; self.assertEqual(DEFAULTS.batch_size, 1); self.assertEqual(DEFAULTS.grad_accum, 4)
        self.assertEqual(DEFAULTS.max_grad_norm, 1.0)
class AutoDLArgumentTests(unittest.TestCase):
    def _args(self, grad_accum=None, grad_checkpoint=None):
        return type('Args', (), {'preset': 'tiny', 'image_size': None, 'data': 'real', 'data_config': '', 'optim': 'adamw', 'batch_size': 2, 'steps': 1, 'flow_steps': 0, 'save': '', 'save_dtype': 'bf16', 'eval_samples': 0, 'logdir': '', 'lr': None, 'seed': None, 'psi_h_ac_buffer': None, 'score': None, 'score_dsm_weight': None, 'score_anchor_weight': None, 'score_sigma_min': None, 'score_sigma_max': None, 'score_anchor_sigma': None, 'score_anchor_start': None, 'escape_loss_weight': None, 'escape_loss_tau': None, 'attn_layers': None, 'depth': None, 'patch_size': 16, 'text_max_len': 64, 'tokenizer': None, 'text_frontend': None, 'siglip2_text_model': None, 'freeze_text_tower': None, 'image_frontend': 'siglip2', 'siglip2_model': None, 'freeze_vision': None, 'freeze_frontend_txt': None, 'freeze_frontend_img': None, 'train_native_connector_txt': True, 'train_native_connector_img': False, 'native_pool_text_last_nomask': True, 'native_text_no_mask': True, 'cross_txt_q_adapter': 'lif', 'cross_txt_q_adapter_ratio': 0.25, 'cross_txt_q_adapter_beta': 0.9, 'cross_txt_q_adapter_threshold': 0.5, 'cross_txt_q_adapter_steps': 4, 'cross_txt_q_adapter_gamma': 1.0, 'spectral_reg': None, 'higher_order_weight': None, 'token_mpr_weight': None, 'token_mpr_r_cap': None, 'token_mpr_eps': None, 'token_anchor_weight': None, 'token_center_anchor_weight': None, 'token_center_anchor_min_energy': None, 'token_center_pr_weight': None, 'token_center_pr_r_cap': None, 'token_center_pr_energy_low': None, 'token_center_pr_energy_high': None, 'token_center_pr_eps': None, 'token_c9_weight': None, 'token_c9_r_cap': None, 'token_c9_eta': None, 'token_c9_r99_fraction': None, 'token_c9_min_anchor_energy': None, 'token_c9_energy_low': None, 'token_c9_energy_high': None, 'token_c9_eps': None, 'token_c10_weight': None, 'token_c10_alpha': None, 'token_c10_r_cap': None, 'token_c10_eps': None, 'token_mid_cos_weight': None, 'token_mid_cos_block': None, 'token_direct_ctx_weight': None, 'token_ctx_recon_weight': None, 'token_center_cos_weight': None, 'token_center_cos_img_weight': None, 'token_frontend_center_cos_weight': None, 'token_frontend_center_cos_img_weight': None, 'token_c17_weight': None, 'token_c17_img_weight': None, 'token_c17_rho': None, 'token_c17_r_cap': None, 'token_c17_eps': None, 'ssm_token_center': None, 'cross_mask_weight': None, 'cross_pred_loss': 'l1', 'token_frontend_center_anchor_weight': 0.1, 'token_frontend_center_anchor_img_weight': 0.0, 'stat_pred_weight': 100.0, 'stat_pred_img_weight': 0.0, 'stat_pred_rank': 8, 'stat_pred_hidden_ratio': 0.5, 'stat_pred_seed': 7901, 'stat_pred_hidden_dim': 0, 'pac_new_lr_scale': None, 'spectral_smallbatch_mode': None, 'higher_order_target_mode': None, 'higher_order_joint_gate': None, 'resume': '', 'save_every': 0, 'grad_accum': grad_accum, 'grad_checkpoint': grad_checkpoint, 'freeze_text_decoder': None, 'cross_text_gen_point': 'predictor'})()
    def test_grad_accum_default_and_explicit_one_are_forwarded(self):
        for value, expected in ((None, 4), (1, 1), (3, 3)):
            with self.subTest(value=value):
                argv = []
                with patch('scripts.train_on_AutoDL._bnb_ok', return_value=False), patch('sys.argv', ['old']):
                    args = self._args(value)
                    def capture():
                        import sys; argv.extend(sys.argv)
                    with patch('training.train.main', side_effect=capture):
                        run_train(args, Path('m.json'), Path('c.pt'), Path('logs'))
                self.assertEqual(argv[argv.index('--grad-accum') + 1], str(expected))
    def test_grad_checkpoint_three_state_forwarding(self):
        for value, expected in ((None, None), (False, '0'), (True, '1')):
            with self.subTest(value=value):
                argv = []
                with patch('scripts.train_on_AutoDL._bnb_ok', return_value=False), patch('sys.argv', ['old']):
                    args = self._args(grad_checkpoint=value)
                    def capture():
                        import sys; argv.extend(sys.argv)
                    with patch('training.train.main', side_effect=capture):
                        run_train(args, Path('m.json'), Path('c.pt'), Path('logs'))
                if expected is None:
                    self.assertNotIn('--grad-checkpoint', argv)
                else:
                    self.assertEqual(argv[argv.index('--grad-checkpoint') + 1], expected)
    def test_freeze_text_decoder_three_state_forwarding(self):
        for value, expected in ((None, None), (False, 'False'), (True, 'True')):
            with self.subTest(value=value):
                argv = []
                with patch('scripts.train_on_AutoDL._bnb_ok', return_value=False), patch('sys.argv', ['old']):
                    args = self._args()
                    args.freeze_text_decoder = value
                    def capture():
                        import sys; argv.extend(sys.argv)
                    with patch('training.train.main', side_effect=capture):
                        run_train(args, Path('m.json'), Path('c.pt'), Path('logs'))
                if expected is None:
                    self.assertNotIn('--freeze-text-decoder', argv)
                else:
                    self.assertEqual(argv[argv.index('--freeze-text-decoder') + 1], expected)

    def test_cp_normalization_overrides_are_forwarded(self):
        argv = []
        with patch('scripts.train_on_AutoDL._bnb_ok', return_value=False), patch('sys.argv', ['old']):
            args = self._args()
            args.cross_pred_normalization = 'layered'
            args.cross_pred_source_norm = 'mean'
            args.cross_pred_target_norm = 'mean'
            args.cross_pred_row_weight = 'instance'
            args.cross_pred_missing = 'renormalize'
            args.cross_pred_pair_scale = 2.0
            args.cross_pred_target_weights = '{"image":1,"text":1}'
            def capture():
                import sys; argv.extend(sys.argv)
            with patch('training.train.main', side_effect=capture):
                run_train(args, Path('m.json'), Path('c.pt'), Path('logs'))
        for flag, value in (
                ('--cross-pred-normalization', 'layered'),
                ('--cross-pred-source-norm', 'mean'),
                ('--cross-pred-target-norm', 'mean'),
                ('--cross-pred-row-weight', 'instance'),
                ('--cross-pred-missing', 'renormalize'),
                ('--cross-pred-pair-scale', '2.0'),
                ('--cross-pred-target-weights', '{"image":1,"text":1}')):
            self.assertEqual(argv[argv.index(flag) + 1], value)

    def test_vision_frontend_overrides_are_forwarded(self):
        argv = []
        with patch('scripts.train_on_AutoDL._bnb_ok', return_value=False), patch('sys.argv', ['old']):
            args = self._args()
            def capture():
                import sys; argv.extend(sys.argv)
            with patch('training.train.main', side_effect=capture):
                run_train(args, Path('m.json'), Path('c.pt'), Path('logs'))
        for flag, value in (('--cross-text-gen-point', 'predictor'), ('--patch-size', '16'), ('--text-max-len', '64'), ('--image-frontend', 'siglip2'), ('--train-native-connector-txt', 'True'), ('--train-native-connector-img', 'False'), ('--native-pool-text-last-nomask', 'True'), ('--native-text-no-mask', 'True'), ('--cross-txt-q-adapter', 'lif'), ('--cross-txt-q-adapter-ratio', '0.25'), ('--cross-txt-q-adapter-beta', '0.9'), ('--cross-txt-q-adapter-threshold', '0.5'), ('--cross-txt-q-adapter-steps', '4'), ('--cross-txt-q-adapter-gamma', '1.0'), ('--cross-pred-loss', 'l1'), ('--token-frontend-center-anchor-weight', '0.1'), ('--token-frontend-center-anchor-img-weight', '0.0'), ('--stat-pred-weight', '100.0'), ('--stat-pred-img-weight', '0.0'), ('--stat-pred-rank', '8'), ('--stat-pred-hidden-ratio', '0.5')):
            self.assertEqual(argv[argv.index(flag) + 1], value)
class TrainingCLIArgumentTests(unittest.TestCase):
    def test_c8_c9_loss_options_are_registered(self):
        import sys; from training.train import main; argv = ['training.train', '--help']; output = io.StringIO()
        with patch.object(sys, 'argv', argv), contextlib.redirect_stdout(output):
            with self.assertRaises(SystemExit) as ctx:
                main()
        self.assertEqual(ctx.exception.code, 0); help_text = output.getvalue()
        for flag in ('--token-center-anchor-weight', '--token-center-pr-weight', '--token-c9-weight', '--token-c9-r-cap', '--token-c9-eta', '--token-c10-weight', '--token-c10-alpha', '--token-mid-cos-weight', '--token-mid-cos-block', '--token-direct-ctx-weight', '--token-ctx-recon-weight', '--token-center-cos-weight', '--token-center-cos-img-weight', '--token-frontend-center-cos-weight', '--token-frontend-center-cos-img-weight', '--token-c17-weight', '--token-c17-img-weight', '--token-c17-rho', '--token-c17-r-cap', '--token-c17-eps', '--freeze-frontend-txt', '--freeze-frontend-img', '--train-native-connector-txt', '--train-native-connector-img', '--native-pool-text-last-nomask', '--native-text-no-mask', '--cross-txt-q-adapter', '--cross-txt-q-adapter-ratio', '--cross-txt-q-adapter-beta', '--cross-txt-q-adapter-threshold', '--cross-txt-q-adapter-steps', '--cross-txt-q-adapter-gamma'):
            self.assertIn(flag, help_text)
class AutoDLSelectionTests(unittest.TestCase):
    def test_coco_excludes_validation_and_test(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            for name in ('train-00000.parquet', 'validation-00000.parquet', 'test-00000.parquet'):
                (root / name).write_bytes(b'x')
            selected = select_coco_train_files(root); self.assertEqual([Path(p).name for p in selected], ['train-00000.parquet'])
    def test_no_train_returns_empty(self):
        with tempfile.TemporaryDirectory() as d:
            (Path(d) / 'validation-00000.parquet').write_bytes(b'x'); self.assertEqual(select_coco_train_files(d), [])
class ArchiveExtractionTests(unittest.TestCase):
    def test_all_archives_are_extracted(self):
        from scripts.train_on_AutoDL import _extract_all_archives
        with tempfile.TemporaryDirectory() as d:
            root = Path(d); found = root / 'archives'; found.mkdir()
            for name in ('train.tar', 'val.tar'):
                (found / name).write_bytes(b'x')
            with patch('scripts.train_on_AutoDL._extract_archive') as extract:
                extract.side_effect = lambda archive, out: Path(out)
                with patch('scripts.train_on_AutoDL._layout', return_value=(None, None, None)):
                    _extract_all_archives(found, root)
            self.assertEqual(extract.call_count, 2)
class DownloadCLITests(unittest.TestCase):
    def test_help_has_no_network_side_effect(self):
        from data_prepare import download
        with patch.object(download, '_urls') as urls:
            with contextlib.redirect_stdout(io.StringIO()):
                with self.assertRaises(SystemExit) as ctx:
                    download.main(['--help'])
            self.assertEqual(ctx.exception.code, 0); urls.assert_not_called()
if __name__ == '__main__':
    unittest.main()
