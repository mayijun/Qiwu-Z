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
        self.assertEqual(DEFAULTS.save_dtype, "bf16")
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
    def test_default_batch_and_save_dtype_follow_central_config(self):
        argv = []
        with patch('scripts.train_on_AutoDL._bnb_ok', return_value=False), patch('sys.argv', ['old']):
            args = self._args()
            args.batch_size = None
            def capture():
                import sys; argv.extend(sys.argv)
            with patch('training.train.main', side_effect=capture):
                run_train(args, Path('m.json'), Path('c.pt'), Path('logs'))
        self.assertEqual(argv[argv.index('--batch-size') + 1], '1')
        self.assertNotIn('--save-dtype', argv)
        # 新默认（M4、保护/守卫）必须由 train.py 回填 config，而不是在入口硬编码覆盖。
        for flag in ('--decoder-source-cross-attn', '--decoder-cross-attn-lr-scale',
                     '--decoder-cross-attn-gate-learnable', '--encoder-co-train-guard'):
            self.assertNotIn(flag, argv)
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


class AutoDLQueueTests(unittest.TestCase):
    """AutoDL 租约探测判据、队列公平性、并行探测与 registry 运维的不变量测试。"""
    _HOSTS = ('fake1', 'fake2')

    def _make_env(self, root, hosts=None):
        hosts = hosts or self._HOSTS
        lines = []
        for idx, host in enumerate(hosts):
            up = host.upper()
            lines += [f'export AUTODL_{up}_HOST=10.0.0.{idx + 1}',
                      f'export AUTODL_{up}_PORT=22',
                      f'export AUTODL_{up}_USER=root',
                      f'export AUTODL_{up}_KEY=/nonexistent/key']
        path = Path(root) / 'test.env'
        path.write_text('\n'.join(lines) + '\n', encoding='utf-8')
        return path

    def _queue_args(self, root, env_path, *argv):
        from dev import autodl_queue as aq
        return aq.build_parser().parse_args(
            ['--registry', str(Path(root) / 'registry.json'), '--env', str(env_path), *argv])

    def _run_queue(self, fn, *args, **kwargs):
        out, err = io.StringIO(), io.StringIO()
        with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
            result = fn(*args, **kwargs)
        return result, out.getvalue(), err.getvalue()

    def test_probe_classification_distinguishes_stale_python_and_active_cpu(self):
        import datetime as dt
        from dev import autodl_lease as al
        stale_out = '\n'.join([
            'now_epoch=1000', 'compute_apps=0', 'py_procs=1', 'py_cpu_seconds=0.00',
            'py_proc=123\t10000\t0.00\t.venv/bin/python -', 'disk=x',
        ])
        info = al._parse_probe_output(stale_out)
        info['at'] = al._iso(al._now())
        self.assertEqual(al._classify_probe(info)['verdict'], 'stale_python')

        prev = {'at': al._iso(al._now() - dt.timedelta(minutes=1)),
                'py_processes': [{'pid': 42, 'etimes': 100.0, 'cpu_s': 10.0, 'args': 'x'}]}
        active_out = 'now_epoch=1\ncompute_apps=0\npy_procs=1\npy_cpu_seconds=70.0\npy_proc=42\t160\t70.0\t.venv/bin/python train.py\n'
        active = al._parse_probe_output(active_out)
        active['at'] = al._iso(al._now())
        probe = al._classify_probe(active, prev)
        self.assertEqual(probe['verdict'], 'busy_cpu')
        self.assertEqual(probe['busy_reason'], 'python_cpu')

        gpu = al._parse_probe_output('compute_apps=1\npy_procs=3\n')
        gpu['at'] = al._iso(al._now())
        self.assertEqual(al._classify_probe(gpu)['verdict'], 'busy_gpu')

        now = al._now()
        recent = al._parse_probe_output(
            f'now_epoch={int(now.timestamp()) - 60}\ncompute_apps=0\npy_procs=0\n'
            f'latest_file={now.timestamp()} /root/tf-logs/x.log\n')
        recent['at'] = al._iso(now)
        self.assertEqual(al._classify_probe(recent)['verdict'], 'busy_cpu')
        self.assertTrue(recent['recent_write'])

        idle = al._parse_probe_output('compute_apps=0\npy_procs=0\n')
        idle['at'] = al._iso(now)
        self.assertEqual(al._classify_probe(idle)['verdict'], 'idle')

    def test_stale_python_lease_is_reaped_after_grace_but_busy_gpu_is_not(self):
        import datetime as dt
        from dev import autodl_lease as al
        with tempfile.TemporaryDirectory() as d:
            reg_path = Path(d) / 'registry.json'
            with al.Registry(reg_path) as reg:
                lease = al.make_lease(reg, 'fake1', 'exp-a', eta_hours=1.0)
                lease['started_at'] = al._iso(al._now() - dt.timedelta(hours=3))
                lease['expected_done_at'] = al._iso(al._now() - dt.timedelta(hours=1))
                lease['expires_at'] = al._iso(al._now() - dt.timedelta(minutes=10))
                reg.save()
            stale = {'at': al._iso(al._now()), 'verdict': 'stale_python',
                     'compute_apps': 0, 'py_procs': 1, 'busy_reason': 'stale_python'}
            busy_gpu = {'at': al._iso(al._now()), 'verdict': 'busy_gpu',
                        'compute_apps': 1, 'py_procs': 0, 'busy_reason': 'gpu_compute'}
            with al.Registry(reg_path) as reg:
                lease = reg.data['leases'][0]
                outcome, _ = al._settle_probe(reg, lease, stale, 5.0, allow_reap=True)
                self.assertEqual(outcome, 'idle_pending')
                self.assertIsNotNone(lease['stale_since'])
                lease['idle_since'] = al._iso(al._now() - dt.timedelta(minutes=6))
                outcome, _ = al._settle_probe(reg, lease, busy_gpu, 5.0, allow_reap=True)
                self.assertEqual(outcome, 'busy')
                self.assertIsNone(lease['idle_since'])
                lease['idle_since'] = al._iso(al._now() - dt.timedelta(minutes=6))
                outcome, _ = al._settle_probe(reg, lease, stale, 5.0, allow_reap=True)
                self.assertEqual(outcome, 'reaped')
                self.assertEqual(lease['released_reason'], 'reaped_idle')

    def test_queue_fifo_tags_reserved_and_duplicate_dispatch(self):
        from dev import autodl_lease as al
        from dev import autodl_queue as aq
        with tempfile.TemporaryDirectory() as d:
            env_path = self._make_env(d)
            reg_path = Path(d) / 'registry.json'
            with patch.object(al, '_git_rev', return_value='test'):
                for exp, argv_extra in (('exp-a', []), ('exp-b', []), ('exp-c', ['--tag', 'fast'])):
                    args = self._queue_args(d, env_path, 'queue', 'submit',
                                            '--experiment', exp, '--run', 'r', '--eta-hours', '1',
                                            '--no-autostart', *argv_extra)
                    self._run_queue(aq.cmd_queue_submit, None, args)
                with al.Registry(reg_path) as reg:
                    reg.data.setdefault('hosts', {})['fake2'] = {
                        'enabled': True, 'tags': ['fast'], 'note': ''}
                    # 手动加入一个与 Q0001 同名 experiment 的排队任务，验证调度不双开。
                    aq._ensure_queue(reg)['jobs'].append({
                        'id': 'Q0004', 'state': 'queued', 'experiment': 'exp-a',
                        'run': 'r2', 'log': '', 'note': '', 'host': 'any', 'tags': [],
                        'parallel': False, 'eta_hours': 1.0, 'ttl_hours': 2.0,
                        'code_rev': 'test', 'submitted_by': 'test',
                        'submitted_at': al._iso(al._now()),
                        'expires_at': al._iso(al._now() + __import__('datetime').timedelta(hours=1)),
                        'assigned_at': None, 'assigned_host': None, 'lease_id': None,
                        'finished_at': None, 'finish_reason': None,
                    })
                    reg.save()
            tick_args = type('Args', (), {
                'registry': str(reg_path), 'env': str(env_path),
                'probe_interval': 60.0, 'probe_timeout': 1, 'grace_minutes': 5.0,
            })()
            with patch.object(al, '_git_rev', return_value='test'):
                notes, _, _ = self._run_queue(aq._tick, tick_args)
            self.assertTrue(any('分配 Q0001' in n for n in notes))
            with al.Registry(reg_path) as reg:
                jobs = {j['id']: j for j in reg.data['queue']['jobs']}
                self.assertEqual(jobs['Q0001']['state'], 'assigned')
                self.assertEqual(jobs['Q0001']['assigned_host'], 'fake1')
                self.assertEqual(jobs['Q0002']['assigned_host'], 'fake2')
                # Q0003 需要 fast 标签，只能去 fake2；但 fake2 已被更早的 Q0002 占用。
                self.assertEqual(jobs['Q0003']['state'], 'queued')
                # Q0004 与 Q0001 同 experiment 且非 parallel，不得并行分配。
                self.assertEqual(jobs['Q0004']['state'], 'queued')

            # fake2 空闲后，带 fast 标签的 Q0003 优先于无标签 Q0004（按提交顺序/可匹配）。
            with al.Registry(reg_path) as reg:
                for x in reg.data['leases']:
                    if x['host'] == 'fake2':
                        x['released_at'] = al._iso(al._now())
                reg.data['reservations'] = {'fake1': {'state': 'reserved_release',
                                                      'reason': 'test'}}
                reg.save()
            with patch.object(al, '_git_rev', return_value='test'):
                notes2, _, _ = self._run_queue(aq._tick, tick_args)
            with al.Registry(reg_path) as reg:
                jobs = {j['id']: j for j in reg.data['queue']['jobs']}
                self.assertEqual(jobs['Q0003']['state'], 'assigned')
                self.assertEqual(jobs['Q0003']['assigned_host'], 'fake2')
                # fake1 被预约释放，Q0004 继续等待。
                self.assertEqual(jobs['Q0004']['state'], 'queued')

    def test_queue_submit_eta_default_and_overstatement_warning(self):
        import datetime as dt
        from dev import autodl_lease as al
        from dev import autodl_queue as aq
        with tempfile.TemporaryDirectory() as d:
            env_path = self._make_env(d)
            reg_path = Path(d) / 'registry.json'
            now = al._now()
            with al.Registry(reg_path) as reg:
                lease = al.make_lease(reg, 'fake1', 'prev', eta_hours=1.0,
                                      t=now - dt.timedelta(minutes=30))
                lease['started_at'] = al._iso(now - dt.timedelta(minutes=30))
                lease['released_at'] = al._iso(now)
                lease['released_reason'] = 'manual'
                reg.save()
            with patch.object(al, '_git_rev', return_value='test'):
                args = self._queue_args(d, env_path, 'queue', 'submit',
                                        '--experiment', 'exp-default', '--run', 'r',
                                        '--no-autostart')
                _, _, err = self._run_queue(aq.cmd_queue_submit, None, args)
                self.assertIn('未指定 --eta-hours', err)
                args2 = self._queue_args(d, env_path, 'queue', 'submit',
                                         '--experiment', 'exp-over', '--run', 'r',
                                         '--eta-hours', '4', '--no-autostart')
                _, _, err2 = self._run_queue(aq.cmd_queue_submit, None, args2)
                self.assertIn('明显高于', err2)
            with al.Registry(reg_path) as reg:
                jobs = {j['experiment']: j for j in reg.data['queue']['jobs']}
                self.assertEqual(jobs['exp-default']['eta_hours'], 0.75)
                self.assertEqual(jobs['exp-over']['eta_hours'], 4.0)

    def test_acquire_any_blocked_when_queue_has_waiting_job(self):
        from dev import autodl_lease as al
        from dev import autodl_queue as aq
        with tempfile.TemporaryDirectory() as d:
            env_path = self._make_env(d)
            reg_path = Path(d) / 'registry.json'
            with patch.object(al, '_git_rev', return_value='test'):
                args = self._queue_args(d, env_path, 'queue', 'submit',
                                        '--experiment', 'queued-exp', '--run', 'r',
                                        '--eta-hours', '1', '--no-autostart')
                self._run_queue(aq.cmd_queue_submit, None, args)
            parser = al.build_parser()
            base = ['--registry', str(reg_path), '--env', str(env_path),
                    'acquire', '--host', 'any', '--experiment', 'new-exp']
            with self.assertRaises(SystemExit) as ctx, contextlib.redirect_stderr(io.StringIO()):
                al._acquire_impl(None, parser.parse_args(base))
            self.assertEqual(ctx.exception.code, al.EXIT_QUEUE_BACKLOG)
            with contextlib.redirect_stderr(io.StringIO()), contextlib.redirect_stdout(io.StringIO()):
                lease = al._acquire_impl(
                    None, parser.parse_args(base + ['--eta-hours', '0.5',
                                                    '--allow-queue-bypass']))
            self.assertEqual(lease['host'], 'fake1')

    def test_pick_host_skips_disabled(self):
        from dev import autodl_lease as al
        from dev import autodl_queue as aq
        with tempfile.TemporaryDirectory() as d:
            reg_path = Path(d) / 'registry.json'
            now = al._now()
            with al.Registry(reg_path) as reg:
                aq._ensure_queue(reg)
                reg.data['hosts'] = {
                    'fake1': {'enabled': False, 'tags': [], 'note': ''},
                    'fake2': {'enabled': True, 'tags': [], 'note': ''},
                }
                reg.save()
                host = al._pick_host(reg, ['fake1', 'fake2'], now)
                self.assertEqual(host, 'fake2')

    def test_host_retire_does_not_hold_registry_lock_during_remote_ops(self):
        import fcntl
        from dev import autodl_lease as al
        from dev import autodl_queue as aq
        with tempfile.TemporaryDirectory() as d:
            env_path = self._make_env(d, hosts=('fake1',))
            reg_path = Path(d) / 'registry.json'
            args = aq.build_parser().parse_args([
                '--registry', str(reg_path), '--env', str(env_path),
                'host', 'retire', '--host', 'fake1', '--reason', 'test',
                '--dest', str(Path(d) / 'archive'), '--timeout', '1'])
            checks = []

            def assert_lock_free():
                lock_path = reg_path.with_suffix('.lock')
                with open(lock_path, 'a+', encoding='utf-8') as fh:
                    fcntl.flock(fh, fcntl.LOCK_EX | fcntl.LOCK_NB)
                    fcntl.flock(fh, fcntl.LOCK_UN)
                checks.append(True)

            def fake_check(_reg, ns):
                self.assertEqual(ns.registry, args.registry)
                assert_lock_free()

            def fake_archive(_reg, ns):
                self.assertEqual(ns.registry, args.registry)
                assert_lock_free()

            with patch.object(al, 'cmd_drain_check', side_effect=fake_check), \
                    patch.object(al, 'cmd_drain_archive', side_effect=fake_archive):
                _, out, _ = self._run_queue(aq.cmd_host_retire, None, args)
            self.assertEqual(len(checks), 2)
            self.assertIn('退租前准备完成', out)
            with al.Registry(reg_path) as reg:
                res = reg.data['reservations']['fake1']
                self.assertEqual(res['retire']['archive_dest'], str(Path(d) / 'archive'))

    def test_board_reserved_host_shows_active_lease_and_assigned_job(self):
        from dev import autodl_lease as al
        from dev import autodl_queue as aq
        with tempfile.TemporaryDirectory() as d:
            env_path = self._make_env(d)
            reg_path = Path(d) / 'registry.json'
            with al.Registry(reg_path) as reg:
                aq._ensure_queue(reg)
                lease = al.make_lease(reg, 'fake1', 'exp-board', run='run-x',
                                      eta_hours=1.0, queue_job='Q0001')
                reg.data['queue']['jobs'].append({
                    'id': 'Q0001', 'state': 'assigned', 'experiment': 'exp-board',
                    'run': 'run-x', 'log': '', 'note': '', 'host': 'any', 'tags': [],
                    'parallel': False, 'eta_hours': 1.0, 'ttl_hours': 2.0,
                    'submitted_at': al._iso(al._now()), 'assigned_at': al._iso(al._now()),
                    'assigned_host': 'fake1', 'lease_id': lease['id'],
                    'finished_at': None, 'finish_reason': None,
                })
                reg.data['reservations'] = {'fake1': {
                    'state': 'reserved_release', 'reason': 'test-retire',
                    'deadline': '', 'created_at': al._iso(al._now())}}
                reg.save()
            args = self._queue_args(d, env_path, 'board')
            with al.Registry(reg_path) as reg:
                _, out, _ = self._run_queue(aq.cmd_board, reg, args)
            lines = [ln for ln in out.splitlines() if ln.startswith('fake1')]
            self.assertTrue(lines)
            self.assertIn('reserved_release', lines[0])
            self.assertIn(lease['id'], lines[0])
            self.assertIn('exp-board', lines[0])
            self.assertIn('job=Q0001', lines[0])
            self.assertIn('lease_health=active', lines[0])

    def test_probe_backoff_prune_and_daemon_env(self):
        import datetime as dt
        from dev import autodl_lease as al
        from dev import autodl_queue as aq
        args = type('Args', (), {'probe_interval': 60.0})()
        now = al._now()
        fresh_fail = {'probe_at': al._iso(now - dt.timedelta(seconds=130)),
                      'probe_fail_streak': 2}
        self.assertTrue(aq._probe_due(fresh_fail, now, args))
        self.assertFalse(aq._probe_due({'probe_at': al._iso(now - dt.timedelta(seconds=70)),
                                        'probe_fail_streak': 3}, now, args))
        self.assertTrue(aq._probe_due({'probe_at': al._iso(now - dt.timedelta(seconds=250)),
                                       'probe_fail_streak': 3}, now, args))

        with tempfile.TemporaryDirectory() as d:
            reg_path = Path(d) / 'registry.json'
            old = now - dt.timedelta(days=20)
            with al.Registry(reg_path) as reg:
                aq._ensure_queue(reg)
                old_lease = al.make_lease(reg, 'fake1', 'old', eta_hours=1.0, t=old)
                old_lease['released_at'] = al._iso(old)
                recent_lease = al.make_lease(reg, 'fake1', 'recent', eta_hours=1.0)
                recent_lease['released_at'] = al._iso(now)
                open_lease = al.make_lease(reg, 'fake1', 'open', eta_hours=1.0)
                reg.data['queue']['jobs'] = [
                    {'id': 'Q0001', 'state': 'done', 'experiment': 'a',
                     'submitted_at': al._iso(old), 'finished_at': al._iso(old)},
                    {'id': 'Q0002', 'state': 'done', 'experiment': 'b',
                     'submitted_at': al._iso(now), 'finished_at': al._iso(now)},
                ]
                dropped_l, dropped_j = aq._prune_registry(reg, now)
                self.assertEqual((dropped_l, dropped_j), (1, 1))
                self.assertEqual({x['experiment'] for x in reg.data['leases']},
                                 {'recent', 'open'})
                self.assertEqual([j['id'] for j in reg.data['queue']['jobs']], ['Q0002'])

            with patch.dict(os.environ, {'LD_PRELOAD': '/x/sbox.so', 'VSCODE_PID': '1',
                                         'TRAE_CHAT_SESSION_ID': 'sess', 'KEEP_ME': 'yes'},
                            clear=True):
                env = aq._daemon_env('/tmp/queue.log')
            self.assertNotIn('LD_PRELOAD', env)
            self.assertNotIn('VSCODE_PID', env)
            self.assertEqual(env['TRAE_CHAT_SESSION_ID'], 'sess')
            self.assertEqual(env['KEEP_ME'], 'yes')
            self.assertEqual(env['AUTODL_QUEUE_LOG_PATH'], '/tmp/queue.log')

            log_path = Path(d) / 'q.log'
            log_path.write_text('x' * 20, encoding='utf-8')
            backup = aq._rotate_log_file(log_path, max_bytes=10)
            self.assertEqual(backup, log_path.with_name('q.log.1'))
            self.assertFalse(log_path.exists())
            self.assertEqual(backup.read_text(encoding='utf-8'), 'x' * 20)

    def test_tick_with_probe_runner_settles_stale_python_lease(self):
        import datetime as dt
        import time as _time
        from dev import autodl_lease as al
        from dev import autodl_queue as aq
        with tempfile.TemporaryDirectory() as d:
            env_path = self._make_env(d, hosts=('fake1',))
            reg_path = Path(d) / 'registry.json'
            now = al._now()
            with al.Registry(reg_path) as reg:
                lease = al.make_lease(reg, 'fake1', 'exp-stale', eta_hours=1.0,
                                      t=now - dt.timedelta(hours=3))
                lease['started_at'] = al._iso(now - dt.timedelta(hours=3))
                lease['expected_done_at'] = al._iso(now - dt.timedelta(hours=1))
                lease['expires_at'] = al._iso(now - dt.timedelta(minutes=10))
                reg.save()
            args = type('Args', (), {'registry': str(reg_path), 'env': str(env_path),
                                     'probe_interval': 0.0, 'probe_timeout': 1,
                                     'grace_minutes': 0.0})()
            fake = lambda *a, **k: {'at': al._iso(al._now()), 'verdict': 'stale_python',
                                    'compute_apps': 0, 'py_procs': 1, 'busy_reason': 'stale_python'}
            runner = aq._ProbeRunner(max_workers=1)
            try:
                with patch.object(al, '_probe_remote', side_effect=fake):
                    deadline = _time.monotonic() + 2
                    notes = []
                    while _time.monotonic() < deadline:
                        notes.extend(aq._tick(args, runner))
                        with al.Registry(reg_path) as reg:
                            if reg.data['leases'][0].get('released_at'):
                                break
                        _time.sleep(0.01)
            finally:
                runner.shutdown()
            with al.Registry(reg_path) as reg:
                self.assertEqual(reg.data['leases'][0]['released_reason'], 'reaped_idle')
                self.assertTrue(any('回收孤儿租约' in n for n in notes))

    def test_parallel_probe_runner_does_not_block_caller(self):
        import time as _time
        from dev import autodl_lease as al
        from dev import autodl_queue as aq

        def fake_probe(_profile, _log, _timeout, _prev=None):
            _time.sleep(0.15)
            return {'at': al._iso(al._now()), 'verdict': 'idle'}

        runner = aq._ProbeRunner(max_workers=2)
        try:
            with patch.object(al, '_probe_remote', side_effect=fake_probe):
                started = _time.monotonic()
                runner.submit({'lease_id': 'L0001', 'profile': {}, 'log': '',
                               'timeout': 1, 'prev_probe': None})
                first = runner.poll()
                elapsed = _time.monotonic() - started
                self.assertEqual(first, [])
                self.assertLess(elapsed, 0.12)
                deadline = _time.monotonic() + 2
                done = []
                while not done and _time.monotonic() < deadline:
                    done = runner.poll()
                    _time.sleep(0.02)
                self.assertEqual([lid for lid, _ in done], ['L0001'])
                self.assertEqual(done[0][1]['verdict'], 'idle')
        finally:
            runner.shutdown()


if __name__ == '__main__':
    unittest.main()
