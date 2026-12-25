import os; import tempfile; import unittest; from pathlib import Path; from unittest.mock import patch
from data_prepare.ledger import Ledger; from data_prepare import medium
from data_prepare.hf_datasets import _make_stream, mixture_iterator, prefetch_iterator, real_batch_fn, trim_ids_prefix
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


class ConcatCaptionTests(unittest.TestCase):
    def test_concat_variable_caption_count_defaults_to_concat(self):
        from data_prepare.hf_datasets import _select_text, normalize_caption_spec
        for k in (1, 2, 5, 8):
            caps = [f'cap{i}' for i in range(k)]
            joined = _select_text(caps, 'concat', caption_separator='|')
            self.assertEqual(joined, '|'.join(caps))
            self.assertEqual(_select_text(caps, 'first'), caps[0])
        self.assertEqual(
            _select_text(['', 'a', None, 'bb'], 'concat', caption_separator='|'),
            'a|bb')
        self.assertEqual(_select_text([], 'concat'), '')
        self.assertEqual(_select_text('single', 'concat'), 'single')
        # 全局默认已切换为 concat；first 仍可显式指定。
        self.assertEqual(_select_text(['a', 'bb', 'ccc']), 'a bb ccc')
        self.assertEqual(_select_text(['a', 'bb', 'ccc'], 'first'), 'a')
        self.assertEqual(_select_text(['a', 'bb', 'ccc'], 'concat'), 'a bb ccc')
        spec = normalize_caption_spec({'name': 'flickr30k-train'})
        self.assertEqual(spec['text_selection'], 'concat')
        self.assertEqual(spec['caption_separator'], ' ')
        self.assertEqual(spec['chat_template']['align_roles'], ['assistant'])
        explicit = normalize_caption_spec(
            {'name': 'legacy', 'text_selection': 'first', 'chat_template': None})
        self.assertEqual(explicit['text_selection'], 'first')
        self.assertIsNone(explicit['chat_template'])

    def test_concat_stream_yields_each_image_once_with_all_captions(self):
        from PIL import Image
        import numpy as np
        from data_prepare.hf_datasets import _make_stream
        class T:
            pad_id = 0; mask_id = 4; eos_id = 9
            def encode(self, text, length):
                ids = [ord(c) % 90 + 1 for c in text][:length]
                return ids + [0] * (length - len(ids))
        img = Image.fromarray(np.zeros((8, 8, 3), dtype='uint8'))
        ds = [{'image': img, 'caption': ['aa', 'bb', 'cc']}]
        first = next(_make_stream(ds, 'image', 'caption', T(), 0, 32, 8,
                                  text_selection='first', repeat=False))
        joined = next(_make_stream(ds, 'image', 'caption', T(), 0, 32, 8,
                                   text_selection='concat', caption_separator='|',
                                   repeat=False))
        self.assertEqual(len(first), 2)
        self.assertEqual(sum(x != 0 for x in first[1]), 2)
        self.assertEqual(sum(x != 0 for x in joined[1]), 8)

    def test_concat_tokenid_separator_uses_given_id_between_captions(self):
        from data_prepare.hf_datasets import encode_caption_concat, _make_stream
        from PIL import Image
        import numpy as np
        class T:
            pad_id = 0; mask_id = 4
            def encode_unpadded(self, text):
                return [ord(c) for c in text]
            def encode(self, text, length):
                ids = self.encode_unpadded(text)[:length]
                return ids + [0] * (length - len(ids))
        tok = T()
        ids = encode_caption_concat(tok, ['a', 'bb', 'ccc'], 7, 10, 0)
        self.assertEqual(ids, [97, 7, 98, 98, 7, 99, 99, 99, 0, 0])
        img = Image.fromarray(np.zeros((8, 8, 3), dtype='uint8'))
        ds = [{'image': img, 'caption': ['a', 'bb', 'ccc']}]
        item = next(_make_stream(ds, 'image', 'caption', tok, 0, 10, 8,
                                 text_selection='concat', caption_separator=7,
                                 repeat=False))
        self.assertEqual(item[1], ids)
        self.assertEqual(_make_stream(ds, 'image', 'caption', tok, 0, 10, 8,
                                      text_selection='first', repeat=False)
                         .__next__()[1], [97, 0, 0, 0, 0, 0, 0, 0, 0, 0])
        with self.assertRaises(ValueError):
            encode_caption_concat(tok, ['a'], 'bos', 10, 0)
        with self.assertRaises(ValueError):
            encode_caption_concat(tok, ['a'], True, 10, 0)

    def test_resolve_semantic_token_ids_generic(self):
        from data_prepare.hf_datasets import resolve_semantic_token_ids
        class Tok:
            class _Inner:
                all_special_ids = [0, 1, 2, 3, 4]
                bos_token_id = 2
                eos_token_id = 1
                sep_token_id = None
            tok = _Inner()
        specs = [{'caption_prefix_token_id': 2, 'caption_suffix_token_id': 1,
                  'caption_separator': 106}]
        ids = resolve_semantic_token_ids(Tok(), manifest_specs=specs,
                                         pad_id=0, mask_id=4,
                                         explicit_special_ids=(7,))
        self.assertEqual(ids, (0, 1, 2, 3, 4, 7, 106))
        # include 可把普通 special 恢复为语义内容，但 pad/mask 始终受保护。
        ids2 = resolve_semantic_token_ids(
            Tok(), manifest_specs=specs, pad_id=0, mask_id=4,
            explicit_special_ids=(7,), include_ids=(3, 4, 106))
        self.assertEqual(ids2, (0, 1, 2, 4, 7))

    def test_caption_wrap_prefix_suffix_for_first_and_concat(self):
        from data_prepare.hf_datasets import encode_caption_wrapped, _make_stream
        from PIL import Image
        import numpy as np
        class T:
            pad_id = 0; mask_id = 4
            def encode_unpadded(self, text, add_special_tokens=True):
                ids = [ord(c) for c in text]
                if add_special_tokens:
                    ids.append(9)
                return ids
            def encode(self, text, length):
                ids = self.encode_unpadded(text)[:length]
                return ids + [0] * (length - len(ids))
        tok = T()
        self.assertEqual(
            encode_caption_wrapped(tok, ['a', 'bb'], 2, 1, 'concat', 10, 0),
            [2, 97, 1, 2, 98, 98, 1, 0, 0, 0])
        self.assertEqual(
            encode_caption_wrapped(tok, ['a', 'bb'], 2, 1, 'first', 10, 0),
            [2, 97, 1, 0, 0, 0, 0, 0, 0, 0])
        img = Image.fromarray(np.zeros((8, 8, 3), dtype='uint8'))
        ds = [{'image': img, 'caption': ['a', 'bb']}]
        item = next(_make_stream(ds, 'image', 'caption', tok, 0, 10, 8,
                                 text_selection='concat', repeat=False,
                                 caption_prefix_token_id=2,
                                 caption_suffix_token_id=1))
        self.assertEqual(item[1], [2, 97, 1, 2, 98, 98, 1, 0, 0, 0])
        first = next(_make_stream(ds, 'image', 'caption', tok, 0, 10, 8,
                                  text_selection='first', repeat=False,
                                  caption_prefix_token_id=2,
                                  caption_suffix_token_id=1))
        self.assertEqual(first[1], [2, 97, 1, 0, 0, 0, 0, 0, 0, 0])


class RobotDefaultTests(unittest.TestCase):
    def test_single_sample_forward_and_accumulated_update_defaults(self):
        from model.config import DEFAULTS; self.assertEqual(DEFAULTS.batch_size, 1); self.assertEqual(DEFAULTS.grad_accum, 4)
        self.assertEqual(DEFAULTS.max_grad_norm, 1.0)
        self.assertEqual(DEFAULTS.save_dtype, "bf16")
        self.assertTrue(DEFAULTS.deterministic)

    def test_resume_data_skip_auto_and_override(self):
        from training.train import resolve_resume_data_skip
        self.assertEqual(resolve_resume_data_skip(
            None, resume=True, start_step=100, batch_size=1, grad_accum=4,
            has_manifest_train=True), 400)
        self.assertEqual(resolve_resume_data_skip(
            None, resume=True, start_step=100, batch_size=1, grad_accum=4,
            has_manifest_train=False), 0)
        self.assertEqual(resolve_resume_data_skip(
            0, resume=True, start_step=100, batch_size=1, grad_accum=4,
            has_manifest_train=True), 0)
        self.assertEqual(resolve_resume_data_skip(
            37, resume=True, start_step=100, batch_size=1, grad_accum=4,
            has_manifest_train=True), 37)


if __name__ == '__main__':
    unittest.main()
