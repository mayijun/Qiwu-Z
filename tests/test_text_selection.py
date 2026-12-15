import random; import unittest; from PIL import Image; from data_prepare.hf_datasets import _select_text, _make_stream, mixture_iterator
class TextSelectionTests(unittest.TestCase):
    def test_default_first_and_invalid_mode(self):
        captions = ['first', 'second', 'third']; self.assertEqual(_select_text(captions), 'first'); self.assertEqual(_select_text(captions, 'first'), 'first')
        self.assertEqual(_select_text('single'), 'single')
        with self.assertRaises(ValueError):
            _select_text(captions, 'random')
        with self.assertRaises(ValueError):
            _select_text(captions, 'all')
    def test_random_uses_only_available_captions_and_local_rng(self):
        captions = ['first', 'second', 'third']; rng = random.Random(104); chosen = [_select_text(captions, 'random', rng) for _ in range(30)]
        self.assertTrue(set(chosen) <= set(captions)); self.assertEqual(set(chosen), set(captions))
        self.assertEqual(_select_text(['', None, 'only'], 'random', rng), 'only'); self.assertEqual(_select_text([], 'random', rng), '')
    def test_ocr_tokens_preserve_order_and_apply_explicit_limits(self):
        self.assertEqual(_select_text(['NOKIA', '', ' EC-AGG '], text_mode='ocr_tokens'), 'NOKIA EC-AGG')
        self.assertEqual(_select_text(['a', 'b', 'c'], text_mode='ocr_tokens', ocr_max_tokens=2), 'a b')
        self.assertEqual(_select_text(['a', 'b'], text_mode='ocr_tokens', ocr_separator=' | '), 'a | b')
        self.assertEqual(_select_text([None, '  '], text_mode='ocr_tokens'), '')
        for bad in ('not-a-list', None):
            with self.assertRaises(ValueError):
                _select_text(bad, text_mode='ocr_tokens')
        with self.assertRaises(ValueError):
            _select_text(['a'], text_mode='ocr_tokens', ocr_max_tokens=-1)
        with self.assertRaises(ValueError):
            _select_text(['a'], text_mode='unknown')
    @unittest.skipUnless('ocr_dedup' in _select_text.__code__.co_varnames,
                         'ocr_dedup not present in this minimal snapshot')
    def test_ocr_dedup_uses_canonical_keys_and_keeps_first_spelling(self):
        tokens = ['NOKIA', 'nokia!', 'Nokia', '', 'EC-AGG', 'EC AGG', 'ec-agg']
        self.assertEqual(
            _select_text(tokens, text_mode='ocr_tokens', ocr_dedup=True),
            'NOKIA EC-AGG')
        self.assertEqual(
            _select_text(tokens, text_mode='ocr_tokens', ocr_dedup=False),
            'NOKIA nokia! Nokia EC-AGG EC AGG ec-agg')
        self.assertEqual(
            _select_text(['a', 'a', 'b', 'b', 'c'], text_mode='ocr_tokens',
                         ocr_dedup=True, ocr_max_tokens=2),
            'a b')
    @unittest.skipUnless('ocr_lowercase' in _select_text.__code__.co_varnames,
                         'ocr_lowercase not present in this minimal snapshot')
    def test_ocr_lowercase_preserves_punctuation_and_original_order(self):
        tokens = ['NOKIA', 'iPhone CxCE-0', "DON'T", 'NOKIA']
        self.assertEqual(
            _select_text(tokens, text_mode='ocr_tokens', ocr_lowercase=True),
            "nokia iphone cxce-0 don't nokia")
        if 'ocr_dedup' in _select_text.__code__.co_varnames:
            self.assertEqual(
                _select_text(tokens, text_mode='ocr_tokens',
                             ocr_lowercase=True, ocr_dedup=True),
                "nokia iphone cxce-0 don't")
        self.assertEqual(
            _select_text(tokens, text_mode='ocr_tokens', ocr_lowercase=False),
            "NOKIA iPhone CxCE-0 DON'T NOKIA")
    @unittest.skipUnless('ocr_lowercase' in _make_stream.__code__.co_varnames,
                         'ocr_lowercase stream wiring not present in this snapshot')
    def test_manifest_wires_ocr_lowercase_into_stream_ids(self):
        class Tok:
            pad_id = 0
            mask_id = 1
            def encode(self, text, length):
                return [ord(c) % 17 + 2 for c in text[:length]] + [0] * max(0, length - len(text))

        rows = [{'image': Image.new('RGB', (8, 8), 'white'), 'ocr': ['NOKIA']}]
        class FakeIterator:
            def __iter__(self):
                return iter(rows)
        import data_prepare.hf_datasets as hf
        old = hf._load_spec_dataset
        hf._load_spec_dataset = lambda spec, seed, buffer, **kwargs: FakeIterator()
        try:
            spec = {'name': 'fake', 'image_key': 'image', 'text_key': 'ocr',
                    'text_mode': 'ocr_tokens', 'ocr_lowercase': True, 'weight': 1.0}
            item = next(mixture_iterator([spec], Tok(), 0, 32, 8, seed=7,
                                         shuffle_buffer=0, augment=False))
        finally:
            hf._load_spec_dataset = old
        expected = Tok().encode('nokia', 32)
        self.assertEqual(item[1], expected)
    @unittest.skipUnless('ocr_dedup' in _make_stream.__code__.co_varnames,
                         'ocr_dedup stream wiring not present in this snapshot')
    def test_stream_and_manifest_wire_ocr_dedup_into_token_ids(self):
        class Tok:
            pad_id = 0
            mask_id = 1
            def encode(self, text, length):
                ids = [ord(c) % 17 + 2 for c in text[:length]]
                return ids + [0] * (length - len(ids))
            def decode(self, ids):
                return ''.join(chr(i) for i in ids if i)

        rows = [{'image': Image.new('RGB', (8, 8), 'white'),
                 'ocr': ['NOKIA', 'nokia!', 'EC-AGG']}]
        raw = next(_make_stream(rows, 'image', 'ocr', Tok(), 0, 32, 8,
                                augment=False, text_mode='ocr_tokens', seed=7))
        dedup = next(_make_stream(rows, 'image', 'ocr', Tok(), 0, 32, 8,
                                  augment=False, text_mode='ocr_tokens',
                                  ocr_dedup=True, seed=7))
        self.assertNotEqual(raw[1], dedup[1])
        self.assertEqual(sum(i != 0 for i in raw[1]), len('NOKIA nokia! EC-AGG'))
        self.assertEqual(sum(i != 0 for i in dedup[1]), len('NOKIA EC-AGG'))
        self.assertTrue(all(a == b for a, b in zip(raw[0].flatten(), dedup[0].flatten())))

        class FakeIterator:
            def __iter__(self):
                return iter(rows)

        import data_prepare.hf_datasets as hf
        old = hf._load_spec_dataset
        hf._load_spec_dataset = lambda spec, seed, buffer, **kwargs: FakeIterator()
        try:
            spec = {'name': 'fake', 'image_key': 'image', 'text_key': 'ocr',
                    'text_mode': 'ocr_tokens', 'ocr_dedup': True, 'weight': 1.0}
            item = next(mixture_iterator([spec], Tok(), 0, 32, 8, seed=7,
                                         shuffle_buffer=0, augment=False))
        finally:
            hf._load_spec_dataset = old
        self.assertEqual(sum(i != 0 for i in item[1]), len('NOKIA EC-AGG'))
if __name__ == '__main__':
    unittest.main()
