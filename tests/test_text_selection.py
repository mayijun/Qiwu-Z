import random; import unittest; from data_prepare.hf_datasets import _select_text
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
if __name__ == '__main__':
    unittest.main()
