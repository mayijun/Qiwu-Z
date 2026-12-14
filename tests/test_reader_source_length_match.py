import unittest

import torch

from dev.probe_reader_text_source_oracle import match_source_length


class SourceLengthMatchTests(unittest.TestCase):
    def test_subset_is_ordered_unique_and_within_valid_positions(self):
        z = torch.arange(1, 257, dtype=torch.float32).reshape(1, 256, 1)
        valid = torch.ones(1, 256, dtype=torch.bool)
        valid[0, :7] = False
        for n in (1, 7, 20, 64, 300):
            out, mask = match_source_length(z, valid, n)
            self.assertEqual(out.shape[0], 1)
            self.assertEqual(out.shape[2], 1)
            if n >= 249:
                self.assertIs(mask, valid)
                self.assertEqual(int(mask.sum()), 249)
            else:
                self.assertEqual(int(mask.sum()), out.shape[1])
                self.assertEqual(out.shape[1], n)
            values = out[0, :, 0]
            self.assertTrue(bool((values[1:] > values[:-1]).all()))
            if n < 249:
                self.assertTrue(bool((values >= 8).all()))

    def test_empty_source_fails_closed(self):
        with self.assertRaises(ValueError):
            match_source_length(torch.zeros(1, 3, 4),
                                torch.zeros(1, 3, dtype=torch.bool), 2)


if __name__ == "__main__":
    unittest.main()
