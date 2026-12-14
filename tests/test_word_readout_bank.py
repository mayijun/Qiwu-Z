"""DEV §2.2.101：配对记忆读出头（FIFO bank + 岭回归）的单元测试。"""

import unittest

import torch

from model.word_readout_bank import WordReadoutBank


def _separable(rows_per_class=8, classes=6, dim=16, seed=0):
    g = torch.Generator().manual_seed(seed)
    centers = torch.randn(classes, dim, generator=g) * 3.0
    z = torch.cat([centers[c] + 0.1 * torch.randn(rows_per_class, dim, generator=g)
                   for c in range(classes)], dim=0)
    y = torch.arange(classes).repeat_interleave(rows_per_class)
    return z, y


class WordReadoutBankTests(unittest.TestCase):
    def test_fit_learns_separable_bank(self):
        z, y = _separable()
        bank = WordReadoutBank(z.size(1), 6, capacity=128)
        self.assertEqual(bank.add(z, y), z.size(0))
        info = bank.fit()
        self.assertTrue(bank.ready)
        self.assertIn(info["lambda"], bank.ridge_lambdas)
        self.assertEqual(info["rows"], z.size(0))
        self.assertEqual(info["classes"], 6)
        pred = bank.logits(z).argmax(dim=1)
        self.assertEqual(float((pred == y).float().mean()), 1.0)

    def test_fifo_overwrite_is_chronological(self):
        bank = WordReadoutBank(4, 3, capacity=4)
        rows = torch.arange(6, dtype=torch.float32).unsqueeze(1).repeat(1, 4)
        bank.add(rows, torch.tensor([0, 1, 2, 0, 1, 2]))
        self.assertEqual(int(bank.size), 4)
        feat, label = bank._chronological()
        self.assertTrue(torch.equal(label, torch.tensor([2, 0, 1, 2])))
        self.assertAlmostEqual(float(feat[0, 0]), 2.0)
        self.assertAlmostEqual(float(feat[-1, 0]), 5.0)

    def test_no_gradient_path_to_features(self):
        z, y = _separable()
        bank = WordReadoutBank(z.size(1), 6, capacity=64)
        bank.add(z, y)
        bank.fit()
        probe = z[:3].clone().requires_grad_(True)
        logits = bank.logits(probe)
        self.assertFalse(logits.requires_grad)
        self.assertIsNone(logits.grad_fn)
        self.assertIsNone(probe.grad)

    def test_state_dict_roundtrip(self):
        z, y = _separable()
        bank = WordReadoutBank(z.size(1), 6, capacity=64)
        bank.add(z, y)
        bank.fit()
        blob = {k: v.clone() for k, v in bank.state_dict().items()}
        other = WordReadoutBank(z.size(1), 6, capacity=64)
        other.load_state_dict(blob)
        self.assertTrue(bool(other.ready))
        self.assertTrue(torch.allclose(bank.logits(z), other.logits(z)))
        self.assertEqual(int(other.fit_count), int(bank.fit_count))

    def test_bank_smaller_than_classes_still_fits_finite(self):
        z, _ = _separable(rows_per_class=1, classes=3, dim=8)
        bank = WordReadoutBank(8, 5, capacity=8)
        bank.add(z, torch.tensor([0, 1, 2]))
        info = bank.fit()
        self.assertEqual(info["rows"], 3)
        self.assertTrue(torch.isfinite(bank.logits(z)).all())
        self.assertLessEqual(int(bank.logits(z).argmax(dim=1).unique().numel()), 3)

    def test_rejects_bad_inputs(self):
        with self.assertRaises(ValueError):
            WordReadoutBank(0, 4)
        with self.assertRaises(ValueError):
            WordReadoutBank(4, 0)
        with self.assertRaises(ValueError):
            WordReadoutBank(4, 2, capacity=0)
        with self.assertRaises(ValueError):
            WordReadoutBank(4, 2, ridge_lambdas=())
        bank = WordReadoutBank(4, 2, capacity=4)
        with self.assertRaises(ValueError):
            bank.add(torch.randn(3, 5), torch.zeros(3, dtype=torch.long))
        with self.assertRaises(ValueError):
            bank.add(torch.randn(3, 4), torch.zeros(2, dtype=torch.long))
        with self.assertRaises(ValueError):
            bank.add(torch.randn(3, 4), torch.tensor([0, 1, 2]))
        with self.assertRaises(ValueError):
            bank.fit()  # 空 bank
        with self.assertRaises(RuntimeError):
            bank.logits(torch.randn(1, 4))  # 未拟合


if __name__ == "__main__":
    unittest.main()
