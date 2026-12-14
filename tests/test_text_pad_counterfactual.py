import unittest

import torch

from dev.probe_text_pad_counterfactual import make_native_inputs


class TextPadCounterfactualTests(unittest.TestCase):
    def setUp(self):
        self.ids = torch.tensor([[10, 11, 12, 0, 0, 0]])
        self.valid = self.ids != 0

    def test_valid_condition_preserves_ids_and_masks_pads(self):
        ids, mask, pos, valid = make_native_inputs(
            self.ids, self.valid, 0, 4, "valid")
        self.assertIs(ids, self.ids)
        self.assertEqual(mask.tolist(), [[1, 1, 1, 0, 0, 0]])
        self.assertEqual(pos[0].tolist(), [0, 1, 2, 3, 4, 5])
        self.assertTrue(torch.equal(valid, self.valid))

    def test_nomask_pad_position_zero_only_changes_pad_positions(self):
        ids, mask, pos, valid = make_native_inputs(
            self.ids, self.valid, 0, 4, "nomask_padpos0")
        self.assertIsNone(mask)
        self.assertEqual(pos[0].tolist(), [0, 1, 2, 0, 0, 0])
        self.assertTrue(torch.equal(ids, self.ids))
        self.assertTrue(torch.equal(valid, self.valid))

    def test_last_valid_position_uses_last_content_slot_for_right_padding(self):
        ids, mask, pos, valid = make_native_inputs(
            self.ids, self.valid, 0, 4, "nomask_padpos_lastvalid")
        self.assertEqual(pos[0].tolist(), [0, 1, 2, 2, 2, 2])
        self.assertIsNone(mask)
        self.assertTrue(torch.equal(valid, self.valid))

    def test_pad_mask_id_does_not_change_valid_ids_or_downstream_mask(self):
        ids, mask, pos, valid = make_native_inputs(
            self.ids, self.valid, 0, 4, "nomask_padmaskid")
        self.assertEqual(ids.tolist(), [[10, 11, 12, 4, 4, 4]])
        self.assertTrue(torch.equal(ids[self.valid], self.ids[self.valid]))
        self.assertIsNone(mask)
        self.assertEqual(pos[0].tolist(), [0, 1, 2, 3, 4, 5])
        self.assertTrue(torch.equal(valid, self.valid))

    def test_unknown_condition_fails(self):
        with self.assertRaises(ValueError):
            make_native_inputs(self.ids, self.valid, 0, 4, "random_pads")


if __name__ == "__main__":
    unittest.main()
