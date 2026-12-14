import unittest

import torch

from training.train import _cast_floating, cast_optimizer_state_for_save


class OptimizerStateDtypeRoundTripTests(unittest.TestCase):
    def test_bf16_save_then_fp32_restore_preserves_quantization_keys_and_step(self):
        optimizer_state = {
            "state": {
                7: {
                    "step": torch.tensor(400.0),
                    "state1": torch.tensor([1, 2], dtype=torch.uint8),
                    "state2": torch.tensor([3, 4], dtype=torch.uint8),
                    "absmax1": torch.tensor([1e-5], dtype=torch.float32),
                    "absmax2": torch.tensor([2e-7], dtype=torch.float32),
                    "qmap1": torch.linspace(-1, 1, 256, dtype=torch.float32),
                    "qmap2": torch.linspace(0, 1, 256, dtype=torch.float32),
                }
            },
            "param_groups": [{"name": "new", "params": [7], "lr": 2e-4}],
        }
        saved = cast_optimizer_state_for_save(optimizer_state, torch.bfloat16)
        state = saved["state"][7]
        self.assertEqual(state["step"].dtype, torch.float32)
        self.assertEqual(state["state1"].dtype, torch.uint8)
        self.assertEqual(state["absmax1"].dtype, torch.bfloat16)
        self.assertEqual(state["qmap1"].dtype, torch.bfloat16)

        restored = _cast_floating(saved, torch.float32)
        state = restored["state"][7]
        self.assertEqual(state["absmax1"].dtype, torch.float32)
        self.assertEqual(state["qmap1"].dtype, torch.float32)
        self.assertEqual(state["qmap1"].shape, (256,))
        self.assertEqual(state["state1"].tolist(), [1, 2])
        self.assertEqual(restored["param_groups"], optimizer_state["param_groups"])


if __name__ == "__main__":
    unittest.main()
