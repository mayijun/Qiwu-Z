import unittest

from dev.analyze_reader_decoder_token_use import (
    close,
    summarize,
    transition,
    verify_sequence_accounting,
)


def token_row(source_index=0, sequence_index=0, ce_own=4.0, other_delta=.1,
              logit_own=1.0, logit_delta=.2):
    return {
        "source_index": source_index,
        "sequence_index": sequence_index,
        "ce_own": ce_own,
        "target_logit_own": logit_own,
        "ce_other_minus_own": other_delta,
        "target_logit_other_minus_own": logit_delta,
        "ce_zero_minus_own": 0.0,
        "target_logit_zero_minus_own": 0.0,
        "ce_global_minus_own": 0.0,
        "target_logit_global_minus_own": 0.0,
        "ce_position_minus_own": 0.0,
        "target_logit_position_minus_own": 0.0,
    }


class ReaderDecoderTokenUseTests(unittest.TestCase):
    def test_sequence_accounting_uses_token_weighted_mean(self):
        rows = [
            token_row(ce_own=3.0, other_delta=.2, logit_delta=.4),
            token_row(ce_own=5.0, other_delta=.4, logit_delta=.8),
        ]
        seq = {
            "source_index": 0, "n_ce": 2, "own": 4.0, "other": 4.3,
            "zero": 4.0, "global": 4.0, "position": 4.0,
            "target_logit_other_minus_own": .6,
            "target_logit_zero_minus_own": 0.0,
            "target_logit_global_minus_own": 0.0,
            "target_logit_position_minus_own": 0.0,
        }
        for condition in ("zero", "global", "position"):
            seq[f"target_logit_{condition}_minus_own"] = 0.0
        verify_sequence_accounting([seq], rows)
        seq["own"] = 5.0
        with self.assertRaisesRegex(RuntimeError, "sequence CE mismatch"):
            verify_sequence_accounting([seq], rows)

    def test_sequence_accounting_rejects_missing_token(self):
        seq = {
            "source_index": 0, "n_ce": 2, "own": 4.0, "other": 4.0,
            "zero": 4.0, "global": 4.0, "position": 4.0,
        }
        with self.assertRaisesRegex(RuntimeError, "token count mismatch"):
            verify_sequence_accounting([seq], [token_row()])

    def test_summarize_distinguishes_micro_and_sequence_macro(self):
        rows = [
            token_row(sequence_index=0, other_delta=.1),
            token_row(sequence_index=0, other_delta=.3),
            token_row(sequence_index=1, other_delta=.5),
        ]
        result = summarize(
            rows, ["ce_other_minus_own"], [0, 1, 2], samples=0, seed=299)
        self.assertEqual(result["tokens"], 3)
        self.assertEqual(result["sequences"], 2)
        self.assertAlmostEqual(result["ce_other_minus_own"]["micro"], .3)
        # Sequence 0 mean .2 and sequence 1 mean .5 -> macro .35.
        self.assertAlmostEqual(
            result["ce_other_minus_own"]["sequence_macro_over_active_sequences"], .35)

    def test_single_active_sequence_has_no_bootstrap_interval(self):
        result = summarize(
            [token_row()], ["ce_other_minus_own"], [0, 1], samples=20, seed=299)
        metric = result["ce_other_minus_own"]
        self.assertEqual(result["sequences"], 1)
        self.assertIsNone(metric["bootstrap95_micro"])
        self.assertEqual(metric["bootstrap_status"], "insufficient_sequence_support")

    def test_transition_categories(self):
        self.assertEqual(transition(0, 1), "linear_wrong_mlp_correct")
        self.assertEqual(transition(1, 0), "linear_correct_mlp_wrong")
        self.assertEqual(transition(1, 1), "both_correct")
        self.assertEqual(transition(0, 0), "both_wrong")

    def test_close_tolerance(self):
        self.assertTrue(close(1.0, 1.00001))
        self.assertFalse(close(1.0, 1.001))


if __name__ == "__main__":
    unittest.main()
