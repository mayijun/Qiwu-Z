import unittest

import torch

from dev.probe_text_token_identity import prepare_targets, target_layout
from dev.probe_text_token_mlp import (
    build_targets,
    ids_tensor,
    paired_sequence_bootstrap,
    selected_flat_indices,
    split_records,
)


class _Tokenizer:
    mask_id = 4

    class _Tok:
        all_special_ids = [1, 2, 3, 4]

    tok = _Tok()


class TextTokenMLPTests(unittest.TestCase):
    def test_compact_archive_targets_match_original_layout(self):
        original_ids = torch.tensor([
            [2, 10, 11, 12, 13, 1, 0, 0],
            [2, 20, 21, 22, 23, 24, 1, 0],
        ])
        original_layout = target_layout(original_ids, _Tokenizer(), pad_id=0)
        rows = []
        for i in range(2):
            valid = original_ids[i].ne(0)
            rows.append({
                "split": "eval0",
                "source_index": i,
                "ids": original_ids[i][valid],
                "physical_position": original_layout["all_valid"]["positions"][i][valid],
                "content_position": original_layout["odd_content"]["positions"][i][valid],
                "odd_content": original_layout["odd_content"]["mask"][i][valid],
            })
        compact_ids, compact_layout = ids_tensor(rows)
        self.assertTrue(torch.equal(compact_ids[:, :7], original_ids[:, :7]))
        class_ids = torch.tensor([10, 11, 12, 13, 20, 21, 22, 23, 24])
        _, targets = build_targets(rows, {
            mode: {"class_ids_tensor": class_ids} for mode in ("all_valid", "odd_content")
        })
        for mode in ("all_valid", "odd_content"):
            old = prepare_targets(original_ids, original_layout[mode], class_ids)
            new = targets[mode]
            n = int(compact_ids.size(1))
            self.assertTrue(torch.equal(old["eligible"][:, :n], new["eligible"]), mode)
            self.assertTrue(torch.equal(old["y"][:, :n], new["y"]), mode)
            idx, seq = selected_flat_indices(rows, new)
            self.assertEqual(idx.numel(), int(new["eligible"].sum()), mode)
            self.assertEqual(seq.bincount(minlength=2).tolist(),
                             new["total_by_seq"].tolist(), mode)

    def test_eval_source_indices_become_global_without_mutating_record(self):
        rows = [{"split": "eval128", "source_index": 3}]
        changed = split_records(rows, "eval128")
        self.assertEqual(changed[0]["source_index"], 131)
        self.assertEqual(rows[0]["source_index"], 3)

    def test_paired_bootstrap_uses_whole_sequence_accuracy_delta(self):
        target = {"total_by_seq": torch.tensor([2, 4, 0, 4])}
        mlp = torch.tensor([2, 2, 0, 1])
        linear = torch.tensor([1, 2, 0, 2])
        result = paired_sequence_bootstrap(
            mlp, linear, target, [10, 11, 12, 13], samples=100, seed=293)
        # Sequences 0,1,3: delta numerator +1,0,-1 over denominator 10.
        self.assertAlmostEqual(result["observed"], 0.0)
        self.assertEqual(result["n_sequences"], 3)
        self.assertEqual(len(result["source_indices"]), 3)
        self.assertLessEqual(result["ci95"][0], result["ci95"][1])


if __name__ == "__main__":
    unittest.main()
