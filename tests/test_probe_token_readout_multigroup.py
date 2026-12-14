"""C336 multi-group token readout: pure split/balance tests (no model/data)."""
import unittest

from dev.probe_token_readout_multigroup import balanced_union


def _rows(classes, per_class):
    return [{"gold_index": c, "row": c * 1000 + k}
            for c in range(classes) for k in range(per_class)]


class BalancedUnionTest(unittest.TestCase):
    def test_caps_every_group_to_the_min_per_class(self):
        groups = [
            {"name": "a", "train": _rows(4, 10), "val": _rows(4, 2)},
            {"name": "b", "train": _rows(3, 6), "val": _rows(3, 2)},
        ]
        out, cap = balanced_union(groups, 0, seed=0)
        self.assertEqual(cap, 6)
        for g in out:
            counts = {}
            for r in g["train"]:
                counts[r["gold_index"]] = counts.get(r["gold_index"], 0) + 1
            self.assertEqual(set(counts.values()), {6})
            self.assertEqual(len(g["val"]), len(
                [r for src, gsrc in zip(groups, out) if src["name"] == g["name"]
                 for r in src["val"]]))

    def test_explicit_cap_cannot_exceed_group_min(self):
        groups = [
            {"name": "a", "train": _rows(2, 5), "val": []},
            {"name": "b", "train": _rows(2, 9), "val": []},
        ]
        out, cap = balanced_union(groups, 20, seed=0)
        self.assertEqual(cap, 5)
        for g in out:
            counts = {}
            for r in g["train"]:
                counts[r["gold_index"]] = counts.get(r["gold_index"], 0) + 1
            self.assertEqual(set(counts.values()), {5})


if __name__ == "__main__":
    unittest.main()
