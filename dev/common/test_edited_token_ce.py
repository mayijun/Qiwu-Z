"""edited_token_ce 工具级不变量测试（dev/common/edited_token_ce.py）。

只断言与具体 ckpt/run/数值无关的口径不变量：行过滤顺序、roll/pair donor
映射、编辑位置掩码、行均 CE 的加权分解恒等式、cluster 聚合结构，以及 tiny
随机模型上的 decoder 调用协议。真实 ckpt 读数由人工验收运行产出，不进测试。
"""
from __future__ import annotations

import unittest

import torch

from dev.common import edited_token_ce as etc


def _blob(n=6, length=10):
    ids = torch.zeros(n, length, dtype=torch.long)
    images, subtypes, vids, lengths = [], [], [], []
    for i in range(n):
        mem = "A" if i % 2 == 0 else "B"
        img = i // 2
        ids[i, :4] = torch.tensor([10 + i, 11, 12, 13])
        images.append(img)
        subtypes.append("s1")
        vids.append(f"s1|{mem}")
        lengths.append(4)
    return {
        "text_ids": ids,
        "image_index": torch.tensor(images, dtype=torch.long),
        "subtype": subtypes,
        "variant_id": vids,
        "category": ["c"] * n,
        "text_length": torch.tensor(lengths, dtype=torch.long),
    }


class EditedTokenCeTest(unittest.TestCase):
    def test_self_test_passes(self):
        result = etc.self_test(0)
        self.assertEqual(result["self_test"], "PASS", result)
        self.assertTrue(all(result["checks"].values()), result["checks"])
        self.assertLess(result["decomposition_max_abs_residual"], 1e-5)

    def test_roll_donor_matches_torch_roll(self):
        n = 11
        roll = etc.roll_donors(n)
        expected = torch.roll(torch.arange(n), 1).tolist()
        self.assertEqual(roll, expected)

    def test_pair_donor_is_image_scoped(self):
        # 两张图各有同名 pair 的 A/B：donor 不能跨图像配对。
        blob = _blob(n=4)
        rows = etc.filter_rows(blob, text_len=64)
        donors = etc.pair_donors(rows)
        self.assertEqual(donors[0], 1)  # img0 A -> img0 B
        self.assertEqual(donors[1], 0)
        self.assertEqual(donors[2], 3)  # img1 A -> img1 B
        self.assertEqual(donors[3], 2)

    def test_pair_donor_missing_sibling_is_none(self):
        blob = _blob(n=4)
        # 删掉最后一行（img1 B），img1 A 的同对 donor 应解析为 None。
        for k in ("text_ids",):
            blob[k] = blob[k][:3]
        blob["image_index"] = blob["image_index"][:3]
        blob["subtype"] = blob["subtype"][:3]
        blob["variant_id"] = blob["variant_id"][:3]
        blob["category"] = blob["category"][:3]
        blob["text_length"] = blob["text_length"][:3]
        rows = etc.filter_rows(blob, text_len=64)
        donors = etc.pair_donors(rows)
        self.assertIsNone(donors[2])
        self.assertEqual(donors[0], 1)

    def test_filter_truncation_and_base_images_preserve_order(self):
        blob = _blob(n=6)
        blob["text_length"][1] = 64  # 截断
        base = {0, 1}               # 图像 2 的两行被 base 过滤剔除
        rows = etc.filter_rows(blob, text_len=64, base_images=base)
        srcs = [r["src"] for r in rows]
        self.assertEqual(srcs, [0, 2, 3])
        self.assertEqual([r["fpos"] for r in rows], [0, 1, 2])
        excluded = etc.resolution_excluded(blob, rows, 64, base)
        self.assertEqual(excluded["truncated_text_length_ge_limit"], 1)
        self.assertEqual(excluded["image_without_caption0_base"], 2)

    def test_position_masks(self):
        own = torch.tensor([[1, 2, 3, 0, 0]])
        donor = torch.tensor([[1, 9, 3, 4, 0]])
        valid, edit, common = etc.position_masks(own, donor, pad_id=0)
        self.assertEqual(valid.tolist(), [[True, True, True, False, False]])
        # 位置 1 不同；位置 3 虽不同但 own 是 pad，不计编辑位
        self.assertEqual(edit.tolist(), [[False, True, False, False, False]])
        self.assertEqual(common.tolist(), [[True, False, True, False, False]])

    def test_decomposition_identity_random(self):
        torch.manual_seed(7)
        n, length = 8, 12
        own_ids = torch.randint(1, 30, (n, length))
        donor_ids = own_ids.clone()
        # 随机改若干位置（含 pad 列）
        for i in range(n):
            donor_ids[i, torch.randint(0, length, (2,))] = torch.randint(1, 30, (2,))
        own_ids[:, -2:] = 0
        donor_ids[:, -2:] = 0
        ce_o = torch.rand(n, length) * 5
        ce_d = torch.rand(n, length) * 5
        hit_o = torch.rand(n, length) > 0.5
        hit_d = torch.rand(n, length) > 0.5
        stats = etc.compute_row_stats(ce_o, hit_o, ce_d, hit_d, own_ids, donor_ids, 0)
        self.assertLess(etc.decomposition_residual(stats), 1e-4)
        # n_valid + 0 编辑之外的位置全部属于 common
        self.assertTrue(torch.equal(
            stats["n_valid"], stats["n_edit"] + stats["n_common"]))

    def test_aggregate_structure_and_bootstrap(self):
        blob = _blob(n=8)
        rows = etc.filter_rows(blob, text_len=64)
        n = len(rows)
        length = blob["text_ids"].shape[1]
        ids = torch.stack([r["ids"] for r in rows])
        ce_o = torch.rand(n, length) + 1.0
        ce_d = ce_o + 0.1  # donor 一致更差 -> delta=own-donor 恒负
        hit_o = torch.zeros(n, length, dtype=torch.bool)
        hit_d = torch.zeros(n, length, dtype=torch.bool)
        stats = etc.compute_row_stats(ce_o, hit_o, ce_d, hit_d, ids, ids, 0)
        images = torch.tensor([r["image"] for r in rows])
        uniq, cid = torch.unique(images, return_inverse=True)
        agg = etc.aggregate(rows, stats, cid, int(uniq.numel()),
                            bootstrap=64, seed=0)
        keys = {g["group"] for g in agg["by_group"]}
        self.assertIn("s1|ALL", keys)
        self.assertIn("s1|A", keys)
        self.assertIn("s1|B", keys)
        all_group = next(g for g in agg["by_group"] if g["group"] == "s1|ALL")
        self.assertEqual(all_group["n_rows"], n)
        delta_block = all_group["all_valid"]["ce_delta_own_minus_donor"]
        self.assertIsNotNone(delta_block["ci95"])
        self.assertLess(delta_block["ci95"][1], 0.0)
        self.assertEqual(
            all_group["all_valid"]["ce_worsened_gt0"]
            + all_group["all_valid"]["ce_improved_lt0"]
            + all_group["all_valid"]["ce_tie_eq0"], n)

    def test_run_cli_requires_ckpt_or_selftest(self):
        with self.assertRaises(SystemExit):
            etc.run_cli(type("A", (), {"self_test": False, "ckpt": "", "pairs_feats": []})())


if __name__ == "__main__":
    unittest.main()
