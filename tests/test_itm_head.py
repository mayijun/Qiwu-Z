"""DEV §2.2.140.1：Z-only 图文匹配判别头（ITM）的代数与接线回归。

被测能力：`model/itm_head.py` 的逐对 BCE 判别头（能力名“Z-only 判别头”，路由
§2.2.140.1）。测试只断言不变量——常数解下界、位置随机化、连接零旁路、detach
边界、池不入 checkpoint、B=1 累积语义——不断言任何训练曲线或语义现象。
"""

import math
import unittest

import torch
import torch.nn as nn
import torch.nn.functional as F

from model.itm_head import ITMHead, balanced_bce_floor


class _ToyReader(nn.Module):
    """最小 cross-attention 替身：输出 = 线性(query) + 源均值（逐行）。"""

    def __init__(self, dim):
        super().__init__()
        self.proj = nn.Linear(dim, dim)

    def forward(self, q, source, q_valid=None, source_valid=None):
        ctx = source.mean(dim=1, keepdim=True)
        return self.proj(q) + ctx


def _rows(n, dim=8, seq=4, seed=0):
    g = torch.Generator().manual_seed(seed)
    img = torch.randn(n, seq, dim, generator=g)
    txt = torch.randn(n, seq, dim, generator=g)
    return img, torch.ones(n, seq, dtype=torch.bool), txt, torch.ones(n, seq, dtype=torch.bool)


class ITMFloorTests(unittest.TestCase):
    """D1：常数解下界与 Lean `crossEntropy_ge_self` 同口径。"""

    def test_floor_formula(self):
        self.assertAlmostEqual(balanced_bce_floor(2), math.log(2.0), places=12)
        self.assertAlmostEqual(
            balanced_bce_floor(4), math.log(4.0) - 0.75 * math.log(3.0), places=12)
        self.assertEqual(balanced_bce_floor(1), 0.0)

    def test_constant_logit_at_optimum_attains_floor(self):
        for k in (2, 3, 4, 8):
            logits = torch.full((k,), math.log(1.0 / (k - 1)))
            labels = torch.zeros(k)
            labels[0] = 1.0
            loss = float(F.binary_cross_entropy_with_logits(logits, labels))
            self.assertAlmostEqual(loss, balanced_bce_floor(k), places=6)

    def test_zero_logit_is_ln2_for_every_k(self):
        for k in (2, 5, 9):
            logits = torch.zeros(k)
            labels = torch.zeros(k)
            labels[0] = 1.0
            loss = float(F.binary_cross_entropy_with_logits(logits, labels))
            self.assertAlmostEqual(loss, math.log(2.0), places=6)

    def test_raising_positive_logit_strictly_lowers_loss(self):
        k = 4
        labels = torch.zeros(k)
        labels[0] = 1.0
        base = torch.zeros(k)
        prev = float(F.binary_cross_entropy_with_logits(base, labels))
        for step in (0.5, 1.0, 2.0, 4.0):
            cur = base.clone()
            cur[0] = step
            loss = float(F.binary_cross_entropy_with_logits(cur, labels))
            self.assertLess(loss, prev)
            prev = loss


class ITMHeadTests(unittest.TestCase):
    def _head(self, **kw):
        args = dict(dim=8, temperature=1.0, pool_rows=8, max_age_microbatches=8)
        args.update(kw)
        return ITMHead(**args), _ToyReader(8)

    def test_no_candidate_bypass_is_connected_zero(self):
        head, reader = self._head()
        img, iv, txt, tv = _rows(1)
        img.requires_grad_(True)
        txt.requires_grad_(True)
        loss, info = head.forward(reader, img, iv, txt, tv)
        self.assertFalse(info["valid"])
        self.assertEqual(float(loss), 0.0)
        loss.backward()
        # 连接零：输入梯度存在（全零），不是 None，也不是断开图
        self.assertIsNotNone(img.grad)
        self.assertEqual(float(img.grad.abs().sum()), 0.0)

    def test_forward_then_observe_grows_candidates(self):
        head, reader = self._head()
        ks = []
        for step in range(4):
            img, iv, txt, tv = _rows(1, seed=step)
            _, info = head.forward(reader, img, iv, txt, tv)
            ks.append(info["k"])
            head.observe(img, iv, txt, tv)
        self.assertEqual(ks, [1, 2, 3, 4])

    def test_observe_before_forward_would_self_negative(self):
        head, reader = self._head()
        img, iv, txt, tv = _rows(1, seed=1)
        head.observe(img, iv, txt, tv)
        _, info = head.forward(reader, img, iv, txt, tv)
        # 池里已有当前行 ⇒ 候选数与池行数相加，正例与负例同源
        self.assertEqual(info["k"], 2)
        self.assertEqual(info["pool"], 1)

    def test_position_is_randomised(self):
        head, reader = self._head()
        seen = set()
        for step in range(12):
            img, iv, txt, tv = _rows(1, seed=100 + step)
            _, info = head.forward(reader, img, iv, txt, tv)
            head.observe(img, iv, txt, tv)
            if info["pos_frac"] is not None:
                seen.add(round(info["pos_frac"], 6))
        # 正例位置必须覆盖多个取值，否则存在位置泄漏
        self.assertGreater(len(seen), 3)

    def test_detach_blocks_feature_grad_but_keeps_head_and_reader(self):
        head, reader = self._head()
        img, iv, txt, tv = _rows(2, seed=2)
        head.observe(*_rows(2, seed=7))
        head.forward(reader, img.detach(), iv, txt.detach(), tv)[0].backward()
        self.assertIsNone(img.grad)
        self.assertIsNone(txt.grad)
        self.assertIsNotNone(head.score.weight.grad)
        self.assertIsNotNone(reader.proj.weight.grad)

    def test_pool_is_runtime_state_not_checkpoint(self):
        head, _ = self._head()
        self.assertFalse(any("pool" in k for k in head.state_dict()))
        head.observe(*_rows(2, seed=3))
        self.assertEqual(head.pool_size, 2)
        clone = self._head()[0]
        clone.load_state_dict(head.state_dict())
        self.assertEqual(clone.pool_size, 0)

    def test_max_age_drops_stale_rows(self):
        head, reader = self._head(max_age_microbatches=1)
        head.observe(*_rows(1, seed=4))
        img, iv, txt, tv = _rows(1, seed=5)
        _, info = head.forward(reader, img, iv, txt, tv)  # tick 前进 1 次，旧行 age 超限
        self.assertEqual(info["k"], 1)
        self.assertFalse(info["valid"])

    def test_pool_rows_zero_keeps_batch_negatives(self):
        head, reader = self._head(pool_rows=0)
        img, iv, txt, tv = _rows(3, seed=6)
        _, info = head.forward(reader, img, iv, txt, tv)
        self.assertTrue(info["valid"])
        self.assertEqual(info["k"], 3)
        self.assertEqual(info["pool"], 0)

    def test_invalid_rows_are_skipped(self):
        head, reader = self._head()
        img, iv, txt, tv = _rows(2, seed=8)
        iv[0] = False
        _, info = head.forward(reader, img, iv, txt, tv)
        self.assertTrue(info["valid"])
        self.assertEqual(info["rows"], 1)

    def test_loss_decreases_on_separable_data(self):
        torch.manual_seed(0)
        head, reader = self._head(pool_rows=0)
        opt = torch.optim.Adam(list(head.parameters()) + list(reader.parameters()), lr=1e-2)
        first = None
        for _ in range(40):
            img, iv, txt, tv = _rows(4, seed=11)
            loss, info = head.forward(reader, img, iv, txt, tv)
            opt.zero_grad()
            loss.backward()
            opt.step()
            if first is None:
                first = float(loss)
        # 只断言「能优化」，不断言收敛到某个具体值
        self.assertLess(float(loss), first)
        self.assertIsNotNone(info["floor"])


class ITMConfigTests(unittest.TestCase):
    def test_default_off(self):
        from model.config import build_config
        cfg = build_config("tiny")
        self.assertEqual(float(cfg.itm_weight), 0.0)
        self.assertTrue(bool(cfg.itm_detach_features))

    def test_rejects_zero_pool_and_zero_age(self):
        from model.config import build_config
        with self.assertRaises(ValueError):
            build_config("tiny", itm_weight=0.1, itm_pool_rows=0,
                         itm_max_age_microbatches=0)

    def test_rejects_bad_temperature(self):
        from model.config import build_config
        with self.assertRaises(ValueError):
            build_config("tiny", itm_weight=0.1, itm_temperature=0.0)

    def test_model_creates_head_when_enabled(self):
        from model.config import build_config
        from model.jepa import MultimodalJEPA
        cfg = build_config("tiny", itm_weight=0.1, itm_pool_rows=4,
                           itm_max_age_microbatches=4)
        model = MultimodalJEPA(cfg, vocab_size=32)
        self.assertIsNotNone(model.itm_head)
        self.assertEqual(model.itm_head.pool_size, 0)
        # 关闭时不创建，旧路径逐位不变
        cfg_off = build_config("tiny")
        self.assertIsNone(MultimodalJEPA(cfg_off, vocab_size=32).itm_head)


if __name__ == "__main__":
    unittest.main()
