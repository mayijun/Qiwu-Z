"""C292 replay 采样/holdout 单元测试（无 GPU、无模型）。"""
from collections import Counter

from dev.replay_pair_driver import build_order, split_holdout, stable_hash


def test_holdout_is_stable_and_disjoint():
    pool1, held1 = split_holdout(192, 32, "c292-holdout")
    pool2, held2 = split_holdout(192, 32, "c292-holdout")
    assert held1 == held2
    assert len(pool1) == 160 and len(held1) == 32
    assert not (set(pool1) & set(held1))
    assert stable_hash("x") == stable_hash("x")


def test_uniform_epoch_is_a_full_permutation_and_repeats_same_order():
    pool = list(range(160))
    first = build_order("uniform", pool, {}, 0, 292, 0.5)
    second = build_order("uniform", pool, {}, 1, 292, 0.5)
    assert sorted(first) == pool
    assert second == first


def test_random_and_high_are_without_replacement_per_epoch():
    pool = list(range(160))
    scores = {i: float(i) for i in pool}
    for strategy in ("random", "high"):
        for epoch in range(3):
            order = build_order(strategy, pool, scores, epoch, 292, 0.5)
            assert len(order) == len(pool)
            assert sorted(order) == list(range(len(pool)))


def test_frequency_arms_allow_duplicates_and_high_concentrates():
    pool = list(range(160))
    scores = {i: 160 - i for i in pool}
    high = build_order("high_freq", pool, scores, 0, 292, 0.5)
    rand = build_order("random_freq", pool, scores, 0, 292, 0.5)
    assert len(high) == len(rand) == 160
    assert len(set(high)) < 160  # 有放回：允许高频重复。
    assert len(set(rand)) < 160
    # 多个 epoch 聚合后，最高排名组比最低排名组获得更多曝光。
    counts = Counter()
    for epoch in range(20):
        counts.update(build_order("high_freq", pool, scores, epoch, 292, 0.5))
    assert sum(counts[i] for i in range(8)) > sum(counts[i] for i in range(152, 160))


def test_high_residual_rank_biases_top_without_greedy_collapse():
    pool = list(range(160))
    scores = {i: 160 - i for i in pool}
    counts = Counter()
    for epoch in range(40):
        order = build_order("high", pool, scores, epoch, 292, 0.5)
        counts.update(order[:16])
    # 高分位整体更常进入前 16，但每个 epoch 仍是全排列。
    assert sum(counts[i] for i in range(16)) > sum(counts[i] for i in range(144, 160))
    assert len(counts) > 80  # 非贪心：大量不同行有机会进入前 16。
