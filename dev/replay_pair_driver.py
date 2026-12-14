#!/usr/bin/env python3
"""固定配对序列的 replay 训练驱动（C292 通用 A/B 工具）。

只替换 ``training.train`` 的 batch factory，复用原训练循环的 resume、PAC、
梯度累积、EMA、queue/M̄ 提交、日志与 checkpoint 保存。采样策略：

- high: 按预先计算的 residual rank 做 rank^-alpha 加权无放回 epoch；
- random: 均匀无放回 epoch；
- uniform: 初始随机排列后确定性循环，每个 epoch 恰好一次。

候选池 pt 必须含 images/text_ids/captions；score JSON 为
``probe_pair_gradient_influence.py`` 的输出。holdout 由稳定哈希预先固定，
任何 arm 都不会采样 holdout。每个 microbatch 的全局行号写入
``fn.last_replay_indices``，便于核验实际曝光计数。
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import torch

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

import training.train as train_mod  # noqa: E402
from dev.common.eval_set import load_fixed_eval  # noqa: E402


def stable_hash(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def split_holdout(n: int, n_holdout: int, salt: str) -> tuple[list[int], list[int]]:
    order = sorted(range(n), key=lambda i: stable_hash(f"{salt}|{i}"))
    held = sorted(order[:n_holdout])
    held_set = set(held)
    pool = [i for i in range(n) if i not in held_set]
    return pool, held


def build_order(strategy: str, pool: list[int], scores: dict[int, float],
                epoch: int, seed: int, alpha: float) -> list[int]:
    if strategy.endswith("_freq"):
        rng = np.random.default_rng(int(seed) + 1009 * int(epoch))
        if strategy == "random_freq":
            weights = np.ones(len(pool), dtype=np.float64)
        else:
            ranked = sorted(pool, key=lambda i: scores[i], reverse=True)
            rank_pos = {row: pos for pos, row in enumerate(ranked)}
            weights = np.array([
                (rank_pos[row] + 1) ** (-float(alpha)) for row in pool],
                dtype=np.float64)
        # 返回一个 epoch 长度的独立有放回抽样；调用方在 epoch 边界重建。
        return [int(i) for i in rng.choice(
            len(pool), size=len(pool), replace=True, p=weights / weights.sum())]
    if strategy == "uniform":
        # 所有 epoch 都由同一 seed 生成同一排列并循环，保证每 epoch 恰好一次。
        rng = np.random.default_rng(int(seed))
        return list(rng.permutation(len(pool)))
    rng = np.random.default_rng(int(seed) + 1009 * int(epoch))
    if strategy == "random":
        return list(rng.permutation(len(pool)))
    if strategy == "high":
        ranked = sorted(pool, key=lambda i: scores[i], reverse=True)
        rank_pos = {row: pos for pos, row in enumerate(ranked)}
        weights = np.array([(rank_pos[row] + 1) ** (-float(alpha)) for row in pool],
                           dtype=np.float64)
        # 加权无放回：Gumbel-top-k，每个 epoch 内不重复。
        keys = rng.gumbel(size=len(pool)) + np.log(weights + 1e-300)
        order = np.argsort(-keys, kind="stable")
        return [int(i) for i in order]
    raise ValueError(strategy)


class ReplayBatchFactory:
    def __init__(self, images, text_ids, pool, scores, strategy, seed,
                 alpha, batch_size, device, exposure_log):
        self.images = images
        self.text_ids = text_ids
        self.pool = list(pool)
        self.scores = scores
        self.strategy = strategy
        self.seed = seed
        self.alpha = alpha
        self.batch_size = batch_size
        self.device = device
        self.exposure_log = exposure_log
        self.epoch = 0
        self.pos = 0
        self.order = build_order(strategy, pool, scores, 0, seed, alpha)
        self.last_replay_indices = []
        self.exposures = []

    def _next_row(self):
        if self.pos >= len(self.order):
            self.epoch += 1
            self.pos = 0
            if self.strategy != "uniform":
                # uniform 始终复用 epoch 0；其余策略每 epoch 重建。
                self.order = build_order(
                    self.strategy, self.pool, self.scores,
                    self.epoch, self.seed, self.alpha)
        local = self.order[self.pos]
        self.pos += 1
        return self.pool[local]

    def __call__(self):
        rows = []
        for _ in range(self.batch_size):
            row = self._next_row()
            rows.append(row)
            self.exposures.append(row)
        self.last_replay_indices = rows
        self.exposure_log.write(json.dumps({
            "micro_step": len(self.exposures) // self.batch_size,
            "rows": rows,
        }) + "\n")
        self.exposure_log.flush()
        images = self.images[rows].float().div(255.0).to(self.device)
        ids = self.text_ids[rows].long().to(self.device)
        return images, ids


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("arm", choices=(
        "high", "random", "uniform", "high_freq", "random_freq"))
    p.add_argument("--pool-pt", required=True)
    p.add_argument("--score-json", required=True)
    p.add_argument("--holdout-json", required=True)
    p.add_argument("--exposure-log", required=True)
    p.add_argument("--arm-seed", type=int, default=292)
    p.add_argument("--alpha", type=float, default=0.5)
    p.add_argument("--replay-batch-size", type=int, default=1)
    p.add_argument("--replay-device", default="cuda")
    args, remaining = p.parse_known_args(argv)

    images, text_ids, captions, meta = load_fixed_eval(args.pool_pt)
    score_blob = json.loads(Path(args.score_json).read_text())
    scores = {int(r["index"]): float(r["residual_norm"])
              for r in score_blob["records"]}
    holdout = json.loads(Path(args.holdout_json).read_text())
    pool = [int(i) for i in holdout["replay_pool"]]
    if set(pool) & set(holdout["heldout_old"]):
        raise SystemExit("holdout leakage")
    missing = [i for i in pool if i not in scores]
    if missing:
        raise SystemExit(f"missing scores for {len(missing)} pool rows")
    log_path = Path(args.exposure_log)
    log_path.parent.mkdir(parents=True, exist_ok=True)
    log_file = log_path.open("w", encoding="utf-8")
    factory = ReplayBatchFactory(
        images, text_ids, pool, scores, args.arm, args.arm_seed,
        args.alpha, args.replay_batch_size, torch.device(args.replay_device), log_file)

    original = train_mod.real_batch_fn

    def patched(gen, batch_size, device, **kwargs):
        # 训练入口传入的是 manifest gen；完全忽略，使用固定候选池。
        return factory

    train_mod.real_batch_fn = patched
    print(f"[C292] arm={args.arm} pool={len(pool)} holdout={len(holdout['heldout_old'])} "
          f"seed={args.arm_seed} alpha={args.alpha}", flush=True)
    old_argv = sys.argv
    sys.argv = [old_argv[0]] + remaining
    try:
        return train_mod.main()
    finally:
        sys.argv = old_argv
        train_mod.real_batch_fn = original
        log_file.close()


if __name__ == "__main__":
    raise SystemExit(main())
