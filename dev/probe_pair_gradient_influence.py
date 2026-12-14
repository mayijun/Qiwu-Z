#!/usr/bin/env python3
"""C278 只读配对梯度影响诊断：去共模后给固定图文配对排序。

对每个 B=1 配对计算训练总损失对共享主干参数的梯度 ``g_i``，用其余样本
的留一均值梯度 ``gbar_{-i}`` 去掉一阶共模，得到样本特异残差

    r_i = g_i - <g_i, gbar_{-i}> / ||gbar_{-i}||^2 * gbar_{-i}

并按 ``||r_i||`` 排序。同时记录原始梯度范数、与均值的余弦、own/donor
cross-pred 差、caption 长度和分项损失，用于判断高影响配对更像“可纠正的
错题”还是标签/长度/共模噪声。

默认对完整训练损失求梯度；``--loss-scope alignment`` 只对
jepa/cross_pred/frozen_bank/native_pool 求梯度，是排除重建主导的事后补充口径。

只读边界：
- 不训练、不调用 optimizer.step()、不写 checkpoint / 优化器 / M̄；
- 每个样本前后恢复 pending、queue 与 M̄ 条目，避免跨样本污染；
- 只覆盖指定 checkpoint、固定 eval 行、一个固定 mask seed 和共享主干参数；
- 只去掉一阶（留一均值）共模，不去 top-k 主成分；
- donor 是固定 eval 的相邻行，不是人工审核的硬负例；
- 不证明语义对齐、检索收益或任何训练结果。
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from dev.common.ckpt import build_model, load_blob  # noqa: E402
from dev.common.eval_set import load_fixed_eval  # noqa: E402
from training.losses import forward_losses  # noqa: E402
from training.update_scope import resolve_update_scope  # noqa: E402


COMPONENTS = (
    "jepa", "recon_img", "recon_txt", "cross_img", "cross_txt",
    "cross_pred", "cross_pred_img", "cross_pred_txt",
    "frozen_bank", "native_pool", "native_pool_residual",
)
ALIGNMENT_KEYS = (
    "jepa", "cross_pred", "frozen_bank", "native_pool", "native_pool_residual",
)
SUMMARY_FIELDS = (
    "raw_norm", "residual_norm", "residual_ratio", "cos_loo",
    "abs_cos_loo", "own_cross_pred", "donor_cross_pred",
    "own_minus_donor_cross_pred",
    "own_minus_donor_cross_pred_img", "own_minus_donor_cross_pred_txt",
    "text_tokens", "total", "jepa", "cross_pred", "frozen_bank", "native_pool",
)


class ReadOnlyMemory:
    """包装 M̄：保留 observe 的返回值，但不提交 window / pending EMA。"""

    def __init__(self, memory):
        self.memory = memory

    def __getattr__(self, name):
        return getattr(self.memory, name)

    def observe(self, *args, **kwargs):
        old_commit = self.memory._commit_window
        old_ema = self.memory._accumulate_pending_ema

        def no_commit(*_args, **_kwargs):
            return None

        self.memory._commit_window = no_commit
        self.memory._accumulate_pending_ema = no_commit
        try:
            return self.memory.observe(*args, **kwargs)
        finally:
            self.memory._commit_window = old_commit
            self.memory._accumulate_pending_ema = old_ema


def clone_value(value):
    if torch.is_tensor(value):
        return value.detach().clone()
    if isinstance(value, list):
        return [clone_value(v) for v in value]
    if isinstance(value, tuple):
        return tuple(clone_value(v) for v in value)
    if isinstance(value, dict):
        return {k: clone_value(v) for k, v in value.items()}
    return value


class ReadOnlyState:
    """保存并在每个样本后恢复 pending、queue 与 M̄ 条目。"""

    def __init__(self, model):
        self.model = model
        self.pending = {}
        self.queues = {}
        self.memory = getattr(model, "memory_bank", None)
        self.memory_entries = None
        if self.memory is not None:
            self.memory_entries = set(getattr(self.memory, "_entries", {}).keys())

    def capture(self):
        self.pending = {}
        for name, value in vars(self.model).items():
            if name.endswith("_pending") or name.endswith("_rows") \
                    or name in ("_pos_diag_i", "_pos_diag_t"):
                self.pending[name] = clone_value(value)
        self.queues = {}
        for name, buf in self.model.named_buffers():
            if "queue" in name:
                self.queues[name] = buf.detach().cpu().clone()

    def restore(self):
        for name, value in self.pending.items():
            setattr(self.model, name, clone_value(value))
        named = dict(self.model.named_buffers())
        for name, saved in self.queues.items():
            buf = named.get(name)
            if buf is not None:
                buf.data.copy_(saved.to(device=buf.device, dtype=buf.dtype))
        if self.memory is not None and self.memory_entries is not None:
            entries = getattr(self.memory, "_entries", {})
            for key in list(entries):
                if key not in self.memory_entries:
                    del entries[key]
        return True


def _sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def _core_params(model, scope):
    rows, seen = [], set()
    for name, param in model.named_parameters():
        if id(param) in seen or not param.requires_grad:
            continue
        if scope == "shared" and not name.startswith("shared_online."):
            continue
        if scope == "core" and not (
                name.startswith("shared_online.") or ".core." in name):
            continue
        seen.add(id(param))
        rows.append((name, param))
    return rows


def _grads(loss, params):
    raw = torch.autograd.grad(
        loss, [p for _, p in params], retain_graph=False, allow_unused=True,
        create_graph=False, materialize_grads=False)
    out = []
    for (_, param), grad in zip(params, raw):
        out.append(torch.zeros_like(param) if grad is None else grad.detach().float())
    return out


def _dot(a, b):
    return sum(float((x * y).sum()) for x, y in zip(a, b))


def _norm(a):
    return math.sqrt(max(_dot(a, a), 0.0))


def _scaled(a, alpha):
    return [x * alpha for x in a]


def _sub(a, b):
    return [x - y for x, y in zip(a, b)]


def _add(a, b):
    return [x + y for x, y in zip(a, b)]


def leave_one_out_residual(grad, mean_grad, n):
    """返回 (residual, loo_norm, signed_cos, residual_norm, residual_ratio)。

    使用 (n*mean - g)/(n-1) 的留一均值，避免样本自身的共模分量被扣除两次。
    """
    if n <= 1:
        residual_norm = _norm(grad)
        return grad, 0.0, 0.0, residual_norm, 1.0
    raw_norm = _norm(grad)
    mean_norm = _norm(mean_grad)
    # n*mean-g 在同梯度时会发生浮点相消；用 mean 作为该情形的稳定替代。
    loo_sum = [n * m - g for m, g in zip(mean_grad, grad)]
    if _norm(loo_sum) <= 1e-6 * max(n * mean_norm, 1e-12):
        loo = mean_grad if mean_norm > 0.0 else grad
    else:
        inv = 1.0 / float(n - 1)
        loo = [x * inv for x in loo_sum]
    loo_norm = _norm(loo)
    if loo_norm <= 1e-12:
        return grad, 0.0, 0.0, raw_norm, 1.0
    unit = [x / loo_norm for x in loo]
    amp = _dot(grad, unit)
    residual = _sub(grad, _scaled(unit, amp))
    residual_norm = _norm(residual)
    cos = amp / max(raw_norm, 1e-12)
    ratio = residual_norm / max(raw_norm, 1e-12)
    return residual, loo_norm, cos, residual_norm, ratio


def _ranks(values):
    n = len(values)
    order = sorted(range(n), key=lambda i: values[i])
    ranks = [0.0] * n
    i = 0
    while i < n:
        j = i
        while j + 1 < n and values[order[j + 1]] == values[order[i]]:
            j += 1
        rank = 0.5 * (i + j) + 1.0
        for k in range(i, j + 1):
            ranks[order[k]] = rank
        i = j + 1
    return ranks


def spearman(xs, ys):
    if len(xs) != len(ys) or len(xs) < 3:
        return None
    rx, ry = _ranks(xs), _ranks(ys)
    mx = sum(rx) / len(rx)
    my = sum(ry) / len(ry)
    num = sum((a - mx) * (b - my) for a, b in zip(rx, ry))
    dx = math.sqrt(sum((a - mx) ** 2 for a in rx))
    dy = math.sqrt(sum((b - my) ** 2 for b in ry))
    if dx <= 0.0 or dy <= 0.0:
        return None
    return num / (dx * dy)


def bootstrap_spearman(xs, ys, rounds, seed):
    if len(xs) < 3 or int(rounds) <= 0:
        return None
    import numpy as np

    rng = np.random.default_rng(int(seed))
    values = []
    n = len(xs)
    for _ in range(int(rounds)):
        idx = rng.integers(0, n, n)
        rho = spearman([xs[i] for i in idx], [ys[i] for i in idx])
        if rho is not None:
            values.append(float(rho))
    if not values:
        return None
    values.sort()
    return [values[int(0.025 * (len(values) - 1))],
            values[int(0.975 * (len(values) - 1))]]


def permutation_p(xs, ys, rounds, seed, one_sided_positive=False):
    """对 Spearman 或 top-bottom 差异做标签置换零模型。"""
    if len(xs) < 3 or int(rounds) <= 0:
        return None
    import numpy as np

    observed = spearman(xs, ys)
    if observed is None:
        return None
    rng = np.random.default_rng(int(seed))
    count = 0
    for _ in range(int(rounds)):
        perm = [ys[i] for i in rng.permutation(len(ys))]
        rho = spearman(xs, perm)
        if rho is None:
            continue
        if one_sided_positive:
            count += int(rho >= observed)
        else:
            count += int(abs(rho) >= abs(observed))
    return (1.0 + count) / (1.0 + int(rounds))


def summarize_group(records):
    if not records:
        return {}
    out = {"n": len(records)}
    for key in SUMMARY_FIELDS:
        vals = [r[key] for r in records if r.get(key) is not None]
        out[key] = sum(vals) / len(vals) if vals else None
    return out


def jaccard(a, b):
    sa, sb = set(a), set(b)
    if not sa and not sb:
        return 1.0
    return len(sa & sb) / max(len(sa | sb), 1)


def _forward(model, image, ids, pad_id, mask_id, step, total_steps, seed,
             device, with_grad=True, return_contrib=True,
             return_weighted=False):
    torch.manual_seed(int(seed))
    if device.type == "cuda":
        torch.cuda.manual_seed_all(int(seed))
    ctx = torch.enable_grad() if with_grad else torch.no_grad()
    with ctx:
        out = forward_losses(
            model, image, ids, pad_id, mask_id, step=int(step),
            total_steps=int(total_steps), diagnostics=False,
            return_contrib=return_contrib, return_weighted=return_weighted,
            global_micro_step=0)
    return out


def _part_value(parts, key):
    value = parts.get(key)
    if torch.is_tensor(value) and value.numel() == 1:
        value = float(value.detach())
        return value if math.isfinite(value) else None
    return None


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("ckpt")
    p.add_argument("--eval-pt", required=True)
    p.add_argument("--skip", type=int, default=0)
    p.add_argument("--samples", type=int, default=64)
    p.add_argument("--seed", type=int, default=123)
    p.add_argument("--step", type=int, default=None)
    p.add_argument("--total-steps", type=int, default=None)
    p.add_argument("--param-scope", choices=("shared", "core", "all"),
                   default="shared")
    p.add_argument("--loss-scope", choices=("total", "alignment"),
                   default="total")
    p.add_argument("--donor-stride", type=int, default=1)
    p.add_argument("--no-donor", action="store_true")
    p.add_argument("--top-k", type=int, default=8)
    p.add_argument("--bootstrap", type=int, default=1000)
    p.add_argument("--permutations", type=int, default=2000)
    p.add_argument("--preflight", action="store_true")
    p.add_argument("--min-free-mib", type=int, default=20000)
    p.add_argument("--allow-gpu-memory-mib", type=int, default=8192)
    p.add_argument("--device", default=None)
    p.add_argument("--experiment", default="")
    p.add_argument("--output", required=True)
    args = p.parse_args(argv)

    device = torch.device(args.device or ("cuda" if torch.cuda.is_available() else "cpu"))
    if device.type == "cuda":
        free, total = torch.cuda.mem_get_info()
        used = (total - free) / 2 ** 20
        if used > int(args.allow_gpu_memory_mib):
            raise SystemExit(f"REFUSE_GPU_BUSY used_MiB={used:.0f}")
        if free / 2 ** 20 < int(args.min_free_mib):
            raise SystemExit(f"REFUSE_LOW_FREE free_MiB={free / 2 ** 20:.0f}")
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cudnn.benchmark = False

    blob = load_blob(args.ckpt)
    step = int(args.step if args.step is not None else blob.get("step", 0))
    total_steps = int(args.total_steps if args.total_steps is not None else step)
    if step <= 0 or total_steps <= 0:
        raise SystemExit("需要有效的 --step / --total-steps")
    cfg, tokenizer, model = build_model(blob, device, eval_mode=False)
    if tokenizer is None:
        raise SystemExit("checkpoint 没有 tokenizer_meta")
    model.float()
    model.train()
    for module in model.modules():
        if isinstance(module, (torch.nn.Dropout, torch.nn.LayerNorm)):
            module.eval()
    scope = resolve_update_scope(cfg, step)
    if scope != "joint":
        raise SystemExit(f"该诊断只支持 joint 更新，当前 scope={scope}")

    params = _core_params(model, args.param_scope)
    if not params:
        raise SystemExit(f"param-scope={args.param_scope} 没有可训练参数")
    param_names = [name for name, _ in params]
    param_numel = int(sum(p.numel() for _, p in params))
    pad_id = int(tokenizer.pad_id)
    mask_id = int(getattr(tokenizer, "mask_id", 4))

    images, text_ids, captions, eval_meta = load_fixed_eval(args.eval_pt)
    skip = int(args.skip)
    samples = int(args.samples)
    if args.preflight:
        samples = min(samples, 4)
    if skip < 0 or samples <= 0 or skip + samples > int(images.size(0)):
        raise SystemExit(
            f"eval 行越界: skip={skip} samples={samples} total={images.size(0)}")
    if int(text_ids.size(1)) > int(cfg.text_len):
        raise SystemExit(
            f"text_ids 长度 {text_ids.size(1)} > cfg.text_len {cfg.text_len}")

    memory = getattr(model, "memory_bank", None)
    state = ReadOnlyState(model)
    state.capture()
    if memory is not None:
        model.memory_bank = ReadOnlyMemory(memory)

    def load_local(k):
        global_index = skip + k
        image = images[global_index].float().div(255.0).unsqueeze(0).to(device)
        ids = text_ids[global_index].long().unsqueeze(0).to(device)
        caption = captions[global_index] if global_index < len(captions) else ""
        return global_index, image, ids, caption

    records = []
    try:
        # —— pass 1：原始范数、均值梯度、own/donor 损失 ——
        sum_grad = None
        for k in range(samples):
            global_index, image, ids, caption = load_local(k)
            out = _forward(
                model, image, ids, pad_id, mask_id, step, total_steps,
                args.seed, device, with_grad=True, return_contrib=True,
                return_weighted=(args.loss_scope == "alignment"))
            if args.loss_scope == "alignment":
                total, parts, _stats, contrib, weighted = out
                grad_loss = sum(
                    value for key, value in weighted.items()
                    if key in ALIGNMENT_KEYS and torch.is_tensor(value))
            else:
                total, parts, _stats, contrib = out
                grad_loss = total
            if not torch.is_tensor(grad_loss) or not grad_loss.requires_grad:
                raise SystemExit(f"样本 {global_index} 的梯度损失不参与求导")
            grads = _grads(grad_loss, params)
            if sum_grad is None:
                sum_grad = [g.clone() for g in grads]
            else:
                sum_grad = _add(sum_grad, grads)
            raw_norm = _norm(grads)
            if not math.isfinite(raw_norm):
                raise SystemExit(f"样本 {global_index} 梯度非有限")

            own = {key: _part_value(parts, key) for key in COMPONENTS}
            contrib_map = {
                str(key).replace("loss_contrib_", ""): float(value.detach())
                for key, value in (contrib or {}).items()
                if torch.is_tensor(value) and value.numel() == 1
            }
            own_cross = own.get("cross_pred")
            if own_cross is None:
                vals = [own.get("cross_img"), own.get("cross_txt")]
                own_cross = sum(v for v in vals if v is not None) \
                    if any(v is not None for v in vals) else None
            own_cross_img = own.get("cross_pred_img")
            own_cross_txt = own.get("cross_pred_txt")

            donor_index = donor_cross = donor_total = None
            donor_cross_img = donor_cross_txt = None
            if not args.no_donor and samples >= 2:
                donor_k = (k + int(args.donor_stride)) % samples
                if donor_k == k:
                    donor_k = (k + 1) % samples
                donor_index, donor_image, donor_ids, _ = load_local(donor_k)
                donor_out = _forward(
                    model, donor_image, donor_ids, pad_id, mask_id, step,
                    total_steps, args.seed, device, with_grad=False,
                    return_contrib=False)
                donor_total_v = donor_out[0]
                donor_parts = donor_out[1]
                donor_total = float(donor_total_v.detach()) \
                    if torch.is_tensor(donor_total_v) else None
                donor_cross = _part_value(donor_parts, "cross_pred")
                if donor_cross is None:
                    vals = [_part_value(donor_parts, "cross_img"),
                            _part_value(donor_parts, "cross_txt")]
                    donor_cross = sum(v for v in vals if v is not None) \
                        if any(v is not None for v in vals) else None
                donor_cross_img = _part_value(donor_parts, "cross_pred_img")
                donor_cross_txt = _part_value(donor_parts, "cross_pred_txt")
            state.restore()

            records.append({
                "index": global_index,
                "caption": caption,
                "text_tokens": int((text_ids[global_index] != pad_id).sum()),
                "total": float(total.detach()),
                "grad_loss": float(grad_loss.detach()),
                "raw_norm": raw_norm,
                "donor_index": donor_index,
                "donor_total": donor_total,
                "own_cross_pred": own_cross,
                "donor_cross_pred": donor_cross,
                "own_cross_pred_img": own_cross_img,
                "donor_cross_pred_img": donor_cross_img,
                "own_cross_pred_txt": own_cross_txt,
                "donor_cross_pred_txt": donor_cross_txt,
                "own_minus_donor_cross_pred": (
                    None if own_cross is None or donor_cross is None
                    else float(own_cross - donor_cross)),
                "own_minus_donor_cross_pred_img": (
                    None if own_cross_img is None or donor_cross_img is None
                    else float(own_cross_img - donor_cross_img)),
                "own_minus_donor_cross_pred_txt": (
                    None if own_cross_txt is None or donor_cross_txt is None
                    else float(own_cross_txt - donor_cross_txt)),
                "parts": own,
                "contrib": contrib_map,
                "jepa": own.get("jepa"),
                "cross_pred": own.get("cross_pred"),
                "frozen_bank": own.get("frozen_bank"),
                "native_pool": own.get("native_pool"),
            })
            if (k + 1) % 8 == 0 or k + 1 == samples:
                print(f"[pass1] {k + 1}/{samples} total={float(total.detach()):.4f} "
                      f"raw_norm={raw_norm:.4f}", flush=True)

        mean_grad = _scaled(sum_grad, 1.0 / samples)
        mean_norm = _norm(mean_grad)
        mean_raw_norm = sum(r["raw_norm"] for r in records) / samples
        if not math.isfinite(mean_norm):
            raise SystemExit("均值梯度非有限")

        # —— pass 2：留一共模残差 ——
        max_orth = 0.0
        for k, record in enumerate(records):
            global_index, image, ids, _ = load_local(k)
            out = _forward(
                model, image, ids, pad_id, mask_id, step, total_steps,
                args.seed, device, with_grad=True, return_contrib=True,
                return_weighted=(args.loss_scope == "alignment"))
            if args.loss_scope == "alignment":
                _total, _parts, _stats, _contrib, weighted = out
                grad_loss = sum(
                    value for key, value in weighted.items()
                    if key in ALIGNMENT_KEYS and torch.is_tensor(value))
            else:
                _total, _parts, _stats, _contrib = out
                grad_loss = _total
            grads = _grads(grad_loss, params)
            residual, loo_norm, cos, res_norm, ratio = leave_one_out_residual(
                grads, mean_grad, samples)
            if samples > 1 and loo_norm > 1e-12:
                loo = [(samples * m - g) / (samples - 1)
                       for m, g in zip(mean_grad, grads)]
                orth = abs(_dot(residual, loo)) / max(
                    _norm(residual) * loo_norm, 1e-12)
                max_orth = max(max_orth, orth)
            record.update({
                "loo_norm": loo_norm,
                "cos_loo": cos,
                "abs_cos_loo": abs(cos),
                "common_share": cos * cos,
                "residual_norm": res_norm,
                "residual_ratio": ratio,
            })
            state.restore()
            if (k + 1) % 8 == 0 or k + 1 == samples:
                print(f"[pass2] {k + 1}/{samples} residual={res_norm:.4f} "
                      f"cos={cos:+.4f}", flush=True)
    finally:
        state.restore()
        if memory is not None:
            model.memory_bank = memory

    if max_orth > 1e-3:
        raise SystemExit(f"残差正交性失败 max={max_orth:.6g}")

    by_residual = sorted(records, key=lambda r: r["residual_norm"], reverse=True)
    for rank, record in enumerate(by_residual, 1):
        record["rank_residual"] = rank
    by_raw = sorted(records, key=lambda r: r["raw_norm"], reverse=True)
    for rank, record in enumerate(by_raw, 1):
        record["rank_raw"] = rank

    k = max(1, min(int(args.top_k), samples // 2 if samples >= 2 else 1))
    top = by_residual[:k]
    bottom = by_residual[-k:]
    quartile_n = max(1, samples // 4)
    top_q = by_residual[:quartile_n]
    bottom_q = by_residual[-quartile_n:]
    top_summary = summarize_group(top_q)
    bottom_summary = summarize_group(bottom_q)
    top_ids = [r["index"] for r in top]
    raw_ids = [r["index"] for r in by_raw[:k]]

    def paired(field):
        xs, ys = [], []
        for record in by_residual:
            value = record.get(field)
            if value is not None:
                xs.append(record["residual_norm"])
                ys.append(value)
        if len(xs) < 3:
            return None
        return {
            "n": len(xs),
            "spearman": spearman(xs, ys),
            "bootstrap95": bootstrap_spearman(xs, ys, args.bootstrap, args.seed),
            "permutation_p": permutation_p(xs, ys, args.permutations, args.seed),
        }

    def top_bottom_gap(field):
        pairs = [(r["residual_norm"], r[field]) for r in by_residual
                 if r.get(field) is not None]
        top_values = [r[field] for r in top_q if r.get(field) is not None]
        bottom_values = [r[field] for r in bottom_q if r.get(field) is not None]
        if len(pairs) < 6 or not top_values or not bottom_values:
            return None, None
        observed = (sum(top_values) / len(top_values)
                    - sum(bottom_values) / len(bottom_values))
        import numpy as np

        rng = np.random.default_rng(int(args.seed) + 17)
        values = [v for _, v in pairs]
        residual_scores = [s for s, _ in pairs]
        count = 0
        for _ in range(int(args.permutations)):
            perm = [values[i] for i in rng.permutation(len(values))]
            order = sorted(range(len(perm)), key=lambda i: residual_scores[i],
                           reverse=True)
            m = max(1, len(order) // 4)
            diff = (sum(perm[i] for i in order[:m]) / m
                    - sum(perm[i] for i in order[-m:]) / m)
            count += int(diff >= observed)
        return observed, (1.0 + count) / (1.0 + int(args.permutations))

    gap_obs, gap_perm_p = top_bottom_gap("own_minus_donor_cross_pred")
    gap_img_obs, gap_img_p = top_bottom_gap("own_minus_donor_cross_pred_img")
    gap_txt_obs, gap_txt_p = top_bottom_gap("own_minus_donor_cross_pred_txt")

    spearman_readout = {}
    for field in ("raw_norm", "cos_loo", "own_cross_pred", "donor_cross_pred",
                  "own_minus_donor_cross_pred",
                  "own_minus_donor_cross_pred_img",
                  "own_minus_donor_cross_pred_txt",
                  "text_tokens", "total", "frozen_bank", "native_pool"):
        result = paired(field)
        if result is not None:
            spearman_readout[field] = result

    mean_abs_cos = sum(r["abs_cos_loo"] for r in records) / samples
    mean_residual = sum(r["residual_norm"] for r in records) / samples
    mean_ratio = sum(r["residual_ratio"] for r in records) / samples
    donor_gap_sums = {
        "combined": sum(r["own_minus_donor_cross_pred"] for r in records
                        if r["own_minus_donor_cross_pred"] is not None),
        "img": sum(r["own_minus_donor_cross_pred_img"] for r in records
                   if r["own_minus_donor_cross_pred_img"] is not None),
        "txt": sum(r["own_minus_donor_cross_pred_txt"] for r in records
                   if r["own_minus_donor_cross_pred_txt"] is not None),
    }
    donor_gap_structural_zero = bool(
        not args.no_donor
        and all(abs(value) <= 1e-9 for value in donor_gap_sums.values()))
    readout = {
        "decommon_changes_ranking": bool(
            (spearman_readout.get("raw_norm", {}).get("spearman") or 1.0) < 0.90
            or jaccard(top_ids, raw_ids) < 0.50),
        "common_mode_ratio_mean_norm_over_mean_raw": (
            mean_norm / max(mean_raw_norm, 1e-12)),
        "top_bottom_gap": gap_obs,
        "top_bottom_gap_permutation_p": gap_perm_p,
        "top_bottom_gap_img": gap_img_obs,
        "top_bottom_gap_img_permutation_p": gap_img_p,
        "top_bottom_gap_txt": gap_txt_obs,
        "top_bottom_gap_txt_permutation_p": gap_txt_p,
        "donor_gap_sums": donor_gap_sums,
        "donor_gap_structural_zero": bool(donor_gap_structural_zero),
        "donor_gap_note": (
            "Both component gap sums are zero: own-vs-donor cross-pred is "
            "additively separable in source and target, so the per-sample gap "
            "is not a source-specificity measure."
            if donor_gap_structural_zero else None),
        "high_influence_source_specific": (
            None if donor_gap_structural_zero else bool(
                gap_obs is not None and gap_obs > 0.0
                and gap_perm_p is not None and gap_perm_p < 0.05)),
        "length_driven": bool(
            (spearman_readout.get("text_tokens", {}).get("spearman") or 0.0) > 0.3
            and (spearman_readout.get("text_tokens", {}).get("bootstrap95") or [0, 0])[0] > 0.0),
    }

    out = {
        "schema": "pair-gradient-influence/v1",
        "status": "preflight" if args.preflight else "measured",
        "experiment": args.experiment,
        "checkpoint": {
            "path": str(args.ckpt),
            "step": step,
            "sha256": _sha256(args.ckpt),
        },
        "eval": {
            "path": str(args.eval_pt),
            "sha256": _sha256(args.eval_pt),
            "skip": skip,
            "samples": samples,
            "meta": eval_meta,
            "captions": len(captions),
        },
        "protocol": {
            "seed": int(args.seed),
            "mask_seed": int(args.seed),
            "step": step,
            "total_steps": total_steps,
            "param_scope": args.param_scope,
            "loss_scope": args.loss_scope,
            "param_tensors": len(params),
            "param_numel": param_numel,
            "donor": not args.no_donor,
            "donor_stride": int(args.donor_stride),
            "bootstrap": int(args.bootstrap),
            "permutations": int(args.permutations),
        },
        "source_sha256": {
            "training/losses.py": _sha256("training/losses.py"),
            "model/jepa.py": _sha256("model/jepa.py"),
            "model/cumulative_memory.py": _sha256("model/cumulative_memory.py"),
            "dev/common/ckpt.py": _sha256("dev/common/ckpt.py"),
            "dev/probe_pair_gradient_influence.py":
                _sha256("dev/probe_pair_gradient_influence.py"),
        },
        "parameter_names_head": param_names[:8],
        "common_mode": {
            "definition": "leave-one-out mean gradient",
            "mean_norm": mean_norm,
            "mean_raw_norm": mean_raw_norm,
            "ratio": mean_norm / max(mean_raw_norm, 1e-12),
            "mean_abs_cos": mean_abs_cos,
            "mean_residual_norm": mean_residual,
            "mean_residual_ratio": mean_ratio,
            "max_orthogonality_error": max_orth,
        },
        "correlations": spearman_readout,
        "quartiles": {
            "top": top_summary,
            "bottom": bottom_summary,
            "top_minus_bottom": {
                key: (None if top_summary.get(key) is None
                      or bottom_summary.get(key) is None
                      else top_summary[key] - bottom_summary[key])
                for key in SUMMARY_FIELDS
            },
        },
        "top_overlap": {
            "k": k,
            "jaccard_residual_vs_raw": jaccard(top_ids, raw_ids),
            "top_residual_indices": top_ids,
            "top_raw_indices": raw_ids,
        },
        "readout": readout,
        "top": [
            {key: r.get(key) for key in (
                "rank_residual", "index", "caption", "text_tokens", "total",
                "raw_norm", "residual_norm", "residual_ratio", "cos_loo",
                "own_cross_pred", "donor_cross_pred",
                "own_minus_donor_cross_pred",
                "own_minus_donor_cross_pred_img",
                "own_minus_donor_cross_pred_txt",
                "frozen_bank", "native_pool")}
            for r in top
        ],
        "bottom": [
            {key: r.get(key) for key in (
                "rank_residual", "index", "caption", "text_tokens", "total",
                "raw_norm", "residual_norm", "residual_ratio", "cos_loo",
                "own_cross_pred", "donor_cross_pred",
                "own_minus_donor_cross_pred",
                "own_minus_donor_cross_pred_img",
                "own_minus_donor_cross_pred_txt",
                "frozen_bank", "native_pool")}
            for r in bottom
        ],
        "records": by_residual,
        "boundary": (
            "Read-only single checkpoint and fixed eval rows; B=1 fp32 forward; "
            "shared-core parameters only; leave-one-out mean removes only rank-1 "
            "common mode, not top-k principal directions; total loss includes "
            "recon/cross/frozen-bank/native-pool weights, while the optional "
            "alignment scope excludes recon/cross/psi; donor is the next fixed eval row, "
            "not an audited hard negative; captions are descriptive, not semantic "
            "ground truth; no training, optimizer step, or causal claim."),
    }

    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(out, ensure_ascii=False, indent=2) + "\n",
                      encoding="utf-8")
    print(json.dumps({
        "output": str(output),
        "status": out["status"],
        "n": samples,
        "param_tensors": len(params),
        "param_numel": param_numel,
        "mean_norm_over_mean_raw": out["common_mode"]["ratio"],
        "mean_abs_cos": mean_abs_cos,
        "mean_residual_ratio": mean_ratio,
        "spearman_residual_raw": spearman_readout.get("raw_norm", {}).get("spearman"),
        "top_overlap_jaccard": out["top_overlap"]["jaccard_residual_vs_raw"],
        "top_bottom_gap": gap_obs,
        "top_bottom_gap_p": gap_perm_p,
        "donor_gap_structural_zero": donor_gap_structural_zero,
        "readout": readout,
    }, ensure_ascii=False, indent=2))
    if args.preflight:
        if mean_abs_cos is None or not math.isfinite(mean_abs_cos):
            return 2
        if max_orth > 1e-3:
            return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
