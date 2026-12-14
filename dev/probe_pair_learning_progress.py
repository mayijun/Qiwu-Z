#!/usr/bin/env python3
"""C281 逐对局部学习曲线：检验高梯度配对是否更可纠正。

对每个固定 B=1 配对，从同一 checkpoint θ0 独立开始，只对 ``shared_online.*``
做 K 次 AdamW 更新。每次更新前用同一 mask seed 记录完整 total 与 alignment
损失，因此得到 L0...LK。每对结束恢复 θ0，并丢弃优化器状态。

不更新 EMA target，不提交 queue / M̄ / pending，不修改 decoder、head 或其他
参数，也不读取训练流。它测量的是 held-out 单对的重复局部优化响应，不是
泛化、真实训练中的遗忘、resume 或 replay 收益。
"""
from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from dev.common.ckpt import build_model, load_blob  # noqa: E402
from dev.common.eval_set import load_fixed_eval  # noqa: E402
from dev.probe_pair_gradient_influence import (  # noqa: E402
    ALIGNMENT_KEYS,
    ReadOnlyState,
    _core_params,
    _sha256,
)
from training.update_scope import resolve_update_scope  # noqa: E402


def curve_progress(values):
    """Return early/late progress from L0...LK; positive means loss decreased."""
    if not values or any(v is None for v in values):
        return {"valid": False}
    values = [float(v) for v in values]
    if len(values) < 2:
        return {"valid": False}
    late = values[max(2, len(values) - 2):]
    return {
        "valid": True,
        "l0": values[0],
        "l1": values[1] if len(values) > 1 else None,
        "l2": values[2] if len(values) > 2 else None,
        "l3": values[3] if len(values) > 3 else None,
        "early_progress": values[0] - values[1],
        "late_progress": values[0] - sum(late) / len(late),
        "last_progress": values[0] - values[-1],
        "monotonic_nonincreasing": all(
            values[i + 1] <= values[i] + 1e-7 for i in range(len(values) - 1)),
    }


def _forward_losses(model, image, ids, pad_id, mask_id, step, total_steps,
                    seed, device, with_grad):
    torch.manual_seed(int(seed))
    if device.type == "cuda":
        torch.cuda.manual_seed_all(int(seed))
    ctx = torch.enable_grad() if with_grad else torch.no_grad()
    with ctx:
        total, parts, _stats, contrib, weighted = model(
            image, ids, pad_id=pad_id, mask_id=mask_id, step=int(step),
            total_steps=int(total_steps), diagnostics=False,
            return_contrib=True, return_weighted=True, global_micro_step=0)
    alignment = sum(
        value for key, value in weighted.items()
        if key in ALIGNMENT_KEYS and torch.is_tensor(value))
    return total, alignment, parts


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("ckpt")
    p.add_argument("--eval-pt", required=True)
    p.add_argument("--skip", type=int, default=0)
    p.add_argument("--samples", type=int, default=64)
    p.add_argument("--seed", type=int, default=123)
    p.add_argument("--step", type=int, default=None)
    p.add_argument("--total-steps", type=int, default=None)
    p.add_argument("--updates", type=int, default=3)
    p.add_argument("--lr", type=float, default=2e-4)
    p.add_argument("--weight-decay", type=float, default=0.01)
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
        if used > args.allow_gpu_memory_mib:
            raise SystemExit(f"REFUSE_GPU_BUSY used_MiB={used:.0f}")
        if free / 2 ** 20 < args.min_free_mib:
            raise SystemExit(f"REFUSE_LOW_FREE free_MiB={free / 2 ** 20:.0f}")
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cudnn.benchmark = False

    blob = load_blob(args.ckpt)
    step = int(args.step if args.step is not None else blob.get("step", 0))
    total_steps = int(args.total_steps if args.total_steps is not None else step)
    cfg, tokenizer, model = build_model(blob, device, eval_mode=False)
    if tokenizer is None:
        raise SystemExit("checkpoint 没有 tokenizer_meta")
    model.float()
    model.train()
    for module in model.modules():
        if isinstance(module, (torch.nn.Dropout, torch.nn.LayerNorm)):
            module.eval()
    if resolve_update_scope(cfg, step) != "joint":
        raise SystemExit("learning-curve diagnostic only supports joint scope")
    params = _core_params(model, "shared")
    if not params:
        raise SystemExit("shared_online.* 参数为空")
    pad_id, mask_id = int(tokenizer.pad_id), int(getattr(tokenizer, "mask_id", 4))

    images, text_ids, captions, eval_meta = load_fixed_eval(args.eval_pt)
    skip = int(args.skip)
    samples = min(int(args.samples), 4) if args.preflight else int(args.samples)
    if skip < 0 or samples <= 0 or skip + samples > int(images.size(0)):
        raise SystemExit("eval 行越界")
    if int(text_ids.size(1)) > int(cfg.text_len):
        raise SystemExit("text_ids 长于 cfg.text_len")

    memory = getattr(model, "memory_bank", None)
    state = ReadOnlyState(model)
    state.capture()
    if memory is not None:
        from dev.probe_pair_gradient_influence import ReadOnlyMemory
        model.memory_bank = ReadOnlyMemory(memory)

    records = []
    try:
        for k in range(samples):
            index = skip + k
            image = images[index].float().div(255.0).unsqueeze(0).to(device)
            ids = text_ids[index].long().unsqueeze(0).to(device)
            initial = [p.detach().clone() for _, p in params]
            optimizer = torch.optim.AdamW(
                [p for _, p in params], lr=float(args.lr),
                weight_decay=float(args.weight_decay))
            total_curve, align_curve, cross_curve, frozen_curve = [], [], [], []
            grad_norms, step_deltas = [], []
            finite = True
            error = None
            try:
                for t in range(int(args.updates) + 1):
                    with_grad = t < int(args.updates)
                    total, alignment, parts = _forward_losses(
                        model, image, ids, pad_id, mask_id, step, total_steps,
                        args.seed, device, with_grad)
                    total_value = float(total.detach())
                    align_value = float(alignment.detach())
                    cross_value = float(parts["cross_pred"].detach()) \
                        if torch.is_tensor(parts.get("cross_pred")) else None
                    frozen_value = float(parts["frozen_bank"].detach()) \
                        if torch.is_tensor(parts.get("frozen_bank")) else None
                    if not (math.isfinite(total_value) and math.isfinite(align_value)):
                        finite = False
                        error = "NONFINITE_LOSS"
                        break
                    total_curve.append(total_value)
                    align_curve.append(align_value)
                    cross_curve.append(cross_value)
                    frozen_curve.append(frozen_value)
                    if with_grad:
                        grads = torch.autograd.grad(
                            alignment, [p for _, p in params],
                            retain_graph=False, allow_unused=True)
                        sq = 0.0
                        for (_, p), g in zip(params, grads):
                            if g is None:
                                p.grad = None
                            else:
                                g = g.detach().float()
                                if not torch.isfinite(g).all():
                                    finite = False
                                    error = "NONFINITE_GRAD"
                                    break
                                p.grad = g
                                sq += float(g.square().sum())
                        if not finite:
                            break
                        grad_norms.append(math.sqrt(max(sq, 0.0)))
                        before = [p.detach().clone() for _, p in params]
                        optimizer.step()
                        optimizer.zero_grad(set_to_none=True)
                        with torch.no_grad():
                            delta_sq = 0.0
                            for (_, p), old in zip(params, before):
                                delta_sq += float((p - old).square().sum())
                        step_deltas.append(math.sqrt(max(delta_sq, 0.0)))
                        del before
                    state.restore()
            except Exception as exc:  # record pair failure, restore below
                finite = False
                error = f"{type(exc).__name__}: {str(exc)[:200]}"
            finally:
                with torch.no_grad():
                    for (_, p), old in zip(params, initial):
                        p.data.copy_(old)
                for _, p in params:
                    p.grad = None
                state.restore()
                del initial
                optimizer = None

            record = {
                "index": index,
                "caption": captions[index] if index < len(captions) else "",
                "text_tokens": int((text_ids[index] != pad_id).sum()),
                "valid": finite and len(align_curve) == int(args.updates) + 1,
                "error": error,
                "total_curve": total_curve,
                "alignment_curve": align_curve,
                "cross_pred_curve": cross_curve,
                "frozen_bank_curve": frozen_curve,
                "grad_norms": grad_norms,
                "step_param_delta_norms": step_deltas,
                "alignment_progress": curve_progress(align_curve),
                "total_progress": curve_progress(total_curve),
                "cross_pred_progress": curve_progress(cross_curve),
            }
            records.append(record)
            if (k + 1) % 4 == 0 or k + 1 == samples:
                progress = record["alignment_progress"].get("late_progress")
                print(f"[{k + 1}/{samples}] index={index} "
                      f"L0={align_curve[0] if align_curve else None} "
                      f"progress={progress} valid={record['valid']}", flush=True)
    finally:
        state.restore()
        if memory is not None:
            model.memory_bank = memory

    valid_records = [r for r in records if r["valid"]]
    alignment_progress_values = [
        r["alignment_progress"]["late_progress"] for r in valid_records
        if r["alignment_progress"].get("valid")]
    out = {
        "schema": "pair-learning-progress/v1",
        "status": "preflight" if args.preflight else "measured",
        "experiment": args.experiment,
        "checkpoint": {"path": str(args.ckpt), "step": step,
                       "sha256": _sha256(args.ckpt)},
        "eval": {"path": str(args.eval_pt), "sha256": _sha256(args.eval_pt),
                 "skip": skip, "samples": samples, "meta": eval_meta},
        "protocol": {
            "updates": int(args.updates), "lr": float(args.lr),
            "weight_decay": float(args.weight_decay),
            "optimizer": "fresh AdamW per pair",
            "params": "shared_online.* only",
            "update_loss": "jepa+cross_pred+frozen_bank+native_pool(+residual)",
            "mask_seed": int(args.seed), "fp32": True,
            "ema_update": False, "queue_or_mbar_commit": False,
            "restore_theta0_each_pair": True,
        },
        "source_sha256": {
            "training/losses.py": _sha256("training/losses.py"),
            "model/jepa.py": _sha256("model/jepa.py"),
            "dev/probe_pair_learning_progress.py":
                _sha256("dev/probe_pair_learning_progress.py"),
        },
        "n_valid": len(valid_records),
        "n_failed": len(records) - len(valid_records),
        "mean": {
            "alignment_l0": sum(r["alignment_curve"][0] for r in valid_records)
            / max(len(valid_records), 1),
            "alignment_l3": sum(r["alignment_curve"][-1] for r in valid_records)
            / max(len(valid_records), 1),
            "alignment_late_progress": (
                sum(alignment_progress_values) / len(alignment_progress_values)
                if alignment_progress_values else None),
            "total_late_progress": sum(
                r["total_progress"]["late_progress"] for r in valid_records
                if r["total_progress"].get("valid"))
            / max(sum(r["total_progress"].get("valid") for r in valid_records), 1),
        },
        "records": records,
        "boundary": (
            "Three repeated local updates on one held-out fixed pair from the "
            "same theta0; fresh AdamW state, shared core only, no EMA/queue/M-bar "
            "update. Measures pair-specific optimization response (including "
            "memorization-like correction), not generalization, forgetting in "
            "the global training stream, strict resume, or replay benefit."),
    }
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(out, ensure_ascii=False, indent=2) + "\n",
                      encoding="utf-8")
    print(json.dumps({"output": str(output), "n_valid": out["n_valid"],
                      "n_failed": out["n_failed"], "mean": out["mean"]},
                     ensure_ascii=False, indent=2))
    return 0 if out["n_valid"] else 2


if __name__ == "__main__":
    raise SystemExit(main())
