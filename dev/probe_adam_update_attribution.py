#!/usr/bin/env python3
"""Step-(saved+1) AdamW counterfactual update attribution.

Recomputes C277-style eval gradients, decodes saved AdamW8bit states with the
verified block size, and aggregates predicted updates by module and optimizer
group.  Never calls optimizer.step(), changes EMA/queue, or saves a checkpoint.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from collections import defaultdict
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from dev.common.ckpt import build_model, load_blob  # noqa: E402
from dev.common.eval_set import load_fixed_eval  # noqa: E402
try:
    from dev.common.optimizer_state import dequantize_adam8bit_state  # noqa: E402
except ModuleNotFoundError as exc:
    if exc.name != "dev.common.optimizer_state":
        raise
    import importlib.util
    _helper = Path(__file__).resolve().parent / "optimizer_state.py"
    if not _helper.is_file():
        _helper = Path(__file__).resolve().parent / "common" / "optimizer_state.py"
    _spec = importlib.util.spec_from_file_location("dev.common.optimizer_state", _helper)
    _module = importlib.util.module_from_spec(_spec)
    sys.modules["dev.common.optimizer_state"] = _module
    _spec.loader.exec_module(_module)
    dequantize_adam8bit_state = _module.dequantize_adam8bit_state
try:
    from dev.probe_instance_subspace_gradient import (  # noqa: E402
        ReadOnlyMemory, param_group_lookup, queue_state, snapshot_pending,
        restore_pending, assert_queue_equal)
except ModuleNotFoundError as exc:
    if exc.name != "dev.probe_instance_subspace_gradient":
        raise
    import importlib.util
    _helper = Path(__file__).resolve().parent / "probe_instance_subspace_gradient.py"
    _spec = importlib.util.spec_from_file_location("dev.probe_instance_subspace_gradient", _helper)
    _module = importlib.util.module_from_spec(_spec)
    sys.modules["dev.probe_instance_subspace_gradient"] = _module
    _spec.loader.exec_module(_module)
    ReadOnlyMemory = _module.ReadOnlyMemory
    param_group_lookup = _module.param_group_lookup
    queue_state = _module.queue_state
    snapshot_pending = _module.snapshot_pending
    restore_pending = _module.restore_pending
    assert_queue_equal = _module.assert_queue_equal


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def module_group(name):
    if name.startswith("shared_online."):
        return "shared"
    if name.startswith("image_online."):
        return "image"
    if name.startswith("text_online."):
        return "text"
    return name.split(".", 1)[0]


def dot(a, b):
    return float((a.float() * b.float()).sum())


def aggregate_update(params, grads, decoded, entries, scenario):
    """Return per-module/optimizer-group sufficient statistics."""
    primitive = defaultdict(lambda: defaultdict(float))
    optgroup = defaultdict(lambda: defaultdict(float))
    per_parameter = {}
    for (name, param), g in zip(params, grads):
        if g is None:
            continue
        entry = entries[id(param)]
        state = decoded[id(param)]
        group = entry["group"]
        lr = float(group["lr"])
        beta1, beta2 = map(float, group["betas"])
        eps = float(group["eps"])
        wd = float(group.get("weight_decay", 0.0))
        t = int(state["step"] + 1)
        scale = float(g.new_tensor(scenario["scale_for"](name, entry)))
        gp = g.float() * scale
        m = beta1 * state["state1"] + (1 - beta1) * gp
        v = beta2 * state["state2"] + (1 - beta2) * gp.square()
        if not torch.isfinite(m).all() or not torch.isfinite(v).all() or v.min() < 0:
            raise RuntimeError(f"invalid moments after update: {name}")
        mh = m / (1 - beta1 ** t)
        vh = v / (1 - beta2 ** t)
        adaptive = -lr * mh / (vh.sqrt() + eps)
        decay = -lr * wd * param.detach().float()
        delta = adaptive + decay
        if not torch.isfinite(delta).all():
            raise RuntimeError(f"nonfinite predicted update: {name}")
        stats = {
            "n": param.numel(), "pre_sq": float(g.float().square().sum()),
            "post_sq": float(gp.square().sum()),
            "m_sq": float(m.square().sum()), "mt_g_dot": dot(m, gp),
            "mt_norm": float(m.norm()), "g_norm": float(gp.norm()),
            "adaptive_sq": float(adaptive.square().sum()),
            "decay_sq": float(decay.square().sum()),
            "delta_sq": float(delta.square().sum()),
            "delta_neg_g_dot": dot(delta, -gp),
            "delta_norm": float(delta.norm()), "post_norm": float(gp.norm()),
            "decay_norm": float(decay.norm()),
            "adaptive_rms": float(adaptive.square().mean().sqrt()),
            "delta_rms": float(delta.square().mean().sqrt()),
            "step": t, "pid": entry["pid"], "scale": scale,
        }
        per_parameter[name] = stats
        for target in (primitive[module_group(name)], optgroup[group["name"]]):
            for key in ("n", "pre_sq", "post_sq", "m_sq", "mt_g_dot",
                        "adaptive_sq", "decay_sq", "delta_sq",
                        "delta_neg_g_dot"):
                target[key] += stats[key]
    for target in list(primitive.values()) + list(optgroup.values()):
        for key in ("pre_sq", "post_sq", "m_sq", "adaptive_sq", "decay_sq",
                    "delta_sq"):
            target[key.replace("_sq", "_norm")] = target[key] ** 0.5
        target["cos_mt_g"] = target["mt_g_dot"] / max(
            target["m_norm"] * target["post_norm"], 1e-30)
        target["cos_delta_neg_g"] = target["delta_neg_g_dot"] / max(
            target["delta_norm"] * target["post_norm"], 1e-30)
        target["decay_share_of_delta_norm"] = target["decay_norm"] / max(
            target["delta_norm"], 1e-30)
    return {"by_module": primitive, "by_optimizer_group": optgroup,
            "parameters": per_parameter}


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("ckpt")
    p.add_argument("--eval-pt", required=True)
    p.add_argument("--output", required=True)
    p.add_argument("--window-skips", default="0,256")
    p.add_argument("--samples-per-window", type=int, default=4)
    p.add_argument("--step", type=int, default=400)
    p.add_argument("--total-steps", type=int, default=400)
    p.add_argument("--seed", type=int, default=123)
    p.add_argument("--allow-gpu-memory-mib", type=int, default=12000)
    p.add_argument("--expected-ckpt-sha256", default=None)
    args = p.parse_args(argv)
    if not torch.cuda.is_available():
        raise SystemExit("CUDA required")
    free, total = torch.cuda.mem_get_info()
    if (total - free) / 2**20 > args.allow_gpu_memory_mib:
        raise SystemExit("REFUSE_GPU_BUSY")
    ckpt_sha = sha256_file(args.ckpt)
    if args.expected_ckpt_sha256 and ckpt_sha != args.expected_ckpt_sha256:
        raise SystemExit("checkpoint SHA mismatch")
    device = torch.device("cuda")
    blob = load_blob(args.ckpt)
    if int(blob["step"]) != args.step:
        raise SystemExit(f"ckpt step {blob['step']} != {args.step}")
    cfg, tok, model = build_model(blob, device, eval_mode=True)
    model.train()
    for module in model.modules():
        if isinstance(module, (torch.nn.Dropout, torch.nn.LayerNorm)):
            module.eval()
    model.float()
    raw = model
    if getattr(raw, "memory_bank", None) is not None:
        raw.memory_bank = ReadOnlyMemory(raw.memory_bank)
    named = dict(model.named_parameters())
    params = [(name, param) for name, param in model.named_parameters()
              if param.requires_grad]
    entries = param_group_lookup(raw, blob["optimizer"])
    import bitsandbytes.functional as bnbF
    images, ids_all, _captions, _meta = load_fixed_eval(args.eval_pt)
    result = {"schema": "c285-adam-update-attribution/v1",
              "ckpt_sha256": ckpt_sha, "protocol": vars(args), "windows": {},
              "boundary": "Counterfactual saved moments + new eval gradients; not historical step400 update, actual parameter displacement, Adam implementation bitwise equality, or intervention benefit."}

    for skip in [int(x) for x in args.window_skips.split(",") if x]:
        accum = {id(param): torch.zeros_like(param, dtype=torch.float32)
                 for _, param in params}
        for within in range(args.samples_per_window):
            row = skip + within
            image = images[row].float().div(255).unsqueeze(0).to(device)
            ids = ids_all[row].long().unsqueeze(0).to(device)
            pending = snapshot_pending(raw)
            queues = queue_state(raw)
            from training.losses import forward_losses, maybe_autocast
            with maybe_autocast(device):
                total, _parts, _stats, _contrib, weighted = forward_losses(
                    raw, image, ids, tok.pad_id, tok.mask_id,
                    step=args.step, total_steps=args.total_steps,
                    diagnostics=False, return_contrib=True, return_weighted=True)
            gap = abs(float(sum(v for v in weighted.values()
                                if torch.is_tensor(v)) - total))
            if gap > 1e-4 * max(1.0, abs(float(total))):
                raise RuntimeError(f"weighted/total mismatch {gap}")
            grads = torch.autograd.grad(total, [p for _, p in params],
                                        allow_unused=True)
            for (_, param), g in zip(params, grads):
                if g is not None:
                    if not torch.isfinite(g).all():
                        raise RuntimeError("nonfinite gradient")
                    accum[id(param)] += g.detach().float() / args.samples_per_window
            if assert_queue_equal(raw, queues):
                raise RuntimeError("queue changed")
            restore_pending(raw, pending)
            model.zero_grad(set_to_none=True)
            print(f"[skip{skip}] sample {within + 1}/{args.samples_per_window}", flush=True)

        g_by_id = {id(param): accum[id(param)].to(device) for _, param in params}
        pre_sq = sum(float(g.square().sum()) for g in g_by_id.values())
        pre_norm = pre_sq ** 0.5
        global_coef = min(1.0, 1.0 / max(pre_norm, 1e-12))
        # Optimizer-group coefficients are computed independently and only
        # for the group-clipping sensitivity scenario.
        opt_sq = defaultdict(float)
        for name, param in params:
            entry = entries[id(param)]
            opt_sq[entry["group"]["name"]] += float(g_by_id[id(param)].square().sum())
        opt_norm = {k: v ** 0.5 for k, v in opt_sq.items()}
        opt_coef = {k: min(1.0, 1.0 / max(v, 1e-12)) for k, v in opt_norm.items()}
        decoded = {}
        fresh_state_pids = []
        for _, param in params:
            pid = entries[id(param)]["pid"]
            state = blob["optimizer"]["state"].get(pid)
            if state is None:
                # No historical state means this parameter has not stepped.
                # If the new eval gradient is nonzero, Adam would initialize
                # zero moments and perform update t=1.  Mark this explicitly.
                decoded[id(param)] = {
                    "step": 0,
                    "state1": torch.zeros_like(param, dtype=torch.float32),
                    "state2": torch.zeros_like(param, dtype=torch.float32),
                    "fresh_state": True,
                }
                fresh_state_pids.append(pid)
                continue
            # The shared helper restores fp32 qmap/absmax, moves quantized
            # tensors to CUDA, verifies numel/len(absmax) blocksize and fails
            # closed on non-finite output.  Do not call the bnb decoder with
            # CPU checkpoint tensors: bnb 0.45.4 produced non-finite values.
            d = dequantize_adam8bit_state(state, bnbF.dequantize_blockwise)
            for moment in ("state1", "state2"):
                if d[moment].shape != param.shape:
                    raise RuntimeError(
                        f"optimizer moment shape mismatch pid={pid}: "
                        f"{tuple(d[moment].shape)} != {tuple(param.shape)}")
                if moment == "state2" and float(d[moment].min()) < 0:
                    raise RuntimeError(f"negative v pid={pid}")
                d[moment] = d[moment].to(device)
            decoded[id(param)] = d

        grads = [g_by_id[id(param)] for _, param in params]
        scenarios = {
            "global_clip1": lambda name, entry: global_coef,
            "no_clip": lambda name, entry: 1.0,
            "optimizer_group_clip1": lambda name, entry: opt_coef[entry["group"]["name"]],
        }
        window = {"preclip_norm": pre_norm, "global_clip_coef": global_coef,
                  "optimizer_group_preclip_norm": opt_norm,
                  "optimizer_group_clip_coef": opt_coef,
                  "fresh_state_pids": sorted(set(fresh_state_pids)),
                  "fresh_state_semantics": "zero moments, t=1 only if this eval gradient is used; no historical state was saved",
                  "scenarios": {}}
        for scenario, scale in scenarios.items():
            agg = aggregate_update(
                params, grads, decoded, entries,
                {"scale_for": scale})
            window["scenarios"][scenario] = agg
            print(f"[skip{skip}] {scenario} complete", flush=True)
        # Compact non-tensor parameter metadata only.
        window["parameter_pid_step"] = {}
        for name, param in params:
            pid = entries[id(param)]["pid"]
            saved = blob["optimizer"]["state"].get(pid)
            step = saved["step"] if saved is not None else 0
            if torch.is_tensor(step):
                step = int(step.item())
            window["parameter_pid_step"][name] = {
                "pid": pid, "saved_step": int(step),
                "fresh_state": saved is None,
                "optimizer_group": entries[id(param)]["group"]["name"],
                "module_group": module_group(name)}
        result["windows"][f"skip{skip}"] = window
        output = Path(args.output)
        output.parent.mkdir(parents=True, exist_ok=True)
        tmp = output.with_suffix(output.suffix + ".tmp")
        tmp.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
        tmp.replace(output)
        model.zero_grad(set_to_none=True)
    print(f"wrote {args.output}")


if __name__ == "__main__":
    main()
