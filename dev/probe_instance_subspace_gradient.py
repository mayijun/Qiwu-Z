#!/usr/bin/env python3
"""C277-style read-only loss/gradient attribution in fixed ridge subspaces.

Runs one real B=1 ``forward_losses`` graph per validation sample.  For every
loss requiring grad it records head-weight and captured activation projections
onto fixed left-singular source directions.  It accumulates four total gradients
per window and computes counterfactual next-step AdamW directions from mapped
AdamW8bit state.  It never calls optimizer.step(), update_target(), queue
commit, or saves a checkpoint.

The script is intentionally checkpoint/manifest/run agnostic.  The projection
archive must come from ``dev/build_ridge_subspace.py``.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from collections import defaultdict
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from data_prepare.hf_datasets import mixture_iterator  # noqa: E402
from dev.common.ckpt import build_model, load_blob  # noqa: E402
from dev.common.eval_set import load_fixed_eval  # noqa: E402
from training.update_scope import resolve_update_scope  # noqa: E402

import importlib.util  # noqa: E402

_HELPER = Path(__file__).resolve().parent / "common" / "optimizer_state.py"
_SPEC = importlib.util.spec_from_file_location("c277_optimizer_state", _HELPER)
if _SPEC is None or _SPEC.loader is None:
    raise ImportError(f"cannot load optimizer helper from {_HELPER}")
_OPT = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(_OPT)
adamw_counterfactual_update = _OPT.adamw_counterfactual_update
dequantize_adam8bit_state = _OPT.dequantize_adam8bit_state


class ReadOnlyMemory:
    def __init__(self, memory):
        self.memory = memory

    def __getattr__(self, name):
        return getattr(self.memory, name)

    def observe(self, *args, **kwargs):
        memory = self.memory
        old_window = memory._commit_window
        old_ema = memory._accumulate_pending_ema

        def no_commit(*_args, **_kwargs):
            return None

        memory._commit_window = no_commit
        memory._accumulate_pending_ema = no_commit
        try:
            return memory.observe(*args, **kwargs)
        finally:
            memory._commit_window = old_window
            memory._accumulate_pending_ema = old_ema


def sha256_file(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def jsonable(value):
    if torch.is_tensor(value):
        value = value.detach().cpu()
        if value.numel() == 1:
            return value.item()
        return value.tolist()
    if isinstance(value, dict):
        return {str(k): jsonable(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [jsonable(v) for v in value]
    if isinstance(value, float) and not torch.isfinite(torch.tensor(value)):
        return None
    return value


def snapshot_pending(model):
    before = {}
    for name, value in vars(model).items():
        if not (name.endswith("_pending") or name.endswith("_rows")):
            continue
        if isinstance(value, list):
            before[name] = list(value)
        elif isinstance(value, dict):
            before[name] = {
                key: (list(item) if isinstance(item, list)
                      else item.clone() if torch.is_tensor(item)
                      else item)
                for key, item in value.items()
            }
        elif torch.is_tensor(value):
            before[name] = value.clone()
    return before


def restore_pending(model, before):
    for name, value in before.items():
        if hasattr(model, name):
            setattr(model, name, value)


def queue_state(model):
    state = {}
    for name, buffer in model.named_buffers():
        if "queue" in name and (name.endswith(".rows") or name.endswith(".ptr")
                                or name.endswith(".size")):
            state[name] = buffer.detach().cpu().clone()
    return state


def assert_queue_equal(model, before):
    after = dict(model.named_buffers())
    errors = []
    for name, old in before.items():
        new = after[name].detach().cpu()
        if not torch.equal(old, new):
            errors.append(name)
    return errors


def band_summary(g: torch.Tensor, u: torch.Tensor, *, kind: str = "weight") -> dict:
    """Project gradients into the fixed source-output singular basis.

    ``kind='weight'``: g is [out,in] or [out], so coefficients are ``U^T g``
    and bands select output rows.  ``kind='activation'``: g is [...,out], so
    row-vector coefficients are ``g U`` and bands select final coordinates.
    """
    g = g.float()
    if kind == "activation":
        if g.shape[-1] != u.shape[0]:
            raise ValueError(f"activation gradient shape {tuple(g.shape)} vs U {tuple(u.shape)}")
        coeff = g @ u
    elif g.ndim == 1:
        coeff = u.t() @ g
    elif g.ndim == 2 and g.shape[0] == u.shape[0]:
        coeff = u.t() @ g
    else:
        raise ValueError(f"unsupported head gradient shape {tuple(g.shape)}")
    out = {}
    for name, start, end in (("top32", 0, 32), ("mid96", 32, 128),
                             ("high128", 128, 256)):
        c = coeff[..., start:end] if kind == "activation" else coeff[start:end]
        out[name] = {
            "sq": float(c.square().sum()),
            "rms": float(c.square().mean().sqrt()) if c.numel() else 0.0,
        }
    out["all"] = {"sq": float(coeff.square().sum()),
                  "rms": float(coeff.square().mean().sqrt())}
    return out


def param_group_lookup(model, saved_optimizer):
    """Flatten rebuilt groups and map their order to saved integer PIDs."""
    from training.train import build_param_groups

    groups = build_param_groups(model, 0.0002)
    flattened = []
    for group in groups:
        for param in group["params"]:
            flattened.append((group["name"], param, group))
    saved_groups = saved_optimizer["param_groups"]
    saved_pids = [pid for group in saved_groups for pid in group["params"]]
    if len(saved_pids) != len(flattened):
        raise RuntimeError(f"optimizer mapping length {len(saved_pids)} != {len(flattened)}")
    pid_to_entry = {}
    for pid, (group_name, param, group) in zip(saved_pids, flattened):
        saved_group = next(g for g in saved_groups if pid in g["params"])
        if saved_group.get("name") != group_name:
            raise RuntimeError(f"optimizer group mismatch at pid {pid}")
        pid_to_entry[id(param)] = {
            "pid": int(pid), "group": saved_group, "rebuilt_group": group,
        }
    return pid_to_entry


def effective_head_weights(model):
    """Return current effective dense W and a description for each head."""
    result = {}
    for modality in ("image", "text"):
        head = getattr(getattr(model, f"{modality}_online"), "head")
        if hasattr(head, "weight"):
            result[modality] = {"W": head.weight.float(), "kind": "dense",
                                "prefix": f"{modality}_online.head"}
        else:
            result[modality] = {
                "W": head.u.float() @ head.v.float().t(),
                "base": head.base.float(), "u": head.u, "v": head.v,
                "kind": "fixed_base_plus_uv", "prefix": f"{modality}_online.head",
            }
    return result


def effective_head_weight_gradient(head, leaf_grads):
    """Recover dL/d(effective dense W) for dense or fixed-P+UV heads.

    ``leaf_grads`` maps ``weight`` or ``u``/``v`` to gradients.  A missing UV
    term is zero only for an unused parameter; this is the product rule for
    ``W = UV^T`` and does not assume that the whole text head has rank <= 16.
    """
    if hasattr(head, "weight"):
        return leaf_grads.get("weight")
    u = head.u.detach().float()
    v = head.v.detach().float()
    gu, gv = leaf_grads.get("u"), leaf_grads.get("v")
    if gu is None and gv is None:
        return None
    gu = torch.zeros_like(u) if gu is None else gu.float()
    gv = torch.zeros_like(v) if gv is None else gv.float()
    return gu @ v.t() + u @ gv.t()


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("ckpt")
    p.add_argument("manifest", nargs="?", default=None)
    p.add_argument("--eval-pt", default=None,
                   help="fixed eval tensor archive; preferred over streaming manifest")
    p.add_argument("--init-ckpt", default=None)
    p.add_argument("--projections", required=True)
    p.add_argument("--output", required=True)
    p.add_argument("--samples-per-window", type=int, default=4)
    p.add_argument("--window-skips", default="0,256")
    p.add_argument("--seed", type=int, default=123)
    p.add_argument("--step", type=int, default=400)
    p.add_argument("--total-steps", type=int, default=400)
    p.add_argument("--allow-gpu-memory-mib", type=int, default=2048)
    p.add_argument("--max-samples", type=int, default=0,
                   help="positive for a one-sample preflight; output is marked preflight")
    p.add_argument("--total-only", action="store_true",
                   help="skip per-loss backward passes; retain authoritative total gradients and projected coefficients")
    p.add_argument("--coefficients-output", default=None,
                   help="optional PT archive for per-sample total head coefficient matrices")
    args = p.parse_args(argv)

    if not torch.cuda.is_available():
        raise SystemExit("CUDA required")
    free, total = torch.cuda.mem_get_info()
    used = (total - free) / 2**20
    if used > args.allow_gpu_memory_mib:
        raise SystemExit(f"REFUSE_GPU_BUSY used_MiB={used:.0f}")
    device = torch.device("cuda")
    blob = load_blob(args.ckpt)
    if int(blob.get("step", -1)) != args.step:
        raise SystemExit(f"checkpoint step {blob.get('step')} != --step {args.step}")
    projections = torch.load(args.projections, map_location="cpu", weights_only=False)
    cfg, tok, model = build_model(blob, device, eval_mode=True)
    model.train()
    for module in model.modules():
        if isinstance(module, (torch.nn.Dropout, torch.nn.LayerNorm)):
            module.eval()
    model.float()
    raw = model
    if getattr(raw, "memory_bank", None) is not None:
        raw.memory_bank = ReadOnlyMemory(raw.memory_bank)

    # Name-based parameter access avoids duplicate shared-core parameter IDs.
    named = dict(model.named_parameters())
    head_params = {}
    for modality in ("image", "text"):
        prefix = f"{modality}_online.head."
        for leaf in ("weight", "bias", "u", "v"):
            name = prefix + leaf
            if name in named and named[name].requires_grad:
                head_params[f"{modality}.{leaf}"] = named[name]
    trainable = [(name, param) for name, param in model.named_parameters()
                 if param.requires_grad]
    trainable_ids = {id(param) for _, param in trainable}
    if not head_params:
        raise SystemExit("no trainable head parameters found")

    optimizer_map = param_group_lookup(raw, blob["optimizer"])
    import bitsandbytes.functional as bnbF

    # Forward hooks retain the actual head/final activations.  The encoder-level
    # hook supplies the valid mask and a modality-local call index.
    activation_records = []
    call_counters = defaultdict(int)

    def make_head_hook(modality):
        def hook(_module, _inputs, output):
            index = call_counters[f"{modality}_head"]
            call_counters[f"{modality}_head"] += 1
            rec = {"modality": modality, "stage": "head", "call": index,
                   "tensor": output, "valid": None}
            activation_records.append(rec)
            return None
        return hook

    def make_encoder_hook(modality):
        def hook(_module, inputs, output):
            z, valid = output
            index = call_counters[f"{modality}_encoder"]
            call_counters[f"{modality}_encoder"] += 1
            head_calls = [r for r in activation_records
                          if r["modality"] == modality and r["stage"] == "head"
                          and r["call"] == index]
            if len(head_calls) != 1:
                raise RuntimeError(f"head/encoder call mismatch {modality} {index}")
            head_calls[0]["valid"] = valid
            activation_records.append({
                "modality": modality, "stage": "final", "call": index,
                "tensor": z, "valid": valid,
                "input_shape": list(inputs[0].shape) if inputs and torch.is_tensor(inputs[0]) else None,
            })
            return None
        return hook

    handles = []
    for modality in ("image", "text"):
        enc = getattr(model, f"{modality}_online")
        handles.append(enc.head.register_forward_hook(make_head_hook(modality)))
        handles.append(enc.register_forward_hook(make_encoder_hook(modality)))

    if args.eval_pt:
        eval_images, eval_ids, eval_captions, eval_meta = load_fixed_eval(args.eval_pt)
        manifest = None
        manifest_hash = None
    else:
        if not args.manifest:
            raise SystemExit("provide --eval-pt or an eval manifest")
        manifest = json.loads(Path(args.manifest).read_text())
        if not manifest.get("eval"):
            raise SystemExit("manifest has no eval specs; refusing to substitute train")
        eval_images = eval_ids = eval_captions = eval_meta = None
        manifest_hash = sha256_file(args.manifest)
    init_blob = load_blob(args.init_ckpt) if args.init_ckpt else None
    effective_now = effective_head_weights(raw)
    drift = {}
    if init_blob is not None:
        init_named = init_blob["model"]
        for modality, info in effective_now.items():
            prefix = info["prefix"]
            if info["kind"] == "dense":
                if prefix + ".weight" not in init_named:
                    continue
                w0 = init_named[prefix + ".weight"].float()
            else:
                # A dense c66 head and a later fixed-JL+UV head are different
                # parameterizations.  Do not fabricate U0/V0 or a W0 delta.
                if prefix + ".u" not in init_named or prefix + ".v" not in init_named:
                    drift[modality] = {
                        "defined": False,
                        "reason": "initial_checkpoint_has_dense_head_not_matching_uv",
                        "initial_keys": [k for k in init_named if k.startswith(prefix + ".")],
                    }
                    continue
                u0 = init_named[prefix + ".u"].float()
                v0 = init_named[prefix + ".v"].float()
                w0 = u0 @ v0.t()
            dw = info["W"].detach().cpu() - w0
            # Drift is projected with the same-modality source basis.
            target_mod = "text" if modality == "image" else "image"
            map_name = f"{modality}_head_to_{target_mod}_head"
            u = projections["maps"][map_name]["U"].float()
            drift[modality] = band_summary(dw, u)
            drift[modality].update({
                "delta_frobenius": float(dw.norm()),
                "init_frobenius": float(w0.norm()),
                "relative_l2": float(dw.norm() / w0.norm().clamp_min(1e-12)),
                "map_name": map_name,
            })

    coefficient_records = []
    result = {
        "schema": "instance-subspace-gradient/v1",
        "status": "preflight" if args.max_samples else "measured",
        "checkpoint": {"step": blob.get("step"), "sha256": None,
                       "cfg": {k: blob["cfg"].get(k) for k in (
                           "cross_weight", "cross_txt_weight", "jepa_weight",
                           "recon_weight", "frozen_bank_weight",
                           "native_pool_distill_weight", "native_pool_residual_weight",
                           "token_center_anchor_weight", "gram_anchor_weight",
                           "text_head_lowrank_rank", "share_trunk",
                           "modality_update_mode")}},
        "projections_sha256": sha256_file(args.projections),
        "manifest_sha256": manifest_hash,
        "eval_pt": ({"path": args.eval_pt, "sha256": sha256_file(args.eval_pt),
                     "n": int(eval_images.size(0)), "meta": jsonable(eval_meta)}
                    if args.eval_pt else None),
        "protocol": vars(args),
        "drift_c66_to_p0h": drift,
        "windows": [],
        "boundary": "Observational finite-sample optimization diagnostics; no causal semantic axes, MI bound, historical last-step update, or proof of retrieval improvement.",
    }

    def load_batch(iterator, row_index):
        if eval_images is not None:
            if row_index >= int(eval_images.size(0)):
                raise IndexError(f"eval row {row_index} outside {eval_images.size(0)}")
            image = eval_images[row_index].float().unsqueeze(0).to(device) / 255.0
            ids = eval_ids[row_index].long().unsqueeze(0).to(device)
            caption = str(eval_captions[row_index]) if row_index < len(eval_captions) else ""
            return image, ids, f"fixed_eval_row:{row_index}", caption
        image, ids, source = next(iterator)
        image = image.unsqueeze(0).to(device=device, dtype=torch.float32)
        ids = torch.as_tensor(ids).unsqueeze(0).to(device)
        return image, ids, source, ""

    def run_window(window_name, skip, count):
        torch.manual_seed(args.seed)
        torch.cuda.manual_seed_all(args.seed)
        if eval_images is None:
            iterator = mixture_iterator(
                manifest["eval"], tok, tok.pad_id, cfg.text_len, cfg.image_size,
                seed=args.seed, shuffle_buffer=0, include_source=True, augment=False)
            for _ in range(skip):
                next(iterator)
        else:
            iterator = None
        if skip < 0 or skip + count > (int(eval_images.size(0)) if eval_images is not None else 10**9):
            raise SystemExit(f"window skip/count outside fixed eval: {skip}+{count}")
        model.zero_grad(set_to_none=True)
        accum = {id(p): torch.zeros_like(p, dtype=torch.float32)
                 for _, p in trainable}
        sample_records = []
        for within in range(count):
            image, ids, source, caption = load_batch(iterator, skip + within)
            pending_before = snapshot_pending(raw)
            queues_before = queue_state(raw)
            activation_records.clear()
            call_counters.clear()
            from training.losses import forward_losses, maybe_autocast
            with maybe_autocast(device):
                total, parts, stats, contrib, weighted = forward_losses(
                    raw, image, ids, tok.pad_id, tok.mask_id,
                    step=args.step, total_steps=args.total_steps,
                    diagnostics=False, return_contrib=True, return_weighted=True)
            weight_sum = sum(value for value in weighted.values()
                             if torch.is_tensor(value))
            loss_gap = float((weight_sum - total).detach().abs())
            loss_scale = max(1.0, float(total.detach().abs()))
            if loss_gap > 1e-4 * loss_scale:
                raise RuntimeError(f"weighted/total mismatch abs={loss_gap} scale={loss_scale}")
            scope = resolve_update_scope(cfg, args.step)
            if scope != "joint":
                raise RuntimeError(f"C277 preflight expected joint update, got {scope}")

            # Deterministic ordering and only tensors connected to the graph.
            loss_items = [(key, value) for key, value in sorted(weighted.items())
                          if torch.is_tensor(value) and value.requires_grad]
            params = [p for _, p in trainable]
            watched_head = []
            watched_head_keys = []
            for key, param in sorted(head_params.items()):
                watched_head.append(param)
                watched_head_keys.append(key)
            activations = [rec["tensor"] for rec in activation_records]
            watches = watched_head + activations
            group_records = []
            first_sample_checks = []
            group_head_sums = [torch.zeros_like(p, dtype=torch.float32)
                               for p in watched_head]
            for loss_name, loss in ([] if args.total_only else loss_items):
                grads = torch.autograd.grad(
                    loss, watches, retain_graph=True, allow_unused=True,
                    create_graph=False, materialize_grads=False)
                head_grads = grads[:len(watched_head)]
                act_grads = grads[len(watched_head):]
                for i, g in enumerate(head_grads):
                    if g is not None:
                        group_head_sums[i] += g.detach().float()
                rec = {"loss": loss_name, "value": float(loss.detach()),
                       "head": {}, "activations": []}
                by_mod = defaultdict(dict)
                for key, g in zip(watched_head_keys, head_grads):
                    mod, leaf = key.split(".", 1)
                    by_mod[mod][leaf] = None if g is None else g.detach()
                for mod, values in by_mod.items():
                    head = getattr(raw, f"{mod}_online").head
                    gw = effective_head_weight_gradient(head, values)
                    if gw is not None:
                        map_name = f"{mod}_head_to_{'text' if mod == 'image' else 'image'}_head"
                        u_basis = projections["maps"][map_name]["U"].float().to(device)
                        rec["head"][mod] = band_summary(gw, u_basis)
                        rec["head"][mod]["frobenius"] = float(gw.norm())
                    else:
                        rec["head"][mod] = None
                for arec, g in zip(activation_records, act_grads):
                    if g is None:
                        continue
                    valid = arec["valid"]
                    if valid is not None:
                        mask = valid.to(g.device)
                        token_g = g.detach().float()
                        valid_g = token_g[mask]
                        pooled_g = (token_g * mask.unsqueeze(-1)).sum(1) / \
                            mask.sum(1).clamp_min(1).unsqueeze(-1)
                    else:
                        valid_g = g.detach().float().reshape(-1, g.shape[-1])
                        pooled_g = g.detach().float().mean(1)
                    map_name = f"{arec['modality']}_head_to_{'text' if arec['modality'] == 'image' else 'image'}_head"
                    u_basis = projections["maps"][map_name]["U"].float().to(device)
                    item = {
                        "modality": arec["modality"], "stage": arec["stage"],
                        "call": arec["call"], "shape": list(g.shape),
                        "valid_tokens": int(mask.sum()) if valid is not None else None,
                        "token_gradient": band_summary(valid_g, u_basis, kind="activation"),
                        "valid_token_mean_gradient": band_summary(
                            pooled_g, u_basis, kind="activation"),
                    }
                    if arec["modality"] == "text" and valid is not None and arec["stage"] == "head":
                        # Input IDs are available only indirectly; encoder input
                        # metadata is filled below by a separate lightweight hook
                        # in a future extension.  Valid counts and call order suffice.
                        item["valid_counts"] = valid.sum(1).tolist()
                    rec["activations"].append(item)
                group_records.append(rec)

            total_grads = torch.autograd.grad(
                total, params + activations, retain_graph=True, allow_unused=True)
            total_param_grads = total_grads[:len(params)]
            total_act_grads = total_grads[len(params):]
            numerical_controls = {}
            head_index = {id(p): i for i, p in enumerate(params)}
            if not args.total_only:
                # Numerical controls: same scalar decomposition summed in
                # another order, and a repeated original-total backward.
                recon_param_grads = torch.autograd.grad(
                    weight_sum, params, retain_graph=True, allow_unused=True)
                repeat_head_grads = torch.autograd.grad(
                    total, watched_head, retain_graph=False, allow_unused=True)
                for key, p in sorted(head_params.items()):
                    i = head_index[id(p)]
                    a = total_param_grads[i]
                    b = recon_param_grads[i]
                    c = repeat_head_grads[watched_head_keys.index(key)]
                    if a is None:
                        continue
                    numerical_controls[key] = {
                        "total_vs_weighted_sum_rel": float(
                            (a - b).norm() / a.norm().clamp_min(1e-12)) if b is not None else None,
                        "total_repeat_rel": float(
                            (a - c).norm() / a.norm().clamp_min(1e-12)) if c is not None else None,
                    }
            for (name, param), g in zip(trainable, total_param_grads):
                if g is not None:
                    if not torch.isfinite(g).all():
                        raise RuntimeError(f"nonfinite total gradient: {name}")
                    accum[id(param)] += g.detach().float() / count
            if within == 0 and not args.total_only:
                max_rel = 0.0
                for key, p in sorted(head_params.items()):
                    i = head_index[id(p)]
                    tg = total_param_grads[i]
                    gs = group_head_sums[watched_head_keys.index(key)]
                    if (tg is None) != (float(gs.norm()) == 0.0):
                        raise RuntimeError(f"gradient None mismatch for {key}")
                    if tg is not None:
                        denom = max(float(tg.float().norm()), 1e-12)
                        max_rel = max(max_rel, float((tg.float() - gs).norm()) / denom)
                controls_bad = any(
                    (v.get("total_vs_weighted_sum_rel") or 0.0) > 1e-3
                    for v in numerical_controls.values())
                if controls_bad:
                    details = []
                    for key, p in sorted(head_params.items()):
                        i = head_index[id(p)]
                        tg = total_param_grads[i]
                        gs = group_head_sums[watched_head_keys.index(key)]
                        if tg is None:
                            details.append({"param": key, "total_none": True,
                                            "group_norm": float(gs.norm())})
                            continue
                        residual = tg.float() - gs
                        details.append({
                            "param": key,
                            "relative_l2": float(residual.norm() / tg.float().norm().clamp_min(1e-12)),
                            "total_norm": float(tg.float().norm()),
                            "group_norm": float(gs.norm()),
                            "residual_norm": float(residual.norm()),
                        })
                    raise RuntimeError(json.dumps({
                        "error": "total/weighted gradient control failed; per-loss sums are approximate",
                        "max_relative": max_rel, "details": details,
                        "weighted_gap": loss_gap,
                        "nonzero_losses": [k for k, v in weighted.items()
                                           if torch.is_tensor(v) and bool(v.detach().abs().sum() > 0)],
                        "loss_head_norms": [
                            {"loss": rec["loss"], "value": rec["value"],
                             "heads": {m: (None if h is None else h.get("frobenius"))
                                       for m, h in rec["head"].items()}}
                            for rec in group_records],
                        "numerical_controls": numerical_controls,
                    }))
                first_sample_checks.append({
                    "head_group_sum_max_relative_error": max_rel,
                    "note": "per-loss independent backward sums are approximate diagnostics; total gradient is authoritative",
                })
                for g in total_act_grads:
                    if g is None:
                        continue
                    # Recompute group sum only for this first sample from stored
                    # per-loss values is not possible; head reconciliation plus
                    # scalar total is the primary exact check.
                    if not torch.isfinite(g).all():
                        raise RuntimeError("nonfinite activation total gradient")
                first_sample_checks.append({"activation_total_finite": True})
            # Exact total-gradient output-row bands for every sample.
            sample_total_head_bands = {}
            for modality in ("image", "text"):
                head = getattr(raw, f"{modality}_online").head
                leaf_grads = {}
                for leaf in ("weight", "u", "v"):
                    key = f"{modality}.{leaf}"
                    if key not in head_params:
                        continue
                    index = head_index[id(head_params[key])]
                    leaf_grads[leaf] = total_param_grads[index]
                gw = effective_head_weight_gradient(head, leaf_grads)
                if gw is None:
                    continue
                gw = gw.float()
                map_name = f"{modality}_head_to_{'text' if modality == 'image' else 'image'}_head"
                ub = projections["maps"][map_name]["U"].float().to(device)
                sample_total_head_bands[modality] = band_summary(gw, ub)
                sample_total_head_bands[modality]["frobenius"] = float(gw.norm())
                if args.coefficients_output:
                    coefficient_records.append({
                        "window": window_name, "stream_index": skip + within,
                        "modality": modality, "U_t_G": (ub.t() @ gw).cpu()})
            if assert_queue_equal(raw, queues_before):
                raise RuntimeError("persistent queue changed during forward")
            restore_pending(raw, pending_before)
            core_groups = defaultdict(float)
            for (name, param), g in zip(trainable, total_param_grads):
                if g is None:
                    continue
                if name.startswith("shared_online."):
                    group = "shared"
                elif name.startswith("image_online."):
                    group = "image"
                elif name.startswith("text_online."):
                    group = "text"
                else:
                    group = name.split(".", 1)[0]
                core_groups[group] += float(g.float().square().sum())
            core_groups = {k: v ** 0.5 for k, v in core_groups.items()}
            core_groups["encoder_total"] = sum(
                core_groups.get(k, 0.0) ** 2 for k in ("shared", "image", "text")) ** 0.5
            core_groups["other_total"] = sum(
                v ** 2 for k, v in core_groups.items()
                if k not in ("shared", "image", "text", "encoder_total", "other_total")) ** 0.5
            sample_records.append({
                "window": window_name, "skip": skip, "within_window": within,
                "stream_index": skip + within, "source": str(source),
                "caption": caption, "text_valid_tokens": int((ids != tok.pad_id).sum()),
                "total": float(total.detach()), "weighted_sum_gap": loss_gap,
                "scope": scope, "losses": group_records,
                "total_head_bands": sample_total_head_bands,
                "parameter_gradient_frobenius": core_groups,
                "numerical_controls": numerical_controls if within == 0 else {},
                "first_sample_checks": first_sample_checks if within == 0 else [],
            })
            model.zero_grad(set_to_none=True)

        # Materialize accumulated gradients and apply the same global clip rule
        # mathematically, without an optimizer step.
        for _, p in trainable:
            a = accum[id(p)]
            # Clone: p.grad is later scaled in place by clipping, while accum
            # must remain the unclipped g=4 window mean for attribution.
            p.grad = a.to(device=p.device, dtype=p.dtype).clone()
        preclip_norm = torch.nn.utils.get_total_norm(
            [p.grad for _, p in trainable if p.grad is not None], norm_type=2.0)
        clip_coef = float((1.0 / preclip_norm.clamp_min(1e-6)).clamp(max=1.0))
        if clip_coef < 1.0:
            for p in [p for _, p in trainable if p.grad is not None]:
                p.grad.mul_(clip_coef)
        clipped_norm = torch.nn.utils.get_total_norm(
            [p.grad for _, p in trainable if p.grad is not None], norm_type=2.0)
        accumulated_group_sq = defaultdict(float)
        for name, param in trainable:
            g = accum[id(param)]
            if name.startswith("shared_online."):
                group = "shared"
            elif name.startswith("image_online."):
                group = "image"
            elif name.startswith("text_online."):
                group = "text"
            else:
                group = name.split(".", 1)[0]
            accumulated_group_sq[group] += float(g.square().sum())
        accumulated_group_norms = {k: v ** 0.5 for k, v in accumulated_group_sq.items()}
        accumulated_group_norms["encoder_total"] = sum(
            accumulated_group_norms.get(k, 0.0) ** 2
            for k in ("shared", "image", "text")) ** 0.5
        accumulated_group_norms["other_total"] = sum(
            v ** 2 for k, v in accumulated_group_norms.items()
            if k not in ("shared", "image", "text", "encoder_total", "other_total")) ** 0.5
        window_mean_head_bands = {}
        for modality in ("image", "text"):
            prefix = f"{modality}_online.head."
            if modality == "image":
                g = accum[id(named[prefix + "weight"])].to(device)
            else:
                tu = accum[id(named[prefix + "u"])].to(device)
                tv = accum[id(named[prefix + "v"])].to(device)
                head = raw.text_online.head
                g = (tu @ head.v.detach().float().t()
                     + head.u.detach().float() @ tv.t())
            map_name = f"{modality}_head_to_{'text' if modality == 'image' else 'image'}_head"
            ub = projections["maps"][map_name]["U"].float().to(device)
            window_mean_head_bands[modality] = band_summary(g, ub)
            window_mean_head_bands[modality]["frobenius"] = float(g.norm())

        # Persist expensive forward/backward evidence before optimizer-state
        # decoding so a later state-format issue cannot discard the samples.
        partial_window = {
            "name": window_name, "skip": skip, "n": count,
            "preclip_norm": float(preclip_norm), "clip_coef": clip_coef,
            "clipped_norm": float(clipped_norm), "samples": sample_records,
            "window_mean_head_bands_preclip": window_mean_head_bands,
            "accumulated_parameter_gradient_frobenius_preclip": accumulated_group_norms,
            "adamw_counterfactual": None,
        }
        result["windows"].append(partial_window)
        output = Path(args.output)
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text(json.dumps(jsonable(result), indent=2) + "\n")

        # Counterfactual AdamW update for head parameters only.
        updates = {}
        for modality in ("image", "text"):
            prefix = f"{modality}_online.head."
            grad_leaves = {}
            for leaf in ("weight", "u", "v", "bias"):
                name = prefix + leaf
                if name not in named or named[name].grad is None:
                    continue
                param = named[name]
                entry = optimizer_map.get(id(param))
                if entry is None:
                    raise RuntimeError(f"no optimizer mapping for {name}")
                state = blob["optimizer"]["state"][entry["pid"]]
                decoded = dequantize_adam8bit_state(state, bnbF.dequantize_blockwise)
                if not (torch.isfinite(decoded["state1"]).all()
                        and torch.isfinite(decoded["state2"]).all()):
                    updates[name] = {
                        "pid": entry["pid"], "available": False,
                        "reason": "manual_blockwise_decode_nonfinite_layout_unverified",
                    }
                    continue
                update = adamw_counterfactual_update(
                    param.grad, param.detach(), decoded, entry["group"])
                if not torch.isfinite(update["delta"]).all():
                    updates[name] = {"pid": entry["pid"], "available": False,
                                     "reason": "nonfinite_counterfactual_delta"}
                    continue
                grad_leaves[leaf] = update["delta"]
                updates[name] = {k: v for k, v in update.items() if k != "delta"}
                updates[name]["pid"] = entry["pid"]
                updates[name]["available"] = True
            if modality == "image" and "weight" in grad_leaves:
                dw = grad_leaves["weight"]
            elif modality == "text" and "u" in grad_leaves and "v" in grad_leaves:
                head = raw.text_online.head
                dw = (grad_leaves["u"] @ head.v.detach().float().t()
                      + head.u.detach().float() @ grad_leaves["v"].t()
                      + grad_leaves["u"] @ grad_leaves["v"].t())
            else:
                dw = None
            if dw is not None:
                map_name = f"{modality}_head_to_{'text' if modality == 'image' else 'image'}_head"
                u_basis = projections["maps"][map_name]["U"].float()
                updates[f"{modality}_effective_W_delta"] = band_summary(dw.cpu(), u_basis)
                updates[f"{modality}_effective_W_delta"]["frobenius"] = float(dw.norm())
        partial_window["adamw_counterfactual"] = updates
        partial_window["optimizer_boundary"] = (
            "saved step-400 moments plus new validation gradient; "
            "bias-corrected next-step direction, not historical step-400 movement; "
            "entries marked unavailable must not be interpreted as zero update")
        model.zero_grad(set_to_none=True)
        return partial_window

    try:
        skips = [int(x) for x in args.window_skips.split(",") if x.strip()]
        if len(skips) != 2 or skips[0] == skips[1]:
            raise SystemExit("--window-skips must contain two distinct values")
        count = args.samples_per_window
        if args.max_samples:
            skips = skips[:1]
            count = 1
        for i, skip in enumerate(skips):
            window = run_window(
                "preflight" if args.max_samples else f"window{i+1}_skip{skip}",
                skip, count)
            if not any(w["name"] == window["name"] for w in result["windows"]):
                result["windows"].append(window)
            output = Path(args.output)
            output.parent.mkdir(parents=True, exist_ok=True)
            output.write_text(json.dumps(jsonable(result), indent=2) + "\n")
    finally:
        for handle in handles:
            handle.remove()

    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(jsonable(result), indent=2) + "\n")
    if args.coefficients_output:
        coeff_path = Path(args.coefficients_output)
        coeff_path.parent.mkdir(parents=True, exist_ok=True)
        torch.save({"schema": "total-head-UtG/v1", "records": coefficient_records,
                    "band_definition": {"top32": [0, 32], "mid96": [32, 128],
                                        "high128": [128, 256]}}, coeff_path)
    print(json.dumps({
        "output": str(output), "status": result["status"],
        "windows": [{"name": w["name"], "preclip_norm": w["preclip_norm"],
                     "clip_coef": w["clip_coef"], "samples": len(w["samples"])}
                    for w in result["windows"]],
    }))


if __name__ == "__main__":
    main()
