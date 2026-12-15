#!/usr/bin/env python
"""D1: shared-core loss-group gradients and c66->p0h parameter drift.

Read-only diagnostics:
- one B=1 training-forward graph per sample;
- ``torch.autograd.grad`` for each actually nonzero weighted loss component;
- no optimizer step, no EMA update and no checkpoint write.

Memory-bank ``observe`` calls are executed with a temporary read-only memory
bank wrapper for the duration of the forward, so this probe does not consume or
update the persistent M-bar/FIFO state.  Pending sample rows are restored after
each forward.  Model parameters and gradients are never modified.

Raw loss gradients are NOT Adam updates.  p0h uses 8-bit Adam state tensors
(``state1/state2/qmap/absmax``), so this script reports optimizer availability
and deliberately does not pretend ordinary ``exp_avg_sq`` exists.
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
from model.encoder import masked_token_mean  # noqa: E402


# Only groups enabled by the p0h/C200 recipe are expected to be nonzero.  The
# mapping is intentionally explicit; unknown nonzero terms fail closed.
GROUP_BY_LOSS = {
    "jepa": "jepa",
    "recon": "recon",
    "cross": "cross",
    "cross_pred": "cross_pred",
    "frozen_bank": "frozen_bank",
    "teacher_key_contrast": "teacher_key_contrast",
    "teacher_key_energy": "teacher_key_energy",
    "native_pool": "native_pool",
    "native_pool_residual": "native_pool_residual",
    "shared_subspace": "shared_subspace",
    "sample_contrast": "sample_contrast",
    "sample_contrast_anti": "sample_contrast_anti",
    "sample_anti": "sample_anti",
    "sample_window_anti": "sample_window_anti",
    "semantic_cone": "semantic_cone",
    "shared_concept": "shared_concept",
    "shared_concept_token": "shared_concept_token",
    "token_spectral": "token_spectral",
    "escape_loss": "escape_loss",
    "align_higher": "higher_order",
    "higher_order": "higher_order",
    "token_center_anchor": "center_anchor",
    "token_frontend_center_anchor": "frontend_anchor_text",
    "token_frontend_center_anchor_img": "frontend_anchor_image",
    "gram_anchor": "gram_anchor",
    "token_anchor": "token_anchor",
    "psi_readout": "psi",
    "psi_stop": "psi",
    "psi_var": "psi",
    "psi_h_var": "psi",
    "psi_h_cov": "psi",
    "psi_consist": "psi",
    "psi_nontriv": "psi",
    "psi_gen": "psi",
    "flow": "flow",
    "flow_cond": "flow",
    "score_dsm": "score",
    "score_anchor": "score",
    "stat_pred_img": "stat_pred",
    "stat_pred_txt": "stat_pred",
}


class _ReadOnlyMemory:
    """Read persistent history while suppressing window/EMA commits.

    Unlike ``training=False`` in CumulativeMemoryBank, this keeps
    ``training=True,use_history=True`` so the loss sees the same historical
    moments as real training.  Only writes are intercepted.
    """

    def __init__(self, memory):
        self._memory = memory

    def __getattr__(self, name):
        return getattr(self._memory, name)

    def observe(self, *args, **kwargs):
        original_window = self._memory._commit_window
        original_ema = self._memory._accumulate_pending_ema

        def no_commit(*_args, **_kwargs):
            return None

        self._memory._commit_window = no_commit
        self._memory._accumulate_pending_ema = no_commit
        try:
            return self._memory.observe(*args, **kwargs)
        finally:
            self._memory._commit_window = original_window
            self._memory._accumulate_pending_ema = original_ema


def core_parameters(model):
    rows = []
    seen = set()
    scope = getattr(core_parameters, "scope", "core")
    prefixes = ["shared_online.", "text_online.core.", "image_online.core."]
    if scope == "text":
        prefixes = ["text_online.core.", "text_online.head.",
                    "text_online.head_norm.", "text_online.embed_proj."]
    elif scope == "text_all":
        prefixes = ["text_online."]
    for name, param in model.named_parameters():
        if id(param) in seen or not param.requires_grad:
            continue
        if not any(name.startswith(prefix) for prefix in prefixes):
            continue
        seen.add(id(param))
        if ".blocks." in name:
            block = int(name.split(".blocks.")[1].split(".")[0])
        elif ".layers." in name:
            block = int(name.split(".layers.")[1].split(".")[0])
        elif ".norm." in name or name.endswith(".norm.weight") or name.endswith(".norm.bias"):
            block = "final_norm"
        else:
            block = "other"
        modality = "shared" if name.startswith("shared_online.") else name.split(".")[0]
        rows.append({"name": name, "param": param, "block": block,
                     "modality": modality})
    return rows


def flatten_named(rows, grads, modality_sq=None):
    """Return global/block vectors and per-tensor norms for a loss gradient.

    If ``modality_sq`` is supplied, accumulate squared norm by row modality;
    the caller can take square roots after all rows of the loss group.
    """
    chunks = []
    block_chunks = defaultdict(list)
    tensor_norms = {}
    for row, grad in zip(rows, grads):
        if grad is None:
            value = torch.zeros_like(row["param"], dtype=torch.float32)
        else:
            value = grad.detach().float().cpu()
        flat = value.reshape(-1)
        chunks.append(flat)
        block_chunks[str(row["block"])].append(flat)
        tensor_norms[row["name"]] = float(value.norm())
        if modality_sq is not None:
            modality = str(row.get("modality", "unknown"))
            modality_sq[modality] = modality_sq.get(modality, 0.0) + float(
                value.square().sum())
    vectors = {"all": torch.cat(chunks) if chunks else torch.zeros(0)}
    for block, parts in block_chunks.items():
        vectors[block] = torch.cat(parts)
    return vectors, tensor_norms


def cosine(a, b, eps=1e-12):
    na, nb = float(a.norm()), float(b.norm())
    if na <= eps or nb <= eps:
        return None
    return float(a @ b / (na * nb))


def summarize_vectors(vectors):
    """Norm/cosine/cancellation summaries for one sample's flattened groups."""
    total = torch.stack(list(vectors.values())).sum(0) if vectors else torch.zeros(0)
    norm_total = float(total.norm())
    out = {"group_norm": {}, "group_energy_share": {}, "cosine": {},
           "cancellation_C_G": {}, "total_norm": norm_total}
    total_sq = norm_total ** 2
    for name, vec in vectors.items():
        out["group_norm"][name] = float(vec.norm())
        out["group_energy_share"][name] = (
            float(vec.square().sum() / max(total_sq, 1e-24)))
    names = sorted(vectors)
    for i, a in enumerate(names):
        for b in names[i + 1:]:
            out["cosine"][f"{a}|{b}"] = cosine(vectors[a], vectors[b])
    for name, vec in vectors.items():
        rest = total - vec
        out["cancellation_C_G"][name] = float(
            (total_sq - float(rest.square().sum())) / max(total_sq, 1e-24))
    return out


def parameter_drift(p0h_blob, init_blob, rows):
    """Relative L2 drift by block for matching trainable parameter names."""
    current = p0h_blob["model"]
    initial = init_blob["model"] if init_blob else {}
    groups = defaultdict(lambda: {"delta_sq": 0.0, "init_sq": 0.0,
                                  "current_sq": 0.0, "tensors": 0,
                                  "changed_tensors": 0})
    missing = []
    for row in rows:
        name = row["name"]
        if name not in initial or name not in current:
            missing.append(name)
            continue
        a = initial[name].float()
        b = current[name].float()
        if a.shape != b.shape:
            missing.append(name)
            continue
        delta = b - a
        key = str(row["block"])
        g = groups[key]
        g["delta_sq"] += float(delta.square().sum())
        g["init_sq"] += float(a.square().sum())
        g["current_sq"] += float(b.square().sum())
        g["tensors"] += 1
        g["changed_tensors"] += int(float(delta.norm()) > 0.0)
    out = {}
    for key, g in groups.items():
        init_norm = g["init_sq"] ** 0.5
        out[key] = {
            **g,
            "relative_l2_delta": (g["delta_sq"] ** 0.5) / init_norm if init_norm > 1e-12 else None,
            "current_over_init_norm": (g["current_sq"] ** 0.5) / init_norm if init_norm > 1e-12 else None,
            "relative_drift_defined": init_norm > 1e-12,
        }
    return {"by_block": out, "missing_or_shape_mismatch": missing,
            "init_ckpt_available": bool(init_blob)}


def snapshot_pending_state(model):
    """Clone mutable per-forward pending rows; persistent queues are separate."""
    before = {}
    for name, value in vars(model).items():
        if not (name.endswith("_pending") or name.endswith("_rows")
                or name in ("_ac_buf_tok_i", "_ac_buf_tok_t")):
            continue
        if isinstance(value, list):
            before[name] = list(value)
        elif isinstance(value, dict):
            # pending dicts contain lists that forward_losses appends to; a
            # shallow dict copy would alias those lists and fail to restore.
            before[name] = {
                key: (list(item) if isinstance(item, list)
                      else item.clone() if torch.is_tensor(item)
                      else item)
                for key, item in value.items()
            }
        elif torch.is_tensor(value):
            before[name] = value.clone()
        else:
            before[name] = value
    return before


def restore_pending_state(model, before):
    for name, value in before.items():
        if hasattr(model, name):
            setattr(model, name, value)


def snapshot_teacher_key_state(model):
    """Clone teacher-key FIFO buffers and pending rows for exact restoration."""
    state = {}
    for name in ("teacher_key_queue_image", "teacher_key_queue_text",
                 "teacher_key_q_queue_image", "teacher_key_q_queue_text"):
        queue = getattr(model, name, None)
        if queue is None:
            continue
        state[name] = {
            "rows": queue.rows.detach().clone(),
            "ptr": queue.ptr.detach().clone(),
            "size": queue.size.detach().clone(),
        }
    pending_state = snapshot_pending_state(model)
    if "_teacher_key_pending" in pending_state:
        state["_teacher_key_pending"] = pending_state["_teacher_key_pending"]
    return state


def restore_teacher_key_state(model, state):
    for name, value in state.items():
        if name == "_teacher_key_pending":
            model._teacher_key_pending = value
            continue
        queue = getattr(model, name)
        with torch.no_grad():
            queue.rows.copy_(value["rows"])
            queue.ptr.copy_(value["ptr"])
            queue.size.copy_(value["size"])


def drain_teacher_key_pending(model):
    """Commit only the already detached teacher/query rows to local FIFOs.

    This is NOT an optimizer/EMA update.  It lets an eval-only diagnostic create
    the nonempty history required by min_queue.  Caller owns restoration.
    """
    pending = getattr(model, "_teacher_key_pending", None)
    if not isinstance(pending, dict):
        return 0
    queued = 0
    for name, queue_name in (
            ("g_image", "teacher_key_queue_image"),
            ("g_text", "teacher_key_queue_text"),
            ("q_image", "teacher_key_q_queue_image"),
            ("q_text", "teacher_key_q_queue_text")):
        rows = pending.get(name) or []
        if not rows:
            continue
        queue = getattr(model, queue_name, None)
        if queue is None:
            raise RuntimeError(f"missing teacher-key queue {queue_name}")
        before = int(queue.size.item())
        queue.enqueue(torch.cat(rows, dim=0))
        queued += int(queue.size.item()) - before
        pending[name] = []
    return queued


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("ckpt")
    p.add_argument("manifest")
    p.add_argument("--init-ckpt", default=None, help="c66 init for historical drift")
    p.add_argument("--output", required=True)
    p.add_argument("--samples", type=int, default=8)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--skip", type=int, default=0)
    p.add_argument("--step", type=int, default=400)
    p.add_argument("--total-steps", type=int, default=400)
    p.add_argument("--allow-gpu-memory-mib", type=int, default=2048)
    p.add_argument("--label", default="c217_core_gradient_drift")
    p.add_argument("--teacher-key-identity", action="store_true",
                   help="override cfg to enable p0h teacher-key i2t identity loss for this diagnostic")
    p.add_argument("--teacher-key-weight", type=float, default=1.0)
    p.add_argument("--teacher-key-warmup", type=int, default=0,
                   help="read-only real samples used to fill empty teacher-key FIFOs "
                        "before measuring; no optimizer/EMA/queue commit")
    p.add_argument("--teacher-global-proj-from-frozen-bank", action="store_true",
                   help="copy ckpt frozen_bank_head shared W into fixed teacher_global_proj")
    p.add_argument("--verify-total-backward", action="store_true",
                   help="on first measured sample, populate p.grad from total and compare "
                        "with the sum of independently differentiated weighted groups")
    p.add_argument("--param-scope", choices=["core", "text", "text_all"], default="core",
                   help="core=shared+both cores; text=text core/head; text_all=all trainable text")
    p.add_argument("--no-autocast", action="store_true",
                   help="run the diagnostic forward in fp32; bf16 autocast makes the "
                        "multi-group total-backward reconciliation ~1e-2 relative")
    p.add_argument("--no-modality-split", action="store_true",
                   help="keep recon/cross as single weighted groups instead of splitting "
                        "via parts[]; parts[] copies may be detached and make the "
                        "total-backward reconciliation inexact")
    p.add_argument("--ssd-features-npz", default=None,
                   help="optional fit npz with image_pool/text_pool and "
                        "text_final_mean（或 mean_t）to prefill the SSD FIFO and fit "
                        "CCA/W without 320 real warmup forwards")
    args = p.parse_args(argv)
    if args.teacher_key_warmup < 0:
        p.error("--teacher-key-warmup must be >=0")
    if not torch.cuda.is_available():
        raise SystemExit("0.3B gradient probe requires CUDA")
    free_mem, total_mem = torch.cuda.mem_get_info()
    # mem_get_info returns free, total for the current device.
    if (total_mem - free_mem) / 2**20 > args.allow_gpu_memory_mib:
        raise SystemExit(
            f"REFUSE_GPU_BUSY used_MiB={(total_mem-free_mem)/2**20:.0f} "
            f">{args.allow_gpu_memory_mib}; no other training may share the card")
    device = torch.device("cuda")
    core_parameters.scope = args.param_scope
    blob = load_blob(args.ckpt)
    raw_cfg = blob["cfg"]
    if args.teacher_key_identity:
        raw_cfg = blob["cfg"]
        if isinstance(raw_cfg, dict):
            raw_cfg.update({
                "teacher_key_contrast_weight": args.teacher_key_weight,
                "teacher_key_contrast_loss": "infonce",
                "teacher_key_contrast_shared": True,
                "teacher_key_contrast_kind": "identity",
                "teacher_key_contrast_direction": "i2t",
                "teacher_key_query_source": "content",
                "teacher_key_contrast_queue": 256,
                "teacher_key_contrast_min_queue": 32,
                "teacher_key_contrast_temperature": 0.07,
                "teacher_key_contrast_bias": 0.0,
                "teacher_key_contrast_center": True,
                "teacher_key_contrast_energy_weight": 0.0,
                "teacher_global_token": True,
            })
        else:
            for key, value in {
                "teacher_key_contrast_weight": args.teacher_key_weight,
                "teacher_key_contrast_loss": "infonce",
                "teacher_key_contrast_shared": True,
                "teacher_key_contrast_kind": "identity",
                "teacher_key_contrast_direction": "i2t",
                "teacher_key_query_source": "content",
                "teacher_key_contrast_queue": 256,
                "teacher_key_contrast_min_queue": 32,
                "teacher_key_contrast_temperature": 0.07,
                "teacher_key_contrast_bias": 0.0,
                "teacher_key_contrast_center": True,
                "teacher_key_contrast_energy_weight": 0.0,
                "teacher_global_token": True,
            }.items():
                setattr(raw_cfg, key, value)
    cfg, tok, model = build_model(blob, device, eval_mode=True)
    proj_copy = None
    if args.teacher_global_proj_from_frozen_bank:
        from model.sample_contrast import extract_linear_proj_weight
        weight = extract_linear_proj_weight(
            blob["model"], shared=True, prefix="frozen_bank_head")
        target = getattr(model, "teacher_global_proj", None)
        if target is None or tuple(weight.shape) != tuple(target.shape):
            raise RuntimeError("frozen-bank W and teacher_global_proj shape mismatch")
        with torch.no_grad():
            target.copy_(weight.to(device=target.device, dtype=target.dtype))
        proj_copy = {
            "source": "frozen_bank_head.shared_proj.net.weight",
            "shape": list(weight.shape),
            "sha256": hashlib.sha256(
                weight.float().cpu().numpy().tobytes()).hexdigest(),
        }
    # Training forward semantics (mask generation, gates) but no dropout/BN updates.
    model.train()
    for module in model.modules():
        if isinstance(module, (torch.nn.Dropout, torch.nn.LayerNorm)):
            module.eval()
    # Real training keeps parameters fp32 and wraps forward_losses in autocast.
    # Do not cast the whole model to bf16: auxiliary heads expect fp32 inputs.
    model.float()
    rows = core_parameters(model)
    params = [r["param"] for r in rows]
    if not params:
        raise SystemExit("no shared/core trainable parameters found")
    if args.ssd_features_npz:
        import numpy as np
        if not float(getattr(cfg, "shared_subspace_distill_weight", 0.0) or 0.0):
            raise SystemExit("--ssd-features-npz 需要 ckpt cfg 中 SSD weight>0")
        ssd = getattr(model, "shared_subspace_distill", None)
        if ssd is None:
            raise SystemExit("模型没有 shared_subspace_distill；请用 SSD ckpt")
        z = np.load(args.ssd_features_npz)
        n = min(int(ssd.warmup), z["image_pool"].shape[0])
        if n < int(ssd.warmup):
            raise SystemExit(f"SSD 预填行数不足 {n}<{ssd.warmup}")
        yi = torch.from_numpy(z["image_pool"][:n]).float()
        yt = torch.from_numpy(z["text_pool"][:n]).float()
        z_key = "text_final_mean" if "text_final_mean" in z else "mean_t"
        zt = torch.from_numpy(z[z_key][:n]).float()
        ssd.observe(yi, yt, zt)
        if not ssd.maybe_fit():
            raise SystemExit("SSD 预填后仍未拟合")
        print(json.dumps({"ssd_prefill_rows": n,
                          "ssd_fit_cos": float(ssd.fit_cos),
                          "ssd_fit_rows": int(ssd.fit_rows)}), flush=True)
    init_blob = load_blob(args.init_ckpt) if args.init_ckpt else None
    drift = parameter_drift(blob, init_blob, rows)

    # Seed mask/dropout RNG independently of the data iterator.  Model construction
    # above may consume RNG, so reset immediately before the forward stream.
    torch.manual_seed(args.seed)
    torch.cuda.manual_seed_all(args.seed)
    manifest = json.loads(Path(args.manifest).read_text())
    iterator = mixture_iterator(
        manifest["train"], tok, tok.pad_id, cfg.text_len, cfg.image_size,
        seed=args.seed, shuffle_buffer=2000, include_source=True)
    for _ in range(args.skip):
        next(iterator)

    memory = model.memory_bank
    model.memory_bank = _ReadOnlyMemory(memory)
    teacher_state_initial = snapshot_teacher_key_state(model)
    teacher_sizes_initial = {
        name: int(getattr(model, name).size.item())
        for name in ("teacher_key_queue_image", "teacher_key_queue_text",
                     "teacher_key_q_queue_image", "teacher_key_q_queue_text")
        if getattr(model, name, None) is not None
    }
    if args.teacher_key_warmup and not teacher_sizes_initial:
        raise SystemExit("--teacher-key-warmup requires teacher-key queues; "
                          "use --teacher-key-identity with a compatible cfg")
    teacher_measure_state = None
    teacher_queue_sizes_before_measure = teacher_sizes_initial
    block_rows = defaultdict(list)
    for row in rows:
        block_rows[str(row["block"])].append(row)
    records = []
    warmup_records = []
    direction_vectors = {"teacher_key_contrast": [], "total_core": []}
    try:
        for index in range(args.teacher_key_warmup + args.samples):
            measure = index >= args.teacher_key_warmup
            row = next(iterator)  # include_source 可能带额外字段（source/index）
            image, ids = row[0], row[1]
            image = image.unsqueeze(0).to(device=device, dtype=torch.float32)
            ids = torch.as_tensor(ids).unsqueeze(0).to(device)
            model.zero_grad(set_to_none=True)
            before_pending = snapshot_pending_state(model)
            if measure and args.teacher_key_warmup:
                if teacher_measure_state is None:
                    teacher_measure_state = snapshot_teacher_key_state(model)
                    teacher_queue_sizes_before_measure = {
                        name: int(getattr(model, name).size.item())
                        for name in ("teacher_key_queue_image", "teacher_key_queue_text",
                                     "teacher_key_q_queue_image", "teacher_key_q_queue_text")
                        if getattr(model, name, None) is not None}
                else:
                    # Freeze the same real warm-up history for every measured
                    # sample; measured forwards never enqueue rows themselves.
                    restore_teacher_key_state(model, teacher_measure_state)
            from training.losses import forward_losses, maybe_autocast
            import contextlib
            with (contextlib.nullcontext() if args.no_autocast
                  else maybe_autocast(device)):
                total, parts, stats, contrib, weighted = forward_losses(
                    model, image, ids, tok.pad_id, tok.mask_id,
                    step=args.step, total_steps=args.total_steps,
                    diagnostics=measure, return_contrib=True, return_weighted=True)
            if not measure:
                tk_value = weighted.get("teacher_key_contrast")
                warmup_record = {
                    "data_index": index,
                    "total_weighted_loss": float(total.detach()),
                    "teacher_key_contrast_weighted": (
                        float(tk_value.detach()) if torch.is_tensor(tk_value) else None),
                }
                # Only detached teacher/query rows enter the diagnostic FIFO.
                # No backward, optimizer step or EMA update is performed.
                drain_teacher_key_pending(model)
                warmup_record["queue_sizes_after"] = {
                    name: int(getattr(model, name).size.item())
                    for name in ("teacher_key_queue_image", "teacher_key_queue_text",
                                 "teacher_key_q_queue_image", "teacher_key_q_queue_text")
                    if getattr(model, name, None) is not None}
                warmup_records.append(warmup_record)
                if (index + 1) % 8 == 0 or index + 1 == args.teacher_key_warmup:
                    print(json.dumps({"warmup": index + 1,
                                      "queue_sizes": warmup_record["queue_sizes_after"]}),
                          flush=True)
                del total, parts, stats, contrib, weighted
                restore_pending_state(model, before_pending)
                model.zero_grad(set_to_none=True)
                continue
            nonzero = {k: v for k, v in weighted.items()
                       if torch.is_tensor(v) and bool(v.detach().abs().sum() > 0)}
            unknown = sorted(set(k for k in nonzero if k not in GROUP_BY_LOSS))
            if unknown:
                raise RuntimeError(f"unknown nonzero loss groups; fail-closed: {unknown}")
            group_losses = defaultdict(list)
            for key, value in nonzero.items():
                group_losses[GROUP_BY_LOSS[key]].append(value)
            # Split recon/cross by query modality using the same gates as the
            # training loss assembly.  parts[*_img/*_txt] retain their graphs;
            # jepa_img/jepa_txt are detached in forward_losses and stay combined.
            from training.losses import curriculum_gates
            gates = curriculum_gates(args.step, args.total_steps, cfg)
            # Keep gate replay identical to the original diagnostic.
            image_gate = gates["anchor"] if cfg.anchor_modality == "image" else gates["new"]
            text_gate = gates["new"] if cfg.anchor_modality == "image" else gates["anchor"]
            if not args.no_modality_split and "recon" in group_losses:
                group_losses.pop("recon")
                group_losses["recon_image"].append(
                    parts["recon_img"] * cfg.recon_weight * image_gate)
                group_losses["recon_text"].append(
                    parts["recon_txt"] * cfg.recon_weight * text_gate)
            if not args.no_modality_split and "cross" in group_losses:
                group_losses.pop("cross")
                cross_txt_weight = (
                    cfg.cross_txt_weight if cfg.cross_txt_weight is not None
                    else cfg.cross_weight)
                group_losses["cross_image_query"].append(
                    parts["cross_img"] * cfg.cross_weight * image_gate)
                group_losses["cross_text_query"].append(
                    parts["cross_txt"] * cross_txt_weight * text_gate)
            vectors = {}
            block_vectors = defaultdict(dict)
            raw_norms = {}
            modality_norms = {}
            for group, tensors in sorted(group_losses.items()):
                loss = sum(tensors)
                grads = torch.autograd.grad(
                    loss, params, retain_graph=True, allow_unused=True)
                if all(g is None for g in grads):
                    raw_norms[group] = {"unused_on_core": True}
                    continue
                group_mod_sq = {}
                vecs, tensor_norms = flatten_named(rows, grads, group_mod_sq)
                modality_norms[group] = {
                    modality: value ** 0.5
                    for modality, value in group_mod_sq.items()}
                vectors[group] = vecs["all"]
                for block, vec in vecs.items():
                    if block != "all":
                        block_vectors[block][group] = vec
                raw_norms[group] = tensor_norms
            total_vec = torch.stack(list(vectors.values())).sum(0)
            tk_stats = {}
            for key in ("n", "keys", "pos", "neg", "energy_img", "energy_txt"):
                value = stats.get(f"teacher_key_contrast_{key}")
                if value is not None:
                    tk_stats[key] = float(value)
            backward_check = None
            if args.verify_total_backward and len(records) == 0:
                total.backward()
                actual_vecs, _ = flatten_named(rows, [p.grad for p in params])
                predicted = total_vec
                actual = actual_vecs["all"]
                residual = actual - predicted
                backward_check = {
                    "total_core_norm": float(actual.norm()),
                    "group_sum_core_norm": float(predicted.norm()),
                    "residual_norm": float(residual.norm()),
                    "relative_l2": float(residual.norm() / actual.norm().clamp_min(1e-12)),
                    "cosine_total_vs_group_sum": cosine(actual, predicted),
                }
                from training.train import build_param_groups, _grad_norms_by_param_group
                optimizer_groups = build_param_groups(model, 2e-4)
                group_norms = _grad_norms_by_param_group(type("Opt", (), {
                    "param_groups": optimizer_groups})())
                backward_check["optimizer_group_grad_norms"] = {
                    name: float(value) for name, value in group_norms.items()}
            if "teacher_key_contrast" in vectors:
                direction_vectors["teacher_key_contrast"].append(
                    vectors["teacher_key_contrast"])
            direction_vectors["total_core"].append(total_vec)
            sample = {
                "index": index - args.teacher_key_warmup,
                "data_index": index,
                "n_text_valid": int((ids != tok.pad_id).sum()),
                "teacher_key_stats": tk_stats,
                "total_backward_check": backward_check,
                "total_weighted_loss": float(total.detach()),
                "weighted_loss_values": {k: float(v.detach()) for k, v in nonzero.items()},
                "unused_on_core": sorted(
                    g for g, v in raw_norms.items()
                    if isinstance(v, dict) and v.get("unused_on_core")),
                "summary": summarize_vectors(vectors),
                "modality_grad_norm": modality_norms,
                "per_tensor_norm": raw_norms,
            }
            # Block-level aggregate cosine and norm; no full gradient vectors saved.
            block_summary = {}
            for block, brows in sorted(block_rows.items()):
                bsummary = summarize_vectors(block_vectors[block])
                block_summary[block] = {
                    "parameter_tensors": len(brows),
                    "parameter_numel": sum(r["param"].numel() for r in brows),
                    **bsummary,
                }
            sample["blocks"] = block_summary
            records.append(sample)
            print(json.dumps({
                "index": sample["index"],
                "loss": sample["total_weighted_loss"],
                "groups": sample["summary"]["group_norm"],
                "total_norm": sample["summary"]["total_norm"],
            }, ensure_ascii=False), flush=True)
            del total, parts, stats, contrib, weighted, nonzero, group_losses
            del vectors, block_vectors, raw_norms, modality_norms
            restore_pending_state(model, before_pending)
            model.zero_grad(set_to_none=True)
    finally:
        restore_teacher_key_state(model, teacher_state_initial)
        model.memory_bank = memory
        model.zero_grad(set_to_none=True)

    if args.teacher_key_warmup:
        final_sizes = warmup_records[-1]["queue_sizes_after"]
        for name in ("teacher_key_queue_image", "teacher_key_queue_text",
                     "teacher_key_q_queue_image", "teacher_key_q_queue_text"):
            if final_sizes.get(name, 0) < 32:
                raise SystemExit(
                    f"teacher-key warmup did not reach min_queue for {name}: "
                    f"{final_sizes.get(name)}; increase --teacher-key-warmup "
                    "(some samples may be unpaired)")

    # Aggregate only scalar summaries across samples.
    groups = sorted({g for r in records for g in r["summary"]["group_norm"]})
    aggregate = {}
    for group in groups:
        norms = [r["summary"]["group_norm"].get(group) for r in records]
        norms = [x for x in norms if x is not None]
        aggregate[group] = {
            "n_nonzero_samples": len(norms),
            "grad_norm_mean": sum(norms) / max(len(norms), 1),
            "grad_norm_min": min(norms) if norms else None,
            "grad_norm_max": max(norms) if norms else None,
            "cancellation_C_G_mean": sum(
                r["summary"]["cancellation_C_G"].get(group, 0.0) for r in records
            ) / max(len(records), 1),
        }
    pair_names = sorted({key for r in records for key in r["summary"]["cosine"]})
    modality_summary = {}
    for group in groups:
        for modality in ("image", "text", "shared"):
            vals = [r.get("modality_grad_norm", {}).get(group, {}).get(modality)
                    for r in records]
            vals = [x for x in vals if x is not None]
            if vals:
                modality_summary.setdefault(group, {})[modality] = {
                    "mean": sum(vals) / len(vals),
                    "min": min(vals), "max": max(vals), "n": len(vals)}
    cosine_summary = {}
    for pair in pair_names:
        vals = [r["summary"]["cosine"].get(pair) for r in records]
        vals = [v for v in vals if v is not None]
        if vals:
            cosine_summary[pair] = {
                "n": len(vals), "mean": sum(vals) / len(vals),
                "min": min(vals), "max": max(vals),
                "negative_count": sum(v < 0 for v in vals),
            }
    direction_summary = {}
    for group, vecs in direction_vectors.items():
        if not vecs:
            continue
        stack = torch.stack(vecs)
        mean_vec = stack.mean(0)
        pairwise = []
        for i in range(len(vecs)):
            for j in range(i + 1, len(vecs)):
                value = cosine(vecs[i], vecs[j])
                if value is not None:
                    pairwise.append(value)
        for g in (1, 4):
            if len(vecs) >= g:
                avg = stack[:g].mean(0)
                direction_summary[f"first_{g}_mean"] = direction_summary.get(
                    f"first_{g}_mean", {})
                direction_summary[f"first_{g}_mean"][group] = {
                    "norm": float(avg.norm()),
                    "mean_of_sample_norms": float(stack[:g].norm(dim=1).mean()),
                }
        direction_summary[group] = {
            "pairwise_cosine_mean": (sum(pairwise) / len(pairwise)
                                      if pairwise else None),
            "pairwise_cosine_min": min(pairwise) if pairwise else None,
            "pairwise_cosine_max": max(pairwise) if pairwise else None,
            "mean_direction_norm": float(mean_vec.norm()),
            "mean_direction_over_mean_sample_norm": (
                float(mean_vec.norm() / stack.norm(dim=1).mean().clamp_min(1e-12))),
        }
    payload = {
        "kind": args.label,
        "no_modality_split": bool(args.no_modality_split),
        "no_autocast": bool(args.no_autocast),
        "teacher_key_identity_override": bool(args.teacher_key_identity),
        "teacher_key_weight": args.teacher_key_weight,
        "teacher_key_warmup_requested": args.teacher_key_warmup,
        "teacher_key_warmup_records": warmup_records,
        "teacher_queue_sizes_initial": teacher_sizes_initial,
        "teacher_queue_sizes_before_measure": teacher_queue_sizes_before_measure,
        "teacher_queue_frozen_during_measure": bool(args.teacher_key_warmup),
        "teacher_global_proj_copy": proj_copy,
        "ckpt": args.ckpt, "step": blob.get("step"),
        "checkpoint_cfg": (
            raw_cfg if isinstance(raw_cfg, dict) else getattr(raw_cfg, "__dict__", {})),
        "optimizer": {
            "present": "optimizer" in blob and blob["optimizer"] is not None,
            "kind": "8bit Adam state1/state2/qmap/absmax; not decoded here",
            "adam_preprocess_applied": False,
        },
        "init_ckpt": args.init_ckpt,
        "manifest": args.manifest, "split": "train", "seed": args.seed,
        "skip": args.skip, "samples_requested": args.samples,
        "samples_used": len(records),
        "step_schedule": [args.step, args.total_steps],
        "curriculum_gate_replay": {
            "stage_event_verified": "p0h_s400 train/stage=3 at steps 398-400",
            "method": "curriculum_gates(step=400,total_steps=400,cfg); dynamic drift=None cannot delay past max_s1; PAC p=0.5",
            "anchor_gate": image_gate if cfg.anchor_modality == "image" else text_gate,
            "new_gate": text_gate if cfg.anchor_modality == "image" else image_gate,
            "pac_anchor_probability": 0.5,
            "note": "final-stage gates match p0h; this is not a replay of per-step drift history",
        },
        "core_parameter_tensors": len(rows),
        "core_parameter_numel": sum(r["param"].numel() for r in rows),
        "historical_parameter_drift_c66_to_p0h": drift,
        "aggregate": {"groups": aggregate, "cosine": cosine_summary,
                      "modality_grad_norm": modality_summary,
                      "cross_sample_direction": direction_summary},
        "records": records,
        "boundary": (
            "one current B=1 graph per sample; raw weighted gradients, not "
            "Adam updates or accumulated g=4 window; historical c66->p0h drift "
            "is cumulative and cannot be attributed to one current loss; "
            "read-only memory observe and restored pending tensors; "
            "optional teacher-key warmup performs forward/detached FIFO commits "
            "only, with all teacher-key buffers restored before exit; when warmup "
            "is used, the same warmup FIFO is frozen for every measured sample"),
    }
    out = Path(args.output)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n")
    print(json.dumps({"output": str(out), "samples": len(records),
                      "groups": aggregate, "cosine": cosine_summary},
                     ensure_ascii=False, indent=2), flush=True)


if __name__ == "__main__":
    main()
