#!/usr/bin/env python
"""Export existing cross-modal predictor outputs on fixed paired eval rows.

This runs the real ``forward_losses`` cross-prediction path with no optimizer,
gradient, EMA or persistent memory update.  ``model.predictor`` is called once
for the image-target prediction and once for the text-target prediction; the
call order and sequence-length contract are checked explicitly.

Only masked pooled rows are saved.  The resulting NPZ can be consumed by the
existing dual-teacher/ridge tools.  This is a representation diagnostic, not a
new objective or a proposal to train contrastively on predictor outputs.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from dev.common.ckpt import build_model, load_blob  # noqa: E402
from dev.common.eval_set import load_fixed_eval  # noqa: E402
from dev.probe_core_gradient_drift import (  # noqa: E402
    _ReadOnlyMemory,
    restore_pending_state,
    snapshot_pending_state,
)


def pool_prediction(output, valid):
    """Masked mean over [B,L,d]; B=1 for this probe."""
    if output.ndim != 3 or valid.shape != output.shape[:2]:
        raise ValueError("prediction/valid shape mismatch")
    weights = valid.to(output.dtype).unsqueeze(-1)
    count = weights.sum(dim=1).clamp_min(1.0)
    pooled = (output.float() * weights).sum(dim=1) / count
    return pooled, valid.sum(dim=1)


class PredictorCapture:
    """Collect only the two explicitly marked cross-prediction outputs."""

    def __init__(self):
        self.calls = []

    def __call__(self, direction, output, valid):
        if direction not in ("image", "text"):
            raise ValueError(direction)
        self.calls.append((direction, output.detach(), valid.detach().clone()))

    def pair(self, text_length):
        if [call[0] for call in self.calls] != ["image", "text"]:
            raise RuntimeError(
                f"expected image/text capture order, got {[c[0] for c in self.calls]}")
        _, image_pred, image_valid = self.calls[0]
        _, text_pred, text_valid = self.calls[1]
        if text_pred.shape[1] != text_length:
            raise RuntimeError("text predictor output length does not match text ids")
        if image_pred.shape[0] != 1 or text_pred.shape[0] != 1:
            raise RuntimeError("this exporter requires B=1")
        return image_pred, text_pred, image_valid, text_valid


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("ckpt")
    p.add_argument("--eval-pt", required=True)
    p.add_argument("--output", required=True)
    p.add_argument("--samples", type=int, default=512)
    p.add_argument("--skip", type=int, default=0)
    p.add_argument("--seed", type=int, default=123)
    p.add_argument("--step", type=int, required=True)
    p.add_argument("--total-steps", type=int, required=True)
    p.add_argument("--allow-gpu-memory-mib", type=int, default=2048)
    args = p.parse_args(argv)

    if not torch.cuda.is_available():
        raise SystemExit("predictor export requires CUDA")
    free, total = torch.cuda.mem_get_info()
    used = (total - free) / 2**20
    if used > args.allow_gpu_memory_mib:
        raise SystemExit(f"REFUSE_GPU_BUSY used_MiB={used:.0f}")
    device = torch.device("cuda")
    torch.manual_seed(args.seed)
    blob = load_blob(args.ckpt)
    cfg, tok, model = build_model(blob, device, eval_mode=True)
    query_mode = str(getattr(cfg, "cross_pred_query_mode", "legacy"))
    if query_mode != "legacy":
        raise SystemExit(
            f"unsupported cross_pred_query_mode={query_mode}; need explicit target masks")
    if bool(getattr(cfg, "good_view_enabled", False)):
        raise SystemExit("good-view target-valid semantics require a separate exporter")
    if not bool(getattr(cfg, "cross_mask", False)):
        raise SystemExit("cross_mask=False: no cross-prediction outputs to export")

    # Match training-forward mask semantics while keeping dropout disabled.
    model.train()
    for module in model.modules():
        if isinstance(module, (torch.nn.Dropout, torch.nn.LayerNorm)):
            module.eval()
    model.float()
    images, ids_all, _captions, eval_meta = load_fixed_eval(args.eval_pt)
    n = min(args.samples, images.size(0) - args.skip)
    if n <= 0:
        raise SystemExit("no eval rows in requested window")
    memory = model.memory_bank
    model.memory_bank = _ReadOnlyMemory(memory)
    image_rows, text_rows, valid_tokens = [], [], []
    from training.losses import forward_losses, maybe_autocast
    try:
        for index in range(n):
            row = args.skip + index
            image = images[row].float().div(255.0).unsqueeze(0).to(device)
            ids = ids_all[row].clone().unsqueeze(0).to(device)
            before = snapshot_pending_state(model)
            capture = PredictorCapture()
            try:
                with torch.no_grad(), maybe_autocast(device):
                    forward_losses(
                        model, image, ids, tok.pad_id, tok.mask_id,
                        step=args.step, total_steps=args.total_steps,
                        diagnostics=False, _predictor_capture=capture)
                pred_i, pred_t, image_valid, text_valid = capture.pair(ids.size(1))
                pi, ni = pool_prediction(pred_i, image_valid)
                pt, nt = pool_prediction(pred_t, text_valid)
                image_rows.append(pi.squeeze(0).float().cpu().numpy())
                text_rows.append(pt.squeeze(0).float().cpu().numpy())
                valid_tokens.append({
                    "image": int(ni.item()), "text": int(nt.item()),
                    "image_sequence_length": int(pred_i.size(1)),
                    "text_sequence_length": int(pred_t.size(1)),
                })
            finally:
                restore_pending_state(model, before)
            if (index + 1) % 32 == 0 or index + 1 == n:
                print(f"exported {index + 1}/{n}", flush=True)
    finally:
        model.memory_bank = memory

    ckpt_path = Path(args.ckpt)
    eval_path = Path(args.eval_pt)
    metadata = {
        "format": "predictor-pooled-pairs/v1",
        "n": n,
        "row_indices": list(range(args.skip, args.skip + n)),
        "skip": args.skip,
        "seed": args.seed,
        "step": args.step,
        "total_steps": args.total_steps,
        "ckpt": str(ckpt_path),
        "ckpt_step": int(blob.get("step") or 0),
        "ckpt_sha256": hashlib.sha256(ckpt_path.read_bytes()).hexdigest(),
        "eval_pt": str(eval_path),
        "eval_pt_sha256": hashlib.sha256(eval_path.read_bytes()).hexdigest(),
        "eval_meta": eval_meta,
        "pooling": "pred_i=image-target predictor output, all image positions; "
                   "pred_t=text-target predictor output, ids!=pad; legacy target-valid",
        "query_mode": query_mode,
        "good_view_enabled": False,
        "memory": "read-only wrapper; pending rows restored; no optimizer/EMA/ckpt write",
        "valid_tokens": valid_tokens,
        "boundary": "Predictor outputs are conditioned on masked target query and source "
                    "context; they are not clean encoder Z, direct decoder use, MI or proof "
                    "that a contrastive objective will improve content geometry.",
    }
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        output,
        metadata=json.dumps(metadata),
        image_source=np.asarray(image_rows, dtype=np.float32),
        text_source=np.asarray(text_rows, dtype=np.float32))
    print(json.dumps({"output": str(output), "n": n,
                      "dim": int(image_rows[0].shape[0])}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
