#!/usr/bin/env python3
"""C383: N-image x N-caption CE InfoNCE direct-source-Z oracle.

Frozen model weights; optimize one delta per image against the full matrix of
cross-modal text CE.  Caption j is the correct target for image/source i.
Loss = mean_i CE_ii + lambda * row-InfoNCE(-CE_ij/tau).  The own-CE term keeps
the oracle from improving ranking merely by making all wrong captions worse.

This is a local accessibility test with target captions available to the
oracle.  It is not an encoder training method, retrieval generalization proof,
or semantic-alignment certificate.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from dev.common.ckpt import build_model, load_blob, step_of, text_content_mask  # noqa: E402
from dev.common.eval_set import load_fixed_eval  # noqa: E402
from dev.probe_crossmodal_source import apply_query_mask  # noqa: E402
from training.losses import text_reconstruction_loss  # noqa: E402


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("ckpt")
    ap.add_argument("--eval-pt", required=True)
    ap.add_argument("--output", required=True)
    ap.add_argument("--n", type=int, default=8)
    ap.add_argument("--steps", type=int, default=15)
    ap.add_argument("--eps", type=float, default=0.1)
    ap.add_argument("--lr", type=float, default=0.01)
    ap.add_argument("--lambda-nce", type=float, default=1.0)
    ap.add_argument("--tau", type=float, default=1.0)
    ap.add_argument("--seed", type=int, default=383)
    ap.add_argument("--device", default="cuda")
    args = ap.parse_args()
    device = torch.device(args.device)
    images, ids_all, _caps, eval_meta = load_fixed_eval(args.eval_pt)
    n = min(args.n, images.size(0))
    blob = load_blob(args.ckpt)
    cfg, tok, model = build_model(blob, device, strict=False, eval_mode=True)
    for p in model.parameters():
        p.requires_grad_(False)
    pad, mask_id = int(tok.pad_id), int(tok.mask_id)
    dtype = next(model.image_online.parameters()).dtype

    sources, source_valid, qzs, target_ids, target_valid = [], [], [], [], []
    for i in range(n):
        img = images[i].float().div(255).unsqueeze(0).to(device=device, dtype=dtype)
        ids = ids_all[i].long().unsqueeze(0).to(device)
        valid = ids != pad
        content = text_content_mask(ids, tok, pad)
        query = apply_query_mask(ids, content, pad, mask_id, "all_valid", loss_mask=valid)
        with torch.no_grad():
            z, sv = model.image_online(img)
            qz, _ = model.text_online(query, pad_id=pad)
        sources.append(z[0].detach())
        source_valid.append(sv[0])
        qzs.append(qz[0].detach())
        target_ids.append(ids[0])
        target_valid.append(valid[0])

    def ce_one(i, j, source):
        sv = source_valid[i].unsqueeze(0)
        qz = qzs[j].unsqueeze(0)
        ids = target_ids[j].unsqueeze(0)
        valid = target_valid[j].unsqueeze(0)
        z = model.txt_from_img(qz, source.unsqueeze(0), q_valid=valid, source_valid=sv)
        loss, _logits, _mask = text_reconstruction_loss(
            model.text_decoder, z, ids, pad, source_is_text=False,
            valid=valid, loss_valid=valid, decoder_input_float=True)
        return loss

    def matrix(sources):
        return torch.stack([torch.stack([ce_one(i, j, sources[i]) for j in range(n)])
                            for i in range(n)])

    with torch.no_grad():
        ce0 = matrix(sources)
    base_norms = torch.stack([z[sv].norm() for z, sv in zip(sources, source_valid)])
    deltas = [torch.zeros_like(z, requires_grad=True) for z in sources]
    opt = torch.optim.Adam(deltas, lr=args.lr)
    history = []
    for step in range(args.steps):
        opt.zero_grad(set_to_none=True)
        current = [z + d for z, d in zip(sources, deltas)]
        ce = matrix(current)
        own = ce.diag().mean()
        nce = F.cross_entropy(-ce / args.tau, torch.arange(n, device=device))
        loss = own + args.lambda_nce * nce
        loss.backward()
        opt.step()
        with torch.no_grad():
            for d, norm in zip(deltas, base_norms):
                max_norm = args.eps * norm
                dn = d.norm().clamp_min(1e-12)
                if dn > max_norm:
                    d.mul_(max_norm / dn)
        history.append({"step": step + 1, "loss": float(loss.detach()),
                        "own_ce": float(own.detach()), "nce": float(nce.detach())})
        print(history[-1], flush=True)

    with torch.no_grad():
        ce1 = matrix([z + d for z, d in zip(sources, deltas)])
    top1_0 = (ce0.argmin(1) == torch.arange(n, device=device)).float().mean().item()
    top1_1 = (ce1.argmin(1) == torch.arange(n, device=device)).float().mean().item()
    own0 = ce0.diag()
    own1 = ce1.diag()
    other0 = (ce0.sum(1) - own0) / (n - 1)
    other1 = (ce1.sum(1) - own1) / (n - 1)
    result = {
        "schema": "source-z-infonce/v1", "ckpt": str(args.ckpt), "step": step_of(blob),
        "eval_pt": str(args.eval_pt), "eval_sha256": hashlib.sha256(Path(args.eval_pt).read_bytes()).hexdigest(),
        "eval_meta": eval_meta, "n": n, "steps": args.steps, "eps": args.eps,
        "lr": args.lr, "lambda_nce": args.lambda_nce, "tau": args.tau,
        "protocol": "all-valid CE matrix; per-row source delta; own CE + row InfoNCE(-CE/tau); global per-image L2 trust region",
        "boundary": "Oracle only: target captions used to construct optimized Z; no encoder feasibility, held-out generalization or semantic-alignment claim. N=8 candidate top1 is descriptive.",
        "before": {"ce": ce0.float().cpu().tolist(), "own_mean": float(own0.mean()),
                   "other_mean": float(other0.mean()), "gap_other_minus_own": float((other0-own0).mean()),
                   "top1": top1_0},
        "after": {"ce": ce1.float().cpu().tolist(), "own_mean": float(own1.mean()),
                  "other_mean": float(other1.mean()), "gap_other_minus_own": float((other1-own1).mean()),
                  "top1": top1_1},
        "per_row": [{"i": i, "own_before": float(own0[i]), "own_after": float(own1[i]),
                     "other_before": float(other0[i]), "other_after": float(other1[i]),
                     "gap_before": float(other0[i]-own0[i]), "gap_after": float(other1[i]-own1[i]),
                     "delta_norm_over_base": float(deltas[i].norm()/base_norms[i])}
                    for i in range(n)],
        "history": history,
    }
    Path(args.output).parent.mkdir(parents=True, exist_ok=True)
    Path(args.output).write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps({k: result[k] for k in ("before", "after")}, indent=2))


if __name__ == "__main__":
    main()
