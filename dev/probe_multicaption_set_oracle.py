#!/usr/bin/env python3
"""C384: grouped multi-caption source-Z oracle (frozen model).

COCO eval rows are five captions per image.  Unlike C383's row-wise 8x8 matrix,
captions from the same image are LEGAL alternatives, not negatives.

For each of G image groups, captions are split into train references (first 3
by fixed order) and held-out references (last 2).  We compare direct source-Z
optimization under:

- single: CE to train caption 0;
- multi_mean: mean CE over the 3 train references;
- multi_lse: -log mean exp(-CE_j/tau) over train references, i.e. a finite
  multi-reference mixture surrogate.

Evaluation reports train and held-out same-image CE and cross-image CE.  This
is an oracle local-accessibility probe, not a production loss, full caption
distribution estimate, encoder feasibility result or semantic proof.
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
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from dev.common.ckpt import build_model, load_blob, step_of, text_content_mask  # noqa: E402
from dev.common.eval_set import load_fixed_eval  # noqa: E402
from dev.probe_crossmodal_source import apply_query_mask  # noqa: E402
from training.losses import text_reconstruction_loss  # noqa: E402


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("ckpt")
    ap.add_argument("--eval-pt", required=True, help="raw 1000-row COCO eval package with 5 rows/image")
    ap.add_argument("--output", required=True)
    ap.add_argument("--groups", type=int, default=8)
    ap.add_argument("--captions-per-image", type=int, default=5)
    ap.add_argument("--train-refs", type=int, default=3)
    ap.add_argument("--steps", type=int, default=15)
    ap.add_argument("--eps", type=float, default=.1)
    ap.add_argument("--lr", type=float, default=.01)
    ap.add_argument("--tau", type=float, default=1.0)
    ap.add_argument("--random-refs", action="store_true",
                    help="control: assign three other-image train references to each source")
    ap.add_argument("--seed", type=int, default=384)
    ap.add_argument("--device", default="cuda")
    args = ap.parse_args()
    device = torch.device(args.device)
    images, ids_all, caps, eval_meta = load_fixed_eval(args.eval_pt)
    cpi = args.captions_per_image
    if images.size(0) < args.groups * cpi:
        raise SystemExit("not enough rows for requested contiguous image groups")
    # Verify contiguous groups are actually the same image when raw bytes/path
    # metadata is available; otherwise rely on the explicitly generated order.
    blob = load_blob(args.ckpt)
    cfg, tok, model = build_model(blob, device, strict=False, eval_mode=True)
    for p in model.parameters():
        p.requires_grad_(False)
    pad, mask_id = int(tok.pad_id), int(tok.mask_id)
    dtype = next(model.image_online.parameters()).dtype
    groups = []
    for g in range(args.groups):
        start = g * cpi
        if start + cpi > images.size(0):
            raise SystemExit(f"incomplete group {g}")
        for k in range(1, cpi):
            if not torch.equal(images[start], images[start + k]):
                raise SystemExit(
                    f"group {g} caption {k} image differs; eval rows are not contiguous same-image groups")
        img = images[start].float().div(255).unsqueeze(0).to(device=device, dtype=dtype)
        with torch.no_grad():
            z, sv = model.image_online(img)
        entries = []
        for k in range(cpi):
            ids = ids_all[start + k].long().unsqueeze(0).to(device)
            valid = ids != pad
            content = text_content_mask(ids, tok, pad)
            query = apply_query_mask(ids, content, pad, mask_id, "all_valid", loss_mask=valid)
            with torch.no_grad():
                qz, _ = model.text_online(query, pad_id=pad)
            entries.append({"ids": ids[0], "valid": valid[0], "qz": qz[0].detach(),
                            "caption": caps[start + k] if start + k < len(caps) else ""})
        groups.append({"z": z[0].detach(), "sv": sv[0], "entries": entries,
                       "source_row": start})

    def ce(g, source, h, caption_index):
        # g owns the image source/mask; h owns the text query and targets.
        e = groups[h]["entries"][caption_index]
        valid = e["valid"].unsqueeze(0)
        z = model.txt_from_img(e["qz"].unsqueeze(0), source.unsqueeze(0),
                               q_valid=valid, source_valid=groups[g]["sv"].unsqueeze(0))
        loss, _logits, _mask = text_reconstruction_loss(
            model.text_decoder, z, e["ids"].unsqueeze(0), pad, source_is_text=False,
            valid=valid, loss_valid=valid, decoder_input_float=True)
        return loss

    def all_ce(zs):
        # [G,G,K]: source image g, query/caption group h, caption k.
        return torch.stack([
            torch.stack([torch.stack([ce(g, zs[g], h, k) for k in range(cpi)])
                         for h in range(args.groups)])
            for g in range(args.groups)
        ])

    with torch.no_grad():
        ce0 = all_ce([x["z"] for x in groups])
    train_idx = list(range(args.train_refs))
    held_idx = list(range(args.train_refs, cpi))
    base_norms = torch.stack([x["z"][x["sv"]].norm() for x in groups])
    results = {"schema": "multicaption-set-oracle/v1", "ckpt": str(args.ckpt),
               "step": step_of(blob), "eval_pt": str(args.eval_pt),
               "eval_sha256": hashlib.sha256(Path(args.eval_pt).read_bytes()).hexdigest(),
               "eval_meta": eval_meta, "groups": args.groups,
               "captions_per_image": cpi, "train_refs": train_idx,
               "held_refs": held_idx, "steps": args.steps, "eps": args.eps,
               "lr": args.lr, "tau": args.tau,
               "boundary": "Finite 3-train/2-held caption references; oracle Z optimization uses train captions only; no full-distribution, encoder-feasibility or generalization claim.",
               "arms": {}}

    def metrics(mat):
        # mat[g,h,k], own h=g; cross h!=g.
        own_train = torch.stack([mat[g, g, train_idx].mean() for g in range(args.groups)])
        own_held = torch.stack([mat[g, g, held_idx].mean() for g in range(args.groups)])
        cross = []
        for g in range(args.groups):
            for h in range(args.groups):
                if h != g:
                    cross.append(mat[g, h].mean())
        cross_t = torch.stack(cross)
        # Image-group retrieval: score h by mean CE over all five references.
        group_scores = mat.mean(dim=2)  # [source g, candidate image h]
        top1 = (group_scores.argmin(dim=1) == torch.arange(args.groups, device=device)).float().mean()
        other = (group_scores.sum(1) - group_scores.diag()) / (args.groups - 1)
        return {"own_train_mean": float(own_train.mean()),
                "own_held_mean": float(own_held.mean()),
                "cross_image_caption_mean": float(cross_t.mean()),
                "other_minus_own_train": float((other - own_train).mean()),
                "group_top1": float(top1),
                "per_group_own_train": own_train.detach().cpu().tolist(),
                "per_group_own_held": own_held.detach().cpu().tolist()}

    ref_groups = list(range(args.groups))
    if args.random_refs:
        # Fixed derangement across source groups; each source sees three train
        # captions from another image, while evaluation remains its own group.
        shift = 1 + (args.seed % max(1, args.groups - 1))
        ref_groups = [(g + shift) % args.groups for g in range(args.groups)]
        if any(h == g for g, h in enumerate(ref_groups)):
            raise SystemExit("random reference assignment contains self")
    results["reference_groups"] = ref_groups
    results["before"] = metrics(ce0)
    for objective in ("multi_mean",) if args.random_refs else ("single", "multi_mean", "multi_lse"):
        deltas = [torch.zeros_like(x["z"], requires_grad=True) for x in groups]
        opt = torch.optim.Adam(deltas, lr=args.lr)
        history = []
        for step in range(args.steps):
            opt.zero_grad(set_to_none=True)
            zs = [x["z"] + d for x, d in zip(groups, deltas)]
            # Only same-image train references enter the objective. Cross-image
            # negatives are deliberately absent in all three arms.
            losses = []
            for g in range(args.groups):
                h = ref_groups[g]
                vals = torch.stack([ce(g, zs[g], h, k) for k in train_idx])
                if objective == "single":
                    losses.append(vals[0])
                elif objective == "multi_mean":
                    losses.append(vals.mean())
                else:
                    losses.append(-torch.logsumexp(-vals / args.tau, dim=0) * args.tau
                                  + np.log(len(train_idx)) * args.tau)
            loss = torch.stack(losses).mean()
            loss.backward()
            opt.step()
            with torch.no_grad():
                for d, norm in zip(deltas, base_norms):
                    max_norm = args.eps * norm
                    dn = d.norm().clamp_min(1e-12)
                    if dn > max_norm:
                        d.mul_(max_norm / dn)
            history.append(float(loss.detach()))
        with torch.no_grad():
            mat = all_ce([x["z"] + d for x, d in zip(groups, deltas)])
        results["arms"][objective] = metrics(mat)
        results["arms"][objective]["history"] = history
        results["arms"][objective]["delta_norm_over_base"] = [
            float(d.norm() / n) for d, n in zip(deltas, base_norms)]
        print(objective, json.dumps({k: v for k, v in results["arms"][objective].items()
                                     if not k.startswith("per_group") and k != "history"}), flush=True)
    Path(args.output).parent.mkdir(parents=True, exist_ok=True)
    Path(args.output).write_text(json.dumps(results, indent=2), encoding="utf-8")
    print("BEFORE", json.dumps({k: v for k, v in results["before"].items()
                                if not k.startswith("per_group")}), flush=True)


if __name__ == "__main__":
    main()
