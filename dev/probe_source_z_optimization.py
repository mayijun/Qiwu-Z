#!/usr/bin/env python3
"""C383: optimize image-source Z directly against text CE with frozen weights.

This is a local accessibility/oracle diagnostic, NOT a training method.  The
image encoder, reader and text decoder are frozen; only one sample's source
delta is optimized.  A positive result means the decoder has a useful local
source Jacobian.  It does not show that an encoder can infer the same delta
from pixels, nor that optimization generalizes.

For each epsilon, delta is projected to ||delta||_2 <= epsilon * ||Z0||_2 over
valid source rows.  A random direction with the SAME achieved norm controls for
generic source perturbation.  We also score the optimized source on the next
caption to detect nonspecific CE improvements.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from dev.common.ckpt import build_model, load_blob, step_of, text_content_mask  # noqa: E402
from dev.common.eval_set import load_fixed_eval  # noqa: E402
from dev.probe_crossmodal_source import apply_query_mask, paired_bootstrap  # noqa: E402
from training.losses import text_reconstruction_loss  # noqa: E402


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("ckpt")
    ap.add_argument("--eval-pt", required=True)
    ap.add_argument("--output", required=True)
    ap.add_argument("--samples", type=int, default=8)
    ap.add_argument("--steps", type=int, default=15)
    ap.add_argument("--eps", default="0.1,1.0")
    ap.add_argument("--target-mask", choices=("all_valid", "content", "rare"),
                    default="all_valid", help="C385: CE positions; rare=top half by fixed unigram IDF among content positions")
    ap.add_argument("--idf-rows", type=int, default=200,
                    help="rows used to estimate transductive unigram IDF for target-mask=rare")
    ap.add_argument("--lr", type=float, default=0.01)
    ap.add_argument("--cf-lambda", type=float, default=1.0,
                    help=">0 adds logistic ranking softplus(m+own-other) in a second optimization arm")
    ap.add_argument("--cf-margin", type=float, default=0.1)
    ap.add_argument("--infonce-n", type=int, default=0,
                    help="if >0, run N-image x N-caption InfoNCE oracle instead of pair loop")
    ap.add_argument("--infonce-tau", type=float, default=1.0)
    ap.add_argument("--bootstrap", type=int, default=2000)
    ap.add_argument("--seed", type=int, default=383)
    ap.add_argument("--device", default="cuda")
    args = ap.parse_args()
    device = torch.device(args.device)
    images, ids_all, _caps, eval_meta = load_fixed_eval(args.eval_pt)
    blob = load_blob(args.ckpt)
    cfg, tok, model = build_model(blob, device, strict=False, eval_mode=True)
    for p in model.parameters():
        p.requires_grad_(False)
    pad = int(tok.pad_id)
    mask_id = int(tok.mask_id)
    dtype = next(model.image_online.parameters()).dtype
    eps_values = [float(x) for x in args.eps.split(",") if x]
    # Fixed unigram document frequency over the first idf_rows captions.  IDF
    # is a token-only prior and never uses images or model predictions.
    idf = None
    if args.target_mask == "rare":
        df = {}
        n_df = 0
        for ids_row in ids_all[:args.idf_rows]:
            valid_row = ids_row != pad
            content_row = text_content_mask(ids_row.unsqueeze(0), tok, pad)[0]
            toks = set(int(x) for x in ids_row[valid_row & content_row].tolist())
            if toks:
                n_df += 1
                for t in toks:
                    df[t] = df.get(t, 0) + 1
        idf = {t: float(__import__("math").log((n_df + 1) / (c + 0.5)))
               for t, c in df.items()}
    rows = []

    def score(source_z, source_valid, query_z, target_ids, target_valid, loss_valid):
        # Same two-stage protocol as probe_crossmodal_source.P:
        # text query -> cross-modal reader -> text decoder/LM head.
        z = model.txt_from_img(query_z, source_z, q_valid=target_valid,
                               source_valid=source_valid)
        loss, _logits, _mask = text_reconstruction_loss(
            model.text_decoder, z, target_ids, pad, source_is_text=False,
            valid=target_valid, loss_valid=loss_valid, decoder_input_float=True)
        return loss

    for i in range(args.samples):
        j = i
        if j + 1 >= images.size(0):
            break
        img = images[j].float().div(255).unsqueeze(0).to(device=device, dtype=dtype)
        own_ids = ids_all[j].long().unsqueeze(0).to(device)
        other_ids = ids_all[j + 1].long().unsqueeze(0).to(device)
        valid = own_ids != pad
        content = text_content_mask(own_ids, tok, pad)
        if args.target_mask == "content":
            loss_valid = valid & content
        elif args.target_mask == "rare":
            scores = torch.zeros_like(own_ids, dtype=torch.float32)
            for pos, token in enumerate(own_ids[0].tolist()):
                if bool(content[0, pos]):
                    scores[0, pos] = idf.get(int(token), 0.0)
            n_keep = max(1, int(content.sum().item() + 1) // 2)
            flat = scores.masked_fill(~content, -1e9).flatten()
            keep = torch.topk(flat, k=min(n_keep, flat.numel())).indices
            rare = torch.zeros_like(valid)
            rare.flatten()[keep] = True
            loss_valid = valid & content & rare
        else:
            loss_valid = valid
        # All valid positions are query-masked in every arm; loss_valid only
        # selects which positions contribute CE.  Passing loss_valid here
        # would leave non-scored answer tokens visible to the bidirectional
        # decoder and invalidate the content/rare comparison.
        query = apply_query_mask(own_ids, content, pad, mask_id, "all_valid",
                                 loss_mask=valid)
        with torch.no_grad():
            z0, sv = model.image_online(img)
            qz, _ = model.text_online(query, pad_id=pad)
            other_valid = other_ids != pad
            other_content = text_content_mask(other_ids, tok, pad)
            other_query = apply_query_mask(other_ids, other_content, pad, mask_id,
                                           "all_valid", loss_mask=other_valid)
            other_qz, _ = model.text_online(other_query, pad_id=pad)
            other_z, other_sv = model.image_online(
                images[j + 1].float().div(255).unsqueeze(0).to(device=device, dtype=dtype))
        if not bool(loss_valid.any()) or not bool(other_valid.any()):
            continue
        z0f = z0.detach().float()
        # Norm only over valid source rows; padding rows are masked in reader.
        base_norm = z0f[sv].norm().clamp_min(1e-8)
        base_ce = float(score(z0, sv, qz, own_ids, valid, loss_valid).detach())
        other_ce = float(score(other_z, other_sv, qz, own_ids, valid, loss_valid).detach())
        wrong_before = float(score(z0, sv, other_qz, other_ids,
                                   other_valid, other_valid).detach())
        row = {"index": i, "own_before": base_ce, "other_before": other_ce,
               "wrong_caption_before": wrong_before}
        # First-order specificity of the frozen decoder at Z0.  High cosine /
        # cos^2 means own and mismatched captions ask for largely the same
        # generic source change; it does not prove the residual is useless.
        zg = z0.detach().requires_grad_(True)
        own_grad_loss = score(zg, sv, qz, own_ids, valid, loss_valid)
        g_own = torch.autograd.grad(own_grad_loss, zg)[0].detach().float()
        other_grad_loss = score(zg, sv, other_qz, other_ids, other_valid, other_valid)
        g_other = torch.autograd.grad(other_grad_loss, zg)[0].detach().float()
        go = g_own[sv]
        gt = g_other[sv]
        cos = float(F.cosine_similarity(go.flatten(), gt.flatten(), dim=0, eps=1e-12))
        row["gradient_specificity"] = {
            "own_other_cosine": cos,
            "shared_energy_fraction_cos2": cos * cos,
            "own_grad_norm": float(go.norm()),
            "other_grad_norm": float(gt.norm()),
            "relative_gradient_norm_other_over_own": float(gt.norm() / go.norm().clamp_min(1e-12)),
            "boundary": "local first-order alignment of own and next-caption CE gradients; not MI or semantic specificity",
        }
        gen = torch.Generator(device=device).manual_seed(args.seed + i)
        for eps in eps_values:
            max_norm = eps * base_norm
            for objective in ("own", "ranking"):
                if objective == "ranking" and args.cf_lambda <= 0:
                    continue
                delta = torch.zeros_like(z0f, requires_grad=True)
                opt = torch.optim.Adam([delta], lr=args.lr)
                for _ in range(args.steps):
                    opt.zero_grad(set_to_none=True)
                    z = (z0f + delta).to(dtype)
                    own_loss = score(z, sv, qz, own_ids, valid, loss_valid)
                    if objective == "ranking":
                        wrong_loss = score(z, sv, other_qz, other_ids,
                                           other_valid, other_valid)
                        ranking = F.softplus(args.cf_margin + own_loss - wrong_loss)
                        loss = own_loss + args.cf_lambda * ranking
                    else:
                        loss = own_loss
                    loss.backward()
                    opt.step()
                    with torch.no_grad():
                        dn = delta.norm().clamp_min(1e-12)
                        if dn > max_norm:
                            delta.mul_(max_norm / dn)
                with torch.no_grad():
                    achieved = float(delta.norm() / base_norm)
                    z_opt = (z0f + delta).to(dtype)
                    own_after = float(score(z_opt, sv, qz, own_ids, valid, loss_valid))
                    # Same optimized source, wrong caption query/target.
                    cross_caption = float(score(z_opt, sv, other_qz, other_ids,
                                                 other_valid, other_valid))
                    direction = torch.randn(z0f.shape, generator=gen, device=device)
                    direction = direction / direction.norm().clamp_min(1e-8) * delta.norm()
                    z_rand = (z0f + direction).to(dtype)
                    rand_ce = float(score(z_rand, sv, qz, own_ids, valid, loss_valid))
                row[f"eps{eps:g}_{objective}"] = {
                    "objective": objective,
                    "achieved_relative_norm": achieved,
                    "own_after": own_after,
                    "delta_own": own_after - base_ce,
                    "wrong_caption_after": cross_caption,
                    "wrong_caption_change": cross_caption - wrong_before,
                    "wrong_minus_own_after": cross_caption - own_after,
                    "random_direction_ce": rand_ce,
                    "random_minus_before": rand_ce - base_ce,
                    "optimized_minus_random": own_after - rand_ce,
                }
        rows.append(row)
        print(json.dumps(row), flush=True)

    out = {
        "schema": "source-z-optimization/v1",
        "ckpt": str(args.ckpt), "step": step_of(blob),
        "eval_pt": str(args.eval_pt),
        "eval_sha256": hashlib.sha256(Path(args.eval_pt).read_bytes()).hexdigest(),
        "eval_meta": eval_meta,
        "protocol": "all-valid text query/target; frozen weights; per-sample Adam on source delta; global L2 trust region",
        "boundary": "Oracle/local Jacobian only. Optimized Z contains target information by construction; no encoder feasibility, generalization, semantic alignment or generation claim.",
        "samples": len(rows), "steps": args.steps, "lr": args.lr,
        "records": rows, "summary": {},
    }
    if rows:
        gs = [r["gradient_specificity"] for r in rows]
        out["summary"]["gradient_specificity"] = {
            "mean_own_other_cosine": sum(x["own_other_cosine"] for x in gs) / len(gs),
            "mean_cos2_shared_energy_fraction": sum(x["shared_energy_fraction_cos2"] for x in gs) / len(gs),
            "mean_other_over_own_grad_norm": sum(x["relative_gradient_norm_other_over_own"] for x in gs) / len(gs),
        }
    for eps in eps_values:
        for objective in ("own", "ranking"):
            key = f"eps{eps:g}_{objective}"
            if not rows or key not in rows[0]:
                continue
            for field in ("delta_own", "random_minus_before", "optimized_minus_random",
                          "wrong_caption_change", "wrong_minus_own_after"):
                vals = [r[key][field] for r in rows]
                if not vals:
                    continue
                # Direct mean/CI on per-row changes; no paired before/after
                # resampling is needed because each value is already a delta.
                import numpy as np
                v = np.asarray(vals)
                rng = np.random.default_rng(args.seed + 100 + int(eps * 10))
                boots = np.array([v[rng.integers(0, len(v), len(v))].mean()
                                  for _ in range(args.bootstrap)])
                out["summary"][f"{key}_{field}"] = {
                    "n": len(vals), "mean": float(v.mean()),
                    "ci95": [float(x) for x in np.quantile(boots, [.025, .975])],
                }
    Path(args.output).parent.mkdir(parents=True, exist_ok=True)
    Path(args.output).write_text(json.dumps(out, indent=2), encoding="utf-8")
    print("SUMMARY", json.dumps(out["summary"], indent=2))


if __name__ == "__main__":
    main()
