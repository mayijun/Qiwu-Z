#!/usr/bin/env python3
"""Frozen-anchor cross-sample ranking probe for pooled/token image Z (read-only).

DEV §2.2.114's token logsumexp objective has no class-denominator by itself.
Training loss or within-caption coverage can therefore improve while every
image emits the same "covers every word" token set.  This probe evaluates the
missing cross-sample question: does word c's score rank this image above other
images?

For each fixed eval row it computes, under one frozen text-anchor matrix W:

- ``pooled``: cosine(W, mean_valid(z_j));
- ``token_lse``: logsumexp_j cosine(W, z_j) / tau;
- ``token_max``: max_j cosine(W, z_j) / tau;
- the same token aggregators after per-image token centering.

Primary summaries are macro word average precision (AP across images), AP /
prevalence, first-word top-1 (C315 protocol), any-present top-1, prediction
max-share, and row-permutation null for macro AP.  Per-row scores/labels are
saved in a companion .pt for paired bootstrap across checkpoints.

This is a coarse 166-word semantic-quotient probe, not instance retrieval,
region grounding, MI, open-vocabulary understanding, or decoder use.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import sys
from pathlib import Path

import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from dev.common.ckpt import build_model, load_blob, step_of  # noqa: E402
from dev.common.eval_set import load_fixed_eval  # noqa: E402
from model.shared_concept import concept_labels, masked_mean  # noqa: E402


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("ckpt")
    p.add_argument("--eval-pt", required=True)
    p.add_argument("--lexicon", required=True)
    p.add_argument("--anchor", required=True)
    p.add_argument("--output", required=True)
    p.add_argument("--skip", type=int, default=0)
    p.add_argument("--samples", type=int, default=512)
    p.add_argument("--batch-size", type=int, default=4)
    p.add_argument("--null-reps", type=int, default=100)
    p.add_argument("--min-positives", type=int, default=5)
    p.add_argument("--seed", type=int, default=377)
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    return p.parse_args(argv)


def average_precision(scores: torch.Tensor, labels: torch.Tensor) -> float | None:
    """Binary AP over rows; labels must contain both 0 and 1 for a defined value."""
    y = labels.double()
    npos = float(y.sum())
    if npos <= 0 or npos >= y.numel():
        return None
    order = torch.argsort(scores, descending=True, stable=True)
    sorted_y = y[order]
    tp = sorted_y.cumsum(0)
    denom = torch.arange(1, y.numel() + 1, dtype=torch.float64)
    precision = tp / denom
    return float((precision * sorted_y).sum() / npos)


def macro_ap(scores: torch.Tensor, present: torch.Tensor, rows: torch.Tensor,
             min_positives: int) -> dict:
    s = scores[rows].float()
    y = present[rows].bool()
    vals, classes, prevalence = [], [], []
    for c in range(y.size(1)):
        labels = y[:, c]
        npos = int(labels.sum())
        if npos < int(min_positives) or npos >= labels.numel():
            continue
        ap = average_precision(s[:, c], labels)
        if ap is None:
            continue
        vals.append(ap)
        classes.append(c)
        prevalence.append(npos / labels.numel())
    if not vals:
        return {"valid": False, "macro_ap": None, "classes": 0}
    macro = sum(vals) / len(vals)
    prev = sum(prevalence) / len(prevalence)
    return {
        "valid": True,
        "macro_ap": macro,
        "macro_prevalence": prev,
        "ap_over_prevalence": macro / prev if prev > 0 else None,
        "macro_ap_minus_prevalence": macro - prev,
        "classes": len(vals),
        "min_positives": int(min_positives),
        "per_class_ap": vals,
        "class_ids": classes,
    }


def first_word_top1(scores: torch.Tensor, present: torch.Tensor, gold: torch.Tensor,
                    active: torch.Tensor) -> dict:
    idx = active.nonzero(as_tuple=False).flatten()
    if idx.numel() == 0:
        return {"micro": None, "macro": None, "any_present": None,
                "maxshare": None, "unique_predicted_classes": 0, "n": 0}
    s = scores[idx].clone()
    gold_onehot = F.one_hot(gold[idx], num_classes=scores.size(1)).bool()
    s = s.masked_fill(present[idx] & ~gold_onehot, -1e4)
    pred = s.argmax(dim=1)
    correct = pred.eq(gold[idx])
    per = []
    for c in torch.unique(gold[idx]).tolist():
        m = gold[idx] == c
        if bool(m.any()):
            per.append(float(correct[m].float().mean()))
    counts = torch.bincount(pred, minlength=scores.size(1)).float()
    return {
        "micro": float(correct.float().mean()),
        "macro": sum(per) / max(1, len(per)),
        "any_present": float(present[idx].gather(1, pred[:, None]).float().mean()),
        "maxshare": float(counts.max() / counts.sum()),
        "unique_predicted_classes": int((counts > 0).sum()),
        "n": int(idx.numel()),
    }


def geometry(x: torch.Tensor) -> dict:
    """Token/pooled covariance diagnostics; token rows are not independent images."""
    if x.ndim != 2 or x.size(0) < 2:
        return {"valid": False, "n_rows": int(x.size(0))}
    a = x.double()
    centered = a - a.mean(dim=0, keepdim=True)
    std = centered.std(dim=0, unbiased=False)
    gram = centered.t() @ centered
    lam = torch.linalg.eigvalsh(gram).clamp_min(0).flip(0)
    total = float(lam.sum())
    if total <= 0:
        return {"valid": False, "n_rows": int(x.size(0)), "rms": float(a.square().mean().sqrt())}
    cum = lam.cumsum(0) / total
    rank99 = int((cum < 0.99).sum().item() + 1)
    return {
        "valid": True,
        "n_rows": int(a.size(0)),
        "dim": int(a.size(1)),
        "rms": float(a.square().mean().sqrt()),
        "std_median": float(std.median()),
        "dead_std_lt_002_fraction": float((std < 0.02).double().mean()),
        "pr_over_d": float(total * total / lam.square().sum() / a.size(1)),
        "rank99": min(rank99, int(a.size(1))),
        "top1_eigen_share": float(lam[0] / total),
        "rank_cap_centered": min(int(a.size(0)) - 1, int(a.size(1))),
        "boundary": "token rows are correlated within images; PR/rank are descriptive, not independent sample counts",
    }


def summarize(scores: torch.Tensor, present: torch.Tensor, gold: torch.Tensor,
              active: torch.Tensor, min_positives: int, null_reps: int,
              seed: int) -> dict:
    rows = active.nonzero(as_tuple=False).flatten()
    out = {
        "n_rows_total": int(scores.size(0)),
        "n_active": int(rows.numel()),
        "ranking": macro_ap(scores, present, rows, min_positives),
        "first_word": first_word_top1(scores, present, gold, active),
    }
    if null_reps > 0 and rows.numel() > 1:
        gen = torch.Generator().manual_seed(seed)
        vals = []
        base = scores[rows]
        for _ in range(int(null_reps)):
            perm = torch.randperm(rows.numel(), generator=gen)
            permuted = scores.clone()
            # Compare labels on the original rows with permuted active scores.
            permuted[rows] = base[perm]
            m = macro_ap(permuted, present, rows, min_positives)
            if m.get("valid"):
                vals.append(m["macro_ap"])
        if vals:
            v = torch.tensor(vals)
            out["row_permutation_null"] = {
                "reps": len(vals), "mean": float(v.mean()),
                "p95": float(torch.quantile(v, 0.95)),
                "seed": int(seed),
                "note": "same row permutation across classes; preserves score marginals",
            }
    return out


@torch.no_grad()
def main(argv=None):
    args = parse_args(argv)
    device = torch.device(args.device)
    images, text_ids, _captions, eval_meta = load_fixed_eval(args.eval_pt)
    start, end = int(args.skip), int(args.skip) + int(args.samples)
    if start < 0 or end > images.size(0) or end <= start:
        raise SystemExit("skip+samples 越界")
    images, text_ids = images[start:end], text_ids[start:end]

    lex_blob = json.loads(Path(args.lexicon).read_text(encoding="utf-8"))
    lex_ids = lex_blob["ids"] if isinstance(lex_blob, dict) else lex_blob
    lex = torch.tensor([int(x) for x in lex_ids], dtype=torch.long)
    anchor = torch.load(args.anchor, map_location="cpu", weights_only=False)
    w = anchor["weight"].float() if isinstance(anchor, dict) else anchor.float()
    anchor_ids = anchor.get("ids", []) if isinstance(anchor, dict) else []
    if anchor_ids and [int(x) for x in anchor_ids] != lex.tolist():
        raise SystemExit("anchor ids 与 lexicon 不一致")
    if w.shape[0] != lex.numel():
        raise SystemExit("anchor 行数与 lexicon 不一致")

    blob = load_blob(args.ckpt)
    cfg, tok, model = build_model(blob, device, strict=False, eval_mode=True)
    if w.shape[1] != int(cfg.dim):
        raise SystemExit(f"anchor dim {w.shape[1]} != ckpt Z dim {cfg.dim}")
    if tok is None:
        raise SystemExit("ckpt 缺少 tokenizer")
    w = F.normalize(w.to(device), dim=1)
    tau = float(anchor.get("tau", 0.07)) if isinstance(anchor, dict) else 0.07
    if not math.isfinite(tau) or tau <= 0:
        raise SystemExit("anchor tau 无效")

    all_scores = {}
    usage_rows = {"raw": [], "centered": []}
    geometry_tokens = []
    geometry_pooled = []
    for begin in range(0, images.size(0), int(args.batch_size)):
        img = images[begin:begin + args.batch_size].float().div(255.0).to(device)
        ids = text_ids[begin:begin + args.batch_size].long().to(device)
        z, valid = model.image_online(img)
        z = z.float()
        valid = valid.bool()
        geometry_tokens.append(z[valid].cpu())
        geometry_pooled.append(masked_mean(z, valid).cpu())
        present_b, gold_b, active_b = concept_labels(ids, ids != int(tok.pad_id), lex.to(device))

        variants = {"raw": z, "centered": z - masked_mean(z, valid).unsqueeze(1)}
        for name, tokens in variants.items():
            zn = F.normalize(tokens, dim=-1, eps=1e-6)
            cos = torch.einsum("bld,md->blm", zn, w) / tau
            cos = cos.masked_fill(~valid.unsqueeze(-1), -1e4)
            lse = torch.logsumexp(cos, dim=1).cpu()
            mx = cos.max(dim=1).values.cpu()
            pool = F.normalize(masked_mean(tokens, valid), dim=-1, eps=1e-6)
            pooled = (pool @ w.t() / tau).cpu()
            for suffix, value in (("lse", lse), ("max", mx), ("pooled", pooled)):
                key = f"{name}_{suffix}" if name == "centered" else suffix
                all_scores.setdefault(key, []).append(value)

            alpha = torch.softmax(cos, dim=1)
            for b in range(z.size(0)):
                pos = present_b[b].nonzero(as_tuple=False).flatten()
                if pos.numel() == 0 or not bool(active_b[b]):
                    continue
                v = valid[b]
                n_valid = int(v.sum())
                if n_valid <= 1:
                    continue
                a = alpha[b, :, pos]  # [L,K]
                ent = -(a * a.clamp_min(1e-12).log()).sum(dim=0)
                ent = float((ent / math.log(n_valid)).mean().cpu())
                best = a.argmax(dim=0)
                unique = float(best.unique().numel() / pos.numel())
                usage_rows[name].append((ent, unique))

    scores = {k: torch.cat(v, 0) for k, v in all_scores.items()}
    token_rows = torch.cat(geometry_tokens, 0)
    pooled_rows = torch.cat(geometry_pooled, 0)
    # Labels are recomputed on CPU in one pass from the exact exported ids.
    present, gold, active = concept_labels(
        text_ids, text_ids != int(tok.pad_id), lex)
    summary = {
        "schema": "token-concept-ranking/v1",
        "ckpt": str(args.ckpt),
        "step": step_of(blob),
        "anchor": str(args.anchor),
        "anchor_sha256": hashlib.sha256(Path(args.anchor).read_bytes()).hexdigest(),
        "eval_pt": str(args.eval_pt),
        "eval_meta": eval_meta,
        "skip": start,
        "samples": int(images.size(0)),
        "tau": tau,
        "boundary": (
            "Cross-sample ranking over a fixed coarse word set; AP is the main "
            "discrimination metric. Unmentioned words are unlabelled/negative "
            "only under this weak caption-word proxy. No instance identity, "
            "region grounding, MI, open vocabulary or decoder-use claim."
        ),
        "variants": {},
        "geometry_token_rows": geometry(token_rows),
        "geometry_pooled_rows": geometry(pooled_rows),
    }
    for name, value in scores.items():
        summary["variants"][name] = summarize(
            value, present, gold, active, int(args.min_positives),
            int(args.null_reps), int(args.seed))
    for name, rows in usage_rows.items():
        if rows:
            t = torch.tensor(rows)
            summary[f"{name}_usage"] = {
                "rows": int(t.size(0)),
                "token_softmax_entropy_over_logS_mean": float(t[:, 0].mean()),
                "best_token_unique_fraction_mean": float(t[:, 1].mean()),
                "note": "computed only over caption-positive words; diagnostic, not alignment",
            }

    out = Path(args.output)
    out.parent.mkdir(parents=True, exist_ok=True)
    scores_path = out.with_suffix(".scores.pt")
    torch.save({
        "scores": scores,
        "present": present,
        "gold": gold,
        "active": active,
        "row_indices": torch.arange(start, end, dtype=torch.long),
        "lexicon_ids": lex,
        "meta": {"ckpt": str(args.ckpt), "anchor": str(args.anchor), "tau": tau},
    }, scores_path)
    summary["scores_pt"] = str(scores_path)
    out.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({
        "output": str(out), "scores_pt": str(scores_path),
        "variants": {
            k: {"macro_ap": v["ranking"].get("macro_ap"),
                "ap_over_prevalence": v["ranking"].get("ap_over_prevalence"),
                "first_word_micro": v["first_word"]["micro"],
                "maxshare": v["first_word"]["maxshare"]}
            for k, v in summary["variants"].items()
        },
    }, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
