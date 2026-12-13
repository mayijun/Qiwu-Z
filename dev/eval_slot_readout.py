"""Evaluate shared-slot readout on an eval feature dump (read-only).

Input is the `.pt` dump produced by `dev/probe_teacher_ridge.py --feature-dump`
when the checkpoint has a `crossattn` sample pool; the probe adds:
`image_slots` / `text_slots` of shape `[N,K,d]`.

Protocol (fixed for C250 comparability):
1. seed split: first `fit_frac` rows fit the center, middle `val_frac` rows are
   reserved, the remaining rows are the holdout;
2. every slot is centered by the fit-row mean of that slot;
3. the sample readout is the mean over the K slots (and per-slot diagnostics);
4. dual retrieval compares image and text readouts on the holdout.

Boundary: slot-space alignment is an interface result; it does not prove raw
content-Z alignment (dev.md §2.2.49 FR-1) or semantic/decoder grounding.
"""

import argparse
import json
import sys
from pathlib import Path

import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


def _retrieval(q, k):
    q = F.normalize(q.float(), dim=1)
    k = F.normalize(k.float(), dim=1)
    s = q @ k.t()
    n = s.size(0)
    labels = torch.arange(n)
    ci = int((s.argmax(dim=1) == labels).sum())
    ct = int((s.argmax(dim=0) == labels).sum())
    diag = s.diag()
    other = (s.sum(dim=1) - diag) / max(n - 1, 1)
    return {
        "n": n, "i2t_correct": ci, "t2i_correct": ct,
        "own_minus_other": float((diag - other).mean()),
        "own_cos_mean": float(diag.mean()),
    }


def _split(n, seed, fit_frac, val_frac):
    perm = torch.randperm(n, generator=torch.Generator().manual_seed(int(seed)))
    n_fit = int(round(float(fit_frac) * n))
    n_val = int(round(float(val_frac) * n))
    if n_fit + n_val >= n:
        n_fit = max(1, n - 2)
        n_val = 1
    return perm[:n_fit], perm[n_fit:n_fit + n_val], perm[n_fit + n_val:]


def _pr(x):
    x = x.float()
    x = x - x.mean(0, keepdim=True)
    n = x.size(0)
    cov = x.t() @ x / max(n - 1, 1)
    ev = torch.linalg.eigvalsh(cov).clamp_min(0)
    s = ev.sum()
    if float(s) <= 0.0:
        return 0.0
    return float((s * s) / ev.square().sum().clamp_min(1e-12))


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--features", required=True)
    p.add_argument("--output", default=None)
    p.add_argument("--seed", type=int, default=123)
    p.add_argument("--fit-frac", type=float, default=0.6)
    p.add_argument("--val-frac", type=float, default=0.2)
    args = p.parse_args(argv)

    dump = torch.load(args.features, map_location="cpu", weights_only=True)
    if "image_slots" not in dump or "text_slots" not in dump:
        raise SystemExit("dump 缺少 image_slots/text_slots；请用带 crossattn 池化的 ckpt 导出")
    si = dump["image_slots"].float()
    st = dump["text_slots"].float()
    if si.shape != st.shape or si.ndim != 3:
        raise SystemExit("image_slots/text_slots 形状必须一致且为 [N,K,d]")
    n, k, d = si.shape
    fit, val, ho = _split(n, args.seed, args.fit_frac, args.val_frac)
    si_c = si - si[fit].mean(0, keepdim=True)
    st_c = st - st[fit].mean(0, keepdim=True)
    pi = si_c.mean(dim=1)
    pt = st_c.mean(dim=1)
    per_slot = []
    for idx in range(k):
        r = _retrieval(si_c[ho, idx], st_c[ho, idx])
        per_slot.append({"slot": idx, **r})
    result = {
        "kind": "shared_slot_readout",
        "features": args.features,
        "split": {"fit": int(fit.numel()), "val": int(val.numel()),
                  "holdout": int(ho.numel())},
        "n_slots": int(k), "dim": int(d),
        "slot_mean": {
            "dual": _retrieval(pi[ho], pt[ho]),
            "pr_image": _pr(pi[fit]),
            "pr_text": _pr(pt[fit]),
            "pr_image_over_d": _pr(pi[fit]) / d,
            "pr_text_over_d": _pr(pt[fit]) / d,
        },
        "per_slot_dual": per_slot,
        "boundary": (
            "Slot-space alignment is an interface result. It does not prove raw "
            "content-Z alignment, semantic equivalence, or decoder/grounding; "
            "the center is fit on the seed split and the holdout is disjoint."),
    }
    if "image_final_mean" in dump and "text_final_mean" in dump:
        zi = dump["image_final_mean"].float()
        zt = dump["text_final_mean"].float()
        zi = zi - zi[fit].mean(0, keepdim=True)
        zt = zt - zt[fit].mean(0, keepdim=True)
        result["raw_content_direct_centered"] = {
            "image_to_text": _retrieval(zi[ho], zt[ho]),
            "text_to_image": _retrieval(zt[ho], zi[ho]),
        }
    text = json.dumps(result, ensure_ascii=False, indent=2)
    print(text)
    if args.output:
        Path(args.output).write_text(text + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
