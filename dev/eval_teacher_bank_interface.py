"""Evaluate a TeacherBank sample-level interface on a fixed eval set (read-only).

The bank stores frozen teacher projection weights and per-modality centers.
This tool reports the interface retrieval (i2t/t2i/dual) on a disjoint holdout,
and optionally the content-Z direct and hybrid [bank; w*content] readouts.

Inputs:
  --bank          TeacherBank artifact (v2 train-manifest centers recommended)
  --eval-teacher  .npz with teacher_image / teacher_text_nomask
  --eval-content  optional .npz with image_source / text_source for content/hybrid
  --seed/--fit-frac/--val-frac  deterministic split; center only by fit rows

Boundary: this is an instance-level, in-domain interface measurement. It does
not prove content-Z raw alignment, semantic grounding or decoder use.
"""

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from evaluation.teacher_bank import TeacherBank  # noqa: E402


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


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--bank", required=True)
    p.add_argument("--eval-teacher", required=True)
    p.add_argument("--eval-content", default=None)
    p.add_argument("--output", default=None)
    p.add_argument("--seed", type=int, default=123)
    p.add_argument("--fit-frac", type=float, default=0.6)
    p.add_argument("--val-frac", type=float, default=0.2)
    p.add_argument("--content-weight", type=float, default=0.5)
    args = p.parse_args(argv)

    bank = TeacherBank.load(args.bank)
    t = np.load(args.eval_teacher)
    ki, kt = bank.encode_pair(
        torch.from_numpy(t["teacher_image"]).float(),
        torch.from_numpy(t["teacher_text_nomask"]).float())
    n = int(ki.size(0))
    fit, val, ho = _split(n, args.seed, args.fit_frac, args.val_frac)
    out = {
        "kind": "teacher_bank_interface",
        "bank_path": args.bank,
        "center_source": bank.metadata.get("center_source"),
        "center_rows_image": bank.metadata.get("center_rows_image"),
        "center_rows_text": bank.metadata.get("center_rows_text"),
        "split": {"fit": int(fit.numel()), "val": int(val.numel()),
                  "holdout": int(ho.numel())},
        "bank": {
            "image_to_text": _retrieval(ki[ho], kt[ho]),
            "text_to_image": _retrieval(kt[ho], ki[ho]),
        },
        "boundary": bank.metadata.get("interface_boundary"),
    }
    if args.eval_content:
        c = np.load(args.eval_content)
        zi = torch.from_numpy(c["image_source"]).float()
        zt = torch.from_numpy(c["text_source"]).float()
        ci = zi - zi[fit].mean(0, keepdim=True)
        ct = zt - zt[fit].mean(0, keepdim=True)
        out["content_centered"] = {
            "i2t": _retrieval(ci[ho], ct[ho]),
            "t2i": _retrieval(ct[ho], ci[ho]),
        }
        w = float(args.content_weight)
        hi = torch.cat([F.normalize(ki, dim=-1),
                        w * F.normalize(ci, dim=-1)], dim=-1)
        ht = torch.cat([F.normalize(kt, dim=-1),
                        w * F.normalize(ct, dim=-1)], dim=-1)
        out["hybrid"] = {
            "content_weight": w,
            "i2t": _retrieval(hi[ho], ht[ho]),
            "t2i": _retrieval(ht[ho], hi[ho]),
        }
    text = json.dumps(out, ensure_ascii=False, indent=2)
    print(text)
    if args.output:
        Path(args.output).write_text(text + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
