"""Apply a frozen teacher-key readout to an eval feature dump (read-only).

Protocol (fixed by C244/C245 so counts stay comparable across runs):

1. keys follow the training path ``k = LN(t_pooler @ R^T)`` with the frozen
   TeacherBank ``W`` and no extra centering;
2. queries follow the frozen head ``u = z @ A`` where ``A`` is the
   ``jepa.teacher_key_readout/v1`` weight saved by
   ``dev/fit_teacher_key_readout.py`` (bias is absent in the shared linear head);
3. both sides are centered by the mean of the seed-split *fit* rows
   (``eval-mean`` centering; the eval holdout never sets the center);
4. retrieval is reported on the disjoint holdout rows.

The tool is deliberately parameterized: pass any feature dump produced by
``dev/probe_teacher_ridge.py --feature-dump``, any readout artifact and any
TeacherBank.  It never trains and never writes weights.

Boundary: a high readout count means the frozen linear interface preserves
teacher-key identity; it does not prove raw content-Z alignment, semantic
equivalence, decoder/grounding, or cross-domain generalization (§2.2.49).
"""

import argparse
import json
import sys
from pathlib import Path

import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from evaluation.teacher_bank import TeacherBank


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
        "n": n,
        "i2t_correct": ci,
        "t2i_correct": ct,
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


def _center(x, idx):
    return x - x[idx].mean(0, keepdim=True)


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--features", required=True,
                   help=".pt dump from dev/probe_teacher_ridge.py --feature-dump")
    p.add_argument("--readout", required=True,
                   help="jepa.teacher_key_readout/v1 .pt from dev/fit_teacher_key_readout.py")
    p.add_argument("--bank", required=True, help="TeacherBank .pt artifact")
    p.add_argument("--image-key", default="image_final_mean")
    p.add_argument("--text-key", default="text_final_mean")
    p.add_argument("--teacher-image", default="teacher_image")
    p.add_argument("--teacher-text", default="teacher_text_nomask")
    p.add_argument("--seed", type=int, default=123)
    p.add_argument("--fit-frac", type=float, default=0.6)
    p.add_argument("--val-frac", type=float, default=0.2)
    p.add_argument("--output", default=None)
    args = p.parse_args(argv)

    dump = torch.load(args.features, map_location="cpu", weights_only=True)
    blob = torch.load(args.readout, map_location="cpu", weights_only=True)
    if blob.get("format") != "jepa.teacher_key_readout/v1":
        raise ValueError("--readout 不是 jepa.teacher_key_readout/v1")
    w = blob["weight"].float()
    bank = TeacherBank.load(args.bank)
    shared = bool(bank.metadata.get("projection", {}).get("shared", True))
    r_i = bank.image_weight.float()
    r_t = r_i if shared else bank.text_weight.float()
    dim = int(r_i.size(0))

    zi = dump[args.image_key].float()
    zt = dump[args.text_key].float()
    ti = dump[args.teacher_image].float()
    tn = dump[args.teacher_text].float()
    ki = F.layer_norm(ti @ r_i.t(), (dim,))
    kt = F.layer_norm(tn @ r_t.t(), (dim,))
    ui = zi @ w
    ut = zt @ w

    n = int(zi.size(0))
    fit, val, ho = _split(n, args.seed, args.fit_frac, args.val_frac)
    cui, cut = _center(ui, fit), _center(ut, fit)
    cki, ckt = _center(ki, fit), _center(kt, fit)
    czi, czt = _center(zi, fit), _center(zt, fit)
    result = {
        "kind": "eval_teacher_key_readout",
        "features": args.features,
        "readout": args.readout,
        "bank": args.bank,
        "seed": int(args.seed),
        "split": {"fit": int(fit.numel()), "val": int(val.numel()),
                  "holdout": int(ho.numel())},
        # 每一方向都按 query 行 -> key 行的 top1 计数；不要混用列方向。
        "eval_mean_centered": {
            "image_query_to_text_key": _retrieval(cui[ho], ckt[ho]),
            "text_query_to_image_key": _retrieval(cut[ho], cki[ho]),
            "dual": _retrieval(cui[ho], cut[ho]),
        },
        "raw_content_direct_centered": {
            "image_to_text": _retrieval(czi[ho], czt[ho]),
            "text_to_image": _retrieval(czt[ho], czi[ho]),
        },
        "raw_content_direct": {
            "image_to_text": _retrieval(zi[ho], zt[ho]),
            "text_to_image": _retrieval(zt[ho], zi[ho]),
        },
        "boundary": (
            "Readout fitted on training-manifest rows only; eval holdout never used for "
            "fitting, centering or lambda. Counts are interface measurements under a "
            "frozen linear map, not raw content-Z alignment or semantic evidence."),
    }
    text = json.dumps(result, ensure_ascii=False, indent=2)
    print(text)
    if args.output:
        Path(args.output).write_text(text + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
