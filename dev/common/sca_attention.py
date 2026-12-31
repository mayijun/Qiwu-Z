"""Generic read-only audit of final decoder source cross-attention (SCA) weights.

Runs deterministic forward passes on an arbitrary compatible JEPA ckpt + eval
manifest, captures ``(h_pre_sca, source, source_valid)`` via a forward_pre_hook
on ``model.text_decoder.source_cross_attn``, recomputes attention probabilities
in float32 with the module's exact projection/mask/logit formula, and
summarizes uniformity / content-permutation / query-path selectivity by target
subset. Optional paired comparison reports paired bootstrap differences.

No training, no parameter update, no default change; descriptive diagnostics
only (not a source-usage pass gate by itself). Logic is shared by
``dev/probe.py sca_attention``; it does not bind a run, ckpt, dimension,
dataset or experiment id.
"""
from __future__ import annotations

import hashlib
import json
import math
import os
import sys
import time
from pathlib import Path

import torch
import torch.nn.functional as F

SCHEMA = "sca-attention-probe/v1"
PAIRED_SCHEMA = "sca-attention-paired/v1"
BRANCHES = ("own", "perm", "donor_src", "donor_z")


def sca_meta(sca_mod):
    """Serialize SCA module diagnostic metadata for audit JSON outputs."""
    return {
        "dim": int(sca_mod.dim),
        "heads": int(sca_mod.heads),
        "head_dim": int(sca_mod.head_dim),
        "qk_norm": str(getattr(sca_mod, "qk_norm", "none")),
        "msg_ratio_cap": float(getattr(sca_mod, "msg_ratio_cap", 0.0)),
        "content_line": bool(getattr(sca_mod, "content_line", False)),
        "bounded_linear": bool(getattr(sca_mod, "bounded_linear", False)),
        "bound_out_norm": bool(getattr(sca_mod, "bound_out_norm", False)),
        "bound_out_unit": bool(getattr(sca_mod, "bound_out_unit", False)),
        "source_dot_alpha": float(
            getattr(sca_mod, "source_dot_alpha", 0.0) or 0.0),
        "source_dot_mode": str(
            getattr(sca_mod, "source_dot_mode", "raw") or "raw"),
        "source_resid_gain": float(
            getattr(sca_mod, "source_resid_gain", 0.0) or 0.0),
        "source_vres_align_gain": float(
            getattr(sca_mod, "source_vres_align_gain", 0.0) or 0.0),
    }


def stats_from_batch(sca_mod, h, source, source_valid, branches=BRANCHES):
    """Recompute/validate SCA probs for a stacked branch batch B and slice rows.

    ``h``/``source``/``source_valid`` are stacked on dim 0 in ``branches`` order
    (``own, perm, donor_src, donor_z``). Returns per-branch 1-row stat dicts
    compatible with ``_subset_stats`` and ``tv_between``.
    """
    st = compute_attn_probs(sca_mod, h, source, source_valid)
    if not torch.isfinite(st["probs"]).all():
        raise ValueError("non-finite SCA probs in batched branches")
    if not torch.allclose(st["probs"].sum(dim=-1),
                          torch.ones_like(st["probs"][..., 0]),
                          atol=2e-4):
        raise ValueError("SCA probs do not sum to 1 in batched branches")
    out = {}
    bsz = int(st["probs"].size(0))
    if len(branches) != bsz:
        raise ValueError(
            f"branch batch mismatch: {len(branches)} names vs B={bsz}")
    for b, name in enumerate(branches):
        out[name] = {
            "probs": st["probs"][b:b + 1],
            "logits": st["logits"][b:b + 1],
            "mask": None if st["mask"] is None else st["mask"][b:b + 1],
            "has_source": st["has_source"][b:b + 1],
            "ls": st["ls"],
        }
    return out


def row_from_stats(stats_by, subsets, own_valid=None):
    """Build per-record attention metric row from per-branch stats dicts."""
    row = {}
    for sub, pos in subsets.items():
        if not pos:
            continue
        for name in BRANCHES:
            m = _subset_stats(stats_by[name], pos)
            if m is None:
                continue
            for k, v in m.items():
                row[f"{sub}_{name}_{k}"] = v
        for other in ("perm", "donor_src", "donor_z"):
            tv = tv_between(stats_by["own"], stats_by[other], pos)
            if tv is not None:
                row[f"{sub}_tv_own_{other}"] = tv
    if own_valid is not None:
        row["n_source_valid"] = float(int(own_valid.sum().item()))
    return row


def sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def set_deterministic():
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    torch.backends.cuda.enable_flash_sdp(False)
    torch.backends.cuda.enable_mem_efficient_sdp(False)
    torch.backends.cuda.enable_math_sdp(True)
    torch.use_deterministic_algorithms(True, warn_only=True)


def bootstrap_ci(vals, reps=2000, seed=42):
    if not vals:
        return None
    g = torch.Generator(device="cpu")
    g.manual_seed(int(seed))
    x = torch.tensor(vals, dtype=torch.float64)
    n = int(x.numel())
    idx = torch.randint(0, n, (int(reps), n), generator=g)
    means = x[idx].mean(dim=1)
    q = torch.quantile(means, torch.tensor([0.025, 0.5, 0.975],
                                           dtype=torch.float64))
    return {"mean": float(x.mean()),
            "std": float(x.std(unbiased=True)) if n > 1 else 0.0,
            "ci95_lo": float(q[0]), "median": float(q[1]),
            "ci95_hi": float(q[2]), "n": n, "reps": int(reps)}


def agg(rows, key, reps=2000, seed=42):
    vals = [float(r[key]) for r in rows if r.get(key) is not None]
    return {"records": bootstrap_ci(vals, reps=reps, seed=seed),
            "n_records": len(vals)}


def make_own_perm(own_src, own_valid, perm_seed=20261230):
    """Permute valid source tokens per batch row (deterministic)."""
    own = own_src.detach().clone()
    ov = own_valid.detach().clone().to(torch.bool)
    if ov.dim() == 1:
        ov = ov.unsqueeze(0).expand(own.size(0), -1)
    if ov.shape != own.shape[:2]:
        raise ValueError("source_valid shape mismatch in make_own_perm")
    g = torch.Generator(device="cpu")
    g.manual_seed(int(perm_seed))
    own_perm = torch.zeros_like(own)
    for b in range(own.size(0)):
        idx = torch.nonzero(ov[b], as_tuple=False).flatten()
        n = int(idx.numel())
        if n <= 1:
            own_perm[b] = own[b]
            continue
        perm = torch.randperm(n, generator=g)
        own_perm[b, idx] = own[b, idx[perm]]
    return own_perm, ov


class SCACapture:
    """Capture inputs of SourceCrossAttention.forward(h, source, source_valid)."""

    def __init__(self):
        self.last = None
        self.calls = 0

    def hook(self, module, args):
        h = args[0]
        src = args[1]
        sv = args[2] if len(args) > 2 else None
        self.last = (h.detach(), src.detach(),
                     None if sv is None else sv.detach())
        self.calls += 1


def compute_attn_probs(mod, h, source, source_valid):
    """Recompute SCA attention probabilities exactly per module forward formula.

    Matches SourceCrossAttention.forward: q=proj_q(LN(h)), k=proj_k(source),
    qk_norm=cosine optional (unit-normalize), optional residual channel
    ``source_dot_alpha`` with mode ``raw`` (legacy pre-norm ``(q·k)/√h``) or
    ``bounded_debias`` (DEV §2.2.338, ``tanh((q·k)/(||k||√h)/rms_qh)``),
    source_valid mask (all-invalid row falls back to all-ones here, matching
    the module's safe mask; message is later zeroed). ``source_resid_gain``
    (DEV §2.2.339 QCSR-RR) only augments the value message, not probabilities,
    so the recomputed attention distribution here is unchanged.
    """
    if source is None:
        raise ValueError("source is None")
    B, L, d = h.shape
    Ls = source.size(1)
    if source.ndim != 3 or source.size(0) != B or source.size(2) != d:
        raise ValueError(f"source shape {tuple(source.shape)} incompatible")
    q = mod.q_proj(mod.norm(h)).view(B, L, mod.heads, mod.head_dim).transpose(1, 2)
    k, v = mod.kv_proj(source).chunk(2, dim=-1)
    k = k.view(B, Ls, mod.heads, mod.head_dim).transpose(1, 2)
    v = v.view(B, Ls, mod.heads, mod.head_dim).transpose(1, 2)
    has_source = torch.ones(B, dtype=torch.bool, device=h.device)
    mask = None
    safe = None
    if source_valid is not None:
        sv = source_valid.to(device=h.device, dtype=torch.bool)
        if sv.dim() == 1:
            sv = sv.unsqueeze(0).expand(B, -1)
        if sv.shape != (B, Ls):
            raise ValueError(f"source_valid shape {tuple(sv.shape)} != {(B, Ls)}")
        has_source = sv.any(dim=1)
        safe = torch.where(has_source.unsqueeze(1), sv,
                           torch.ones_like(sv))
        mask = safe.unsqueeze(1).unsqueeze(1)  # [B,1,1,Ls]
    qk_norm = str(getattr(mod, "qk_norm", "none"))
    alpha = float(getattr(mod, "source_dot_alpha", 0.0) or 0.0)
    vres_gain = float(
        getattr(mod, "source_vres_align_gain", 0.0) or 0.0)
    if safe is None:
        mask_f = torch.ones(
            (B, 1, 1, Ls), dtype=torch.float32, device=h.device)
    else:
        mask_f = safe.unsqueeze(1).unsqueeze(1).to(dtype=torch.float32)
    if qk_norm == "cosine":
        qf = q.float()
        kf = k.float()
        qn = F.normalize(qf, p=2, dim=-1, eps=1e-6)
        kn = F.normalize(kf, p=2, dim=-1, eps=1e-6)
        logits = torch.matmul(qn, kn.transpose(-2, -1))
        if vres_gain > 0.0:
            vf0 = v.float()
            mask_v = mask_f.transpose(-2, -1)
            valid_c = mask_f.sum(dim=-1, keepdim=True).clamp_min(1.0)
            vmean = (vf0 * mask_v).sum(dim=2, keepdim=True) / valid_c
            dv = vf0 - vmean
            rms_dv = dv.pow(2).mean(dim=-1, keepdim=True).sqrt()
            gate = ((rms_dv - 1e-6) / 1e-6).clamp(0.0, 1.0)
            norm_l2 = dv.norm(dim=-1, keepdim=True).clamp_min(1e-6)
            du = dv * (gate / norm_l2)
            vres_c = torch.matmul(qn, du.transpose(-2, -1).float())
            logits = logits + vres_gain * vres_c
        if alpha > 0.0:
            mode = str(getattr(mod, "source_dot_mode", "raw") or "raw")
            if mode == "bounded_debias":
                knorm = kf.norm(dim=-1, keepdim=True).clamp_min(1e-6)
                kdot = torch.matmul(qf, kf.transpose(-2, -1))
                debias = kdot / (
                    knorm.transpose(-2, -1)
                    * math.sqrt(float(mod.head_dim)))
                if safe is None:
                    mask_f = torch.ones(
                        (B, 1, 1, Ls), dtype=torch.float32, device=h.device)
                else:
                    mask_f = safe.unsqueeze(1).unsqueeze(1).to(
                        dtype=torch.float32)
                count = mask_f.sum(dim=-1, keepdim=True).clamp_min(1.0)
                rho = ((debias.pow(2) * mask_f).sum(
                    dim=-1, keepdim=True) / count).sqrt().clamp_min(1e-6)
                logits = logits + alpha * torch.tanh(debias / rho)
            elif mode == "raw":
                logits = logits + alpha * torch.matmul(
                    qf, kf.transpose(-2, -1)) / math.sqrt(
                        float(mod.head_dim))
            else:
                raise ValueError(f"unsupported source_dot_mode: {mode}")
    elif qk_norm == "none":
        logits = torch.matmul(q.float(), k.float().transpose(-2, -1)) * (
            float(mod.head_dim) ** -0.5)
    else:
        raise ValueError(f"unsupported qk_norm: {qk_norm}")
    if mask is not None:
        logits = logits.masked_fill(~mask, float("-inf"))
    probs = torch.softmax(logits.float(), dim=-1)
    return {"probs": probs, "logits": logits.float(), "mask": mask,
            "has_source": has_source, "ls": Ls}


def _subset_stats(stats, positions):
    """Attention metrics over query positions (flattened across heads/pos)."""
    p_full = stats["probs"]  # [B,H,L,Ls]
    lg_full = stats["logits"]
    mask = stats["mask"]
    if not positions:
        return None
    pos = torch.tensor(positions, dtype=torch.long, device=p_full.device)
    p = p_full[0][:, pos, :]  # [H,P,Ls]
    lg = lg_full[0][:, pos, :]
    Ls = p.size(-1)
    if mask is None:
        valid = torch.ones(Ls, dtype=torch.bool, device=p.device)
    else:
        valid = mask[0, 0, 0].to(device=p.device, dtype=torch.bool)
    nv = int(valid.sum().item())
    if nv <= 0:
        return None
    pv = p.clamp_min(1e-12)
    H = -(pv * torch.log(pv)).sum(dim=-1)  # [H,P]
    log_nv = math.log(float(nv)) if nv > 1 else 1.0
    norm_ent = H / log_nv if nv > 1 else torch.ones_like(H)
    uniform = valid.float() / float(nv)
    tv_unif = 0.5 * (p - uniform.view(1, 1, -1)).abs().sum(dim=-1)
    max_prob = p.max(dim=-1).values
    k_top = min(5, nv)
    top5_mass = p.topk(k_top, dim=-1).values.sum(dim=-1)
    eff_ratio = torch.exp(H) / float(nv)
    lg_v = lg[..., valid]  # [H,P,nv]
    if nv > 1:
        lg_std = lg_v.std(dim=-1, unbiased=False)
        lg_range = lg_v.max(dim=-1).values - lg_v.min(dim=-1).values
    else:
        lg_std = torch.zeros_like(H)
        lg_range = torch.zeros_like(H)
    he = norm_ent.mean(dim=1)  # per-head mean over positions
    head_min = float(he.min().item())
    head_max = float(he.max().item())
    head_std = float(he.std(unbiased=False).item()) if int(he.numel()) > 1 else 0.0
    sq = norm_ent.flatten()
    qs = torch.quantile(sq, torch.tensor([0.10, 0.50, 0.90],
                                         dtype=sq.dtype, device=sq.device))
    return {
        "n_positions": float(len(positions)),
        "n_valid_keys": float(nv),
        "norm_entropy_mean": float(norm_ent.mean().item()),
        "norm_entropy_p10": float(qs[0].item()),
        "norm_entropy_p50": float(qs[1].item()),
        "norm_entropy_p90": float(qs[2].item()),
        "tv_uniform_mean": float(tv_unif.mean().item()),
        "max_prob_mean": float(max_prob.mean().item()),
        "top5_mass_mean": float(top5_mass.mean().item()),
        "eff_count_ratio_mean": float(eff_ratio.mean().item()),
        "frac_norm_entropy_ge_095": float((norm_ent >= 0.95).float().mean().item()),
        "frac_norm_entropy_ge_099": float((norm_ent >= 0.99).float().mean().item()),
        "logit_std_mean": float(lg_std.mean().item()),
        "logit_range_mean": float(lg_range.mean().item()),
        "head_norm_entropy_min_mean": head_min,
        "head_norm_entropy_max_mean": head_max,
        "head_norm_entropy_std_mean": head_std,
    }


def tv_between(a, b, positions):
    """Mean TV between attention distributions of two branches at positions."""
    pa = a["probs"]
    pb = b["probs"]
    if pa.shape != pb.shape:
        return None
    pos = torch.tensor(positions, dtype=torch.long, device=pa.device)
    x = pa[0][:, pos, :]
    y = pb[0][:, pos, :]
    if x.size(-1) != y.size(-1):
        return None
    return float((0.5 * (x - y).abs().sum(dim=-1)).mean().item())


def synthetic_test():
    torch.manual_seed(0)

    class DummySCA(torch.nn.Module):
        def __init__(self, zero=False):
            super().__init__()
            self.dim = 16
            self.heads = 4
            self.head_dim = 4
            self.qk_norm = "cosine"
            self.source_dot_alpha = 0.0
            self.source_dot_mode = "bounded_debias"
            self.source_resid_gain = 0.0
            self.source_vres_align_gain = 0.0
            self.norm = torch.nn.LayerNorm(self.dim)
            self.q_proj = torch.nn.Linear(self.dim, self.dim)
            self.kv_proj = torch.nn.Linear(self.dim, 2 * self.dim)
            if zero:
                torch.nn.init.zeros_(self.q_proj.weight)
                torch.nn.init.zeros_(self.q_proj.bias)
                torch.nn.init.zeros_(self.kv_proj.weight)
                torch.nn.init.zeros_(self.kv_proj.bias)

    h = torch.randn(1, 5, 16)
    src = torch.randn(1, 7, 16)
    sv = torch.ones(1, 7, dtype=torch.bool)
    sv[0, 6] = False
    dum0 = DummySCA(zero=True)
    st0 = compute_attn_probs(dum0, h, src, sv)
    assert torch.isfinite(st0["probs"]).all()
    assert torch.allclose(st0["probs"].sum(-1), torch.ones(1, 4, 5), atol=1e-5)
    assert float(st0["probs"][..., 6].abs().max().item()) == 0.0
    m0 = _subset_stats(st0, [0, 1, 2])
    assert m0 is not None
    assert abs(m0["norm_entropy_mean"] - 1.0) < 1e-5, m0
    assert m0["tv_uniform_mean"] < 1e-5, m0
    assert abs(m0["max_prob_mean"] - 1.0 / 6.0) < 1e-5, m0
    dum1 = DummySCA(zero=False)
    st1 = compute_attn_probs(dum1, h, src, sv)
    m1 = _subset_stats(st1, [0, 1, 2])
    assert m1 is not None and 0.0 <= m1["tv_uniform_mean"] <= 1.0
    assert 0.0 <= m1["norm_entropy_mean"] <= 1.0 + 1e-5
    # qk_norm=none path and raw-dot residual channel must remain finite.
    dum1.qk_norm = "none"
    st2 = compute_attn_probs(dum1, h, src, sv)
    assert torch.isfinite(st2["probs"]).all()
    dum1.qk_norm = "cosine"
    dum1.source_dot_alpha = 1.0
    for mode in ("raw", "bounded_debias"):
        dum1.source_dot_mode = mode
        st3 = compute_attn_probs(dum1, h, src, sv)
        assert torch.isfinite(st3["probs"]).all()
        assert torch.allclose(
            st3["probs"].sum(-1), torch.ones(1, 4, 5), atol=1e-5)
    perm, ov = make_own_perm(src, sv)
    assert perm.shape == src.shape and ov.shape == sv.shape
    assert torch.allclose(perm[0, :6].sort(dim=0).values,
                          src[0, :6].sort(dim=0).values, atol=1e-6)
    tv = tv_between(st1, st1, [0, 1])
    assert tv is not None and abs(tv) < 1e-7
    out = {"ok": True, "schema": SCHEMA,
           "uniform_norm_entropy": m0["norm_entropy_mean"],
           "uniform_max_prob": m0["max_prob_mean"],
           "random_norm_entropy": m1["norm_entropy_mean"],
           "random_tv_uniform": m1["tv_uniform_mean"]}
    print(json.dumps(out, ensure_ascii=False))
    return out


def paired_compare(rows_a, rows_b, keys=None, reps=2000, seed=42):
    """Paired bootstrap summary ``B - A`` over numeric row metrics."""
    a = {str(r.get("record_id")): r for r in rows_a}
    b = {str(r.get("record_id")): r for r in rows_b}
    common = sorted(set(a) & set(b))
    if keys is None:
        keys = sorted({k for rid in common for k in a[rid].keys() & b[rid].keys()
                       if k not in ("record_id", "p_cross_sd_mean")})
    out = {}
    for key in keys:
        vals = []
        avals, bvals = [], []
        for rid in common:
            x, y = a[rid].get(key), b[rid].get(key)
            if x is None or y is None:
                continue
            if isinstance(x, bool) or isinstance(y, bool):
                continue
            try:
                x, y = float(x), float(y)
            except (TypeError, ValueError):
                continue
            if math.isfinite(x) and math.isfinite(y):
                avals.append(x)
                bvals.append(y)
                vals.append(y - x)
        if not vals:
            continue
        out[key] = {
            "a_mean": sum(avals) / len(avals),
            "b_mean": sum(bvals) / len(bvals),
            "diff": bootstrap_ci(vals, reps=reps, seed=seed),
            "n": len(vals),
        }
    return {"schema": PAIRED_SCHEMA, "keys": sorted(out.keys()),
            "stats": out, "n_common_records": len(common),
            "reps": int(reps), "seed": int(seed)}


def _dec(model, z, valid, src, sv):
    return model.text_decoder(z, valid=valid, source=src, source_valid=sv)


def run_record(model, sca_mod, capture, q_z, q_valid, own_img_z, own_valid,
               donor_img_z, donor_valid, valid, subsets):
    z_own = model.txt_from_img(q_z, own_img_z, q_valid=q_valid,
                               source_valid=own_valid)
    z_donor = model.txt_from_img(q_z, donor_img_z, q_valid=q_valid,
                                 source_valid=donor_valid)
    own_perm, own_perm_valid = make_own_perm(own_img_z, own_valid)
    branches = {
        "own": (z_own, own_img_z, own_valid),
        "perm": (z_own, own_perm, own_perm_valid),
        "donor_src": (z_own, donor_img_z, donor_valid),
        "donor_z": (z_donor, own_img_z, own_valid),
    }
    stats_by = {}
    for name in BRANCHES:
        z, src, sv = branches[name]
        capture.last = None
        with torch.no_grad():
            logits = _dec(model, z, valid, src, sv)
        if capture.last is None:
            raise RuntimeError(f"SCA pre-hook did not fire for branch {name}")
        h_pre, src_in, sv_in = capture.last
        st = compute_attn_probs(sca_mod, h_pre, src_in, sv_in)
        if not torch.isfinite(st["probs"]).all():
            raise ValueError(f"non-finite SCA probs branch={name}")
        if not torch.allclose(st["probs"].sum(dim=-1),
                              torch.ones_like(st["probs"][..., 0]),
                              atol=2e-4):
            raise ValueError(f"SCA probs do not sum to 1 branch={name}")
        stats_by[name] = st
        del logits
    row = {}
    for sub, pos in subsets.items():
        if not pos:
            continue
        for name in BRANCHES:
            m = _subset_stats(stats_by[name], pos)
            if m is None:
                continue
            for k, v in m.items():
                row[f"{sub}_{name}_{k}"] = v
        for other in ("perm", "donor_src", "donor_z"):
            tv = tv_between(stats_by["own"], stats_by[other], pos)
            if tv is not None:
                row[f"{sub}_tv_own_{other}"] = tv
    row["n_source_valid"] = float(int(own_valid.sum().item()))
    return row


def run_cli(args):
    if isinstance(args, dict):
        from types import SimpleNamespace
        args = SimpleNamespace(**args)
    if getattr(args, "self_test", False) or getattr(args, "synthetic_test", False):
        return 0 if synthetic_test().get("ok") else 1
    if not all((getattr(args, "ckpt", ""), getattr(args, "manifest", ""),
                getattr(args, "out", ""))):
        raise SystemExit("sca_attention needs --ckpt --manifest --out")
    set_deterministic()
    device = torch.device(getattr(args, "device", "cpu"))
    seed = int(getattr(args, "seed", 42))
    torch.manual_seed(seed)
    if device.type == "cuda":
        torch.cuda.manual_seed_all(seed)
    from dev.common.ckpt import load_blob, build_model
    from dev.common import reconstruction_eval as rec

    blob = load_blob(args.ckpt)
    cfg, tok, model = build_model(blob, device, eval_mode=True,
                                  disable_gauge=False)
    model.eval()
    for m in model.modules():
        m.eval()
    if not bool(getattr(cfg, "decoder_source_cross_attn", False)):
        raise SystemExit(
            "sca_attention fail-closed: decoder_source_cross_attn is not True")
    sca_mod = getattr(model.text_decoder, "source_cross_attn", None)
    if sca_mod is None:
        raise SystemExit(
            "sca_attention fail-closed: text_decoder.source_cross_attn missing")
    capture = SCACapture()
    handle = sca_mod.register_forward_pre_hook(capture.hook)
    sca_meta = {
        "dim": int(sca_mod.dim), "heads": int(sca_mod.heads),
        "head_dim": int(sca_mod.head_dim),
        "qk_norm": str(getattr(sca_mod, "qk_norm", "none")),
        "msg_ratio_cap": float(getattr(sca_mod, "msg_ratio_cap", 0.0)),
        "content_line": bool(getattr(sca_mod, "content_line", False)),
        "bounded_linear": bool(getattr(sca_mod, "bounded_linear", False)),
        "bound_out_norm": bool(getattr(sca_mod, "bound_out_norm", False)),
        "bound_out_unit": bool(getattr(sca_mod, "bound_out_unit", False)),
        "source_dot_alpha": float(getattr(sca_mod, "source_dot_alpha", 0.0) or 0.0),
        "source_dot_mode": str(getattr(sca_mod, "source_dot_mode", "raw") or "raw"),
        "source_resid_gain": float(
            getattr(sca_mod, "source_resid_gain", 0.0) or 0.0),
        "source_vres_align_gain": float(
            getattr(sca_mod, "source_vres_align_gain", 0.0) or 0.0),
    }
    records, _ = rec.load_records(args.manifest)
    if int(getattr(args, "max_records", 0) or 0) > 0:
        records = records[:int(args.max_records)]
    donors = rec._resolve_donors(records, "cyclic")
    loader = rec.make_cli_image_loader(cfg)
    pad_id = rec._pad_id(tok, records[0])
    mask_id = rec._mask_id(tok, records[0])
    weights = {}
    wpath = getattr(args, "weights", "") or ""
    if wpath:
        with open(wpath, "r", encoding="utf-8") as f:
            for line in f:
                if not line.strip():
                    continue
                r = json.loads(line)
                pos = [int(p) for p in (r.get("positions") or [])]
                pc = [float(v) for v in (r.get("p_cross") or [])]
                weights[str(r["id"])] = {p: v for p, v in zip(pos, pc)}
    threshold = float(getattr(args, "shared_p_cross_threshold", 0.15))
    rows, errors = [], []
    t0 = time.time()
    for idx, record in enumerate(records):
        try:
            rid = str(record.get("id", ""))
            tokens = rec._text_tokens(record, tok, int(cfg.text_len)).to(device)
            valid = tokens != pad_id
            target_positions = rec._target_positions(record, valid)
            query = rec._query_tokens(
                record, tok, int(cfg.text_len), target_positions,
                pad_id, mask_id).to(device)
            img = rec._load_image_tensor(record, cfg, loader).to(device)
            donor_i = donors[idx]
            if donor_i is None:
                raise ValueError("no cyclic donor")
            donor_img = rec._load_image_tensor(
                records[int(donor_i)], cfg, loader).to(device)
            with torch.no_grad():
                q_z, q_valid = rec._text_feature(model, query, pad_id)
                own_img_z, own_valid = rec._image_feature(model, img)
                donor_img_z, donor_valid = rec._image_feature(
                    model, donor_img)
                spans = record.get("spans") or []
                tp_set = set(int(p) for p in target_positions)
                sd = sorted({int(p) for sp in spans
                             if str(sp.get("role", "")) == "source_decidable"
                             for p in (sp.get("positions") or [])
                             if int(p) in tp_set})
                qc = sorted({int(p) for sp in spans
                             if str(sp.get("role", "")) == "query_context"
                             for p in (sp.get("positions") or [])
                             if int(p) in tp_set})
                pmap = weights.get(rid, {})
                p_sd = [float(pmap.get(p, 0.0)) for p in sd]
                shared = [p for p in sd
                          if float(pmap.get(p, 0.0)) >= threshold]
                sd_lo = [p for p in sd if float(pmap.get(p, 0.0)) < threshold]
                subsets = {
                    "all_tgt": target_positions, "sd": sd, "qc": qc,
                    "shared": shared, "sd_lo": sd_lo,
                }
                row = run_record(model, sca_mod, capture, q_z, q_valid,
                                 own_img_z, own_valid, donor_img_z,
                                 donor_valid, valid, subsets)
            row["record_id"] = rid
            row["n_target_positions"] = len(target_positions)
            row["n_sd_positions"] = len(sd)
            row["n_qc_positions"] = len(qc)
            row["n_shared_positions"] = len(shared)
            row["p_cross_sd_mean"] = (
                sum(p_sd) / len(p_sd)) if p_sd else None
            rows.append(row)
        except Exception as exc:
            errors.append({"idx": idx, "id": record.get("id"),
                           "error": f"{type(exc).__name__}: {exc}"})
            if len(errors) >= 3:
                break
        if (idx + 1) % 50 == 0:
            print(f"[sca_attention] {idx+1}/{len(records)} ok={len(rows)} "
                  f"err={len(errors)} elapsed={time.time()-t0:.1f}s",
                  flush=True)
    handle.remove()
    if errors:
        raise SystemExit(f"sca_attention errors: {errors[:5]}")
    all_keys = sorted({k for r in rows for k in r.keys()})
    metrics = {}
    reps = int(getattr(args, "bootstrap_reps", 2000))
    for k in all_keys:
        if k in ("record_id", "p_cross_sd_mean"):
            continue
        vals = [r.get(k) for r in rows if r.get(k) is not None]
        if vals and all(isinstance(v, (int, float)) and not isinstance(v, bool)
                        for v in vals):
            metrics[k] = agg(rows, k, reps=reps, seed=seed)
    n_hi = sum(1 for r in rows if r.get("n_shared_positions", 0) > 0)
    out = {
        "schema": SCHEMA,
        "ckpt": args.ckpt,
        "ckpt_sha256": sha256_file(Path(args.ckpt)),
        "manifest": args.manifest,
        "manifest_sha256": sha256_file(Path(args.manifest)),
        "weights": wpath,
        "weights_sha256": (sha256_file(Path(wpath)) if wpath else None),
        "script_sha256": sha256_file(Path(__file__)),
        "device": str(device), "seed": seed,
        "n_records": len(records), "n_ok": len(rows),
        "n_errors": len(errors), "n_records_with_shared": n_hi,
        "branches": list(BRANCHES),
        "sca_meta": sca_meta, "sca_calls": int(capture.calls),
        "metrics": metrics, "rows": rows, "errors": errors[:50],
        "elapsed_s": time.time() - t0,
        "boundary": (
            "read-only generic audit of final text_decoder.source_cross_attn "
            "attention distributions on an arbitrary compatible ckpt/manifest; "
            "attention probs recomputed in float32 from captured pre-SCA h, "
            "source, source_valid with module projections/mask/logit formula; "
            "final SCA only (no block SCA/image decoder); no training/parameter "
            "update/default change; descriptive diagnostics only, not a gate."),
    }
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(
        json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
    cmp_path = getattr(args, "compare_json", "") or ""
    cmp_out = getattr(args, "compare_out", "") or ""
    if cmp_path:
        other = json.loads(Path(cmp_path).read_text(encoding="utf-8"))
        paired = paired_compare(rows, other.get("rows", []),
                                reps=reps, seed=seed)
        if cmp_out:
            Path(cmp_out).parent.mkdir(parents=True, exist_ok=True)
            Path(cmp_out).write_text(
                json.dumps(paired, ensure_ascii=False, indent=2),
                encoding="utf-8")
        else:
            out["paired"] = paired
            Path(args.out).write_text(
                json.dumps(out, ensure_ascii=False, indent=1),
                encoding="utf-8")
    def g(k):
        return metrics.get(k, {}).get("records", {}).get("mean")
    print(json.dumps({
        "n_ok": len(rows), "n_errors": len(errors), "n_shared": n_hi,
        "sca_meta": sca_meta,
        "sd_own_norm_entropy_mean": g("sd_own_norm_entropy_mean"),
        "sd_own_tv_uniform_mean": g("sd_own_tv_uniform_mean"),
        "sd_own_max_prob_mean": g("sd_own_max_prob_mean"),
        "sd_own_eff_count_ratio_mean": g("sd_own_eff_count_ratio_mean"),
        "sd_own_logit_std_mean": g("sd_own_logit_std_mean"),
        "sd_tv_own_perm": g("sd_tv_own_perm"),
        "sd_tv_own_donor_src": g("sd_tv_own_donor_src"),
        "sd_tv_own_donor_z": g("sd_tv_own_donor_z"),
        "elapsed_s": out["elapsed_s"],
    }, ensure_ascii=False), flush=True)
    return 0
