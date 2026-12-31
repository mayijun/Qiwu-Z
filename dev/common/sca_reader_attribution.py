"""Generic read-only decoder source-reader attribution across block SCAs + final SCA.

Measures which source reader modules carry source-content CE effects and how
source mean/residual/permutation branches interact with the z path. Final SCA
attention distributions are covered separately by ``sca_attention``.
No training, no parameter update, no default change; descriptive only.
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import torch
import torch.nn.functional as F

from dev.common import sca_attention as sa
from dev.common.source_path_decomp import make_source_variants

SCHEMA = "sca-reader-attribution/v1"


def pearson(x, y):
    if len(x) < 2:
        return None
    xc = torch.tensor(x, dtype=torch.float64)
    yc = torch.tensor(y, dtype=torch.float64)
    xc = xc - xc.mean()
    yc = yc - yc.mean()
    den = xc.pow(2).mean().sqrt() * yc.pow(2).mean().sqrt()
    if float(den) <= 1e-12:
        return None
    return float((xc * yc).mean() / den)


def ce_at(logits, tokens, positions):
    if not positions:
        return None
    idx = torch.tensor(positions, dtype=torch.long, device=logits.device)
    return float(F.cross_entropy(logits[0, idx].float(),
                                 tokens[0, idx].to(logits.device),
                                 reduction="mean").item())


def logit_rms_at(logits_a, logits_b, positions):
    if not positions:
        return None
    idx = torch.tensor(positions, dtype=torch.long, device=logits_a.device)
    d = logits_a[0, idx].float() - logits_b[0, idx].float()
    return float(d.norm(dim=-1).mean().item())


class SourceReadProbe:
    """Pre-hook source overrides and post-hook message-ratio capture."""

    def __init__(self, model):
        block_ref = getattr(model, "block_source_attn", None)
        if block_ref is None:
            raise ValueError("sca_reader_attribution needs block_source_attn enabled")
        self.modules = []
        for i, mod in enumerate(block_ref.block_sca):
            gamma = float(0.5 * torch.tanh(
                block_ref.outer_gates[i].detach().float().cpu()))
            self.modules.append((f"b{i:02d}", mod, gamma))
        final = getattr(model.text_decoder, "source_cross_attn", None)
        if final is None:
            raise ValueError("sca_reader_attribution needs text_decoder.source_cross_attn")
        self.modules.append((
            "final", final, float(final.gate.detach().float().cpu())))
        self.overrides = {}
        self.capture = False
        self.msg_ratio = {}
        self.handles = []
        for key, mod, _gamma in self.modules:
            def pre_hook(_m, args, _key=key):
                if _key in self.overrides:
                    src, sv = self.overrides[_key]
                    return (args[0], src, sv) + tuple(args[3:])
                return args

            def post_hook(_m, args, output, _key=key):
                if self.capture and output.shape == args[0].shape:
                    hi = args[0].detach().float()
                    dif = output.detach().float() - hi
                    num = dif.pow(2).mean(dim=-1).sqrt()
                    den = hi.pow(2).mean(dim=-1).sqrt().clamp_min(1e-6)
                    self.msg_ratio[_key] = (num / den).reshape(-1).cpu()

            self.handles.append(mod.register_forward_pre_hook(pre_hook))
            self.handles.append(mod.register_forward_hook(post_hook))

    @property
    def module_keys(self):
        return [k for k, _m, _g in self.modules]

    def clear_overrides(self):
        self.overrides.clear()

    def close(self):
        for h in self.handles:
            h.remove()
        self.handles.clear()


def synthetic_test():
    torch.manual_seed(0)
    own = torch.randn(1, 6, 4)
    donor = torch.randn(1, 6, 4)
    valid = torch.ones(1, 6, dtype=torch.bool)
    valid[0, 5] = False
    variants = make_source_variants(own, valid, donor, valid)
    for k, (src, sv) in variants.items():
        assert src.shape == own.shape, (k, src.shape)
        assert sv.shape == valid.shape, (k, sv.shape)
        assert torch.isfinite(src).all(), k
    om = variants["own_mean"][0]
    mean_ref = own[0, :5].mean(dim=0)
    assert torch.allclose(om[0, :5], mean_ref.expand(5, 4), atol=1e-5)
    op = variants["own_perm"][0]
    assert torch.allclose(op[0, :5].sort(dim=0).values,
                          own[0, :5].sort(dim=0).values, atol=1e-6)
    dr = variants["donor_resid"][0]
    assert torch.allclose(dr[0, :5].mean(dim=0), mean_ref, atol=1e-5)
    print(json.dumps({"ok": True, "schema": SCHEMA,
                      "kinds": sorted(variants)}, ensure_ascii=False))
    return {"ok": True}


def _run_branches(probe, model, z_own, z_donor, z_zero, z_query,
                  own_src, own_valid, donor_src, donor_valid,
                  zero_src, zero_valid, valid, tokens, subsets,
                  logit_subsets):
    variants = make_source_variants(own_src, own_valid, donor_src,
                                    donor_valid)
    rows = {}
    own_ce = {}

    def _msg_stats():
        out = {}
        for mkey, ratio in probe.msg_ratio.items():
            for sname in ("all_tgt", "sd"):
                pos = subsets.get(sname) or []
                if pos:
                    idx = torch.tensor(pos, dtype=torch.long)
                    out[f"msg_rel_{mkey}_{sname}"] = float(
                        ratio[idx].mean().item())
        return out

    def eval_branch(name, z, src, src_valid, overrides=None, capture=False,
                    branch_subsets=None, branch_logit_subsets=None,
                    own_logits=None):
        probe.clear_overrides()
        if overrides:
            probe.overrides.update(overrides)
        probe.capture = bool(capture)
        probe.msg_ratio.clear()
        logits = model.text_decoder(
            z, valid=valid, source=src, source_valid=src_valid)
        msg = _msg_stats() if capture else {}
        probe.capture = False
        probe.clear_overrides()
        bsubs = branch_subsets or list(subsets.keys())
        lsubs = branch_logit_subsets or logit_subsets
        out = {}
        for sname in bsubs:
            pos = subsets.get(sname) or []
            if not pos:
                continue
            ce = ce_at(logits, tokens, pos)
            out[f"{name}_{sname}_ce"] = ce
            if own_ce.get(sname) is not None:
                out[f"{name}_{sname}_ce_delta"] = ce - own_ce[sname]
            if sname in lsubs and name != "own" and own_logits is not None:
                out[f"{name}_{sname}_logit_rms"] = logit_rms_at(
                    own_logits, logits, pos)
        for k, v in msg.items():
            out[f"{name}_{k}"] = v
        return logits, out

    probe.clear_overrides()
    probe.capture = True
    probe.msg_ratio.clear()
    own_logits = model.text_decoder(
        z_own, valid=valid, source=own_src, source_valid=own_valid)
    own_msg = _msg_stats()
    probe.capture = False
    own_row = {}
    for sname, pos in subsets.items():
        if pos:
            ce_val = ce_at(own_logits, tokens, pos)
            own_ce[sname] = ce_val
            own_row[f"own_{sname}_ce"] = ce_val
            own_row[f"own_{sname}_ce_delta"] = 0.0
            own_row[f"own_{sname}_logit_rms"] = 0.0
    for k, v in own_msg.items():
        own_row[f"own_{k}"] = v
    rows.update(own_row)

    def add(name, z, src, sv, overrides=None, capture=False,
            bsubs=None, lsubs=None):
        _logits, out = eval_branch(
            name, z, src, sv, overrides=overrides, capture=capture,
            branch_subsets=bsubs, branch_logit_subsets=lsubs,
            own_logits=own_logits)
        rows.update(out)

    add("donor_full", z_donor, donor_src, donor_valid, capture=True)
    add("donor_z_only", z_donor, own_src, own_valid)
    add("donor_src_only", z_own, donor_src, donor_valid)
    add("zero_full", z_zero, zero_src, own_valid)
    add("zero_z_only", z_zero, own_src, own_valid)
    add("zero_src_only", z_own, zero_src, own_valid)
    add("query_only", z_query, zero_src, zero_valid)
    for kind in ("own_mean", "donor_mean", "donor_resid",
                 "own_resid_shift", "own_perm"):
        src, sv = variants[kind]
        add(kind, z_own, src, sv)
    add("own_no_src", z_own, *variants["no_src"])
    add("donor_no_src", z_donor, *variants["no_src"])
    for kind in ("own_mean", "donor_mean", "donor_resid", "own_perm"):
        src, sv = variants[kind]
        add(f"donor_z_{kind}", z_donor, src, sv)
    mod_subs = ("all_tgt", "sd", "shared")
    mod_lsubs = ("sd", "all_tgt")
    for mkey in probe.module_keys:
        add(f"mod_{mkey}", z_own, own_src, own_valid,
            overrides={mkey: (donor_src, donor_valid)},
            bsubs=mod_subs, lsubs=mod_lsubs)
    return rows


def run_cli(args):
    if isinstance(args, dict):
        from types import SimpleNamespace
        args = SimpleNamespace(**args)
    if getattr(args, "self_test", False) or getattr(args, "synthetic_test", False):
        return 0 if synthetic_test().get("ok") else 1
    if not all((getattr(args, "ckpt", ""), getattr(args, "manifest", ""),
                getattr(args, "out", ""))):
        raise SystemExit("sca_reader_attribution needs --ckpt --manifest --out")
    sa.set_deterministic()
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
            "sca_reader_attribution fail-closed: decoder_source_cross_attn is not True")
    if not bool(getattr(cfg, "decoder_block_source_attn", False)):
        raise SystemExit(
            "sca_reader_attribution fail-closed: decoder_block_source_attn is not True")
    probe = SourceReadProbe(model)
    if len(probe.module_keys) != int(cfg.depth) + 1:
        raise SystemExit(
            f"sca_reader_attribution module count {len(probe.module_keys)} "
            f"!= depth+1 {int(cfg.depth)+1}")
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
    logit_subsets = ("sd", "all_tgt")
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
                donor_img_z, donor_valid = rec._image_feature(model, donor_img)
                zero_img_z = torch.zeros_like(own_img_z)
                zero_valid = torch.zeros_like(own_valid)
                z_own = model.txt_from_img(
                    q_z, own_img_z, q_valid=q_valid, source_valid=own_valid)
                z_donor = model.txt_from_img(
                    q_z, donor_img_z, q_valid=q_valid, source_valid=donor_valid)
                z_zero = model.txt_from_img(
                    q_z, zero_img_z, q_valid=q_valid, source_valid=own_valid)
                z_query = model.txt_from_img(
                    q_z, zero_img_z, q_valid=q_valid, source_valid=zero_valid)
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
                    "shared": shared, "sd_lo": sd_lo}
                branch_rows = _run_branches(
                    probe, model, z_own, z_donor, z_zero, z_query,
                    own_img_z, own_valid, donor_img_z, donor_valid,
                    zero_img_z, zero_valid, valid, tokens, subsets,
                    logit_subsets)
            row = {
                "record_id": rid,
                "n_target_positions": len(target_positions),
                "n_sd_positions": len(sd),
                "n_qc_positions": len(qc),
                "n_shared_positions": len(shared),
                "p_cross_sd_mean": (sum(p_sd) / len(p_sd)) if p_sd else None,
            }
            row.update(branch_rows)
            rows.append(row)
        except Exception as exc:
            errors.append({"idx": idx, "id": record.get("id"),
                           "error": f"{type(exc).__name__}: {exc}"})
            if len(errors) >= 3:
                break
        if (idx + 1) % 50 == 0:
            print(f"[sca_reader_attribution] {idx+1}/{len(records)} "
                  f"ok={len(rows)} err={len(errors)} "
                  f"elapsed={time.time()-t0:.1f}s", flush=True)
    probe.close()
    if errors:
        raise SystemExit(f"sca_reader_attribution errors: {errors[:5]}")
    all_keys = sorted({k for r in rows for k in r.keys()})
    metrics = {}
    reps = int(getattr(args, "bootstrap_reps", 2000))
    for k in all_keys:
        if k in ("record_id", "p_cross_sd_mean"):
            continue
        vals = [r.get(k) for r in rows if r.get(k) is not None]
        if vals and all(isinstance(v, (int, float)) and not isinstance(v, bool)
                        for v in vals):
            metrics[k] = sa.agg(rows, k, reps=reps, seed=seed)
    corr = {}
    sd_rows = [r for r in rows if r.get("p_cross_sd_mean") is not None]
    if wpath and sd_rows:
        pv = [r["p_cross_sd_mean"] for r in sd_rows]
        for key in (
                "donor_src_only_sd_ce_delta",
                "donor_mean_sd_ce_delta",
                "donor_resid_sd_ce_delta",
                "own_mean_sd_ce_delta",
                "own_perm_sd_ce_delta",
                "donor_no_src_sd_ce_delta"):
            vals = [r.get(key) for r in sd_rows]
            if vals and all(v is not None for v in vals):
                corr[key] = pearson(pv, vals)
    n_hi = sum(1 for r in rows if r.get("n_shared_positions", 0) > 0)
    out = {
        "schema": SCHEMA,
        "ckpt": args.ckpt, "ckpt_sha256": sa.sha256_file(Path(args.ckpt)),
        "manifest": args.manifest,
        "manifest_sha256": sa.sha256_file(Path(args.manifest)),
        "weights": wpath,
        "weights_sha256": (sa.sha256_file(Path(wpath)) if wpath else None),
        "script_sha256": sa.sha256_file(Path(__file__)),
        "device": str(device), "seed": seed,
        "n_records": len(records), "n_ok": len(rows),
        "n_errors": len(errors), "n_records_with_shared": n_hi,
        "n_modules": len(probe.module_keys),
        "metrics": metrics, "sd_p_cross_corr": corr, "rows": rows,
        "errors": errors[:50], "elapsed_s": time.time() - t0,
        "boundary": (
            "read-only decoder source-reader attribution: source-content "
            "branches (mean/residual/perm) and per-module single-swap branches "
            "across block SCAs + final SCA; no training/parameter update/"
            "default change; descriptive only, not a gate."),
    }
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(
        json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
    print(json.dumps({
        "n_ok": len(rows), "n_errors": len(errors), "n_shared": n_hi,
        "n_modules": len(probe.module_keys),
        "elapsed_s": out["elapsed_s"],
    }, ensure_ascii=False), flush=True)
    return 0
