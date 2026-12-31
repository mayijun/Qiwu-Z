"""Generic read-only source-usage geometry diagnostic.

Measures Z displacement D_s = ||z_own - z_donor|| at decoder input, zero /
query_only displacement, decoder CE/logit changes between own/donor and local
interpolation toward donor, and image-source Z displacement, broken down by
source_decidable / query_context / shared(p_cross>=threshold).
No training, no parameter update, no default change; descriptive only.
"""
from __future__ import annotations

import json
import math
import time
from pathlib import Path

import torch
import torch.nn.functional as F

from dev.common import sca_attention as sa

SCHEMA = "source-usage-geometry/v1"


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


def _pos_idx(positions, device):
    return torch.tensor(positions, dtype=torch.long, device=device)


def _l2_mean(t, positions):
    idx = _pos_idx(positions, t.device)
    return float(t[0, idx].float().norm(dim=-1).mean().item())


def branch_geometry(z_branches, logits_branches, logits_eps, tokens,
                    positions, alpha=0.1):
    """Geometry + readout metrics for one position subset."""
    if not positions:
        return None
    zo = z_branches["own"]
    zd = z_branches["donor"]
    zz = z_branches["zero"]
    zq = z_branches["query_only"]
    idx = _pos_idx(positions, zo.device)
    d_base = _l2_mean(zo - zd, positions)
    d_zero = _l2_mean(zo - zz, positions)
    d_query = _l2_mean(zo - zq, positions)
    z_rms = _l2_mean(zo, positions)
    dim = int(zo.shape[-1])
    cos = float(F.cosine_similarity(
        zo[0, idx].float(), zd[0, idx].float(), dim=-1).mean().item())
    ce_own = ce_at(logits_branches["own"], tokens, positions)
    ce_donor = ce_at(logits_branches["donor"], tokens, positions)
    ce_zero = ce_at(logits_branches["zero"], tokens, positions)
    ce_query = ce_at(logits_branches["query_only"], tokens, positions)
    ce_eps = ce_at(logits_eps, tokens, positions)
    ld = (logits_branches["own"][0, idx].float()
          - logits_branches["donor"][0, idx].float())
    logit_rms = float(ld.norm(dim=-1).mean().item())
    return {
        "n_pos": len(positions),
        "D_base": d_base,
        "D_base_per_sqrt_d": d_base / math.sqrt(dim),
        "D_base_ratio_z": d_base / max(z_rms, 1e-8),
        "D_zero": d_zero,
        "D_query": d_query,
        "z_rms": z_rms,
        "cos_own_donor": cos,
        "ce_own": ce_own,
        "ce_donor": ce_donor,
        "ce_zero": ce_zero,
        "ce_query": ce_query,
        "ce_delta_donor": None if ce_donor is None else ce_donor - ce_own,
        "ce_delta_zero": None if ce_zero is None else ce_zero - ce_own,
        "ce_delta_query": None if ce_query is None else ce_query - ce_own,
        "ce_slope_local": None if ce_eps is None else (ce_eps - ce_own) / alpha,
        "logit_rms_donor": logit_rms,
        "logit_rms_per_D_base": logit_rms / max(d_base, 1e-8),
    }


def synthetic_test():
    torch.manual_seed(0)
    N, L, D = 1, 6, 4
    zo = torch.randn(N, L, D)
    zd = zo + 0.5 * torch.randn(N, L, D)
    zz = torch.zeros_like(zo)
    zq = torch.zeros_like(zo)
    logits = torch.randn(N, L, 10)
    logits_d = logits + 0.2 * torch.randn_like(logits)
    logits_z = logits + 0.1 * torch.randn_like(logits)
    logits_q = logits + 0.3 * torch.randn_like(logits)
    logits_e = logits + 0.1 * (logits_d - logits)
    tokens = torch.randint(0, 10, (N, L))
    out = branch_geometry(
        {"own": zo, "donor": zd, "zero": zz, "query_only": zq},
        {"own": logits, "donor": logits_d, "zero": logits_z,
         "query_only": logits_q},
        logits_e, tokens, [1, 2, 3])
    assert out is not None and all(
        v is None or math.isfinite(v) for v in out.values())
    res = {"ok": True, "schema": SCHEMA, "n_pos": out["n_pos"],
           "D_base": out["D_base"]}
    print(json.dumps(res, ensure_ascii=False))
    return res


def run_cli(args):
    if isinstance(args, dict):
        from types import SimpleNamespace
        args = SimpleNamespace(**args)
    if getattr(args, "self_test", False) or getattr(args, "synthetic_test", False):
        return 0 if synthetic_test().get("ok") else 1
    if not all((getattr(args, "ckpt", ""), getattr(args, "manifest", ""),
                getattr(args, "out", ""))):
        raise SystemExit("source_usage_geometry needs --ckpt --manifest --out")
    sa.set_deterministic()
    device = torch.device(getattr(args, "device", "cpu"))
    seed = int(getattr(args, "seed", 42))
    torch.manual_seed(seed)
    if device.type == "cuda":
        torch.cuda.manual_seed_all(seed)
    from dev.common.ckpt import build_model, load_blob
    from dev.common import reconstruction_eval as rec

    blob = load_blob(args.ckpt)
    cfg, tok, model = build_model(blob, device, eval_mode=True,
                                  disable_gauge=False)
    model.eval()
    for m in model.modules():
        m.eval()
    if not bool(getattr(cfg, "decoder_source_cross_attn", False)):
        raise SystemExit(
            "source_usage_geometry fail-closed: decoder_source_cross_attn is not True")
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
    alpha = float(getattr(args, "alpha", 0.1))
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
                srcs = {
                    "own": (own_img_z, own_valid),
                    "donor": (donor_img_z, donor_valid),
                    "zero": (torch.zeros_like(own_img_z), own_valid),
                    "query_only": (torch.zeros_like(own_img_z),
                                   torch.zeros_like(own_valid)),
                }
                z_b, logits_b = {}, {}
                for b, (src_z, src_valid) in srcs.items():
                    z = model.txt_from_img(
                        q_z, src_z, q_valid=q_valid, source_valid=src_valid)
                    z_b[b] = z
                    logits_b[b] = model.text_decoder(
                        z, valid=valid, source=src_z, source_valid=src_valid)
                z_eps = z_b["own"] + alpha * (z_b["donor"] - z_b["own"])
                logits_eps = model.text_decoder(
                    z_eps, valid=valid, source=own_img_z, source_valid=own_valid)
                iv = own_valid[0].bool()
                if bool(iv.any()):
                    d_img = float((own_img_z - donor_img_z)[0, iv].float()
                                  .norm(dim=-1).mean())
                    img_rms = float(own_img_z[0, iv].float()
                                    .norm(dim=-1).mean())
                else:
                    d_img, img_rms = 0.0, 0.0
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
            sd_lo = [p for p in sd
                     if float(pmap.get(p, 0.0)) < threshold]
            subsets = {"all_tgt": target_positions, "sd": sd, "qc": qc,
                       "shared": shared, "sd_lo": sd_lo}
            row = {
                "record_id": rid,
                "n_target_positions": len(target_positions),
                "n_sd_positions": len(sd), "n_qc_positions": len(qc),
                "n_shared_positions": len(shared),
                "p_cross_sd_mean": (sum(p_sd) / len(p_sd)) if p_sd else None,
                "p_cross_sd_max": max(p_sd) if p_sd else None,
                "d_img": d_img, "img_rms": img_rms,
                "d_img_ratio_img_rms": d_img / max(img_rms, 1e-8),
            }
            for sname, pos in subsets.items():
                g = branch_geometry(z_b, logits_b, logits_eps, tokens, pos,
                                    alpha=alpha)
                if g is None:
                    continue
                for k, v in g.items():
                    row[f"{sname}_{k}"] = v
            rows.append(row)
        except Exception as exc:
            errors.append({"idx": idx, "id": record.get("id"),
                           "error": f"{type(exc).__name__}: {exc}"})
            if len(errors) >= 3:
                break
        if (idx + 1) % 50 == 0:
            print(f"[source_usage_geometry] {idx+1}/{len(records)} "
                  f"ok={len(rows)} err={len(errors)} "
                  f"elapsed={time.time()-t0:.1f}s", flush=True)
    if errors:
        raise SystemExit(f"source_usage_geometry errors: {errors[:5]}")
    reps = int(getattr(args, "bootstrap_reps", 1000))
    metrics = {}
    all_keys = sorted({k for r in rows for k in r.keys()})
    for k in all_keys:
        if k == "record_id":
            continue
        vals = [r.get(k) for r in rows if r.get(k) is not None]
        if vals and all(isinstance(v, (int, float)) and not isinstance(v, bool)
                        for v in vals):
            metrics[k] = sa.agg(rows, k, reps=reps, seed=seed)
    corr = {}
    sd_rows = [r for r in rows if r.get("p_cross_sd_mean") is not None]
    if wpath and sd_rows:
        pv = [r["p_cross_sd_mean"] for r in sd_rows]
        for key in ("sd_D_base", "sd_D_base_ratio_z", "sd_ce_delta_donor",
                    "sd_ce_slope_local", "sd_logit_rms_donor"):
            vals = [r.get(key) for r in sd_rows]
            if all(v is not None for v in vals):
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
        "device": str(device), "seed": seed, "alpha": alpha,
        "n_records": len(records), "n_ok": len(rows),
        "n_errors": len(errors), "n_records_with_shared": n_hi,
        "metrics": metrics, "sd_p_cross_corr": corr, "rows": rows,
        "errors": errors[:50], "elapsed_s": time.time() - t0,
        "boundary": (
            "read-only source-usage geometry diagnostic; no training/"
            "parameter update/default change; D_base=mean token L2 "
            "||z_own-z_donor|| at decoder input; shared=source_decidable & "
            "p_cross>=threshold; ce_slope_local finite-difference alpha "
            "toward donor; descriptive geometry/readout decomposition, not a gate"),
    }
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(
        json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
    keys = [k for k in ("sd_D_base", "sd_D_base_ratio_z", "sd_ce_delta_donor",
                        "sd_ce_slope_local", "sd_logit_rms_donor",
                        "qc_D_base", "qc_ce_delta_donor",
                        "shared_D_base", "shared_ce_delta_donor",
                        "d_img_ratio_img_rms") if k in metrics]
    print(json.dumps({
        "n_ok": len(rows), "n_errors": len(errors),
        "n_records_with_shared": n_hi,
        "metrics": {k: metrics[k]["records"] for k in keys},
        "corr": corr, "elapsed_s": out["elapsed_s"],
    }, ensure_ascii=False), flush=True)
    return 0
