"""Generic read-only style/meta/detail counterfactual probe on controlled rewrites."""
from __future__ import annotations

import json
import time
from pathlib import Path

import torch

from dev.common import sca_attention as sa

SCHEMA = "smi-probe/v1"


def build_rows(rw):
    base_caps = list(rw.get("base_captions") or [])
    n_base = len(base_caps)
    if n_base <= 0:
        raise ValueError("rewrites JSON needs non-empty base_captions")
    rows = []
    for i, cap in enumerate(base_caps):
        rows.append({
            "image_index": i, "category": "base", "subtype": "base",
            "variant_id": "base", "text": str(cap)})
    for r in rw.get("rows") or []:
        idx = int(r["image_index"])
        if idx < 0 or idx >= n_base:
            raise ValueError(f"image_index {idx} out of range [0,{n_base})")
        rows.append({
            "image_index": idx,
            "category": str(r["category"]),
            "subtype": str(r["subtype"]),
            "variant_id": str(r["variant_id"]),
            "text": str(r["text"]),
        })
    if len(rows) != n_base + len(rw.get("rows") or []):
        raise ValueError("row construction mismatch")
    return rows, n_base


def compute_q_geometry(q, records, n_base, sims):
    qf = q.detach().float()
    q_unit = torch.nn.functional.normalize(qf, dim=-1)
    base_q = qf[:n_base]
    base_unit = q_unit[:n_base]
    base_norm = base_q.norm(dim=-1)
    n = int(n_base)
    sim_base = base_unit @ base_unit.t()
    eye = torch.eye(n, dtype=sim_base.dtype)
    off_mean = float((sim_base - eye).sum() / max(1, n * (n - 1)))
    anisotropy = float(base_unit.mean(dim=0).norm())
    centered = base_q - base_q.mean(dim=0, keepdim=True)
    sv = torch.linalg.svdvals(centered.double())
    p = sv.pow(2)
    p = p / p.sum().clamp_min(1e-12)
    nz = p[p > 0]
    effrank = float(torch.exp(-(nz * torch.log(nz)).sum()))
    gaps = {}
    for cat in ("style", "meta", "detail"):
        vals = []
        for idx, r in enumerate(records):
            if r["category"] != cat:
                continue
            img = int(r["image_index"])
            own = float(sims[idx, img])
            other = float((sims[idx].sum() - sims[idx, img]) / max(1, n - 1))
            vals.append(own - other)
        gaps[cat] = (sum(vals) / len(vals)) if vals else None
    return {
        "base_q": {
            "n": n,
            "offdiag_mean_cos": off_mean,
            "anisotropy": anisotropy,
            "norm_mean": float(base_norm.mean()),
            "norm_std": float(base_norm.std(unbiased=False)),
            "centered_effrank": effrank,
        },
        "own_minus_other": gaps,
    }


def synthetic_test():
    torch.manual_seed(0)
    rw = {
        "base_captions": ["a cat on a mat", "a dog in the park", "a red bus"],
        "rows": [
            {"image_index": 0, "category": "style", "subtype": "s1",
             "variant_id": "v1", "text": "a cat on a mat in oil painting"},
            {"image_index": 1, "category": "meta", "subtype": "m1",
             "variant_id": "v1", "text": "a dog in the park photo"},
            {"image_index": 2, "category": "detail", "subtype": "d1",
             "variant_id": "v1", "text": "a red bus with white stripes"},
        ],
    }
    rows, n_base = build_rows(rw)
    assert n_base == 3 and len(rows) == 6
    q = torch.randn(len(rows), 8)
    sims = torch.nn.functional.normalize(q, dim=-1) @ torch.nn.functional.normalize(
        q[:n_base], dim=-1).t()
    geo = compute_q_geometry(q, rows, n_base, sims)
    assert geo["base_q"]["n"] == 3
    assert all(v is not None for v in geo["own_minus_other"].values())
    out = {"ok": True, "schema": SCHEMA, "n_base": n_base, "n_rows": len(rows)}
    print(json.dumps(out, ensure_ascii=False))
    return out


def run_cli(args):
    if isinstance(args, dict):
        from types import SimpleNamespace
        args = SimpleNamespace(**args)
    if getattr(args, "self_test", False) or getattr(args, "synthetic_test", False):
        return 0 if synthetic_test().get("ok") else 1
    if not all((getattr(args, "ckpt", ""), getattr(args, "rewrites", ""),
                getattr(args, "out_dir", ""))):
        raise SystemExit("smi_probe needs --ckpt --rewrites --out-dir")
    sa.set_deterministic()
    device = torch.device(getattr(args, "device", "cpu"))
    seed = int(getattr(args, "seed", 42))
    torch.manual_seed(seed)
    if device.type == "cuda":
        torch.cuda.manual_seed_all(seed)
    from data_prepare.hf_datasets import (
        DEFAULT_CHAT_TEMPLATE,
        caption_chat_messages,
        render_chat_template,
    )
    from dev.common.ckpt import build_model, load_blob

    rewrites_path = Path(args.rewrites)
    rw = json.loads(rewrites_path.read_text(encoding="utf-8"))
    rows, n_base = build_rows(rw)
    blob = load_blob(args.ckpt)
    cfg, tok, model = build_model(blob, device, eval_mode=True,
                                  disable_gauge=False)
    model.eval()
    for m in model.modules():
        m.eval()
    model.bfloat16()
    pad_id = int(tok.pad_id)
    text_len = int(getattr(cfg, "text_len", 64) or 64)
    ids_rows, valid_lens = [], []
    for r in rows:
        rendered = render_chat_template(
            tok, caption_chat_messages(r["text"], DEFAULT_CHAT_TEMPLATE),
            text_len, pad_id, chat_template=DEFAULT_CHAT_TEMPLATE)
        ids_rows.append(rendered["ids"])
        valid_lens.append(int(rendered["valid_length"]))
    ids_all = torch.tensor(ids_rows, dtype=torch.long)
    q_all = []
    t0 = time.time()
    bs = int(getattr(args, "batch_size", 64))
    with torch.no_grad():
        for s in range(0, len(rows), bs):
            x = ids_all[s:s + bs].to(device, non_blocking=True)
            _z, _valid = model.text_online(x, pad_id=pad_id)
            anchor = getattr(model.text_online, "_last_semantic_pool", None)
            if anchor is None:
                raise SystemExit("ckpt text_online did not expose _last_semantic_pool")
            q_all.append(anchor.detach().float().cpu())
    q = torch.cat(q_all, 0)
    if q.size(0) != len(rows) or not torch.isfinite(q).all():
        raise SystemExit("non-finite or missing SMI q readout")
    q_unit = torch.nn.functional.normalize(q, dim=-1)
    base_unit = q_unit[:n_base]
    sims = q_unit @ base_unit.t()
    records = []
    for idx, r in enumerate(rows):
        img = int(r["image_index"])
        own = sims[idx, img]
        cos_base = float((q_unit[idx] * q_unit[img]).sum())
        top1 = int(torch.argmax(sims[idx]).item())
        rank = int((sims[idx] > sims[idx, img]).sum().item()) + 1
        records.append({
            "image_index": img,
            "category": r["category"],
            "subtype": r["subtype"],
            "variant_id": r["variant_id"],
            "cos_base": cos_base,
            "one_minus_cos_base": 1.0 - cos_base,
            "own_anchor_sim": float(own),
            "base_anchor_rank": rank,
            "base_anchor_top1": bool(top1 == img),
        })
    groups = {}
    for key in ("category", "subtype"):
        vals = {}
        for rec in records:
            k = rec[key]
            vals.setdefault(k, []).append(rec["one_minus_cos_base"])
        groups[key] = {
            k: {"n": len(v), "mean_one_minus_cos": sum(v) / len(v)}
            for k, v in sorted(vals.items())
        }
    retrieval = {}
    for key in ("category", "subtype"):
        vals = {}
        for rec in records:
            k = rec[key]
            vals.setdefault(k, []).append(
                (float(rec["base_anchor_top1"]), float(rec["base_anchor_rank"])))
        retrieval[key] = {
            k: {
                "n": len(v),
                "top1": sum(x[0] for x in v) / len(v),
                "mean_rank": sum(x[1] for x in v) / len(v),
            }
            for k, v in sorted(vals.items())
        }
    geometry = compute_q_geometry(q, records, n_base, sims)
    tag = getattr(args, "tag", "") or "probe"
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    meta = {
        "schema": SCHEMA,
        "tag": tag,
        "ckpt": str(args.ckpt),
        "ckpt_sha256": sa.sha256_file(Path(args.ckpt)),
        "cfg_style_meta_invariance_weight": float(
            getattr(cfg, "style_meta_invariance_weight", 0.0) or 0.0),
        "cfg_geom": {
            k: getattr(cfg, k, None) for k in (
                "style_meta_invariance_ref_weight",
                "style_meta_invariance_ref_beta",
                "style_meta_invariance_sep_weight",
                "style_meta_invariance_sep_margin",
                "style_meta_invariance_queue_size",
                "style_meta_invariance_trust_weight",
                "style_meta_invariance_sap_grad_scale",
            )
        },
        "quiet": f"pgsa_nrs_enabled={bool(getattr(cfg, 'pgsa_nrs_enabled', False))}",
        "rewrites": str(rewrites_path),
        "rewrites_sha256": sa.sha256_file(rewrites_path),
        "protocol": {
            "readout": "text_online._last_semantic_pool (SAP semantic pool) -> fp32 L2 unit",
            "chat_template": "DEFAULT_CHAT_TEMPLATE single-caption assistant, "
                             f"text_len={text_len}",
            "device": str(device),
            "precision": "bf16 forward -> fp32 q",
            "n_base": n_base,
            "n_rows": len(rows),
            "base_anchors": f"{n_base} base q (own-base text-text retrieval)",
            "geometry": "base q offdiag mean cos / anisotropy / norm std / centered effrank "
                        "+ style/meta/detail own-minus-other gap",
        },
        "groups": groups,
        "retrieval": retrieval,
        "geometry": geometry,
        "elapsed_s": time.time() - t0,
    }
    (out_dir / f"smi_probe_{tag}.json").write_text(
        json.dumps(meta, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    (out_dir / f"smi_records_{tag}.json").write_text(
        json.dumps(records, ensure_ascii=False) + "\n", encoding="utf-8")
    torch.save({"q": q, "records": records, "meta": meta},
               out_dir / f"smi_q_{tag}.pt")
    print(json.dumps({
        "tag": tag, "ckpt_sha256": meta["ckpt_sha256"],
        "smi_weight": meta["cfg_style_meta_invariance_weight"],
        "groups": groups, "retrieval": retrieval, "geometry": geometry,
        "elapsed_s": meta["elapsed_s"],
    }, ensure_ascii=False)[:4000])
    return 0
