"""Generic read-only post-training eval_arm wrapper (bc + a_text + a_image).

Runs the shared reconstruction/source-faithfulness evaluator on one checkpoint
and writes per-run JSON files consumable by ``dev/probe.py eval_pair_bootstrap``.
Parameterized ckpt/manifest/split/runs; no training, no default change.
"""
from __future__ import annotations

import hashlib
import json
import time
from pathlib import Path

import torch

from dev.common import sca_attention as sa

SCHEMA = "eval-arm/v1"


def build_run_specs(args, records_bc, records_a):
    base_decl = {
        "input_set": "text_query+image_source",
        "target_modality": "text",
        "target_distribution": "controlled_detail_rewrite_completion_draft",
        "manifest": str(args.manifest_bc),
        "manifest_sha256": sa.sha256_file(Path(args.manifest_bc)),
        "split": str(args.split),
        "tokenizer": "SigLIPTokenizer",
        "precision": "fp32",
        "decoder_valid": "from manifest query/target; masked query at source_decidable",
        "seed": int(args.seed),
        "window_skips": [0],
        "window_size": None,
        "donor_policy": "cyclic",
    }
    shared_a = {
        k: v for k, v in base_decl.items()
        if k not in ("target_distribution", "manifest", "manifest_sha256", "split")
    }
    runs = [
        ("bc", records_bc, dict(base_decl), "cyclic"),
        ("a_text", records_a, {
            **shared_a, "input_set": "text_self", "target_modality": "text",
            "target_distribution": "caption0_observed_self",
            "manifest": str(args.manifest_a),
            "manifest_sha256": sa.sha256_file(Path(args.manifest_a)),
            "split": str(args.split), "donor_policy": "none",
        }, "none"),
        ("a_image", records_a, {
            **shared_a, "input_set": "image_self", "target_modality": "image",
            "target_distribution": "observed_image_self",
            "manifest": str(args.manifest_a),
            "manifest_sha256": sa.sha256_file(Path(args.manifest_a)),
            "split": str(args.split), "donor_policy": "none",
        }, "none"),
    ]
    wanted = [x.strip() for x in str(args.runs).split(",") if x.strip()]
    unknown = sorted(set(wanted) - {"bc", "a_text", "a_image"})
    if unknown:
        raise SystemExit(f"eval_arm unknown runs: {unknown}")
    return [r for r in runs if r[0] in wanted]


def run_cli(args):
    if isinstance(args, dict):
        from types import SimpleNamespace
        args = SimpleNamespace(**args)
    if not all((getattr(args, "tag", ""), getattr(args, "ckpt", ""),
                getattr(args, "manifest_bc", ""),
                getattr(args, "manifest_a", ""),
                getattr(args, "out_dir", ""), getattr(args, "split", ""))):
        raise SystemExit(
            "eval_arm needs --tag --ckpt --manifest-bc --manifest-a "
            "--out-dir --split")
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
    if not bool(getattr(cfg, "decoder_source_cross_attn", False)):
        raise SystemExit(
            "eval_arm fail-closed: ckpt cfg.decoder_source_cross_attn is not True")
    if str(getattr(cfg, "cross_text_source_access", "off")) == "append":
        raise SystemExit(
            "eval_arm fail-closed: unexpected cross_text_source_access=append")
    model.eval()
    for m in model.modules():
        m.eval()
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    records_bc, _ = rec.load_records(args.manifest_bc)
    records_a, _ = rec.load_records(args.manifest_a)
    loader = rec.make_cli_image_loader(cfg)
    runs = build_run_specs(args, records_bc, records_a)
    meta = {
        "schema": SCHEMA,
        "tag": args.tag,
        "ckpt": args.ckpt,
        "ckpt_sha256": sa.sha256_file(Path(args.ckpt)),
        "device": str(device),
        "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
        "torch": torch.__version__,
        "seed": seed,
        "bootstrap_reps": int(getattr(args, "bootstrap_reps", 2000)),
        "deterministic_flags": True,
        "decoder_source_cross_attn": bool(cfg.decoder_source_cross_attn),
        "n_records_bc": len(records_bc),
        "n_records_a": len(records_a),
        "evaluator_sha256": sa.sha256_file(Path(rec.__file__)),
        "source_faithfulness_contract": rec.boundary_contract().get(
            "source_faithfulness_contract"),
        "boundary": ("read-only post-training eval_arm under "
                     "source-faithfulness/v1; not a default/gate by itself"),
    }
    for name, records, decl, donor in runs:
        t0 = time.time()
        torch.manual_seed(seed)
        if device.type == "cuda":
            torch.cuda.manual_seed_all(seed)
            torch.cuda.empty_cache()
        out = rec.evaluate_windows(
            model, cfg, records, decl, tokenizer=tok, image_loader=loader,
            donor_policy=donor, seed=seed,
            bootstrap_reps=int(getattr(args, "bootstrap_reps", 2000)),
            window_skips=[0], window_size=None)
        out["meta"] = {
            **meta, "run": name, "input_set": decl["input_set"],
            "elapsed_s": time.time() - t0, "declaration": decl,
        }
        out["frozen"] = {
            "protocol_schema": rec.SCHEMA,
            "script_sha256": sa.sha256_file(Path(__file__)),
            "records_sha256": sa.sha256_file(Path(decl["manifest"])),
            "declaration_sha256": hashlib.sha256(
                json.dumps(decl, sort_keys=True, ensure_ascii=False).encode()
            ).hexdigest(),
        }
        p = out_dir / f"{args.tag}_{name}.json"
        p.write_text(json.dumps(out, ensure_ascii=False, indent=1),
                     encoding="utf-8")
        print(f"[eval_arm] tag={args.tag} run={name} n={len(records)} "
              f"elapsed={time.time()-t0:.1f}s out={p}", flush=True)
    return 0
