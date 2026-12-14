#!/usr/bin/env python3
"""Compare legacy SSM state readout with zero-gated C/D/RMS migration.

Read-only checkpoint diagnostic: builds two models from the same checkpoint
cfg, loads the same tensors, and compares online image/text encodings on one
deterministic synthetic or real B=1 batch.  ``cd_rms`` at initialization has
C=1, D=gamma=0, so outputs should match ``state`` up to floating-point kernel
noise.  No optimizer, EMA update, queue commit or checkpoint write.

Usage:
  PYTHONPATH=. python dev/eval_ssm_readout_migration.py CKPT \
      --device cuda --dtype fp32 --output /tmp/ssm_migration.json
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from dev.common.ckpt import build_model, load_blob  # noqa: E402


def _compare(a, b):
    a = a.float()
    b = b.float()
    diff = (a - b).abs()
    scale = a.abs().max().clamp_min(1e-12)
    return {
        "shape": list(a.shape),
        "max_abs_diff": float(diff.max()),
        "mean_abs_diff": float(diff.mean()),
        "relative_max_to_a_max": float(diff.max() / scale),
        "allclose_fp32_1e-5": bool(torch.allclose(a, b, atol=1e-5, rtol=1e-5)),
    }


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("ckpt")
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--dtype", choices=["fp32", "bf16"], default="fp32")
    p.add_argument("--output", required=True)
    args = p.parse_args(argv)
    torch.manual_seed(282)
    blob = load_blob(args.ckpt)
    device = torch.device(args.device)
    dtype = torch.bfloat16 if args.dtype == "bf16" and device.type == "cuda" else torch.float32

    cfg_state, tok, legacy = build_model(blob, device, eval_mode=False)
    legacy.to(dtype=dtype).eval()
    cfg_state.ssm_readout = "cd_rms"
    cfg_cd, _, upgraded = build_model(
        {**blob, "cfg": cfg_state.__dict__}, device, eval_mode=False)
    upgraded.to(dtype=dtype).eval()
    loaded = upgraded.load_state_dict_for_restore(blob["model"], strict=True)
    upgraded.restore_missing_targets_from_online(blob["model"])
    upgraded.eval()

    # Deterministic content avoids downloading data and is sufficient for a
    # weight-path/forward equivalence check, not a semantic evaluation.
    image = torch.rand(1, 3, cfg_cd.image_size, cfg_cd.image_size,
                       device=device, dtype=dtype)
    ids = torch.randint(1, blob["vocab_size"], (1, cfg_cd.text_len), device=device)
    valid = torch.ones_like(ids, dtype=torch.bool)
    handles = []
    captured = {}

    def capture(name):
        def hook(_module, _args, output):
            captured[name] = output[0].detach()
        return hook

    for model_name, model in (("state", legacy), ("cd_rms", upgraded)):
        handles.append(model.text_online.head.register_forward_hook(
            lambda _m, _a, out, n=model_name: captured.setdefault(f"{n}_text_head", out)))
    try:
        with torch.no_grad():
            zi, vi = legacy.image_online(image)
            zt, vt = legacy.text_online(ids, valid=valid)
            yi, yi_valid = upgraded.image_online(image)
            yt, yt_valid = upgraded.text_online(ids, valid=valid)
    finally:
        for handle in handles:
            handle.remove()

    payload = {
        "ckpt": args.ckpt,
        "scope": "weight migration and one deterministic B=1 forward only; "
                 "not real-data geometry, gradient equivalence after training, "
                 "or semantic benefit",
        "cfg_ssm_selective": bool(cfg_cd.ssm_selective),
        "cfg_share_trunk": bool(cfg_cd.share_trunk),
        "raw_missing_keys_after_project_gate": list(loaded.missing_keys)[:30],
        "unexpected_keys": list(loaded.unexpected_keys),
        "image_final_z": _compare(zi, yi),
        "text_final_z": _compare(zt, yt),
        "valid_equal": bool(torch.equal(vi, yi_valid) and torch.equal(vt, yt_valid)),
        "new_readout_parameters": int(sum(
            p.numel() for name, p in upgraded.named_parameters()
            if ".readout." in name and "shared_online" in name)),
    }
    payload["text_head_pre_core"] = _compare(
        captured["state_text_head"], captured["cd_rms_text_head"])
    out = Path(args.output)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(payload, indent=2) + "\n")
    print(json.dumps(payload, indent=2))
    ok = (payload["image_final_z"]["allclose_fp32_1e-5"]
          and payload["text_final_z"]["allclose_fp32_1e-5"]
          and payload["text_head_pre_core"]["allclose_fp32_1e-5"])
    return 0 if ok else 2


if __name__ == "__main__":
    raise SystemExit(main())
