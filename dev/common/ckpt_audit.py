"""Generic read-only checkpoint preflight/postflight audit."""
from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path

import torch

SCHEMA = "ckpt-audit/v1"


def _sha(p: Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def _parse_kv(s: str):
    if "=" not in s:
        raise ValueError(f"--expect expects KEY=VALUE, got {s!r}")
    k, v = s.split("=", 1)
    if not k:
        raise ValueError(f"--expect KEY must be non-empty: {s!r}")
    try:
        val = json.loads(v)
    except Exception:
        val = v
    return k, val


def _match(got, want):
    if isinstance(want, bool):
        return isinstance(got, bool) and got == want
    if isinstance(want, (int, float)) and not isinstance(want, bool):
        if isinstance(got, bool) or got is None:
            return False
        try:
            return math.isfinite(float(got)) and abs(float(got) - float(want)) <= 1e-12
        except (TypeError, ValueError):
            return False
    if isinstance(want, list):
        return isinstance(got, (list, tuple)) and list(got) == want
    if isinstance(want, dict):
        return isinstance(got, dict) and got == want
    return got == want


def audit_ckpt(ckpt, expect_step=None, expect=None, expect_json=None,
               require_prefixes=None, require_nonzero_prefixes=None,
               forbid_substrings=None, require_finite=True):
    p = Path(ckpt)
    ck = torch.load(p, map_location="cpu", weights_only=False)
    if not isinstance(ck, dict):
        raise SystemExit("ckpt_audit fail-closed: checkpoint is not a dict")
    cfg = ck.get("cfg")
    if hasattr(cfg, "__dict__"):
        cfg = cfg.__dict__
    cfg = dict(cfg or {})
    msd = ck.get("model")
    if msd is None:
        msd = ck.get("model_state_dict")
    if msd is None:
        msd = ck.get("state_dict")
    if not isinstance(msd, dict):
        raise SystemExit("ckpt_audit fail-closed: model state dict missing")
    expected = {}
    if expect_json:
        d = json.loads(Path(expect_json).read_text(encoding="utf-8"))
        if not isinstance(d, dict):
            raise SystemExit("ckpt_audit: --expect-json must contain a JSON object")
        expected.update(d)
    for item in expect or []:
        k, v = _parse_kv(item)
        expected[k] = v
    mismatches = []
    for k, want in expected.items():
        got = cfg.get(k)
        if not _match(got, want):
            mismatches.append({"key": k, "want": want, "got": got})
    step = ck.get("step")
    step_ok = True if expect_step is None else (step == int(expect_step))
    weights_finite = True
    total_numel = 0
    for v in msd.values():
        if hasattr(v, "numel"):
            total_numel += int(v.numel())
            if require_finite and hasattr(v, "is_floating_point") and v.is_floating_point():
                if not bool(torch.isfinite(v.float()).all()):
                    weights_finite = False
    prefix_stats = {}
    for pref in require_prefixes or []:
        keys = [k for k in msd if k.startswith(pref)]
        param_count = int(sum(msd[k].numel() for k in keys
                              if hasattr(msd[k], "numel")))
        finite = True
        any_nonzero = False
        for k in keys:
            v = msd[k]
            if hasattr(v, "is_floating_point") and v.is_floating_point():
                if not bool(torch.isfinite(v.float()).all()):
                    finite = False
                if float(v.float().abs().sum()) > 0.0:
                    any_nonzero = True
        prefix_stats[pref] = {"key_count": len(keys), "param_count": param_count,
                              "finite": finite, "any_nonzero": any_nonzero}
    nonzero_prefixes = list(require_nonzero_prefixes or [])
    for pref in nonzero_prefixes:
        if pref not in prefix_stats:
            keys = [k for k in msd if k.startswith(pref)]
            param_count = int(sum(msd[k].numel() for k in keys
                                  if hasattr(msd[k], "numel")))
            finite = all(bool(torch.isfinite(msd[k].float()).all())
                         for k in keys if hasattr(msd[k], "is_floating_point")
                         and msd[k].is_floating_point())
            any_nonzero = any(float(msd[k].float().abs().sum()) > 0.0
                              for k in keys if hasattr(msd[k], "is_floating_point")
                              and msd[k].is_floating_point())
            prefix_stats[pref] = {"key_count": len(keys), "param_count": param_count,
                                  "finite": finite, "any_nonzero": any_nonzero}
    prefix_ok = all(
        v["key_count"] > 0 and v["finite"]
        and (v["any_nonzero"] if pref in nonzero_prefixes else True)
        for pref, v in prefix_stats.items())
    forbidden = sorted({k for k in msd for sub in (forbid_substrings or [])
                        if sub and sub in k})
    forbidden_ok = len(forbidden) == 0
    pass_ = bool(step_ok and not mismatches and weights_finite and prefix_ok
                 and forbidden_ok)
    return {
        "schema": SCHEMA,
        "ckpt": str(ckpt),
        "ckpt_sha256": _sha(p),
        "step": step,
        "expect_step": expect_step,
        "step_ok": step_ok,
        "expected": expected,
        "cfg_mismatch": mismatches,
        "model_key_count": len(msd),
        "model_total_numel": total_numel,
        "weights_finite": weights_finite,
        "prefix_stats": prefix_stats,
        "prefix_ok": prefix_ok,
        "forbidden_substrings": list(forbid_substrings or []),
        "forbidden_keys_examples": forbidden[:20],
        "forbidden_ok": forbidden_ok,
        "pass": pass_,
        "boundary": "read-only checkpoint metadata/weights audit; no model quality or training claim",
    }


def run_cli(args):
    if isinstance(args, dict):
        from types import SimpleNamespace
        args = SimpleNamespace(**args)
    if not getattr(args, "ckpt", ""):
        raise SystemExit("ckpt_audit needs --ckpt")
    out = audit_ckpt(
        args.ckpt,
        expect_step=getattr(args, "expect_step", None),
        expect=getattr(args, "expect", None),
        expect_json=getattr(args, "expect_json", "") or None,
        require_prefixes=getattr(args, "require_prefix", None),
        require_nonzero_prefixes=getattr(args, "require_nonzero_prefix", None),
        forbid_substrings=getattr(args, "forbid_key_substring", None),
        require_finite=not bool(getattr(args, "no_finite_check", False)),
    )
    outp = getattr(args, "out", "") or ""
    if outp:
        Path(outp).parent.mkdir(parents=True, exist_ok=True)
        Path(outp).write_text(json.dumps(out, ensure_ascii=False, indent=2) + "\n",
                              encoding="utf-8")
    print(json.dumps({
        "pass": out["pass"], "step": out["step"],
        "step_ok": out["step_ok"],
        "cfg_mismatch": out["cfg_mismatch"],
        "weights_finite": out["weights_finite"],
        "model_key_count": out["model_key_count"],
        "model_total_numel": out["model_total_numel"],
        "prefix_ok": out["prefix_ok"],
        "forbidden_ok": out["forbidden_ok"],
    }, ensure_ascii=False))
    return 0 if out["pass"] else 1
