"""Generic read-only manifest image audit: every image path exists and opens."""
from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path

from PIL import Image

SCHEMA = "manifest-image-audit/v1"


def _parse_remaps(remaps):
    out = []
    for s in remaps or []:
        if isinstance(s, (tuple, list)) and len(s) == 2:
            old, new = str(s[0]), str(s[1])
        else:
            if "=" not in str(s):
                raise ValueError(f"--remap expects OLD=NEW, got {s!r}")
            old, new = str(s).split("=", 1)
        if not old:
            raise ValueError(f"--remap OLD must be non-empty: {s!r}")
        out.append((old, new))
    return out


def _resolve(path_str: str, manifest: Path, remaps, relative_to_manifest: bool):
    p = str(path_str)
    for old, new in remaps:
        if p.startswith(old):
            p = new + p[len(old):]
            break
    pp = Path(p)
    if relative_to_manifest and not pp.is_absolute():
        pp = manifest.parent / pp
    return pp


def audit_manifest(manifest, remaps=None, relative_to_manifest=False,
                   max_examples=10, decode=True):
    mpath = Path(manifest)
    rows = []
    for line in mpath.read_text(encoding="utf-8").splitlines():
        if line.strip():
            rows.append(json.loads(line))
    paths = []
    for r in rows:
        p = r.get("image_path")
        if p is None:
            p = r.get("image")
        if p is None:
            p = r.get("path")
        if p is not None:
            paths.append(str(p))
    unique = sorted(set(paths))
    rms = _parse_remaps(remaps)
    ok = 0
    missing, failed = [], []
    sizes = Counter()
    for p in unique:
        pp = _resolve(p, mpath, rms, bool(relative_to_manifest))
        if not pp.is_file():
            missing.append(str(pp))
            continue
        try:
            if decode:
                with Image.open(pp) as im:
                    im.load()
                    sizes[f"{im.width}x{im.height}"] += 1
            else:
                with Image.open(pp) as im:
                    sizes[f"{im.width}x{im.height}"] += 1
            ok += 1
        except Exception as e:
            failed.append({"path": str(pp), "error": f"{type(e).__name__}: {e}"})
    n = max(0, int(max_examples))
    out = {
        "schema": SCHEMA,
        "manifest": str(manifest),
        "n_records": len(rows),
        "n_records_with_path": len(paths),
        "n_unique_paths": len(unique),
        "n_ok": ok,
        "n_missing": len(missing),
        "n_failed": len(failed),
        "missing_examples": missing[:n],
        "failed_examples": failed[:n],
        "sizes": dict(sizes),
        "pass": (len(unique) > 0 and len(missing) == 0 and len(failed) == 0
                 and ok == len(unique)),
        "boundary": "read-only image existence/decode audit; does not verify captions or splits",
    }
    return out


def run_cli(args):
    if isinstance(args, dict):
        from types import SimpleNamespace
        args = SimpleNamespace(**args)
    if not getattr(args, "manifest", ""):
        raise SystemExit("manifest_image_audit needs --manifest")
    out = audit_manifest(
        args.manifest,
        remaps=getattr(args, "remap", None),
        relative_to_manifest=bool(getattr(args, "relative_to_manifest", False)),
        max_examples=int(getattr(args, "max_examples", 10)),
        decode=not bool(getattr(args, "no_decode", False)),
    )
    outp = getattr(args, "out", "") or ""
    if outp:
        Path(outp).parent.mkdir(parents=True, exist_ok=True)
        Path(outp).write_text(json.dumps(out, ensure_ascii=False, indent=2) + "\n",
                              encoding="utf-8")
    print(json.dumps({k: out[k] for k in (
        "n_records", "n_unique_paths", "n_ok", "n_missing", "n_failed", "pass")},
        ensure_ascii=False))
    return 0 if out["pass"] else 1
