"""保护基标定的目标模式、多后缀与置换诊断（DEV §2.2.163 / frame-calibration §3.49）。"""

import importlib.util
import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / "experiments/2026-12-16_frame-calibration-cost/scripts/pooled_protect_basis.py"


def _load():
    name = "pooled_protect_basis_for_test"
    if name in sys.modules:
        return sys.modules[name]
    spec = importlib.util.spec_from_file_location(name, SCRIPT)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


def _features(n=80, d=16):
    g = torch.Generator().manual_seed(0)
    x = torch.randn(n, d, generator=g)
    y = torch.randn(n, d, generator=g)
    return {
        "image_precore_mean": x,
        "image_final_mean": y,
        "image_pool": torch.randn(n, 24, generator=g),
        "text_precore_mean": torch.randn(n, d, generator=g),
        "text_final_mean": torch.randn(n, d, generator=g),
        "text_frontend_mean": torch.randn(n, 20, generator=g),
        "text_pool": torch.randn(n, 24, generator=g),
    }


def _pairs():
    return {s: (f"{s}_precore_mean", f"{s}_final_mean", f"{s}_pool")
            for s in ("image", "text")}


def test_paired_targets_support_multiple_suffixes_and_cov_modes(monkeypatch):
    mod = _load()
    monkeypatch.setattr(mod.torch, "load", lambda *a, **kw: _features())
    out = mod.run("x.pt", rows=64, skip=0, k=8, lam=0.1, side_pairs=_pairs(),
                  target_mode="paired", paired_target_suffix="precore_mean,final_mean")
    assert out["target_mode"] == "paired"
    assert out["image_basis"].shape == (16, 8)
    cov = mod.run("x.pt", rows=64, skip=0, k=8, lam=0.1, side_pairs=_pairs(),
                  target_mode="paired_cov", paired_target_suffix="precore_mean")
    assert cov["target_mode"] == "paired_cov"
    assert cov["image_basis"].shape == (16, 8)


def test_target_shuffle_changes_basis_and_is_recorded(monkeypatch):
    mod = _load()
    monkeypatch.setattr(mod.torch, "load", lambda *a, **kw: _features())
    clean = mod.run("x.pt", rows=64, skip=0, k=8, lam=0.1, side_pairs=_pairs(),
                    target_mode="teacher")
    shuf = mod.run("x.pt", rows=64, skip=0, k=8, lam=0.1, side_pairs=_pairs(),
                   target_mode="teacher", shuffle_target_seed=3)
    assert shuf["shuffle_target_seed"] == 3
    assert abs(shuf["image_basis"] - clean["image_basis"]).max() > 1e-3
