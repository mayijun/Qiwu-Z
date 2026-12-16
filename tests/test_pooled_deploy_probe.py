"""Pooled post-pool 部署探针的窗口门禁与配对零分布接口（DEV §2.2.163 / §3.47–§3.48）。"""

import importlib.util
import sys
from pathlib import Path

import pytest
import torch

ROOT = Path(__file__).resolve().parents[1]
SCRIPT = (ROOT / "experiments/2026-12-16_frame-calibration-cost/scripts/tap_mix_probe.py")


def _load_module():
    name = "tap_mix_probe_for_deploy_test"
    if name in sys.modules:
        return sys.modules[name]
    spec = importlib.util.spec_from_file_location(name, SCRIPT)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    assert spec.loader is not None
    spec.loader.exec_module(mod)
    return mod


def _features(ckpt_sha, n=16):
    d = {
        "image_pool": torch.randn(n, 8),
        "text_pool": torch.randn(n, 8),
        "image_precore_mean": torch.randn(n, 16),
        "text_precore_mean": torch.randn(n, 16),
        "image_final_mean": torch.randn(n, 16),
        "text_final_mean": torch.randn(n, 16),
        "image_paths": [f"img_{i}.jpg" for i in range(n)],
        "text_length": torch.full((n,), 8),
        "meta": {"ckpt_sha256": ckpt_sha},
    }
    return d


def _basis(path):
    import numpy as np
    rng = np.random.default_rng(0)
    u = np.linalg.qr(rng.normal(size=(16, 8)))[0].astype("float32")
    data = {}
    for side in ("image", "text"):
        data[f"{side}_basis"] = u
        data[f"{side}_std_head"] = np.ones(16, dtype="float32")
        data[f"{side}_std_core"] = np.ones(16, dtype="float32")
    np.savez(path, **data)


def test_deploy_rejects_cross_ckpt_and_overlapping_slices(tmp_path, monkeypatch):
    mod = _load_module()
    fb = _features("a" * 64)
    eb = _features("b" * 64)
    basis = tmp_path / "b.npz"
    _basis(basis)
    loads = iter([fb, eb])
    monkeypatch.setattr(mod.torch, "load", lambda *a, **kw: next(loads))
    with pytest.raises(SystemExit, match="ckpt_sha256"):
        mod.run_deploy("fit.pt", "eval.pt", tap_a=("image_precore_mean", "text_precore_mean"),
                       tap_b=("image_final_mean", "text_final_mean"), fit_start=0, fit_rows=8,
                       eval_start=0, eval_rows=8, lam=0.1, split_ks=[0], mode="obl_head",
                       basis_npz=str(basis))
    monkeypatch.setattr(mod.torch, "load", lambda *a, **kw: fb)
    with pytest.raises(SystemExit, match="slice 重叠"):
        mod.run_deploy("same.pt", "", tap_a=("image_precore_mean", "text_precore_mean"),
                       tap_b=("image_final_mean", "text_final_mean"), fit_start=0, fit_rows=8,
                       eval_start=4, eval_rows=8, lam=0.1, split_ks=[0], mode="obl_head",
                       basis_npz=str(basis))


def test_deploy_rejects_path_overlap_and_missing_identity(tmp_path, monkeypatch):
    mod = _load_module()
    fb = _features("a" * 64)
    eb = _features("a" * 64)
    # 独立 eval 文件复用同一批图像名，模拟路径泄漏；行号不同也必须拒绝。
    eb["image_paths"] = [f"new_{i}.jpg" for i in range(8)] + [f"img_{i}.jpg" for i in range(8)]
    basis = tmp_path / "b.npz"
    _basis(basis)
    loads = iter([fb, eb])
    monkeypatch.setattr(mod.torch, "load", lambda *a, **kw: next(loads))
    with pytest.raises(SystemExit, match="图像路径"):
        mod.run_deploy("fit.pt", "eval.pt", tap_a=("image_precore_mean", "text_precore_mean"),
                       tap_b=("image_final_mean", "text_final_mean"), fit_start=0, fit_rows=8,
                       eval_start=8, eval_rows=8, lam=0.1, split_ks=[0], mode="obl_head",
                       basis_npz=str(basis))
    for d in (fb, eb):
        d.pop("image_paths")
    loads = iter([fb, eb])
    with pytest.raises(SystemExit, match="缺少 image_paths"):
        mod.run_deploy("fit.pt", "eval.pt", tap_a=("image_precore_mean", "text_precore_mean"),
                       tap_b=("image_final_mean", "text_final_mean"), fit_start=0, fit_rows=8,
                       eval_start=8, eval_rows=8, lam=0.1, split_ks=[0], mode="obl_head",
                       basis_npz=str(basis))


def test_paired_frame_null_requires_and_runs_with_paired_frames(tmp_path, monkeypatch):
    mod = _load_module()
    fb = _features("a" * 64, n=16)
    eb = _features("a" * 64, n=16)
    eb["image_paths"] = [f"eval_{i}.jpg" for i in range(16)]
    basis = tmp_path / "b.npz"
    _basis(basis)
    common = dict(
        tap_a=("image_precore_mean", "text_precore_mean"),
        tap_b=("image_final_mean", "text_final_mean"), fit_start=0, fit_rows=8,
        eval_start=8, eval_rows=8, lam=0.1, split_ks=[0], mode="obl_head",
        basis_npz=str(basis))
    loads = iter([fb, eb])
    monkeypatch.setattr(mod.torch, "load", lambda *a, **kw: next(loads))
    with pytest.raises(SystemExit, match="只用于纯配对帧"):
        mod.run_deploy("fit.pt", "eval.pt", **common,
                       paired_frames="", shuffle_fit_pairs_seed=1)
    loads = iter([fb, eb])
    out = mod.run_deploy("fit.pt", "eval.pt", **common,
                         paired_frames="16", shuffle_fit_pairs_seed=1)
    assert out["shuffle_fit_pairs_seed"] == 1
    assert "procrustes" in out["paired_frames"]["0"]
    assert "cca_k16" in out["paired_frames"]["0"]


def test_deploy_random_basis_and_paired_ridge_run_without_npz(tmp_path, monkeypatch):
    mod = _load_module()
    fb = _features("a" * 64, n=16)
    eb = _features("a" * 64, n=16)
    eb["image_paths"] = [f"eval_{i}.jpg" for i in range(16)]
    loads = iter([fb, eb])
    monkeypatch.setattr(mod.torch, "load", lambda *a, **kw: next(loads))
    out = mod.run_deploy(
        "fit.pt", "eval.pt", tap_a=("image_precore_mean", "text_precore_mean"),
        tap_b=("image_final_mean", "text_final_mean"), fit_start=0, fit_rows=8,
        eval_start=8, eval_rows=8, lam=0.1, split_ks=[8], mode="obl_head",
        basis_npz="", basis_kind="random", basis_seed=0, paired_ridges="0.1")
    assert out["basis_kind"] == "random"
    assert "8" in out["paired_ridges"]
    assert "lam0.1" in out["paired_ridges"]["8"]
