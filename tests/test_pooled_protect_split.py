"""池化侧坐标分配的斜投影口径与旧 checkpoint 迁移（DEV §2.2.163）。"""

import numpy as np
import torch

from model.config import config_from_checkpoint
from model.encoder import _pooled_protect_matrix


def _basis_npz(path, d=16, k=8):
    rng = np.random.default_rng(0)
    u = np.linalg.qr(rng.normal(size=(d, k)))[0].astype("float32")
    data = {}
    for side in ("image", "text"):
        data[f"{side}_basis"] = u
        data[f"{side}_std_head"] = np.exp(rng.normal(size=d)).astype("float32")
        data[f"{side}_std_core"] = np.exp(rng.normal(size=d)).astype("float32")
    np.savez(path, **data)


def test_head_and_core_projections_protect_their_own_functionals(tmp_path):
    path = tmp_path / "protect.npz"
    _basis_npz(path)
    z = np.load(path)
    for side in ("image", "text"):
        u = torch.from_numpy(z[f"{side}_basis"])
        sx = torch.from_numpy(z[f"{side}_std_head"])
        sy = torch.from_numpy(z[f"{side}_std_core"])
        ux = u / sx[:, None]
        uy = u * sy[:, None]
        for mode, protected in (("head", ux), ("core", uy)):
            r = _pooled_protect_matrix(path, side, 8, 16, mode=mode)
            assert torch.allclose(r @ r, r, atol=1e-5)
            # 行算子 R 固定被保护泛函的列：R Q = Q。
            assert torch.allclose(r @ protected, protected, atol=2e-5)
            other = uy if mode == "head" else ux
            assert not torch.allclose(r @ other, other, atol=1e-3)


def test_legacy_protected_checkpoint_defaults_to_core_only_when_enabled():
    old_off = config_from_checkpoint({"dim": 16, "pooled_protect_rank": 0})
    old_on = config_from_checkpoint({
        "dim": 16,
        "pooled_protect_rank": 8,
        "pooled_protect_basis": "legacy.npz",
    })
    explicit = config_from_checkpoint({
        "dim": 16,
        "pooled_protect_rank": 8,
        "pooled_protect_basis": "legacy.npz",
        "pooled_protect_mode": "head",
    })
    assert old_off.pooled_protect_mode == "head"
    assert old_on.pooled_protect_mode == "core"
    assert explicit.pooled_protect_mode == "head"
