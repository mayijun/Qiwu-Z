"""池化侧坐标分配的斜投影口径与旧 checkpoint 迁移（DEV §2.2.163）。"""

import numpy as np
import torch

from dev.export_eval_pooled_features import postpool_protect_means
from model.config import config_from_checkpoint
from model.encoder import _pooled_protect_matrix, _pooled_protect_split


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


def test_postpool_split_equals_token_level_split_after_masked_mean(tmp_path):
    path = tmp_path / "protect.npz"
    _basis_npz(path)
    torch.manual_seed(3)
    n, length, d, rank = 4, 7, 16, 8
    pre_i = torch.randn(n, length, d)
    core_i = torch.randn(n, length, d)
    pre_t = torch.randn(n, length, d)
    core_t = torch.randn(n, length, d)
    valid_i = torch.tensor([[1, 1, 1, 0, 0, 0, 0], [1, 1, 1, 1, 1, 0, 0],
                            [1, 0, 0, 0, 0, 0, 0], [1, 1, 1, 1, 1, 1, 1]], dtype=torch.bool)
    valid_t = torch.tensor([[1, 1, 0, 0, 0, 0, 0], [1, 1, 1, 1, 0, 0, 0],
                            [1, 1, 1, 0, 0, 0, 0], [1, 1, 1, 1, 1, 0, 0]], dtype=torch.bool)

    def masked_mean(x, valid):
        w = valid.unsqueeze(-1).float()
        return (x * w).sum(1) / w.sum(1).clamp_min(1.0)

    pooled = []
    for side, pre, core, valid in (("image", pre_i, core_i, valid_i),
                                   ("text", pre_t, core_t, valid_t)):
        a = _pooled_protect_matrix(path, side, rank, d, mode="head")
        token_z = _pooled_protect_split(pre, core, a)
        pooled.append(masked_mean(token_z, valid))
    got_i, got_t = postpool_protect_means(
        masked_mean(pre_i, valid_i), masked_mean(core_i, valid_i),
        masked_mean(pre_t, valid_t), masked_mean(core_t, valid_t),
        basis=str(path), rank=rank, mode="head")
    assert torch.allclose(got_i, pooled[0], atol=2e-6)
    assert torch.allclose(got_t, pooled[1], atol=2e-6)
    # 输入不被就地修改；旧 final 键仍由调用方保留。
    assert got_i is not core_i and got_t is not core_t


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
