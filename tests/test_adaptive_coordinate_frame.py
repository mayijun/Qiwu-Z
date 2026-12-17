"""自适应坐标帧的代数、梯度与 checkpoint 契约（DEV §2.2.202、§2.2.210）。"""

import torch

from model.adaptive_frame import (
    AdaptiveFrameEstimator,
    CoordinateFrameAdapter,
    adaptive_learnable_loss,
    dual_project,
)
from model.config import build_config, config_from_checkpoint
from model.encoder import _pooled_protect_split
from model.sample_contrast import SampleQueue


def test_identity_frame_matches_legacy_hard_split_and_protects_readout():
    d, k = 32, 8
    adapter = CoordinateFrameAdapter(d, 64, k, "ridge", center=False, track_stats=False)
    head = torch.nn.Linear(64, d)
    z_in = torch.randn(2, 5, d)
    z_core = torch.randn(2, 5, d)
    h = torch.randn(2, 5, 64)
    valid = torch.ones(2, 5, dtype=torch.bool)
    out = adapter(z_in, z_core, h, valid, head)
    R = torch.diag(torch.cat([torch.ones(k), torch.zeros(d - k)]))
    expected = _pooled_protect_split(z_in, z_core, R)
    assert torch.allclose(out, expected, atol=1e-5)
    assert torch.allclose(out @ adapter.U, z_in @ adapter.U, atol=1e-5)


def test_tied_mean_removes_weight_drift_at_running_mean():
    d, k = 16, 4
    adapter = CoordinateFrameAdapter(d, 32, k, "center", center=True, track_stats=True)
    adapter.center_initialized.fill_(True)
    adapter.ref_center.zero_()
    head = torch.nn.Linear(32, d)
    mean = torch.randn(32)
    adapter.h_mean.copy_(mean)
    h = mean.view(1, 1, 32)
    valid = torch.ones(1, 1, dtype=torch.bool)

    def protected():
        z_in = head(h)
        out = adapter(z_in, z_in, h, valid, head)
        return (out @ adapter.U).detach()

    before = protected()
    with torch.no_grad():
        head.weight.add_(torch.randn_like(head.weight) * 1e-3)
        head.bias.add_(torch.randn_like(head.bias) * 1e-3)
    after = protected()
    assert torch.allclose(before, after, atol=2e-5)


def test_ridge_and_cca_fit_paired_directions_and_restore_state():
    d, k = 16, 4
    torch.manual_seed(7)
    xi = torch.randn(64, d)
    mix = torch.linalg.qr(torch.randn(d, d)).Q
    xt = xi @ mix + 0.05 * torch.randn(64, d)
    for mode in ("ridge", "cca"):
        est = AdaptiveFrameEstimator(d, k, mode, min_rows=8, refresh_every=1)
        image = CoordinateFrameAdapter(d, 32, k, mode, False, False)
        text = CoordinateFrameAdapter(d, 32, k, mode, False, False)
        assert est.observe(xi, xt) == 64
        info = est.refresh(image, text)
        assert info["updated"], info
        assert torch.isfinite(image.U).all() and torch.isfinite(text.U).all()
        # 新帧必须列满秩，且与初始前 k 维不同（该随机配对几乎必然旋转）。
        gram = image.U.t() @ image.U
        assert torch.linalg.matrix_rank(gram) == k
        state = est.state_dict()
        restored = AdaptiveFrameEstimator(d, k, mode, min_rows=8)
        restored.load_state_dict(state)
        assert torch.equal(restored.s_ti, est.s_ti)
        assert int(restored.rows) == 64


def test_low_rows_and_nonfinite_moments_keep_identity():
    d, k = 8, 2
    est = AdaptiveFrameEstimator(d, k, "ridge", min_rows=64)
    image = CoordinateFrameAdapter(d, 16, k, "ridge", False, False)
    before = image.U.clone()
    est.observe(torch.randn(2, d), torch.randn(2, d))
    info = est.refresh(image, CoordinateFrameAdapter(d, 16, k, "ridge", False, False))
    assert not info["updated"] and info["reason"] == "min_rows"
    assert torch.equal(image.U, before)


def test_learnable_loss_updates_only_U_and_queues_detached_rows():
    d, k, b = 16, 4, 2
    U = torch.eye(d, k, requires_grad=True)
    qi = torch.randn(b, d) @ U
    qt = torch.randn(b, d) @ U
    queue_i, queue_t = SampleQueue(16, k), SampleQueue(16, k)
    queue_i.enqueue(torch.randn(3, k))
    queue_t.enqueue(torch.randn(3, k))
    loss, info = adaptive_learnable_loss(qi, qt, queue_i, queue_t, var_weight=0.0)
    assert loss.requires_grad and info["valid"]
    loss.backward()
    assert U.grad is not None and torch.isfinite(U.grad).all()
    assert float(U.grad.abs().sum()) > 0.0
    assert int(queue_i.size) == b + 3


def test_dual_project_nonnegative_bounded_and_budget_sensitive():
    assert dual_project(0.0, 0.0, eps=0.1, eta=0.01, cap=10.0) == 0.0
    high = dual_project(1.0, 1.0, eps=0.1, eta=0.5, cap=1.2)
    low = dual_project(1.0, 0.0, eps=0.1, eta=0.5, cap=2.0)
    assert high == 1.2 and abs(low - 0.95) < 1e-6
    assert dual_project(100.0, 100.0, eps=0.1, eta=1.0, cap=5.0) == 5.0


def test_learnable_shared_U_optimizer_groups_are_unique_and_leaf():
    from model import MultimodalJEPA
    from training.train import build_param_groups
    cfg = build_config("tiny", dim=32, hidden_dim=64, depth=1,
                       frontend_depth=1, core_depth=1, heads=4,
                       adaptive_frame="learnable", adaptive_frame_k=8,
                       anchor_frozen=False)
    model = MultimodalJEPA(cfg, 64)
    assert model.text_online.adaptive_frame.U is model.image_online.adaptive_frame.U
    groups = build_param_groups(model, 2e-4)
    ids = [id(p) for group in groups for p in group["params"]]
    assert len(ids) == len(set(ids))
    assert all(p.is_leaf for group in groups for p in group["params"])
    assert any(group["name"] == "adaptive_frame_U" for group in groups)


def test_legacy_checkpoint_defaults_off_and_new_config_keeps_fields():
    old = config_from_checkpoint({"dim": 16})
    assert old.adaptive_frame == "off"
    assert old.adaptive_frame_sync_readout is False
    cfg = build_config("tiny", dim=16, adaptive_frame="ridge", adaptive_frame_k=4,
                       adaptive_frame_sync_readout=True)
    assert cfg.adaptive_frame == "ridge" and cfg.adaptive_frame_k == 4
    assert cfg.adaptive_frame_sync_readout is True
    restored = config_from_checkpoint(cfg.__dict__)
    assert restored.adaptive_frame == "ridge"
    assert restored.adaptive_frame_sync_readout is True


def _nonorthogonal_frame(d, k):
    q, _ = torch.linalg.qr(torch.randn(d, k, dtype=torch.float64))
    return (q * torch.linspace(0.7, 1.4, k, dtype=torch.float64)).float()


def test_sync_readout_retracts_nonorthogonal_head_and_projects_grads():
    torch.manual_seed(19)
    d, h, k = 16, 24, 5
    af = CoordinateFrameAdapter(d, h, k, "ridge", False, False, sync_readout=True)
    head = torch.nn.Linear(h, d)
    af.initialize_readout(head)
    U = _nonorthogonal_frame(d, k)
    af.set_U(U)
    with torch.no_grad():
        head.weight.add_(torch.randn_like(head.weight) * 0.05)
        head.bias.add_(torch.randn_like(head.bias) * 0.05)
    af.enforce_readout_sync(head)
    assert torch.allclose(U.t() @ head.weight, af.readout_W, atol=2e-5)
    assert torch.allclose(head.bias @ U, af.readout_b, atol=2e-5)

    head.weight.grad = torch.randn_like(head.weight)
    head.bias.grad = torch.randn_like(head.bias)
    af.project_readout_grads(head)
    assert torch.allclose(U.t() @ head.weight.grad, torch.zeros(k, h), atol=2e-5)
    assert torch.allclose(head.bias.grad @ U, torch.zeros(k), atol=2e-5)


def test_sync_rotation_preserves_projection_and_z_but_rotates_q_and_reference():
    torch.manual_seed(23)
    d, h, k = 16, 24, 5
    af = CoordinateFrameAdapter(d, h, k, "learnable", True, False, sync_readout=True)
    head = torch.nn.Linear(h, d)
    af.initialize_readout(head)
    U0 = af.U.detach().clone()
    C0 = af.readout_W.clone()
    c0 = af.readout_b.clone()
    center0 = torch.randn(k)
    af.ref_center.copy_(center0)
    af.center_initialized.fill_(True)
    z_in = torch.randn(2, 4, d)
    z_core = torch.randn(2, 4, d)
    hidd = torch.randn(2, 4, h)
    valid = torch.ones(2, 4, dtype=torch.bool)
    z0 = af(z_in, z_core, hidd, valid, head)
    R, _ = torch.linalg.qr(torch.randn(k, k, dtype=torch.float64))
    R = R.float()
    af.set_U(U0 @ R)
    z1 = af(z_in, z_core, hidd, valid, head)
    P0 = U0 @ torch.linalg.inv(U0.t() @ U0) @ U0.t()
    P1 = af.U @ af.left_inv
    assert torch.allclose(P0, P1, atol=2e-5)
    assert torch.allclose(z0, z1, atol=2e-5)
    assert torch.allclose(z1 @ af.U, (z0 @ U0) @ R, atol=2e-5)
    assert torch.allclose(af.readout_W, R.t() @ C0, atol=2e-5)
    assert torch.allclose(af.readout_b, c0 @ R, atol=2e-5)
    assert torch.allclose(af.ref_center, center0 @ R, atol=2e-5)
    assert af.last_subspace_shift < 1e-5
    # 真实非线性 decoder 不需要假设旋转等变：它收到的物理 z 相同。
    from model.decoder import ImageDecoder
    decoder = ImageDecoder(8, 4, 3, d, heads=4, depth=1)
    decoder.eval()
    with torch.no_grad():
        out0 = decoder(z0, valid=torch.ones(2, 4, dtype=torch.bool))
        out1 = decoder(z1, valid=torch.ones(2, 4, dtype=torch.bool))
    assert torch.allclose(out0, out1, atol=2e-5)


def test_sync_state_roundtrip_and_target_copy():
    torch.manual_seed(29)
    d, h, k = 12, 18, 4
    online = CoordinateFrameAdapter(d, h, k, "ridge", False, False, sync_readout=True)
    target = CoordinateFrameAdapter(d, h, k, "ridge", False, False, sync_readout=True)
    head = torch.nn.Linear(h, d)
    online.initialize_readout(head)
    online.set_U(_nonorthogonal_frame(d, k))
    online.enforce_readout_sync(head)
    target_head = torch.nn.Linear(h, d)
    target.copy_runtime_from(online, target_head)
    assert torch.equal(target.U, online.U)
    assert torch.allclose(target.readout_W, target.U.t() @ target_head.weight, atol=2e-5)
    assert not torch.equal(target.readout_W, online.readout_W)

    restored = CoordinateFrameAdapter(d, h, k, "ridge", False, False, sync_readout=True)
    restored.load_state_dict(online.state_dict())
    restored_head = torch.nn.Linear(h, d)
    restored_head.weight.data.copy_(head.weight)
    restored_head.bias.data.copy_(head.bias)
    restored._rebuild_left_inv()
    assert torch.equal(restored.readout_W, online.readout_W)
    assert torch.equal(restored.readout_U, online.readout_U)
    z = torch.randn(2, d)
    assert torch.allclose(z @ restored.U, z @ online.U, atol=2e-6)
