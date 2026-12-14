"""DEV §2.2.110 / C364：源视图 `source_view_tokens` 与配置开关的代码边界。

Lean `CenteredTokenReadout.lean` 的 D5/D6 固定代数事实（中心化场的均匀消息为零、
bag 项可分离）；本测试钉住实现：三视图逐位关系、无效位置处理、配置校验，
以及 tiny 前向在 `off` 下与基线一致、在 `centered` 下有限且不同。
"""
from __future__ import annotations

import sys
from pathlib import Path
from unittest import mock

import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from model.config import build_config  # noqa: E402
from model.jepa import MultimodalJEPA  # noqa: E402
from model.source_word_readout import source_view_tokens  # noqa: E402


def _tokens(seed=0, batch=2, tokens=5, dim=4):
    torch.manual_seed(seed)
    t = torch.randn(batch, tokens, dim)
    valid = torch.ones(batch, tokens, dtype=torch.bool)
    valid[0, -1] = False
    return t, valid


def test_off_is_identity():
    t, v = _tokens()
    out, m = source_view_tokens(t, v, "off")
    assert out is t and m is v


def test_views_sum_to_raw_and_centered_is_mean_free():
    t, v = _tokens()
    c, _ = source_view_tokens(t, v, "centered")
    m, _ = source_view_tokens(t, v, "mean")
    assert torch.allclose((c + m)[v], t[v], atol=1e-6)
    # 每样本中心化场在有效位置上的和为 0
    for b in range(t.size(0)):
        rows = c[b][v[b]]
        assert torch.allclose(rows.sum(0), torch.zeros(t.size(2)), atol=1e-6)
    # 无效位置在 centered/mean 里被置零
    assert torch.count_nonzero(c[~v]) == 0
    assert torch.count_nonzero(m[~v]) == 0


def test_centered_is_common_mode_invariant():
    t, v = _tokens()
    shift = torch.randn(t.size(0), 1, t.size(2))
    a, _ = source_view_tokens(t, v, "centered")
    b, _ = source_view_tokens(t + shift, v, "centered")
    assert torch.allclose(a, b, atol=1e-6)


def test_unknown_view_raises():
    t, v = _tokens()
    with mock.patch("torch.no_grad"):
        try:
            source_view_tokens(t, v, "bogus")
        except ValueError as exc:
            assert "off|centered|mean" in str(exc)
        else:  # pragma: no cover
            raise AssertionError("expected ValueError")


def test_config_validation():
    assert build_config("tiny").cross_text_source_view == "off"
    for good in ("off", "centered", "mean"):
        assert build_config("tiny", cross_text_source_view=good).cross_text_source_view == good
    try:
        build_config("tiny", cross_text_source_view="append")
    except ValueError as exc:
        assert "off|centered|mean" in str(exc)
    else:  # pragma: no cover
        raise AssertionError("expected ValueError")


def _tiny(**overrides):
    base = dict(dim=16, hidden_dim=16, depth=1, heads=4, image_size=16, patch_size=8,
                text_max_len=6, flow_heads=2, flow_depth=1, psi_enabled=False,
                flow_enabled=False, score_enabled=False, pac_enabled=False,
                curriculum_enabled=False)
    base.update(overrides)
    return build_config("tiny", **base)


def test_forward_off_matches_centered_differs():
    torch.manual_seed(0)
    ref = MultimodalJEPA(_tiny(), 11)
    dup = MultimodalJEPA(_tiny(), 11)
    dup.load_state_dict(ref.state_dict())
    cen = MultimodalJEPA(_tiny(cross_text_source_view="centered"), 11)
    cen.load_state_dict(ref.state_dict())
    img = torch.randn(1, 3, 16, 16)
    txt = torch.tensor([[1, 4, 5, 2, 0, 0]])
    l_ref = ref(img, txt, pad_id=0, mask_id=10, step=1, total_steps=10, diagnostics=False)[0]
    l_dup = dup(img, txt, pad_id=0, mask_id=10, step=1, total_steps=10, diagnostics=False)[0]
    l_cen = cen(img, txt, pad_id=0, mask_id=10, step=1, total_steps=10, diagnostics=False)[0]
    assert torch.isfinite(l_cen)
    assert torch.allclose(l_ref, l_dup)
    assert not torch.allclose(l_ref, l_cen)
