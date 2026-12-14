"""§2.2.102 的代码边界：token 三视图分解、共模不变性与常数场盲区。

Lean `CenteredTokenReadout.lean` 固定了代数命题（D1–D4）；本测试钉住
`dev/probe_query_readout.py` 的实现与这些命题一致：

- `token_view` 的三视图满足 `raw = centered + mean`（逐位）；
- `centered` 对同图共模位移逐位不变；
- 点积读出满足 `raw = mean + centered − tau*log n_valid`（D1 的实现形式）；
- 常数 token 场下所有候选同分 `tau*log n_valid`（D3）。
"""
from __future__ import annotations

import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from dev.probe_query_readout import readout_u, token_view  # noqa: E402
from model.source_word_readout import SourceWordReadout  # noqa: E402


def _setup(seed: int = 0, tokens: int = 6, dim: int = 8, cands: int = 3, positions: int = 2):
    torch.manual_seed(seed)
    src = torch.randn(tokens, dim)
    rows = torch.randn(positions, cands, dim)
    h = torch.randn(positions, dim)
    valid = torch.ones(tokens, dtype=torch.bool)
    valid[-1] = False
    proj = SourceWordReadout(dim)
    return src, valid, rows, h, proj


def test_views_sum_to_raw():
    src, valid, *_ = _setup()
    raw = token_view(src, valid, "raw")
    centered = token_view(src, valid, "centered")
    mean = token_view(src, valid, "mean")
    assert torch.allclose(raw[valid], (centered + mean)[valid], atol=1e-6)
    # centered/mean 把无效位置置零；raw 保持原值，由 logsumexp 的 valid 掩码排除
    assert torch.count_nonzero(centered[~valid]) == 0
    assert torch.count_nonzero(mean[~valid]) == 0


def test_centered_is_common_mode_invariant():
    src, valid, *_ = _setup()
    shift = torch.randn(src.size(1))
    shifted = src + shift
    a = token_view(src, valid, "centered")
    b = token_view(shifted, valid, "centered")
    assert torch.allclose(a, b, atol=1e-6)


def test_dot_readout_decomposition():
    src, valid, rows, h, proj = _setup()
    tau = 1.0
    u_raw = readout_u(proj, None, src, valid, h, rows, tau, view="raw", score="dot")
    u_cent = readout_u(proj, None, src, valid, h, rows, tau, view="centered", score="dot")
    u_mean = readout_u(proj, None, src, valid, h, rows, tau, view="mean", score="dot")
    n = int(valid.sum())
    expect = u_mean + u_cent - tau * torch.log(torch.tensor(float(n)))
    assert torch.allclose(u_raw, expect, atol=1e-5)


def test_centered_readout_ignores_common_mode():
    src, valid, rows, h, proj = _setup()
    shift = torch.randn(src.size(1))
    u0 = readout_u(proj, None, src, valid, h, rows, 1.0, view="centered", score="dot")
    u1 = readout_u(proj, None, src + shift, valid, h, rows, 1.0, view="centered", score="dot")
    assert torch.allclose(u0, u1, atol=1e-6)


def test_constant_field_gives_uniform_scores():
    src, valid, rows, h, proj = _setup()
    const = torch.randn(src.size(1)).unsqueeze(0).expand_as(src).clone()
    u = readout_u(proj, None, const, valid, h, rows, 1.0, view="centered", score="dot")
    n = int(valid.sum())
    assert torch.allclose(u, torch.full_like(u, float(torch.log(torch.tensor(float(n))))),
                          atol=1e-6)
    # 所有候选取同一个最大值的退化：argmax 落在第 0 个候选
    assert torch.equal(u.argmax(dim=1), torch.zeros(u.size(0), dtype=torch.long))
