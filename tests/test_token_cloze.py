"""DEV §2.2.87 token-level cloze 读出：形状、掩码、置换不变与梯度测试。"""
from __future__ import annotations

import torch

from model.token_cloze import TokenClozeHead, token_cloze_loss


def _ref_logsumexp(src, valid, rows, tau=1.0):
    scores = torch.einsum("bsd,bkd->bsk", src, rows) / tau
    scores = scores.masked_fill(~valid.unsqueeze(-1), float("-inf"))
    return torch.logsumexp(scores, dim=1)


def test_identity_init_matches_reference():
    torch.manual_seed(0)
    b, s, d, k = 2, 5, 8, 4
    head = TokenClozeHead(d)
    src = torch.randn(b, s, d)
    valid = torch.ones(b, s, dtype=torch.bool)
    rows = torch.randn(b, k, d)
    got = head(src, valid, rows)
    ref = _ref_logsumexp(src, valid, rows)
    assert got.shape == (b, k)
    assert torch.allclose(got, ref, atol=1e-5)


def test_invalid_tokens_are_ignored():
    torch.manual_seed(1)
    b, s, d, k = 1, 6, 8, 3
    head = TokenClozeHead(d)
    src = torch.randn(b, s, d)
    rows = torch.randn(b, k, d)
    valid = torch.tensor([[True, True, False, False, False, False]])
    got = head(src, valid, rows)
    ref = _ref_logsumexp(src[:, :2], valid[:, :2], rows)
    assert torch.allclose(got, ref, atol=1e-5)


def test_all_invalid_row_returns_zero_logits():
    b, s, d, k = 1, 4, 8, 3
    head = TokenClozeHead(d)
    src = torch.randn(b, s, d)
    rows = torch.randn(b, k, d)
    valid = torch.zeros(b, s, dtype=torch.bool)
    got = head(src, valid, rows)
    assert torch.equal(got, torch.zeros(b, k))


def test_permutation_invariant():
    torch.manual_seed(2)
    b, s, d, k = 2, 7, 8, 5
    head = TokenClozeHead(d)
    src = torch.randn(b, s, d)
    valid = torch.rand(b, s) > 0.2
    rows = torch.randn(b, k, d)
    base = head(src, valid, rows)
    perm = torch.tensor([3, 0, 6, 1, 5, 2, 4])
    permuted = head(src[:, perm], valid[:, perm], rows)
    assert torch.allclose(base, permuted, atol=1e-5)


def test_gradients_reach_tokens_and_projection():
    torch.manual_seed(3)
    b, s, d, k = 1, 5, 8, 4
    head = TokenClozeHead(d)
    src = torch.randn(b, s, d, requires_grad=True)
    valid = torch.ones(b, s, dtype=torch.bool)
    rows = torch.randn(b, k, d)
    gold = torch.tensor([2])
    loss = token_cloze_loss(head, src, valid, rows, gold)
    loss.backward()
    assert torch.isfinite(loss)
    assert src.grad is not None and src.grad.abs().sum() > 0
    assert head.proj.weight.grad is not None
    assert head.proj.weight.grad.abs().sum() > 0


def test_b1_loss_finite_and_uniform_floor():
    torch.manual_seed(4)
    b, s, d, k = 1, 4, 8, 6
    head = TokenClozeHead(d)
    # 零投影 -> 所有候选 logits 相同，CE 应等于 log K。
    with torch.no_grad():
        head.proj.weight.zero_()
    src = torch.randn(b, s, d)
    valid = torch.ones(b, s, dtype=torch.bool)
    rows = torch.randn(b, k, d)
    loss = token_cloze_loss(head, src, valid, rows, torch.tensor([0]))
    assert torch.isfinite(loss)
    assert abs(float(loss) - torch.log(torch.tensor(float(k)))) < 1e-5


def test_projection_bank_identity_matches_single_head():
    from model.token_cloze import ProjectionBank
    torch.manual_seed(5)
    b, s, d, k = 2, 5, 8, 3
    bank = ProjectionBank(d, 2)
    head = TokenClozeHead(d)
    src = torch.randn(b, s, d)
    valid = torch.ones(b, s, dtype=torch.bool)
    rows = torch.randn(b, k, d)
    groups = torch.tensor([[0, 0, 1], [1, 0, 1]])
    assert torch.allclose(bank(src, valid, rows, groups),
                          head(src, valid, rows), atol=1e-5)


def test_projection_bank_selects_group_projection():
    from model.token_cloze import ProjectionBank
    torch.manual_seed(6)
    d, s, k = 4, 3, 2
    bank = ProjectionBank(d, 2)
    with torch.no_grad():
        bank.weight[0] = 2 * torch.eye(d)
        bank.weight[1] = 3 * torch.eye(d)
    src = torch.randn(1, s, d)
    rows = torch.randn(1, k, d)
    valid = torch.ones(1, s, dtype=torch.bool)
    groups = torch.tensor([[0, 1]])
    got = bank(src, valid, rows, groups)
    ref0 = torch.logsumexp(torch.einsum("sd,kd->sk", 2 * src[0], rows[0, :1]), dim=0)
    ref1 = torch.logsumexp(torch.einsum("sd,kd->sk", 3 * src[0], rows[0, 1:]), dim=0)
    assert torch.allclose(got[0, 0], ref0[0], atol=1e-5)
    assert torch.allclose(got[0, 1], ref1[0], atol=1e-5)


def test_projection_bank_group_permutation_invariant():
    from model.token_cloze import ProjectionBank
    torch.manual_seed(7)
    d, s, k = 8, 4, 3
    bank = ProjectionBank(d, 2)
    with torch.no_grad():
        bank.weight[0] = torch.randn(d, d)
        bank.weight[1] = torch.randn(d, d)
    src = torch.randn(1, s, d)
    rows = torch.randn(1, k, d)
    valid = torch.ones(1, s, dtype=torch.bool)
    groups = torch.tensor([[0, 1, 0]])
    base = bank(src, valid, rows, groups)
    bank2 = ProjectionBank(d, 2)
    with torch.no_grad():
        bank2.weight[0] = bank.weight[1]
        bank2.weight[1] = bank.weight[0]
    permuted = bank2(src, valid, rows, 1 - groups)
    assert torch.allclose(base, permuted, atol=1e-5)


def test_projection_bank_gradient_only_selected_group():
    from model.token_cloze import ProjectionBank
    torch.manual_seed(8)
    d, s, k = 8, 4, 2
    bank = ProjectionBank(d, 2)
    src = torch.randn(1, s, d, requires_grad=True)
    rows = torch.randn(1, k, d)
    valid = torch.ones(1, s, dtype=torch.bool)
    groups = torch.tensor([[0, 0]])
    loss = token_cloze_loss(bank, src, valid, rows, torch.tensor([0]),
                            cand_groups=groups)
    loss.backward()
    assert src.grad is not None
    assert bank.weight.grad[0].abs().sum() > 0
    assert bank.weight.grad[1].abs().sum() == 0


def test_token_cloze_loss_ragged_candidate_mask():
    """ragged-K：右侧 pad 到 K_max 后 mask 掉虚假候选，损失应与未 pad 一致。"""
    torch.manual_seed(9)
    b, s, d, k, pad = 2, 4, 8, 3, 2
    head = TokenClozeHead(d)
    src = torch.randn(b, s, d)
    valid = torch.ones(b, s, dtype=torch.bool)
    rows = torch.randn(b, k + pad, d)
    gold = torch.tensor([1, 2])
    mask = torch.tensor([[True] * k + [False] * pad, [True] * k + [False] * pad])
    loss_masked = token_cloze_loss(head, src, valid, rows, gold, cand_mask=mask)
    loss_unpadded = token_cloze_loss(head, src, valid, rows[:, :k], gold)
    assert torch.allclose(loss_masked, loss_unpadded, atol=1e-6)
