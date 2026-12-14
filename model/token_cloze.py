"""Token-level 判别性 cloze 读出（DEV §2.2.87，opt-in，默认不接入主训练）。

u_k = tau * logsumexp_j ( (P s_j) · w_k / tau )

s_j 是图像 source token，w_k 是文本 head 的候选词行，P 是共享线性投影。
读出对 token 顺序不变、对每个 token 给逐 token 梯度；B=1 精确可算，无队列。
这里只提供模块与损失，不改变任何默认配置或主 forward。
"""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


def radial_project(delta: torch.Tensor, eps: float,
                   valid: torch.Tensor | None = None) -> torch.Tensor:
    """逐 token 径向投影 `δ ← δ·min(1, ε/‖δ‖)`（DEV §2.2.96，opt-in）。

    `delta` [B,S,d]；`valid` [B,S] 为 False 的行置零（pad token 不参与锚约束）。
    `eps<=0` 时逐位返回输入（旧行为）。投影本身对 δ 可微；球外梯度只保留切向
    分量，故 ‖δ‖ 保持在 ε 而方向仍可更新。
    """
    if eps is None or eps <= 0:
        return delta
    norm = delta.norm(dim=-1, keepdim=True).clamp_min(1e-12)
    scale = (eps / norm).clamp(max=1.0)
    if valid is not None:
        scale = scale * valid.unsqueeze(-1).to(scale.dtype)
    return delta * scale


def bounded_residual(src: torch.Tensor, src_valid: torch.Tensor,
                     base: torch.Tensor | None, eps: float) -> torch.Tensor:
    """锚 + 有界残差：`s = s⁰ + Π_ε(s − s⁰)`（DEV §2.2.96，opt-in）。

    `src`/`base` [B,S,d]，`src_valid` [B,S]；`base is None` 或 `eps<=0` 时逐位返回
    `src`（旧行为）。invalid token 的残差被掩掉，输出取 `base`，随后仍由读出掩码忽略。
    """
    if base is None or eps <= 0:
        return src
    mask = src_valid.unsqueeze(-1).to(src.dtype)
    delta = (src - base) * mask
    return base + radial_project(delta, eps, src_valid)


class TokenClozeHead(nn.Module):
    """学习投影 + 冻结候选行的 masked logsumexp 读出。"""

    def __init__(self, dim: int, init_identity: bool = True):
        super().__init__()
        self.proj = nn.Linear(dim, dim, bias=False)
        if init_identity:
            nn.init.eye_(self.proj.weight)

    def forward(self, src: torch.Tensor, src_valid: torch.Tensor,
                cand_rows: torch.Tensor, tau: float = 1.0) -> torch.Tensor:
        """src [B,S,d]；src_valid [B,S] bool；cand_rows [B,K,d]；返回 [B,K]。"""
        if src.ndim != 3 or cand_rows.ndim != 3:
            raise ValueError("src/cand_rows 必须是 3D")
        if src.shape[0] != cand_rows.shape[0] or src_valid.shape != src.shape[:2]:
            raise ValueError("batch/valid 维度不一致")
        scores = torch.einsum("bsd,bkd->bsk", self.proj(src), cand_rows) / float(tau)
        scores = scores.masked_fill(~src_valid.unsqueeze(-1), float("-inf"))
        has_valid = src_valid.any(dim=1, keepdim=True)
        # 全 invalid 行返回零 logits（有限损失 = log K），不产生 NaN。
        # 外层 tau 与 §2.2.87 的 u_k = tau * logsumexp((P s_j)·w_k / tau) 对齐；
        # tau=1 时与普通 logsumexp 逐字相同（C330 首轮固定 tau=1）。
        u = float(tau) * torch.logsumexp(scores, dim=1)
        return torch.where(has_valid, u, torch.zeros_like(u))


class ProjectionBank(TokenClozeHead):
    """分组投影记忆（DEV §2.2.91）：按候选组选择 P_g 的 token 读出。

    记忆存 [G,d,d]；`forward` 额外接受 [B,K] 的候选组标签，每个候选用自己的 P_g。
    组标签来自候选集构造，不从 Z 预测；默认不接入主训练。
    """

    def __init__(self, dim: int, groups: int, init_identity: bool = True):
        super().__init__(dim, init_identity=False)
        self.weight = nn.Parameter(torch.eye(dim).repeat(groups, 1, 1))

    def forward(self, src: torch.Tensor, src_valid: torch.Tensor,
                cand_rows: torch.Tensor, cand_groups: torch.Tensor,
                tau: float = 1.0) -> torch.Tensor:
        if cand_groups.shape != cand_rows.shape[:2]:
            raise ValueError("cand_groups 必须与 [B,K] 一致")
        proj = torch.einsum("bsd,gde->bgse", src, self.weight)
        scores = torch.einsum("bgse,bke->bgsk", proj, cand_rows) / float(tau)
        b, _, s, k = scores.shape
        idx = cand_groups.view(b, 1, 1, k).expand(b, 1, s, k)
        sel = scores.gather(1, idx).squeeze(1)  # [B,S,K]
        sel = sel.masked_fill(~src_valid.unsqueeze(-1), float("-inf"))
        u = torch.logsumexp(sel, dim=1)
        has_valid = src_valid.any(dim=1, keepdim=True)
        return torch.where(has_valid, u, torch.zeros_like(u))


def token_cloze_loss(head: TokenClozeHead, src: torch.Tensor,
                     src_valid: torch.Tensor, cand_rows: torch.Tensor,
                     gold_idx: torch.Tensor, tau: float = 1.0,
                     cand_groups: torch.Tensor | None = None,
                     cand_mask: torch.Tensor | None = None) -> torch.Tensor:
    """受限候选 CE；gold_idx 是候选集内位置 [B]。

    MoP 传 ``cand_groups``；ragged-K（C326 数据 K 按组 5–16）先右侧 pad 到
    K_max，再用 ``cand_mask`` 屏蔽虚假候选，此时 gold_idx 仍在 padded 列表内。
    """
    if cand_groups is not None:
        logits = head(src, src_valid, cand_rows, cand_groups, tau=tau)
    else:
        logits = head(src, src_valid, cand_rows, tau=tau)
    if cand_mask is not None:
        logits = logits.masked_fill(~cand_mask, float("-inf"))
    return F.cross_entropy(logits, gold_idx)
