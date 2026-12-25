"""DEV §4.1.15：源条件 AdaLN（decoder 每层归一化后的有界仿射调制，opt-in 默认关闭）。

s ∈ R^d 为源 Z token 的有效位均值摘要；对 decoder 第 l 个 block 的两个 pre-LN：
    h1' = (1 + scale1(s)) ⊙ LN1(x) + shift1(s)
    h2' = (1 + scale2(s)) ⊙ LN2(x') + shift2(s)
其中 scale_j(s) = cap * tanh(MLP_j,scale(s))、shift_j(s) = cap * tanh(MLP_j,shift(s))，
每个 MLP 的末层零初始化 ⇒ 初始时 scale=shift=0，逐位恢复 baseline 残差路径（warm start）。
cap=0.5 固定：逐坐标 |scale|≤0.5、|shift|≤0.5（Lean `SourceAdaLN`）。
"""
from __future__ import annotations

import torch
import torch.nn as nn

SOURCE_ADALN_CAP = 0.5
SOURCE_ADALN_HIDDEN = 64


class SourceAdaLN(nn.Module):
    """逐 block 源条件 AdaLN 调制器；每个 block 输出 (scale1, shift1, scale2, shift2)。"""

    def __init__(self, dim: int, depth: int, hidden: int = SOURCE_ADALN_HIDDEN,
                 cap: float = SOURCE_ADALN_CAP):
        super().__init__()
        self.dim = int(dim)
        self.depth = int(depth)
        self.hidden = int(hidden)
        self.cap = float(cap)
        self.mlps = nn.ModuleList([
            nn.Sequential(
                nn.Linear(self.dim, self.hidden),
                nn.GELU(),
                nn.Linear(self.hidden, 4 * self.dim),
            )
            for _ in range(self.depth)
        ])
        for m in self.mlps:
            nn.init.zeros_(m[-1].weight)
            nn.init.zeros_(m[-1].bias)

    def forward(self, summary: torch.Tensor):
        # summary: [B, D] 源摘要；返回长度 depth 的列表，每项为 (s1, b1, s2, b2) [B,1,D]
        if summary.ndim != 2 or summary.size(-1) != self.dim:
            raise ValueError(
                f"SourceAdaLN 期望 summary [B,{self.dim}]，收到 {tuple(summary.shape)}")
        w = self.mlps[0][0].weight
        x = summary.to(dtype=w.dtype)
        mods = []
        for m in self.mlps:
            raw = m(x).view(x.size(0), 1, 4 * self.dim)
            s1, b1, s2, b2 = raw.chunk(4, dim=-1)
            c = self.cap
            mods.append((c * torch.tanh(s1), c * torch.tanh(b1),
                         c * torch.tanh(s2), c * torch.tanh(b2)))
        return mods
