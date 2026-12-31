"""DEV §4.1.16：多层逐块 token-level 源条件重读（MLSR）。

在 decoder 每个 block 输出后追加一个独立的 ``SourceCrossAttention`` 残差模块，
外层门零初始化 ``gamma_l = cap * tanh(v_l)``（cap=0.5），内部门固定为
``rho = 1/sqrt(24)``；原 final ``source_cross_attn`` 与旧路径保持不变。
2026-12-25 起默认开启（``decoder_block_source_attn=True``），实现未来远程
实验统一使用；显式设为 False 可关闭旧路径。只在开启时由 ``model.jepa``
延迟 import 本模块；主干 ``model.decoder`` 不 eager import。

数学边界见 ``math/dev.md §4.1.16`` 与 Lean ``SourceReRead.lean``：
- T1 零初始化恒等：v_l=0 ⇒ gamma_l=0 ⇒ 逐 block 残差为 0；
- T2 外层门有界：|gamma_l| ≤ cap；
- 本模块不引入新 loss、batch 统计、温度缩放或外部特征旁路。
"""
from __future__ import annotations

import math

import torch
import torch.nn as nn

from ..decoder import SourceCrossAttention


# C984 / DEV §4.1.16 固定常量：不暴露 cap/lr 扫描；内部门沿用 final SCA 的 1/sqrt(24)。
MLSR_CAP = 0.5
MLSR_INNER_GATE = 1.0 / math.sqrt(24.0)


class SourceReRead(nn.Module):
    """逐 block 源条件重读模块列表（每个 block 独立 Q/K/V/out + 外层门）。"""

    def __init__(self, dim, depth, heads, *, cap=MLSR_CAP,
                 inner_gate=MLSR_INNER_GATE, vres_align_gain=0.0):
        super().__init__()
        self.dim = int(dim)
        self.depth = int(depth)
        self.heads = int(heads)
        self.cap = float(cap)
        if self.depth <= 0:
            raise ValueError("MLSR depth 必须 > 0")
        if not math.isfinite(self.cap) or self.cap <= 0.0:
            raise ValueError("MLSR cap 必须为有限正数")
        scas = []
        for _ in range(self.depth):
            m = SourceCrossAttention(
                self.dim,
                self.heads,
                gate_init=float(inner_gate),
                qk_norm="cosine",
                bound_out_unit=True,
                source_vres_align_gain=vres_align_gain,
            )
            # 与 final SCA 的固定内部门一致：不作为可训练参数。
            m.gate.requires_grad_(False)
            with torch.no_grad():
                m.gate.fill_(float(inner_gate))
            scas.append(m)
        self.block_sca = nn.ModuleList(scas)
        # 每个 block 一个标量外层残差门 v_l，零初始化；可训练。
        self.outer_gates = nn.ParameterList(
            [nn.Parameter(torch.zeros(())) for _ in range(self.depth)]
        )

    def gamma(self, idx):
        """返回第 idx 个 block 的有界外层门 gamma_l（与输入 dtype 对齐在 apply_block 中处理）。"""
        return self.cap * torch.tanh(self.outer_gates[idx])

    def apply_block(self, idx, u, source, source_valid):
        """h_l = u_l + gamma_l * (A_l(u_l, Z_s, m_s) - u_l)。"""
        a = self.block_sca[idx](u, source, source_valid)
        gamma = self.gamma(idx).to(dtype=u.dtype, device=u.device)
        return u + gamma * (a - u)
