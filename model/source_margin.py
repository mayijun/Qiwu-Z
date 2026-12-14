r"""DEV §2.2.86 / C325：源交换重建 margin 的 donor 记忆与标量损失。

只读诊断（C325 G0）显示：p0h 上把图像源换成 donor，文本重建 CE 只变
`~.0003`，而干净文本 Z 的 own/donor CE 差有 `.25`——decoder 会用 Z，但 reader
的源汇聚几乎不携带 instance 信息。本模块提供：

- ``SourceDonorBank``：历史图像 token Z 的 FIFO（detach，随 ckpt 保存），
  为 B=1 提供 donor 源；
- ``source_swap_margin``：`softplus(m + CE_own - CE_donor)`，即"正例 CE 必须比
  donor CE 低 `m`"的软铰链。两支都保留梯度：own 分支被压低、donor 分支被抬高，
  与 C111 的 logistic 排名方向一致。donor **源**仍 detach（不训练历史样本），
  梯度只经 reader/decoder 与 own 源的编码路径。

方向性边界（2026-12-14 修正）：旧写法 `softplus(m + CE_donor - sg(CE_own))`
对 `CE_donor` 严格单调递增，最小化它只会把 donor CE 压低——即训练模型在
**错误图像源**下重建本样本文本，等价于奖励源不变性，与目标相反。新写法的
`d/dCE_donor < 0`，最小化提高 donor CE。代价是：若 reader 输出对源**完全**
不变，两支 CE 恒等，梯度差为零，本项只能放大已有的源依赖、不能从零创建；
`qres=0` 提供的 .0136 nat 种子依赖是它的前提。

边界：donor 是历史样本，不是语义负例；margin 不是互信息；B=1 每步一个
donor，方差大；不证源选择性可学、收敛或检索收益。
"""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


class SourceDonorBank(nn.Module):
    """固定容量 FIFO，行是 detach 的图像 token Z 与其 valid mask。

    采样用模块自带的确定性 generator，不消耗训练全局 RNG，避免改变数据/
    掩码顺序；resume 时 generator 状态不恢复（donor 序列从固定种子重来）。
    """

    def __init__(self, capacity, tokens, dim, *, seed=20261214):
        super().__init__()
        capacity = int(capacity)
        tokens = int(tokens)
        dim = int(dim)
        if capacity < 1 or tokens < 1 or dim < 1:
            raise ValueError("SourceDonorBank 需要 capacity/tokens/dim >=1")
        self.capacity = capacity
        self.tokens = tokens
        self.dim = dim
        self.register_buffer(
            "rows", torch.zeros(capacity, tokens, dim), persistent=True)
        self.register_buffer(
            "valid", torch.zeros(capacity, tokens, dtype=torch.bool),
            persistent=True)
        self.register_buffer(
            "ptr", torch.zeros((), dtype=torch.long), persistent=True)
        self.register_buffer(
            "size", torch.zeros((), dtype=torch.long), persistent=True)
        self._generator = torch.Generator().manual_seed(int(seed))

    @torch.no_grad()
    def enqueue(self, rows, valid):
        rows = rows.detach().float()
        valid = valid.detach().to(torch.bool)
        if rows.ndim != 3 or rows.size(1) != self.tokens or rows.size(2) != self.dim:
            raise ValueError(
                f"SourceDonorBank 行形状 {tuple(rows.shape)} != "
                f"(?,{self.tokens},{self.dim})")
        n = int(rows.size(0))
        if n <= 0:
            return
        if n >= self.capacity:
            self.rows.copy_(rows[-self.capacity:].to(self.rows.device))
            self.valid.copy_(valid[-self.capacity:].to(self.valid.device))
            self.size.fill_(self.capacity)
            self.ptr.zero_()
            return
        idx = (self.ptr + torch.arange(n, device=self.ptr.device)) % self.capacity
        self.rows[idx] = rows.to(self.rows.device)
        self.valid[idx] = valid.to(self.valid.device)
        self.ptr.copy_((self.ptr + n) % self.capacity)
        self.size.fill_(min(int(self.size.item()) + n, self.capacity))

    def sample(self):
        """返回 ``(rows [1,L,d], valid [1,L])``；空 bank 返回 ``(None, None)``。"""
        n = int(self.size.item())
        if n <= 0:
            return None, None
        i = int(torch.randint(0, n, (1,), generator=self._generator).item())
        return (self.rows[i].unsqueeze(0).float(),
                self.valid[i].unsqueeze(0))

    @torch.no_grad()
    def reset(self):
        self.rows.zero_()
        self.valid.zero_()
        self.ptr.zero_()
        self.size.zero_()


def source_swap_margin(donor_ce, own_ce, m):
    r"""`softplus(m + CE_own - CE_donor)`：own 必须比 donor 低 `m` 的软铰链。

    两支都连通梯度：own CE 被压低、donor CE 被抬高，铰链在 gap≥m 后饱和。
    `donor_ce` 的源 token 由 bank detach，但 donor 分支本身可回传（这是抬高
    donor CE 的唯一途径）。与 C111 `log(1+Σexp(CE_own-CE_other))` 同向。
    """
    return F.softplus(float(m) + own_ce - donor_ce)
