"""DEV §2.2.336 DSC：decoder cross-attn 错源 token 替换（opt-in；默认关闭）。

训练期按概率 p 把传给 ``text_decoder`` 的 cross-attn 源 token 行整行替换为
B=1 历史 FIFO 队列中另一来源的真实源 Z token 序列（同时替换其 source_valid 行）；
``txt_from_img`` / SPT / reader 的源输入、目标 query、CE 标签与损失权重不变。
评估/推理（``training=False``）始终不替换、不更新队列；``p<=0`` 原样返回。

与 §2.2.335 PSSD（dropout 置空）不同：错源提供的是"看似可信的错误源均值"，
按 Lin-DSC 代理模型，错源分支带 ``B^2 v_s`` 惩罚，即使 ``c=0`` 也严格收缩直连
路径，并使 z 不吸收源分量时出现正激励缺口。

队列为非持久 Python 对象（CPU 存历史源 token detach 行，容量固定 64），
不进入 state_dict、不参与梯度；先采样后入队，避免当前样本替换自身。
随机流用 ``(seed, step)`` 派生的独立 CPU Generator，不消耗全局 RNG。
"""
from __future__ import annotations

import torch

DSC_QUEUE_CAPACITY = 64

_DSC_SEED_MULT = 1000003
_DSC_STEP_MULT = 9176
_DSC_SALT = 336
_MASK63 = (1 << 63) - 1


def _step_generator(seed: int, step: int) -> torch.Generator:
    g = torch.Generator(device="cpu")
    key = int(seed) * _DSC_SEED_MULT + int(step) * _DSC_STEP_MULT + _DSC_SALT
    g.manual_seed(key & _MASK63)
    return g


class SourceTokenQueue:
    """容量固定的源 token 历史 FIFO（元素为 detach CPU 单行与有效位）。"""

    def __init__(self, capacity: int = DSC_QUEUE_CAPACITY):
        if int(capacity) <= 0:
            raise ValueError("SourceTokenQueue capacity 必须为正整数")
        self.capacity = int(capacity)
        self._items: list[tuple[torch.Tensor, torch.Tensor]] = []

    def __len__(self) -> int:
        return len(self._items)

    def push(self, tokens: torch.Tensor, valid: torch.Tensor) -> None:
        """``tokens`` [B,L,D]、``valid`` [B,L] bool；逐样本 detach 存 CPU。"""
        if tokens.dim() != 3:
            raise ValueError("DSC 源 token 必须为 [B,L,D]")
        t = tokens.detach().to(device="cpu", dtype=torch.float32)
        v = valid.detach().to(device="cpu", dtype=torch.bool)
        if v.dim() == 1:
            v = v.unsqueeze(0).expand(t.shape[0], -1)
        if v.shape != t.shape[:2]:
            raise ValueError("DSC source_valid 形状需与 token 前缀一致")
        for b in range(int(t.shape[0])):
            self._items.append((t[b].clone(), v[b].clone()))
        overflow = len(self._items) - self.capacity
        if overflow > 0:
            del self._items[:overflow]

    def get(self, index: int) -> tuple[torch.Tensor, torch.Tensor]:
        return self._items[int(index)]


def decoder_crossattn_source_corrupt(
        src_tokens: torch.Tensor,
        src_valid: torch.Tensor | None,
        prob: float,
        queue: SourceTokenQueue,
        *,
        training: bool,
        step: int | None = None,
        seed: int = 0,
) -> tuple[torch.Tensor, torch.Tensor | None, torch.Tensor, torch.Tensor, int]:
    """返回 ``(src_tokens, out_valid, event, corrupt_frac, queue_len)``。

    - ``prob <= 0`` 或 ``not training``：原样返回（旧路径逐位不变），
      ``event=0, corrupt_frac=0``；
    - 训练且 ``prob>0``：先从队列抽样并替换命中行，再把本轮**原始**源 token
      入队（因此首轮队列为空时不替换）；
    - 命中行整行替换 token 与 valid；未命中任何记录时返回原始对象。
    """
    p = float(prob or 0.0)
    zero = torch.zeros((), device=src_tokens.device)
    if p <= 0.0 or not training:
        return src_tokens, src_valid, zero, zero, len(queue)
    if step is None:
        raise ValueError("DSC 需要整数 step 以派生独立随机流")
    if src_tokens.dim() != 3:
        raise ValueError("DSC 源 token 必须为 [B,L,D]")
    batch, length, _ = src_tokens.shape
    device = src_tokens.device
    true_tokens = src_tokens
    if src_valid is None:
        base_valid = torch.ones(
            (batch, length), dtype=torch.bool, device=device)
    else:
        base_valid = src_valid.to(device=device, dtype=torch.bool)
        if base_valid.dim() == 1:
            base_valid = base_valid.unsqueeze(0).expand(batch, -1)
        if base_valid.shape != (batch, length):
            raise ValueError("DSC source_valid 形状需与 token 前缀一致")
    has_source = base_valid.any(dim=1)

    qlen = len(queue)
    out_tokens = true_tokens
    out_valid = src_valid
    event = zero
    frac = zero
    if qlen > 0:
        g = _step_generator(seed, int(step))
        u = torch.rand(batch, generator=g)
        want = u < p
        rows = want & has_source.to(device="cpu")
        if bool(rows.any()):
            idx = torch.randint(0, qlen, (batch,), generator=g)
            out_tokens = true_tokens.clone()
            out_valid = base_valid.clone()
            done = torch.zeros(batch, dtype=torch.bool)
            for b in torch.nonzero(rows, as_tuple=False).flatten().tolist():
                donor_t, donor_v = queue.get(int(idx[b].item()))
                if int(donor_t.shape[0]) != length:
                    continue
                out_tokens[b] = donor_t.to(device=device, dtype=true_tokens.dtype)
                out_valid[b] = donor_v.to(device=device, dtype=torch.bool)
                done[b] = True
            if bool(done.any()):
                event = torch.ones((), device=device)
                frac = done.float().mean().to(device=device)
                if src_valid is None:
                    # 无 valid 输入时保持 bool [B,L]（全 True 或来自错源），
                    # 与原路径等价的布尔掩码。
                    pass
            else:
                out_tokens = true_tokens
                out_valid = src_valid
                frac = zero

    # 采样结束后把本轮原始源 token 入队（detach CPU）；未替换时也更新队列。
    queue.push(true_tokens, base_valid)
    return out_tokens, out_valid, event, frac, len(queue)
