"""DEV §2.2.335 PSSD：decoder cross-attn 源通路 dropout（opt-in；默认关闭）。

训练期按概率 p 仅把传给 ``text_decoder`` 的 cross-attn ``source_valid`` 全置
False（``source_tokens`` 保留原值）：``SourceCrossAttention`` 在
``has_source=False`` 时消息严格为 0、输出恒等于输入，MLSR 外层残差亦为 0，
故命中记录的 decoder 只经 base z 路径重建；``txt_from_img`` / SPT / reader 的
源输入不受影响。评估/推理（``training=False``）始终不 drop。

随机流用 ``(seed, step)`` 派生的独立 CPU ``Generator``，不消耗全局 RNG，
保证对照/处理两臂的数据与掩码随机流逐位对齐。
"""
from __future__ import annotations

import torch

_PSSD_SEED_MULT = 1000003
_PSSD_STEP_MULT = 9176
_PSSD_SALT = 335
_MASK63 = (1 << 63) - 1


def _step_generator(seed: int, step: int) -> torch.Generator:
    g = torch.Generator(device="cpu")
    key = int(seed) * _PSSD_SEED_MULT + int(step) * _PSSD_STEP_MULT + _PSSD_SALT
    g.manual_seed(key & _MASK63)
    return g


def decoder_crossattn_source_dropout(
        src_tokens: torch.Tensor,
        src_valid: torch.Tensor | None,
        prob: float,
        *,
        training: bool,
        step: int | None = None,
        seed: int = 0,
) -> tuple[torch.Tensor, torch.Tensor | None, torch.Tensor, torch.Tensor]:
    """返回 ``(src_tokens, out_valid, event, drop_frac)``。

    - ``prob <= 0`` 或 ``not training``：原样返回（旧路径逐位不变），
      ``event=0, drop_frac=0``；
    - 命中记录（逐记录 ``u < prob``，B=1 时等价逐 step）：``out_valid`` 对应行
      全 False（bool ``[B,L]``），``src_tokens`` 不改；
    - 未命中任何记录：``out_valid`` 原样返回（保持 None/shape/dtype）。
    """
    p = float(prob or 0.0)
    zero = torch.zeros((), device=src_tokens.device)
    if p <= 0.0 or not training:
        return src_tokens, src_valid, zero, zero
    if step is None:
        raise ValueError("PSSD 需要整数 step 以派生独立随机流")
    batch = int(src_tokens.shape[0])
    g = _step_generator(seed, int(step))
    u = torch.rand(batch, generator=g)
    row_drop = u < p
    if not bool(row_drop.any()):
        return src_tokens, src_valid, zero, zero
    drop_rate = row_drop.float().mean().to(device=src_tokens.device)
    event = torch.ones((), device=src_tokens.device)
    keep = (~row_drop).to(device=src_tokens.device).view(batch, 1)
    if src_valid is None:
        base_valid = torch.ones(
            (batch, int(src_tokens.shape[1])), dtype=torch.bool,
            device=src_tokens.device)
    else:
        base_valid = src_valid.to(device=src_tokens.device, dtype=torch.bool)
    if base_valid.dim() == 1:
        base_valid = base_valid.unsqueeze(0).expand(batch, -1)
    out_valid = base_valid & keep
    return src_tokens, out_valid, event, drop_rate
