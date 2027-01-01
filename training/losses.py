"""训练目标与损失：编码 → 对齐/推理 → 解码的前向与分项损失（math.md §2.2、§3.2–3.4）。"""

from collections import deque
from contextlib import nullcontext
import math
import os

import torch
import torch.nn.functional as F

from evaluation.evidence import Evidence
from training.curriculum import (
    curriculum_cross_mask_ratio,
    curriculum_gates,
)
from model.flow import (
    conditional_flow_loss,
    denoising_score_loss,
    flow_loss,
    score_anchor_loss,
)
from model.encoder import content_position_ids, masked_token_mean
from model.config import text_mask_ratio_of
from model.sample_contrast import (
    sample_level_losses,
    target_key_contrast_loss,
)
from model.image_recon import (
    image_reconstruction_mse,
    normalize_image_target,
)
from model.cumulative_memory import (
    var_from_moments,
    cov_from_moments,
    gauss_from_moments,
    spectral_from_moments,
    higher_order_from_moments,
    higher_order_target,
    excess_trace_energy_from_moments,
    minimum_pr_spectral_from_moments,
    std_from_moments,
    moment_autocast_disabled,
    moment_matmul,
)


def adapt_lambdas(model, device):
    """Adapt-M5（math.md §2.2.14.11）：从 M̄ 双时间常数诊断算每模态逃逸门控 λ_m。

    λ_m = λ_min + (λ_max−λ_min)·sigmoid(β·def_m − γ·Δ_m)。
    返回 (λ_image, λ_text)，均为带 device 的 fp32 标量张量——从 detach 的 EMA 算出，
    不引入新梯度路径，故只缩放损失幅度；λ>0 不反转已有梯度的符号，但不保证该梯度非零。
    Δ 的符号与平稳性没有矩阵 DS 定理保证，β、γ 反馈仍是启发式。
    关闭时返回 (1,1)（完全旧行为）；冷启动无诊断时 λ=λ_min（保守，保 M5 逐点成立）。
    """
    cfg = model.cfg
    if not getattr(cfg, "adapt_gate_enabled", False):
        one = torch.ones((), device=device, dtype=torch.float32)
        return one, one
    lo = float(cfg.adapt_gate_lambda_min)
    hi = float(cfg.adapt_gate_lambda_max)
    beta = float(cfg.adapt_gate_beta)
    gamma = float(cfg.adapt_gate_gamma)
    space = getattr(cfg, "adapt_gate_space", "token")
    if space in ("align", "pooled"):
        # 旧配置兼容：这两个 M̄ 空间已停止 observe，统一回退到 token 主表征。
        space = "token"
    out = []
    for mod in ("image", "text"):
        diag = model.memory_bank.health_diagnostics(mod, space)
        if diag is None:
            lam = lo                       # 冷启动：最小门控，绝不削弱基线逃逸
        else:
            def_m, delta_m = diag
            z = beta * def_m - gamma * delta_m
            lam = lo + (hi - lo) * float(torch.sigmoid(
                torch.tensor(z, dtype=torch.float32)).item())
        out.append(torch.tensor(lam, device=device, dtype=torch.float32))
    return out[0], out[1]


def sample_pooled(model, tokens, valid):
    """§2.2.28 样本级读出：默认 masked mean；attn 时用模型的 attention pool。

    attention pool 的 query 与 token 可能 dtype 不同（训练 fp32 参数 + bf16
    激活），先对齐到 query dtype，再由 head/anti 统一转 fp32。
    §2.2.111：若模型带池化谱带且已就绪，输出再经 (z-mu)M+mu（未就绪时原样）。
    """
    pool = getattr(model, "sample_pool", None)
    if pool is None:
        out = masked_token_mean(tokens.float(), valid)
    else:
        out = pool(tokens.to(dtype=pool.query.dtype), valid)
    band = getattr(model, "pooled_spectral_band", None)
    if band is not None and model.training:
        out = band.apply(out)
    return out


def mask_patches(batch, n_patches, ratio, device):
    """随机遮住一部分 patch，返回 [B,N] 的 bool 掩码。"""
    return torch.rand(batch, n_patches, device=device) < ratio


def block_mask_patches(batch, n_patches, ratio, device, num_blocks=4):
    """I-JEPA 式多块掩码（§2.2.1）：在 2D patch 网格上采样 num_blocks 个随机矩形块，
    每块面积约 ratio/num_blocks 的 n_patches；返回 [B,N] bool（True=掩）。

    逐位置 Bernoulli 掩码会给「被掩 patch」留下相邻可见 patch（可抄捷径、学不到全局结构），
    连续块掩码的块内部两侧皆掩、无抄捷径（Lean: BlockMask.block_interior_no_shortcut）。
    """
    side = int(round(n_patches ** 0.5))
    mask = torch.zeros(batch, n_patches, dtype=torch.bool, device=device)
    block_area = max(1, int(ratio * n_patches / max(1, num_blocks)))
    for b in range(batch):
        m2d = mask[b].view(side, side)
        for _ in range(num_blocks):
            ar = float(0.5 + 1.5 * torch.rand(1, device=device).item())  # 宽高比 0.5~2.0
            bh = max(1, min(side, int(round((block_area * ar) ** 0.5))))
            bw = max(1, min(side, int(round(block_area / bh))))
            r = torch.randint(0, side - bh + 1, (1,), device=device).item()
            c = torch.randint(0, side - bw + 1, (1,), device=device).item()
            m2d[r:r + bh, c:c + bw] = True
    return mask


def mask_text(ids, mask_id, ratio, device, pad_id=None):
    """随机把一部分**内容** token 替换为 mask_id；pad 位不掩。

    pad_id 给定时排除 pad（与推理侧 `predict_masked_text` 口径一致）：pad 不是内容，
    被掩再预测只会在 cosine_loss 里产生无意义误差、浪费梯度。pad_id=None 时退化为
    旧行为（兼容未传 pad_id 的调用方）。
    """
    out = ids.clone()
    m = torch.rand(ids.shape, device=device) < ratio
    if pad_id is not None:
        m = m & (ids != pad_id)
    out[m] = mask_id
    return out


def modality_dropout_source(src_tokens, src_valid, prob, device):
    """跨模态重建的源模态 dropout（逐样本）：置零源 token，并随机保留/清空 valid。

    返回 ``(tokens, valid, drop_frac, zero_frac, query_only_frac)``。
    ``prob<=0`` 时逐位返回原张量（旧行为）。命中样本中一半保留 valid（zero 分支：
    源 token 全零但占位仍有效），一半清空 valid（query_only 分支：无源）。
    """
    p = float(prob or 0.0)
    if p <= 0.0:
        zero = torch.zeros((), device=device)
        return src_tokens, src_valid, zero, zero, zero
    batch = src_tokens.shape[0]
    u = torch.rand(batch, device=device)
    drop = u < p
    if not bool(drop.any()):
        zero = torch.zeros((), device=device)
        return src_tokens, src_valid, zero, zero, zero
    keep = (~drop).to(dtype=src_tokens.dtype)[:, None, None]
    out_tokens = src_tokens * keep
    query_only = drop & (torch.rand(batch, device=device) < 0.5)
    out_valid = src_valid.clone()
    out_valid[query_only] = False
    denom = float(batch)
    return (out_tokens, out_valid,
            drop.float().sum() / denom,
            (drop & ~query_only).float().sum() / denom,
            query_only.float().sum() / denom)


def content_teacher_ids(ids, semantic_mask, pad_id):
    """把 chat 序列按 semantic_mask gather 成 caption-only 教师输入（右侧 pad）。

    semantic_mask 与 valid mask 完全一致时直接返回原 ids，保持旧协议逐位不变。
    """
    if semantic_mask is None:
        return ids
    sem = semantic_mask.to(device=ids.device, dtype=torch.bool)
    if tuple(sem.shape) != tuple(ids.shape):
        raise ValueError(
            f"content_teacher_ids semantic_mask 形状 {tuple(sem.shape)} != ids {tuple(ids.shape)}")
    pad = int(pad_id) if pad_id is not None else 0
    valid_ref = ids != pad
    if torch.equal(sem, valid_ref):
        return ids
    out = torch.full_like(ids, pad)
    for b in range(ids.size(0)):
        pos = torch.nonzero(sem[b], as_tuple=False).flatten()
        n = int(pos.numel())
        if n > 0:
            out[b, :n] = ids[b, pos]
    return out


def scatter_content_features(feat, semantic_mask):
    """把 compact caption-only 教师 token 特征 scatter 回原 chat 位置，控制位填 0。"""
    sem = semantic_mask.to(device=feat.device, dtype=torch.bool)
    if tuple(sem.shape) != tuple(feat.shape[:2]):
        raise ValueError(
            f"scatter_content_features mask 形状 {tuple(sem.shape)} != feat[:2] {tuple(feat.shape[:2])}")
    out = torch.zeros_like(feat)
    for b in range(feat.size(0)):
        pos = torch.nonzero(sem[b], as_tuple=False).flatten()
        n = int(pos.numel())
        if n > 0:
            out[b, pos, :] = feat[b, :n, :]
    return out


def semantic_text_mask(ids, valid, excluded_ids):
    """返回语义内容位置的 bool mask：valid 去掉结构/特殊 token id。

    通用入口：excluded_ids 可为 tokenizer special/pad/mask 或 manifest 的
    wrap/separator token id；不硬编码具体 tokenizer 词表。空集合时逐位返回 valid；
    pad 已由 valid 排除，因此无需再单独判断。
    """
    valid_b = valid.to(dtype=torch.bool)
    vals = sorted({
        int(x) for x in (excluded_ids or ())
        if isinstance(x, int) and not isinstance(x, bool) and x >= 0})
    if not vals:
        return valid_b
    special = torch.tensor(vals, dtype=ids.dtype, device=ids.device)
    return valid_b & ~torch.isin(ids, special)


def text_decoder_cross_forward(decoder, tokens, grad_block=0.0, **kwargs):
    """Run the same text decoder while projecting its parameter gradients.

    ``grad_block=0`` preserves the ordinary module call exactly.  At 1, all
    decoder parameters are detached only for this forward; gradients to the
    input ``tokens`` and other upstream tensors remain connected.  Buffers are
    shared and are not treated as trainable parameters.
    """
    if grad_block == 0.0:
        return decoder(tokens, **kwargs)
    if grad_block != 1.0:
        raise ValueError("grad_block only supports 0 or 1")
    from torch.func import functional_call
    # Keep the same requires_grad metadata as the original parameters.  With
    # activation checkpointing, a detached False leaf changes recomputation's
    # early-stop boundary and can make saved-tensor metadata disagree.  The
    # temporary leaf may receive grads, but the original parameter does not.
    params = {name: value.detach().requires_grad_(value.requires_grad)
              for name, value in decoder.named_parameters()}
    buffers = {name: value for name, value in decoder.named_buffers()}
    return functional_call(decoder, (params, buffers), (tokens,), kwargs)


def text_decoder_head_forward(decoder, hidden, grad_block=0.0):
    """Sparse LM head; at block=1 detach only its weight/bias, not hidden."""
    if grad_block == 0.0:
        return decoder.head(hidden)
    if grad_block != 1.0:
        raise ValueError("grad_block only supports 0 or 1")
    weight = decoder.head.weight.detach().requires_grad_(decoder.head.weight.requires_grad)
    bias = decoder.head.bias
    if bias is not None:
        bias = bias.detach().requires_grad_(bias.requires_grad)
    return F.linear(hidden, weight, bias)


def text_reconstruction_loss(decoder, tokens, target_ids, pad_id, source_is_text=False,
                             valid=None, loss_valid=None, decoder_grad_block=0.0,
                             decoder_input_float=False, source_tokens=None,
                             source_mask=None, decoder_h=None,
                             return_hidden=False):
    """文本逐位置 CE 的稀疏实现：默认只为非 pad 位置计算大词表 logits。

    返回 ``(loss, valid_logits, valid_mask)``。``valid_mask`` 是实际参与 CE 的
    位置；默认等于 ``target_ids != pad_id``，因此自重建保持“全非 pad”口径。
    ``valid`` 可显式传给文本 decoder（例如编码器返回的有效位）；``loss_valid``
    可进一步限制 CE 位置，供跨模态文本只监督确实被 mask 替换的目标位置。

    ``source_tokens``（DEV §2.2.90 / C331，opt-in）非空时把图像源 token 序列接到
    decoder 输入尾部，让 decoder 直接按内容检索每个源 token；``source_mask`` 是
    其有效位。文本源会泄漏答案，因此 ``source_is_text=True`` 时禁止传入。

    若没有有效目标，则仍在空 token 集合上调用 LM head，并返回同时连接 decoder
    特征/head 与输入 query 的精确零，避免 NaN，也保留良定义的零梯度路径。

    ``decoder_h``（C397）非空时跳过 decoder 前向，直接对已解码的主 Lq 行做 CE。
    它用于 extra slots 路径：slots 已经通过 decoder self-attention 影响主行；
    调用方必须保证 ``decoder_h`` 长度与 ``target_ids`` 一致（slots 不计入 CE）。
    """
    if source_tokens is not None and source_is_text:
        raise ValueError("source_tokens 只允许图像源；文本源会把答案泄漏进 decoder")
    if decoder_h is not None and source_tokens is not None:
        raise ValueError("decoder_h 与 source_tokens 不能同时使用")
    target_valid = target_ids != pad_id
    source_valid = target_valid if valid is None else valid.to(
        device=target_ids.device, dtype=torch.bool)
    ce_valid = target_valid if loss_valid is None else (
        target_valid & loss_valid.to(device=target_ids.device, dtype=torch.bool))
    decoder_tokens = tokens.float() if decoder_input_float else tokens
    _extra = ({} if source_tokens is None
              else {"source": source_tokens, "source_valid": source_mask})
    if decoder_h is not None:
        h = decoder_h
        if h.size(1) != target_ids.size(1):
            raise ValueError(
                f"decoder_h 长度 {h.size(1)} 与 target_ids 长度 {target_ids.size(1)} 不一致")
    elif source_is_text or valid is not None:
        h = text_decoder_cross_forward(
            decoder, decoder_tokens, grad_block=decoder_grad_block,
            return_logits=False, valid=source_valid, **_extra)
    else:
        h = text_decoder_cross_forward(
            decoder, decoder_tokens, grad_block=decoder_grad_block,
            return_logits=False, **_extra)
    valid_h = h[ce_valid]
    logits = text_decoder_head_forward(decoder, valid_h, decoder_grad_block)
    if valid_h.numel() == 0:
        zero = logits.sum() * 0.0 + h.sum() * 0.0
        if return_hidden:
            return zero, logits, ce_valid, h
        return zero, logits, ce_valid
    loss = F.cross_entropy(logits, target_ids[ce_valid])
    if return_hidden:
        return loss, logits, ce_valid, h
    return loss, logits, ce_valid




def masked_mse(pred, target, valid=None):
    """逐元素 MSE；``valid`` 为 [B,L] token mask，空有效集合返回连接 pred 的零。"""
    if valid is None:
        return F.mse_loss(pred, target)
    mask = valid.to(device=pred.device, dtype=pred.dtype)
    while mask.ndim < pred.ndim:
        mask = mask.unsqueeze(-1)
    mask = mask.expand_as(pred)
    denom = mask.sum()
    squared_error = (pred - target).pow(2) * mask
    zero = pred.sum() * 0.0
    return torch.where(denom > 0, squared_error.sum() / denom.clamp_min(1.0), zero)


def ladder_gates(stage):
    """P0 最小 JEPA 阶梯的阶段门（§2.2.35）。

    image → text → shared → cross → decoder 逐级打开：
    - image:   仅图像 self-JEPA；
    - text:    图像 + 文本 self-JEPA（shared 与 text 相同，共享与否由 share_trunk 控制）；
    - shared:  同 text，用于共享核心对照；
    - cross:   + 跨模态预测/重建（cross、cross_pred）；
    - decoder: + 自重建 decoder（recon）；
    - full:    现行完整配方，不做任何重加权。
    非 full 阶段的其余辅助损失在 forward 中整体置零。
    """
    stage = str(stage or "full")
    if stage == "full":
        return {"image": 1.0, "text": 1.0, "cross": 1.0, "decoder": 1.0}
    if stage not in ("image", "text", "shared", "cross", "decoder"):
        raise ValueError(
            "ladder_stage 只支持 full|image|text|shared|cross|decoder")
    return {
        "image": 1.0,
        "text": 1.0 if stage in ("text", "shared", "cross", "decoder") else 0.0,
        "cross": 1.0 if stage in ("cross", "decoder") else 0.0,
        "decoder": 1.0 if stage == "decoder" else 0.0,
    }


def observe_valid_rows(model, modality, space, tokens, valid=None, use_history=True,
                       sequence_decomp=None):
    """把有效 token 行交给 M̄；空集合也走同一 observe/DDP 合并路径。

    ``aggregate`` 对 ``[0,D]`` 返回连接输入的精确零矩和 n=0。不能在此提前
    return：DDP 下若一个 rank 全 pad、另一个 rank 非空，跳过 all_gather 会卡死。
    空块不伪造样本；旧 EMA 非空时仍按本 step 的 α 衰减，旧 EMA 为空时保持 n=0。

    ``sequence_decomp`` 仅用于 token 的只读 W/G 持久化，不改变返回的损失矩。
    """
    rows = valid_token_rows(tokens, valid)
    within = None
    if sequence_decomp is not None:
        within = (sequence_decomp["Cw"], sequence_decomp["g"])
    return model.memory_bank.observe(
        modality, space, rows, training=model.training,
        use_history=use_history, return_higher_valid=True, within=within)




def pooled_residual_cosine_loss(pred_pool, tgt_pool, center, valid_rows,
                                eps=1e-6):
    """§2.2.50 pooled 残差余弦：先减历史 target 均值，再比较样本特异方向。

    ``pred_pool``/``tgt_pool`` 为 [B,d]；``center`` 为 FIFO target 均值 [d] 或
    [1,d]（detached）。目标残差范数 <=eps 或 ``valid_rows=False`` 的行精确旁路。
    常数预测在精确中心化目标上的平均余弦为 0，因此该损失没有常数零解；但
    FIFO 均值有陈旧性，不能把该性质当作总体无偏保证。
    """
    if pred_pool.ndim != 2 or tgt_pool.ndim != 2:
        raise ValueError("pooled_residual_cosine_loss 需要 [B,d]")
    if pred_pool.shape != tgt_pool.shape:
        raise ValueError("pred/tgt pooled 形状不一致")
    center = center.reshape(1, -1).to(device=pred_pool.device,
                                     dtype=pred_pool.dtype)
    p = pred_pool - center
    t = tgt_pool.detach() - center
    t_norm = t.float().norm(dim=-1)
    use = valid_rows.to(device=pred_pool.device, dtype=torch.bool) & (
        t_norm > float(eps))
    zero = pred_pool.sum() * 0.0
    if not bool(use.any()):
        return zero, {"valid": False, "count": 0,
                      "target_residual_norm_mean": 0.0, "cos_mean": 0.0}
    cos = F.cosine_similarity(p.float(), t.float(), dim=-1)
    loss = ((1.0 - cos) * use.to(cos.dtype)).sum() / use.to(cos.dtype).sum().clamp_min(1.0)
    return loss, {
        "valid": True,
        "count": int(use.sum().detach().cpu()),
        "target_residual_norm_mean": float(t_norm[use].mean().detach().cpu()),
        "cos_mean": float(cos[use].mean().detach().cpu()),
    }




def cross_pred_query_drop(mode, global_micro_step=None):
    """C70：返回 (图像目标 query 全 mask, 文本目标 query 全 mask)。

    legacy/ctx 都保留目标模态上下文；alternate 在偶数块文本 drop、图像 ctx，
    奇数块相反。该函数只做确定性调度，不生成 mask 或改变 source。
    """
    mode = str(mode)
    if mode in ("legacy", "ctx"):
        return False, False
    if mode != "alternate":
        raise ValueError(f"未知 cross_pred_query_mode={mode}")
    if global_micro_step is None:
        raise ValueError("cross_pred_query_mode=alternate 需要 global_micro_step")
    r = int(global_micro_step)
    if r < 0:
        raise ValueError("global_micro_step 必须为非负整数")
    return r % 2 == 1, r % 2 == 0


def cosine_loss(a, b, valid=None):
    """潜空间余弦距离，JEPA 预测目标。

    ``valid`` 为可选的 ``[B,L]`` bool 掩码；文本 pad 等无效位置不参与平均。
    没有有效位置时返回与 a 相连的零，避免 NaN 或无意义的 pad 目标。
    """
    per_pos = 1.0 - F.cosine_similarity(a, b, dim=-1)  # [B,L]
    if valid is None:
        return per_pos.mean()
    mask = valid.to(dtype=per_pos.dtype)
    denom = mask.sum()
    zero = a.sum() * 0.0
    return torch.where(denom > 0, (per_pos * mask).sum() / denom.clamp_min(1.0), zero)


def _cross_pred_position_loss(pred, target, kind="cosine"):
    """返回未做 mask 归约的 [B,L] 逐位置 cross-prediction 损失。"""
    if pred.shape != target.shape:
        raise ValueError(f"cross-pred pred/target shape mismatch: {pred.shape} vs {target.shape}")
    if kind == "cosine":
        return 1.0 - F.cosine_similarity(pred, target, dim=-1)
    if kind == "l1":
        return (pred - target).abs().mean(dim=-1)
    raise ValueError("cross_pred_loss 只支持 cosine|l1")


def layered_cross_pred_normalize(edges, *, source_norm="mean", target_norm="mean",
                                 row_weight="instance", missing="renormalize",
                                 target_coeff=None, target_weights=None,
                                 pair_scale=2.0, target_schema=None,
                                 target_valid=None, batch_size=None):
    """K 个 target、每 target 多个 source 的逐位置预测损失归一化。

    对应 math/dev.md §2.2.72。每个 edge 是字典：
      target/source: 模态名；
      per_pos: [B,L] 未归约损失（cosine 或坐标平均 L1）；
      valid: [B,L] bool，仅由 target 位置决定；
      source_present: [B] bool 或标量 bool；
      weight: 可选非负标量，默认 1。

    返回 ``(loss, info)``。``info["targets"][q]`` 含未乘 target 系数的 q 损失、
    token 数、活跃行/source 数与有效状态；INACTIVE 的零只是可微计分占位，
    不表示预测完美。target_coeff 是模态/课程系数，不进入 target_mean 的分母。

    本函数只做有限张量加权，不创造负例或跨实例统计，也不处理 DDP 全局计数。
    """
    if source_norm not in ("mean", "sum"):
        raise ValueError("source_norm 只支持 mean|sum")
    if target_norm not in ("mean", "sum"):
        raise ValueError("target_norm 只支持 mean|sum")
    if row_weight not in ("instance", "token"):
        raise ValueError("row_weight 只支持 instance|token")
    if missing not in ("renormalize", "fixed_k", "legacy_target_only"):
        raise ValueError("missing 只支持 renormalize|fixed_k|legacy_target_only")
    if not math.isfinite(float(pair_scale)) or float(pair_scale) <= 0.0:
        raise ValueError("pair_scale 必须为有限正数")
    if not edges:
        raise ValueError("layered cross-pred 需要至少一条边")

    target_order = ([str(q) for q in target_schema] if target_schema is not None else [])
    for edge in edges:
        q = str(edge["target"])
        if q not in target_order:
            if target_schema is not None:
                raise ValueError(f"边 target={q} 不在 target_schema 中")
            target_order.append(q)
    if len(set(target_order)) != len(target_order):
        raise ValueError("target_schema 不能含重复模态")
    if target_coeff is None:
        target_coeff = {}
    if target_weights is None:
        target_weights = {}

    first = edges[0]["per_pos"]
    if not torch.is_tensor(first):
        raise TypeError("per_pos 必须是张量")
    device, dtype = first.device, first.dtype
    zero = first.sum() * 0.0
    known_batch = int(first.shape[0]) if first.ndim == 2 else None
    targets = {}
    diagnostics = {}

    for q in target_order:
        q_edges = [e for e in edges if str(e["target"]) == q]
        q_zero = zero
        rows = None
        n_q = None
        for e in q_edges:
            per_pos = e["per_pos"]
            valid = e["valid"]
            if per_pos.ndim != 2 or valid.shape != per_pos.shape:
                raise ValueError(f"{q}←{e['source']} 需要 per_pos/valid 均为 [B,L] 且形状一致")
            if per_pos.device != device:
                raise ValueError("同一批 cross-pred 边必须位于同一 device")
            valid_f = valid.to(device=device, dtype=dtype)
            n = valid_f.sum(dim=1)
            if rows is None:
                rows = per_pos.shape[0]
                n_q = n
            elif per_pos.shape[0] != rows:
                raise ValueError("同一 target 的所有边必须有相同 B")
            else:
                # target 掩码由 q 决定；不同 source 可复用同一预测目标。
                # 这里不做 device 上的逐值同步比较；调用方必须为同一 q 传
                # 相同掩码，n_q 以第一条边为准。
                pass

        if n_q is None:
            if missing != "fixed_k":
                continue
            if target_valid is not None and q in target_valid:
                v = target_valid[q]
                if not torch.is_tensor(v):
                    raise TypeError(f"target_valid[{q}] 必须是张量")
                n_q = v.to(device=device, dtype=dtype).sum(dim=1)
            elif batch_size is not None or rows is not None or known_batch is not None:
                # 已从其他 target 的边得知 B；空 target 用零计数占位。
                b0 = int(batch_size) if batch_size is not None else (
                    int(rows) if rows is not None else int(known_batch))
                n_q = torch.zeros(b0, dtype=dtype, device=device)
            else:
                raise ValueError(f"fixed_k 的 target={q} 没有边，需 target_valid 或 batch_size")
            rows = n_q.shape[0]
        assert rows is not None and n_q is not None
        b = n_q.shape[0]
        if batch_size is not None and b != int(batch_size):
            raise ValueError("target valid 的 B 与 batch_size 不一致")
        if missing == "fixed_k":
            row_eligible = n_q > 0
        elif missing == "legacy_target_only":
            # 旧实现完全不检查 source；source_present 只用于诊断。
            row_eligible = n_q > 0
        else:
            row_eligible = torch.zeros(b, dtype=torch.bool, device=device)

        weighted_sum = torch.zeros(b, dtype=dtype, device=device)
        weight_sum = torch.zeros(b, dtype=dtype, device=device)
        active_sources = torch.zeros(b, dtype=dtype, device=device)
        edge_info = {}

        for e in q_edges:
            s = str(e["source"])
            per_pos = e["per_pos"]
            valid_f = e["valid"].to(device=device, dtype=dtype)
            present = e.get("source_present", True)
            if not torch.is_tensor(present):
                present = torch.as_tensor(present, dtype=torch.bool, device=device)
            present = present.to(device=device, dtype=torch.bool).reshape(-1)
            if present.numel() == 1:
                present = present.expand(b)
            if present.numel() != b:
                raise ValueError("source_present 必须是标量或 [B]")
            ew = float(e.get("weight", 1.0))
            if not math.isfinite(ew) or ew < 0.0:
                raise ValueError("边 weight 必须为有限非负数")

            numerator_all = (per_pos * valid_f).sum(dim=1)
            active = present & (n_q > 0)
            if missing == "legacy_target_only":
                included = n_q > 0
            else:
                included = active
            numerator = torch.where(included, numerator_all, torch.zeros_like(numerator_all))
            # 每个可用 target 行先做 token 均值。fixed_k 的缺失边保留零分子，
            # 但下面仍把其固定 ew 计入 source 分母。
            row_edge_loss = numerator_all / n_q.clamp_min(1.0)
            if missing != "legacy_target_only":
                row_edge_loss = torch.where(
                    active, row_edge_loss, torch.zeros_like(row_edge_loss))
            weighted_sum = weighted_sum + ew * row_edge_loss
            if missing == "fixed_k":
                weight_sum = weight_sum + torch.full_like(n_q, ew)
            else:
                weight_sum = weight_sum + torch.where(
                    included, torch.full_like(n_q, ew), torch.zeros_like(n_q))
                if missing == "renormalize":
                    row_eligible = row_eligible | included
            active_sources = active_sources + active.to(dtype)
            edge_info[s] = {
                "sum": numerator.sum().detach(),
                "target_tokens": n_q.sum().detach(),
                "active_rows": active.sum().detach(),
                "present_rows": present.sum().detach(),
                "valid": bool(active.any().item()),
            }
            q_zero = q_zero + numerator.sum() * 0.0

        if source_norm == "mean":
            # fp16 的 torch.finfo.eps 虽可表示，但 clamp 只用于零分母占位；
            # 对未合格行随后会 where 置零。使用安全下界避免除零/溢出。
            safe_w = torch.where(weight_sum > 0, weight_sum,
                                 torch.ones_like(weight_sum))
            row_loss = weighted_sum / safe_w
        else:
            row_loss = weighted_sum
        row_loss = torch.where(row_eligible, row_loss, torch.zeros_like(row_loss))

        if row_weight == "token":
            row_weights = n_q
        else:
            row_weights = (n_q > 0).to(dtype)
            if missing == "renormalize":
                row_weights = row_eligible.to(dtype)
        row_weights = torch.where(
            row_eligible if missing != "fixed_k" else (n_q > 0),
            row_weights, torch.zeros_like(row_weights))
        denom = row_weights.sum()
        safe_denom = torch.where(denom > 0, denom, torch.ones_like(denom))
        q_loss = torch.where(
            denom > 0,
            (row_loss * row_weights).sum() / safe_denom,
            q_zero)
        q_active = bool((row_weights > 0).any().item())
        coeff = float(target_coeff.get(q, 1.0))
        tw = float(target_weights.get(q, 1.0))
        if not math.isfinite(coeff) or coeff < 0.0:
            raise ValueError("target_coeff 必须为有限非负数")
        if not math.isfinite(tw) or tw < 0.0:
            raise ValueError("target weight 必须为有限非负数")
        targets[q] = q_loss
        diagnostics[q] = {
            "loss": q_loss.detach(),
            "coeff": coeff,
            "target_weight": tw,
            "active": q_active,
            "target_tokens": n_q.sum().detach(),
            "active_rows": row_eligible.sum().detach(),
            "active_sources": active_sources.sum().detach(),
            "edges": edge_info,
        }

    # renormalize 下，schema 中完全没有边/有效位置的 target 不进入 Q_mu；
    # fixed_k 则保留全部声明 target 的零占位和固定 K 分母。
    counted_targets = [q for q in target_order
                       if q in targets and (missing == "fixed_k" or diagnostics[q]["active"])]
    active_targets = [q for q in target_order if q in diagnostics and diagnostics[q]["active"]]
    if target_norm == "mean":
        denom = len(counted_targets)
        if denom == 0:
            total = zero
        else:
            total = sum(
                (targets[q] * float(target_coeff.get(q, 1.0))
                 * float(target_weights.get(q, 1.0))
                 for q in counted_targets), zero) / float(denom)
    else:
        total = sum(
            (targets[q] * float(target_coeff.get(q, 1.0))
             * float(target_weights.get(q, 1.0))
             for q in counted_targets), zero)
    total = total * float(pair_scale)
    info = {"targets": diagnostics, "active_targets": active_targets,
            "scale": float(pair_scale), "loss": total.detach()}
    return total, info


def jepa_confidence_weight(logvar, uncertainty_s_max=4.0):
    """DEV §2.2.294：把置信度 logit 映射到 [w_min, 1]，w_min=exp(-s_max)。"""
    smax = float(uncertainty_s_max)
    if not (math.isfinite(smax) and 0.0 < smax <= 50.0):
        raise ValueError("jepa_uncertainty_s_max 必须在 (0, 50]")
    w_min = math.exp(-smax)
    return w_min + (1.0 - w_min) * torch.sigmoid(logvar.float())


def jepa_feedback_weight(pred, target, uncertainty_prior=0.25, eps=1e-6,
                         uncertainty_s_max=4.0):
    """DEV §2.2.294 闭式逐 token 负反馈：w=clip(prior/e, w_min, 1)。

    误差 `e = 1 - cos` 先 detach，再反馈到权重；返回 `(w, e)`，其中 `w`
    不携带梯度、`e` 保留对预测的梯度。无额外头/参数/跨 step 状态。
    """
    prior = float(uncertainty_prior)
    smax = float(uncertainty_s_max)
    if not (math.isfinite(prior) and prior > 0.0):
        raise ValueError("jepa_uncertainty_prior 必须为有限正数")
    if not (math.isfinite(smax) and 0.0 < smax <= 50.0):
        raise ValueError("jepa_uncertainty_s_max 必须在 (0, 50]")
    if pred.shape != target.shape:
        raise ValueError(
            f"uncertainty_feedback pred/target shape mismatch: {pred.shape} vs {target.shape}")
    p = F.normalize(pred, dim=-1, eps=float(eps))
    t = F.normalize(target.detach(), dim=-1, eps=float(eps))
    e = 0.5 * (p - t).pow(2).sum(dim=-1)
    w_min = math.exp(-smax)
    w = torch.clamp(prior / e.detach().clamp_min(float(eps)),
                    min=w_min, max=1.0)
    return w, e


def jepa_target_loss(pred, target, valid=None, kind="cosine", eps=1e-6,
                     logvar=None, uncertainty_prior=0.25,
                     uncertainty_s_max=4.0):
    """JEPA 逐 token 目标：cosine（旧）、LN 后 L1/L2，或 DEV §2.2.294 置信度加权。

    `uncertainty` 使用 `w * (1-cos) - prior * log w`，`w` 由
    `logvar`（形状 `[B,L,1]`）经 `jepa_confidence_weight` 得到；
    `uncertainty_feedback` 使用同一损失但 `w=clip(prior/(1-cos), w_min, 1)`
    逐 token 闭式负反馈（不需要 logvar/预测头）。target 始终 detach；不引入
    batch 统计或跨样本依赖，B=1/g=1 时逐 token 定义。
    """
    if kind == "cosine":
        return cosine_loss(pred, target, valid=valid)
    if kind in ("uncertainty", "uncertainty_feedback"):
        prior = float(uncertainty_prior)
        smax = float(uncertainty_s_max)
        if not (math.isfinite(prior) and prior > 0.0):
            raise ValueError("jepa_uncertainty_prior 必须为有限正数")
        if not (math.isfinite(smax) and 0.0 < smax <= 50.0):
            raise ValueError("jepa_uncertainty_s_max 必须在 (0, 50]")
        if pred.shape != target.shape:
            raise ValueError(
                f"uncertainty pred/target shape mismatch: {pred.shape} vs {target.shape}")
        if kind == "uncertainty":
            if logvar is None:
                raise ValueError("kind=uncertainty 需要 logvar 置信度 logit")
            lv = logvar.to(device=pred.device, dtype=pred.dtype)
            if lv.ndim == pred.ndim - 1:
                lv = lv.unsqueeze(-1)
            expected = pred.shape[:-1] + (1,)
            if lv.shape != expected:
                raise ValueError(
                    f"uncertainty logvar shape {lv.shape} != expected {expected}")
            p = F.normalize(pred, dim=-1, eps=float(eps))
            t = F.normalize(target.detach(), dim=-1, eps=float(eps))
            e = 0.5 * (p - t).pow(2).sum(dim=-1)
            w = jepa_confidence_weight(lv.squeeze(-1), smax)
        else:
            if logvar is not None:
                raise ValueError(
                    "kind=uncertainty_feedback 不使用 logvar；应使用闭式误差反馈")
            w, e = jepa_feedback_weight(
                pred, target, uncertainty_prior=prior, eps=eps,
                uncertainty_s_max=smax)
        per_pos = w * e - prior * torch.log(w)
        if valid is None:
            return per_pos.mean()
        mask = valid.to(device=per_pos.device, dtype=per_pos.dtype)
        if mask.shape != per_pos.shape:
            raise ValueError(
                f"uncertainty valid shape {mask.shape} != token shape {per_pos.shape}")
        denom = mask.sum()
        zero = pred.sum() * 0.0
        return torch.where(denom > 0, (per_pos * mask).sum() / denom.clamp_min(1.0), zero)
    if kind not in ("ln_l1", "ln_l2"):
        raise ValueError(
            "jepa_loss_kind 只支持 cosine|ln_l1|ln_l2|uncertainty|uncertainty_feedback")
    p = F.layer_norm(pred, (pred.size(-1),), eps=float(eps))
    t = F.layer_norm(target.detach(), (target.size(-1),), eps=float(eps))
    if kind == "ln_l1":
        return masked_l1_loss(p, t, valid=valid)
    return masked_mse(p, t, valid=valid)


def masked_l1_loss(pred, target, valid=None):
    """C75 式 (C75.2)：目标 token 等权、最后一维坐标平均的 L1。

    ``valid`` 为可选的 ``[B,L]`` bool 掩码；空目标返回与 ``pred`` 相连的零。
    target 由调用方 detach；非目标位置和非 active 坐标不进入分子。B>1 时
    一个 microbatch 内所有有效 token 合并计数，梯度累积仍逐块等权平均。
    """
    if pred.shape != target.shape:
        raise ValueError(f"L1 pred/target shape mismatch: {pred.shape} vs {target.shape}")
    per_pos = (pred - target).abs().mean(dim=-1)  # [B,L]，坐标平均
    if valid is None:
        return per_pos.mean()
    mask = valid.to(dtype=per_pos.dtype)
    if mask.shape != per_pos.shape:
        raise ValueError(f"L1 valid shape {mask.shape} != token shape {per_pos.shape}")
    denom = mask.sum()
    zero = pred.sum() * 0.0
    return torch.where(denom > 0, (per_pos * mask).sum() / denom.clamp_min(1.0), zero)


@torch.no_grad()
def cross_prediction_observations(pred, target, source, pred_valid, target_valid,
                                  source_valid, prefix):
    """只读汇总现有跨模态预测的 pooled 几何，不构造新目标或计算梯度。

    所有范数/误差先按序列 masked-mean，再只在 source 与 target 均非空的样本上
    等权平均。另给 token 级 MSE（有效 token 数*d 归一化），两种口径不得混用。
    无有效序列时数值键写零，同时 ``valid_sequences=0``；零不代表完美预测。
    """
    pred = pred.detach().float()
    target = target.detach().float()
    source = source.detach().float()
    pred_valid = pred_valid.to(device=pred.device, dtype=torch.bool)
    target_valid = target_valid.to(device=target.device, dtype=torch.bool)
    source_valid = source_valid.to(device=source.device, dtype=torch.bool)
    paired = pred_valid.any(dim=1) & target_valid.any(dim=1) & source_valid.any(dim=1)
    count = int(paired.sum().item())
    zero = pred.sum() * 0.0
    out = {f"{prefix}_valid_sequences": float(count)}
    if count:
        pred_pool = masked_token_mean(pred, pred_valid)
        target_pool = masked_token_mean(target, target_valid)
        source_pool = masked_token_mean(source, source_valid)
        p, t, s = pred_pool[paired], target_pool[paired], source_pool[paired]
        mse = (p - t).square().mean(dim=-1).mean()
        cos = F.cosine_similarity(p, t, dim=-1, eps=1e-12).mean()
        out.update({
            f"{prefix}_pooled_mse": mse,
            f"{prefix}_pooled_cos": cos,
            f"{prefix}_pred_pooled_rms": p.square().mean(dim=-1).sqrt().mean(),
            f"{prefix}_target_pooled_rms": t.square().mean(dim=-1).sqrt().mean(),
            f"{prefix}_source_pooled_rms": s.square().mean(dim=-1).sqrt().mean(),
        })
    else:
        for key in ("pooled_mse", "pooled_cos", "pred_pooled_rms",
                    "target_pooled_rms", "source_pooled_rms"):
            out[f"{prefix}_{key}"] = zero
    both = pred_valid & target_valid
    n = int(both.sum().item())
    if n:
        d = pred.size(-1)
        token_mse = ((pred - target).square() * both.unsqueeze(-1)).sum() / (n * d)
        out[f"{prefix}_token_mse"] = token_mse
        out[f"{prefix}_valid_tokens"] = float(n)
    else:
        out[f"{prefix}_token_mse"] = zero
        out[f"{prefix}_valid_tokens"] = 0.0
    return out


def valid_token_rows(tokens, valid_mask=None):
    """把 [B,L,d] 的有效 token 展平为 [N_valid,d]；无 mask 时保留全部。"""
    if tokens.ndim != 3:
        raise ValueError(f"tokens 必须为 [B,L,d]，得到 {tuple(tokens.shape)}")
    if valid_mask is None:
        return tokens.reshape(-1, tokens.size(-1))
    mask = valid_mask.to(device=tokens.device, dtype=torch.bool).reshape(-1)
    return tokens.reshape(-1, tokens.size(-1))[mask]


def token_ipr_evidence(tokens, eps=1e-12):
    """返回 IPR 数值与有效性；零迹、n<3、非有限输入均为 INVALID。"""
    from evaluation.evidence import Evidence

    z = tokens.reshape(tokens.size(0), -1).detach().float()
    n = int(z.size(0))
    if n < 3:
        return Evidence.unavailable("INSUFFICIENT_SAMPLES_N_LT_3", n=n)
    if not torch.isfinite(z).all():
        return Evidence.invalid("NON_FINITE_INPUT", n=n)
    zc = z - z.mean(dim=0, keepdim=True)
    # 先统一缩放再平方，避免 1e38 级有限输入在 square/mean 中溢出。
    scale = zc.detach().abs().amax().clamp_min(1e-30)
    zs = zc / scale
    energy = zs.square().mean()
    if not torch.isfinite(energy).all():
        return Evidence.invalid("NON_FINITE_CENTERED_TRACE", n=n)
    if float(energy.cpu()) <= eps:
        return Evidence.invalid("ZERO_CENTERED_TRACE", n=n)
    G = moment_matmul(zs, zs.t()) / float(n)
    ipr = ((G * G).sum() / (G.diagonal().sum() ** 2)).item()
    if not math.isfinite(ipr):
        return Evidence.invalid("NON_FINITE_IPR", n=n)
    return Evidence.valid(ipr, n=n)


def gram_anchor_loss(z_s, z_t, max_tokens=0, valid=None):
    """逐样本的有效 token Gram 锚定（§3.4），支持图文长度不同与 pad。

    每个样本先按 ``valid`` 取 student/teacher 的同位置有效 token，再分别计算
    L2 归一化 Gram 与 MSE，最后对非空样本取平均。``max_tokens>0`` 时在每条序列
    自己的有效位置上无放回采样相同索引，student/teacher 始终一一对应；不同
    样本的 Gram 不拼接，因此长度可以不同。没有非空样本时返回连接 student 的零。
    """
    if z_s.shape[:2] != z_t.shape[:2]:
        raise ValueError("gram_anchor_loss 要求 student/teacher 的 [B,L] 相同；"
                         f"得到 {tuple(z_s.shape[:2])} vs {tuple(z_t.shape[:2])}")
    batch = z_s.size(0)
    if valid is None:
        valid = torch.ones(z_s.shape[:2], dtype=torch.bool, device=z_s.device)
    valid = valid.to(device=z_s.device, dtype=torch.bool)
    losses = []
    for b in range(batch):
        idx = valid[b].nonzero(as_tuple=False).flatten()
        n = int(idx.numel())
        if n == 0:
            continue
        if max_tokens and max_tokens > 0 and n > max_tokens:
            keep = torch.randperm(n, device=z_s.device)[:max_tokens]
            idx = idx[keep]
        stat_dtype = (torch.float64
                      if z_s.dtype == torch.float64 or z_t.dtype == torch.float64
                      else torch.float32)
        xs = F.normalize(z_s[b, idx].to(stat_dtype), dim=-1)
        xg = F.normalize(z_t[b, idx].to(stat_dtype), dim=-1)
        # C121: this is a second-order Gram statistic, not an attention logit.
        # Keep its matmuls fp32 under CUDA/CPU autocast; explicit fp64 inputs
        # are preserved by moment_matmul for numerical reference tests.
        gs = moment_matmul(xs, xs.t())
        gg = moment_matmul(xg, xg.t())
        losses.append(F.mse_loss(gs, gg))
    if not losses:
        return z_s.sum() * 0.0
    return torch.stack(losses).mean()


def frozen_token_anchor_loss(z, anchor, valid=None):
    """有效位置逐元素 MSE 到冻结初始 Z（DEV C6），不做归一化或池化。

    anchor 由调用方在 no_grad 下生成；本函数仍 detach，避免任何意外梯度。
    分母为 d*有效 token 数；空集合返回连接 z 的精确零。
    """
    if z.shape != anchor.shape:
        raise ValueError(f"token anchor shape mismatch: {tuple(z.shape)} vs {tuple(anchor.shape)}")
    anchor = anchor.detach()
    if valid is None:
        valid = torch.ones(z.shape[:2], dtype=torch.bool, device=z.device)
    valid = valid.to(device=z.device, dtype=torch.bool)
    mask = valid.unsqueeze(-1).to(z.dtype)
    denom = mask.sum() * float(z.size(-1))
    squared = (z - anchor).square() * mask
    zero = z.sum() * 0.0
    return torch.where(denom > 0, squared.sum() / denom.clamp_min(1.0), zero)


def _sequence_centered(z, valid):
    """逐序列有效 token 去均值；返回 r、N 和 mask，不跨 batch 混合。"""
    if z.ndim != 3:
        raise ValueError(f"expected [B,L,d], got {tuple(z.shape)}")
    if valid is None:
        valid = torch.ones(z.shape[:2], dtype=torch.bool, device=z.device)
    valid = valid.to(device=z.device, dtype=torch.bool)
    if valid.shape != z.shape[:2]:
        raise ValueError(f"valid shape {tuple(valid.shape)} != {tuple(z.shape[:2])}")
    zf = z.float()
    mask = valid.unsqueeze(-1).to(zf.dtype)
    counts = valid.sum(dim=1)
    n_safe = counts.clamp_min(1).to(zf.dtype)
    mean = (zf * mask).sum(dim=1) / n_safe.unsqueeze(-1)
    centered = (zf - mean.unsqueeze(1)) * mask
    return centered, counts, mask




def centered_anchor_normalized_loss(z, anchor, valid=None, min_energy=0.01,
                                     eps=1e-12):
    """C8.1/C8.2：合格序列的居中锚损失按冻结锚 raw energy 归一化。

    Q={N>=2, E_a>=min_energy}。返回 (loss, info)；无合格序列或锚总能量
    非正时返回连接 z 的零并标记 invalid。分母完全 detach，不产生二阶梯度。
    """
    if z.shape != anchor.shape:
        raise ValueError(f"center anchor shape mismatch: {tuple(z.shape)} vs {tuple(anchor.shape)}")
    if not math.isfinite(float(min_energy)) or min_energy < 0.0:
        raise ValueError("min_energy must be finite and non-negative")
    anchor = anchor.detach()
    valid = torch.ones(z.shape[:2], dtype=torch.bool, device=z.device) if valid is None else valid
    valid = valid.to(device=z.device, dtype=torch.bool)
    rz, counts, mask = _sequence_centered(z, valid)
    ra, _, _ = _sequence_centered(anchor, valid)
    d = int(z.size(-1))
    n_safe = counts.clamp_min(1).to(z.dtype)
    ea = ra.square().sum(dim=(1, 2)) / (n_safe * d)
    eligible = (counts >= 2) & (ea.detach() >= float(min_energy))
    eligible_w = eligible.to(z.dtype)
    raw_a = (ra.detach().square().sum(dim=(1, 2)) * eligible_w).sum()
    raw_l = ((rz - ra).square().sum(dim=(1, 2)) * eligible_w).sum()
    raw_z = (rz.detach().square().sum(dim=(1, 2)) * eligible_w).sum()
    zero = z.sum() * 0.0
    positive = bool(torch.isfinite(raw_a.detach()) and raw_a.detach() > float(eps))
    # C8.1 的分母是实际 raw anchor energy；只有空/非正集合走精确零旁路。
    # 不能 clamp_min(1)：0<raw_a<1 时会额外改变归一化比值。
    loss = raw_l / raw_a if positive else zero
    nq = int(counts[eligible].sum().detach().cpu())
    info = {
        "valid": bool(eligible.any().detach() and positive),
        "sequences": int(eligible.sum().detach().cpu()),
        "tokens": nq,
        "eligible_fraction": float(eligible.float().mean().detach().cpu()) if eligible.numel() else 0.0,
        "anchor_energy": float((raw_a.detach() / (nq * d)).cpu()) if nq else None,
        "online_energy": float((raw_z / (nq * d)).cpu()) if nq else None,
        "raw_anchor_energy": float(raw_a.detach().cpu()),
    }
    return loss, info
















def encode_with_frontend_capture(encoder, x, block_index=None, pool_store=None,
                                 **kwargs):
    """Run unchanged encoder and capture optional block output and final norm.

    C11 and C16 can share one clean forward. Hooks are removed in ``finally``;
    captured hidden states do not create a decoder/reader content bypass.

    ``pool_store``：给出可变 dict 时，同一次前向**额外**取编码器自己的前端池化行
    （`return_frontend_pool=True`，口径与导出 `image/text_frontend_mean` 逐项一致），
    写入 ``pool_store["pool"]``。DEV §2.2.179 的规范坐标目标需要它，而该目标与
    `front_online_*`（塔内 norm 输出）在文本侧头归一化后并不相同，故不能复用后者。
    """
    blocks = getattr(getattr(encoder, "frontend", None), "blocks", None)
    if block_index is not None and blocks is None:
        raise ValueError("C11 requires encoder.frontend.blocks")
    k = int(block_index) if block_index is not None else None
    if k is not None and (k < 0 or k >= len(blocks)):
        raise ValueError(f"C11 block {k} outside [0,{len(blocks) - 1}]")
    store = {}

    handles = []
    if k is not None:
        def capture_block(_module, _inputs, output):
            store["block"] = output
        handles.append(blocks[k].register_forward_hook(capture_block))
    norm = getattr(getattr(encoder, "frontend", None), "norm", None)
    if norm is None:
        raise ValueError("C16 requires encoder.frontend.norm")

    def capture_norm(_module, _inputs, output):
        store["norm"] = output

    handles.append(norm.register_forward_hook(capture_norm))
    try:
        if pool_store is not None:
            z, valid, _pool = encoder(
                x, return_frontend_pool=True, **kwargs)
            pool_store["pool"] = _pool
        else:
            z, valid = encoder(x, **kwargs)
    finally:
        for handle in handles:
            handle.remove()
    if "norm" not in store:
        raise RuntimeError("C16 frontend norm did not execute")
    if k is not None and "block" not in store:
        raise RuntimeError(f"C11 block {k} did not execute")
    return z, valid, store.get("block"), store["norm"]


def psi_losses(model, img_z, txt_z, img_ctx, txt_ctx, img_tgt, txt_tgt,
               img_valid=None, txt_valid=None):
    """PSCO 算子（§3.7.3 + §3.7）的逐有效 token 损失。

    ``star=Ψ(z, valid)``；readout/stop/consist 只在有效位置求均值，psi 输出与
    ``infer_h`` 的 M̄ 观测也只展平有效行。``first_step_disp`` 接收同一 valid。
    全 pad/空集合上的逐项损失与矩正则均为有限零；历史窗口非空时，空当前批次
    不会被误当成新的非空观测，n=0 的占位矩由调用门控屏蔽。
    """
    out = {}
    img_star = model.psi_layer(img_z, valid=img_valid)
    txt_star = model.psi_layer(txt_z, valid=txt_valid)
    out["readout_i"] = masked_mse(model.psi_layer.readout(img_star), img_z, img_valid)
    out["readout_t"] = masked_mse(model.psi_layer.readout(txt_star), txt_z, txt_valid)
    use_hist_psi = bool(getattr(model.cfg, "psi_var_ac_buffer", True))
    n_psi_i, _, C_psi_i, _, _, _ = observe_valid_rows(
        model, "image", "psi", img_star, img_valid, use_history=use_hist_psi)
    n_psi_t, _, C_psi_t, _, _, _ = observe_valid_rows(
        model, "text", "psi", txt_star, txt_valid, use_history=use_hist_psi)
    out["var_i"] = var_from_moments(n_psi_i, C_psi_i) * (n_psi_i > 0).to(C_psi_i.dtype)
    out["var_t"] = var_from_moments(n_psi_t, C_psi_t) * (n_psi_t > 0).to(C_psi_t.dtype)
    out["stop_i"] = masked_mse(img_star, img_z, img_valid)
    out["stop_t"] = masked_mse(txt_star, txt_z, txt_valid)

    h_i = model.psi_layer.infer_h(img_z, pad_mask=img_valid)
    h_t = model.psi_layer.infer_h(txt_z, pad_mask=txt_valid)
    use_hist = bool(getattr(model.cfg, "psi_h_ac_buffer", True))
    n_h_i, _, C_h_i, _, _, _ = observe_valid_rows(
        model, "image", "h", h_i, img_valid, use_history=use_hist)
    n_h_t, _, C_h_t, _, _, _ = observe_valid_rows(
        model, "text", "h", h_t, txt_valid, use_history=use_hist)
    out["h_var_i"] = var_from_moments(n_h_i, C_h_i) * (n_h_i > 0).to(C_h_i.dtype)
    out["h_var_t"] = var_from_moments(n_h_t, C_h_t) * (n_h_t > 0).to(C_h_t.dtype)
    out["h_cov_i"] = cov_from_moments(n_h_i, C_h_i) * (n_h_i > 0).to(C_h_i.dtype)
    out["h_cov_t"] = cov_from_moments(n_h_t, C_h_t) * (n_h_t > 0).to(C_h_t.dtype)

    img_ctx_star = model.psi_layer(img_ctx, valid=img_valid)
    txt_ctx_star = model.psi_layer(txt_ctx, valid=txt_valid)
    out["consist_i"] = masked_mse(img_ctx_star, img_tgt, img_valid)
    out["consist_t"] = masked_mse(txt_ctx_star, txt_tgt, txt_valid)
    disp_i = model.psi_layer.first_step_disp(img_ctx, valid=img_valid)
    disp_t = model.psi_layer.first_step_disp(txt_ctx, valid=txt_valid)
    has_i = (img_valid.any() if img_valid is not None
             else torch.ones((), device=img_z.device, dtype=torch.bool))
    has_t = (txt_valid.any() if txt_valid is not None
             else torch.ones((), device=txt_z.device, dtype=torch.bool))
    out["nontriv_i"] = F.relu(model.cfg.psi_nontriv_eps - disp_i) * has_i.to(disp_i.dtype)
    out["nontriv_t"] = F.relu(model.cfg.psi_nontriv_eps - disp_t) * has_t.to(disp_t.dtype)
    out["img_ctx_star"] = img_ctx_star
    out["txt_ctx_star"] = txt_ctx_star
    return out


def ddp_world_size():
    """当前 DDP world size；非分布式返回 1。"""
    if torch.distributed.is_available() and torch.distributed.is_initialized():
        return torch.distributed.get_world_size()
    return 1


def maybe_autocast(device):
    if device.type == "cuda":
        return torch.autocast(device_type="cuda", dtype=torch.bfloat16)
    return nullcontext()


def covariance_rank_diagnostics(n, C):
    """仅用于监控的协方差谱几何：top1 能量占比与归一化参与比。

    使用与谱势相同的总体协方差 ``Σ=C/n``。设特征值 λ_j≥0、T=Σλ_j，则
    ``top1=max λ_j/T``、``PR=T²/Σλ_j²``；返回 ``PR/d``，便于跨维度比较。
    T=0 时返回 NaN 哨兵，由 ``covariance_rank_evidence`` 判为 INVALID；
    不得把零迹时的 PR=0 当成健康。``n`` 必须一并记录：n≪d 时经验协方差
    秩至多 n−1，低 PR 可能主要来自样本不足，不能单独作为编码器坍塌证据。
    """
    d = C.size(-1)
    cov = C.detach().float() / n.detach().float().clamp_min(1.0)
    cov = 0.5 * (cov + cov.t())
    total = cov.diagonal().sum().clamp_min(0.0)
    if float(total.cpu()) <= torch.finfo(cov.dtype).tiny:
        nan = total * float("nan")
        return nan, nan
    # PR = tr(Σ)² / ||Σ||_F² 对对称 PSD 协方差等于 (Σλ)²/Σλ²，无需求全部特征值。
    frob_sq = cov.square().sum().clamp_min(torch.finfo(cov.dtype).tiny)
    pr_frac = (total.square() / frob_sq) / float(d)
    # 病态/重复特征值的位置协方差可能令 CUDA eigvalsh 不收敛（error code 1）。
    # 这是纯监控量：fp32 失败后用 fp64 + 相对迹 jitter 重试；仍失败返回 NaN
    # 哨兵，由调用方标为不可用，不得让诊断崩溃训练或改变损失。
    try:
        largest = torch.linalg.eigvalsh(cov)[-1].clamp_min(0.0)
    except torch._C._LinAlgError:
        try:
            cov64 = cov.double()
            scale = float(cov64.diagonal().mean().clamp_min(0.0))
            jitter = scale * 1e-10 if scale > 0.0 else 1e-12
            cov64 = cov64 + jitter * torch.eye(
                d, dtype=cov64.dtype, device=cov64.device)
            largest = torch.linalg.eigvalsh(cov64)[-1].clamp_min(0.0).float()
        except torch._C._LinAlgError:
            nan = total * float("nan")
            return nan, pr_frac
    top1 = largest / total
    return top1, pr_frac


def _fp32_gram(a, b):
    """Gram matmul with autocast disabled; preserve explicit float64 tests."""
    ctx = (torch.autocast(device_type="cuda", enabled=False)
           if a.is_cuda else nullcontext())
    with ctx:
        return a @ b


def token_within_between(tokens, valid_mask=None, eps=1e-8):
    """按样本序列分解未缩放 token 离差：C_total=C_within+C_between。

    tokens: [B,L,d]；valid_mask: [B,L]，True=有效 token（图像可省略）。
    返回 dict，其中 n=有效 token 数、g=非空序列数、Cw、Cb、counts、means。
    全 pad 空序列被剔除；B=1 时 Cb=0，但 Cw 仍可非零。
    """
    if tokens.ndim != 3:
        raise ValueError(f"tokens 必须为 [B,L,d]，得到 {tuple(tokens.shape)}")
    b, length, d = tokens.shape
    if valid_mask is None:
        valid_mask = torch.ones(b, length, dtype=torch.bool, device=tokens.device)
    valid_mask = valid_mask.to(device=tokens.device, dtype=torch.bool)
    counts = valid_mask.sum(dim=1)
    nonempty = counts > 0
    if not bool(nonempty.all()):
        tokens = tokens[nonempty]
        valid_mask = valid_mask[nonempty]
        counts = counts[nonempty]
    if tokens.size(0) == 0:
        zero = tokens.sum() * 0.0
        return {"n": 0, "g": 0, "Cw": tokens.new_zeros(d, d),
                "Cb": tokens.new_zeros(d, d), "counts": counts,
                "means": tokens.new_zeros(0, d), "global_mean": tokens.new_zeros(d)}
    # 与 M̄ aggregate 一致：bf16/fp16 token 先转 fp32，避免逐序列均值与 Gram
    # 在低精度下产生不可忽略的 C≠W+B 误差；float64 数值测试保留精度。
    xf = tokens if tokens.dtype == torch.float64 else tokens.float()
    # C119: training runs inside CUDA bf16 autocast, which would otherwise
    # execute these fp32 Gram matmuls in bf16 and return bf16 Cw/Cb.
    with moment_autocast_disabled(tokens.device):
        mask = valid_mask.unsqueeze(-1).to(xf.dtype)
        counts_f = counts.to(xf.dtype)
        means = (xf * mask).sum(dim=1) / counts_f.clamp_min(1.0).unsqueeze(-1)
        centered = (xf - means.unsqueeze(1)) * mask
        Cw = _fp32_gram(centered.reshape(-1, d).t(),
                        centered.reshape(-1, d))
        n_total = counts.sum()
        global_mean = ((means * counts_f.unsqueeze(-1)).sum(dim=0)
                       / counts_f.sum().clamp_min(1.0))
        delta = means - global_mean
        weighted_delta = delta * counts_f.unsqueeze(-1)
        Cb = _fp32_gram(weighted_delta.t(), delta)
    return {"n": int(n_total.detach().cpu()), "g": int(tokens.size(0)),
            "Cw": Cw, "Cb": Cb, "counts": counts,
            "means": means, "global_mean": global_mean}


def position_centered_diagnostics(tokens, valid, state=None, differentiable=False):
    """按内容序号 q 跨样本累积的位置内离差（rank-local、step window）。

    对每个 q 维护 n_q、均值 μ_q 和未缩放 Gram W_q。新块先与历史 detach 状态
    做 Chan 合并，再计算聚合 ``W=Σ_q W_q``。返回总有效 token 数 N、至少两个
    观测的位置数 L2、非空位置数 Q、残差自由度 ν=N-Q、W 以及总离差迹。

    默认 ``differentiable=False``，仅供只读诊断；实验损失显式传 True 时，
    历史仍 detach，当前块 W_B 与均值差项保留梯度。状态始终保存 detach 摘要，
    不是 M̄ checkpoint 状态，不做 DDP 归并；调用方每步重置 state。
    严格 B=1,g=1 时所有 n_q≤1、W=0、ν=0，必须标为证据不足而非健康。
    """
    if tokens.ndim != 3:
        raise ValueError(f"tokens 必须为 [B,L,d]，得到 {tuple(tokens.shape)}")
    b, length, d = tokens.shape
    if valid is None:
        valid = torch.ones(b, length, dtype=torch.bool, device=tokens.device)
    valid = valid.to(device=tokens.device, dtype=torch.bool)
    q = content_position_ids(valid)
    if tokens.dtype == torch.float64:
        xf = tokens if differentiable else tokens.detach()
    else:
        xf = tokens.float() if differentiable else tokens.detach().float()
    if state is None:
        state = {}
    n_old = state.get("n")
    mu_old = state.get("mu")
    W_old = state.get("W")
    if n_old is None:
        n_old = torch.zeros(length, device=tokens.device, dtype=torch.float32)
        mu_old = torch.zeros(length, d, device=tokens.device, dtype=xf.dtype)
        W_old = torch.zeros(d, d, device=tokens.device, dtype=xf.dtype)
        sum_sq_old = xf.new_zeros(())
    else:
        # 历史 microbatch 是常量；即使上一次调用来自可微损失也不保留计算图。
        n_old = n_old.detach()
        mu_old = mu_old.detach()
        W_old = W_old.detach()
        sum_sq_old = state["sum_sq"].detach()

    # 先在当前 microbatch 内按 q 精确聚合；q 是内容序号，不是物理下标。
    n_new = torch.zeros(length, device=tokens.device, dtype=torch.float32)
    n_new.scatter_add_(0, q.reshape(-1), valid.reshape(-1).to(torch.float32))
    with moment_autocast_disabled(xf.device):
        mask_f = valid.unsqueeze(-1).to(xf.dtype)
        sums = torch.zeros(length, d, device=tokens.device, dtype=xf.dtype)
        sums.index_add_(0, q.reshape(-1), (xf * mask_f).reshape(-1, d))
        mu_new = sums / n_new.clamp_min(1.0).unsqueeze(-1)
        centered = (xf - mu_new[q]) * mask_f
        rows = centered.reshape(-1, d)
        W_new = moment_matmul(rows.t(), rows)

        # 不同 microbatch 的物理长度可能不同；缺失的内容槽按零计数补齐。
        common_len = max(int(n_old.numel()), length)
        if n_old.numel() < common_len:
            pad = common_len - n_old.numel()
            n_old = F.pad(n_old, (0, pad))
            mu_old = F.pad(mu_old, (0, 0, 0, pad))
        if n_new.numel() < common_len:
            pad = common_len - n_new.numel()
            n_new = F.pad(n_new, (0, pad))
            mu_new = F.pad(mu_new, (0, 0, 0, pad))

        n_total = n_old + n_new
        denom = n_total.clamp_min(1.0)
        mu_total = (n_old.unsqueeze(-1) * mu_old
                    + n_new.unsqueeze(-1) * mu_new) / denom.unsqueeze(-1)
        delta = mu_old - mu_new
        cross = torch.einsum(
            "q,qi,qj->ij", n_old * n_new / denom, delta, delta)
        W_total = W_old + W_new + cross
        sum_sq_total = sum_sq_old + (xf * mask_f).square().sum()
    # 状态不持有跨 microbatch 的 autograd 图；当前调用的 W_total 仍可微。
    state.update(n=n_total.detach(), mu=mu_total.detach(),
                 W=W_total.detach(), sum_sq=sum_sq_total.detach())
    # 同一 rank-local 样本集的总离差迹：tr(C_total)=Σ‖z‖²−N‖μ_global‖²。
    # 不能直接用可能已跨 rank 合并的 M̄ C 作分母。
    n_value = n_total.sum()
    mu_global = (n_total.unsqueeze(-1) * mu_total).sum(dim=0) / n_value.clamp_min(1.0)
    total_trace = sum_sq_total - n_value * mu_global.square().sum()

    active = n_total >= 2
    n_positions = int(active.sum().item())
    q_nonempty = int((n_total > 0).sum().item())
    nu = int((n_total - 1.0).clamp_min(0.0).sum().item())
    d = int(W_total.size(0))
    r_pooled = min(d, nu)
    r_q = min(d, int(torch.clamp(
        n_total - 1.0, min=0.0, max=float(d)).sum().item()))
    n = float(n_value.item())
    return {
        "n": n,
        "q": q_nonempty,
        "nu": nu,
        "l2": n_positions,
        "r": r_q,
        "r_pooled": r_pooled,
        "W": W_total,
        "n_tensor": n_value.detach(),
        "nu_tensor": n_value.new_tensor(float(nu)),
        "total_trace": total_trace,
        "state": state,
        "active_n": n_total[active],
        "mu": mu_total[active],
    }






def native_pool_cosine_from_pooled(pool_i, pool_t, teacher_i, teacher_t,
                                   projector_i, projector_t, valid, eps=1e-12):
    """C42 的读出解耦版（§2.2.28 item 6-7）：`pool_i/pool_t` 是已计算的 `[B,d]`
    样本读出（`sample_pooled` 的 masked mean 或 attention 池化），`valid` 是
    `[B]` 配对有效位。这样同一个读出既服务对比也能接稠密教师方向，attention
    query 才可能从逐样本教师目标获得非零梯度。
    """
    if projector_i is None or projector_t is None:
        zero = pool_i.sum() * 0.0 + pool_t.sum() * 0.0
        return zero, {"valid": False, "image_cos": None, "text_cos": None}
    pred_i = projector_i(pool_i.float())
    pred_t = projector_t(pool_t.float())
    teacher_i = teacher_i.detach().float()
    teacher_t = teacher_t.detach().float()
    cos_i = F.cosine_similarity(pred_i, teacher_i, dim=-1, eps=eps)
    cos_t = F.cosine_similarity(pred_t, teacher_t, dim=-1, eps=eps)
    valid = valid.to(device=pool_i.device, dtype=torch.bool)
    if bool(valid.any()):
        loss_i = (1.0 - cos_i[valid]).mean()
        loss_t = (1.0 - cos_t[valid]).mean()
        loss = 0.5 * (loss_i + loss_t)
        info = {
            "valid": True,
            "image_cos": float(cos_i[valid].mean().detach()),
            "text_cos": float(cos_t[valid].mean().detach()),
        }
    else:
        loss = (pred_i.sum() + pred_t.sum()) * 0.0
        info = {"valid": False, "image_cos": None, "text_cos": None}
    return loss, info


def native_pool_cosine_loss(z_i, valid_i, z_t, valid_t, teacher_i, teacher_t,
                            projector_i, projector_t, eps=1e-12):
    """C42：逐样本、逐模态的原生 pooler 方向保持（DEV §2.2.16-c42）。

    学生输入为共同 Z 的有效 token masked mean；教师已 stop-gradient。B=1 有定义，
    不使用 batch other、协方差或跨样本统计。返回未乘权重的图像/文本均值之和的一半。
    """
    if projector_i is None or projector_t is None:
        zero = z_i.sum() * 0.0
        return zero, {"valid": False, "image_cos": None, "text_cos": None}
    pool_i = masked_token_mean(z_i, valid_i)
    pool_t = masked_token_mean(z_t, valid_t)
    return native_pool_cosine_from_pooled(
        pool_i, pool_t, teacher_i, teacher_t, projector_i, projector_t,
        valid_i.any(dim=1) & valid_t.any(dim=1), eps=eps)


def native_token_cosine_loss(z_i, valid_i, z_t, valid_t, teacher_i, teacher_t,
                            projector_i, projector_t, eps=1e-12):
    """C46：逐有效 token 的同模态原生 hidden 方向保持。

    每模态先对有效行求均值，再固定做 0.5(L_I+L_T)；空模态返回连接投影的零，
    但不重新归一化总项。教师必须已 detach，位置对应仅为同序列索引。
    """
    terms = []
    infos = {}
    for mod, z, valid, teacher, projector in (
            ("image", z_i, valid_i, teacher_i, projector_i),
            ("text", z_t, valid_t, teacher_t, projector_t)):
        rows = valid.to(dtype=torch.bool)
        if bool(rows.any()):
            pred = projector(z.float())
            target = teacher.detach().float()
            if pred.shape[:2] != target.shape[:2] or pred.shape[:2] != rows.shape:
                raise ValueError("native token teacher/student 序列形状不一致")
            cos = F.cosine_similarity(pred, target, dim=-1, eps=eps)
            selected = cos[rows]
            term = (1.0 - selected).mean()
            infos[mod] = {"valid": True, "cos": float(selected.mean().detach()),
                          "rows": int(rows.sum())}
        else:
            term = projector.weight.sum() * 0.0
            infos[mod] = {"valid": False, "cos": None, "rows": 0}
        terms.append(term)
    loss = 0.5 * (terms[0] + terms[1])
    return loss, infos






def native_pool_residual_term(projected, teacher, proj_mean, teacher_mean,
                              initialized, eps=1e-12):
    """C43：给定上一 step detach 均值的单模态残差余弦。

    只使用历史 reference，不使用当前 batch 均值；未初始化时精确旁路。
    返回 (loss, info)，info 的 cos 为 detach float 或 None。
    """
    zero = projected.sum() * 0.0
    if not bool(initialized.detach().item()):
        return zero, {"valid": False, "cos": None, "raw": zero.detach()}
    rp = projected - proj_mean.detach()
    rt = teacher.detach() - teacher_mean.detach()
    cos = F.cosine_similarity(rp, rt, dim=-1, eps=eps)
    loss = (1.0 - cos).mean()
    return loss, {"valid": True, "cos": float(cos.mean().detach()),
                  "raw": loss.detach()}






























def covariance_rank_evidence(n, C, rank_cap=None, *, exact_count=True):
    """有效谱几何 + 可估计秩；零迹/非有限输入为 INVALID。

    ``rank_cap`` 只覆盖诊断报告中的有限样本秩上界。例如精确 window 的 W
    应传 ``N-G``，不能用全局 ``N-1``。它不改变 PR/top1/rank99 的数值或损失。
    ``exact_count=False`` 用于 EMA 的分数加权计数：不把 N/G 截断成整数样本数，
    也不套用 n>=2 的独立样本门槛；所得 PR/rank99 仅描述历史混合矩阵。
    """
    from evaluation.evidence import Evidence

    n_value = float(n.detach().cpu())
    n_int = int(n_value) if exact_count else None
    if rank_cap is not None:
        default_cap = int(rank_cap)
    elif exact_count:
        default_cap = max(int(n_value) - 1, 0)
    else:
        default_cap = int(C.size(0))
    r = min(max(default_cap, 0), int(C.size(0)))
    if exact_count and n_int < 2:
        return {"top1": Evidence.unavailable("INSUFFICIENT_N", n=n_int),
                "pr_over_d": Evidence.unavailable("INSUFFICIENT_N", n=n_int),
                "rank99": None, "r": r}
    if not torch.isfinite(C).all():
        bad = Evidence.invalid("NON_FINITE_COVARIANCE", n=n_int)
        return {"top1": bad, "pr_over_d": bad, "rank99": None, "r": r}
    cov = C.detach().float() / n.detach().float().clamp_min(1.0)
    cov = 0.5 * (cov + cov.t())
    try:
        eigenvalues = torch.linalg.eigvalsh(cov).flip(0)
    except torch._C._LinAlgError:
        # 与本文件 1978 行同一处置：本函数只产 full_diagnostics 下的监控量，
        # 不进入损失/权重/梯度；fp32 不收敛时 fp64 + 相对迹 jitter 重试。
        try:
            cov64 = cov.double()
            scale = float(cov64.diagonal().mean().clamp_min(0.0))
            jitter = scale * 1e-10 if scale > 0.0 else 1e-12
            cov64 = cov64 + jitter * torch.eye(
                cov.shape[0], dtype=cov64.dtype, device=cov64.device)
            eigenvalues = torch.linalg.eigvalsh(cov64).float().flip(0)
        except torch._C._LinAlgError:
            bad = Evidence.invalid("EIGH_NONCONVERGENCE", n=n_int)
            return {"top1": bad, "pr_over_d": bad, "rank99": None, "r": r}
    total = cov.diagonal().sum().clamp_min(0.0)
    frob_sq = cov.square().sum().clamp_min(torch.finfo(cov.dtype).tiny)
    tiny = torch.finfo(cov.dtype).tiny
    valid_spectrum = (bool(torch.isfinite(eigenvalues).all())
                      and float(total.cpu()) > tiny
                      and float(frob_sq.cpu()) > tiny)
    if not valid_spectrum:
        bad = Evidence.invalid("ZERO_TRACE_OR_INVALID_SPECTRUM", n=n_int)
        return {"top1": bad, "pr_over_d": bad, "rank99": None, "r": r}
    top1 = eigenvalues[0].clamp_min(0.0) / total
    # 与 covariance_rank_diagnostics 完全一致：PR 用矩阵 Frobenius 平方，
    # 不对特征值先 clamp；rank99 才使用非负谱能量。
    pr = total.square() / frob_sq / float(C.size(0))
    if not (math.isfinite(float(top1)) and math.isfinite(float(pr))):
        bad = Evidence.invalid("ZERO_TRACE_OR_INVALID_SPECTRUM", n=n_int)
        return {"top1": bad, "pr_over_d": bad, "rank99": None, "r": r}
    rank99 = int((eigenvalues.cumsum(0) < 0.99 * total).sum().item() + 1)
    return {"top1": Evidence.valid(top1, n=n_int),
            "pr_over_d": Evidence.valid(pr, n=n_int),
            "rank99": min(rank99, int(C.size(0))), "r": r}


def co_train_guard_enabled(cfg):
    """C609/C611 encoder 共训反塌缩守卫的生效条件（带条件默认）。

    ``encoder_co_train_guard``:
      * ``off``  -> 永关闭；
      * ``on``   -> 强制启用；
      * ``auto`` -> 仅 CE/源训练共训 encoder（jepa_weight<=0 且 recon_weight<=0）时启用。
    默认 ``auto`` 不会改变当前 JEPA+recon 主训练的损失与日志。
    """
    mode = str(getattr(cfg, "encoder_co_train_guard", "auto") or "auto").strip().lower()
    if mode not in ("auto", "on", "off"):
        raise ValueError("encoder_co_train_guard 只支持 auto|on|off")
    if mode == "off":
        return False
    if mode == "on":
        return True
    jepa_w = float(getattr(cfg, "jepa_weight", 0.0) or 0.0)
    recon_w = float(getattr(cfg, "recon_weight", 0.0) or 0.0)
    return jepa_w <= 0.0 and recon_w <= 0.0


def _co_train_image_stats(img_tokens, valid_i):
    """返回逐图 ``n, mean, scatter``；空图被剔除，scatter 保留当前块梯度。

    ``scatter = Σ_t (z_t-μ)(z_t-μ)ᵀ`` 使用 fp32 且关闭 autocast；均值与中心化
    都由同一有效 mask 计算。非有限 token 不在此静默置零，由调用方按后端决定
    精确旁路，避免把 NaN 当成健康协方差。
    """
    xf = img_tokens.float()
    valid = valid_i.to(device=xf.device, dtype=torch.bool)
    counts = valid.sum(dim=1)
    keep = counts > 0
    if not bool(keep.all()):
        xf = xf[keep]
        valid = valid[keep]
        counts = counts[keep]
    if xf.size(0) == 0:
        d = int(xf.size(-1))
        empty = xf.new_zeros((0, d, d))
        return (xf.new_zeros((0,)), xf.new_zeros((0, d)), empty)
    mask = valid.unsqueeze(-1).to(xf.dtype)
    counts_f = counts.to(xf.dtype)
    means = (xf * mask).sum(dim=1) / counts_f.clamp_min(1.0).unsqueeze(-1)
    centered = (xf - means.unsqueeze(1)) * mask
    with moment_autocast_disabled(xf.device):
        scatter = torch.einsum("bld,ble->bde", centered, centered)
    return counts, means, scatter


def _co_train_pr_from_cov(cov, n_value, r_cap, eps):
    """统一 PR 铰链入口；``cov`` 是已归一化协方差，内部传 ``n*cov``。

    ``minimum_pr_spectral_from_moments`` 会再除以 n，因此这里必须先乘回 n，
    既保持与旧 raw-Gram 路径相同的 trace/eps 口径，也避免多除一次 n。
    """
    d = int(cov.size(-1))
    n_float = float(n_value)
    n = cov.new_tensor(n_float)
    gram = cov * n.clamp_min(1.0)
    loss, info = minimum_pr_spectral_from_moments(n, gram, r_cap=int(r_cap), eps=float(eps))
    info = dict(info)
    info["n"] = int(n_value)
    info["d"] = d
    return loss, info


def _co_train_sufficient_terms(model, img_tokens, valid_i, cfg, k_win, r_win,
                               k_mean, r_mean, zero):
    """C630 A：每图 detach 充分统计量的图像等权 FIFO。

    窗口协方差为 ``(1/G)Σ S_g/n_g + (1/G)Σ(μ_g-μ̄)(μ_g-μ̄)ᵀ``；均值协方差为
    ``Σ(μ_g-μ̄)(μ_g-μ̄)ᵀ``。等长时前者与旧 token Gram 只差正标量，PR/梯度同零集；
    变长时不再让长序列主导 between。窗口 n 仍按 token 总数，以保持旧 r 口径。
    """
    counts, means, scatter = _co_train_image_stats(img_tokens, valid_i)
    zero = torch.nan_to_num(means, nan=0.0, posinf=0.0, neginf=0.0).sum() * 0.0
    if means.size(0) and not bool(torch.isfinite(means).all() and torch.isfinite(scatter).all()):
        win_info = {"valid": False, "pr": None, "r": 0, "n": 0,
                    "g": int(means.size(0)), "reason": "INVALID_NONFINITE"}
        return zero, win_info, zero, dict(win_info)
    hist = getattr(model, "_co_train_sufficient_history", None)
    if hist is None:
        hist = deque(maxlen=k_win - 1)
        model._co_train_sufficient_history = hist
    mean_hist = getattr(model, "_co_train_sufficient_mean_history", None)
    if mean_hist is None:
        mean_hist = deque(maxlen=k_mean - 1)
        model._co_train_sufficient_mean_history = mean_hist
    rows = list(hist)
    mean_blocks = list(mean_hist)
    n_total = sum(int(c.sum()) for c, _m, _s in rows) + int(counts.sum().detach())
    g_win = sum(int(m.size(0)) for _c, m, _s in rows) + int(means.size(0))
    g_mean = sum(int(m.size(0)) for m in mean_blocks) + int(means.size(0))
    win_info = {"valid": False, "pr": None, "r": 0, "n": n_total, "g": g_win}
    mean_info = {"valid": False, "pr": None, "r": 0, "g": g_mean}
    # 历史在入 deque 前已 detach；当前块保留 mean/scatter 的梯度。deque 的容量
    # 单位与旧实现一致，都是 microbatch 块（B>1 时每块含多张图），不是图像数。
    all_rows = rows + [(counts, means, scatter)]
    all_mean_rows = mean_blocks + [means]
    if g_win > 0:
        with moment_autocast_disabled(means.device):
            within = means.new_zeros((means.size(-1), means.size(-1)))
            for c, _m, s in all_rows:
                c_f = c.to(device=s.device, dtype=torch.float32).clamp_min(1.0)
                within = within + (s / c_f.view(-1, 1, 1)).sum(dim=0)
            within = within / float(g_win)
            cat_means = torch.cat(all_mean_rows, dim=0)
            centered_mean = cat_means - cat_means.mean(dim=0, keepdim=True)
            mean_gram = _fp32_gram(centered_mean.t(), centered_mean)
            mean_cov = mean_gram / float(g_mean)
            # 若两个 K 不同，窗口 between 使用 window 自己的块集合。
            win_means = torch.cat([m for _c, m, _s in all_rows], dim=0)
            win_centered = win_means - win_means.mean(dim=0, keepdim=True)
            win_mean_cov = _fp32_gram(win_centered.t(), win_centered) / float(g_win)
            win_cov = within + win_mean_cov
        win_loss, win_info = _co_train_pr_from_cov(
            win_cov, n_total, r_win, getattr(cfg, "pooled_mean_pr_eps", 1e-12))
        win_info["g"] = g_win
        win_info["n_images"] = g_win
        mean_loss, mean_info = _co_train_pr_from_cov(
            mean_cov, g_mean, r_mean, getattr(cfg, "pooled_mean_pr_eps", 1e-12))
        mean_info["g"] = g_mean
    else:
        win_loss = mean_loss = zero
    hist.append((counts.detach(), means.detach(), scatter.detach()))
    mean_hist.append(means.detach())
    return win_loss, win_info, mean_loss, mean_info


def _co_train_ema_update(state, key, current_mean, current_second, rows, beta, d, device):
    """未归一化 fp64 EMA；返回归一化协方差、n_eff 与新 state。"""
    rho = 1.0 - beta
    old = state.get(key)
    if old is None:
        m = torch.zeros(d, device=device, dtype=torch.float64)
        second = torch.zeros(d, d, device=device, dtype=torch.float64)
        q_rows = 0.0
        updates = 0
    else:
        m = old["m"]
        second = old["second"]
        q_rows = float(old.get("q_rows", 0.0))
        updates = int(old["updates"])
    t = updates + 1
    rows_f = max(float(rows), 1.0)
    m_new = rho * m + beta * current_mean.double()
    second_new = rho * second + beta * current_second.double()
    w_sum = 1.0 - rho ** t
    # 每个 block 有 rows 个等权行，每行权重 beta/rows；平方权重和逐块递归，
    # 因此 B 或有效 token 数跨 step 改变时仍给出准确的 Kish n_eff=W²/Q。
    q_rows = rho * rho * q_rows + beta * beta / rows_f
    n_eff = (w_sum * w_sum) / max(q_rows, 1e-300)
    m_hat = m_new / w_sum
    second_hat = second_new / w_sum
    cov = second_hat - torch.outer(m_hat, m_hat)
    cov = 0.5 * (cov + cov.t())
    new_state = {"m": m_new.detach(), "second": second_new.detach(),
                 "q_rows": q_rows, "updates": t}
    return cov.float(), n_eff, new_state, {"w_sum": w_sum, "q_sum": q_rows, "updates": t}


def _co_train_ema_terms(model, img_tokens, valid_i, cfg, k_win, r_win,
                        k_mean, r_mean, zero):
    """C630 B：token 总协方差与图像均值协方差的双 EMA，n_eff 分别定秩。"""
    beta = float(getattr(cfg, "co_train_pr_ema_beta", 0.0) or 0.0)
    if beta <= 0.0:
        beta = 2.0 / (float(k_mean) + 1.0)
    if not (0.0 < beta <= 1.0):
        raise ValueError("co_train_pr_ema_beta 必须位于 (0,1] 或为 0 自动推导")
    counts, means, scatter = _co_train_image_stats(img_tokens, valid_i)
    state = getattr(model, "_co_train_ema_state", None)
    if state is None:
        state = {}
        model._co_train_ema_state = state
    d = int(img_tokens.size(-1))
    eps = float(getattr(cfg, "pooled_mean_pr_eps", 1e-12))
    n_tokens = int(counts.sum().detach())
    g_images = int(means.size(0))
    zero = torch.nan_to_num(means, nan=0.0, posinf=0.0, neginf=0.0).sum() * 0.0
    win_info = {"valid": False, "pr": None, "r": 0, "n": n_tokens, "g": g_images}
    mean_info = {"valid": False, "pr": None, "r": 0, "g": g_images}
    if g_images == 0 or not bool(torch.isfinite(means).all() and torch.isfinite(scatter).all()):
        win_info["reason"] = "INVALID_NONFINITE" if g_images else "INVALID_EMPTY_CURRENT"
        mean_info["reason"] = win_info["reason"]
        return zero, win_info, zero, mean_info
    with moment_autocast_disabled(img_tokens.device):
        counts_f = counts.to(dtype=torch.float32)
        token_mean = ((means * counts_f.unsqueeze(-1)).sum(dim=0)
                      / counts_f.sum().clamp_min(1.0))
        second = (scatter.sum(dim=0)
                  + torch.einsum("b,bd,be->de", counts_f, means, means)) / max(n_tokens, 1)
        token_second = second
        mean_second = torch.einsum("bd,be->de", means, means) / float(g_images)
        mean_mean = means.mean(dim=0)
    win_cov, n_win_eff, win_state, win_extra = _co_train_ema_update(
        state, "window", token_mean, token_second, n_tokens, beta, d, img_tokens.device)
    mean_cov, n_mean_eff, mean_state, mean_extra = _co_train_ema_update(
        state, "mean", mean_mean, mean_second, g_images, beta, d, img_tokens.device)
    if not (bool(torch.isfinite(win_cov).all()) and bool(torch.isfinite(mean_cov).all())):
        win_info.update({"n_eff": n_win_eff, "reason": "INVALID_NONFINITE"})
        mean_info.update({"n_eff": n_mean_eff, "reason": "INVALID_NONFINITE"})
        return zero, win_info, zero, mean_info
    # 只有本块协方差有效才提交 EMA，避免一次 NaN 永久污染后续历史。
    state["window"] = win_state
    state["mean"] = mean_state
    win_loss, win_info = _co_train_pr_from_cov(win_cov, n_win_eff, r_win, eps)
    win_info.update({"g": g_images, "n_tokens_current": n_tokens,
                     "n_eff": n_win_eff, "ema_beta": beta,
                     "ema_updates": win_extra["updates"],
                     "w_sum": win_extra["w_sum"], "q_sum": win_extra["q_sum"]})
    mean_loss, mean_info = _co_train_pr_from_cov(mean_cov, n_mean_eff, r_mean, eps)
    mean_info.update({"g": g_images, "n_eff": n_mean_eff,
                      "ema_beta": beta, "ema_updates": mean_extra["updates"],
                      "w_sum": mean_extra["w_sum"], "q_sum": mean_extra["q_sum"]})
    return win_loss, win_info, mean_loss, mean_info


def co_train_guard_terms(model, img_tokens, valid_i, cfg, device):
    """C609/C611：图像 token 窗口总协方差 PR 铰链 + 图像序列均值 PR 铰链。

    历史行/统计始终 detach，仅当前 microbatch 带梯度；状态挂在 model 的普通属性
    （不进入 state_dict），只在 ``model.training`` 时推进。后端由
    ``co_train_pr_backend`` 选择：fifo（默认旧路径）/sufficient/ema。
    返回 ``(window_loss, window_info, mean_loss, mean_info, active)``。
    """
    zero = img_tokens.sum() * 0.0
    win_info = {"valid": False, "pr": None, "r": 0, "n": 0, "g": 0}
    mean_info = {"valid": False, "pr": None, "r": 0, "g": 0}
    if not bool(getattr(model, "training", False)) or not co_train_guard_enabled(cfg):
        return zero, win_info, zero, mean_info, False
    k_win = max(2, int(getattr(cfg, "co_train_window_pr_samples", 32) or 32))
    r_win = int(getattr(cfg, "co_train_window_pr_r", 32) or 32)
    k_mean = max(2, int(getattr(cfg, "co_train_mean_pr_samples", 32) or 32))
    r_mean = int(getattr(cfg, "co_train_mean_pr_r", 16) or 16)
    backend = str(getattr(cfg, "co_train_pr_backend", "fifo") or "fifo").lower()
    if backend == "sufficient":
        wl, wi, ml, mi = _co_train_sufficient_terms(
            model, img_tokens, valid_i, cfg, k_win, r_win, k_mean, r_mean, zero)
        return wl, wi, ml, mi, True
    if backend == "ema":
        wl, wi, ml, mi = _co_train_ema_terms(
            model, img_tokens, valid_i, cfg, k_win, r_win, k_mean, r_mean, zero)
        return wl, wi, ml, mi, True
    if backend != "fifo":
        raise ValueError(f"未知 co_train_pr_backend={backend}")
    # (a) 最近 K=32 个图像的 token 行 FIFO 窗口总协方差 PR 铰链：
    #     C_total = C_within + C_between（token_within_between 的未缩放 Gram）。
    from training.optin.losses import pooled_mean_pr_term
    hist = getattr(model, "_co_train_window_history", None)
    if hist is None:
        hist = deque(maxlen=k_win - 1)
        model._co_train_window_history = hist
    cur = img_tokens.float()
    cur_val = valid_i.to(dtype=torch.bool)
    seq_parts = [h[0] for h in hist] + [cur]
    val_parts = [h[1] for h in hist] + [cur_val]
    max_l = max(int(x.size(1)) for x in seq_parts)
    if any(int(x.size(1)) != max_l for x in seq_parts):
        xs, vs = [], []
        for x, v in zip(seq_parts, val_parts):
            pad = max_l - int(x.size(1))
            if pad > 0:
                x = F.pad(x, (0, 0, 0, pad))
                v = F.pad(v, (0, pad), value=False)
            xs.append(x)
            vs.append(v)
        seq_parts, val_parts = xs, vs
    seq = torch.cat(seq_parts, dim=0)
    val = torch.cat(val_parts, dim=0)
    decomp = token_within_between(seq, val)
    n_win = torch.tensor(float(decomp["n"]), device=seq.device, dtype=seq.dtype)
    win_loss, win_info = minimum_pr_spectral_from_moments(
        n_win, decomp["Cw"] + decomp["Cb"], r_cap=r_win)
    win_info = dict(win_info)
    win_info["n"] = int(decomp["n"])
    win_info["g"] = int(decomp["g"])
    hist.append((cur.detach(), cur_val.detach()))
    # (b) 最近 K=32 个图像序列均值的 FIFO PR 铰链（等长下 between Gram=N×均值 Gram，
    #     r_cap=16 直接约束 between 分量塌缩）。
    mhist = getattr(model, "_co_train_mean_history", None)
    if mhist is None:
        mhist = deque(maxlen=k_mean - 1)
        model._co_train_mean_history = mhist
    w = valid_i.unsqueeze(-1).to(dtype=torch.float32)
    cur_mean = (img_tokens.float() * w).sum(dim=1) / w.sum(dim=1).clamp_min(1.0)
    mean_loss, mean_info = pooled_mean_pr_term(
        list(mhist), cur_mean,
        eps=float(getattr(cfg, "pooled_mean_pr_eps", 1e-12)), r_cap=r_mean)
    mhist.append(cur_mean.detach())
    return win_loss, win_info, mean_loss, mean_info, True








def forward_losses(model, img, txt, pad_id, mask_id, step=None, total_steps=None,
                   diagnostics=True, return_contrib=False,
                   return_weighted=False, global_micro_step=None, region_meta=None,
                   image_keys=None,
                   good_view_img=None, good_view_txt=None,
                   source_gate=False, _predictor_capture=None,
                   micro_index=None, grad_accum=None,
                   text_alignment_mask=None, text_condition_mask=None,
                   style_meta_pairs=None):
    """跑通「编码 → 对齐/推理 → 解码」；默认返回 (总损失, 原始分项, 诊断统计)。

    ``return_contrib=True`` 时第四项返回与总损失逐项对应的**实际加权贡献**，包括
    模态缩放、课程门控（placeholder 当前恒 1）、warmup、Adapt-M5、DDP world size 和
    损失权重。第四项只记录 detach 标量，不参与反向；训练循环据此跨 microbatch 求均值
    并与总损失对账。

    诊断统计不参与反传：潜空间 std、跨模态余弦、文本有效 token/pad 比例与塌缩诊断。
    重诊断项只在 ``diagnostics=True`` 时计算；样本数不足的跨样本指标直接缺席而非写 0。

    step/total_steps 供交叉掩码递进 ρ_mask(t) 与课程门控使用；None 时取中值。
    """
    cfg = model.cfg
    if return_weighted and not return_contrib:
        raise ValueError("return_weighted=True 要求 return_contrib=True")
    if (getattr(cfg, "cross_text_dense_ce", False)
            and not getattr(cfg, "cross_text_all_mask_query", False)):
        raise ValueError("cross_text_dense_ce=True 要求 cross_text_all_mask_query=True")
    batch = img.size(0)
    device = img.device
    # 训练只需在日志/健康检查步计算昂贵的纯观测项；损失、M̄ 状态和课程门控
    # 不受该开关影响。外部评估与健康检查默认 diagnostics=True。
    full_diagnostics = bool(diagnostics)
    _front_anchor_w = float(getattr(cfg, "token_frontend_center_anchor_weight", 0.0) or 0.0)
    _need_front_capture = _front_anchor_w > 0.0

    # —— Adapt-M5 自适应模态门控（math.md §2.2.14.11）：从上一步 M̄ 的双时间常数诊断算 λ_m ——
    # 读跨 step 持久的 ema（detach），与当前 batch 的 observe 解耦，避免自指循环；
    # 关闭时 lam_i=lam_t=1（完全旧行为）。仅缩放 A 类矩型逃逸项强度，不改梯度方向（M2）。
    lam_i, lam_t = adapt_lambdas(model, device)

    # —— 课程门控（placeholder：training/curriculum.py 当前仅 none 模式，全为 1.0）——
    gates = curriculum_gates(step, total_steps, cfg)
    image_gate = gates["image"]
    text_gate = gates["text"]

    # —— 编码（在线，干净 + 掩码）：编码器统一返回 (逐位置 Z, valid) ——
    front_online_i = front_online_t = None
    _sem_exclude_special = bool(
        getattr(cfg, "semantic_alignment_exclude_special_tokens", True))
    _sem_special_ids = tuple(
        getattr(cfg, "text_special_token_ids", ()) or ())
    _sem_valid_pre = ((txt != pad_id) if pad_id is not None
                      else torch.ones_like(txt, dtype=torch.bool))
    _semantic_pre = _sem_valid_pre
    if _sem_exclude_special and _sem_special_ids:
        _semantic_pre = semantic_text_mask(txt, _sem_valid_pre, _sem_special_ids)
    _tam = None
    _content_mask_active = text_alignment_mask is not None
    if _content_mask_active:
        # 标准 chat template 的结构/角色/图像槽位/工具控制 token 由数据构建侧
        # 显式标为 False；这里与 token-id 特殊集合取交集，确保两者都不会进入语义目标。
        _tam = (text_alignment_mask if torch.is_tensor(text_alignment_mask)
                else torch.as_tensor(text_alignment_mask))
        _tam = _tam.to(device=_semantic_pre.device, dtype=torch.bool)
        if tuple(_tam.shape) != tuple(_semantic_pre.shape):
            raise ValueError(
                "text_alignment_mask 形状必须与 valid_t 一致 "
                f"{tuple(_semantic_pre.shape)}，收到 {tuple(_tam.shape)}")
        _semantic_pre = _semantic_pre & _tam
    # DEV §2.2.325：双 caption 样本双视图分解。含分隔 token 的样本，标准损失
    # 只使用分隔符之前的主视图（单 caption 分布）；完整 A+109+B 仅 text_comp
    # rewrite 视图使用。默认 split_token_id=-1 或样本无分隔 token 时逐位不变。
    _t2t_split_id_cfg = int(getattr(cfg, "text_comp_split_token_id", -1))
    _t2t_full_txt = txt
    _t2t_full_semantic = _semantic_pre
    _t2t_full_valid = _sem_valid_pre
    _t2t_primary_active = False
    _t2t_keep = None
    if _t2t_split_id_cfg >= 0:
        _t2t_sep = _semantic_pre & (txt == _t2t_split_id_cfg)
        _t2t_has_sep = _t2t_sep.any(dim=1, keepdim=True)
        if bool(_t2t_has_sep.any()):
            _t2t_before = _t2t_sep.to(dtype=torch.long).cumsum(dim=1) == 0
            _t2t_keep = torch.where(_t2t_has_sep, _t2t_before,
                                    torch.ones_like(_t2t_before))
            _t2t_fill = int(pad_id) if pad_id is not None else 0
            txt = torch.where(_t2t_keep, txt, torch.full_like(txt, _t2t_fill))
            _semantic_pre = _t2t_full_semantic & _t2t_keep
            _sem_valid_pre = _sem_valid_pre & _t2t_keep
            _t2t_primary_active = True
    # DEV §4.1.19：条件段 mask（语义 prompt / format instruction / tool schema）。
    # 条件槽位进入 Z 并由 decoder 读取，但不进入响应 CE/语义对齐目标；
    # 与 text_alignment_mask（content 目标）必须互斥。
    _tcm = None
    if text_condition_mask is not None:
        _tcm = (text_condition_mask if torch.is_tensor(text_condition_mask)
                else torch.as_tensor(text_condition_mask))
        _tcm = _tcm.to(device=_semantic_pre.device, dtype=torch.bool)
        if tuple(_tcm.shape) != tuple(_semantic_pre.shape):
            raise ValueError(
                "text_condition_mask 形状必须与 valid_t 一致 "
                f"{tuple(_semantic_pre.shape)}，收到 {tuple(_tcm.shape)}")
        _tcm = _tcm & _sem_valid_pre
        if _t2t_keep is not None:
            _tcm = _tcm & _t2t_keep
        if _tam is not None and bool((_tcm & _tam).any()):
            raise ValueError("text_condition_mask 与 text_alignment_mask 必须互斥")
    _cond_preserve = bool(
        getattr(cfg, "cross_text_mask_preserve_condition", False)) and _tcm is not None
    _enc_sem_mask = _semantic_pre if _content_mask_active else None
    if _need_front_capture:
        _canon = bool(getattr(model, "_canon_ready", False))
        _pool_store_i = {} if _canon else None
        _pool_store_t = {} if _canon else None
        img_tokens, valid_i, _, front_online_i = encode_with_frontend_capture(
            model.image_online, img, None,
            pool_store=_pool_store_i)
        txt_tokens, valid_t, _, front_online_t = encode_with_frontend_capture(
            model.text_online, txt, None,
            pool_store=_pool_store_t, pad_id=pad_id,
            semantic_mask=_enc_sem_mask)
        if _canon:
            model._frontend_pool_image = _pool_store_i["pool"].detach()
            model._frontend_pool_text = _pool_store_t["pool"].detach()
    else:
        if bool(getattr(model, "_canon_ready", False)):
            img_tokens, valid_i, _fpool_i = model.image_online(
                img, return_frontend_pool=True)
            txt_tokens, valid_t, _fpool_t = model.text_online(
                txt, pad_id=pad_id, return_frontend_pool=True,
                semantic_mask=_enc_sem_mask)
            model._frontend_pool_image = _fpool_i.detach()
            model._frontend_pool_text = _fpool_t.detach()
        else:
            img_tokens, valid_i = model.image_online(img)
            txt_tokens, valid_t = model.text_online(
                txt, pad_id=pad_id, semantic_mask=_enc_sem_mask)
    _sem_pool_i = getattr(model.image_online, "_last_semantic_pool", None)
    _sem_pool_t = getattr(model.text_online, "_last_semantic_pool", None)
    _sem_pool_base_i = getattr(model.image_online, "_last_semantic_pool_base", None)
    _sem_pool_base_t = getattr(model.text_online, "_last_semantic_pool_base", None)
    valid_i = valid_i.to(device=device, dtype=torch.bool)
    valid_t = valid_t.to(device=device, dtype=torch.bool)
    # 通用语义内容 mask：保留 valid 序列/结构控制 token 在 Z 中，但把 BOS/EOS/pad/
    # mask/manifest 边界等结构 token 从跨模态语义对齐目标与统计中排除。
    semantic_t = _semantic_pre.to(device=valid_t.device, dtype=torch.bool) & valid_t
    # 条件保持 query 的 mask 位置：只 mask 非 condition 的有效位（默认关闭时=valid_t）。
    _all_mask_pos = ((valid_t & ~_tcm) if _cond_preserve else valid_t)
    teacher_txt = (content_teacher_ids(txt, semantic_t, pad_id)
                   if _content_mask_active else txt)

    # —— DEV §2.2.332 SMI：共享语义读出 style/meta 反事实不变性（opt-in，默认 0 旁路）——
    _smi_w = float(getattr(cfg, "style_meta_invariance_weight", 0.0) or 0.0)
    _smi_ref_w = float(getattr(cfg, "style_meta_invariance_ref_weight", 0.0) or 0.0)
    _smi_ref_beta = float(getattr(cfg, "style_meta_invariance_ref_beta", 0.0) or 0.0)
    _smi_sep_w = float(getattr(cfg, "style_meta_invariance_sep_weight", 0.0) or 0.0)
    _smi_sep_m = float(getattr(cfg, "style_meta_invariance_sep_margin", 0.0) or 0.0)
    _smi_qsize = int(getattr(cfg, "style_meta_invariance_queue_size", 0) or 0)
    _smi_tr_w = float(getattr(cfg, "style_meta_invariance_trust_weight", 0.0) or 0.0)
    _smi_gs = float(getattr(cfg, "style_meta_invariance_sap_grad_scale", 1.0))
    _smi_raw = torch.zeros((), device=device)
    _smi_info: dict[str, object] = {}
    _smi_stats: dict[str, float] = {}
    if _smi_w > 0.0:
        if style_meta_pairs is None:
            raise ValueError(
                "style_meta_invariance_weight>0 需要 style_meta_pairs"
                "（由 batch_fn.last_style_meta_pairs 提供）")
        if not isinstance(style_meta_pairs, dict):
            raise ValueError("style_meta_pairs 必须为 dict[kind -> Tensor|dict]")
        _smi_detail_present = style_meta_pairs.get("detail") is not None
        from model.optin.style_meta_invariance import (
            reference_anchor_loss as _smi_ref_anchor_loss,
            sap_trust_region_sum_sq as _smi_trust_sum_sq,
            scale_gradient as _smi_scale_grad,
            semantic_pool_capture_params as _smi_capture_sap,
            semantic_pool_readout_with_params as _smi_sap_readout,
            style_meta_invariance_loss,
        )
        _smi_q_base_raw = (_sem_pool_t if _sem_pool_t is not None
                           else sample_pooled(model, txt_tokens, semantic_t)).float()
        _smi_q_base = _smi_scale_grad(_smi_q_base_raw, _smi_gs)
        _smi_tx_online = model.text_online
        _smi_tx_sap = getattr(_smi_tx_online, "semantic_pool", None)
        _smi_need_sap_ref = bool(_smi_ref_w > 0.0 or _smi_tr_w > 0.0)
        if _smi_need_sap_ref and _smi_tx_sap is None:
            raise ValueError(
                "SMI 几何修复 ref/trust 项需要 text_online.semantic_pool（SAP），"
                "当前模型不含 semantic_pool")
        _smi_state = getattr(model, "_smi_state", None)
        if _smi_state is None:
            _smi_state = {}
            model._smi_state = _smi_state
        if _smi_need_sap_ref and "sap_params" not in _smi_state:
            # 首次 SMI 激活时冻结 SAP 快照（即 resume/base ckpt 的 SAP 读出参考）。
            _smi_state["sap_params"] = _smi_capture_sap(_smi_tx_sap)
        # 主前向捕获的 SAP 输入（base 行复用主文本时用来算冻结参考读出）。
        _smi_main_tower_feat = getattr(
            _smi_tx_online, "_last_semantic_pool_tower_feat", None)
        _smi_main_sem_mask = getattr(
            _smi_tx_online, "_last_semantic_pool_mask", None)

        def _smi_frozen_ref(_feat, _fmask):
            _params = _smi_state.get("sap_params")
            if _params is None or _feat is None:
                return None
            with torch.no_grad():
                _out = _smi_sap_readout(_feat, _fmask, _params)
            return _out.detach().float()

        def _smi_parse_spec(_tag, _spec):
            _sem_src = None
            if isinstance(_spec, dict):
                _ids = _spec.get("txt", _spec.get("ids"))
                _act_src = _spec.get("active")
                _sem_src = _spec.get("semantic_mask")
            else:
                _ids = _spec
                _act_src = None
            if _ids is None:
                return None
            if not torch.is_tensor(_ids):
                _ids = torch.as_tensor(_ids)
            _ids = _ids.to(device=device, dtype=torch.long)
            if _ids.ndim != 2 or _ids.size(0) != batch:
                raise ValueError(
                    f"style_meta_pairs[{_tag!r}].txt 必须是 [B,L] 且 B={batch}，"
                    f"收到 {tuple(_ids.shape)}")
            if _act_src is None:
                _act = torch.ones(batch, dtype=torch.bool, device=device)
            else:
                _act = torch.as_tensor(
                    _act_src, device=device).to(dtype=torch.bool).reshape(-1)
                if _act.numel() != batch:
                    raise ValueError(
                        f"style_meta_pairs[{_tag!r}].active 长度必须为 {batch}，"
                        f"收到 {_act.numel()}")
            _sem = None
            if _sem_src is not None:
                _sem = torch.as_tensor(
                    _sem_src, device=device, dtype=torch.bool)
                if _sem.ndim != 2 or _sem.size(0) != batch:
                    raise ValueError(
                        f"style_meta_pairs[{_tag!r}].semantic_mask 必须是 [B,L]")
                if _sem.size(1) != _ids.size(1):
                    raise ValueError(
                        f"style_meta_pairs[{_tag!r}].semantic_mask L 与 txt 不一致")
            return _ids, _act, _sem

        def _smi_encode_rows(_ids, _act, _sem_override, _tag, *, no_grad):
            """按 active 行编码 variant/base 语义读出；返回 (out, rows, feat_pair)。"""
            _rows = _act.nonzero(as_tuple=False).reshape(-1)
            _out = torch.zeros(
                (batch, _smi_q_base.size(-1)), device=device, dtype=torch.float32)
            if _rows.numel() == 0:
                return _out, _rows, None
            _v_txt = _ids.index_select(0, _rows)
            _v_valid = ((_v_txt != pad_id) if pad_id is not None
                        else torch.ones_like(_v_txt, dtype=torch.bool))
            _v_sem = _v_valid
            if _sem_exclude_special and _sem_special_ids:
                _v_sem = semantic_text_mask(
                    _v_txt, _v_valid, _sem_special_ids)
            _enc_mask = None
            if _sem_override is not None:
                _override_rows = _sem_override.index_select(0, _rows)
                _v_sem = _v_sem & _override_rows
                if _content_mask_active:
                    _enc_mask = _override_rows
            elif (_content_mask_active and _enc_sem_mask is not None
                  and _enc_sem_mask.size(1) == _v_txt.size(1)):
                _enc_mask = _enc_sem_mask.index_select(0, _rows)
                _v_sem = _v_sem & _enc_mask

            def _run():
                _tokens, _ = model.text_online(
                    _v_txt, pad_id=pad_id, semantic_mask=_enc_mask)
                _has_pool = getattr(
                    model.text_online, "semantic_pool", None) is not None
                _q = (getattr(model.text_online, "_last_semantic_pool", None)
                      if _has_pool else None)
                if _q is None:
                    _q = sample_pooled(model, _tokens, _v_sem)
                _feat = getattr(
                    model.text_online, "_last_semantic_pool_tower_feat", None)
                _fmask = getattr(
                    model.text_online, "_last_semantic_pool_mask", None)
                return _q.float(), _feat, _fmask

            if no_grad:
                with torch.no_grad():
                    _v_q, _v_feat, _v_fmask = _run()
                _v_q = _v_q.detach()
            else:
                _v_q, _v_feat, _v_fmask = _run()
            if _v_q.size(-1) != _smi_q_base.size(-1):
                raise ValueError(
                    "SMI 语义读出维度不一致："
                    f"{_v_q.size(-1)} vs {_smi_q_base.size(-1)}")
            _feat_pair = (_v_feat, _v_fmask) if _v_feat is not None else None
            return _out.index_copy(0, _rows, _v_q), _rows, _feat_pair

        # 可选 base 锚点：当主 batch 文本是数据增强后的 variant 时，SMI 仍须锚定
        # 原始 base caption 读出。主文本与 base 逐 token 相同的行直接复用主前向读出。
        # 几何修复的参考锚点还需要带梯度的当前 base 读出 q_θ(c0) 与冻结参考 q*(c0)。
        _smi_anchor_q = None
        _smi_ref_q = None
        _smi_ref_target_q = None
        _smi_ref_active = None
        _smi_base_rows = None
        _smi_base_parsed = _smi_parse_spec("base", style_meta_pairs.get("base"))
        if _smi_base_parsed is not None:
            _base_ids, _base_act, _base_sem = _smi_base_parsed
            _base_same = (_base_ids == txt).all(dim=1)
            _base_reuse = _base_act & _base_same
            _base_need = _base_act & ~_base_same
            _anchor = torch.zeros_like(_smi_q_base)
            _ref_cur = (torch.zeros_like(_smi_q_base)
                        if _smi_ref_w > 0.0 else None)
            _ref_tgt = (torch.zeros_like(_smi_q_base)
                        if _smi_ref_w > 0.0 else None)
            if bool(_base_reuse.any()):
                _r_rows = _base_reuse.nonzero(as_tuple=False).reshape(-1)
                _base_reuse_q = _smi_q_base_raw.index_select(0, _r_rows)
                _anchor = _anchor.index_copy(0, _r_rows, _base_reuse_q)
                if _smi_ref_w > 0.0:
                    _ref_cur = _ref_cur.index_copy(0, _r_rows, _base_reuse_q)
                    if _smi_main_tower_feat is not None:
                        _sub_feat = _smi_main_tower_feat.index_select(0, _r_rows)
                        _sub_mask = (_smi_main_sem_mask.index_select(0, _r_rows)
                                     if _smi_main_sem_mask is not None else None)
                        _rq = _smi_frozen_ref(_sub_feat, _sub_mask)
                        if _rq is not None:
                            _ref_tgt = _ref_tgt.index_copy(0, _r_rows, _rq)
            if bool(_base_need.any()):
                _need_no_grad = not (_smi_ref_w > 0.0)
                _b_full_q, _b_rows, _b_feat_pair = _smi_encode_rows(
                    _base_ids, _base_need, _base_sem, "base",
                    no_grad=_need_no_grad)
                _base_need_q = _b_full_q.index_select(0, _b_rows)
                _anchor = _anchor.index_copy(0, _b_rows, _base_need_q)
                if _smi_ref_w > 0.0:
                    _ref_cur = _ref_cur.index_copy(0, _b_rows, _base_need_q)
                    if _b_feat_pair is not None:
                        _rq = _smi_frozen_ref(_b_feat_pair[0], _b_feat_pair[1])
                        if _rq is not None:
                            _ref_tgt = _ref_tgt.index_copy(0, _b_rows, _rq)
            _smi_anchor_q = _anchor.detach()
            _smi_base_rows = _base_act
            if _smi_ref_w > 0.0:
                # 参考锚点梯度经 straight-through 缩放进入 SAP（SAP 口径隔离）。
                _smi_ref_q = _smi_scale_grad(_ref_cur, _smi_gs)
                _smi_ref_target_q = _ref_tgt
                _smi_ref_active = _base_act

        _smi_variants = {}
        _smi_active = {}
        for _smi_kind in ("style", "meta"):
            _smi_parsed = _smi_parse_spec(
                _smi_kind, style_meta_pairs.get(_smi_kind))
            if _smi_parsed is None:
                continue
            _smi_ids, _smi_act, _smi_sem = _smi_parsed
            _smi_rows = _smi_act.nonzero(as_tuple=False).reshape(-1)
            if _smi_rows.numel() == 0:
                continue
            _smi_full_q, _smi_rows, _ = _smi_encode_rows(
                _smi_ids, _smi_act, _smi_sem, _smi_kind, no_grad=False)
            _smi_variants[_smi_kind] = _smi_scale_grad(_smi_full_q, _smi_gs)
            _smi_full_active = torch.zeros(batch, dtype=torch.bool, device=device)
            _smi_full_active[_smi_rows] = True
            _smi_active[_smi_kind] = _smi_full_active

        # 跨图像分离队列：历史 detached base 单位读出（FIFO，非当前 batch 统计）。
        _smi_sep_queue = None
        if _smi_sep_w > 0.0:
            if _smi_qsize < 2:
                raise ValueError("style_meta_invariance_sep_weight>0 需要 queue_size>=2")
            _qbuf = _smi_state.get("queue_buf")
            _qshape = (int(_smi_qsize), int(_smi_q_base.size(-1)))
            if (_qbuf is not None
                    and (tuple(_qbuf.shape) != _qshape
                         or _qbuf.device != device
                         or _qbuf.dtype != torch.float32)):
                if tuple(_qbuf.shape) == _qshape:
                    # device/dtype 迁移（resume/CPU↔GPU）保留队列内容与游标。
                    _qbuf = _qbuf.to(device=device, dtype=torch.float32)
                    _smi_state["queue_buf"] = _qbuf
                else:
                    _qbuf = None
            if _qbuf is None:
                _smi_state["queue_buf"] = torch.zeros(
                    _qshape[0], _qshape[1],
                    device=device, dtype=torch.float32)
                _smi_state["queue_ptr"] = 0
                _smi_state["queue_count"] = 0
                _qbuf = _smi_state["queue_buf"]
            _qcount = int(_smi_state.get("queue_count", 0))
            if _qcount > 0:
                # clone 避免后续入队的原地写入破坏 autograd 保存值。
                _smi_sep_queue = _qbuf[:_qcount].clone()

        _smi_variant_loss, _smi_info = style_meta_invariance_loss(
            _smi_q_base, _smi_variants, active=_smi_active,
            anchor_q=_smi_anchor_q,
            sep_queue=_smi_sep_queue,
            sep_weight=_smi_sep_w,
            sep_margin=_smi_sep_m)
        _smi_raw = _smi_variant_loss
        _smi_ref_loss = torch.zeros((), device=device)
        _smi_ref_info: dict[str, object] = {}
        if _smi_ref_w > 0.0:
            if _smi_ref_q is not None and _smi_ref_target_q is not None:
                _smi_ref_loss, _smi_ref_info = _smi_ref_anchor_loss(
                    _smi_ref_q, _smi_ref_target_q, beta=_smi_ref_beta,
                    active=_smi_ref_active)
                _smi_raw = _smi_raw + _smi_ref_w * _smi_ref_loss
            elif _smi_variants:
                # 有 active variant 但缺少 base 配对/参考捕获：配置或数据错误。
                raise ValueError(
                    "style_meta_invariance_ref_weight>0 需要 style_meta_pairs['base'] "
                    "与 text_online semantic_pool 参考捕获")
            # 否则本 microbatch 无 style_meta 配对（E063 数据流约 4% 行）：
            # ref 项贡献 0，不启用额外 anchor 信号。
        _smi_trust_term = torch.zeros((), device=device)
        _smi_trust_rms = 0.0
        if _smi_tr_w > 0.0:
            _sp = _smi_tx_sap
            _sp_items = list(_sp.named_parameters())
            _sp_names = [n for n, _ in _sp_items]
            _sp_params = [p for _, p in _sp_items]
            _ssq, _pn = _smi_trust_sum_sq(
                _sp_params, _smi_state["sap_params"], _sp_names)
            # 信任域同样走 straight-through，使全部 SMI→SAP 梯度统一按 gs 缩放。
            _smi_trust_term = _smi_scale_grad(_smi_tr_w * _ssq, _smi_gs)
            _smi_raw = _smi_raw + _smi_trust_term
            with torch.no_grad():
                _smi_trust_rms = float(
                    (_ssq.detach().float() / max(1, int(_pn))).sqrt())

        # 当前 base 读出入队（在计算完当前损失之后，避免自比较）；全程 stop-grad。
        if _smi_sep_w > 0.0 and model.training and _smi_anchor_q is not None:
            with torch.no_grad():
                _aq = _smi_anchor_q.detach().float()
                _anorm = _aq.norm(dim=-1, keepdim=True)
                _qact = (_smi_base_rows if _smi_base_rows is not None
                         else torch.ones(batch, dtype=torch.bool, device=device))
                _ok = _qact & (_anorm.squeeze(-1) > 1e-8)
                _rows = _ok.nonzero(as_tuple=False).reshape(-1)
                if _rows.numel() > 0:
                    _units = (_aq.index_select(0, _rows)
                              / _anorm.index_select(0, _rows).clamp_min(1e-8))
                    _buf = _smi_state["queue_buf"]
                    _cap = int(_buf.size(0))
                    _ptr = int(_smi_state.get("queue_ptr", 0))
                    _cnt = int(_smi_state.get("queue_count", 0))
                    for _i in range(int(_units.size(0))):
                        _buf[_ptr] = _units[_i]
                        _ptr = (_ptr + 1) % _cap
                        _cnt = min(_cnt + 1, _cap)
                    _smi_state["queue_ptr"] = _ptr
                    _smi_state["queue_count"] = _cnt

        _smi_ref_loss_val = float(_smi_ref_loss.detach().float())
        _smi_ref_cos = (float(_smi_ref_info["cos_mean"].detach().float())
                        if _smi_ref_info else 0.0)
        _smi_ref_msq = (float(_smi_ref_info["sq_mean"].detach().float())
                        if _smi_ref_info else 0.0)
        _smi_ref_rows = (float(_smi_ref_info["rows"].detach().float())
                         if _smi_ref_info else 0.0)
        _smi_stats = {
            "style_meta_invariance_loss": float(_smi_raw.detach().float()),
            "style_meta_invariance_variant_loss": float(
                _smi_variant_loss.detach().float()),
            "style_meta_invariance_active_rows": float(
                _smi_info["active_rows"].detach().float()),
            "style_meta_invariance_style_pairs": float(
                _smi_info["style_pairs"].detach().float()),
            "style_meta_invariance_meta_pairs": float(
                _smi_info["meta_pairs"].detach().float()),
            "style_meta_invariance_style_cos": float(
                _smi_info["style_cos"].detach().float()),
            "style_meta_invariance_meta_cos": float(
                _smi_info["meta_cos"].detach().float()),
            "style_meta_invariance_skipped_zero_norm": float(
                _smi_info["skipped_zero_norm"].detach().float()),
            "style_meta_invariance_detail_ignored": float(
                1.0 if _smi_detail_present else 0.0),
            "style_meta_invariance_queue_count": float(
                _smi_info["queue_count"].detach().float()),
            "style_meta_invariance_sep_pairs": float(
                (_smi_info["sep_style_pairs"] + _smi_info["sep_meta_pairs"]
                 ).detach().float()),
            "style_meta_invariance_sep_style_hinge": float(
                _smi_info["sep_style_hinge"].detach().float()),
            "style_meta_invariance_sep_meta_hinge": float(
                _smi_info["sep_meta_hinge"].detach().float()),
            "style_meta_invariance_sep_skipped_short_queue": float(
                _smi_info["sep_skipped_short_queue"].detach().float()),
            "style_meta_invariance_ref_loss": _smi_ref_loss_val,
            "style_meta_invariance_ref_weighted": float(_smi_ref_w * _smi_ref_loss_val),
            "style_meta_invariance_ref_cos": _smi_ref_cos,
            "style_meta_invariance_ref_msq": _smi_ref_msq,
            "style_meta_invariance_ref_rows": _smi_ref_rows,
            "style_meta_invariance_trust_loss": float(
                _smi_trust_term.detach().float()),
            "style_meta_invariance_trust_rms": float(_smi_trust_rms),
        }

    img_mask = (
        block_mask_patches(batch, cfg.n_patches, cfg.mask_ratio, device, cfg.block_mask_num)
        if cfg.block_mask else mask_patches(batch, cfg.n_patches, cfg.mask_ratio, device)
    )
    txt_masked = mask_text(txt, mask_id, text_mask_ratio_of(cfg), device, pad_id=pad_id)
    replaced_txt = valid_t & (txt != txt_masked)
    img_ctx, _ = model.image_online(img, mask=img_mask)
    txt_ctx, _ = model.text_online(
        txt_masked, pad_id=pad_id, semantic_mask=_enc_sem_mask)

    # —— 目标（EMA、无梯度）——
    _np_w = float(getattr(cfg, "native_pool_distill_weight", 0.0) or 0.0)
    _np_rw = float(getattr(cfg, "native_pool_residual_weight", 0.0) or 0.0)
    _nt_w = float(getattr(cfg, "native_token_distill_weight", 0.0) or 0.0)
    _tgt_w = 1.0 if bool(getattr(cfg, "teacher_global_token", False)) else 0.0
    _rtm_w = float(getattr(cfg, "raw_teacher_mean_weight", 0.0) or 0.0)
    _rtm_tc = bool(getattr(cfg, "raw_teacher_mean_target_center", False))
    _rtm_tc_win = int(getattr(cfg, "raw_teacher_mean_target_center_window", 200))
    raw_anchor_g_i = raw_anchor_g_t = None
    global_i = global_t = None
    if (_np_w > 0.0 or _np_rw > 0.0 or _nt_w > 0.0 or _tgt_w > 0.0
            or _rtm_w > 0.0):
        native_teachers = {}
        global_i = global_t = None

        def _capture_native_pool(mod, args, output, key):
            native_teachers[key] = output.pooler_output.detach()
            if _nt_w > 0.0:
                native_teachers[key + "_tokens"] = output.last_hidden_state.detach()

        h_i = model.image_target.patch_embed.vision.register_forward_hook(
            lambda m, i, o: _capture_native_pool(m, i, o, "image"))
        h_t = model.text_target.patch_embed.text.register_forward_hook(
            lambda m, i, o: _capture_native_pool(m, i, o, "text"))
    with torch.no_grad():
        img_tgt, img_tgt_valid = model.image_target(img)
        if _content_mask_active:
            # DEV §4.1.18：chat 模板下教师只看 caption-only token；输出 scatter 回原位置，
            # 控制位保持 0 并由 semantic_t mask 忽略（旧协议 _content_mask_active=False 逐位不变）。
            _cap_txt_tgt, _ = model.text_target(teacher_txt, pad_id=pad_id)
            txt_tgt = scatter_content_features(_cap_txt_tgt, semantic_t)
            txt_tgt_valid = semantic_t
        else:
            txt_tgt, txt_tgt_valid = model.text_target(txt, pad_id=pad_id)
        if (_np_w > 0.0 or _np_rw > 0.0 or _nt_w > 0.0 or _tgt_w > 0.0
                or _rtm_w > 0.0):
            h_i.remove()
            h_t.remove()
            required_teachers = (
                {"image", "text"}
                if _nt_w <= 0.0 else
                {"image", "text", "image_tokens", "text_tokens"})
            if not required_teachers.issubset(native_teachers):
                raise RuntimeError("native pooler hook 未捕获 image/text 教师输出")
            if (_np_w > 0.0
                    and bool(getattr(cfg, "native_pool_text_last_nomask", False))):
                # C56：HF SigLIP 末位 pooler 的“sticky EOS”前提与当前 right-pad
                # 适配器不同。这里显式复现固定长度、无 mask 的经验强读出，用于
                # 直接 pooler 余弦项；不覆盖 masked-valid text / text_tokens，
                # 因而 JEPA target、C43 残差和 C46 token 教师不变。
                text_frontend = model.text_target.patch_embed
                if hasattr(text_frontend, "native_pooler"):
                    native_teachers["text_last_nomask"] = text_frontend.native_pooler(
                        teacher_txt, no_mask=True)[0].detach()
                else:
                    last_text = text_frontend.text(
                        input_ids=teacher_txt, attention_mask=None)
                    native_teachers["text_last_nomask"] = last_text.pooler_output.detach()
            text_fe = getattr(model.text_target, "patch_embed", None)
            if (hasattr(text_fe, "native_pooler")
                    and getattr(text_fe, "max_length", 0)
                    and teacher_txt.size(1) > int(text_fe.max_length)):
                # 长文本分段塔：hook 会被每段调用覆盖，这里按完整序列重新池化
                # masked-valid 教师特征（单段路径不进入，保持原 hook 逐位一致）。
                _pool_t, _hidden_t = text_fe.native_pooler(
                    teacher_txt, valid=(teacher_txt != pad_id), no_mask=False)
                native_teachers["text"] = _pool_t.detach()
                if _nt_w > 0.0:
                    native_teachers["text_tokens"] = _hidden_t.detach()
            model._native_pool_teachers = native_teachers
            if _tgt_w > 0.0:
                # §2.2.30：g = LN(R t_pooler)，R 固定；确定性对齐锚点。
                _R = getattr(model, "teacher_global_proj", None)
                if _R is None:
                    raise RuntimeError(
                        "teacher_global_token=True 但模型缺少 teacher_global_proj")
                with torch.no_grad():
                    global_i = F.layer_norm(
                        native_teachers["image"].detach().float() @ _R.float().t(),
                        (int(cfg.dim),))
                    global_t = F.layer_norm(
                        native_teachers["text"].detach().float() @ _R.float().t(),
                        (int(cfg.dim),))
                    if _rtm_w > 0.0:
                        # §2.2.226：RTA 文本教师用 no-mask 协议，与 semantic probe
                        # 的 g_jl_ln 同口径；masked-valid pooler 已证语义退化。
                        _rtm_fe = getattr(
                            model.text_target, "patch_embed", None)
                        _rtm_text_fe = getattr(_rtm_fe, "text", None)
                        if _rtm_fe is None or _rtm_text_fe is None:
                            raise RuntimeError(
                                "raw_teacher_mean_weight>0 需要 SigLIP2 文本教师塔")
                        if hasattr(_rtm_fe, "native_pooler"):
                            _rtm_text = _rtm_fe.native_pooler(
                                teacher_txt, no_mask=True)[0].detach()
                        else:
                            _rtm_text = _rtm_text_fe(
                                input_ids=teacher_txt, attention_mask=None).pooler_output.detach()
                        raw_anchor_g_i = global_i
                        raw_anchor_g_t = F.layer_norm(
                            _rtm_text.float() @ _R.float().t(), (int(cfg.dim),))
                        if _rtm_tc:
                            # §2.2.271 TGC-RTA：先以 prior 因果均值中心化目标
                            # （当前样本不参与自己的中心化），再用 raw 教师目标
                            # 更新窗口均值；buffer 随 ckpt 持久化以支持 resume。
                            _tc_va = (img_tgt_valid.any(dim=1)
                                      & txt_tgt_valid.any(dim=1))
                            if bool(_tc_va.any()):
                                _tc_mu_i = model.rta_target_mean_image.detach().to(
                                    device=raw_anchor_g_i.device,
                                    dtype=raw_anchor_g_i.dtype)
                                _tc_mu_t = model.rta_target_mean_text.detach().to(
                                    device=raw_anchor_g_t.device,
                                    dtype=raw_anchor_g_t.dtype)
                                _tc_raw_i = raw_anchor_g_i.detach().float()
                                _tc_raw_t = raw_anchor_g_t.detach().float()
                                raw_anchor_g_i = raw_anchor_g_i - _tc_mu_i
                                raw_anchor_g_t = raw_anchor_g_t - _tc_mu_t
                                if model.training:
                                    with torch.no_grad():
                                        _tc_bi = _tc_raw_i[_tc_va].mean(0).to(
                                            device=model.rta_target_mean_image.device,
                                            dtype=torch.float32)
                                        _tc_bt = _tc_raw_t[_tc_va].mean(0).to(
                                            device=model.rta_target_mean_text.device,
                                            dtype=torch.float32)
                                        _tc_n = int(model.rta_target_mean_count.item()) + 1
                                        _tc_beta = 1.0 / float(min(_tc_n, _rtm_tc_win))
                                        if _tc_n <= 1:
                                            model.rta_target_mean_image.copy_(_tc_bi)
                                            model.rta_target_mean_text.copy_(_tc_bt)
                                        else:
                                            model.rta_target_mean_image.mul_(
                                                1.0 - _tc_beta).add_(
                                                    _tc_bi, alpha=_tc_beta)
                                            model.rta_target_mean_text.mul_(
                                                1.0 - _tc_beta).add_(
                                                    _tc_bt, alpha=_tc_beta)
                                        model.rta_target_mean_count.fill_(_tc_n)
        # 冻结锚点服务 Gram 和可选逐 token 回归；两者都关闭时不做额外前向。
        img_anchor = txt_anchor = None
        front_anchor_i = front_anchor_t = None
        _token_anchor_w = float(getattr(cfg, "token_anchor_weight", 0.0) or 0.0)
        _center_anchor_w = float(getattr(cfg, "token_center_anchor_weight", 0.0) or 0.0)
        _need_anchor_forward = (
            float(getattr(cfg, "gram_anchor_weight", 0.0) or 0.0) > 0.0
            or _token_anchor_w > 0.0 or _center_anchor_w > 0.0
            or _need_front_capture)
        if ((_token_anchor_w > 0.0 or _center_anchor_w > 0.0
             or _need_front_capture)
                and getattr(model, "anchor_image", None) is None):
            raise ValueError("token_anchor/C15/C16/C78 实验项>0 要求 anchor_frozen=True")
        if _need_anchor_forward and getattr(model, "anchor_image", None) is not None:
            if _need_front_capture:
                img_anchor, _, _, front_anchor_i = encode_with_frontend_capture(
                    model.anchor_image, img, None)
                txt_anchor, _, _, front_anchor_t = encode_with_frontend_capture(
                    model.anchor_text, txt, None, pad_id=pad_id)
            else:
                img_anchor, _ = model.anchor_image(img)
                txt_anchor, _ = model.anchor_text(txt, pad_id=pad_id)

    # —— §2.2.226 RTA：raw token-mean 直接回归固定教师 g（无 adapter/保护帧）——
    raw_teacher_mean = torch.zeros((), device=device)
    rtm_info = {"valid": False, "image_cos": None, "text_cos": None,
                "image_mse": None, "text_mse": None}
    if _rtm_w > 0.0:
        if not bool(getattr(cfg, "teacher_global_token", False)):
            raise RuntimeError(
                "raw_teacher_mean_weight>0 需要 teacher_global_token=True")
        if raw_anchor_g_i is None or raw_anchor_g_t is None:
            raise RuntimeError(
                "raw_teacher_mean_weight>0 缺少教师 g 目标")
        if bool(getattr(cfg, "semantic_pool_stopgrad_non_rta", False)):
            if _sem_pool_i is None or _sem_pool_t is None:
                raise RuntimeError(
                    "semantic_pool_stopgrad_non_rta=True 但未捕获 attached semantic_pool")
            _rtm_zi = _sem_pool_i.float()
            _rtm_zt = _sem_pool_t.float()
        else:
            _rtm_zi = masked_token_mean(img_tokens.float(), valid_i)
            _rtm_zt = masked_token_mean(txt_tokens.float(), semantic_t)
        _rtm_va = valid_i.any(dim=1) & semantic_t.any(dim=1)
        if bool(_rtm_va.any()):
            _rtm_gi = raw_anchor_g_i[_rtm_va].to(
                device=_rtm_zi.device, dtype=torch.float32)
            _rtm_gt = raw_anchor_g_t[_rtm_va].to(
                device=_rtm_zt.device, dtype=torch.float32)
            _rtm_zi_v = _rtm_zi[_rtm_va].float()
            _rtm_zt_v = _rtm_zt[_rtm_va].float()
            _rtm_ei = _rtm_zi_v - _rtm_gi
            _rtm_et = _rtm_zt_v - _rtm_gt
            _rtm_cos_i = F.cosine_similarity(
                _rtm_zi_v, _rtm_gi, dim=-1, eps=1e-12)
            _rtm_cos_t = F.cosine_similarity(
                _rtm_zt_v, _rtm_gt, dim=-1, eps=1e-12)
            _rtm_full_cos_i = _rtm_cos_i
            _rtm_full_cos_t = _rtm_cos_t
            _rtm_mse_i = _rtm_ei.pow(2).mean(dim=-1)
            _rtm_mse_t = _rtm_et.pow(2).mean(dim=-1)
            raw_teacher_mean = 0.5 * (_rtm_mse_i.mean() + _rtm_mse_t.mean())
            rtm_info = {
                "valid": True,
                "shared_active": False,
                "image_cos": float(_rtm_cos_i.mean().detach()),
                "text_cos": float(_rtm_cos_t.mean().detach()),
                "image_full_cos": float(_rtm_full_cos_i.mean().detach()),
                "text_full_cos": float(_rtm_full_cos_t.mean().detach()),
                "image_mse": float(_rtm_mse_i.mean().detach()),
                "text_mse": float(_rtm_mse_t.mean().detach()),
            }
        else:
            raw_teacher_mean = _rtm_zi.sum() * 0.0 + _rtm_zt.sum() * 0.0

    # —— DEV §2.2.307/§2.2.308 PGSA-NRS：opt-in 可预测性门控对齐 + 噪声参考软收缩 ——
    # 默认关闭：不导入/不建状态/不改变旧路径；开启时只更新 EMA buffer（无新参数）。
    _pgsa_on = bool(getattr(cfg, "pgsa_nrs_enabled", False))
    pgsa_nrs_val = None
    pgsa_align_val = None
    pgsa_noise_val = None
    pgsa_stats = {}
    _pgsa_bundle = None
    _pgsa_online_stats = None
    if _pgsa_on:
        _pgsa_state = getattr(model, "pgsa_nrs", None)
        if _pgsa_state is None:
            raise RuntimeError("pgsa_nrs_enabled=True 需要 model.pgsa_nrs")
        from model.optin.pgsa_nrs import pgsa_nrs_loss
        _pg_ai = (_sem_pool_i if _sem_pool_i is not None
                  else masked_token_mean(img_tokens.float(), valid_i))
        _pg_at = (_sem_pool_t if _sem_pool_t is not None
                  else masked_token_mean(txt_tokens.float(), semantic_t))
        _pg = pgsa_nrs_loss(
            _pgsa_state, cfg, _pg_ai, _pg_at,
            img_tokens, valid_i, txt_tokens, semantic_t,
            step=step, training=bool(model.training))
        pgsa_nrs_val = _pg["total"]
        pgsa_align_val = _pg["align"]
        pgsa_noise_val = _pg["noise"]
        pgsa_stats = dict(_pg["info"])
        _pgsa_bundle = _pg.get("bundle")
        _pgsa_online_stats = _pg.get("online_stats")
        _inv_w = float(getattr(cfg, "pgsa_nrs_invariance_weight", 0.0) or 0.0)
        if _inv_w > 0.0:
            from model.optin.pgsa_invariance import (
                deterministic_shared_noise,
                shared_noise_semantic_invariance_loss,
            )
            _inv_shared_img = None
            _inv_shared_txt = None
            if bool(getattr(cfg, "pgsa_nrs_invariance_shared_noise", False)):
                _cal_rank = int(_pgsa_state.noise_basis.shape[1])
                if _cal_rank > 0 and torch.is_tensor(img_tokens):
                    _cal_micro = (micro_index if micro_index is not None
                                  else (global_micro_step or 0))
                    _inv_shared_img, _inv_shared_txt = deterministic_shared_noise(
                        int(img_tokens.shape[0]), _cal_rank,
                        seed=int(getattr(
                            cfg, "pgsa_nrs_invariance_shared_noise_seed",
                            20261229)),
                        step=int(step or 0), micro_index=int(_cal_micro),
                        device=_pg_ai.device)
            _inv_raw, _inv_info = shared_noise_semantic_invariance_loss(
                model, _pgsa_state, cfg, img_tokens, _pg_ai, valid_i,
                txt_tokens=txt_tokens, txt_anchor=_pg_at,
                valid_t=semantic_t, pad_id=pad_id,
                shared_noise_image=_inv_shared_img,
                shared_noise_text=_inv_shared_txt)
            _inv_term = _inv_w * _inv_raw
            pgsa_nrs_val = pgsa_nrs_val + _inv_term
            pgsa_stats.update(_inv_info)
            pgsa_stats["pgsa_nrs_invariance_total"] = float(
                _inv_term.detach().float())

    # —— good-view 目标（§3.18）：源视图为 crop/caption A，目标视图为
    # 完整图像/caption B；只服务 cross-pred，self-JEPA 与反塌缩仍用源视图。
    # 目标侧 no_grad；target encoder 与 self-JEPA 使用同一 EMA 参数。
    cross_img_tgt, cross_img_tgt_valid = img_tgt, img_tgt_valid
    cross_txt_tgt, cross_txt_tgt_valid = txt_tgt, txt_tgt_valid
    if good_view_img is not None or good_view_txt is not None:
        with torch.no_grad():
            if good_view_img is not None:
                cross_img_tgt, cross_img_tgt_valid = model.image_target(
                    good_view_img.to(device))
            if good_view_txt is not None:
                cross_txt_tgt, cross_txt_tgt_valid = model.text_target(
                    good_view_txt.to(device), pad_id=pad_id)

    def mscale(img_term, txt_term):
        """按目标模态应用损失门控（placeholder 当前恒 1.0）。"""
        return image_gate * img_term + text_gate * txt_term

    def escale(img_term, txt_term):
        """A 类矩型反塌缩逃逸项的模态缩放：模态门控 × Adapt-M5 动态 λ_m。

        adapt 关闭时 ≡ mscale（旧行为）。λ_m>0 保 M5 逐点成立（不消除任一模态逃逸），
        只把逃逸力向塌缩模态倾斜（math.md §2.2.14.11）。
        """
        if not getattr(cfg, "adapt_gate_enabled", False):
            return mscale(img_term, txt_term)
        return image_gate * lam_i * img_term + text_gate * lam_t * txt_term

    def adapt_avg(a, b):
        """两模态等权平均的 token 矩型反塌缩项（无模态门控）；开启时乘 λ_m，关闭=0.5(a+b)。"""
        if not getattr(cfg, "adapt_gate_enabled", False):
            return 0.5 * (a + b)
        return 0.5 * (lam_i * a + lam_t * b)

    # —— 推理：图文共享唯一逐位置 JEPA 预测器 ——
    _jepa_kind = str(getattr(cfg, "jepa_loss_kind", "cosine"))
    _jepa_unc_diag = {}
    if _jepa_kind in ("uncertainty", "uncertainty_feedback"):
        _unc_prior = float(getattr(cfg, "jepa_uncertainty_prior", 0.25))
        _unc_smax = float(getattr(cfg, "jepa_uncertainty_s_max", 4.0))
        if _jepa_kind == "uncertainty":
            img_pred, img_unc = model.predictor.forward_with_uncertainty(img_ctx)
            txt_pred, txt_unc = model.predictor.forward_with_uncertainty(txt_ctx)
            jepa_i = jepa_target_loss(
                img_pred, img_tgt, kind="uncertainty", logvar=img_unc,
                uncertainty_prior=_unc_prior, uncertainty_s_max=_unc_smax)
            jepa_t = jepa_target_loss(
                txt_pred, txt_tgt, valid=semantic_t, kind="uncertainty", logvar=txt_unc,
                uncertainty_prior=_unc_prior, uncertainty_s_max=_unc_smax)
        else:
            img_pred = model.predictor(img_ctx)
            txt_pred = model.predictor(txt_ctx)
            jepa_i = jepa_target_loss(
                img_pred, img_tgt, kind="uncertainty_feedback",
                uncertainty_prior=_unc_prior, uncertainty_s_max=_unc_smax)
            jepa_t = jepa_target_loss(
                txt_pred, txt_tgt, valid=semantic_t, kind="uncertainty_feedback",
                uncertainty_prior=_unc_prior, uncertainty_s_max=_unc_smax)
        with torch.no_grad():
            if _jepa_kind == "uncertainty":
                _wi = jepa_confidence_weight(img_unc, _unc_smax).squeeze(-1)
                _wt = jepa_confidence_weight(txt_unc, _unc_smax).squeeze(-1)
            else:
                _wi, _ = jepa_feedback_weight(
                    img_pred, img_tgt, uncertainty_prior=_unc_prior,
                    uncertainty_s_max=_unc_smax)
                _wt, _ = jepa_feedback_weight(
                    txt_pred, txt_tgt, uncertainty_prior=_unc_prior,
                    uncertainty_s_max=_unc_smax)
            _tden = valid_t.sum().clamp_min(1).to(dtype=_wt.dtype)
            _jepa_unc_diag = {
                "jepa_unc_weight_img": float(_wi.mean().detach().cpu()),
                "jepa_unc_weight_txt": float(
                    (_wt * valid_t.to(dtype=_wt.dtype)).sum().div(_tden).detach().cpu()),
                "jepa_unc_low_img": float((_wi < 0.5).float().mean().detach().cpu()),
                "jepa_unc_low_txt": float(
                    (((_wt < 0.5) & valid_t).sum().to(dtype=_wt.dtype)
                     .div(_tden)).detach().cpu()),
            }
    else:
        img_pred = model.predictor(img_ctx)
        txt_pred = model.predictor(txt_ctx)
        jepa_i = jepa_target_loss(img_pred, img_tgt, kind=_jepa_kind)
        jepa_t = jepa_target_loss(txt_pred, txt_tgt, valid=semantic_t, kind=_jepa_kind)
    # —— 解码：自重建（文本保持全部非 pad 目标）——
    img_self = model.image_decoder(img_tokens, valid=valid_i)
    recon_img_self = image_reconstruction_mse(cfg, img_self, img)
    recon_txt_self, txt_self_logits, txt_valid = text_reconstruction_loss(
        model.text_decoder, txt_tokens, txt, pad_id, source_is_text=True,
        valid=valid_t, loss_valid=semantic_t,
    )
    # —— DEV §2.2.314 文本补全任务（prefix→suffix，opt-in；默认 weight=0 完全旁路）——
    _tcomp_w = float(getattr(cfg, "text_comp_weight", 0.0) or 0.0)
    if _tcomp_w > 0.0:
        _tcomp_ratio = float(getattr(cfg, "text_comp_ratio", 0.5))
        _tcomp_split_id = int(getattr(cfg, "text_comp_split_token_id", -1))
        if _tcomp_split_id >= 0 and _t2t_primary_active:
            # DEV §2.2.325：rewrite 视图使用完整 A+109+B（标准路径用主视图）。
            _tcomp_txt = _t2t_full_txt
            _tcomp_sem = _t2t_full_semantic
            _tcomp_valid_src = _t2t_full_valid
            _tcomp_sem_mask = _t2t_full_semantic if _content_mask_active else None
        else:
            _tcomp_txt = txt
            _tcomp_sem = semantic_t
            _tcomp_valid_src = valid_t
            _tcomp_sem_mask = _enc_sem_mask
        _tcomp_cnt = _tcomp_sem.to(dtype=torch.long).cumsum(dim=1)
        _tcomp_n = _tcomp_cnt[:, -1:].to(dtype=torch.float32)
        _tcomp_k = torch.floor(_tcomp_n * _tcomp_ratio).to(dtype=_tcomp_cnt.dtype)
        _tcomp_ratio_suffix = _tcomp_sem & (_tcomp_cnt > _tcomp_k)
        if _tcomp_split_id >= 0:
            # DEV §2.2.323：T2T rewrite，分隔 token 之后（不含分隔符）为目标 suffix；
            # DEV §2.2.324：无分隔 token 的单 caption 样本回退 ratio 前缀切分。
            _tcomp_hit = _tcomp_sem & (_tcomp_txt == _tcomp_split_id)
            _tcomp_hit_cum = _tcomp_hit.to(dtype=torch.long).cumsum(dim=1)
            _tcomp_split_suffix = (_tcomp_sem & (_tcomp_hit_cum > 0)
                                   & (_tcomp_txt != _tcomp_split_id))
            _tcomp_has_sep = _tcomp_hit.any(dim=1, keepdim=True)
            _tcomp_suffix = torch.where(_tcomp_has_sep, _tcomp_split_suffix, _tcomp_ratio_suffix)
        else:
            _tcomp_suffix = _tcomp_ratio_suffix
        _tcomp_q = _tcomp_txt.masked_fill(_tcomp_suffix, mask_id)
        _tcomp_z, _ = model.text_online(
            _tcomp_q, pad_id=pad_id, semantic_mask=_tcomp_sem_mask)
        _tcomp_adapter = getattr(model, "t2t_adapter", None)
        _tcomp_use_adapter = bool(
            _tcomp_adapter is not None
            and getattr(cfg, "t2t_rewrite_adapter", False)
            and _tcomp_split_id >= 0 and _t2t_primary_active)
        if _tcomp_use_adapter:
            # DEV §2.2.327：detach encoder 输出，仅残差适配器接收 rewrite 梯度。
            _tcomp_z_det = _tcomp_z.detach()
            _tcomp_z_dec = _tcomp_z_det + _tcomp_adapter(_tcomp_z_det)
        else:
            _tcomp_z_dec = _tcomp_z
        _tcomp_freeze_dec = bool(
            getattr(cfg, "t2t_freeze_rewrite_decoder", False) or _tcomp_use_adapter
        ) and _tcomp_split_id >= 0 and _t2t_primary_active
        _tcomp_dec_params = list(model.text_decoder.parameters()) if _tcomp_freeze_dec else []
        _tcomp_dec_req = [p.requires_grad for p in _tcomp_dec_params]
        if _tcomp_freeze_dec:
            for _p in _tcomp_dec_params:
                _p.requires_grad_(False)
        try:
            recon_txt_comp, _, _tcomp_valid = text_reconstruction_loss(
                model.text_decoder, _tcomp_z_dec, _tcomp_txt, pad_id, source_is_text=True,
                valid=_tcomp_valid_src, loss_valid=_tcomp_suffix,
            )
        finally:
            for _p, _r in zip(_tcomp_dec_params, _tcomp_dec_req):
                _p.requires_grad_(_r)
        _tcomp_ce_val = float(recon_txt_comp.detach().float())
        _tcomp_tok_val = float(_tcomp_suffix.sum().detach().float())
        if (bool(getattr(cfg, "t2t_keep_primary_text_comp", False))
                and _tcomp_split_id >= 0 and _t2t_primary_active):
            # DEV §2.2.328：双 caption 样本同时保留主视图 ratio text_comp（标准
            # encoder/decoder，与 A0 同频率），与 rewrite adapter 分支相加。
            _tcomp_p_cnt = semantic_t.to(dtype=torch.long).cumsum(dim=1)
            _tcomp_p_n = _tcomp_p_cnt[:, -1:].to(dtype=torch.float32)
            _tcomp_p_k = torch.floor(_tcomp_p_n * _tcomp_ratio).to(dtype=_tcomp_p_cnt.dtype)
            _tcomp_p_suffix = semantic_t & (_tcomp_p_cnt > _tcomp_p_k)
            _tcomp_p_q = txt.masked_fill(_tcomp_p_suffix, mask_id)
            _tcomp_p_z, _ = model.text_online(
                _tcomp_p_q, pad_id=pad_id, semantic_mask=_enc_sem_mask)
            recon_txt_comp_p, _, _tcomp_p_valid = text_reconstruction_loss(
                model.text_decoder, _tcomp_p_z, txt, pad_id, source_is_text=True,
                valid=valid_t, loss_valid=_tcomp_p_suffix,
            )
            _tcomp_ce_p = float(recon_txt_comp_p.detach().float())
            _tcomp_tok_p = float(_tcomp_p_suffix.sum().detach().float())
            recon_txt_comp = recon_txt_comp_p + recon_txt_comp
            _tcomp_valid = _tcomp_p_valid | _tcomp_valid
            _tcomp_ce_val = 0.5 * (_tcomp_ce_p + _tcomp_ce_val)
            _tcomp_tok_val = _tcomp_tok_p + _tcomp_tok_val
    else:
        _tcomp_ce_val = None
        _tcomp_tok_val = 0.0

    # —— DEV §2.2.315 图像接地文本补全（grounded prefix→suffix，opt-in；默认 weight=0 完全旁路）——
    _gtcomp_w = float(getattr(cfg, "grounded_text_comp_weight", 0.0) or 0.0)
    if _gtcomp_w > 0.0:
        _gtcomp_ratio = float(getattr(cfg, "grounded_text_comp_ratio", 0.5))
        _gtcomp_cnt = semantic_t.to(dtype=torch.long).cumsum(dim=1)
        _gtcomp_n = _gtcomp_cnt[:, -1:].to(dtype=torch.float32)
        _gtcomp_k = torch.floor(_gtcomp_n * _gtcomp_ratio).to(dtype=_gtcomp_cnt.dtype)
        _gtcomp_suffix = semantic_t & (_gtcomp_cnt > _gtcomp_k)
        _gtcomp_q = txt.masked_fill(_gtcomp_suffix, mask_id)
        _gtcomp_z, _ = model.text_online(
            _gtcomp_q, pad_id=pad_id, semantic_mask=_enc_sem_mask)
        _gtcomp_read = model.txt_from_img(
            _gtcomp_z, img_tokens, q_valid=valid_t, source_valid=valid_i)
        recon_txt_ground, _, _ = text_reconstruction_loss(
            model.text_decoder, _gtcomp_read, txt, pad_id, source_is_text=False,
            valid=valid_t, loss_valid=_gtcomp_suffix,
        )
        _gtcomp_ce_val = float(recon_txt_ground.detach().float())
        _gtcomp_tok_val = float(_gtcomp_suffix.sum().detach().float())
    else:
        _gtcomp_ce_val = None
        _gtcomp_tok_val = 0.0

    # —— 跨模态重建：目标 query + 源 token 的 CrossModalReader，再解码 ——
    # 图像目标使用全 mask query，不能靠可见图像上下文绕过文本源；位置嵌入与
    # mask_token 仍属于目标侧 Z 输入，不是干净图像答案。
    all_img_mask = torch.ones(
        img.shape[0], cfg.n_patches, dtype=torch.bool, device=device)
    _mdrop_p = float(getattr(cfg, "modality_dropout_prob", 0.0) or 0.0)
    img_cross_q, _ = model.image_online(img, mask=all_img_mask)
    _ti_src_t, _ti_src_t_valid, _mdrop_t_ti, _mdrop_t_ti_z, _mdrop_t_ti_q = (
        modality_dropout_source(txt_tokens, valid_t, _mdrop_p, device))
    img_cross_z = model.img_from_txt(
        img_cross_q, _ti_src_t, q_valid=valid_i, source_valid=_ti_src_t_valid)
    img_cross = model.image_decoder(img_cross_z, valid=valid_i)
    recon_img_cross = image_reconstruction_mse(cfg, img_cross, img)
    # 文本：以文本位置为 q，读取图像 token；CE 仅监督原 token 确实被 mask 替换、
    # 且仍是非 pad 目标的位置，避免直接复制干净答案造成泄漏。
    _qmask_choices = tuple(getattr(cfg, "cross_text_query_mask_choices", ()) or ())
    _qmask_targets = None
    txt_cross_ctx = txt_ctx
    if _qmask_choices:
        # 条件泛化（2026-12-26）：逐样本随机 query mask 密度，覆盖评测的单 token
        # mask 与部分 mask 条件；CE 始终只监督 query 中被 mask 的语义内容位。
        # - all：全 mask query，CE 监督 50% 随机替换语义位（旧 cross_text_all_mask_query）；
        # - partial：50% mask query，CE 监督同一批被替换语义位（无答案泄漏）；
        # - single：仅 mask 1 个语义 token，CE 监督该位（对齐 1-mask 评测条件）。
        _B = txt.shape[0]
        _counts = torch.tensor(
            [sum(1 for x in _qmask_choices if str(x) == name)
             for name in ("all", "partial", "single")],
            dtype=torch.float32, device=device)
        _pick = torch.multinomial(_counts / _counts.sum(), _B, replacement=True)
        _mode_all = _pick == 0
        _mode_partial = _pick == 1
        _mode_single = _pick == 2
        _has_sem = semantic_t.any(dim=1)
        _mode_single = _mode_single & _has_sem
        _mode_all = _mode_all | ~_has_sem
        _all_q = txt.masked_fill(_all_mask_pos, mask_id)
        _partial_q = (torch.where(_tcm, txt, txt_masked)
                      if _cond_preserve else txt_masked)
        _single_q = txt.clone()
        _single_tgt = torch.zeros_like(valid_t)
        if bool(_mode_single.any()):
            _scores = torch.rand(txt.shape, device=device)
            _scores = _scores.masked_fill(~semantic_t, -1.0)
            _pos = _scores.argmax(dim=1)
            _rows = torch.arange(_B, device=device)
            _single_q[_rows[_mode_single], _pos[_mode_single]] = mask_id
            _single_tgt[_rows[_mode_single], _pos[_mode_single]] = True
        _query_ids = torch.where(
            _mode_all[:, None], _all_q,
            torch.where(_mode_partial[:, None], _partial_q, _single_q))
        _all_tgt = replaced_txt & semantic_t
        _qmask_targets = torch.where(
            _mode_all[:, None], _all_tgt,
            torch.where(_mode_partial[:, None], _all_tgt,
                        _single_tgt & semantic_t))
        txt_cross_ctx, _ = model.text_online(
            _query_ids, pad_id=pad_id, semantic_mask=_enc_sem_mask)
    elif getattr(cfg, "cross_text_all_mask_query", False):
        # 仅替换有效内容位置；pad 保持 pad。query 不再含可见文本答案，
        # 但位置、mask token 与图像源仍可进入 reader。该分支额外编码一次。
        # 必须保留原 pad id：不能用 valid*mask_id，否则非零 pad_id（LLaDA）
        # 会被写成 0 并被 text_online 重新判为有效内容。
        all_txt_mask = txt.masked_fill(_all_mask_pos, mask_id)
        txt_cross_ctx, _ = model.text_online(
            all_txt_mask, pad_id=pad_id, semantic_mask=_enc_sem_mask)
    # C302：predictor 模式提前构造旧 cross-pred 的独立图像 mask 源，并让
    # CE 与 latent 共用它；这样相对 reader 基线只改变 decoder 的读取节点。
    _gen_point = str(getattr(cfg, "cross_text_gen_point", "reader"))
    c302_cm_read_t = c302_pred_t = c302_src_i = c302_valid_i = None
    c302_cm_img_mask = None
    _txt_cross_source_i, _txt_cross_source_valid = img_tokens, valid_i
    if _gen_point == "predictor":
        if not getattr(cfg, "cross_text_all_mask_query", False):
            raise ValueError("C302 predictor 生成点要求全 mask 文本 query")
        _cm_ratio = curriculum_cross_mask_ratio(step, total_steps, cfg)
        c302_cm_img_mask = mask_patches(batch, cfg.n_patches, _cm_ratio, device)
        c302_src_i, c302_valid_i = model.image_online(
            img, mask=c302_cm_img_mask)
        _txt_cross_source_i, _txt_cross_source_valid = c302_src_i, c302_valid_i
    _txt_cross_source_i, _txt_cross_source_valid, _mdrop_i_it, _mdrop_i_it_z, _mdrop_i_it_q = (
        modality_dropout_source(
            _txt_cross_source_i, _txt_cross_source_valid, _mdrop_p, device))
    _slot_h = None
    txt_cross_z = model.txt_from_img(
        txt_cross_ctx, _txt_cross_source_i,
        q_valid=valid_t, source_valid=_txt_cross_source_valid)
    # —— DEV §2.2.343 GPT-P grounded phrase 补全 + GRA 区域注意力监督（opt-in；默认 0 旁路）——
    _gp_w = float(getattr(cfg, "grounded_phrase_ce_weight", 0.0) or 0.0)
    _gra_w = float(getattr(cfg, "grounded_region_attn_weight", 0.0) or 0.0)
    _dra_w = float(getattr(cfg, "decoder_region_attn_weight", 0.0) or 0.0)
    recon_txt_grounded_phrase = None
    _gra_loss_tensor = None
    _gp_ce_val = None
    _gp_target_count = 0
    _gra_info = None
    _gp_groups = None
    if (_gp_w > 0.0 or _gra_w > 0.0 or _dra_w > 0.0) and region_meta is not None:
        from training.optin.grounded_phrase import grounded_phrase_batch
        _gp = grounded_phrase_batch(
            txt, region_meta, pad_id, mask_id, valid_t, device)
        if _gp is not None:
            _gp_query, _gp_mask, _gp_groups, _gp_target_count = _gp
            if _gp_w > 0.0 or _gra_w > 0.0:
                _gp_qz, _ = model.text_online(
                    _gp_query, pad_id=pad_id, semantic_mask=_enc_sem_mask)
                _gp_read = model.txt_from_img(
                    _gp_qz, img_tokens, q_valid=valid_t, source_valid=valid_i)
                recon_txt_grounded_phrase, _, _ = text_reconstruction_loss(
                    model.text_decoder, _gp_read, txt, pad_id, source_is_text=False,
                    valid=valid_t, loss_valid=_gp_mask)
                _gp_ce_val = float(recon_txt_grounded_phrase.detach().float())
                if _gra_w > 0.0:
                    _gra_loss_tensor, _gra_info = (
                        model.txt_from_img.region_attention_loss(
                            _gp_qz, img_tokens, source_valid=valid_i,
                            region_groups=_gp_groups))
    if recon_txt_grounded_phrase is None and (_gp_w > 0.0 or _gra_w > 0.0):
        recon_txt_grounded_phrase = (
            img_tokens.float().sum() + txt.float().sum()) * 0.0
    if _gra_loss_tensor is None and _gra_w > 0.0:
        _gra_loss_tensor = (
            img_tokens.float().sum() + txt.float().sum()) * 0.0
        _gra_info = {"n_terms": 0, "region_mass_mean": 0.0}
    # —— DEV §4.1.14 / SPT：opt-in 无噪状态路径输运（默认关闭，不建模块/不改旧路径）——
    # z_{k+1}=z_k+Δ_k v_θ(z_k,c,k)，c 为源 token；z0 取文本 query Z（query）或既有
    # reader 输出（reader 残差精修）；学习门控 g(z0,c) 自动决定是否输运。
    spt_on = bool(getattr(cfg, "spt_enabled", False))
    spt_out = None
    spt_z0 = None
    spt_aux_val = torch.zeros((), device=device)
    spt_stats = None
    if spt_on:
        _spt_mod = getattr(model, "spt", None)
        if _spt_mod is None:
            raise ValueError(
                "spt_enabled=True 需要 model.spt（cfg.spt_enabled=True 构建 SPTStatePath）")
        if _slot_h is not None:
            raise ValueError("spt_enabled=True 暂不支持 cross_txt_extra_slots>0")
        if _gen_point != "reader":
            raise ValueError("spt_enabled=True 要求 cross_text_gen_point=reader")
        _spt_input = str(getattr(cfg, "spt_input_mode", "auto") or "auto")
        if _spt_input in ("", "none", "off"):
            _spt_input = "auto"
        spt_z0_alt = None
        if _spt_input == "auto":
            # DEV §4.1.17：自动 z0 门控；z_query 与 reader Z 由模型逐样本凸组合决定。
            spt_z0 = txt_cross_ctx
            spt_z0_alt = txt_cross_z
        elif _spt_input == "query":
            spt_z0 = txt_cross_ctx
        elif _spt_input == "reader":
            spt_z0 = txt_cross_z
        else:
            raise ValueError(
                f"SPT spt_input_mode 只支持 auto|query|reader，收到 {_spt_input}")
        _spt_k = int(getattr(cfg, "spt_steps", 0) or 0)
        _spt_k = None if _spt_k <= 0 else _spt_k
        _spt_bundle = (
            _pgsa_bundle
            if bool(getattr(cfg, "spt_use_pgsa_bundle", False)) else None)
        if bool(getattr(cfg, "spt_use_pgsa_bundle", False)) and _spt_bundle is None:
            raise RuntimeError(
                "spt_use_pgsa_bundle=True 需要先运行 PGSA-NRS 并导出 GateBundle")
        _spt_use_online = bool(getattr(cfg, "spt_use_online_stats", False))
        if _spt_use_online and _pgsa_online_stats is None:
            raise RuntimeError(
                "spt_use_online_stats=True 需要先运行 PGSA-NRS 并导出 OnlineStats")
        _spt_online_stats = _pgsa_online_stats if _spt_use_online else None
        _spt_metric_mode = str(
            getattr(cfg, "spt_metric_mode", "none") or "none")
        if _spt_metric_mode not in ("none", "g_r"):
            raise ValueError(
                f"SPT spt_metric_mode 只支持 none|g_r，收到 {_spt_metric_mode}")
        _spt_metric = None
        if _spt_metric_mode == "g_r" and _spt_bundle is not None:
            _bundle_valid = (
                bool(_spt_bundle.get("valid", False))
                if isinstance(_spt_bundle, dict)
                else bool(getattr(_spt_bundle, "valid", False)))
            if _bundle_valid:
                _spt_metric = (
                    _spt_bundle.get("metric", None)
                    if isinstance(_spt_bundle, dict)
                    else getattr(_spt_bundle, "metric", None))
            # 无有效非单位 G_r 时 fail-closed 走 G_r=I 退化路径（metric=None）。
        spt_out = _spt_mod(
            spt_z0, c=_txt_cross_source_i, steps=_spt_k,
            source_valid=_txt_cross_source_valid,
            target_valid=semantic_t, active_mask=None,
            z0_alt=spt_z0_alt, pgsa_bundle=_spt_bundle,
            metric=_spt_metric, metric_mode=_spt_metric_mode,
            online_stats=_spt_online_stats)
        txt_cross_z = spt_out["z_final"]
        spt_z0 = spt_out.get("z0_eff", spt_z0)
        _spt_img_out = None
        if bool(getattr(cfg, "spt_apply_img_cross", False)):
            # DEV §2.2.320：同一 SPT 路径用于 T2I（文本源 c -> 图像目标 Z）；
            # 默认关闭，不改变既有 T2I 路径。
            if _spt_input == "reader":
                _img_z0, _img_z0_alt = img_cross_z, None
            elif _spt_input == "query":
                _img_z0, _img_z0_alt = img_cross_q, None
            else:
                _img_z0, _img_z0_alt = img_cross_q, img_cross_z
            _spt_img_out = _spt_mod(
                _img_z0, c=_ti_src_t, steps=_spt_k,
                source_valid=_ti_src_t_valid, target_valid=valid_i,
                z0_alt=_img_z0_alt, pgsa_bundle=_spt_bundle,
                metric=_spt_metric, metric_mode=_spt_metric_mode,
                online_stats=_spt_online_stats)
            img_cross_z = _spt_img_out["z_final"]
            img_cross = model.image_decoder(img_cross_z, valid=valid_i)
            recon_img_cross = image_reconstruction_mse(cfg, img_cross, img)
    if _gen_point == "predictor":
        c302_cm_read_t = txt_cross_z
        c302_pred_t = model.predictor(c302_cm_read_t)
        txt_cross_z = c302_pred_t
    _dense_cross_ce = bool(getattr(cfg, "cross_text_dense_ce", False))
    # 跨模态语义对齐 CE 的目标先与 semantic_t 相交：默认排除结构/特殊 token；
    # 自重建、JEPA 与 decoder 的 query/source valid 仍保持完整序列语义。
    if _qmask_targets is not None:
        cross_ce_targets = _qmask_targets
    else:
        cross_ce_targets = (valid_t if _dense_cross_ce else replaced_txt) & semantic_t
    if getattr(cfg, "cross_text_content_only_ce", False):
        special_ids = getattr(cfg, "text_special_token_ids", ()) or ()
        if not special_ids:
            raise ValueError("content-only cross CE 需要显式 text_special_token_ids")
        special_ids = torch.tensor(
            sorted({int(x) for x in special_ids}), dtype=txt.dtype, device=txt.device)
        # C52 兼容分支：显式 content-only 时即使通用开关关闭也过滤；
        # 通用默认路径已在上方通过 semantic_t 完成同一排除。
        cross_ce_targets = cross_ce_targets & ~torch.isin(txt, special_ids)
    _cross_decoder_valid = bool(getattr(cfg, "cross_text_decoder_valid", False))
    _cross_decoder_grad_block = float(
        getattr(cfg, "cross_text_decoder_grad_block", 0.0) or 0.0)
    # DEV §2.2.90 / C331：源 token 直连 decoder（默认 off，与旧路径逐位相同）。
    _src_access = str(getattr(cfg, "cross_text_source_access", "off"))
    _ce_src, _ce_src_mask = (None, None)
    if _src_access == "append" or bool(getattr(cfg, "decoder_source_cross_attn", False)):
        # DEV §2.2.198：cross-attn 模式需要把源 token/mask 传给 TextDecoder；
        # append 模式仍走旧拼接路径（配置校验已保证两者不同时开启）。
        _ce_src, _ce_src_mask = _txt_cross_source_i, _txt_cross_source_valid
    _dra_hook_handle = None
    _dra_sink = {}
    if _dra_w > 0.0:
        _dra_sca = getattr(model.text_decoder, "source_cross_attn", None)
        if _dra_sca is None or _ce_src is None:
            raise RuntimeError(
                "decoder_region_attn_weight>0 需要 decoder source cross-attn 与 source tokens")
        if _gp_groups is not None:
            def _dra_hook(module, args, kwargs, result):
                hh = args[0] if len(args) > 0 else kwargs.get("h")
                ss = args[1] if len(args) > 1 else kwargs.get("source")
                sv = args[2] if len(args) > 2 else kwargs.get("source_valid")
                ll, ii = module.region_attention_loss(
                    hh, ss, source_valid=sv, region_groups=_gp_groups)
                _dra_sink["loss"] = ll
                _dra_sink["info"] = ii
            _dra_hook_handle = _dra_sca.register_forward_hook(
                _dra_hook, with_kwargs=True)
    _spt_fiber_on = bool(getattr(cfg, "spt_fiber_decoder_enabled", False))
    try:
        if _spt_fiber_on:
            recon_txt_cross, cross_logits, cross_ce_valid, _fiber_txt_h = (
                text_reconstruction_loss(
                    model.text_decoder, txt_cross_z, txt, pad_id,
                    source_is_text=False, valid=valid_t if _cross_decoder_valid else None,
                    loss_valid=cross_ce_targets,
                    decoder_grad_block=_cross_decoder_grad_block,
                    source_tokens=_ce_src, source_mask=_ce_src_mask,
                    decoder_h=_slot_h,
                    return_hidden=True,
                ))
        else:
            _fiber_txt_h = None
            recon_txt_cross, cross_logits, cross_ce_valid = text_reconstruction_loss(
                model.text_decoder, txt_cross_z, txt, pad_id,
                source_is_text=False, valid=valid_t if _cross_decoder_valid else None,
                loss_valid=cross_ce_targets,
                decoder_grad_block=_cross_decoder_grad_block,
                source_tokens=_ce_src, source_mask=_ce_src_mask,
                decoder_h=_slot_h,
            )
    finally:
        if _dra_hook_handle is not None:
            _dra_hook_handle.remove()
    _dra_loss_tensor = None
    _dra_info = None
    if _dra_w > 0.0:
        if "loss" in _dra_sink:
            _dra_loss_tensor = _dra_sink["loss"]
            _dra_info = _dra_sink.get("info") or {"n_terms": 0, "region_mass_mean": 0.0}
        elif _gp_groups is None:
            _dra_loss_tensor = (img_tokens.float().sum() + txt.float().sum()) * 0.0
            _dra_info = {"n_terms": 0, "region_mass_mean": 0.0}
        else:
            raise RuntimeError(
                "decoder_region_attn_weight>0 但 decoder SourceCrossAttention 未执行"
                "（检查 decoder_h/slot_h 或 grad_block 路径）")
    _cross_np_ce_val = None
    _ctnp_w = float(getattr(cfg, "cross_text_no_prompt_weight", 0.0) or 0.0)
    if _ctnp_w > 0.0 and _tcm is not None and bool(_tcm.any()):
        # DEV §2.2.330：移除 condition prompt token 后重排为无 prompt 视图，
        # 全 mask query + 图像源重建 caption 内容（对齐 CM-NP 布局）。
        _np_keep = ~_tcm
        _np_len = int(txt.size(1))
        _np_idx = torch.arange(_np_len, device=device).unsqueeze(0).expand_as(txt)
        _np_key = (~_np_keep).to(dtype=torch.long) * (_np_len + 1) + _np_idx
        _np_order = torch.argsort(_np_key, dim=1, stable=True)
        _np_txt = torch.gather(txt, 1, _np_order)
        _np_valid = torch.gather(valid_t, 1, _np_order)
        _np_sem = torch.gather(semantic_t, 1, _np_order)
        _np_sem_mask = (torch.gather(_semantic_pre, 1, _np_order)
                        if _content_mask_active else None)
        _np_q = _np_txt.masked_fill(_np_valid, mask_id)
        _np_ctx, _ = model.text_online(
            _np_q, pad_id=pad_id, semantic_mask=_np_sem_mask)
        _np_read = model.txt_from_img(
            _np_ctx, _txt_cross_source_i,
            q_valid=_np_valid, source_valid=_txt_cross_source_valid)
        recon_np, _, _ = text_reconstruction_loss(
            model.text_decoder, _np_read, _np_txt, pad_id, source_is_text=False,
            valid=_np_valid, loss_valid=_np_sem,
        )
        _cross_np_ce_val = float(recon_np.detach().float())
        recon_txt_cross = recon_txt_cross + _ctnp_w * recon_np
    if spt_on:
        # SPT aux（路径/能量/门控/恒等）；端点概率由上方 decoder CE 提供。
        from training.optin.spt_losses import spt_loss as _spt_loss
        _spt_thr = getattr(cfg, "spt_gate_residual_threshold", None)
        _spt_thr = (None if _spt_thr is None or float(_spt_thr) <= 0.0
                    else float(_spt_thr))
        _spt_comps = _spt_loss(
            spt_out, spt_z0,
            target_valid=valid_t,
            alignment_mask=cross_ce_targets,
            active_mask=None,
            gate_weight=float(getattr(cfg, "spt_gate_weight", 0.0) or 0.0),
            gate_residual_threshold=_spt_thr,
            gate_margin=float(getattr(cfg, "spt_gate_margin", 0.0) or 0.0),
            step_cost_weight=float(
                getattr(cfg, "spt_path_cost_weight", 0.0) or 0.0),
            path_energy_weight=float(
                getattr(cfg, "spt_path_energy_weight", 0.0) or 0.0),
            free_weight=float(getattr(cfg, "spt_free_weight", 0.0) or 0.0),
            stop_weight=float(getattr(cfg, "spt_stop_weight", 0.0) or 0.0),
            intermediate_weight=float(
                getattr(cfg, "spt_intermediate_weight", 0.0) or 0.0),
            id_weight=float(getattr(cfg, "spt_id_weight", 0.0) or 0.0),
            return_components=True,
            metric=_spt_metric,
        )
        _spt_ep_w = float(getattr(cfg, "spt_endpoint_weight", 0.0) or 0.0)
        spt_aux_val = (
            _spt_comps["total"] - _spt_comps["endpoint"]
            + _spt_ep_w * _spt_comps["endpoint"])
        # DEV §2.2.319：线性步长盒约束软惩罚（默认 0 完全旁路；仅 step_param=linear 时有意义）。
        _spt_box_w = float(getattr(cfg, "spt_step_box_penalty", 0.0) or 0.0)
        _spt_box_val = 0.0
        _spt_box_fn = None
        if _spt_box_w > 0.0:
            from training.optin.spt_losses import spt_step_box_penalty as _spt_box_fn
            _box = _spt_box_fn(
                spt_out["step_sizes"],
                float(getattr(cfg, "spt_step_min", 0.0)),
                float(getattr(cfg, "spt_step_max", 1.0)))
            spt_aux_val = spt_aux_val + _spt_box_w * _box
            _spt_box_val = float(_box.detach().float())
        _spt_img_stats = {}
        if _spt_img_out is not None:
            _img_ss = _spt_img_out["step_sizes"]
            _img_path_w = float(getattr(cfg, "spt_path_cost_weight", 0.0) or 0.0)
            _img_path_cost = _img_ss.sum(dim=0).mean() * _img_path_w
            _img_box_val = 0.0
            if _spt_box_fn is not None:
                _img_box = _spt_box_fn(
                    _img_ss,
                    float(getattr(cfg, "spt_step_min", 0.0)),
                    float(getattr(cfg, "spt_step_max", 1.0)))
                spt_aux_val = spt_aux_val + _spt_box_w * _img_box
                _img_box_val = float(_img_box.detach().float())
            spt_aux_val = spt_aux_val + _img_path_cost
            _spt_img_stats["spt_img_path_cost"] = float(_img_path_cost.detach().float())
            _spt_img_stats["spt_img_step_box_penalty"] = _img_box_val
            with torch.no_grad():
                _spt_img_stats["spt_img_step_mean"] = float(_img_ss.detach().float().mean())
                _spt_img_stats["spt_img_disp_rmse"] = float(
                    (_spt_img_out["z_final"].detach().float()
                     - _img_z0.detach().float()).pow(2).mean().sqrt())
        spt_stats = {
            "spt_loss": float(spt_aux_val.detach().float()),
            "spt_endpoint": float(_spt_comps["endpoint"].detach().float()),
            "spt_path_cost": float(_spt_comps["path_cost"].detach().float()),
            "spt_path_energy": float(_spt_comps["path_energy"].detach().float()),
            "spt_gate_loss": float(_spt_comps["gate"].detach().float()),
            "spt_step_box_penalty": _spt_box_val,
            **_spt_img_stats,
        }
        with torch.no_grad():
            spt_stats["spt_gate_mean"] = float(
                spt_out["gate_probs"].detach().float().mean())
            _spt_ss = spt_out["step_sizes"]
            spt_stats["spt_step_mean"] = (
                float(_spt_ss.detach().float().mean()) if _spt_ss.numel() else 0.0)
            spt_stats["spt_disp_rmse"] = float(
                (spt_out["z_final"].detach().float()
                 - spt_z0.detach().float()).pow(2).mean().sqrt())
            _spt_soft_mod = spt_out.get("soft_modulation")
            spt_stats["spt_online_stats_valid"] = float(
                bool(spt_out.get("online_stats_valid", False)))
            if _spt_soft_mod is not None and _spt_soft_mod.numel():
                spt_stats["spt_soft_mod_mean"] = float(
                    _spt_soft_mod.detach().float().mean())
                spt_stats["spt_soft_mod_min"] = float(
                    _spt_soft_mod.detach().float().min())
    # DEV §2.2.329：SPT 语义目标 z* 固定为 base，细节只在 decoder 侧 fiber 中流动。
    # 图像 fiber 目标 = 像素 patch 残差；文本 fiber 目标 = detached LM head 梯度方向
    # W^T(e_y - p_base)（hidden 空间零均值残差）。语义条件一律 detach，不写回共享 Z。
    spt_fiber_image_val = torch.zeros((), device=device)
    spt_fiber_text_val = torch.zeros((), device=device)
    _spt_fiber_stats = {}
    if _spt_fiber_on:
        if not spt_on:
            raise ValueError(
                "spt_fiber_decoder_enabled=True 需要 spt_enabled=True（SPT 语义目标 z*）")
        _fiber_img_mod = getattr(model, "spt_fiber_image", None)
        _fiber_txt_mod = getattr(model, "spt_fiber_text", None)
        if _fiber_img_mod is None or _fiber_txt_mod is None:
            raise ValueError(
                "spt_fiber_decoder_enabled=True 需要 model.spt_fiber_image/text")
        from model.optin.spt_fiber_decoder import patchify_image as _patchify
        _fiber_patch = int(getattr(cfg, "vision_patch"))
        _fiber_img_target = _patchify(
            normalize_image_target(cfg, img).detach(), _fiber_patch)
        _fiber_img_base = _patchify(img_cross.detach(), _fiber_patch)
        if _fiber_img_target.shape != _fiber_img_base.shape:
            raise ValueError(
                "图像 fiber target/base patch 形状不一致："
                f"{tuple(_fiber_img_target.shape)} vs {tuple(_fiber_img_base.shape)}")
        _fiber_img_res = _fiber_img_target - _fiber_img_base
        _fimg_w = float(getattr(cfg, "spt_fiber_image_weight", 1.0) or 0.0)
        _fimg_loss, _fimg_info = _fiber_img_mod.flow_loss(
            img_cross_z, _fiber_img_res, valid=valid_i,
            return_info=True)
        spt_fiber_image_val = _fimg_w * _fimg_loss
        _fiber_text_w = float(getattr(cfg, "spt_fiber_text_weight", 1.0) or 0.0)
        _txt_head = getattr(getattr(model, "text_decoder", None), "head", None)
        if _fiber_txt_h is None or _txt_head is None or not hasattr(_txt_head, "weight"):
            raise ValueError(
                "文本 fiber 细节流需要 text_decoder hidden 与 LM head.weight")
        _fiber_w = _txt_head.weight.detach()
        _fiber_txt_target = _fiber_txt_h.new_zeros(_fiber_txt_h.shape)
        _fiber_txt_valid = cross_ce_valid.to(device=device, dtype=torch.bool)
        if bool(_fiber_txt_valid.any()):
            _fiber_ids = txt[_fiber_txt_valid].long()
            _fiber_p = F.softmax(cross_logits.detach().float(), dim=-1)
            if int(_fiber_p.size(-1)) != int(_fiber_w.size(0)):
                raise ValueError(
                    "文本 fiber LM head 词表维与 logits 不一致："
                    f"{int(_fiber_w.size(0))} vs {int(_fiber_p.size(-1))}")
            _fiber_delta = (
                F.one_hot(_fiber_ids, int(_fiber_w.size(0))).to(_fiber_p.dtype)
                - _fiber_p)
            _fiber_txt_sel = (_fiber_delta @ _fiber_w.float()).to(
                dtype=_fiber_txt_h.dtype)
            _fiber_txt_target[_fiber_txt_valid] = _fiber_txt_sel
        _ftxt_loss, _ftxt_info = _fiber_txt_mod.flow_loss(
            txt_cross_z, _fiber_txt_target,
            valid=_fiber_txt_valid, return_info=True)
        spt_fiber_text_val = _fiber_text_w * _ftxt_loss
        _spt_fiber_stats = {
            "spt_fiber_image_valid": float(bool(valid_i.any())),
            "spt_fiber_image_loss": float(_fimg_loss.detach().float()),
            "spt_fiber_image_cfm": float(_fimg_info["cfm"].detach().float()),
            "spt_fiber_image_noncollapse": float(
                _fimg_info["noncollapse"].detach().float()),
            "spt_fiber_image_fiber_energy": float(
                _fimg_info["fiber_energy"].detach().float()),
            "spt_fiber_image_target_fiber_energy": float(
                _fimg_info["target_fiber_energy"].detach().float()),
            "spt_fiber_image_base_to_fiber_distance_sq": float(
                _fimg_info["base_to_fiber_distance_sq"].detach().float()),
            "spt_fiber_text_valid": float(bool(_fiber_txt_valid.any())),
            "spt_fiber_text_loss": float(_ftxt_loss.detach().float()),
            "spt_fiber_text_cfm": float(_ftxt_info["cfm"].detach().float()),
            "spt_fiber_text_noncollapse": float(
                _ftxt_info["noncollapse"].detach().float()),
            "spt_fiber_text_fiber_energy": float(
                _ftxt_info["fiber_energy"].detach().float()),
            "spt_fiber_text_target_fiber_energy": float(
                _ftxt_info["target_fiber_energy"].detach().float()),
            "spt_fiber_text_base_to_fiber_distance_sq": float(
                _ftxt_info["base_to_fiber_distance_sq"].detach().float()),
        }
    # DEV §2.2.333：SPT 闭式 OU 平稳高斯图像纤维头（opt-in；默认关闭）。
    # z* 与图像基座残差全部 detach，高斯 NLL 只训练纤维头参数、不写回共同 Z。
    spt_ou_fiber_image_val = torch.zeros((), device=device)
    _spt_ou_on = bool(getattr(cfg, "spt_ou_fiber_enabled", False))
    _spt_ou_stats = {}
    if _spt_ou_on:
        if not spt_on:
            raise ValueError(
                "spt_ou_fiber_enabled=True 需要 spt_enabled=True（SPT 语义目标 z*）")
        _ou_mod = getattr(model, "spt_ou_image", None)
        if _ou_mod is None:
            raise ValueError(
                "spt_ou_fiber_enabled=True 需要 model.spt_ou_image")
        from model.optin.spt_fiber_decoder import patchify_image as _ou_patchify
        _ou_patch_px = int(getattr(cfg, "vision_patch"))
        _ou_target = _ou_patchify(
            normalize_image_target(cfg, img).detach(), _ou_patch_px)
        _ou_base = _ou_patchify(img_cross.detach(), _ou_patch_px)
        if _ou_target.shape != _ou_base.shape:
            raise ValueError(
                "图像 OU fiber target/base patch 形状不一致："
                f"{tuple(_ou_target.shape)} vs {tuple(_ou_base.shape)}")
        _ou_res = _ou_target - _ou_base
        _ou_w = float(getattr(cfg, "spt_ou_fiber_image_weight", 1.0) or 0.0)
        _ou_loss, _ou_info = _ou_mod.loss(
            img_cross_z, _ou_res, valid=valid_i, return_info=True)
        spt_ou_fiber_image_val = _ou_w * _ou_loss
        _spt_ou_stats = {
            "spt_ou_fiber_image_valid": float(bool(valid_i.any())),
            "spt_ou_fiber_image_loss": float(_ou_loss.detach().float()),
            "spt_ou_fiber_image_mean_energy": float(
                _ou_info["mean_energy"].detach().float()),
            "spt_ou_fiber_image_var_mean": float(
                _ou_info["var_mean"].detach().float()),
            "spt_ou_fiber_image_logvar_std": float(
                _ou_info["logvar_std"].detach().float()),
            "spt_ou_fiber_image_target_energy": float(
                _ou_info["target_energy"].detach().float()),
            "spt_ou_fiber_image_residual_mse": float(
                _ou_info["residual_mse"].detach().float()),
            "spt_ou_fiber_image_n_valid": float(
                _ou_info["n_valid"]),
        }
    _pmpr_w = float(getattr(cfg, "pooled_mean_pr_weight", 0.0) or 0.0)
    _mbar_enabled = bool(getattr(getattr(model, "memory_bank", None), "enabled", False))
    _need_sequence_state = (
        full_diagnostics or (model.training and _mbar_enabled))
    seq_i = seq_t = None
    if _need_sequence_state:
        with torch.no_grad():
            seq_i = token_within_between(img_tokens, valid_i)
            seq_t = token_within_between(txt_tokens, semantic_t)
    # token 序列 Z 的 M̄ 观测：图像使用全部有效行，文本只选择 valid；返回高阶
    # 有效位，供谱势/escape/higher 共用同一次 observe，避免重复前向与重复矩。
    n_tok_i, mu_tok_i, C_tok_i, _, M4_tok_i, hv_tok_i = observe_valid_rows(
        model, "image", "token", img_tokens, valid_i, sequence_decomp=seq_i)
    n_tok_t, mu_tok_t, C_tok_t, _, M4_tok_t, hv_tok_t = observe_valid_rows(
        model, "text", "token", txt_tokens, semantic_t, sequence_decomp=seq_t)
    # Recorder inputs are attached after the actual spectral gate is known.
    # Storing them here does not alter any loss or M-bar observation.

    # C103：每条有效序列只产生一个 masked mean。历史行在之前 microbatch
    # backward 前 detach；当前块保留梯度，并在计算后才加入历史。
    stats = {}
    if _smi_stats:
        stats.update(_smi_stats)
    if _tcomp_ce_val is not None:
        stats["text_comp_ce"] = _tcomp_ce_val
        stats["text_comp_suffix_tokens"] = _tcomp_tok_val
    if _gtcomp_ce_val is not None:
        stats["grounded_text_comp_ce"] = _gtcomp_ce_val
        stats["grounded_text_comp_suffix_tokens"] = _gtcomp_tok_val
    if _gp_ce_val is not None:
        stats["grounded_phrase_ce"] = _gp_ce_val
        stats["grounded_phrase_target_tokens"] = float(_gp_target_count)
    if _gra_info is not None and _gra_w > 0.0:
        stats["grounded_region_attn_loss"] = float(
            (_gra_loss_tensor.detach().float()
             if _gra_loss_tensor is not None else 0.0))
        stats["grounded_region_attn_terms"] = float(_gra_info.get("n_terms", 0))
        stats["grounded_region_attn_region_mass_mean"] = float(
            _gra_info.get("region_mass_mean", 0.0))
        stats["grounded_region_attn_weight"] = _gra_w
    if _dra_info is not None and _dra_w > 0.0:
        stats["decoder_region_attn_loss"] = float(
            (_dra_loss_tensor.detach().float()
             if _dra_loss_tensor is not None else 0.0))
        stats["decoder_region_attn_terms"] = float(_dra_info.get("n_terms", 0))
        stats["decoder_region_attn_region_mass_mean"] = float(
            _dra_info.get("region_mass_mean", 0.0))
        stats["decoder_region_attn_weight"] = _dra_w
    if _tcm is not None and full_diagnostics:
        _cond_tokens = _tcm.sum()
        _valid_tokens = _sem_valid_pre.sum().clamp_min(1)
        stats["condition_tokens"] = float(_cond_tokens.detach().float())
        stats["condition_mask_frac"] = float(
            (_cond_tokens.to(dtype=torch.float32)
             / _valid_tokens.to(dtype=torch.float32)).detach().float())
        stats["cross_text_condition_preserved"] = int(bool(_cond_preserve))
    if _mdrop_p > 0.0:
        stats["modality_dropout_prob"] = _mdrop_p
        stats["modality_drop_txt_src"] = _mdrop_t_ti
        stats["modality_drop_txt_src_zero"] = _mdrop_t_ti_z
        stats["modality_drop_txt_src_query_only"] = _mdrop_t_ti_q
        stats["modality_drop_img_src"] = _mdrop_i_it
        stats["modality_drop_img_src_zero"] = _mdrop_i_it_z
        stats["modality_drop_img_src_query_only"] = _mdrop_i_it_q
    if spt_stats:
        stats.update(spt_stats)
    if _spt_fiber_stats:
        stats.update(_spt_fiber_stats)
    if _spt_ou_stats:
        stats.update(_spt_ou_stats)
    if pgsa_stats:
        stats.update(pgsa_stats)
    if _jepa_unc_diag:
        stats.update(_jepa_unc_diag)
    # §2.2.106：谱带地板的诊断（只在开启时由 ImageEncoder 写入；此处透传入 stats）。
    _floor_info = getattr(
        getattr(model, "image_online", None), "last_spectral_floor_info", None)
    if diagnostics and _floor_info:
        for _k, _v in _floor_info.items():
            if isinstance(_v, bool):
                stats[f"token_spectral_floor_{_k}"] = int(_v)
            elif isinstance(_v, (int, float)):
                stats[f"token_spectral_floor_{_k}"] = float(_v)
    pooled_mean_pr = torch.zeros((), device=device)
    pmpr_info = {"image": {"g": 0, "r": 0, "valid": False},
                 "text": {"g": 0, "r": 0, "valid": False}}
    if _pmpr_w > 0.0 and (model.training or full_diagnostics):
        pmpr_terms = []
        for mod, tokens, valid in (
                ("image", img_tokens, valid_i), ("text", txt_tokens, semantic_t)):
            # fp32 累加有效 token，再求均值；与 M̄ 的精度边界一致。
            weights = valid.unsqueeze(-1).to(dtype=torch.float32)
            means = ((tokens.float() * weights).sum(dim=1)
                     / weights.sum(dim=1).clamp_min(1.0))
            keep = valid.any(dim=1)
            current = means[keep]
            step_value = None if step is None else int(step)
            fifo = model.sequence_mean_memory
            if model.training and step is None and fifo.enabled:
                raise ValueError("C127 FIFO 训练前向必须提供整数 optimizer step")
            is_training = bool(getattr(model, "training", False))
            prefix_blocks = model._pooled_mean_pr_rows[mod] if is_training else []
            committed = []
            if fifo.enabled:
                if not fifo.row_dim:
                    fifo.row_dim = int(current.size(1))
                elif fifo.row_dim != int(current.size(1)):
                    raise ValueError(
                        f"FIFO {mod} row dim {current.size(1)} != {fifo.row_dim}")
                # Forward-only/eval must not age-evict persistent training state.
                fresh = fifo.fresh_rows(mod, step_value, mutate=model.training)
                if fresh:
                    committed = [torch.cat(fresh, dim=0).to(
                        device=device, dtype=torch.float32)]
            memory_g_available = sum(int(row.size(0)) for row in committed)
            prefix_g = sum(int(row.size(0)) for row in prefix_blocks)
            history = committed + prefix_blocks
            current_k = int(current.size(0))
            history_limit = None
            if fifo.enabled:
                from model.optin.sequence_mean_bank import trailing_history
                # G≤C whenever the connected current block K≤C.  If K>C we
                # keep all current rows (never split/drop them) and record the
                # resulting capacity overflow instead of pretending G≤C.
                history_limit = max(0, fifo.capacity - current_k)
                history = trailing_history(
                    history, history_limit, device=current.device)
            history_g_used = sum(int(row.size(0)) for row in history)
            prefix_g_used = min(prefix_g, history_g_used)
            memory_g_used = history_g_used - prefix_g_used
            _ema_beta = float(getattr(cfg, "pooled_mean_pr_ema_beta", 0.0) or 0.0)
            if _ema_beta > 0.0 and getattr(model, "_pmpr_ema", None) is not None:
                from training.optin.losses import ema_pooled_mean_pr_term
                term, info, _ema_state = ema_pooled_mean_pr_term(
                    model._pmpr_ema.get(mod), current, _ema_beta,
                    eps=float(getattr(cfg, "pooled_mean_pr_eps", 1e-12)),
                    r_cap=(int(getattr(cfg, "pooled_mean_pr_target_r", 0) or 0)
                           or None))
                model._pmpr_ema[mod] = _ema_state
            else:
                from training.optin.losses import pooled_mean_pr_term
                term, info = pooled_mean_pr_term(
                    history, current,
                    eps=float(getattr(cfg, "pooled_mean_pr_eps", 1e-12)),
                    r_cap=(int(getattr(cfg, "pooled_mean_pr_target_r", 0) or 0)
                           or None))
            pmpr_terms.append(term)
            pmpr_info[mod] = info
            info["memory_g_available"] = memory_g_available
            info["memory_g"] = memory_g_used
            info["history_g"] = history_g_used
            info["step_prefix_g"] = prefix_g_used
            info["step_prefix_g_available"] = prefix_g
            info["history_limit"] = history_limit
            info["capacity_overflow"] = max(
                0, current_k + history_g_used - fifo.capacity) if fifo.enabled else 0
            if current.size(0) and is_training:
                detached = current.detach()
                model._pooled_mean_pr_rows[mod].append(detached)
                if fifo.enabled:
                    # Stay on device until optimizer.step(); commit transfers
                    # each completed block once and then clears pending.
                    model._sequence_mean_pending[mod].append(detached)
        if model.training:
            # 2026-12-15：可选单侧守卫。对称平均会让文本侧的高 PR 掩盖图像侧
            # 塌缩（本会话 α=1 锥臂：图像 PR/d .028、文本 .117），故允许只约束
            # 图像侧；默认 both 与旧路径逐位相同。
            _pmpr_side = str(getattr(cfg, "pooled_mean_pr_side", "both") or "both")
            if _pmpr_side == "image":
                pooled_mean_pr = pmpr_terms[0]
            elif _pmpr_side == "text":
                pooled_mean_pr = pmpr_terms[1]
            else:
                pooled_mean_pr = 0.5 * (pmpr_terms[0] + pmpr_terms[1])
        if full_diagnostics:
            for mod, info in pmpr_info.items():
                stats[f"pooled_mean_pr_g_{mod}"] = info["g"]
                stats[f"pooled_mean_pr_memory_g_{mod}"] = info.get("memory_g", 0)
                stats[f"pooled_mean_pr_memory_g_available_{mod}"] = info.get(
                    "memory_g_available", 0)
                stats[f"pooled_mean_pr_step_prefix_g_{mod}"] = info.get("step_prefix_g", 0)
                history_limit = info.get("history_limit")
                stats[f"pooled_mean_pr_history_limit_{mod}"] = (
                    -1 if history_limit is None else history_limit)
                stats[f"pooled_mean_pr_capacity_overflow_{mod}"] = info.get(
                    "capacity_overflow", 0)
                reason_code = {
                    "TARGET_VALID": 0, "INVALID_G_LT_2": 1,
                    "INVALID_RANK_CAP": 2, "INVALID_ZERO_TRACE": 3,
                    "INVALID_NONFINITE": 4, "INVALID_EMPTY_CURRENT": 5,
                }.get(info.get("reason"), 99)
                stats[f"pooled_mean_pr_reason_code_{mod}"] = reason_code
                oldest_age = (
                    model.sequence_mean_memory.last_oldest_age[mod]
                    if model.sequence_mean_memory.enabled and is_training else
                    model.sequence_mean_memory.last_read_oldest_age[mod]
                    if model.sequence_mean_memory.enabled else None)
                if oldest_age is not None:
                    stats[f"pooled_mean_pr_oldest_age_{mod}"] = oldest_age
                if fifo.enabled and is_training:
                    # Age eviction occurs before each microbatch; this is the
                    # last microbatch's count, not a whole-step sum.  Capacity
                    # eviction happens at commit and is added by train loop.
                    stats[f"pooled_mean_pr_age_evicted_last_{mod}"] = int(
                        fifo.last_age_evicted[mod])
                # EMA 分支没有窗口的 q_alg 概念，用 n_eff-1 的秩上限代替（缺失时 0）。
                stats[f"pooled_mean_pr_q_alg_{mod}"] = info.get(
                    "q_alg", info.get("n_eff") or 0.0)
                stats[f"pooled_mean_pr_r_{mod}"] = info["r"]
                stats[f"pooled_mean_pr_valid_{mod}"] = int(info["valid"])
                if info["pr"] is not None:
                    stats[f"pooled_mean_pr_value_{mod}"] = info["pr"]
                if info["trace"] is not None:
                    stats[f"pooled_mean_pr_trace_{mod}"] = info["trace"]

    # C609/C611：encoder 共训反塌缩守卫（带条件默认）。默认 auto 只在 CE/源训练
    # 共训 encoder（jepa/recon 主项关闭）时生效，不改变 JEPA 主训练损失与日志。
    _ct_guard = co_train_guard_enabled(cfg)
    _ct_window_w = float(getattr(cfg, "co_train_window_pr_weight", 100.0) or 0.0)
    _ct_mean_w = float(getattr(cfg, "co_train_mean_pr_weight", 100.0) or 0.0)
    co_train_window_pr = torch.zeros((), device=device)
    co_train_mean_pr = torch.zeros((), device=device)
    co_train_info = {"active": False,
                     "window": {"valid": False, "pr": None, "r": 0, "n": 0, "g": 0},
                     "mean": {"valid": False, "pr": None, "r": 0, "g": 0}}
    if _ct_guard:
        (co_train_window_pr, _ctw_info, co_train_mean_pr, _ctm_info,
         _ct_active) = co_train_guard_terms(model, img_tokens, valid_i, cfg, device)
        co_train_info = {"active": bool(_ct_active), "window": _ctw_info, "mean": _ctm_info}
        if bool(_ct_active) and full_diagnostics:
            stats["co_train_guard_active"] = 1.0
            stats["co_train_window_pr_r"] = int(_ctw_info.get("r") or 0)
            stats["co_train_window_pr_n"] = int(_ctw_info.get("n") or 0)
            stats["co_train_window_pr_g"] = int(_ctw_info.get("g") or 0)
            if _ctw_info.get("n_eff") is not None:
                stats["co_train_window_n_eff"] = float(_ctw_info["n_eff"])
            if _ctw_info.get("pr") is not None:
                stats["co_train_window_pr_over_d"] = (
                    float(_ctw_info["pr"]) / max(int(cfg.dim), 1))
            stats["co_train_mean_pr_r"] = int(_ctm_info.get("r") or 0)
            stats["co_train_mean_pr_g"] = int(_ctm_info.get("g") or 0)
            if _ctm_info.get("n_eff") is not None:
                stats["co_train_mean_n_eff"] = float(_ctm_info["n_eff"])
            if _ctm_info.get("pr") is not None:
                stats["co_train_mean_pr_over_d"] = (
                    float(_ctm_info["pr"]) / max(int(cfg.dim), 1))

    if full_diagnostics:
        with torch.no_grad():
            var_i = var_from_moments(n_tok_i, C_tok_i) * (n_tok_i > 0).to(C_tok_i.dtype)
            var_t = var_from_moments(n_tok_t, C_tok_t) * (n_tok_t > 0).to(C_tok_t.dtype)
            cov_i = cov_from_moments(n_tok_i, C_tok_i) * (n_tok_i > 0).to(C_tok_i.dtype)
            cov_t = cov_from_moments(n_tok_t, C_tok_t) * (n_tok_t > 0).to(C_tok_t.dtype)
    else:
        var_i = var_t = cov_i = cov_t = torch.zeros((), device=device)
    token_spectral = torch.zeros((), device=device)
    token_trace = torch.zeros((), device=device)
    native_pool_loss = torch.zeros((), device=device)
    native_pool_info = {"valid": False, "image_cos": None, "text_cos": None}
    np_pairs = {}
    pooled_rows = None
    if _np_w > 0.0 or _np_rw > 0.0:
        teachers = getattr(model, "_native_pool_teachers", None) or {}
        # §2.2.28 item 6：C42/C43 必须复用样本级读出，否则 attention query
        # 收不到任何稠密教师梯度；sample_pool_kind=mean 时与旧行为逐位等价。
        pool_i = sample_pooled(model, img_tokens, valid_i)
        pool_t = sample_pooled(model, txt_tokens, semantic_t)
        # DEV §2.2.172 代码事实：上面的 img_tokens/txt_tokens 已由干净输入算出，
        # img_ctx/txt_ctx 才是 masked-context 前向；因此默认 NP/NCE pooled 行已经是
        # clean 性能点，并非 JEPA 的 mask token 上下文。本开关只用于历史 C562u 冗余
        # 对照：再做一次 clean 前向并替换 pooled 行，不是 masked→unmasked 修复。
        # 若未来检验真正的性能点消融，应显式选择 img_ctx/txt_ctx，而非复用本开关语义。
        pooled_rows = {"image": pool_i, "text": pool_t}
        _nm = None
        if (bool(getattr(cfg, "pooled_unmasked_tap", False))
                and model.training):
            _nm_i, _nm_vi = model.image_online(img)
            _nm_t, _nm_vt = model.text_online(txt, pad_id=pad_id)
            pool_i = sample_pooled(model, _nm_i, _nm_vi)
            pool_t = sample_pooled(model, _nm_t, _nm_vt)
            pooled_rows = {"image": pool_i, "text": pool_t}
            _nm = (_nm_i, _nm_vi, _nm_t, _nm_vt)
        paired_active = valid_i.any(dim=1) & semantic_t.any(dim=1)
        # C228：valid-mask 文本 pooler 的原生配对远弱于固定长度 no-mask 读出。
        # learned 路径保持旧行为（残差项用 valid-mask、直接项可 no-mask）。
        _np_text_teacher = teachers["text"]
        proj_i = model.native_pool_image(pool_i.float())
        proj_t = model.native_pool_text(pool_t.float())
        np_pairs = {
            "image": (pool_i, proj_i, teachers["image"].detach().float(),
                      paired_active),
            "text": (pool_t, proj_t, _np_text_teacher.detach().float(),
                     paired_active),
        }
    if _np_w > 0.0:
        direct_text_teacher = teachers.get("text_last_nomask", teachers["text"])
        native_pool_loss, native_pool_info = native_pool_cosine_from_pooled(
            pool_i, pool_t, teachers["image"], direct_text_teacher,
            model.native_pool_image, model.native_pool_text,
            valid=valid_i.any(dim=1) & semantic_t.any(dim=1),
            eps=float(getattr(cfg, "native_pool_distill_eps", 1e-12)))
    native_token_loss = torch.zeros((), device=device)
    native_token_info = {}
    if _nt_w > 0.0:
        teachers = getattr(model, "_native_pool_teachers", None) or {}
        native_token_loss, native_token_info = native_token_cosine_loss(
            img_tokens, valid_i, txt_tokens, valid_t,
            teachers["image_tokens"], teachers["text_tokens"],
            model.native_pool_image, model.native_pool_text,
            eps=float(getattr(cfg, "native_pool_distill_eps", 1e-12)))
    native_pool_residual_loss = torch.zeros((), device=device)
    np_residual_info = {}
    if _np_rw > 0.0 and np_pairs:
        eps = float(getattr(cfg, "native_pool_distill_eps", 1e-12))
        terms = []
        for mod, (pooled, projected, teacher, row_valid) in np_pairs.items():
            active = row_valid
            if bool(active.any()):
                term, info = native_pool_residual_term(
                    projected[active], teacher[active],
                    getattr(model, f"np_proj_mean_{mod}"),
                    getattr(model, f"np_teacher_mean_{mod}"),
                    getattr(model, f"np_mean_initialized_{mod}"), eps=eps)
            else:
                term = projected.sum() * 0.0
                info = {"valid": False, "cos": None, "raw": term.detach()}
            terms.append(term)
            np_residual_info[mod] = info
            if model.training:
                # pending 在每个 optimizer step 开始清空；这里累积的是 detach
                # 当前 microbatch 的 sum/count，step 末才做一次 EMA 提交。
                z_sum = pooled.detach().float()[active].sum(dim=0)
                p_sum = projected.detach().float()[active].sum(dim=0)
                t_sum = teacher.detach().float()[active].sum(dim=0)
                count = active.sum().float().reshape(())
                pending = model._native_pool_pending
                if mod in pending:
                    old = pending[mod]
                    pending[mod] = tuple(a + b for a, b in zip(
                        old, (z_sum, p_sum, t_sum, count)))
                else:
                    pending[mod] = (z_sum, p_sum, t_sum, count)
        native_pool_residual_loss = 0.5 * sum(terms)
    # —— DEV §2.2.155：流式最小二乘帧（默认关闭）——
    pooled_frame = torch.zeros((), device=device)
    pf_info = {"valid": False}
    _pf_stream = bool(getattr(cfg, "pooled_stream_frame", False))
    if _pf_stream and model.training:
        _pf = getattr(model, "pooled_frame", None)
        if _pf is None:
            raise RuntimeError("pooled_frame 配置打开但模型未创建 pooled_frame")
        _pf_i = masked_token_mean(img_tokens, valid_i)
        _pf_t = masked_token_mean(txt_tokens, semantic_t)
        _pf_use = valid_i.any(dim=1) & semantic_t.any(dim=1)
        if bool(_pf_use.any()):
            _observe = getattr(_pf, "observe", None)
            if _observe is None:
                raise RuntimeError("pooled_stream_frame 要求 StreamingPooledFrame")
            _observe(_pf_t[_pf_use], _pf_i[_pf_use])
            pf_info = {"valid": True, "rows": int(_pf_use.sum()), "stream": True}
    if (_np_w > 0.0 or _np_rw > 0.0 or _nt_w > 0.0 or _tgt_w > 0.0) and full_diagnostics:
        if _np_w > 0.0 or _np_rw > 0.0:
            stats["native_pool_valid"] = int(native_pool_info["valid"])
            if native_pool_info["image_cos"] is not None:
                stats["native_pool_img_cos"] = native_pool_info["image_cos"]
                stats["native_pool_txt_cos"] = native_pool_info["text_cos"]
        for mod, info in native_token_info.items():
            stats[f"native_token_valid_{mod}"] = int(bool(info["valid"]))
            stats[f"native_token_rows_{mod}"] = info["rows"]
            if info["cos"] is not None:
                stats[f"native_token_cos_{mod}"] = info["cos"]
        for mod, info in np_residual_info.items():
            stats[f"native_residual_valid_{mod}"] = int(bool(info["valid"]))
            stats[f"native_residual_raw_{mod}"] = float(info["raw"])
            if info["cos"] is not None:
                stats[f"native_residual_cos_{mod}"] = info["cos"]
        if _tgt_w > 0.0 and global_i is not None:
            stats["teacher_global_norm_img"] = float(
                global_i.norm(dim=-1).mean())
            stats["teacher_global_norm_txt"] = float(
                global_t.norm(dim=-1).mean())
            _gp = valid_i.any(dim=1) & semantic_t.any(dim=1)
            if bool(_gp.any()):
                stats["teacher_global_pair_cos"] = float(F.cosine_similarity(
                    global_i[_gp], global_t[_gp], dim=-1).mean())
    # —— P1：样本级对比头 + B=1 FIFO 队列 / 当前窗口反塌缩（math/active.md §2.2.18）——
    sample_contrast = torch.zeros((), device=device)
    sample_info = {}
    _sc_w = float(getattr(cfg, "sample_contrast_weight", 0.0) or 0.0)
    if _sc_w > 0.0 and model.training:
        if getattr(model, "sample_contrast", None) is None:
            raise ValueError("sample_contrast_weight>0 需要 sample_contrast 头")
        _use_teacher_global = bool(getattr(
            cfg, "sample_contrast_use_teacher_global", False))
        if _tgt_w > 0.0 and global_i is not None and _use_teacher_global:
            # §2.2.30：显式 opt-in 时可直接使用确定性教师全局 token；默认关闭，
            # 让学生 Z 接收 InfoNCE/source-margin 梯度并作为条件记忆行。
            pool_i, pool_t = global_i, global_t
        else:
            pool_i = sample_pooled(model, img_tokens, valid_i)
            pool_t = sample_pooled(model, txt_tokens, semantic_t)
        paired = valid_i.any(dim=1) & semantic_t.any(dim=1)
        _auto_ctx = (torch.autocast(device_type=device.type, enabled=False)
                     if device.type in ("cuda", "cpu") else nullcontext())
        _key_source = str(getattr(cfg, "sample_contrast_key_source", "online"))
        with _auto_ctx:
            if _key_source == "target":
                if _tgt_w > 0.0 and global_i is not None:
                    # 教师 pooler 对 online/target 相同（冻结塔），key 与 query 同源。
                    target_pool_i, target_pool_t = global_i, global_t
                else:
                    target_pool_i = sample_pooled(model, img_tgt, img_tgt_valid)
                    target_pool_t = sample_pooled(model, txt_tgt, txt_tgt_valid)
                (sample_contrast, _, sample_info,
                 _pending_i, _pending_t) = target_key_contrast_loss(
                    getattr(model, "sample_contrast", None), pool_i, pool_t,
                    target_pool_i, target_pool_t, paired,
                    model.sample_queue_image, model.sample_queue_text,
                    temperature=float(getattr(cfg, "sample_contrast_temperature", 0.07)),
                    bias=float(getattr(cfg, "sample_contrast_bias", -10.0)),
                    min_queue=int(getattr(cfg, "sample_contrast_min_queue", 32)),
                    loss_mode=str(getattr(cfg, "sample_contrast_loss", "infonce")))
                if _pending_i.numel():
                    model._sample_pending["image"].append(_pending_i)
                if _pending_t.numel():
                    model._sample_pending["text"].append(_pending_t)
            elif _key_source == "online":
                (sample_contrast, _, sample_info,
                 _pending_i, _pending_t) = sample_level_losses(
                    getattr(model, "sample_contrast", None), pool_i, pool_t, paired,
                    model.sample_queue_image, model.sample_queue_text,
                    contrast_weight=_sc_w, anti_weight=0.0,
                    temperature=float(getattr(cfg, "sample_contrast_temperature", 0.07)),
                    bias=float(getattr(cfg, "sample_contrast_bias", -10.0)),
                    min_queue=int(getattr(cfg, "sample_contrast_min_queue", 32)),
                    var_gamma=1.0, cov_weight=0.0, min_count=32, eps=1e-6,
                    loss_mode=str(getattr(cfg, "sample_contrast_loss", "infonce")))
                if _pending_i.numel():
                    model._sample_pending["image"].append(_pending_i)
                if _pending_t.numel():
                    model._sample_pending["text"].append(_pending_t)
            else:
                raise ValueError(
                    f"sample_contrast_key_source 只支持 online|target，收到 {_key_source}")
        if full_diagnostics and sample_info:
            stats["sample_contrast_valid"] = int(sample_info["contrast_valid"])
            stats["sample_contrast_n_query"] = int(sample_info["contrast_n_query"])
            stats["sample_contrast_n_key"] = int(sample_info["contrast_n_key"])
            stats["sample_queue_image"] = int(sample_info["queue_image"])
            stats["sample_queue_text"] = int(sample_info["queue_text"])
            stats["sample_global_pairs"] = int(sample_info["n_global_pairs"])
            stats["sample_local_pairs"] = int(sample_info["n_local_pairs"])
            stats["sample_contrast_center"] = int(
                bool(sample_info.get("center", False)))
            stats["sample_contrast_anti_valid"] = int(
                sample_info["anti_valid"])
            if sample_info.get("center", False):
                stats["sample_contrast_center_norm_image"] = \
                    sample_info["center_image_norm"]
                stats["sample_contrast_center_norm_text"] = \
                    sample_info["center_text_norm"]
            if sample_info["contrast_valid"]:
                stats["sample_contrast_pos_logit"] = sample_info["contrast_pos_logit"]
                stats["sample_contrast_neg_logit"] = sample_info["contrast_neg_logit"]
    escape_loss = torch.zeros((), device=device)
    align_higher = torch.zeros((), device=device)
    if full_diagnostics:
        stats["cross_txt_ce_tokens_last_microbatch"] = int(
            cross_ce_valid.sum().detach().cpu())
        stats["semantic_text_tokens_last_microbatch"] = int(
            semantic_t.sum().detach().cpu())
        stats["semantic_text_excluded_tokens_last_microbatch"] = int(
            (valid_t & ~semantic_t).sum().detach().cpu())
        stats["cross_txt_dense_ce"] = int(_dense_cross_ce)
        stats["cross_txt_content_only_ce"] = int(
            bool(getattr(cfg, "cross_text_content_only_ce", False)))
        if _cross_np_ce_val is not None:
            stats["cross_txt_no_prompt_ce"] = _cross_np_ce_val
    _esc_w = float(getattr(cfg, "escape_loss_weight", 0.0) or 0.0)
    _higher_w = float(getattr(cfg, "higher_order_weight", 0.0) or 0.0)
    _spec_kind = str(getattr(cfg, "spectral_reg", "none") or "none")
    _tok_spec_w = float(getattr(cfg, "token_spectral_weight", 0.0) or 0.0)
    _trace_w = float(getattr(cfg, "token_trace_weight", 0.0) or 0.0)
    # —— 主干 SSM 选择性扫描谱正则 L_spec（math.md §3.7.4）：软推 Ā=exp(ΔA) 上界远离 1 ——
    #    各 SelectiveSSMBlock 在 forward 时把本层 mean(relu(Ā-(1-γ))²) 存入 .spec_loss；这里聚合。
    #    weight==0 时保持 0，逐字等价旧行为；ssm_selective=False 时无该模块 → 0。
    #    冻结的目标编码器其 spec_loss 不带梯度，求和后只贡献常数（不影响训练梯度）。
    _ssm_spec_w = float(getattr(cfg, "ssm_spec_weight", 0.0) or 0.0)
    ssm_spec = torch.zeros((), device=device)
    if _ssm_spec_w > 0.0:
        from model.encoder import SelectiveSSMBlock
        _specs = [b.spec_loss for b in model.modules()
                  if isinstance(b, SelectiveSSMBlock) and b.spec_loss is not None]
        if _specs:
            ssm_spec = torch.stack(_specs).mean()
    token_between = seq_i if full_diagnostics else None
    if full_diagnostics:
        # 当前 microbatch 的局部分解只作对照；跨 microbatch/DDP 的证据从
        # memory_bank 的 window/EMA 查询，不能把局部 G 当成窗口序列数。
        token_between = {"image": seq_i, "text": seq_t}
    # —— token M̄ 反塌缩：谱势、escape、高阶共用同一次 observe ——
    # 只使用 token_spectral_weight；旧 spectral_weight 已随 align 投影空间删除。
    _token_spec_effective_w = _tok_spec_w
    if _token_spec_effective_w > 0.0 and _spec_kind != "none":
        _spec_eps = float(getattr(cfg, "spectral_eps", 1e-6))
        _tsp_i = spectral_from_moments(n_tok_i, C_tok_i, _spec_kind, eps=_spec_eps)
        _tsp_t = spectral_from_moments(n_tok_t, C_tok_t, _spec_kind, eps=_spec_eps)
        if bool(getattr(cfg, "token_spectral_pac_ungated", False)):
            # C139: preserve Adapt-M5 lambda, use equal 1/2 modality
            # coefficients.  This does not affect any other escale/adapt_avg
            # term or the optimizer schedule.
            if getattr(cfg, "adapt_gate_enabled", False):
                token_spectral = 0.5 * (lam_i * _tsp_i + lam_t * _tsp_t)
            else:
                token_spectral = 0.5 * (_tsp_i + _tsp_t)
            if full_diagnostics:
                stats["token_spectral_pac_ungated"] = 1
                stats["token_spectral_gate_img"] = 0.5
                stats["token_spectral_gate_txt"] = 0.5
        else:
            token_spectral = escale(_tsp_i, _tsp_t)
            if full_diagnostics:
                stats["token_spectral_pac_ungated"] = 0
                stats["token_spectral_gate_img"] = float(image_gate)
                stats["token_spectral_gate_txt"] = float(text_gate)

    if _trace_w > 0.0:
        token_trace = escale(
            excess_trace_energy_from_moments(n_tok_i, C_tok_i),
            excess_trace_energy_from_moments(n_tok_t, C_tok_t),
        )

    if _esc_w > 0.0:
        tau = float(getattr(cfg, "escape_loss_tau", 1.0) or 1.0)
        _esc_i = var_from_moments(n_tok_i, C_tok_i, tau=tau) * (n_tok_i >= 2.0)
        _esc_t = var_from_moments(n_tok_t, C_tok_t, tau=tau) * (n_tok_t >= 2.0)
        escape_loss = adapt_avg(_esc_i, _esc_t)

    if _higher_w > 0.0:
        _h_mode = str(getattr(cfg, "higher_order_target_mode", "plug_in"))
        _h_gate = bool(getattr(cfg, "higher_order_joint_gate", False))
        _target_i, _h_ok_i, _h_reason_i = higher_order_target(n_tok_i, _h_mode)
        _target_t, _h_ok_t, _h_reason_t = higher_order_target(n_tok_t, _h_mode)
        _ah_i = higher_order_from_moments(
            n_tok_i, M4_tok_i, valid=hv_tok_i, target=_target_i, joint_gate=_h_gate)
        _ah_t = higher_order_from_moments(
            n_tok_t, M4_tok_t, valid=hv_tok_t, target=_target_t, joint_gate=_h_gate)
        align_higher = adapt_avg(_ah_i, _ah_t)
        if full_diagnostics:
            stats["higher_order_target_img"] = _target_i
            stats["higher_order_target_txt"] = _target_t
            stats["higher_order_joint_valid_img"] = int(_h_ok_i)
            stats["higher_order_joint_valid_txt"] = int(_h_ok_t)
            stats["higher_order_gate_img"] = (
                0.0 if _h_gate and not _h_ok_i else float(hv_tok_i.detach().cpu()))
            stats["higher_order_gate_txt"] = (
                0.0 if _h_gate and not _h_ok_t else float(hv_tok_t.detach().cpu()))
            stats["higher_order_reason_img"] = _h_reason_i
            stats["higher_order_reason_txt"] = _h_reason_t

    # —— 冻结锚点 Gram：只由权重和 anchor 是否存在决定，不再要求 dinov3 ——
    gram_i = gram_t = torch.zeros((), device=device)
    if (float(getattr(cfg, "gram_anchor_weight", 0.0) or 0.0) > 0.0
            and img_anchor is not None and txt_anchor is not None):
        gram_i = gram_anchor_loss(
            img_tokens, img_anchor, cfg.gram_max_tokens, valid=valid_i)
        gram_t = gram_anchor_loss(
            txt_tokens, txt_anchor, cfg.gram_max_tokens, valid=semantic_t)
    token_anchor_i = token_anchor_t = torch.zeros((), device=device)
    if _token_anchor_w > 0.0:
        if img_anchor is None or txt_anchor is None:
            raise ValueError("token_anchor_weight>0 需要有效冻结 anchor 前向")
        token_anchor_i = frozen_token_anchor_loss(img_tokens, img_anchor, valid_i)
        token_anchor_t = frozen_token_anchor_loss(txt_tokens, txt_anchor, semantic_t)

    # C78：与 C16 同一 frontend.norm 捕获点，但使用 C8 的非尺度不变、
    # 锚能量归一化平方残差；不与最终 Z 的 C8 项合并或再次模态门控。
    front_anchor_loss_i = front_anchor_loss_t = torch.zeros((), device=device)
    front_anchor_info = {"img": {}, "txt": {}}
    if _front_anchor_w > 0.0:
        if front_online_t is None or front_anchor_t is None:
            raise ValueError("C78 文本项需要同次在线/anchor frontend 输出")
        front_anchor_loss_t, front_anchor_info["txt"] = centered_anchor_normalized_loss(
            front_online_t, front_anchor_t, semantic_t,
            min_energy=float(getattr(cfg, "token_center_anchor_min_energy", 0.01)))

    center_anchor_i = center_anchor_t = torch.zeros((), device=device)
    center_anchor_info = {"img": {}, "txt": {}}
    if _center_anchor_w > 0.0:
        if img_anchor is None or txt_anchor is None:
            raise ValueError("token_center_anchor_weight>0 需要有效冻结 anchor 前向")
        _ca_min_e = float(getattr(cfg, "token_center_anchor_min_energy", 0.01))
        center_anchor_i, center_anchor_info["img"] = centered_anchor_normalized_loss(
            img_tokens, img_anchor, valid_i, min_energy=_ca_min_e)
        center_anchor_t, center_anchor_info["txt"] = centered_anchor_normalized_loss(
            txt_tokens, txt_anchor, semantic_t, min_energy=_ca_min_e)

    # 交叉掩码：复用共同 Z reader，不要求图文等长；目标为 stop-gradient target Z。
    cross_pred_i = torch.zeros((), device=device)
    cross_pred_t = torch.zeros((), device=device)
    cp_layered_raw = torch.zeros((), device=device)
    cp_layer_info = None
    cp_norm_mode = str(getattr(cfg, "cross_pred_normalization", "legacy"))
    pred_i = pred_t = None
    img_drop_query = txt_drop_query = False
    cm_target_valid_i = torch.zeros_like(valid_i, dtype=torch.bool)
    cm_target_valid_t = torch.zeros_like(valid_t, dtype=torch.bool)
    cm_valid_i = valid_i
    cm_valid_t = valid_t
    # good-view 目标的实际 valid；未开启时与 cm_target_valid 同步。
    cp_tgt_i_valid = cm_target_valid_i
    cp_tgt_t_valid = cm_target_valid_t
    if cfg.cross_mask:
        cm_ratio = curriculum_cross_mask_ratio(step, total_steps, cfg)
        cm_txt_masked = mask_text(txt, mask_id, cm_ratio, device, pad_id=pad_id)
        if c302_pred_t is not None:
            # C302 已在 CE 前按相同 step/ratio 构造这份图像视图；复用同一
            # RNG 结果与张量，保证 I→T CE/latent 同源，T→I query 不回灌干净图。
            cm_img_mask = c302_cm_img_mask
            cm_src_i, cm_valid_i = c302_src_i, c302_valid_i
        else:
            cm_img_mask = mask_patches(batch, cfg.n_patches, cm_ratio, device)
            cm_src_i, cm_valid_i = model.image_online(img, mask=cm_img_mask)
        cm_src_t, cm_valid_t = model.text_online(
            cm_txt_masked, pad_id=pad_id, semantic_mask=_enc_sem_mask)
        cm_q_i, cm_q_t = cm_src_i, cm_src_t
        # C70 的目标集合独立于 query/source valid。legacy 保持全部 valid；
        # ctx/alternate 只监督本次 cross-prediction 实际 mask 的位置。
        cm_target_valid_i = cm_valid_i
        # 文本 cross_pred 目标同样排除结构/特殊 token；query/source valid 保持完整。
        cm_target_valid_t = cm_valid_t & semantic_t
        query_mode = str(getattr(cfg, "cross_pred_query_mode", "legacy"))
        c70_mode = query_mode != "legacy"
        img_drop_query = txt_drop_query = False
        if c70_mode:
            cm_target_valid_i = cm_valid_i & cm_img_mask
            cm_target_valid_t = semantic_t & (txt != cm_txt_masked)
            if query_mode == "alternate":
                img_drop_query, txt_drop_query = cross_pred_query_drop(
                    query_mode, global_micro_step)
            # ctx 控制始终使用第二次随机上下文，不受 CE 的全 mask 开关影响。
            if img_drop_query:
                # 与前面的图像 CE 全 mask query 完全相同，复用编码和计算图。
                cm_q_i = img_cross_q
            if txt_drop_query:
                if (getattr(cfg, "cross_text_all_mask_query", False)
                        and not _qmask_choices):
                    cm_q_t = txt_cross_ctx
                else:
                    all_txt_mask = txt.masked_fill(_all_mask_pos, mask_id)
                    cm_q_t, _ = model.text_online(all_txt_mask, pad_id=pad_id)
        elif getattr(cfg, "cross_text_all_mask_query", False):
            # query 与 source 必须分开：只把目标侧 query 全 mask，源上下文
            # 仍保留上面的随机掩码；否则会意外同时移除两侧源信息。
            # CE 分支已经编码过完全相同的全 mask query，直接复用其 Z 与计算图，
            # 避免每个 microbatch 再跑一次图像/文本编码器；两个损失的梯度在同一
            # 图上累加，与两次确定性前向后分别反传等价（编码器无 dropout）。
            cm_q_i = img_cross_q
            if _qmask_choices:
                # choices 开启时 txt_cross_ctx 是逐样本混合 query，cross_pred 仍
                # 保持全 mask query，单独编码一次以隔离变量。
                all_txt_mask = txt.masked_fill(_all_mask_pos, mask_id)
                cm_q_t, _ = model.text_online(
                    all_txt_mask, pad_id=pad_id, semantic_mask=_enc_sem_mask)
            else:
                cm_q_t = txt_cross_ctx
        # C49：reader 按“目标 query 模态→源模态”命名。预测图像 target 时
        # 必须用 img_from_txt(image_q, text_src)，文本 target 反之；不能因
        # 两个 reader 同构而互换，否则参数会学习相反的 query/source 角色。
        cm_read_i = model.img_from_txt(
            cm_q_i, cm_src_t, q_valid=cm_valid_i, source_valid=cm_valid_t)
        pred_i = model.predictor(cm_read_i)
        if c302_pred_t is not None:
            cm_read_t, pred_t = c302_cm_read_t, c302_pred_t
            if cm_q_t is not txt_cross_ctx or cm_src_i is not c302_src_i:
                raise RuntimeError("C302 I→T query/source 与同点预测节点不一致")
        else:
            cm_read_t = model.txt_from_img(
                cm_q_t, cm_src_i, q_valid=cm_valid_t, source_valid=cm_valid_i)
            pred_t = model.predictor(cm_read_t)
        if _predictor_capture is not None:
            # Private eval-only observation hook; called before target selection
            # with the query-valid mask.  The exporter supports legacy mode only,
            # where this equals the cross-prediction target-valid mask.
            _predictor_capture("image", pred_i, cm_valid_i)
            _predictor_capture("text", pred_t, cm_valid_t)
        # good-view 开启时使用目标视图与目标自身 valid；关闭时逐字保持
        # 原有 img_tgt/txt_tgt + cm_target_valid 契约。
        if good_view_img is not None:
            cp_tgt_i, cp_tgt_i_valid = cross_img_tgt, cross_img_tgt_valid
        else:
            cp_tgt_i, cp_tgt_i_valid = img_tgt, cm_target_valid_i
        if good_view_txt is not None:
            cp_tgt_t, cp_tgt_t_valid = cross_txt_tgt, cross_txt_tgt_valid
        else:
            cp_tgt_t, cp_tgt_t_valid = txt_tgt, cm_target_valid_t
        # C75-J1a：距离与目标集合正交；legacy 下仍为全部 valid 位置。
        _cp_loss_kind = str(getattr(cfg, "cross_pred_loss", "cosine"))
        if _cp_loss_kind == "l1":
            cp_loss = masked_l1_loss
        elif _cp_loss_kind == "cosine":
            cp_loss = cosine_loss
        else:
            raise ValueError("cross_pred_loss 只支持 cosine|l1")
        cross_pred_i = cp_loss(pred_i, cp_tgt_i, valid=cp_tgt_i_valid)
        cross_pred_t = cp_loss(pred_t, cp_tgt_t, valid=cp_tgt_t_valid)
        if cp_norm_mode == "layered":
            # 仅复用上面已经计算的预测/目标；不增加 encoder 或 reader 前向。
            # target_coeff 在这里只用于最终组合，不进入 active target 分母。
            _cp_edges = [
                {
                    "target": "image", "source": "text",
                    "per_pos": _cross_pred_position_loss(pred_i, cp_tgt_i, _cp_loss_kind),
                    "valid": cp_tgt_i_valid,
                    "source_present": cm_valid_t.any(dim=1),
                    "weight": 1.0,
                },
                {
                    "target": "text", "source": "image",
                    "per_pos": _cross_pred_position_loss(pred_t, cp_tgt_t, _cp_loss_kind),
                    "valid": cp_tgt_t_valid,
                    "source_present": cm_valid_i.any(dim=1),
                    "weight": 1.0,
                },
            ]
            cp_layered_raw, cp_layer_info = layered_cross_pred_normalize(
                _cp_edges,
                source_norm=str(getattr(cfg, "cross_pred_source_norm", "mean")),
                target_norm=str(getattr(cfg, "cross_pred_target_norm", "mean")),
                row_weight=str(getattr(cfg, "cross_pred_row_weight", "instance")),
                missing=str(getattr(cfg, "cross_pred_missing", "legacy_target_only")),
                target_coeff={"image": image_gate, "text": text_gate},
                pair_scale=float(getattr(cfg, "cross_pred_pair_scale", 2.0)),
            )
            # 保留旧变量供 raw parts 使用；实际 total 改用 layered 标量。
            cross_pred_i = cp_layer_info["targets"]["image"]["loss"]
            cross_pred_t = cp_layer_info["targets"]["text"]["loss"]
    # —— PSCO 算子（§3.7.3 + §3.7）：防塌缩五道 + 推理两目标（L_stop / L_consist）——
    psi_readout_i = psi_readout_t = torch.zeros((), device=device)
    psi_var_i = psi_var_t = torch.zeros((), device=device)
    psi_stop_i = psi_stop_t = torch.zeros((), device=device)
    psi_consist_i = psi_consist_t = torch.zeros((), device=device)
    psi_gen_i = psi_gen_t = torch.zeros((), device=device)
    psi_h_var_i = psi_h_var_t = torch.zeros((), device=device)
    psi_h_cov_i = psi_h_cov_t = torch.zeros((), device=device)
    psi_nontriv_i = psi_nontriv_t = torch.zeros((), device=device)
    if cfg.psi_enabled and model.psi_layer is not None:
        p = psi_losses(model, img_tokens, txt_tokens, img_ctx, txt_ctx, img_tgt, txt_tgt,
                       img_valid=valid_i, txt_valid=semantic_t)
        psi_readout_i, psi_readout_t = p["readout_i"], p["readout_t"]
        psi_var_i, psi_var_t = p["var_i"], p["var_t"]
        psi_stop_i, psi_stop_t = p["stop_i"], p["stop_t"]
        psi_consist_i, psi_consist_t = p["consist_i"], p["consist_t"]
        psi_h_var_i, psi_h_var_t = p["h_var_i"], p["h_var_t"]
        psi_h_cov_i, psi_h_cov_t = p["h_cov_i"], p["h_cov_t"]
        psi_nontriv_i, psi_nontriv_t = p["nontriv_i"], p["nontriv_t"]
        img_ctx_star, txt_ctx_star = p["img_ctx_star"], p["txt_ctx_star"]
        # §3.9 生成 = D(Ψ(Z))：把算子不动点 Z*=Ψ(Z_ctx)（掩码上下文的完成）解码回目标。
        # 课程门控（placeholder 当前 gates["psi_change"]≡1.0）：若未来课程置 0，
        # 总损失此项乘 0，跳过 decoder 前向 + mse/ce——损失值与梯度完全等价。
        if gates["psi_change"] > 0:
            img_gen = model.image_decoder(img_ctx_star, valid=valid_i)
            psi_gen_i = image_reconstruction_mse(cfg, img_gen, img)
            psi_gen_t, _, _ = text_reconstruction_loss(
                model.text_decoder, txt_ctx_star, txt, pad_id, source_is_text=True,
                valid=valid_t, loss_valid=semantic_t,
            )

    # —— Flow Matching（§4.1.2 + §4.1.8）：显式 flow_in_pretrain 控制主预训是否计入 ——
    flow_i = flow_t = torch.zeros((), device=device)
    flow_cond_i = flow_cond_t = torch.zeros((), device=device)
    if (cfg.flow_enabled and model.velocity is not None and cfg.flow_in_pretrain
            and gates["flow"] > 0):
        flow_i = flow_loss(model.velocity, img_tgt, target_valid=valid_i)
        flow_t = flow_loss(model.velocity, txt_tgt, target_valid=semantic_t)
        if cfg.flow_cond_enabled:
            # c=源模态目标/条件 token，z1=目标模态；source/target 分别排除 pad。
            flow_cond_i = conditional_flow_loss(
                model.velocity, txt_tgt, img_tgt,
                source_valid=semantic_t, target_valid=valid_i)
            flow_cond_t = conditional_flow_loss(
                model.velocity, img_tgt, txt_tgt,
                source_valid=valid_i, target_valid=semantic_t)

    # —— EBReg 反塌缩 score 场（§2.2.9 速度-分数对偶）：复用 Flow 速度场主干 + score 头 ——
    # DSM 训 score 头拟合 Z 的 score（z detach，只训 score 网络）；entropy_max 把 encoder 的 Z
    # 推向最大熵目标 N(0,I)（s detach，只训 encoder）。主预训阶段启用（表征层反塌缩，与
    # VICReg/Gram-anchoring 同层）；Flow 生成仍在独立 train_flow_stage 冻结 E 训练速度头（共享主干不冲突）。
    score_dsm_i = score_dsm_t = torch.zeros((), device=device)
    score_anchor_i = score_anchor_t = torch.zeros((), device=device)
    if (cfg.score_enabled and model.velocity is not None and model.velocity.score_enabled
            and (cfg.score_dsm_weight > 0 or cfg.score_anchor_weight > 0)):
        _score_valid_i = valid_i if getattr(cfg, "score_valid_mask", False) else None
        _score_valid_t = (semantic_t
                          if (getattr(cfg, "score_valid_mask", False)
                              or _content_mask_active) else None)
        score_dsm_i = denoising_score_loss(
            model.velocity, img_tokens, cfg.score_sigma_min, cfg.score_sigma_max,
            valid=_score_valid_i)
        score_dsm_t = denoising_score_loss(
            model.velocity, txt_tokens, cfg.score_sigma_min, cfg.score_sigma_max,
            valid=_score_valid_t)
        # 课程门控（placeholder 当前 gates["score_anchor"]≡1.0）：若未来课程置 0，
        # 总损失此项乘 0，跳过 score 头前向——损失值与梯度等价。
        # DSM 不受影响（始终是表征层反塌缩主信号）。
        if gates["score_anchor"] > 0:
            score_anchor_i = score_anchor_loss(
                img_tokens, model.velocity.score, cfg.score_anchor_sigma,
                valid=_score_valid_i)
            score_anchor_t = score_anchor_loss(
                txt_tokens, model.velocity.score, cfg.score_anchor_sigma,
                valid=_score_valid_t)
        if full_diagnostics:
            stats["score_valid_mask"] = int(bool(getattr(cfg, "score_valid_mask", False)))

    # —— token IPR 诊断：只在完整诊断步按已采集的 detach token 行估计 ——
    # B=2 时单 microbatch 居中恒为秩 1，IPR≡1 是测量假象；窗口内先前 microbatch 的
    # detach token 与当前 token 拼接后再计算。IPR 已不参与损失，非诊断步无需保存
    # 完整 token 副本或计算 Gram。缓冲由 train.py 每 optimizer step 清空。
    token_rank_i = token_rank_t = None
    if full_diagnostics:
        # IPR 的每一行必须是有效内容 token；文本 pad 先剔除，不能进入当前
        # Gram 或跨 microbatch buffer。图像无 pad，按完整样本序列展平。
        img_tok_flat = valid_token_rows(img_tokens.detach(), valid_i)
        txt_tok_flat = valid_token_rows(txt_tokens.detach(), semantic_t)
        tok_buf_i = getattr(model, "_ac_buf_tok_i", None) or []
        tok_buf_t = getattr(model, "_ac_buf_tok_t", None) or []
        tok_pool_i = torch.cat([*tok_buf_i, img_tok_flat], dim=0) if tok_buf_i else img_tok_flat
        tok_pool_t = torch.cat([*tok_buf_t, txt_tok_flat], dim=0) if tok_buf_t else txt_tok_flat
        if tok_pool_i.size(0) >= 3:
            token_rank_i = token_ipr_evidence(tok_pool_i)
        if tok_pool_t.size(0) >= 3:
            token_rank_t = token_ipr_evidence(tok_pool_t)
        model._ac_buf_tok_i = tok_buf_i + [img_tok_flat.clone()]
        model._ac_buf_tok_t = tok_buf_t + [txt_tok_flat.clone()]

    # —— 组装总损失：模态门控（mscale）× 课程门控（gates，placeholder 当前恒 1）——
    # base 只缓存已经算过的张量组合，不重复执行任何编码器/解码器前向。total 保持原有
    # 分组与相加顺序；return_contrib 时另生成逐模态、实际加权后的 detached 归因表。
    world = ddp_world_size()
    base = {
        "jepa": cfg.jepa_weight * mscale(jepa_i, jepa_t),
        "recon": cfg.recon_weight * mscale(recon_img_self, recon_txt_self),
        **({"text_comp": _tcomp_w * text_gate * recon_txt_comp}
           if _tcomp_w > 0.0 else {}),
        **({"grounded_text_comp": _gtcomp_w * text_gate * recon_txt_ground}
           if _gtcomp_w > 0.0 else {}),
        **({"grounded_phrase_ce": _gp_w * text_gate * recon_txt_grounded_phrase}
           if _gp_w > 0.0 and recon_txt_grounded_phrase is not None else {}),
        **({"grounded_region_attn": _gra_w * text_gate * _gra_loss_tensor}
           if _gra_w > 0.0 and _gra_loss_tensor is not None else {}),
        **({"decoder_region_attn": _dra_w * text_gate * _dra_loss_tensor}
           if _dra_w > 0.0 and _dra_loss_tensor is not None else {}),
        **({"style_meta_invariance": _smi_w * text_gate * _smi_raw}
           if _smi_w > 0.0 else {}),
        "cross": ((getattr(cfg, "cross_img_weight", None)
                   if getattr(cfg, "cross_img_weight", None) is not None
                   else cfg.cross_weight) * image_gate * recon_img_cross
                  + float((getattr(cfg, "cross_txt_weight", None)
                           if getattr(cfg, "cross_txt_weight", None) is not None
                           else cfg.cross_weight))
                  * text_gate * recon_txt_cross),
        **({"spt": spt_aux_val} if spt_on else {}),
        **({"spt_fiber_image": spt_fiber_image_val,
            "spt_fiber_text": spt_fiber_text_val} if _spt_fiber_on else {}),
        **({"spt_ou_fiber_image": spt_ou_fiber_image_val}
           if _spt_ou_on else {}),
        **({"pgsa_nrs": pgsa_nrs_val} if _pgsa_on else {}),
        "native_pool": _np_w * native_pool_loss,
        **({"raw_teacher_mean": _rtm_w * raw_teacher_mean}
           if _rtm_w > 0.0 else {}),
        "native_pool_residual": _np_rw * native_pool_residual_loss,
        "native_token": _nt_w * native_token_loss,
        "token_spectral": _token_spec_effective_w * token_spectral,
        "token_trace": _trace_w * token_trace,
        "pooled_mean_pr": _pmpr_w * pooled_mean_pr,
        **({"co_train_window_pr": _ct_window_w * co_train_window_pr,
            "co_train_mean_pr": _ct_mean_w * co_train_mean_pr}
           if _ct_guard else {}),
        "escape_loss": _esc_w * escape_loss,
        "align_higher": _higher_w * align_higher,
        "ssm_spec": _ssm_spec_w * ssm_spec,
        "gram_anchor": cfg.gram_anchor_weight * mscale(gram_i, gram_t),
        "token_anchor": _token_anchor_w * mscale(token_anchor_i, token_anchor_t),
        "token_center_anchor": _center_anchor_w * mscale(center_anchor_i, center_anchor_t),
        "token_frontend_center_anchor": _front_anchor_w * front_anchor_loss_t,
        "sample_contrast": _sc_w * sample_contrast,
        "cross_pred": (
            cfg.cross_mask_weight * cp_layered_raw
            if cp_norm_mode == "layered"
            else cfg.cross_mask_weight * mscale(cross_pred_i, cross_pred_t)),
        "psi_readout": cfg.psi_readout_weight * mscale(psi_readout_i, psi_readout_t),
        "psi_stop": cfg.psi_stop_weight * mscale(psi_stop_i, psi_stop_t),
        "psi_var": cfg.psi_var_weight * escale(psi_var_i, psi_var_t),
        "psi_h_var": cfg.psi_h_var_weight * escale(psi_h_var_i, psi_h_var_t),
        "psi_h_cov": cfg.psi_h_cov_weight * escale(psi_h_cov_i, psi_h_cov_t),
        "psi_consist": cfg.psi_consist_weight * mscale(psi_consist_i, psi_consist_t),
        "psi_nontriv": cfg.psi_nontriv_weight * mscale(psi_nontriv_i, psi_nontriv_t),
        "psi_gen": cfg.psi_gen_weight * mscale(psi_gen_i, psi_gen_t),
        "flow": cfg.flow_weight * mscale(flow_i, flow_t),
        "flow_cond": cfg.flow_cond_weight * mscale(flow_cond_i, flow_cond_t),
        "score_dsm": cfg.score_dsm_weight * mscale(score_dsm_i, score_dsm_t),
        "score_anchor": cfg.score_anchor_weight * mscale(score_anchor_i, score_anchor_t),
    }
    # —— DEV §2.2.218 B2：全局均值能量占比平方铰链势垒（默认 weight=0 关闭）——
    _zme_w = float(getattr(cfg, "z_mean_energy_barrier_weight", 0.0) or 0.0)
    if _zme_w > 0.0:
        _zme_tau = float(getattr(cfg, "z_mean_energy_barrier_max_ratio", 0.5))
        _zme_pens = []
        for _mod, _zz, _vv in (("image", img_tokens, valid_i),
                               ("text", txt_tokens, semantic_t)):
            _x = _zz.float()
            _m = _vv.to(device=_x.device, dtype=torch.bool)
            _rows = _x[_m]
            if _rows.numel() == 0:
                stats[f"z_mean_energy_ratio_{_mod}"] = float("nan")
                continue
            _mu = _rows.mean(0)
            _num = (_mu * _mu).sum()
            _den = (_rows * _rows).sum(dim=-1).mean().clamp_min(1e-12)
            _rho = _num / _den
            stats[f"z_mean_energy_ratio_{_mod}"] = float(_rho.detach().float())
            _h = torch.relu(_rho - _zme_tau)
            _zme_pens.append(_h * _h)
        if _zme_pens:
            _zme_bar = torch.stack(_zme_pens).mean()
        else:
            _zme_bar = (img_tokens.float().sum() + txt_tokens.float().sum()) * 0.0
        base["z_mean_energy_barrier"] = _zme_w * _zme_bar
        stats["z_mean_energy_barrier"] = float(_zme_bar.detach().float())
    else:
        base["z_mean_energy_barrier"] = (
            img_tokens.float().sum() + txt_tokens.float().sum()) * 0.0
    # —— P0 最小 JEPA 阶梯：只保留当前阶段的损失，其余辅助项整体关闭 ——
    _ladder = ladder_gates(getattr(cfg, "ladder_stage", "full"))
    if _ladder != {"image": 1.0, "text": 1.0, "cross": 1.0, "decoder": 1.0}:
        base["jepa"] = cfg.jepa_weight * (
            _ladder["image"] * image_gate * jepa_i
            + _ladder["text"] * text_gate * jepa_t)
        base["recon"] = cfg.recon_weight * mscale(
            _ladder["decoder"] * recon_img_self,
            _ladder["decoder"] * recon_txt_self)
        base["cross"] = _ladder["cross"] * base["cross"]
        if "cross_pred" in base:
            base["cross_pred"] = _ladder["cross"] * base["cross_pred"]
        for _key in list(base):
            if _key not in ("jepa", "recon", "cross", "cross_pred"):
                base[_key] = base[_key] * 0.0
    # —— 实验消融：只让 allowlist 中的损失进入 total/backward ——
    # full=既有总损失；paired_only 是 sample_contrast 的兼容别名；
    # 其他值为逗号分隔的 base 键（如 "recon,cross"），未列出的全部清零。
    # 在 base 组装后清零，确保课程/world-size 包装都无法重新引入。
    _scope_raw = str(getattr(cfg, "loss_scope", "full")).strip()
    _scope = "sample_contrast" if _scope_raw == "paired_only" else _scope_raw
    if _scope != "full":
        if str(getattr(cfg, "ladder_stage", "full")) != "full":
            raise ValueError("loss_scope 非 full 时要求 ladder_stage=full")
        _allowed = {t.strip() for t in _scope.split(",") if t.strip()}
        _unknown = _allowed - set(base)
        if _unknown:
            raise ValueError(f"loss_scope 未知损失键: {sorted(_unknown)}")
        for _key in base:
            if _key not in _allowed:
                base[_key] = base[_key] * 0.0
        stats["loss_scope"] = _scope_raw
    # 谱势、escape 与高阶项只计算有效 token 空间，并按 DDP 全局矩口径缩放。
    total = (
        base["jepa"]
        + base["recon"]
        + base.get("text_comp", 0.0)
        + base.get("grounded_text_comp", 0.0)
        + base.get("grounded_phrase_ce", 0.0)
        + base.get("grounded_region_attn", 0.0)
        + base.get("decoder_region_attn", 0.0)
        + base.get("style_meta_invariance", 0.0)
        + base["cross"]
        + world * (
            base["token_spectral"]
            + base["token_trace"]
            + base["escape_loss"]
            + base["align_higher"]
        )
        + base["pooled_mean_pr"]
        + base.get("co_train_window_pr", 0.0)
        + base.get("co_train_mean_pr", 0.0)
        + base["ssm_spec"]
        + base["gram_anchor"]
        + base["token_anchor"]
        + base["token_center_anchor"]
        + base["token_frontend_center_anchor"]
        + base["cross_pred"]
        + base["native_pool"]
        + base["native_pool_residual"]
        + base.get("raw_teacher_mean", 0.0)
        + base.get("spt", 0.0)
        + base.get("spt_fiber_image", 0.0)
        + base.get("spt_fiber_text", 0.0)
        + base.get("spt_ou_fiber_image", 0.0)
        + base.get("pgsa_nrs", 0.0)
        + base.get("z_mean_energy_barrier", 0.0)
        + base["native_token"]
        + base["sample_contrast"]
        + base["psi_readout"] * gates["psi_read"]
        + base["psi_stop"] * gates["psi_read"]
        + world * gates["psi_reg"] * (
            base["psi_var"]
            + base["psi_h_var"]
            + base["psi_h_cov"]
        )
        + base["psi_consist"] * gates["psi_change"]
        + base["psi_nontriv"] * gates["psi_change"]
        + base["psi_gen"] * gates["psi_change"]
        + base["flow"]
        + base["flow_cond"]
        + base["score_dsm"]
        + base["score_anchor"] * gates["score_anchor"]
    )
    parts = {
        "jepa": (_ladder["image"] * jepa_i + _ladder["text"] * jepa_t),
        "jepa_img": jepa_i.detach(),
        "jepa_txt": jepa_t.detach() * _ladder["text"],
        "recon_img": recon_img_self * _ladder["decoder"],
        "recon_txt": recon_txt_self * _ladder["decoder"],
        **({"text_comp": recon_txt_comp * _ladder["decoder"]}
           if _tcomp_w > 0.0 else {}),
        **({"grounded_text_comp": recon_txt_ground * _ladder["decoder"]}
           if _gtcomp_w > 0.0 else {}),
        **({"grounded_phrase_ce": recon_txt_grounded_phrase * _ladder["decoder"]}
           if _gp_w > 0.0 and recon_txt_grounded_phrase is not None else {}),
        **({"grounded_region_attn": _gra_loss_tensor * _ladder["decoder"]}
           if _gra_w > 0.0 and _gra_loss_tensor is not None else {}),
        **({"decoder_region_attn": _dra_loss_tensor * _ladder["decoder"]}
           if _dra_w > 0.0 and _dra_loss_tensor is not None else {}),
        **({"style_meta_invariance": _smi_raw}
           if _smi_w > 0.0 else {}),
        "cross_img": recon_img_cross * _ladder["cross"],
        "cross_txt": recon_txt_cross * _ladder["cross"],
        **({"spt": spt_aux_val} if spt_on else {}),
        **({"spt_fiber_image": spt_fiber_image_val,
            "spt_fiber_text": spt_fiber_text_val} if _spt_fiber_on else {}),
        **({"spt_ou_fiber_image": spt_ou_fiber_image_val}
           if _spt_ou_on else {}),
        **({"pgsa_nrs": pgsa_nrs_val,
            "pgsa_nrs_align": pgsa_align_val,
            "pgsa_nrs_noise": pgsa_noise_val} if _pgsa_on else {}),
        "native_pool": native_pool_loss,
        "native_pool_residual": native_pool_residual_loss,
        **({"raw_teacher_mean": raw_teacher_mean,
            "raw_teacher_mean_cos_image": float(rtm_info.get("image_cos") or 0.0),
            "raw_teacher_mean_cos_text": float(rtm_info.get("text_cos") or 0.0),
            "raw_teacher_mean_mse_image": float(rtm_info.get("image_mse") or 0.0),
            "raw_teacher_mean_mse_text": float(rtm_info.get("text_mse") or 0.0)}
           if _rtm_w > 0.0 else {}),
        **({"native_pool_post_cos_image": float(native_pool_info.get(
                "image_cos") or 0.0),
            "native_pool_post_cos_text": float(native_pool_info.get(
                "text_cos") or 0.0),
            "native_pool_residual_cos_image": float(
                np_residual_info.get("image", {}).get("cos") or 0.0),
            "native_pool_residual_cos_text": float(
                np_residual_info.get("text", {}).get("cos") or 0.0)}
           if _np_w > 0.0 or _np_rw > 0.0 else {}),
        "native_token": native_token_loss,
        **({"pooled_mean_pr_guard_pr_image": float(
                pmpr_info["image"].get("pr") or 0.0),
            "pooled_mean_pr_guard_valid_image": 1.0 if pmpr_info["image"].get(
                "valid") else 0.0,
            "pooled_mean_pr_guard_r_image": float(
                pmpr_info["image"].get("r") or 0.0),
            "pooled_mean_pr_guard_g_image": float(
                pmpr_info["image"].get("g") or 0.0),
            "pooled_mean_pr_guard_pr_text": float(
                pmpr_info["text"].get("pr") or 0.0),
            "pooled_mean_pr_guard_valid_text": 1.0 if pmpr_info["text"].get(
                "valid") else 0.0,
            "pooled_mean_pr_guard_r_text": float(
                pmpr_info["text"].get("r") or 0.0),
            "pooled_mean_pr_guard_g_text": float(
                pmpr_info["text"].get("g") or 0.0)}
           if _pmpr_w > 0.0 else {}),
        **({"pooled_mean_pr_ema_beta": float(
                getattr(cfg, "pooled_mean_pr_ema_beta", 0.0) or 0.0),
            "pooled_mean_pr_ema_n_eff_image": float(
                pmpr_info["image"].get("n_eff") or 0.0),
            "pooled_mean_pr_ema_updates_image": float(
                pmpr_info["image"].get("ema_updates") or 0.0)}
           if float(getattr(cfg, "pooled_mean_pr_ema_beta", 0.0) or 0.0) > 0.0
           and _pmpr_w > 0.0 else {}),
        "token_spectral": token_spectral,
        "token_trace": token_trace,
        "pooled_mean_pr": pooled_mean_pr,
        **({"co_train_window_pr": co_train_window_pr,
            "co_train_mean_pr": co_train_mean_pr}
           if _ct_guard else {}),
        "sample_contrast": sample_contrast,
        "escape_loss": escape_loss, "align_higher": align_higher,
        "ssm_spec": ssm_spec,
        "gram_anchor": gram_i + gram_t,
        "token_anchor": token_anchor_i + token_anchor_t,
        "token_anchor_img": token_anchor_i.detach(),
        "token_anchor_txt": token_anchor_t.detach(),
        "token_center_anchor": center_anchor_i + center_anchor_t,
        "token_center_anchor_img": center_anchor_i.detach(),
        "token_center_anchor_txt": center_anchor_t.detach(),
        "token_frontend_center_anchor": front_anchor_loss_t.detach(),
        "cross_pred": (cp_layer_info["loss"] if cp_layer_info is not None
                       else cross_pred_i + cross_pred_t),
        "cross_pred_img": cross_pred_i.detach(),
        "cross_pred_txt": cross_pred_t.detach(),
        "cross_pred_query_img_drop": float(img_drop_query),
        "cross_pred_query_txt_drop": float(txt_drop_query),
        "cross_pred_target_tokens_img": cp_tgt_i_valid.sum().detach(),
        "cross_pred_target_tokens_txt": cp_tgt_t_valid.sum().detach(),
        "cross_pred_normalization_layered": float(cp_layer_info is not None),
        "cross_pred_pair_scale": float(getattr(cfg, "cross_pred_pair_scale", 2.0)),
        # 单 microbatch 内表示是否存在目标位；经梯度累积日志平均后是非空块比例。
        "cross_pred_target_valid_img": cp_tgt_i_valid.any().to(torch.float32).detach(),
        "cross_pred_target_valid_txt": cp_tgt_t_valid.any().to(torch.float32).detach(),
        "cross_pred_source_present_txt": cm_valid_t.any().to(torch.float32).detach(),
        "cross_pred_source_present_img": cm_valid_i.any().to(torch.float32).detach(),
        "cross_pred_active_targets": float(len(cp_layer_info["active_targets"])) if cp_layer_info else 2.0,
        "cross_pred_active_rows_img": (cp_layer_info["targets"]["image"]["active_rows"].detach()
                                       if cp_layer_info else cp_tgt_i_valid.any(dim=1).sum().detach()),
        "cross_pred_active_rows_txt": (cp_layer_info["targets"]["text"]["active_rows"].detach()
                                       if cp_layer_info else cp_tgt_t_valid.any(dim=1).sum().detach()),
        "psi_readout": psi_readout_i + psi_readout_t,
        "psi_var": psi_var_i + psi_var_t,
        "psi_h_var": (psi_h_var_i + psi_h_var_t) * gates["psi_reg"],
        "psi_h_cov": (psi_h_cov_i + psi_h_cov_t) * gates["psi_reg"],
        "psi_stop": psi_stop_i + psi_stop_t,
        # 改端（consist/nontriv/gen）记入门控后的值（placeholder 当前与未门控相同）
        "psi_consist": (psi_consist_i + psi_consist_t) * gates["psi_change"],
        "psi_nontriv": (psi_nontriv_i + psi_nontriv_t) * gates["psi_change"],
        "psi_gen": (psi_gen_i + psi_gen_t) * gates["psi_change"],
        "flow": (flow_i + flow_t) * gates["flow"],
        "flow_cond": (flow_cond_i + flow_cond_t) * gates["flow"],
        "score_dsm": score_dsm_i + score_dsm_t,
        "score_anchor": (score_anchor_i + score_anchor_t) * gates["score_anchor"],
    }
    if _zme_w > 0.0:
        for _k in ("z_mean_energy_ratio_image", "z_mean_energy_ratio_text",
                   "z_mean_energy_barrier"):
            if _k in stats:
                parts[_k] = torch.tensor(stats[_k], device=img_tokens.device,
                                         dtype=torch.float32)
    if full_diagnostics:
        # 纯监控分项只在完整诊断步出现；非诊断步不写假零，也不为它们建图。
        parts.update({"var": var_i + var_t, "cov": cov_i + cov_t})
    # 每步保留模态谱势/能量的未加权观测。与 base 中实际损失不同，这些键不进入
    # total/contrib；train.py 对 grad_accum 块取平均。n/C 是截至当前块的 M̄ window。
    if _token_spec_effective_w > 0.0 and _spec_kind != "none":
        parts.update({
            "token_spectral_window_img": _tsp_i.detach(),
            "token_spectral_window_txt": _tsp_t.detach(),
        })
    for mod, n_x, C_x in (("img", n_tok_i, C_tok_i), ("txt", n_tok_t, C_tok_t)):
        denom = n_x.clamp_min(torch.tensor(1.0, device=n_x.device, dtype=n_x.dtype))
        parts[f"token_window_n_{mod}"] = n_x.detach()
        parts[f"token_window_mean_energy_{mod}"] = (
            C_x.diagonal().sum() / denom / max(1, cfg.dim)).detach()
    if _center_anchor_w > 0.0:
        for mod in ("img", "txt"):
            info = center_anchor_info[mod]
            for key in ("valid", "sequences", "tokens", "eligible_fraction",
                        "anchor_energy", "online_energy"):
                if info.get(key) is not None:
                    value = int(info[key]) if key in ("valid", "sequences", "tokens") else info[key]
                    parts[f"token_center_anchor_{key}_{mod}"] = value
    if _front_anchor_w > 0.0:
        for mod in ("img", "txt"):
            info = front_anchor_info[mod]
            for key in ("valid", "sequences", "tokens", "eligible_fraction",
                        "anchor_energy", "online_energy"):
                if info.get(key) is not None:
                    value = int(info[key]) if key in ("valid", "sequences", "tokens") else info[key]
                    parts[f"token_frontend_center_anchor_{key}_{mod}"] = value
    # 细粒度 W/B 与 online/context/target/anchor 局部能量只在完整诊断或显式
    # micro-trace 时计算，避免默认每步额外 GPU→CPU 标量同步。均为只读 detach。
    detail_diagnostics = full_diagnostics or bool(os.environ.get("JEPA_MICRO_TRACE"))
    if detail_diagnostics:
        # M̄ window 的序列内/组间能量分解；完整序列不跨块时成立。
        for mod in ("image", "text"):
            decomp = model.memory_bank.query_sequence_decomposition(mod, "token", "window")
            if decomp is not None and decomp.get("within_valid", False):
                n_dec = decomp["n"].clamp_min(1.0)
                parts[f"token_window_within_energy_{mod}"] = (
                    decomp["W"].diagonal().sum() / n_dec / max(1, cfg.dim)).detach()
                parts[f"token_window_between_energy_{mod}"] = (
                    decomp["B"].diagonal().sum() / n_dec / max(1, cfg.dim)).detach()
                parts[f"token_window_sequences_{mod}"] = decomp["g"].detach()
        # 当前 microbatch 的局部 Z 统计（不跨块），用于区分单块离群与 Chan 项。
        local_sets = [("img", img_tokens, valid_i), ("txt", txt_tokens, valid_t),
                      ("imgctx", img_ctx, valid_i), ("txtctx", txt_ctx, valid_t),
                      ("imgtarget", img_tgt, img_tgt_valid),
                      ("txttarget", txt_tgt, txt_tgt_valid)]
        if img_anchor is not None:
            local_sets += [("imganchor", img_anchor, valid_i),
                           ("txtanchor", txt_anchor, valid_t)]
        prediction_sets = [
            ("jepa", "img", img_pred, img_tgt, valid_i),
            ("jepa", "txt", txt_pred, txt_tgt, semantic_t),
        ]
        if pred_i is not None:
            prediction_sets.extend([
                ("cross_pred", "img", pred_i, cp_tgt_i, cp_tgt_i_valid),
                ("cross_pred", "txt", pred_t, cp_tgt_t, cp_tgt_t_valid),
            ])
            # 只读 pooled 几何：img 方向的 source 是文本，txt 方向的 source 是图像。
            parts.update(cross_prediction_observations(
                pred_i, cp_tgt_i, cm_src_t, cm_valid_i, cp_tgt_i_valid, cm_valid_t,
                "cross_pred_i_to_img"))
            parts.update(cross_prediction_observations(
                pred_t, cp_tgt_t, cm_src_i, cm_valid_t, cp_tgt_t_valid, cm_valid_i,
                "cross_pred_t_to_txt"))
        for objective, mod, pred, target, valid in prediction_sets:
            pred_rows = valid_token_rows(pred.detach(), valid)
            target_rows = valid_token_rows(target.detach(), valid)
            if pred_rows.numel() and target_rows.numel():
                parts[f"{objective}_pred_rms_{mod}"] = pred_rows.float().square().mean().sqrt()
                parts[f"{objective}_target_rms_{mod}"] = target_rows.float().square().mean().sqrt()
                pred_n = F.normalize(pred_rows.float(), dim=-1, eps=1e-12)
                target_n = F.normalize(target_rows.float(), dim=-1, eps=1e-12)
                parts[f"{objective}_cos_{mod}"] = (pred_n * target_n).sum(-1).mean()
            else:
                zero = pred.sum().detach() * 0.0
                parts[f"{objective}_pred_rms_{mod}"] = zero
                parts[f"{objective}_target_rms_{mod}"] = zero
                parts[f"{objective}_cos_{mod}"] = zero
        for mod, z, valid in local_sets:
            rows = valid_token_rows(z.detach(), valid)
            if rows.numel():
                row_f = rows.float()
                row_mean = row_f.mean(dim=0)
                center_energy = (row_f - row_mean).square().mean()
                mean_energy = row_mean.square().mean()
                if mod in ("img", "txt"):
                    parts[f"token_local_n_{mod}"] = rows.size(0)
                    parts[f"token_local_rms_{mod}"] = row_f.square().mean().sqrt()
                    parts[f"token_local_absmax_{mod}"] = row_f.abs().max()
                    parts[f"token_local_energy_{mod}"] = row_f.square().mean()
                parts[f"token_local_center_energy_{mod}"] = center_energy
                if mod in ("img", "txt"):
                    parts[f"token_local_mean_energy_{mod}"] = mean_energy
            elif mod in ("img", "txt"):
                zero = z.sum().detach() * 0.0
                for suffix in ("n", "rms", "absmax", "energy",
                               "center_energy", "mean_energy"):
                    parts[f"token_local_{suffix}_{mod}"] = zero

    # —— 诊断统计（不参与反传，仅 TensorBoard 观测；验证 math.md 核心命题是否成立）——
    # 课程 gate 的实际效果由乘 gate 的损失分项与 loss_contrib_* 覆盖。
    if full_diagnostics:
        # 1) 潜空间健康度与跨模态对齐：只在完整诊断步做归约/额外投影前向。
        from evaluation.evidence import Evidence
        img_rows = valid_token_rows(img_tokens.detach(), valid_i)
        n_img = int(img_rows.size(0))
        if n_img == 0:
            stats["z_std_img"] = Evidence.unavailable("NO_VALID_IMAGE_TOKEN", n=0)
        elif n_img < 2:
            stats["z_std_img"] = Evidence.unavailable("INSUFFICIENT_N_LT_2", n=n_img)
        else:
            z_img = img_rows.std(dim=0, unbiased=False).mean()
            stats["z_std_img"] = (Evidence.valid(z_img, n=n_img)
                                  if torch.isfinite(z_img)
                                  else Evidence.invalid("NON_FINITE_Z_STD", n=n_img))
        # pad 不是文本内容，不能用同质 pad 表征稀释 token 方差。
        txt_rows = valid_token_rows(txt_tokens.detach(), valid_t)
        n_txt = int(txt_rows.size(0))
        if n_txt == 0:
            stats["z_std_txt"] = Evidence.unavailable("NO_VALID_TEXT_TOKEN", n=0)
        elif n_txt < 2:
            stats["z_std_txt"] = Evidence.unavailable("INSUFFICIENT_N_LT_2", n=n_txt)
        else:
            z_txt = txt_rows.std(dim=0, unbiased=False).mean()
            stats["z_std_txt"] = (Evidence.valid(z_txt, n=n_txt)
                                  if torch.isfinite(z_txt)
                                  else Evidence.invalid("NON_FINITE_Z_STD", n=n_txt))
        # 数据效率口径：non-pad 含 BOS/EOS 等特殊符号，不等同纯语义词数。
        # 固定 text_len 下 pad 比例可直接解释 98% 填充是否仍存在。
        stats["txt_nonpad_tokens"] = valid_t.sum()
        stats["txt_nonpad_frac"] = valid_t.float().mean()
        stats["txt_pad_frac"] = 1.0 - valid_t.float().mean()
        stats["txt_len_mean"] = valid_t.sum(dim=1).float().mean()
        stats["txt_len_min"] = valid_t.sum(dim=1).min()
        stats["txt_len_max"] = valid_t.sum(dim=1).max()
        with torch.no_grad():
            # 位置条件诊断在同一 optimizer step 的 microbatch 间做 Chan 合并；
            # 它不是 M̄/EMA checkpoint 状态，也不做 DDP 全局化。
            old_pos_i = getattr(model, "_pos_diag_i", None) if model.training else None
            pos_i = position_centered_diagnostics(img_tokens, valid_i, old_pos_i)
            if model.training:
                model._pos_diag_i = pos_i["state"]
            old_pos_t = getattr(model, "_pos_diag_t", None) if model.training else None
            pos_t = position_centered_diagnostics(txt_tokens, semantic_t, old_pos_t)
            if model.training:
                model._pos_diag_t = pos_t["state"]
            for mod, pos in (("img", pos_i), ("txt", pos_t)):
                prefix = f"token_pos_{mod}"
                stats[f"{prefix}_n"] = pos["n"]
                stats[f"{prefix}_q"] = pos["q"]
                stats[f"{prefix}_nu"] = pos["nu"]
                stats[f"{prefix}_l2"] = pos["l2"]
                stats[f"{prefix}_rank_r"] = pos["r"]
                stats[f"{prefix}_rank_pooled"] = pos["r_pooled"]
                top1, pr = covariance_rank_diagnostics(
                    pos["W"].new_tensor(pos["n"]), pos["W"])
                if pos["l2"] > 0 and math.isfinite(float(top1)) and math.isfinite(float(pr)):
                    # 总体 token 加权口径 W/N；与全局 C/N 的差包含位置均值项。
                    stats[f"{prefix}_pr_over_d"] = Evidence.valid(pr, n=int(pos["n"]))
                    stats[f"{prefix}_top1_energy"] = Evidence.valid(top1, n=int(pos["n"]))
                    stats[f"{prefix}_within_trace_frac"] = (
                        pos["W"].diagonal().sum() / pos["total_trace"].clamp_min(1e-12))
                else:
                    stats[f"{prefix}_pr_over_d"] = Evidence.unavailable(
                        "NO_POSITION_WITH_N_GE_2_OR_ZERO_WITHIN_GRAM",
                        n=int(pos["n"]))
            for mod, key in (("img", "within_i"), ("txt", "within_t")):
                seq = seq_i if mod == "img" else seq_t
                if seq is not None:
                    stats[f"group_within_n_{mod}"] = seq["n"]
                    stats[f"group_within_a_{mod}"] = seq["g"]
                    stats[f"group_within_nu_{mod}"] = seq["n"] - seq["g"]
                else:
                    stats[f"group_within_n_{mod}"] = 0
                    stats[f"group_within_a_{mod}"] = 0
                    stats[f"group_within_nu_{mod}"] = 0
            # 跨模态诊断使用各自有效 token 的 masked mean，仅用于观测，不形成训练 pooled 头。
            zi = F.normalize(masked_token_mean(img_tokens.detach(), valid_i), dim=-1)
            zt = F.normalize(masked_token_mean(txt_tokens.detach(), semantic_t), dim=-1)
            paired_valid = valid_i.any(dim=1) & semantic_t.any(dim=1)
            if bool(paired_valid.any()):
                stats["cross_cos_sim"] = (
                    (zi * zt).sum(-1)[paired_valid].mean())
            else:
                stats["cross_cos_sim"] = Evidence.unavailable("NO_VALID_PAIRED_TOKEN")
            for mod, n_x, C_x in (("img", n_tok_i, C_tok_i), ("txt", n_tok_t, C_tok_t)):
                if n_x.item() >= 2:
                    stats[f"token_std_{mod}"] = Evidence.valid(
                        std_from_moments(n_x, C_x).mean(), n=int(n_x.item()))
                else:
                    stats[f"token_std_{mod}"] = Evidence.unavailable(
                        "INSUFFICIENT_N_LT_2", n=int(n_x.item()))
                rank = covariance_rank_evidence(n_x, C_x)
                stats[f"token_top1_energy_{mod}"] = rank["top1"]
                stats[f"token_pr_over_d_{mod}"] = rank["pr_over_d"]
                stats[f"token_rank_r_{mod}"] = rank["r"]
    stats["semantic_text_tokens"] = semantic_t.sum().detach()
    stats["control_text_tokens"] = (valid_t & ~semantic_t).sum().detach()
    # 文本自重建 token 准确率（排除 pad）：recon_txt 是 CE，曲线看不出实际解码正确率。
    # argmax 要遍历有效位置×词表，属于纯监控；与其他重诊断项同频，避免非诊断步额外扫描 logits。
    if full_diagnostics:
        with torch.no_grad():
            # txt_self_logits 已只含 valid 位置且按行优先排列；无需再对 [B,L,V] argmax。
            if txt_self_logits.numel() > 0:
                pred = txt_self_logits.detach().argmax(-1)
                stats["txt_acc"] = (pred == txt[txt_valid]).float().mean()
            else:
                stats["txt_acc"] = torch.zeros((), device=device)
    # token IPR / within-between 诊断；旧 readout_cos/pooled/align_std 不再伪造。
    if full_diagnostics:
        with torch.no_grad():
            # IPR 证据自带 n<3/零迹/非有限原因，不再用 clamp 伪造成有限值。
            if token_rank_i is not None:
                stats["token_ipr_img"] = token_rank_i
            if token_rank_t is not None:
                stats["token_ipr_txt"] = token_rank_t
            if token_between is not None:
                for mod, decomp in token_between.items():
                    stats[f"token_within_n_{mod}"] = decomp["n"]
                    stats[f"token_between_g_{mod}"] = decomp["g"]
                    if decomp["n"] >= 2 and decomp["g"] >= 1:
                        nw = torch.tensor(float(decomp["n"]))
                        rank_w = covariance_rank_evidence(nw, decomp["Cw"])
                        stats[f"token_within_pr_over_d_{mod}"] = rank_w["pr_over_d"]
                        stats[f"token_within_top1_energy_{mod}"] = rank_w["top1"]
                    if decomp["g"] >= 2:
                        ng = torch.tensor(float(decomp["g"]))
                        rank_b = covariance_rank_evidence(ng, decomp["Cb"])
                        stats[f"token_between_pr_over_d_{mod}"] = rank_b["pr_over_d"]
                        stats[f"token_between_top1_energy_{mod}"] = rank_b["top1"]
                        mean_len = float(decomp["n"]) / float(decomp["g"])
                        stats[f"token_between_mean_len_{mod}"] = mean_len
                    else:
                        stats[f"token_between_pr_over_d_{mod}"] = Evidence.unavailable(
                            "INSUFFICIENT_SEQUENCES_G_LT_2", n=decomp["g"])
            # 跨 microbatch/DDP 的 window 与跨 step EMA 是不同统计口径：
            # window 为精确并集；EMA 的 N/G 为分数计数，只作历史混合诊断。
            # eval 的 observe 走 training=False，不读不写历史；因此这里也不能
            # 把上一训练步遗留的 window/EMA 当成当前 eval batch 的序列证据。
            if model.training and hasattr(model, "memory_bank"):
                for scale in ("window", "ema_fast", "ema_slow"):
                    for mod in ("image", "text"):
                        decomp = model.memory_bank.query_sequence_decomposition(
                            mod, "token", scale=scale)
                        if decomp is None:
                            continue
                        prefix = f"mbar_seq_{scale}_{mod}"
                        n_value = float(decomp["n"].detach().cpu())
                        g_value = float(decomp["g"].detach().cpu())
                        # n/g are independent exact sequence counts; retain them
                        # even when W/B matrices are unavailable for spectrum.
                        stats[f"{prefix}_n"] = n_value
                        stats[f"{prefix}_g"] = g_value
                        if not decomp["within_valid"]:
                            stats[f"{prefix}_within_pr_over_d"] = Evidence.unavailable(
                                "W_G_NOT_RECOVERED_FROM_PRE_V3_OR_FLAT_OBSERVE",
                                n=int(n_value))
                            continue
                        nu_value = n_value - g_value
                        stats[f"{prefix}_within_nu"] = nu_value
                        stats[f"{prefix}_mean_len"] = n_value / max(g_value, 1.0)
                        exact_count = scale == "window"
                        d_value = int(decomp["W"].size(0))
                        if scale == "window":
                            stats[f"{prefix}_within_rank_cap"] = min(
                                max(int(n_value - g_value), 0), d_value)
                            stats[f"{prefix}_between_rank_cap"] = min(
                                max(int(g_value) - 1, 0), d_value)
                        if n_value >= 2 or not exact_count:
                            # Exact disjoint sequences give rank(W) <= N-G. EMA N/G
                            # are fractional mixture counts, so only the matrix-height
                            # bound d is valid there, not a fabricated integer N-G.
                            w_cap = (stats[f"{prefix}_within_rank_cap"]
                                     if scale == "window" else d_value)
                            rank_w = covariance_rank_evidence(
                                decomp["n"], decomp["W"], rank_cap=w_cap,
                                exact_count=exact_count)
                            stats[f"{prefix}_within_pr_over_d"] = rank_w["pr_over_d"]
                            stats[f"{prefix}_within_top1_energy"] = rank_w["top1"]
                            if rank_w["rank99"] is not None:
                                stats[f"{prefix}_within_rank99"] = rank_w["rank99"]
                            stats[f"{prefix}_within_trace_frac"] = (
                                decomp["W"].diagonal().sum()
                                / decomp["C"].diagonal().sum().clamp_min(1e-12))
                        else:
                            stats[f"{prefix}_within_pr_over_d"] = Evidence.unavailable(
                                "INSUFFICIENT_N_LT_2", n=int(n_value))
                        if g_value >= 2.0 or not exact_count:
                            b_cap = (stats[f"{prefix}_between_rank_cap"]
                                     if scale == "window" else d_value)
                            rank_b = covariance_rank_evidence(
                                decomp["g"], decomp["B"], rank_cap=b_cap,
                                exact_count=exact_count)
                            stats[f"{prefix}_between_pr_over_d"] = rank_b["pr_over_d"]
                            stats[f"{prefix}_between_top1_energy"] = rank_b["top1"]
                            if rank_b["rank99"] is not None:
                                stats[f"{prefix}_between_rank99"] = rank_b["rank99"]
                            stats[f"{prefix}_between_trace_frac"] = (
                                decomp["B"].diagonal().sum()
                                / decomp["C"].diagonal().sum().clamp_min(1e-12))
                        else:
                            stats[f"{prefix}_between_pr_over_d"] = Evidence.unavailable(
                                "INSUFFICIENT_SEQUENCES_G_LT_2", n=int(g_value))

    # M̄ 的 slow 方差赤字与 fast−slow 漂移只在其消费者启用时记录：Adapt-M5 读取
    # adapt_gate_space；完整逐空间状态可用 dev/diag_mbar.py 从 checkpoint 离线检查，
    # 避免每次诊断写 16 条无人消费的曲线。
    mbar_spaces = set()
    if getattr(cfg, "adapt_gate_enabled", False):
        _adapt_space = getattr(cfg, "adapt_gate_space", "token")
        mbar_spaces.add("token" if _adapt_space in ("align", "pooled") else _adapt_space)
    if full_diagnostics and mbar_spaces and hasattr(model, "memory_bank"):
        for mod in ("image", "text"):
            for space in sorted(mbar_spaces):
                diag = model.memory_bank.health_diagnostics(mod, space)
                if diag is not None:
                    def_m, delta_m = diag
                    stats[f"mbar_def_{mod}_{space}"] = float(def_m)
                    stats[f"mbar_delta_{mod}_{space}"] = float(delta_m)

    if model.training and bool(getattr(cfg, "z_output_center", False)):
        model.update_z_output_center(img_tokens, valid_i, txt_tokens, semantic_t)

    if return_contrib:
        # 与 total 使用完全相同的 gate/world-size；recon/cross 在原始 parts 中拆成
        # 图像与文本，这里保留总损失的组合键，便于逐项求和与总 loss 对账。
        gate_factor = {
            "jepa": 1.0, "recon": 1.0, "cross": 1.0, "text_comp": 1.0,
            "grounded_text_comp": 1.0, "style_meta_invariance": 1.0,
            "grounded_phrase_ce": 1.0, "grounded_region_attn": 1.0,
            "decoder_region_attn": 1.0,
            "spt": 1.0,
            "spt_fiber_image": 1.0, "spt_fiber_text": 1.0,
            "spt_ou_fiber_image": 1.0,
            "pgsa_nrs": 1.0,
            "native_pool": 1.0,
            "native_pool_residual": 1.0,
            "raw_teacher_mean": 1.0,
            "native_token": 1.0,
            "token_spectral": world, "token_trace": world,
            "pooled_mean_pr": 1.0,
            "co_train_window_pr": 1.0, "co_train_mean_pr": 1.0,
            "sample_contrast": 1.0,
            "escape_loss": world, "align_higher": world,
            "ssm_spec": 1.0, "gram_anchor": 1.0, "token_anchor": 1.0,
            "token_center_anchor": 1.0,
            "token_frontend_center_anchor": 1.0,
            "cross_pred": 1.0,
            "psi_readout": gates["psi_read"], "psi_stop": gates["psi_read"],
            "psi_var": world * gates["psi_reg"],
            "psi_h_var": world * gates["psi_reg"],
            "psi_h_cov": world * gates["psi_reg"],
            "psi_consist": gates["psi_change"], "psi_nontriv": gates["psi_change"],
            "psi_gen": gates["psi_change"], "flow": 1.0, "flow_cond": 1.0,
            "score_dsm": 1.0, "score_anchor": gates["score_anchor"],
            "z_mean_energy_barrier": 1.0,
        }
        contrib = {
            f"loss_contrib_{key}": (value * gate_factor[key]).detach()
            for key, value in base.items()
        }
        trace_steps = os.environ.get("JEPA_GRAD_TRACE_STEPS", "")
        if os.environ.get("JEPA_GRAD_TRACE") and step in {
                int(s) for s in trace_steps.split(",") if s.strip()}:
            # 只读逐损失梯度探针：复用当前图，对少量代表参数求 grad。retain_graph
            # 保证随后 total.backward 仍可执行；不修改参数或训练梯度。
            probe_params = []
            for modname in ("image_online", "text_online"):
                enc = getattr(model, modname)
                block = enc.frontend.blocks[-1]
                probe_params.append((f"{modname}.frontend.last", block.mlp[-1].weight))
                core_block = enc.core.blocks[-1] if hasattr(enc.core, "blocks") else None
                if core_block is not None:
                    probe_params.append((f"{modname}.core.last", core_block.mlp[-1].weight))
            if getattr(model, "shared_online", None) is not None:
                probe_params.append(("shared.core.last",
                                     model.shared_online.blocks[-1].mlp[-1].weight))
            # 冻结前端（C18/C20 配方）的 last-block 权重不需要梯度；autograd.grad
            # 遇到不需要梯度的输入会整体报错，因此先过滤。对比头是新增探针，
            # 用于比较它和主损失在头/核心上的梯度量级。
            probe_params = [(n, p) for n, p in probe_params if p.requires_grad]
            if getattr(model, "sample_contrast", None) is not None:
                for _n, _p in model.sample_contrast.named_parameters():
                    if _p.ndim > 1 and _p.requires_grad:
                        probe_params.append((f"sample_contrast.{_n}", _p))
                        break
            if getattr(model, "sample_pool", None) is not None:
                probe_params.append(("sample_pool.query", model.sample_pool.query))
                if hasattr(model.sample_pool, "q_down"):
                    probe_params.append(("sample_pool.q_down", model.sample_pool.q_down.weight))
            weighted_losses = {
                "jepa": base["jepa"], "recon": base["recon"], "cross": base["cross"],
                "token_spectral": world * base["token_spectral"],
                "escape": world * base["escape_loss"],
                "higher": world * base["align_higher"],
                "gram_anchor": base["gram_anchor"],
                "token_anchor": base["token_anchor"],
                "cross_pred": base["cross_pred"],
                "sample_contrast": base["sample_contrast"],
                "native_pool": float(getattr(cfg, "native_pool_distill_weight", 0.0)
                                     or 0.0) * base["native_pool"],
                "native_pool_residual": float(getattr(
                    cfg, "native_pool_residual_weight", 0.0) or 0.0)
                    * base["native_pool_residual"],
                "psi_readout": base["psi_readout"] * gates["psi_read"],
                "psi_var": world * gates["psi_reg"] * base["psi_var"],
                "psi_h_var": world * gates["psi_reg"] * base["psi_h_var"],
                "psi_h_cov": world * gates["psi_reg"] * base["psi_h_cov"],
                "psi_stop": base["psi_stop"] * gates["psi_read"],
                "score_dsm": base["score_dsm"],
                "score_anchor": base["score_anchor"] * gates["score_anchor"],
            }
            grad_records = {}
            for loss_name, loss_tensor in weighted_losses.items():
                try:
                    grads = torch.autograd.grad(
                        loss_tensor, [p for _, p in probe_params],
                        retain_graph=True, allow_unused=True)
                except RuntimeError as exc:
                    grad_records[loss_name] = {"error": str(exc)[:200]}
                    continue
                grad_records[loss_name] = {
                    name: (None if g is None else float(g.detach().float().norm()))
                    for (name, _), g in zip(probe_params, grads)
                }
            stats["grad_trace"] = grad_records
        if return_weighted:
            weighted = {key: value * gate_factor[key] for key, value in base.items()}
            return total, parts, stats, contrib, weighted
        return total, parts, stats, contrib
    return total, parts, stats


