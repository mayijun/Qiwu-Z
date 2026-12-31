"""PGSA-NRS 共享噪声语义不变性损失（opt-in，图像 + 文本分支往返）。

编码器只在语义 base/商空间上是生成过程的逆；同一样本训练时可共享同一细节
噪声起点 ``shared_noise``，但不能让噪声泄漏进共同 Z。本模块对每个可用模态做
往返：

- 图像：``Z -> image_decoder -> denormalize/clamp -> image_online -> Z``；
- 文本：``Z -> text_decoder(logits) -> argmax ids -> text_online -> Z``，并附加
  detached clean logits 的 KL 约束，使 text decoder 在 fiber 扰动下保持语义
  token 分布（避免 argmax 的离散路径切断 decoder 梯度）。

共享噪声起点先投影到 PGSA noise_basis（fiber），再扰动 decoder 输入；重编码
后的语义 anchor 对齐原 anchor（默认 stop-grad 目标，避免塌缩为常数）。

噪声共享边界：**只在同一模态内共享**（例如同一条图像的多个重建/配对视图复用
同一 ``shared_noise_image``；同一条文本的多个视图复用 ``shared_noise_text``）。
图像与文本的不可预测细节统计不同，跨模态复用同一条噪声样本会施加人为耦合；
因此两个模态默认各自独立采样噪声，只有单模态激活时才接受 legacy 通用
``shared_noise`` 参数。
"""
import torch
import torch.nn.functional as F

from model.encoder import masked_token_mean
from model.image_recon import denormalize_image


def deterministic_shared_noise(batch, rank, *, seed=20261229, step=0,
                               micro_index=0, device=None):
    """生成配对/重复调用可复现的模态内共享噪声 `(noise_image, noise_text)`。

    两条噪声分别用 `seed + 1000003*step + micro_index` 与 `+7919` 作为种子，
    仅在各自模态内复用；返回 `[B,rank]` float32 tensor。空形状返回 `(None, None)`。
    """
    batch = int(batch)
    rank = int(rank)
    if batch <= 0 or rank <= 0:
        return None, None
    dev = torch.device("cpu") if device is None else device
    gen = torch.Generator(device=dev)
    base = int(seed) + 1000003 * int(step or 0) + int(micro_index or 0)
    gen.manual_seed(base)
    img = torch.randn(batch, rank, generator=gen, device=dev, dtype=torch.float32)
    gen.manual_seed(base + 7919)
    txt = torch.randn(batch, rank, generator=gen, device=dev, dtype=torch.float32)
    return img, txt


def _zero_like(*tensors):
    for t in tensors:
        if torch.is_tensor(t):
            return t.float().sum() * 0.0
    return torch.zeros((), requires_grad=True)


def _empty_info():
    return {
        "pgsa_nrs_invariance": 0.0,
        "pgsa_nrs_invariance_mse": 0.0,
        "pgsa_nrs_invariance_cos": 0.0,
        "pgsa_nrs_invariance_noise_norm": 0.0,
        "pgsa_nrs_invariance_image_noise_norm": 0.0,
        "pgsa_nrs_invariance_valid": 0.0,
        "pgsa_nrs_invariance_image_valid": 0.0,
        "pgsa_nrs_invariance_text_valid": 0.0,
        "pgsa_nrs_invariance_text": 0.0,
        "pgsa_nrs_invariance_text_mse": 0.0,
        "pgsa_nrs_invariance_text_cos": 0.0,
        "pgsa_nrs_invariance_text_logit_kl": 0.0,
        "pgsa_nrs_invariance_text_noise_norm": 0.0,
    }


def _cfg_float(cfg, name, default):
    val = getattr(cfg, name, default)
    return float(default if val is None else val)


def shared_noise_semantic_invariance_loss(
        model, state, cfg, img_tokens, img_anchor, valid_i, *,
        txt_tokens=None, txt_anchor=None, valid_t=None, pad_id=None,
        shared_noise_image=None, shared_noise_text=None, shared_noise=None):
    """计算图像/文本分支模态内共享噪声语义不变性原始损失与诊断信息。

    ``shared_noise_image`` / ``shared_noise_text`` 为模态内复用噪声起点 [B,k]；
    未提供时每个激活模态各自独立采样，**不跨模态共享**。``shared_noise`` 仅在
    恰有一个模态激活时作为该模态噪声兼容入口；两模态同时激活时传入会抛错。

    ``raw_loss`` 尚未乘外层 ``pgsa_nrs_invariance_weight``。任何前置条件不满足
    的分支 fail-closed 跳过；若所有分支均无效或公共噪声形状非法，返回零损失与
    valid=0 诊断。
    """
    zero = _zero_like(img_tokens, img_anchor, txt_tokens, txt_anchor)
    info = _empty_info()
    if state is None or not bool(
            float(state.basis_valid.detach().item()) > 0.5):
        return zero, info
    has_image = (
        torch.is_tensor(img_tokens) and img_tokens.ndim == 3
        and hasattr(model, "image_decoder") and hasattr(model, "image_online")
    )
    has_text = (
        torch.is_tensor(txt_tokens) and txt_tokens.ndim == 3
        and hasattr(model, "text_decoder") and hasattr(model, "text_online")
    )
    if not has_image and not has_text:
        return zero, info
    ref_t = img_tokens if has_image else txt_tokens
    dim = int(ref_t.shape[-1])
    batch = int(ref_t.shape[0])
    if has_image and (not torch.is_tensor(valid_i)
                      or tuple(valid_i.shape) != tuple(img_tokens.shape[:2])):
        has_image = False
    if has_text and (not torch.is_tensor(valid_t)
                     or tuple(valid_t.shape) != tuple(txt_tokens.shape[:2])):
        has_text = False
    if not has_image and not has_text:
        return zero, info
    basis = state.noise_basis.detach().to(
        device=ref_t.device, dtype=torch.float32)
    if (basis.ndim != 2 or int(basis.shape[0]) != dim
            or basis.numel() == 0 or int(basis.shape[1]) == 0):
        return zero, info
    rank = int(basis.shape[1])
    if shared_noise is not None and has_image and has_text:
        raise ValueError(
            "shared_noise 不能跨模态复用；请分别使用 "
            "shared_noise_image / shared_noise_text")
    if shared_noise is not None:
        if has_image and shared_noise_image is None:
            shared_noise_image = shared_noise
        elif has_text and shared_noise_text is None:
            shared_noise_text = shared_noise

    def _prep_noise(noise, branch_name):
        if noise is None:
            return torch.randn(
                batch, rank, device=ref_t.device, dtype=torch.float32)
        noise = torch.as_tensor(
            noise, device=ref_t.device, dtype=torch.float32)
        if (noise.ndim != 2 or int(noise.shape[0]) != batch
                or int(noise.shape[1]) != rank):
            return None
        return noise

    noise_image = _prep_noise(shared_noise_image, "image") if has_image else None
    noise_text = _prep_noise(shared_noise_text, "text") if has_text else None
    if (has_image and noise_image is None) or (has_text and noise_text is None):
        # 明确传入的模态噪声形状非法：fail-closed 该分支，避免误用跨模态/错形状噪声。
        if has_image and shared_noise_image is not None:
            has_image = False
        if has_text and shared_noise_text is not None:
            has_text = False
        if not has_image and not has_text:
            return zero, info

    scale = _cfg_float(cfg, "pgsa_nrs_invariance_noise_scale", 0.1)
    mse_w = _cfg_float(cfg, "pgsa_nrs_invariance_mse_weight", 1.0)
    cos_w = _cfg_float(cfg, "pgsa_nrs_invariance_cos_weight", 1.0)
    image_w = _cfg_float(cfg, "pgsa_nrs_invariance_image_weight", 1.0)
    text_w = _cfg_float(cfg, "pgsa_nrs_invariance_text_weight", 1.0)
    logit_w = _cfg_float(cfg, "pgsa_nrs_invariance_text_logit_weight", 0.1)
    stopgrad_target = bool(getattr(
        cfg, "pgsa_nrs_invariance_stopgrad_target", True))

    raw_total = zero
    image_valid = False
    text_valid = False
    eps_image = (noise_image @ basis.t()) if has_image else None  # [B,d]
    eps_text = (noise_text @ basis.t()) if has_text else None

    if has_image and image_w > 0.0:
        eps_i = eps_image
        imp_scale = scale * eps_i.to(dtype=img_tokens.dtype)
        valid_f = valid_i.to(device=img_tokens.device, dtype=img_tokens.dtype)
        z_pert = img_tokens + imp_scale.unsqueeze(1) * valid_f.unsqueeze(-1)
        pred = model.image_decoder(z_pert, valid=valid_i)
        if isinstance(pred, (tuple, list)):
            pred = pred[0]
        pixels = denormalize_image(cfg, pred, clamp=True).clamp(0.0, 1.0)
        enc_out = model.image_online(pixels)
        if isinstance(enc_out, (tuple, list)) and len(enc_out) >= 2:
            z_rec_i, valid_rec_i = enc_out[0], enc_out[1]
            a_rec = masked_token_mean(z_rec_i.float(), valid_rec_i)
            if img_anchor is None:
                target = masked_token_mean(img_tokens.float(), valid_i)
            else:
                target = img_anchor.float()
            if stopgrad_target:
                target = target.detach()
            mse_i = F.mse_loss(a_rec, target)
            cos_i = F.cosine_similarity(a_rec, target, dim=-1).mean()
            raw_i = image_w * (mse_w * mse_i + cos_w * (1.0 - cos_i))
            raw_total = raw_total + raw_i
            image_valid = True
            info.update({
                "pgsa_nrs_invariance_image_valid": 1.0,
                "pgsa_nrs_invariance_mse": float(mse_i.detach().float()),
                "pgsa_nrs_invariance_cos": float(cos_i.detach().float()),
                "pgsa_nrs_invariance_image_noise_norm": float(
                    eps_i.detach().float().norm(dim=-1).mean()),
                "pgsa_nrs_invariance_noise_norm": float(
                    eps_i.detach().float().norm(dim=-1).mean()),
            })

    if has_text and text_w > 0.0:
        eps_t = eps_text
        tp_scale = scale * eps_t.to(dtype=txt_tokens.dtype)
        valid_f = valid_t.to(device=txt_tokens.device, dtype=txt_tokens.dtype)
        z_pert = txt_tokens + tp_scale.unsqueeze(1) * valid_f.unsqueeze(-1)
        logits_pert = model.text_decoder(z_pert, valid=valid_t)
        if isinstance(logits_pert, (tuple, list)):
            logits_pert = logits_pert[0]
        if torch.is_tensor(logits_pert) and logits_pert.ndim == 3:
            with torch.no_grad():
                logits_clean = model.text_decoder(
                    txt_tokens.detach(), valid=valid_t)
                if isinstance(logits_clean, (tuple, list)):
                    logits_clean = logits_clean[0]
            pred_ids = logits_pert.detach().argmax(dim=-1)
            enc_out = model.text_online(
                pred_ids, pad_id=pad_id, valid=valid_t)
            if isinstance(enc_out, (tuple, list)) and len(enc_out) >= 2:
                z_rec_t, valid_rec_t = enc_out[0], enc_out[1]
                a_rec = masked_token_mean(z_rec_t.float(), valid_rec_t)
                if txt_anchor is None:
                    target = masked_token_mean(txt_tokens.float(), valid_t)
                else:
                    target = txt_anchor.float()
                if stopgrad_target:
                    target = target.detach()
                mse_t = F.mse_loss(a_rec, target)
                cos_t = F.cosine_similarity(a_rec, target, dim=-1).mean()
                if torch.is_tensor(logits_clean) and logits_clean.shape == logits_pert.shape:
                    logp = F.log_softmax(logits_pert.float(), dim=-1)
                    pt = F.softmax(logits_clean.detach().float(), dim=-1)
                    kl_tok = F.kl_div(logp, pt, reduction="none").sum(dim=-1)
                    m_t = valid_t.to(device=kl_tok.device, dtype=kl_tok.dtype)
                    kl = (kl_tok * m_t).sum() / m_t.sum().clamp_min(1.0)
                else:
                    kl = (logits_pert.float().sum() * 0.0)
                raw_t = text_w * (
                    mse_w * mse_t + cos_w * (1.0 - cos_t) + logit_w * kl)
                raw_total = raw_total + raw_t
                text_valid = True
                info.update({
                    "pgsa_nrs_invariance_text_valid": 1.0,
                    "pgsa_nrs_invariance_text": float(
                        raw_t.detach().float()),
                    "pgsa_nrs_invariance_text_mse": float(
                        mse_t.detach().float()),
                    "pgsa_nrs_invariance_text_cos": float(
                        cos_t.detach().float()),
                    "pgsa_nrs_invariance_text_logit_kl": float(
                        kl.detach().float()),
                    "pgsa_nrs_invariance_text_noise_norm": float(
                        eps_t.detach().float().norm(dim=-1).mean()),
                })
                if not image_valid:
                    info["pgsa_nrs_invariance_noise_norm"] = float(
                        eps_t.detach().float().norm(dim=-1).mean())

    valid_any = image_valid or text_valid
    info["pgsa_nrs_invariance"] = float(raw_total.detach().float())
    info["pgsa_nrs_invariance_valid"] = 1.0 if valid_any else 0.0
    if not bool(torch.isfinite(raw_total).all()):
        info["pgsa_nrs_invariance"] = 0.0
        info["pgsa_nrs_invariance_valid"] = 0.0
        return zero, info
    return raw_total, info
