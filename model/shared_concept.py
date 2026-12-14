"""DEV §2.2.80：文本锚定的在线概念分类器（默认关闭的实验损失）。

设计边界：

- 文本侧用 **停梯度** 的 pooled 文本 Z 训练线性概念头 ``W``；图像侧用
  ``W.detach()`` 的余弦 logits 训练图像编码器。于是本项只对齐
  ``Z / ker W`` 的语义商空间，其余方向仍由 JEPA/重建/反塌缩约束。
- 词表是固定的视觉词 token id 集合；金标取该 caption 中出现的第一个词表
  词，同句其它词表词从负例中屏蔽（它们是同句正确词，不是负例）。
- 只读样本级辅助读出，不接 reader/decoder/JEPA/Flow，不写 M̄/队列。
- 默认权重 0；B=1 逐样本有定义，无跨 batch 统计。
"""
from __future__ import annotations

import math

import torch
import torch.nn.functional as F


def masked_mean(tokens: torch.Tensor, valid: torch.Tensor) -> torch.Tensor:
    """有效 token 的等权均值；全空行返回零。"""
    if tokens.ndim != 3 or valid.shape != tokens.shape[:2]:
        raise ValueError("masked_mean 需要 [B,L,d] tokens 与 [B,L] valid")
    w = valid.to(device=tokens.device, dtype=tokens.dtype).unsqueeze(-1)
    denom = w.sum(dim=1).clamp_min(1.0)
    return (tokens * w).sum(dim=1) / denom


def concept_labels(
    txt_ids: torch.Tensor,
    valid_t: torch.Tensor,
    lexicon_ids: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """从干净 caption token ids 提取词表金标。

    返回 ``(present, gold, active)``：

    - ``present`` ``[B,M]``：该行 caption 出现过的词表词；
    - ``gold`` ``[B]``：出现的第一个词表词下标（无出现时为 0，必须由
      ``active`` 排除）；
    - ``active`` ``[B]``：至少出现一个词表词且文本有效行非空。
    """
    if txt_ids.ndim != 2 or valid_t.shape != txt_ids.shape:
        raise ValueError("concept_labels 需要 [B,L] txt_ids/valid_t")
    if lexicon_ids.ndim != 1 or lexicon_ids.numel() < 2:
        raise ValueError("lexicon_ids 必须是一维且至少两个词")
    ids = lexicon_ids.to(device=txt_ids.device, dtype=txt_ids.dtype)
    present = (txt_ids.unsqueeze(-1) == ids.view(1, 1, -1))
    present = present & valid_t.to(device=txt_ids.device, dtype=torch.bool).unsqueeze(-1)
    present_any = present.any(dim=1)
    gold = present_any.to(torch.float32).argmax(dim=1)
    # 若同句已出现词表全部词，屏蔽其它正例后没有负例，CE 恒为 0；这种行
    # 不提供任务信号，必须排除，不能当作“预测正确”。
    n_present = present_any.sum(dim=1)
    active = (present_any.any(dim=1) & valid_t.any(dim=1)
              & (n_present < lexicon_ids.numel()))
    return present_any, gold, active


def _concept_logits(
    pooled: torch.Tensor,
    weight: torch.Tensor,
    tau: float,
) -> torch.Tensor:
    z = F.normalize(pooled.float(), dim=-1, eps=1e-6)
    w = F.normalize(weight.float(), dim=-1, eps=1e-6)
    return (z @ w.t()) / float(tau)


def balanced_candidate_logits(
    pooled: torch.Tensor,
    weight: torch.Tensor,
    cand_idx: torch.Tensor,
    cand_mask: torch.Tensor | None = None,
    tau: float = 0.07,
) -> torch.Tensor:
    r"""DEV §2.2.88：冻结锚在逐样本候选集上的受限 logits。

    ``pooled`` ``[B,D]``、``weight`` ``[C,D]``、``cand_idx`` ``[B,K]`` 与
    ``cand_mask`` ``[B,K]``；返回 ``[B,K]``。``cand_mask`` 为 False 的位置被
    置为 ``-1e4``（右侧 pad 的虚假候选）。锚 ``weight`` 恒被 detach：本项只
    让图像侧接收梯度，不允许头共适应（C313 的失败模式）。
    """
    if pooled.ndim != 2 or weight.ndim != 2:
        raise ValueError("balanced_candidate_logits 需要 [B,D] pooled 与 [C,D] weight")
    if float(tau) <= 0.0 or not math.isfinite(float(tau)):
        raise ValueError("balanced_candidate tau 必须为有限正数")
    if pooled.size(1) != weight.size(1):
        raise ValueError("pooled 与 weight 的特征维度必须一致")
    if cand_idx.ndim != 2 or cand_idx.size(0) != pooled.size(0):
        raise ValueError("cand_idx 必须是 [B,K] 且 B 与 pooled 一致")
    if cand_idx.dtype != torch.long:
        raise ValueError("cand_idx 必须是 long")
    if int(cand_idx.min()) < 0 or int(cand_idx.max()) >= weight.size(0):
        raise ValueError("cand_idx 越界")
    if cand_mask is not None:
        if cand_mask.shape != cand_idx.shape:
            raise ValueError("cand_mask 必须与 cand_idx 同形状")
        if cand_mask.dtype != torch.bool:
            raise ValueError("cand_mask 必须是 bool")
    logits = _concept_logits(pooled, weight.detach(), tau)
    out = logits.gather(1, cand_idx)
    if cand_mask is not None:
        out = out.masked_fill(~cand_mask, -1e4)
    return out


def balanced_candidate_concept_loss(
    head: torch.nn.Module,
    img_tokens: torch.Tensor,
    valid_i: torch.Tensor,
    cand_idx: torch.Tensor,
    gold_idx: torch.Tensor,
    cand_mask: torch.Tensor | None = None,
    *,
    tau: float = 0.07,
    image_weight: float = 1.0,
):
    r"""返回 ``(total, loss, info)``：冻结锚 + 平衡候选的图像侧受限 CE。

    与 ``shared_concept_loss`` 的差别只有两点：分母限制到样本自己的候选集
    ``cand_idx``（§2.2.79 D2 的 \(\log K\) 地板），以及金标按候选集内位置
    给出（数据集层面 gold 平衡由挖掘保证，§2.2.88）。锚行 detach、文本路
    不参与；B=1 逐样本精确 CE，无跨样本统计。
    """
    if float(tau) <= 0.0 or not math.isfinite(float(tau)):
        raise ValueError("balanced_candidate tau 必须为有限正数")
    if head.weight.ndim != 2:
        raise ValueError("head.weight 必须是 [C,D]")
    if gold_idx.ndim != 1 or gold_idx.size(0) != cand_idx.size(0):
        raise ValueError("gold_idx 必须是 [B] 且与 cand_idx 一致")
    if int(gold_idx.min()) < 0 or int(gold_idx.max()) >= cand_idx.size(1):
        raise ValueError("gold_idx 越界")
    pooled = masked_mean(img_tokens, valid_i)
    logits = balanced_candidate_logits(
        pooled, head.weight, cand_idx, cand_mask, tau=tau)
    loss = F.cross_entropy(logits, gold_idx)
    info = {
        "rows": int(cand_idx.size(0)),
        "k_mean": float(cand_idx.size(1)),
        "tau": float(tau),
    }
    return float(image_weight) * loss, loss, info


def class_balance_weights(
    prior: torch.Tensor,
    beta: float,
    max_weight: float = 0.0,
) -> torch.Tensor | None:
    r"""DEV §2.2.81：\(\omega_c=\pi_c^{-\beta}/\sum_{\pi>0}\pi^{1-\beta}\)。

    只在有正先验的类上归一化，使 \(\sum_c\pi_c\omega_c=1\)（样本平均权重
    1）；先验为 0 的类权重为 0（它们不会作为金标出现）。``beta<=0`` 返回
    ``None``（等价于等权，不进入加权路径）。

    ``max_weight>0`` 时对归一化后的权重做上截断（不再重整化），用于 B=1
    的方差控制：长尾类原始权重可达 \(1/(K\pi)\sim 10^2\)，单样本会把概念项
    推成总损失的数倍并触发全局梯度裁剪。截断后期望权重质量
    \(S=\sum_c\pi_c\omega_c\le1\)，固定点不变（仍为 \(\pi\omega/S\)），只是
    梯度尺度不增。C317 预注册 \(\beta=1\)、``max_weight=1``。
    """
    if float(beta) <= 0.0:
        return None
    p = prior.detach().float().clamp_min(0.0)
    obs = p > 0.0
    if not bool(obs.any()):
        raise ValueError("class_balance 需要至少一个正先验类")
    q = p[obs]
    w = q.pow(-float(beta))
    w = w / (q * w).sum()
    if float(max_weight) > 0.0:
        w = w.clamp_max(float(max_weight))
    out = torch.zeros_like(p)
    out[obs] = w
    return out


def _weighted_ce(
    logits: torch.Tensor,
    gold: torch.Tensor,
    weights: torch.Tensor | None,
) -> torch.Tensor:
    ce = F.cross_entropy(logits, gold, reduction="none")
    if weights is None:
        return ce.mean()
    return (ce * weights.to(device=ce.device, dtype=ce.dtype)).mean()


def shared_concept_loss(
    head: torch.nn.Module,
    img_tokens: torch.Tensor,
    txt_tokens: torch.Tensor,
    valid_i: torch.Tensor,
    valid_t: torch.Tensor,
    txt_ids: torch.Tensor,
    lexicon_ids: torch.Tensor,
    *,
    tau: float = 0.07,
    image_weight: float = 1.0,
    text_weight: float = 1.0,
    min_rows: int = 1,
    class_prior: torch.Tensor | None = None,
    class_balance: float = 0.0,
    class_balance_cap: float = 0.0,
    logit_bias: torch.Tensor | None = None,
    logit_bias_ema: float = 0.0,
    logit_bias_state: torch.Tensor | None = None,
    logit_bias_ready: torch.Tensor | None = None,
    update_bias: bool = False,
    multi_positive: bool = False,
    center: torch.Tensor | None = None,
    center_text: torch.Tensor | None = None,
    image_map=None,
):
    r"""返回 ``(total, image_loss, text_loss, info)``。

    ``total`` 是已乘 ``image_weight/text_weight`` 的标量和；两路都只在
    有词表金标的行上计算。文本路的表示 detach，图像路的 ``W`` detach；
    因此文本路只更新 head，图像路只更新图像编码器。

    ``class_prior``/``class_balance`` 启用 §2.2.81 的类平衡重加权：先验是
    训练流的 gold 类边缘，β>0 时逐行 CE 乘以 \(\omega_y\)（归一化到样本
    平均权重 1）。β=0 与旧的等权路径逐位等价。

    ``logit_bias`` 启用 §2.2.82 的参考类均值锚定：两路 logits 都减去固定
    向量 \(b\)（由 p0h 图像参考集预计算），不改变逐样本权重；``None`` 时
    逐位等价于 C315 的未校准路径。

    ``logit_bias_ema>0`` 启用 §2.2.89 的跨 step EMA 追踪：
    \(b_{t+1}=(1-\alpha)b_t+\alpha\,\bar u_t\)，\(\bar u_t\) 是图像侧全类
    logits 的 batch 均值（detach）。状态在 ``logit_bias_state``（模型 buffer），
    首次更新用当前 batch 初始化；``update_bias=False`` 时只读不写（评测路径）。
    """
    if float(tau) <= 0.0:
        raise ValueError("shared_concept tau 必须 >0")
    if head.weight.ndim != 2 or head.weight.size(0) != lexicon_ids.numel():
        raise ValueError("shared_concept head 输出维度必须等于 lexicon_ids 长度")
    if float(class_balance) < 0.0:
        raise ValueError("shared_concept class_balance 必须 >=0")
    if not math.isfinite(float(class_balance_cap)) or float(class_balance_cap) < 0.0:
        raise ValueError("shared_concept class_balance_cap 必须为有限非负数")
    if float(class_balance_cap) > 0.0 and float(class_balance) <= 0.0:
        raise ValueError("class_balance_cap>0 需要 class_balance>0")
    if bool(multi_positive) and float(class_balance) > 0.0:
        raise ValueError(
            "multi_positive 与 class_balance 互斥（逐词平衡需单独推导）")
    if not math.isfinite(float(logit_bias_ema)) or not 0.0 <= float(logit_bias_ema) <= 1.0:
        raise ValueError("logit_bias_ema 必须在 [0,1]")
    if center is not None and torch.as_tensor(center).numel() != img_tokens.size(-1):
        raise ValueError("shared_concept center 长度必须等于 Z 维度")
    if center_text is not None and torch.as_tensor(center_text).numel() != txt_tokens.size(-1):
        raise ValueError("shared_concept center_text 长度必须等于 Z 维度")

    def _img_feat():
        """图像侧读出特征：§2.2.101 的接口中心化 / 正交桥（默认都是恒等）。"""
        pooled = masked_mean(img_tokens, valid_i)
        if image_map is not None:
            return image_map(pooled)
        if center is not None:
            return pooled - center.view(1, -1).to(device=pooled.device, dtype=pooled.dtype)
        return pooled

    def _txt_feat(detach: bool):
        pooled = masked_mean(txt_tokens.detach() if detach else txt_tokens, valid_t)
        if center_text is not None:
            return pooled - center_text.view(1, -1).to(
                device=pooled.device, dtype=pooled.dtype)
        return pooled

    bias = None
    if logit_bias is not None:
        bias = torch.as_tensor(logit_bias, dtype=torch.float32)
        if bias.ndim != 1 or bias.numel() != lexicon_ids.numel():
            raise ValueError("logit_bias 长度必须等于 lexicon 长度")
        if not bool(torch.isfinite(bias).all()):
            raise ValueError("logit_bias 必须为有限值")
        bias = bias.to(device=img_tokens.device)
    bias_ema_norm = None
    if float(logit_bias_ema) > 0.0:
        if logit_bias_state is None:
            raise ValueError("logit_bias_ema>0 需要 logit_bias_state（模型 buffer）")
        state = logit_bias_state
        if not torch.is_tensor(state) or state.numel() != lexicon_ids.numel():
            raise ValueError("logit_bias_state 必须是长度=lexicon 的张量")
        cur = _concept_logits(
            _img_feat(), head.weight.detach(), tau
        ).detach().float().mean(dim=0)
        with torch.no_grad():
            ready = bool(logit_bias_ready.item()) if logit_bias_ready is not None else True
            if update_bias:
                if not ready:
                    state.copy_(cur.to(device=state.device, dtype=state.dtype))
                    if logit_bias_ready is not None:
                        logit_bias_ready.fill_(True)
                else:
                    state.mul_(1.0 - float(logit_bias_ema)).add_(
                        cur.to(device=state.device, dtype=state.dtype),
                        alpha=float(logit_bias_ema))
            bias = state.detach().to(device=img_tokens.device, dtype=torch.float32)
            bias_ema_norm = float(bias.norm())
    weights = None
    weight_stats: dict[str, float] = {}
    if float(class_balance) > 0.0:
        if class_prior is None:
            raise ValueError("class_balance>0 需要 class_prior")
        prior = torch.as_tensor(class_prior, dtype=torch.float32)
        if prior.ndim != 1 or prior.numel() != lexicon_ids.numel():
            raise ValueError(
                "class_prior 长度必须等于 lexicon 长度")
        if not bool(torch.isfinite(prior).all()):
            raise ValueError("class_prior 必须为有限值")
        weights = class_balance_weights(prior, class_balance, class_balance_cap)
        weight_stats = {
            "weight_max": float(weights.max()),
            "weight_mass": float((prior.clamp_min(0.0) * weights).sum()),
        }
        if weights is not None:
            weights = weights.to(device=img_tokens.device)
    present, gold, active = concept_labels(txt_ids, valid_t, lexicon_ids)
    n_active = int(active.sum().item())
    info = {
        "active_rows": n_active,
        "image_rows": 0,
        "text_rows": 0,
        "gold_classes": int(torch.unique(gold[active]).numel()) if n_active else 0,
    }
    if weights is not None:
        info["prior_classes"] = int((weights > 0).sum().item())
        info["prior_max"] = float(prior.max())
        info.update(weight_stats)
    if bias is not None:
        info["logit_bias_norm"] = float(bias.norm())
    if bias_ema_norm is not None:
        info["bias_ema_norm"] = bias_ema_norm
    weight = head.weight
    device = img_tokens.device
    if n_active < max(1, int(min_rows)):
        zero_i = _concept_logits(_img_feat(), weight, tau).sum() * 0.0
        zero_t = _concept_logits(_txt_feat(False), weight, tau).sum() * 0.0
        return zero_i + zero_t, zero_i, zero_t, info

    # 同句其它词表词是正确词，不能作为负例；把它们从分母中屏蔽。
    gold_onehot = F.one_hot(gold, num_classes=lexicon_ids.numel()).to(torch.bool)
    neg_mask = present & ~gold_onehot
    active_i = active & valid_i.any(dim=1)
    active_t = active & valid_t.any(dim=1)

    if bool(multi_positive):
        # DEV §2.2.83：同句所有词表词都是正例，目标为 P 上的均匀分布。
        target = present.float()
        target = target / target.sum(dim=1, keepdim=True).clamp_min(1.0)
        if float(text_weight) > 0.0:
            text_logits = _concept_logits(_txt_feat(True), weight, tau)
            if bias is not None:
                text_logits = text_logits - bias.view(1, -1)
            if bool(active_t.any()):
                logp = F.log_softmax(text_logits, dim=-1)
                loss_t = -(target[active_t] * logp[active_t]).sum(-1).mean()
            else:
                loss_t = text_logits.sum() * 0.0
        else:
            loss_t = torch.zeros((), device=device)
        if float(image_weight) > 0.0:
            image_logits = _concept_logits(_img_feat(), weight.detach(), tau)
            if bias is not None:
                image_logits = image_logits - bias.view(1, -1)
            if bool(active_i.any()):
                logp = F.log_softmax(image_logits, dim=-1)
                loss_i = -(target[active_i] * logp[active_i]).sum(-1).mean()
            else:
                loss_i = image_logits.sum() * 0.0
        else:
            loss_i = torch.zeros((), device=device)
        info["image_rows"] = int(active_i.sum().item())
        info["text_rows"] = int(active_t.sum().item())
        if n_active:
            k = present[active].sum(dim=1).float()
            info["multi_words_mean"] = float(k.mean())
            info["multi_target_entropy"] = float(k.log().mean())
        total = float(image_weight) * loss_i + float(text_weight) * loss_t
        return total, loss_i, loss_t, info

    if float(text_weight) > 0.0:
        text_logits = _concept_logits(_txt_feat(True), weight, tau)
        if bias is not None:
            text_logits = text_logits - bias.view(1, -1)
        text_logits = text_logits.masked_fill(neg_mask, -1e4)
        if bool(active_t.any()):
            loss_t = _weighted_ce(text_logits[active_t], gold[active_t], weights)
            if weights is not None:
                info["text_weight_mean"] = float(weights[gold[active_t]].mean())
        else:
            loss_t = text_logits.sum() * 0.0
    else:
        loss_t = torch.zeros((), device=device)

    if float(image_weight) > 0.0:
        image_logits = _concept_logits(_img_feat(), weight.detach(), tau)
        if bias is not None:
            image_logits = image_logits - bias.view(1, -1)
        image_logits = image_logits.masked_fill(neg_mask, -1e4)
        if bool(active_i.any()):
            loss_i = _weighted_ce(image_logits[active_i], gold[active_i], weights)
            if weights is not None:
                info["image_weight_mean"] = float(weights[gold[active_i]].mean())
        else:
            loss_i = image_logits.sum() * 0.0
    else:
        loss_i = torch.zeros((), device=device)

    info["image_rows"] = int(active_i.sum().item())
    info["text_rows"] = int(active_t.sum().item())
    total = float(image_weight) * loss_i + float(text_weight) * loss_t
    return total, loss_i, loss_t, info
