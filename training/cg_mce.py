"""DEV §2.2.266：CG-MCE-M 同 caption 嵌套掩码上下文条件 token 软分布蒸馏。

默认关闭（``cg_mce_enabled=False`` / ``cg_mce_weight=0.0``）时不创建教师拷贝、
不调用本模块、不改变既有损失与 state_dict。启用时：

- 学生视图：现有 ``txt_masked``（掩码集 ``M_S``，由 ``mask_text`` 生成）经在线
  ``text_online`` → ``txt_from_img`` → ``text_decoder``；
- 目标位置 ``E ⊆ M_S``：在 ``replaced_txt`` 上按 ``cg_mce_target_ratio`` 抽取；
- 教师视图：把 ``txt`` 只按 ``E`` 掩码（``M_T=E``），经冻结 EMA 分支
  ``text_target`` → ``txt_from_img_target`` → ``text_decoder_target``（全 no_grad）；
  教师因此比学生多看到同 caption 的 ``A=M_S \\ E`` 上下文，且 ``E`` 在两侧都被掩码；
- 在训练模式下无须跨样本统计：逐目标位置算
  ``CE(softmax(teacher/τ_T), softmax(student/τ_Z))`` 后按目标位置等权平均；
  ``E=∅`` 时返回与 ``txt_ctx`` 计算图相连的精确 0（不执行教师/学生额外前向）。

所有结论边界见 ``math/dev.md`` §2.2.266 与
``lean-math/LeanMath/InfoTheory/MaskedTokenConditionalCE.lean``；本文件只实现候选，
不改变 C812/C815 预注册或默认开关。
"""

import torch
import torch.nn.functional as F


def build_cg_mce_target_mask(replaced_txt, target_ratio):
    """在 ``replaced_txt``（[B,L] bool）上抽目标位置 ``E``。

    ``target_ratio >= 1`` 时取全部 ``replaced_txt``（仅作消融边界；此时教师/学生
    掩码视图相同，初始化若教师=学生则梯度为零）。否则每个被掩位置独立以
    ``target_ratio`` 概率进入 ``E``。
    """
    ratio = float(target_ratio)
    if ratio >= 1.0:
        return replaced_txt.clone()
    probs = torch.rand(
        replaced_txt.shape, device=replaced_txt.device, dtype=torch.float32)
    return replaced_txt & (probs < ratio)


def cg_mce_loss(
    model,
    cfg,
    txt,
    valid_t,
    txt_ctx,
    replaced_txt,
    img_tgt,
    img_tgt_valid,
    pad_id,
    mask_id,
    *,
    student_source_tokens=None,
    student_source_valid=None,
    decoder_source_tokens=None,
    decoder_source_valid=None,
    decoder_valid=None,
    target_mask=None,
    student_logits=None,
    student_logits_valid=None,
):
    """计算 CG-MCE-M 软教师 token CE，返回 ``(loss, info)``。

    ``txt_ctx`` 是在线 ``text_online(txt_masked)``（学生掩码上下文表示）；
    ``student_source_tokens/valid`` 是学生 reader 的图像源 token（与跨模态文本路径
    同口径，通常为 ``img_tokens`` 或 C302 源）；``img_tgt/img_tgt_valid`` 是 EMA
    ``image_target(img)`` 输出，供教师 reader/decoder 使用。``decoder_source_tokens``
    非空时（``decoder_source_cross_attn`` 或 ``cross_text_source_access=append``），
    学生 decoder 用该源、教师 decoder 用 ``img_tgt``。

    ``student_logits/student_logits_valid`` 非空时复用既有跨模态文本路径已经算出的
    学生词表 logits（形状 ``[N_valid,V]``，``student_logits_valid`` 为对应 ``[B,L]``
    位置掩码）；仅当学生视图与既有跨模态文本路径逐位一致时由调用方安全传入，
    此时跳过重复的学生 reader/decoder 前向，梯度仍经共享 logits 回传到学生路径。
    """
    zero = txt_ctx.sum() * 0.0
    tau_t = float(getattr(cfg, "cg_mce_tau_teacher", 1.0))
    tau_z = float(getattr(cfg, "cg_mce_tau_student", 1.0))
    target_ratio = float(getattr(cfg, "cg_mce_target_ratio", 0.5))
    hard_anchor = float(getattr(cfg, "cg_mce_hard_anchor", 0.0))
    info = {
        "valid": False,
        "positions": 0,
        "candidate_positions": int(replaced_txt.sum().detach().item()),
        "extra_context_positions": 0,
        "loss": None,
        "teacher_entropy": None,
        "teacher_top1": None,
        "student_top1": None,
        "teacher_true_prob": None,
        "kl": None,
        "soft_grad_norm": None,
        "soft_hard_grad_diff": None,
        "hard_ce": None,
        "tau_teacher": tau_t,
        "tau_student": tau_z,
        "hard_anchor": hard_anchor,
        "student_logits_reused": student_logits is not None,
    }
    if target_mask is None:
        target_mask = build_cg_mce_target_mask(replaced_txt, target_ratio)
    target_mask = (target_mask.to(device=txt.device, dtype=torch.bool)
                   & replaced_txt.to(device=txt.device, dtype=torch.bool)
                   & valid_t.to(device=txt.device, dtype=torch.bool)
                   & (txt != int(pad_id)))
    if student_logits is not None:
        if student_logits_valid is None:
            raise ValueError("student_logits 需要同时提供 student_logits_valid")
        student_logits_valid = student_logits_valid.to(
            device=txt.device, dtype=torch.bool)
        target_mask = target_mask & student_logits_valid
    n_targets = int(target_mask.sum().detach().item())
    extra_context = replaced_txt.to(device=txt.device, dtype=torch.bool) & ~target_mask
    info["positions"] = n_targets
    info["extra_context_positions"] = int(extra_context.sum().detach().item())
    if n_targets == 0:
        return zero, info

    teacher_decoder = getattr(model, "text_decoder_target", None)
    teacher_reader = getattr(model, "txt_from_img_target", None)
    text_target = getattr(model, "text_target", None)
    if teacher_decoder is None or teacher_reader is None or text_target is None:
        raise RuntimeError(
            "cg_mce_enabled=True 但模型缺少教师拷贝 text_decoder_target / "
            "txt_from_img_target / text_target")

    if student_source_tokens is None:
        raise ValueError("CG-MCE 需要 student_source_tokens（图像源 token）")
    if student_source_valid is None:
        raise ValueError("CG-MCE 需要 student_source_valid")

    decoder_kwargs_student = {"return_logits": False}
    decoder_kwargs_teacher = {"return_logits": False}
    if decoder_valid is not None:
        decoder_kwargs_student["valid"] = decoder_valid
        decoder_kwargs_teacher["valid"] = decoder_valid
    if decoder_source_tokens is not None:
        decoder_kwargs_student["source"] = decoder_source_tokens
        decoder_kwargs_student["source_valid"] = decoder_source_valid
        decoder_kwargs_teacher["source"] = img_tgt
        decoder_kwargs_teacher["source_valid"] = img_tgt_valid

    # 学生路径：只用在线权重与 txt_ctx（学生掩码视图的编码）；梯度经 reader/decoder。
    # 若调用方已算出同视图的跨模态文本 logits，则直接复用并跳过重复学生前向。
    s_rows = None
    s_logits_reused = None
    if student_logits is not None:
        sel = target_mask[student_logits_valid]
        if int(sel.numel()) != int(student_logits.size(0)):
            raise ValueError(
                "student_logits 行数与 student_logits_valid 不匹配："
                f"{int(student_logits.size(0))} vs {int(sel.numel())}")
        s_logits_reused = student_logits[sel]
        if int(s_logits_reused.size(0)) != int(target_mask.sum().item()):
            raise ValueError("student_logits 选中行数与目标位置数不匹配")
    else:
        s_z = model.txt_from_img(
            txt_ctx, student_source_tokens,
            q_valid=valid_t, source_valid=student_source_valid)
        s_hidden = model.text_decoder(s_z, **decoder_kwargs_student)
        s_rows = s_hidden[target_mask]

    # 教师路径：stop-grad + 冻结 EMA 拷贝；教师只看 E 被掩的视图（多看到 A）。
    with torch.no_grad():
        teacher_input = txt.masked_fill(target_mask, int(mask_id))
        teacher_ctx, _ = text_target(teacher_input, pad_id=pad_id)
        t_z = teacher_reader(
            teacher_ctx, img_tgt, q_valid=valid_t, source_valid=img_tgt_valid)
        t_hidden = teacher_decoder(t_z, **decoder_kwargs_teacher)
        t_rows = t_hidden[target_mask].detach()

    labels = txt[target_mask]
    chunk = int(getattr(cfg, "cg_mce_chunk_rows", 256) or 256)
    n_rows = int(labels.size(0))
    loss_sum = None
    # 统计量按 detached 行累积，避免把统计图带进反向。
    stat = {
        "entropy": 0.0,
        "top1_t": 0.0,
        "top1_z": 0.0,
        "true_prob": 0.0,
        "kl": 0.0,
        "soft_grad_norm": 0.0,
        "grad_diff": 0.0,
        "hard_ce": 0.0,
    }
    with torch.no_grad():
        teacher_head = teacher_decoder.head
    for start in range(0, n_rows, max(1, chunk)):
        end = min(n_rows, start + max(1, chunk))
        # 显式 fp32 softmax/CE，避免 bf16 autocast 下词表 log-softmax 精度损失。
        if s_logits_reused is not None:
            s_logits = s_logits_reused[start:end].float()
        else:
            s_logits = model.text_decoder.head(
                s_rows[start:end].float()).float()
        log_p_z = F.log_softmax(s_logits / tau_z, dim=-1)
        labels_c = labels[start:end]
        with torch.no_grad():
            t_logits = teacher_head(t_rows[start:end].float()).float()
            log_p_t = F.log_softmax(t_logits / tau_t, dim=-1)
            p_t = log_p_t.exp()
            if hard_anchor > 0.0:
                # M10：q_α=(1−α)p_T+α e_y；α=1 时 q 为 one-hot，安全处理 log 0。
                q = p_t * (1.0 - hard_anchor)
                q.scatter_add_(
                    1, labels_c.unsqueeze(1),
                    torch.full((q.size(0), 1), hard_anchor,
                               dtype=q.dtype, device=q.device))
                log_q = torch.where(
                    q > 0,
                    q.clamp_min(torch.finfo(q.dtype).tiny).log(),
                    torch.zeros_like(q))
            else:
                q = p_t
                log_q = log_p_t
            # 反向 CE 用同一有效目标 q，但保留 log_p_z 的图。
            q_const = q.detach()
        ce_c_grad = -(q_const * log_p_z).sum(dim=-1)
        loss_sum = ce_c_grad.sum() if loss_sum is None else loss_sum + ce_c_grad.sum()
        with torch.no_grad():
            log_p_z_d = log_p_z.detach()
            p_z_d = log_p_z_d.exp()
            entropy_c = -(q * log_q).sum(dim=-1)
            kl_c = (q * (log_q - log_p_z_d)).sum(dim=-1)
            # ||grad logits soft|| = ||p_Z - q|| / tau_Z；记录无温度分子范数。
            soft_grad_norm_c = (p_z_d - q).pow(2).sum(dim=-1).sqrt()
            p_true_c = q.gather(1, labels_c.unsqueeze(1)).squeeze(1)
            # ||e_y - q||² = 1 - 2 q(y) + ∑_j q(j)²（M5/M10 梯度差范数）。
            grad_diff_sq = (
                1.0 - 2.0 * p_true_c + (q * q).sum(dim=-1)).clamp_min(0.0)
            hard_ce_c = -log_p_z_d.gather(1, labels_c.unsqueeze(1)).squeeze(1)
            stat["entropy"] += float(entropy_c.sum().item())
            stat["top1_t"] += float(
                (t_logits.argmax(dim=-1) == labels_c).float().sum().item())
            stat["top1_z"] += float(
                (s_logits.detach().argmax(dim=-1) == labels_c).float().sum().item())
            stat["true_prob"] += float(p_true_c.sum().item())
            stat["kl"] += float(kl_c.sum().item())
            stat["soft_grad_norm"] += float(soft_grad_norm_c.sum().item())
            stat["grad_diff"] += float(grad_diff_sq.sqrt().sum().item())
            stat["hard_ce"] += float(hard_ce_c.sum().item())
    loss = loss_sum / float(n_rows)
    info.update({
        "valid": True,
        "loss": float(loss.detach().item()),
        "teacher_entropy": stat["entropy"] / n_rows,
        "teacher_top1": stat["top1_t"] / n_rows,
        "student_top1": stat["top1_z"] / n_rows,
        "teacher_true_prob": stat["true_prob"] / n_rows,
        "kl": stat["kl"] / n_rows,
        "soft_grad_norm": stat["soft_grad_norm"] / n_rows,
        "soft_hard_grad_diff": stat["grad_diff"] / n_rows,
        "hard_ce": stat["hard_ce"] / n_rows,
    })
    return loss, info
