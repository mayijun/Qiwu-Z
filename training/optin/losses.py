"""训练 opt-in 损失函数（默认关闭；由 training.losses 按配置分支懒加载）。"""

import math
from unittest import mock

import torch
import torch.nn.functional as F

from model.image_recon import image_reconstruction_mse
from model.cumulative_memory import (
    minimum_pr_spectral_from_moments,
    moment_autocast_disabled,
    moment_matmul,
    rank_adaptive_spectral_from_moments,
)
from training.losses import (
    _sequence_centered,
    position_centered_diagnostics,
    text_reconstruction_loss,
)


def _content_word_macro_ap(scores, labels, n_classes, eps=1e-12):
    """one-vs-rest macro AP：只对 batch 内有正例的类别取均值（无正例返回 None）。

    与 C407 探针同口径（逐类排序后按 precision-recall 曲线积分）；完全向量化，
    不在逐类循环里读标量，避免每个 microbatch 产生 V_c 次设备同步。
    """
    onehot = F.one_hot(labels, n_classes).to(scores.dtype)          # [M,V_c]
    order = scores.detach().argsort(dim=0, descending=True)         # [M,V_c]
    hit = onehot.gather(0, order)
    tp = hit.cumsum(dim=0)
    ranks = torch.arange(1, hit.size(0) + 1, device=hit.device, dtype=hit.dtype)
    precision = tp / ranks.unsqueeze(1)
    positives = hit.sum(dim=0)
    present = positives > 0
    if not bool(present.any()):
        return None
    ap = ((precision * hit).sum(dim=0) / positives.clamp_min(eps))[present]
    return float(ap.mean())



def content_word_head_loss(reader_out, ce_valid, target_ids, head_weight_matrix,
                           ids_tensor, pad_id):
    """DEV §2.2.130 (130.1)：reader 输出上的丢弃式内容词辅助头。

    ``L_cw = CE(U z_j, w_j)``，``reader_out`` [B,L,d] 是 ``txt_from_img`` 的 reader
    输出（送进 text decoder 之前），``ce_valid`` [B,L] 与跨模态文本 CE 完全同口径，
    ``target_ids`` [B,L] 是干净目标 id，``head_weight_matrix`` 是 U（[V_c,d]、无 bias），
    ``ids_tensor`` [V_c] 是固定顺序的内容词 id（U 的第 i 行对应 ``ids_tensor[i]``）。

    只对 ``ce_valid`` 内、label 命中内容词 id 集合的位置计算；空集合返回与
    ``reader_out`` / U 计算图相连的精确零并置 ``valid=False``，不报错。
    该头只读 reader 输出，不读源 token、decoder 隐状态或任何干净答案副本。

    返回 ``(loss, info)``；``info`` 含 valid/rows/loss/top1/ap/classes/ids。
    """
    ids_tensor = ids_tensor.to(device=target_ids.device)
    n_classes = int(ids_tensor.numel())
    zero = reader_out.sum() * 0.0 + head_weight_matrix.sum() * 0.0
    info = {"valid": False, "rows": 0, "loss": None, "top1": None, "ap": None,
            "classes": n_classes, "ids": ids_tensor.detach()}
    if n_classes == 0:
        return zero, info
    valid = ce_valid.to(device=target_ids.device, dtype=torch.bool)
    if pad_id is not None:
        valid = valid & (target_ids != int(pad_id))
    if not bool(valid.any()):
        return zero, info
    labels_raw = target_ids[valid]
    sorted_ids, order = torch.sort(ids_tensor)
    pos = torch.searchsorted(sorted_ids, labels_raw).clamp_(max=n_classes - 1)
    hit = sorted_ids[pos] == labels_raw
    if not bool(hit.any()):
        return zero, info
    rows = reader_out[valid][hit]
    # U 的行序是调用方给的固定顺序，sorted 位置必须映射回原始行号。
    labels = order[pos[hit]]
    logits = rows @ head_weight_matrix.t()
    loss = F.cross_entropy(logits, labels)
    with torch.no_grad():
        top1 = (logits.argmax(dim=-1) == labels).to(torch.float32).mean()
        ap = _content_word_macro_ap(logits, labels, n_classes)
    info = {"valid": True, "rows": int(labels.numel()), "loss": float(loss.detach()),
            "top1": float(top1), "ap": ap, "classes": n_classes,
            "ids": ids_tensor.detach()}
    return loss, info



def centered_prediction_loss(pred, target, valid=None, eps=1e-6):
    """Per-sequence token-centered cosine residual (DEV C3, default off).

    The mean is computed independently for every sequence over valid tokens,
    never across the batch.  Positions whose detached target residual has
    norm<=eps are excluded from both numerator and denominator: zero-vector
    cosine is not evidence of a correct prediction.  Empty/all-degenerate
    sequences return a zero connected to pred and count=0/valid=False.
    """
    if pred.shape != target.shape:
        raise ValueError(f"pred/target shape mismatch: {pred.shape} vs {target.shape}")
    if pred.ndim != 3:
        raise ValueError(f"expected [B,L,d], got {tuple(pred.shape)}")
    if valid is None:
        valid = torch.ones(pred.shape[:2], dtype=torch.bool, device=pred.device)
    valid = valid.to(device=pred.device, dtype=torch.bool)
    mask = valid.unsqueeze(-1).to(pred.dtype)
    count = valid.sum(dim=1).clamp_min(1).to(pred.dtype)
    pred_mean = (pred * mask).sum(dim=1) / count.unsqueeze(-1)
    target_mean = (target * mask).sum(dim=1) / count.unsqueeze(-1)
    pred_c = (pred - pred_mean.unsqueeze(1)) * mask
    target_c = (target - target_mean.unsqueeze(1)) * mask
    # Target is stop-gradient in the JEPA branch; detach only for the gate so
    # no thresholding gradient is introduced through the validity decision.
    target_norm = target_c.detach().float().norm(dim=-1)
    use = valid & (target_norm > float(eps))
    cos = F.cosine_similarity(pred_c, target_c, dim=-1)
    weights = use.to(cos.dtype)
    denom = weights.sum()
    zero = pred.sum() * 0.0
    loss = torch.where(denom > 0, ((1.0 - cos) * weights).sum() / denom.clamp_min(1.0), zero)
    info = {"count": int(use.sum().detach().cpu()),
            "valid": bool(denom.detach() > 0),
            "target_residual_norm_mean": float(target_norm[valid].mean().detach().cpu())
            if bool(valid.any()) else 0.0}
    return loss, info



def semantic_cone_loss(pool_i, pool_t, mean_i, mean_t, valid_rows,
                       tau=0.5, text_weight=0.0, eps=1e-6, proj=None):
    """DEV §2.2.119.4 语义锥：中心化配对余弦低于 τ 时施力（hinge），锥内不施力。

    ``pool_i``/``pool_t`` 为 [B,d] masked-mean pooled Z；``mean_i``/``mean_t`` 必须是
    与它**同空间**的运行均值（2026-12-15 起为模型上的 ``cone_z_mean_*`` 专用 EMA，
    由 ``commit_semantic_cone_means`` 每个 optimizer step 提交）。**不可**复用
    ``np_z_mean_*``：那是 ``sample_pooled`` 空间的均值，错中心会让 ``z−μ`` 被两模态
    共有常量偏移主导、余弦与样本无关地饱和（Lean C1 型陷阱，实测训练内 cos .69 而
    eval 中心化 cos .008）。图像侧恒保留梯度；``text_weight=0`` 时文本侧 stop-grad
    （只把图像拉进文本帧，文本表示按构造不变），>0 时文本侧也受同一 hinge。
    零向量（塌缩）给出 cos=0 ⇒ hinge=τ>0，故塌缩**不会被奖励**；但零向量处的余弦
    梯度为 0，这一项无法让塌缩自救——反塌缩仍由既有 escape/var 项负责。
    B=1 边界：均值是跨 microbatch 的 EMA，不是当前样本自身；只有 ``B·g=1`` 的首个
    提交会让均值恰好等于当步唯一样本（该步中心化为零、梯度为 0），此后 EMA 含历史
    样本即恢复非零梯度。
    边界：这是 pooled 级共享内容的单侧约束，不是 token/decoder 约束；τ 的可行区间
    由 caption 有损度决定（见 §2.2.119.4 的只读精度曲线）。
    """
    if pool_i.ndim != 2 or pool_t.ndim != 2:
        raise ValueError("semantic_cone_loss 需要 [B,d] pooled Z")
    if pool_i.shape != pool_t.shape:
        raise ValueError("semantic_cone_loss 需要两模态同维 pooled Z")
    mi = mean_i.reshape(1, -1).to(device=pool_i.device, dtype=pool_i.dtype)
    mt = mean_t.reshape(1, -1).to(device=pool_t.device, dtype=pool_t.dtype)
    zi = pool_i - mi
    zt = pool_t - mt
    # DEV §2.2.119.4(10k)：可选锚正交补投影。proj 对称幂等、核含冻结锚行空间，
    # 故 ∂L/∂z = P·∂L/∂u 同时满足 ⟪g,a⟫=0 与 ⟪g,z−μ⟫=0（Lean
    # AnchorComplementCone.anchor_complement_stationary），冻结锚余弦一阶不变。
    # proj=None 时逐位旧路径。
    if proj is not None:
        p = proj.to(device=pool_i.device, dtype=zi.dtype)
        zi = zi @ p
        zt = zt @ p
    # 只按配对有效性筛行：范数≈0（塌缩）的行**不旁路**，因为 F.cosine_similarity
    # 对零向量返回 0，于是 hinge=τ>0 —— 塌缩会被罚，而不是被跳过。
    use = valid_rows.to(device=pool_i.device, dtype=torch.bool)
    zero = pool_i.sum() * 0.0
    if not bool(use.any()):
        return zero, {"valid": False, "count": 0, "cos_image": None,
                      "cos_image_raw": None,
                      "cos_text": None, "active_image": None, "active_text": None,
                      "proj": proj is not None}
    w = use.to(torch.float32)
    # 未中心化余弦：与 `cos_image` 同时上报，才能一眼区分「帧没动」与「均值口径错」。
    cos_i_raw = F.cosine_similarity(
        pool_i.detach().float(), pool_t.detach().float(), dim=-1, eps=float(eps))
    cos_i = F.cosine_similarity(
        zi.float(), zt.detach().float(), dim=-1, eps=float(eps))
    term_i = (F.relu(float(tau) - cos_i) * w).sum() / w.sum().clamp_min(1.0)
    # text_weight=0 时不构建文本侧梯度图；info 仍报告同一数值。
    zt_for_t = zt.float() if float(text_weight) > 0.0 else zt.detach().float()
    cos_t = F.cosine_similarity(
        zi.detach().float(), zt_for_t, dim=-1, eps=float(eps))
    term_t = (F.relu(float(tau) - cos_t) * w).sum() / w.sum().clamp_min(1.0)
    loss = term_i + float(text_weight) * term_t
    return loss, {
        "valid": True,
        "count": int(use.sum().detach().cpu()),
        "cos_image": float(cos_i[use].mean().detach().cpu()),
        "cos_image_raw": float(cos_i_raw[use].mean().detach().cpu()),
        "cos_text": float(cos_t[use].mean().detach().cpu()),
        "active_image": float((cos_i[use] < float(tau)).float().mean().detach().cpu()),
        "active_text": float((cos_t[use] < float(tau)).float().mean().detach().cpu()),
        "proj": proj is not None,
    }



def centered_cosine_anchor_loss(z, anchor, valid, active):
    """C15：逐序列有效位去均值后，仅在 active 位置计算余弦距离。

    中心化使用完整 valid 集合；active 只决定最终平均位置。空 active 返回
    连接 z 的精确零。返回 (loss, ctx_energy, anchor_energy)，能量为 detach
    的有效位置均方，供识别零居中向量；不把零向量余弦当作有效方向证据。
    """
    rz, _counts, mask = _sequence_centered(z, valid)
    ra, _amask, _ = _sequence_centered(anchor.detach(), valid)
    per_pos = 1.0 - F.cosine_similarity(rz, ra, dim=-1)
    use = active.to(device=z.device, dtype=per_pos.dtype) * mask.squeeze(-1)
    denom = use.sum()
    zero = z.sum() * 0.0
    loss = torch.where(denom > 0, (per_pos * use).sum() / denom.clamp_min(1.0), zero)
    d = int(z.size(-1))
    n_valid = mask.sum().clamp_min(1.0)
    ez = (rz.square().sum() / (n_valid * d)).detach()
    ea = (ra.square().sum() / (n_valid * d)).detach()
    return loss, ez, ea



def token_variance_floor_loss(z, valid=None, gamma=0.1, eps=1e-6):
    """§2.2.33：逐序列 token 居中总能量的 RMS 下限（B=1 可估计）。

    对每条合格序列（有效 token 数 N>=2）先算逐维居中方差
    ``v_j = (1/N) Σ_i (z_ij - mean_i z_·j)^2``，再算总能量
    ``v = mean_j v_j``，损失为 ``max(0, gamma - sqrt(v + eps))``，
    对合格序列取均值。只使用序列内 token，不做 batch/DDP 统计；N<2 或空序列
    整条旁路并返回连接 z 的精确零。

    与逐维 VICReg 下限不同，这里对**总能量**取下限：逐维 hinge 可能通过把强维
    方差搬到弱维来降低总能量，不能阻止 §4y 观测到的能量塌缩。该下限非尺度不变，
    补 cosine/Gram 的能量盲区；它不约束协方差方向，也不保证对齐。
    """
    if z.ndim != 3:
        raise ValueError(f"token_var 需要 [B,L,d]，实际 {tuple(z.shape)}")
    if not (math.isfinite(float(gamma)) and float(gamma) > 0.0):
        raise ValueError("token_var_gamma 必须是有限正数")
    if not (math.isfinite(float(eps)) and float(eps) > 0.0):
        raise ValueError("token_var_eps 必须是有限正数")
    zf = z.float()
    if valid is None:
        valid = torch.ones(zf.shape[:2], dtype=torch.bool, device=zf.device)
    else:
        valid = valid.to(device=zf.device, dtype=torch.bool)
    counts = valid.sum(dim=1)
    mask = valid.to(zf.dtype).unsqueeze(-1)
    counts_f = counts.clamp_min(1).to(zf.dtype)
    mean = (zf * mask).sum(dim=1, keepdim=True) / counts_f.view(-1, 1, 1)
    centered = (zf - mean) * mask
    var = centered.square().sum(dim=1) / counts_f.view(-1, 1)  # [B,d]
    energy = var.mean(dim=1)  # [B]
    per_seq = (float(gamma) - torch.sqrt(energy.clamp_min(0.0) + float(eps)))
    per_seq = per_seq.clamp_min(0.0)
    eligible = counts >= 2
    n_seq = int(eligible.sum().detach().cpu())
    zero = z.sum() * 0.0
    if n_seq == 0:
        return zero, {"valid": False, "sequences": 0, "tokens": 0,
                      "energy": None, "active_fraction": None}
    w = eligible.to(per_seq.dtype)
    loss = (per_seq * w).sum() / w.sum()
    e = energy[eligible].detach()
    info = {
        "valid": True,
        "sequences": n_seq,
        "tokens": int(counts[eligible].sum().detach().cpu()),
        "energy": float(e.mean().cpu()),
        "active_fraction": float((e < float(gamma) ** 2).to(e.dtype).mean().cpu()),
    }
    return loss, info



def rank_sensitive_token_loss(z, valid=None, eps=1e-8):
    """§2.2.255 / C775：逐样本文本 token 中心化谱的秩敏感势 ``L_rank^eps``。

    对每条有效 token 数 ``N>=2`` 的序列独立计算
    ``C = Yc^T Yc / N``、``r = min(d, N-1)``、
    ``L_rank^eps = r*(||C||_F^2 + eps)/(tr(C)^2 + eps) - 1``。
    该目标尺度不变、零点集为任意正尺度等谱紧框架，与 ``Φ=1-PR/r`` 同零点集但
    梯度放大 ``(r/PR)^2``；只使用序列内 token，不做 batch/DDP 统计（B=1 可估计）。
    ``N<2`` 或空序列整条旁路；全部旁路时返回连接 ``z`` 的精确零。
    """
    if z.ndim != 3:
        raise ValueError(f"token_rank_sensitive 需要 [B,L,d]，实际 {tuple(z.shape)}")
    if not (math.isfinite(float(eps)) and float(eps) > 0.0):
        raise ValueError("token_rank_sensitive_eps 必须是有限正数")
    if valid is None:
        valid = torch.ones(z.shape[:2], dtype=torch.bool, device=z.device)
    else:
        valid = valid.to(device=z.device, dtype=torch.bool)
    if valid.shape != z.shape[:2]:
        raise ValueError(
            f"valid shape {tuple(valid.shape)} != {tuple(z.shape[:2])}")
    zf = z.float()
    d = int(zf.size(-1))
    zero = z.sum() * 0.0
    losses = []
    lrank_values = []
    effrank_over_r_values = []
    r_values = []
    trace_values = []
    frob_values = []
    tokens = 0
    for b in range(zf.size(0)):
        idx = valid[b].nonzero(as_tuple=False).squeeze(-1)
        n = int(idx.numel())
        if n < 2:
            continue
        r = min(d, n - 1)
        if r <= 0:
            continue
        y = zf[b].index_select(0, idx)
        with moment_autocast_disabled(zf.device):
            yc = y - y.mean(dim=0, keepdim=True)
            cov = moment_matmul(yc.t(), yc) / float(n)
            trace = cov.diagonal().sum()
            frob = cov.square().sum()
            lrank = (float(r) * (frob + float(eps))
                     / (trace.square() + float(eps)) - 1.0)
        losses.append(lrank)
        lrank_values.append(float(lrank.detach().cpu()))
        tr = float(trace.detach().cpu())
        fb = float(frob.detach().cpu())
        trace_values.append(tr)
        frob_values.append(fb)
        r_values.append(r)
        if tr > 0.0 and fb > 0.0:
            effrank_over_r_values.append((tr * tr) / fb / float(r))
        tokens += n
    if not losses:
        return zero, {
            "valid": False, "sequences": 0, "tokens": 0,
            "r_mean": None, "l_rank_mean": None, "trace_mean": None,
            "frob_mean": None, "effrank_over_r_mean": None,
        }
    loss = torch.stack(losses).mean()
    info = {
        "valid": True,
        "sequences": len(losses),
        "tokens": tokens,
        "r_mean": float(sum(r_values)) / float(len(r_values)),
        "l_rank_mean": float(sum(lrank_values)) / float(len(lrank_values)),
        "trace_mean": float(sum(trace_values)) / float(len(trace_values)),
        "frob_mean": float(sum(frob_values)) / float(len(frob_values)),
        "effrank_over_r_mean": (
            float(sum(effrank_over_r_values)) / float(len(effrank_over_r_values))
            if effrank_over_r_values else None),
    }
    return loss, info



def whitened_anchor_projection_loss(z, anchor, valid=None, *, rho=0.01,
                                    r_cap=16, eps=1e-12):
    """C17：detach anchor 特征方向上的逐方向白化完整残差。

    每个序列独立居中并选择 ``lambda_i >= rho*lambda_max`` 的前 ``r_cap`` 个
    anchor 方向。U/lambda 全部 detach；单 token/空序列/零锚迹/非有限输入旁路。
    跨序列按有效 token 数加权，序列内部先对保留方向取平均。返回 (loss, info)。
    """
    if z.shape != anchor.shape:
        raise ValueError(f"C17 shape mismatch: {tuple(z.shape)} vs {tuple(anchor.shape)}")
    if not (math.isfinite(float(rho)) and 0.0 < float(rho) <= 1.0):
        raise ValueError("C17 rho must be finite and in (0, 1]")
    if int(r_cap) < 1:
        raise ValueError("C17 r_cap must be >= 1")
    if not (math.isfinite(float(eps)) and float(eps) >= 0.0):
        raise ValueError("C17 eps must be finite and non-negative")
    valid = torch.ones(z.shape[:2], dtype=torch.bool, device=z.device) if valid is None else valid
    valid = valid.to(device=z.device, dtype=torch.bool)
    rz, counts, _ = _sequence_centered(z, valid)
    ra, _, _ = _sequence_centered(anchor.detach(), valid)
    B, _, d = z.shape
    n_cpu = counts.detach().cpu().tolist()
    observed_tokens = int(counts.sum().detach().cpu())
    zero = z.sum() * 0.0
    reasons = {"empty_valid": 0, "singleton": 0, "zero_anchor_trace": 0,
               "nonfinite": 0}
    reason_tokens = {key: 0 for key in reasons}
    selected = []
    r_values = []
    top_lambdas = []
    last_lambdas = []

    def mark(reason, n):
        reasons[reason] += 1
        reason_tokens[reason] += int(n)

    # 选基和特征值不接入在线图；重根/阈值边界不构造 eigh 旋转导数。
    with torch.no_grad():
        for g in range(B):
            n = int(n_cpu[g])
            if n == 0:
                mark("empty_valid", n)
                continue
            if n == 1:
                mark("singleton", n)
                continue
            rmax = min(int(r_cap), d, n - 1)
            ag = ra[g]
            if (not bool(torch.isfinite(rz[g]).all().cpu())
                    or not bool(torch.isfinite(ag).all().cpu())):
                mark("nonfinite", n)
                continue
            cov_a = moment_matmul(ag.t(), ag) / float(n)
            cov_a = (0.5 * (cov_a + cov_a.t())).float()
            evals_all, evecs_all = torch.linalg.eigh(cov_a)
            if not bool(torch.isfinite(evals_all).all().cpu()):
                mark("nonfinite", n)
                continue
            evals = evals_all.flip(0)[:rmax].clamp_min(0.0)
            top = float(evals[0].cpu()) if evals.numel() else 0.0
            if not math.isfinite(top) or top <= float(eps):
                mark("zero_anchor_trace", n)
                continue
            keep = (evals >= float(rho) * top) & (evals >= float(eps))
            if not bool(keep.any().cpu()):
                mark("zero_anchor_trace", n)
                continue
            lam = evals[keep]
            # eigh 升序；flip 后取前 rmax，再按 keep 选择列。
            u = evecs_all.flip(1)[:, :rmax][:, keep]
            selected.append((g, n, u, lam))
            r_values.append(int(lam.numel()))
            top_lambdas.append(float(lam[0].cpu()))
            last_lambdas.append(float(lam[-1].cpu()))

    info_base = {
        "observed_tokens": observed_tokens,
        "reasons": reasons,
        "reason_tokens": reason_tokens,
    }
    if not selected:
        return zero, {
            "valid": False, "sequences": 0, "tokens": 0,
            "r_mean": None, "r_min": None, "r_max": None,
            "lambda_top_mean": None, "lambda_last_mean": None,
            "online_projection_energy_mean": None,
            "anchor_projection_energy_mean": None,
            "raw_loss": None, **info_base,
        }

    losses = []
    online_energies = []
    anchor_energies = []
    for g, n, u, lam in selected:
        zg = rz[g]
        residual = (zg - ra[g]) @ u
        per_direction = residual.square().sum(dim=0) / (float(n) * lam)
        losses.append(per_direction.mean())
        with torch.no_grad():
            online_proj = zg.detach() @ u
            online_e = (online_proj.square().sum(dim=0) / (float(n) * lam)).mean()
            anchor_proj = ra[g].detach() @ u
            anchor_e = (anchor_proj.square().sum(dim=0) / (float(n) * lam)).mean()
            online_energies.append(float(online_e.cpu()))
            anchor_energies.append(float(anchor_e.cpu()))

    token_weights = [n for _, n, _, _ in selected]
    nr = sum(token_weights)
    loss = sum(n * seq_loss for n, seq_loss in zip(token_weights, losses)) / float(nr)
    raw_value = float(loss.detach().cpu())
    info = {
        "valid": True,
        "sequences": len(selected),
        "tokens": nr,
        "r_mean": sum(r_values) / len(r_values),
        "r_min": min(r_values),
        "r_max": max(r_values),
        "lambda_top_mean": sum(top_lambdas) / len(top_lambdas),
        "lambda_last_mean": sum(last_lambdas) / len(last_lambdas),
        "online_projection_energy_mean": sum(online_energies) / len(online_energies),
        "anchor_projection_energy_mean": sum(anchor_energies) / len(anchor_energies),
        "raw_loss": raw_value,
        **info_base,
    }
    return loss, info



def sequence_energy_gated_pr_loss(z, valid=None, r_cap=4, energy_low=0.01,
                                  energy_high=0.03, eps=1e-12):
    """C8.3/C8.4：当前 microbatch 组内 PR，乘 detach 的绝对能量门。

    只使用 N>=2 的序列。Cw=Σ_g r_gᵀr_g, Σ=Cw/N_R；r=min(d,r_cap,Σ(N_g-1))。
    低能量时 γ=0，但 info.valid 仍表示 PR 数值是否有效；gate 单独记录。
    """
    if not (math.isfinite(energy_low) and math.isfinite(energy_high)
            and 0.0 < energy_low < energy_high):
        raise ValueError("energy gate requires finite 0 < energy_low < energy_high")
    if int(r_cap) < 1:
        raise ValueError("r_cap must be >= 1")
    valid = torch.ones(z.shape[:2], dtype=torch.bool, device=z.device) if valid is None else valid
    rz, counts, mask = _sequence_centered(z, valid)
    eligible = counts >= 2
    weights = eligible.to(z.dtype)
    n = counts.to(z.dtype) * weights
    nr = n.sum()
    d = int(z.size(-1))
    # 先按序列掩码清零，再合并所有合格序列的 centered rows。
    rows = (rz * eligible.view(-1, 1, 1).to(rz.dtype)).reshape(-1, d)
    cov = moment_matmul(rows.t(), rows) / nr.clamp_min(1.0)
    cov = 0.5 * (cov + cov.t())
    trace = cov.diagonal().sum()
    frob = cov.square().sum()
    local_rank = int(sum(min(d, max(0, int(c) - 1))
                         for c in counts.detach().cpu().tolist() if c >= 2))
    r = min(d, int(r_cap), local_rank)
    ez = (rz.square().sum(dim=(1, 2)) * weights).sum() / (nr * d).clamp_min(1.0)
    ez_detached = ez.detach()
    gamma = torch.clamp((ez_detached - energy_low) / (energy_high - energy_low),
                        min=0.0, max=1.0)
    numerical_valid = bool(
        r >= 2 and torch.isfinite(trace.detach()) and trace.detach() > float(eps)
        and torch.isfinite(frob.detach()))
    if numerical_valid:
        pr = (trace * trace) / frob.clamp_min(torch.finfo(frob.dtype).tiny)
        concentration = frob / (trace * trace).clamp_min(torch.finfo(trace.dtype).tiny)
        raw_pr = torch.relu(concentration - 1.0 / float(r)).square()
    else:
        pr = None
        raw_pr = z.sum() * 0.0
    # gamma detached；raw_pr 在无效时已为连接 z 的零。
    loss = gamma * raw_pr
    info = {
        "valid": numerical_valid,
        "gate": float(gamma.cpu()),
        "energy": float(ez_detached.cpu()),
        "r": int(r),
        "pr": float(pr.detach().cpu()) if pr is not None else None,
        "sequences": int(eligible.sum().detach().cpu()),
        "tokens": int(nr.detach().cpu()),
        "raw_loss": float(raw_pr.detach().cpu()),
    }
    return loss, info



def _topr_eigen_loss_fixed_basis(cov, beta, d, eps=1e-12):
    """Top-r 特征值平方误差；detach 特征基并注入固定基一阶梯度。

    直接对 ``eigvalsh`` 反传会在重复零/近零特征值处除以特征值差，可能产生
    NaN。这里前向取真实 top-r 特征值，反向使用
    ``G=(2/d) U_r diag(lambda_r-beta) U_r^T``。重根时 U_r 的选择任意，因此
    这是所选特征基下的次梯度，不是唯一或完整的特征向量旋转导数。
    """
    r = int(beta.numel())
    cov_detached = cov.detach().float()
    all_eigenvalues, eigenvectors = torch.linalg.eigh(cov_detached)
    finite = bool(torch.isfinite(all_eigenvalues).all().detach().cpu())
    trace = float(cov_detached.diagonal().sum().cpu())
    if not finite or not math.isfinite(trace) or trace <= eps:
        return None, {"trace": trace, "finite": finite}
    eigenvalues = all_eigenvalues.flip(0)[:r]
    eigenvectors = eigenvectors.flip(1)[:, :r]
    topr_trace = float(eigenvalues.sum().cpu())
    delta = eigenvalues - beta.to(device=cov.device, dtype=eigenvalues.dtype)
    actual = delta.square().sum() / float(d)
    # G 是 d(actual)/dΣ 的固定特征基表达式；全部量 detach，不构造 eigh 反向图。
    gram = eigenvectors @ torch.diag(delta) @ eigenvectors.t()
    grad_cov = (2.0 / float(d)) * gram
    linear = (cov * grad_cov.to(cov.dtype)).sum()
    # 前向值严格为 actual；去掉 linear 自身数值后，反向只保留上面的固定基梯度。
    loss = linear + (actual.to(cov.dtype) - linear.detach())
    return loss, {"trace": trace, "topr_trace": topr_trace, "finite": finite,
                  "lambda_min_topr": float(eigenvalues[-1].cpu())}



def anchor_spectral_interpolation_loss(z, anchor, valid=None, *, r_cap=16,
                                       eta=0.125, r99_fraction=0.99,
                                       min_anchor_energy=0.01,
                                       energy_low=0.01, energy_high=0.03,
                                       eps=1e-12):
    """C9.1–C9.4：逐序列 top-r 锚谱插值与共同 1/d 归一化。

    仅在 ``N>=2``、锚能量合格且 ``r_g>=2`` 的序列上计算。锚的 r99/β 与在线
    能量门均 detach；在线前 r 个特征值保留梯度。返回 ``(loss, info)``。

    这是 DEV 实验目标，不是完整矩阵谱接口或收敛证明。r99=1 时不强行提到 2；
    选中序列若在线零迹/非有限，整批谱项 invalid 并返回连接 z 的零。
    """
    if z.shape != anchor.shape:
        raise ValueError(f"C9 shape mismatch: {tuple(z.shape)} vs {tuple(anchor.shape)}")
    if int(r_cap) < 2:
        raise ValueError("C9 r_cap must be >= 2")
    if not (math.isfinite(eta) and 0.0 <= eta <= 1.0):
        raise ValueError("C9 eta must be finite in [0,1] for the first implementation")
    if not (0.0 < r99_fraction <= 1.0):
        raise ValueError("C9 r99_fraction must be in (0,1]")
    if not (math.isfinite(min_anchor_energy) and min_anchor_energy >= 0.0):
        raise ValueError("C9 min_anchor_energy must be finite and non-negative")
    if not (math.isfinite(energy_low) and math.isfinite(energy_high)
            and 0.0 < energy_low < energy_high):
        raise ValueError("C9 energy gate requires finite 0 < energy_low < energy_high")
    valid = torch.ones(z.shape[:2], dtype=torch.bool, device=z.device) if valid is None else valid
    valid = valid.to(device=z.device, dtype=torch.bool)
    rz, counts, _ = _sequence_centered(z, valid)
    ra, _, _ = _sequence_centered(anchor.detach(), valid)
    B, L, d = z.shape
    n_cpu = counts.detach().cpu().tolist()
    observed_tokens = int(counts.sum().detach().cpu())
    zero = z.sum() * 0.0
    reasons = {
        "empty_valid": 0, "singleton": 0, "rank_cap_lt_2": 0,
        "anchor_zero_trace": 0, "anchor_low_energy": 0,
        "anchor_r99_lt_2": 0, "online_zero_trace": 0,
        "nonfinite": 0,
    }
    reason_tokens = {key: 0 for key in reasons}

    def mark(reason, n_tokens):
        reasons[reason] += 1
        reason_tokens[reason] += int(n_tokens)

    def top1_fraction_mean():
        return sum(top_fractions) / len(top_fractions) if top_fractions else None

    def reason_diagnostics(selected_tokens=0):
        excluded_tokens = max(0, observed_tokens - selected_tokens)
        return {
            "observed_tokens": observed_tokens,
            "excluded_tokens": excluded_tokens,
            "excluded_fraction": (
                excluded_tokens / observed_tokens if observed_tokens else 0.0),
            "eligible_fraction": (
                selected_tokens / observed_tokens if observed_tokens else 0.0),
            "reasons": dict(reasons),
            "reason_tokens": dict(reason_tokens),
            "anchor_r99_lt_2_top1_fraction_mean": top1_fraction_mean(),
        }

    selected = []
    r_values = []
    r99_values = []
    top_fractions = []
    alpha_values = []
    anchor_energies = []
    # 先在 no_grad 中确定所有序列的资格、r99 与 β；不能把选择逻辑接到在线图。
    with torch.no_grad():
        for g in range(B):
            n = int(n_cpu[g])
            if n == 0:
                mark("empty_valid", n)
                continue
            if n == 1:
                mark("singleton", n)
                continue
            rmax = min(d, n - 1)
            excluded = rmax < 2
            if rmax < 2:
                mark("rank_cap_lt_2", n)
            ag = ra[g]
            raw_a = ag.square().sum()
            ea = float((raw_a / (n * d)).cpu())
            if not math.isfinite(ea):
                mark("nonfinite", n)
                continue
            if float(raw_a.cpu()) <= eps or ea <= 0.0:
                mark("anchor_zero_trace", n)
                continue
            if ea < min_anchor_energy:
                mark("anchor_low_energy", n)
                excluded = True
            cov_a = moment_matmul(ag.t(), ag) / float(n)
            cov_a = (0.5 * (cov_a + cov_a.t())).float()
            ev_a = torch.linalg.eigvalsh(cov_a).clamp_min(0).flip(0).float()
            ta = float(ev_a.sum().cpu())
            if not math.isfinite(ta):
                mark("nonfinite", n)
                continue
            if ta <= eps:
                mark("anchor_zero_trace", n)
                continue
            cumulative = ev_a.cumsum(0)
            threshold = float(r99_fraction) * ta
            hits = (cumulative >= threshold).nonzero(as_tuple=False)
            r99 = int(hits[0, 0].cpu()) + 1 if hits.numel() else min(d, n - 1)
            if r99 < 2:
                mark("anchor_r99_lt_2", n)
                top_fraction = float(ev_a[0].cpu()) / ta
                top_fractions.append(top_fraction)
                excluded = True
            r = min(int(r_cap), r99, rmax)
            if r < 2:
                # rmax>=2 而 r<2 已由 r99<2 标记；RANK_CAP_LT_2 只表示
                # N_g=2/d=1 的可估计秩上限不足，不能把两个原因混成一个。
                excluded = True
            if excluded:
                continue
            lam_a = ev_a[:r]
            ta_r = float(lam_a.sum().cpu())
            if not math.isfinite(ta_r):
                mark("nonfinite", n)
                continue
            # 只有完整 T_a<=eps 才是 ANCHOR_ZERO_TRACE；T_{a,r} 较小或被
            # r99/低能量排除不能另记成零锚迹，也不在此重复判定。
            beta = (1.0 - eta) * lam_a + eta * (ta_r / r)
            selected.append((g, n, r, beta, ea, ta, r99))
            r_values.append(r)
            r99_values.append(r99)
            anchor_energies.append(ea)
            alpha_values.append(ta_r / r)
    if not selected:
        info = {
            "valid": False, "loss_valid": False, "sequences": 0, "tokens": 0,
            "r_mean": None, "r99_mean": None,
            "anchor_energy_mean": None, "online_energy_mean": None,
            **reason_diagnostics(),
        }
        return zero, info

    # 在线总能量门按选中序列 token 加权；E_z 与 γ 完全 detach。
    nr = sum(n for _, n, _, _, _, _, _ in selected)
    raw_z = sum(rz[g].detach().square().sum() for g, *_ in selected)
    ez = float((raw_z / (nr * d)).cpu())
    if not math.isfinite(ez):
        mark("nonfinite", nr)
        info = {"valid": False, "loss_valid": False, "sequences": len(selected),
                "tokens": nr, "r_mean": sum(r_values) / len(r_values),
                "r99_mean": sum(r99_values) / len(r99_values), "gate": 0.0,
                "anchor_energy_mean": sum(anchor_energies) / len(anchor_energies),
                "online_energy_mean": None, **reason_diagnostics(nr)}
        return zero, info
    gamma = min(1.0, max(0.0, (ez - energy_low) / (energy_high - energy_low)))
    gate_state = "off" if gamma == 0.0 else ("ready" if gamma == 1.0 else "partial")
    losses = []
    online_traces = []
    online_topr_traces = []
    numerical_valid = True
    if gamma <= 0.0:
        # 精确常数/近零能量时不做在线 eigh：谱项是零且没有可靠一阶谱方向。
        info = {
            "valid": True, "loss_valid": False, "gate": 0.0,
            "gate_state": "off", "energy": ez, "sequences": len(selected),
            "tokens": nr, "r_mean": sum(r_values) / len(r_values),
            "r_min": min(r_values), "r_max": max(r_values),
            "r99_mean": sum(r99_values) / len(r99_values),
            "anchor_energy_mean": sum(anchor_energies) / len(anchor_energies),
            "online_energy_mean": ez,
            "alpha_top_mean": sum(alpha_values) / len(alpha_values),
            "online_trace_min": None, "online_topr_trace_min": None,
            "raw_loss_d": None,
            **reason_diagnostics(nr),
        }
        return zero, info
    for g, n, r, beta, ea, ta, r99 in selected:
        zg = rz[g]
        cov_z = moment_matmul(zg.t(), zg) / float(n)
        cov_z = (0.5 * (cov_z + cov_z.t())).float()
        seq_loss, eig_info = _topr_eigen_loss_fixed_basis(cov_z, beta, d, eps)
        online_traces.append(eig_info["trace"])
        if "topr_trace" in eig_info:
            online_topr_traces.append(eig_info["topr_trace"])
        if seq_loss is None:
            numerical_valid = False
            mark("online_zero_trace" if eig_info["finite"] else "nonfinite", n)
            continue
        losses.append(seq_loss)
    if not numerical_valid:
        info = {"valid": False, "loss_valid": False, "sequences": len(selected),
                "tokens": nr, "r_mean": sum(r_values) / len(r_values),
                "r99_mean": sum(r99_values) / len(r99_values), "gate": gamma,
                "gate_state": gate_state,
                "anchor_energy_mean": sum(anchor_energies) / len(anchor_energies),
                "online_energy_mean": ez, "online_trace_min": min(online_traces),
                "online_topr_trace_min": (
                    min(online_topr_traces) if online_topr_traces else None),
                **reason_diagnostics(nr)}
        return zero, info

    token_weights = [n for _, n, *_ in selected]
    weighted = sum(w * loss for w, loss in zip(token_weights, losses)) / float(nr)
    loss = gamma * weighted
    info = {
        "valid": True,
        "loss_valid": bool(gamma > 0.0),
        "gate": gamma,
        "gate_state": gate_state,
        "energy": ez,
        "sequences": len(selected),
        "tokens": nr,
        "r_mean": sum(r_values) / len(r_values),
        "r_min": min(r_values), "r_max": max(r_values),
        "r99_mean": sum(r99_values) / len(r99_values),
        "anchor_energy_mean": sum(anchor_energies) / len(anchor_energies),
        "online_energy_mean": ez,
        "alpha_top_mean": sum(alpha_values) / len(alpha_values),
        "online_trace_min": min(online_traces),
        "online_topr_trace_min": min(online_topr_traces),
        "raw_loss_d": float(weighted.detach().cpu()),
        **reason_diagnostics(nr),
    }
    return loss, info



def weak_direction_floor_loss(z, valid=None, *, alpha=0.02, r_cap=16,
                              eps=1e-12):
    """C10.1–C10.6：逐序列第 2..r 个弱特征方向的单侧地板。

    ``h_alpha(lambda)=relu(alpha-lambda)^2/alpha``，top1 永不进入损失。
    仅 N>=3、r>=2、完整协方差迹为正且有限的序列激活；无合格序列返回
    连接 z 的精确零并标记 invalid。反向使用 detach 特征基的固定二次型
    surrogate，不包含特征向量旋转项，也不是完整 ordered-eigh 次微分。
    """
    if not (math.isfinite(alpha) and alpha > 0.0):
        raise ValueError("C10 alpha must be finite and > 0")
    if int(r_cap) < 2:
        raise ValueError("C10 r_cap must be >= 2")
    valid = torch.ones(z.shape[:2], dtype=torch.bool, device=z.device) if valid is None else valid
    rz, counts, _ = _sequence_centered(z, valid)
    B, _, d = z.shape
    n_cpu = counts.detach().cpu().tolist()
    zero = z.sum() * 0.0
    reasons = {"empty_valid": 0, "singleton": 0, "rank_cap_lt_2": 0,
               "zero_trace": 0, "nonfinite": 0}
    reason_tokens = {key: 0 for key in reasons}

    def mark(reason, n_tokens):
        reasons[reason] += 1
        reason_tokens[reason] += int(n_tokens)

    selected = []
    with torch.no_grad():
        for g in range(B):
            n = int(n_cpu[g])
            if n == 0:
                mark("empty_valid", n)
                continue
            if n == 1:
                mark("singleton", n)
                continue
            rmax = min(d, n - 1)
            if rmax < 2:
                mark("rank_cap_lt_2", n)
                continue
            zg = rz[g]
            cov = moment_matmul(zg.t(), zg) / float(n)
            cov = (0.5 * (cov + cov.t())).float()
            trace = float(cov.diagonal().sum().cpu())
            if not math.isfinite(trace):
                mark("nonfinite", n)
                continue
            if trace <= eps:
                mark("zero_trace", n)
                continue
            r = min(int(r_cap), rmax)
            selected.append((g, n, r))

    base_info = {
        "reasons": reasons,
        "reason_tokens": reason_tokens,
        "observed_tokens": int(counts.sum().detach().cpu()),
    }
    if not selected:
        return zero, {"valid": False, "loss_valid": False, "sequences": 0,
                      "tokens": 0, "r_mean": 0.0, **base_info}

    losses = []
    stats = []
    for g, n, r in selected:
        zg = rz[g]
        cov = moment_matmul(zg.t(), zg) / float(n)
        cov = (0.5 * (cov + cov.t())).float()
        all_evals, evecs = torch.linalg.eigh(cov.detach())
        evals = all_evals.flip(0)[:r]
        evecs = evecs.flip(1)[:, :r]
        if not bool(torch.isfinite(evals).all().cpu()):
            mark("nonfinite", n)
            continue
        weak = evals[1:]
        delta = (float(alpha) - weak).clamp_min(0.0)
        actual = delta.square().sum() / (float(alpha) * float(r - 1))
        # d h/dλ = -2(α-λ)_+/α；仅第 2..r 个方向有梯度。
        grad_weak = -2.0 * delta / (float(alpha) * float(r - 1))
        grad_cov = (evecs[:, 1:] * grad_weak.unsqueeze(0)) @ evecs[:, 1:].t()
        linear = (cov * grad_cov.to(cov.dtype)).sum()
        seq_loss = linear + (actual.to(cov.dtype) - linear.detach())
        losses.append((n, seq_loss))
        stats.append({
            "r": r, "trace": float(evals.sum().cpu()),
            "weak_mean": float(weak.mean().cpu()),
            "weak_min": float(weak.min().cpu()),
            "active_directions": int((weak < float(alpha)).sum().cpu()),
        })

    if not losses:
        info = {"valid": False, "loss_valid": False, "sequences": 0,
                "tokens": 0, "r_mean": 0.0, **base_info}
        return zero, info

    nr = sum(n for n, _ in losses)
    loss = sum(n * seq_loss for n, seq_loss in losses) / float(nr)
    info = {
        "valid": True,
        "loss_valid": True,
        "sequences": len(losses),
        "tokens": nr,
        "r_mean": sum(s["r"] for s in stats) / len(stats),
        "weak_mean": sum(s["weak_mean"] for s in stats) / len(stats),
        "weak_min": min(s["weak_min"] for s in stats),
        "active_directions": sum(s["active_directions"] for s in stats),
        "raw_loss": float(loss.detach().cpu()),
        **base_info,
    }
    return loss, info



def unified_gen_weights(step, total_steps, cfg, source_gate: bool = False):
    """URGC 统一课程权重（DEV §2.2.75；``unified_gen_curriculum=False`` 时旁路）。

    返回 ``(w_cross, w_gen, gate_open)``：

    - ``w_cross``：跨模态潜在/跨模态重建权重，只受步数斜坡控制，先于生成打开（T1）；
    - ``w_gen``：条件解码/Flow/psi_gen 权重，需源依赖门通过或到达回退上界（T3）；
    - ``gate_open``：本次是否已允许生成，供实验臂与日志核对。

    数学边界：``UnifiedReconGen.lean`` 只证「门未过且未到上界不推进」「到上界必前进」
    （U3）以及 ``w_cross=w_gen=0`` 时统一目标逐值退化为同模态项（U1）；不证课程顺序
    收益、阈值有效性、生成质量或语义对齐。``source_gate`` 必须来自固定 dev 子集的
    只读评测，不得反传；缺省 False 时仅在到达 ``source_gate_max_frac`` 后打开。
    """
    if not getattr(cfg, "unified_gen_curriculum", False):
        return 1.0, 1.0, True
    if step is None or total_steps is None:
        t = 1.0
    else:
        t = step / max(1, total_steps)
    start = float(getattr(cfg, "gen_ramp_start", 0.55))
    end = float(getattr(cfg, "gen_ramp_end", 0.85))
    if end <= start:
        ramp = 1.0
    else:
        ramp = (t - start) / (end - start)
    ramp = min(1.0, max(0.0, ramp))
    gate_open = bool(source_gate) or t >= float(getattr(cfg, "source_gate_max_frac", 0.9))
    return ramp, (ramp if gate_open else 0.0), gate_open



def grouped_spectral_shape_loss(
        W, *, n, a, d, nu, r_goal=4, eps_t=1e-12,
        pr_weight=1.0, energy_weight=0.0, tau_w=1.0, std_eps=1e-6,
        use_energy_gate=False, q0=0.1, q1=0.5):
    """DEV §2.2.11.9：分组 W/N 上的固定目标 PR 铰链与可选逐维能量。

    ``W`` 是同一 rank-local 样本并集的未缩放 pooled 离差 Gram；``n,a,nu``
    必须来自同一分组，``nu=n-a``。PR 与能量分别由 ``energy_weight`` 控制：
    PR 始终计算（若调用方启用），能量只在 ``energy_weight>0`` 时计算。
    返回的 ``loss`` 已包含 ``energy_weight`` 与 detach 的 PR 能量门控系数，
    但不包含外部模态权重、PAC、Adapt-M5 或 DDP world size。

    旁路优先级：NON_FINITE → INSUFFICIENT_DF(nu<2) → INVALID_ZERO_TRACE →
    TARGET_UNREACHABLE。目标不可达时仅 PR 为零；nu>=2 的能量仍可计算。
    精确秩 1 时 PR 值为正，但当前 token 收缩梯度为零；本函数不声称能破秩 1。
    """
    r_goal = int(r_goal)
    eps_t = float(eps_t)
    tau_w = float(tau_w)
    std_eps = float(std_eps)
    q0 = float(q0)
    q1 = float(q1)
    if r_goal < 2:
        raise ValueError("token_group_pr_r_goal 必须 >= 2")
    if not math.isfinite(eps_t) or eps_t < 0.0:
        raise ValueError("token_group_pr_eps 必须有限且非负")
    if not math.isfinite(tau_w) or tau_w <= 0.0:
        raise ValueError("token_group_energy_tau 必须为正有限数")
    if not math.isfinite(std_eps) or std_eps < 0.0:
        raise ValueError("token_group_energy_std_eps 必须有限且非负")
    if not (math.isfinite(q0) and math.isfinite(q1) and 0.0 <= q0 < q1 <= 1.0):
        raise ValueError("能量覆盖门要求 0 <= q0 < q1 <= 1")
    n = int(n)
    a = int(a)
    nu = int(nu)
    d = int(d)
    if tuple(W.shape) != (d, d):
        raise ValueError(f"W 形状必须为 ({d},{d})，得到 {tuple(W.shape)}")
    if not bool(torch.isfinite(W).all()):
        # W 含 NaN 时不能用 W.sum()*0 构造“零”，否则仍会传播 NaN。
        zero = W.new_zeros(())
        info = {"reason": "NON_FINITE", "valid": False, "pr_active": False,
                "pr": None, "t": None, "q_sigma": None, "gate": 0.0,
                "energy": None, "r_max": min(d, max(nu, 0)), "h": None,
                "pr_term": zero, "energy_term": zero,
                "pr_raw": zero, "energy_raw": zero}
        return zero, info
    if n <= 0 or a <= 0 or nu < 2 or n - a != nu:
        # 没有合法的当前 pooled 组内方向；能量也不制造虚假的 token 梯度。
        zero = W.sum() * 0.0
        info = {"reason": "INSUFFICIENT_DF", "valid": False, "pr_active": False,
                "pr": None, "t": None, "q_sigma": None, "gate": 0.0,
                "energy": None, "r_max": min(d, max(nu, 0)), "h": None,
                "pr_term": zero, "energy_term": zero,
                "pr_raw": zero, "energy_raw": zero}
        return zero, info

    # 生产 bf16/fp16 提升到 fp32；float64 数值测试保留高精度，不暗中降精度。
    Wf = W if W.dtype == torch.float64 else W.float()
    Sigma = Wf / float(n)
    T = Sigma.diagonal().sum()
    S = Sigma.square().sum()
    r_max = min(d, nu)
    info = {"reason": "", "valid": True, "pr_active": False,
            "pr": None, "t": T.detach(), "q_sigma": None,
            "gate": 1.0, "energy": None, "r_max": r_max, "h": None}

    energy = Wf.new_zeros(())
    q_sigma = None
    if float(energy_weight) > 0.0:
        # max 只处理浮点负对角；精确 PSD 的零对角边界没有唯一经典导数，
        # 但对应组内残差为零。epsilon 同时给门控一个非零的数值底噪。
        diag = Wf.diagonal() / float(n)
        sigma = (diag.clamp_min(0.0) + std_eps).sqrt()
        energy = (tau_w - sigma).clamp_min(0.0).mean()
        q_sigma = (sigma / tau_w).clamp_max(1.0).mean().detach()
        info["energy"] = energy.detach()
        info["q_sigma"] = q_sigma

    pr_loss = Wf.new_zeros(())
    T_value = float(T.detach().cpu())
    if T_value <= eps_t:
        info.update(reason="INVALID_ZERO_TRACE", valid=False)
    elif r_max < r_goal:
        info.update(reason="TARGET_UNREACHABLE", valid=False)
    else:
        c = S / (T * T)
        h = (c - 1.0 / float(r_goal)).clamp_min(0.0)
        pr_loss = h * h
        pr = T * T / S.clamp_min(torch.finfo(S.dtype).tiny)
        info.update(reason="ACTIVE_CAPACITY", pr_active=True,
                    pr=pr.detach(), h=h.detach())

    gate = 1.0
    if use_energy_gate:
        if q_sigma is None:
            with torch.no_grad():
                sigma = (Wf.diagonal() / float(n)).clamp_min(0.0).add(std_eps).sqrt()
                q_sigma = (sigma / tau_w).clamp_max(1.0).mean()
                info["q_sigma"] = q_sigma.detach()
        gate = ((q_sigma - q0) / (q1 - q0)).clamp(0.0, 1.0).detach()
    info["gate"] = gate.detach() if torch.is_tensor(gate) else gate
    pr_term = float(pr_weight) * gate * pr_loss
    energy_term = float(energy_weight) * energy
    total = pr_term + energy_term
    if not bool(torch.isfinite(total).all()):
        zero = W.new_zeros(())
        info.update(reason="NON_FINITE", valid=False, pr_active=False,
                    pr_term=zero, energy_term=zero,
                    pr_raw=zero, energy_raw=zero)
        return zero, info
    info["pr_term"] = pr_term
    info["energy_term"] = energy_term
    info["pr_raw"] = gate * pr_loss
    info["energy_raw"] = energy
    return total, info



def _rbf_median_bandwidth(x, explicit_sigma=0.0):
    """detach 的非零两两距离中位数；无可用距离时返回 1。"""
    if explicit_sigma and explicit_sigma > 0:
        return float(explicit_sigma)
    with torch.no_grad():
        dist = torch.cdist(x.detach().float(), x.detach().float()).square()
        off = ~torch.eye(x.size(0), dtype=torch.bool, device=x.device)
        values = dist[off & (dist > 1e-12)]
        sigma2 = values.median() if values.numel() else x.new_tensor(1.0)
        return float(sigma2.clamp_min(1e-6))



def teacher_token_anchor_loss(z_i, valid_i, z_t, valid_t, teacher_i, teacher_t,
                              proj, eps=1e-6):
    """§2.2.29 token 级教师锚定：逐有效 token 匹配 `R t_j`。

    z_*: `[B,L,d]` 学生 token；teacher_*: `[B,L,D]` 冻结教师 hidden；
    proj: `[d,D]` 固定共享投影（行正交 × sqrt(D/d)），不参与训练。
    逐 token 余弦，B=1 有定义、无 batch 统计；空模态项为零。两侧 token 数
    或维度不匹配时 fail-closed。
    """
    zero = z_i.sum() * 0.0
    info = {"valid": False, "image_cos": None, "text_cos": None,
            "image_tokens": 0, "text_tokens": 0}
    if proj is None:
        return zero, info
    if z_i.size(-1) != proj.size(0) or teacher_i.size(-1) != proj.size(1):
        raise ValueError("teacher_token_anchor 维度不匹配")
    if z_i.size(1) != teacher_i.size(1) or z_t.size(1) != teacher_t.size(1):
        raise ValueError("teacher_token_anchor 要求学生/教师 token 数一致")
    terms = []
    for mod, z, valid, teacher in (("image", z_i, valid_i, teacher_i),
                                   ("text", z_t, valid_t, teacher_t)):
        rows = valid.to(device=z.device, dtype=torch.bool)
        target = teacher.detach().float() @ proj.float().t()
        cos = F.cosine_similarity(z.float(), target, dim=-1, eps=eps)
        if bool(rows.any()):
            terms.append((1.0 - cos[rows]).mean())
            info[f"{mod}_cos"] = float(cos[rows].mean().detach())
            info[f"{mod}_tokens"] = int(rows.sum())
        else:
            terms.append(z.sum() * 0.0)
    loss = 0.5 * (terms[0] + terms[1])
    info["valid"] = info["image_tokens"] > 0 and info["text_tokens"] > 0
    return loss, info



def teacher_global_pred_loss(predictor, p_i, p_t, global_i, global_t, paired,
                             eps=1e-6):
    """§2.2.32 跨模态全局预测：共享 predictor 把内容池化映射到配对模态教师 g。

    p_i/p_t 来自**掩码输入**的内容池化（无全图泄漏）；global_i/global_t 是干净
    输入的教师全局 token（detach）。pred(p_i) 对齐配对文本 g_t，pred(p_t) 对齐
    配对图像 g_i；B=1 逐样本，无 batch 统计，空配对旁路。
    """
    zero = p_i.sum() * 0.0 + p_t.sum() * 0.0
    info = {"valid": False, "image_cos": None, "text_cos": None}
    if predictor is None:
        return zero, info
    valid = paired.to(device=p_i.device, dtype=torch.bool)
    if not bool(valid.any()):
        return zero, info
    q_i = predictor(p_i.float())
    q_t = predictor(p_t.float())
    cos_i = F.cosine_similarity(q_i, global_t.detach().float(), dim=-1, eps=eps)
    cos_t = F.cosine_similarity(q_t, global_i.detach().float(), dim=-1, eps=eps)
    loss = 0.5 * ((1.0 - cos_i[valid]).mean() + (1.0 - cos_t[valid]).mean())
    info.update(valid=True,
                image_cos=float(cos_i[valid].mean().detach()),
                text_cos=float(cos_t[valid].mean().detach()),
                q_i=q_i, q_t=q_t)
    return loss, info



def paired_hsic_loss(rows_i, rows_t, explicit_sigma=0.0, min_pairs=3):
    """配对样本的经验 HSIC（有偏 V-statistic，非无偏估计）。

    rows_i/rows_t: [G,d]，第 g 行必须来自同一 paired sample 的集合均值。
    返回 ``(loss, info)``。G<min_pairs、空配对或任一侧核矩阵近似常数时，
    loss 为连接输入的精确零并标记 valid=False。历史行由调用方 detach。
    """
    if rows_i.ndim != 2 or rows_t.ndim != 2 or rows_i.shape != rows_t.shape:
        raise ValueError("paired HSIC 需要同形 [G,d] 的两个张量")
    G, d = rows_i.shape
    zero = rows_i.sum() * 0.0
    info = {"g": int(G), "valid": False, "sigma2_i": None, "sigma2_t": None}
    if G < max(2, int(min_pairs)):
        return zero, info
    # 先在 fp32 计算距离和带宽，再把核带回原 dtype 以保留当前块梯度。
    xi, xt = rows_i.float(), rows_t.float()
    si = _rbf_median_bandwidth(xi, explicit_sigma)
    st = _rbf_median_bandwidth(xt, explicit_sigma)
    Ki = torch.cdist(xi, xi).square().mul(-1.0 / si).exp()
    Kt = torch.cdist(xt, xt).square().mul(-1.0 / st).exp()
    H = torch.eye(G, device=rows_i.device, dtype=torch.float32) - 1.0 / G
    Kc = H @ Ki @ H
    Lc = H @ Kt @ H
    # 有偏 V-statistic：tr(Kc Lc)/(G-1)^2；不是无偏 HSIC。
    loss = (Kc * Lc).sum() / ((G - 1) ** 2)
    with torch.no_grad():
        # 两侧都常数时 Kc/Lc≈0，HSIC=0；单侧常数同样为零，故不能单独反塌缩。
        valid = bool((Kc.abs().sum() > 1e-8) and (Lc.abs().sum() > 1e-8)
                     and torch.isfinite(loss))
    info.update(valid=valid, sigma2_i=si, sigma2_t=st)
    if not valid:
        return zero, info
    return loss.to(rows_i.dtype), info



def pooled_mean_pr_term(history, current, eps=1e-12, r_cap=None):
    """C103: PR hinge over equally weighted sequence means.

    ``history`` contains detached earlier rows; ``current`` is the current
    connected block ``[K,d]``.  Only valid, nonempty sequences are passed in.
    The function returns ``(loss, info)`` and never clamps a zero trace into a
    seemingly healthy spectrum.  ``r_cap`` is useful for tiny tests; runtime
    uses ``r=min(d,G-1)``.
    """
    history_rows = [h.detach().float() for h in (history or [])]
    n_history = sum(int(h.size(0)) for h in history_rows)
    g = n_history + int(current.size(0))
    d = int(current.size(1))
    q_alg = min(d, max(g - 1, 0))
    r = q_alg
    if r_cap is not None:
        r = min(r, int(r_cap))
    info = {"g": g, "r": r, "pr": None, "trace": None,
            "valid": False, "n_current": int(current.size(0)),
            "rank_mode": "adaptive", "q_alg": q_alg,
            "reason": "PENDING"}
    # The zero path stays connected to finite current entries without turning
    # NaN/Inf into a false finite PR observation.  Other losses still see the
    # original nonfinite activations; this is not a training-wide NaN recovery.
    safe_current = torch.nan_to_num(current, nan=0.0, posinf=0.0, neginf=0.0)
    zero = safe_current.sum() * 0.0
    if current.size(0) == 0:
        info["reason"] = "INVALID_EMPTY_CURRENT"
        return zero, info
    x = torch.cat(history_rows + [current.float()], dim=0)
    if not bool(torch.isfinite(x).all()):
        info["reason"] = "INVALID_NONFINITE"
        return zero, info
    if g < 2 or r < 2:
        info["reason"] = "INVALID_RANK_CAP" if g >= 2 else "INVALID_G_LT_2"
        return zero, info
    centered = x - x.mean(dim=0, keepdim=True)
    c = moment_matmul(centered.t(), centered)
    n = x.new_tensor(float(g))
    loss, pr_info = minimum_pr_spectral_from_moments(
        n, c, r_cap=r if r_cap is None else int(r_cap), eps=float(eps))
    # The shared helper derives r from n-1; for runtime d<=G-1 this equals the
    # requested r.  r_cap only exposes a smaller test/runtime ceiling.
    info.update(pr_info)
    info["g"] = g
    info["n_current"] = int(current.size(0))
    if not bool(pr_info["valid"]):
        info["pr"] = None if pr_info.get("pr") is None else pr_info["pr"]
        info["reason"] = "INVALID_ZERO_TRACE"
        return zero, info
    if not bool(torch.isfinite(loss.detach()).all()):
        info["pr"] = None
        info["reason"] = "INVALID_NONFINITE"
        return zero, info
    info["reason"] = "TARGET_VALID"
    return loss.to(current.dtype), info



def ema_pooled_mean_pr_term(state, current, beta, eps=1e-12, r_cap=None):
    """DEV (10s)/(10s-warmup) EMA 谱守卫：指数加权二阶矩/均值。

    ``state`` 为 ``{"m","M","updates"}``（fp32 detach 常数）或 ``None``；
    ``current`` 是当前 microbatch 的 pooled 行 ``[G,d]``（带梯度）。
    返回 ``(loss, info, new_state)``。

    冷启动校正（2026-12-16）：``m/M`` 是从零开始的未归一化加权和，必须除以
    有限权重和 ``W_t=1-(1-β)^t`` 再构造协方差，否则早期
    ``M-mmᵀ≈W_tΣ+W_t(1-W_t)μμᵀ``，共模均值会把 PR 压向 1。平方权重和
    ``Q_t=β(1-(1-β)^{2t})/(2-β)`` 给出时变有效行数
    ``n_eff=G·W_t²/Q_t``（稳态 ``G(2-β)/β``），helper 据此把 r 限制在
    ``floor(n_eff)-1``：``n_eff<3`` 精确零旁路，r 随累积样本渐进到 r_cap。
    β=1 时 W=Q=1、n_eff=G，等价于当前批统计（与窗口 S1 同口径）。
    梯度只通过 ``current``，历史 ``m/M`` 全程 detach。
    """
    G = int(current.size(0))
    d = int(current.size(1))
    zero = current.sum() * 0.0
    info = {"g": G, "r": 0, "pr": None, "trace": None, "valid": False,
            "n_current": G, "rank_mode": "ema", "ema_beta": float(beta),
            "ema_updates": int((state or {}).get("updates", 0)),
            "n_eff": None, "reason": "PENDING"}
    if G == 0:
        info["reason"] = "INVALID_EMPTY_CURRENT"
        return zero, info, state
    cur = current.float()
    if not bool(torch.isfinite(cur).all()):
        info["reason"] = "INVALID_NONFINITE"
        return zero, info, state
    if state is None:
        # fp64 累加：cov=M_hat-m_hat m_hatᵀ 在共模占主导时是两个大数之差，
        # fp32 会在低方差批上灾难性抵消（d=256 时状态仅 ~0.5MB/侧，代价可忽略）。
        state = {"m": torch.zeros(d, device=cur.device, dtype=torch.float64),
                 "M": torch.zeros(d, d, device=cur.device, dtype=torch.float64),
                 "updates": 0}
    m_hist = state["m"].to(device=cur.device, dtype=torch.float64)
    M_hist = state["M"].to(device=cur.device, dtype=torch.float64)
    cur64 = cur.double()
    beta = float(beta)
    t = int(state.get("updates", 0)) + 1
    rho = 1.0 - beta
    w_sum = 1.0 - rho ** t
    # Q_t = β² Σ_{j<t}ρ^{2j}；等价闭式 β(1-ρ^{2t})/(2-β)。
    w_sq_sum = beta * (1.0 - rho ** (2 * t)) / (2.0 - beta)
    if not (w_sum > 1e-12 and w_sq_sum > 0.0):
        info["reason"] = "INVALID_WARMUP_WEIGHTS"
        return zero, info, state
    m_new = (1.0 - beta) * m_hist + beta * cur64.mean(dim=0)
    M_new = (1.0 - beta) * M_hist + beta * (cur64.t() @ cur64) / float(G)
    # 权重和归一化后的均值/二阶矩；只用于读数与损失，state 仍保留未归一化和。
    m_hat = m_new / w_sum
    M_hat = M_new / w_sum
    cov = M_hat - torch.outer(m_hat, m_hat)
    cov = 0.5 * (cov + cov.t())
    n_eff = float(G) * (w_sum * w_sum) / w_sq_sum
    n_eff = max(n_eff, 1.0)
    n_t = cur64.new_tensor(float(n_eff))
    new_state = {"m": m_new.detach(), "M": M_new.detach(), "updates": t}
    info["ema_updates"] = t
    info["n_eff"] = n_eff
    info["ema_w_sum"] = w_sum
    info["q_alg"] = int(min(d, max(int(n_eff) - 1, 0)))
    r_use = int(r_cap) if r_cap is not None else min(d, max(G - 1, 0))
    loss, pr_info = minimum_pr_spectral_from_moments(
        n_t, n_eff * cov, r_cap=r_use, eps=float(eps))
    info.update(pr_info)
    info["g"] = G
    info["n_current"] = G
    info["r_requested"] = int(r_use)
    info["reason"] = ("TARGET_VALID"
                      if bool(pr_info.get("valid"))
                      else str(pr_info.get("reason") or "INVALID_RANK_CAP"))
    return loss.to(current.dtype), info, new_state



def paired_contrastive_loss(rows_i, rows_t, current_count, temperature=0.07):
    """当前窗口 paired pooled 行的对称 InfoNCE（PC1–PC2）。

    rows_i/rows_t: [G,d]，第 g 行必须来自同一条 paired sample；历史行已 detach，
    末尾 current_count 行来自当前 microbatch。G<2 或当前块为空时返回连接输入的
    精确零；只对当前块反向，避免把历史常数损失误报为当前编码器梯度。
    """
    if rows_i.ndim != 2 or rows_t.ndim != 2 or rows_i.shape != rows_t.shape:
        raise ValueError("paired contrast 需要同形 [G,d] 的两个张量")
    G = int(rows_i.size(0))
    current_count = int(current_count)
    zero = rows_i.sum() * 0.0 + rows_t.sum() * 0.0
    info = {"g": G, "current_g": current_count, "valid": False,
            "own_cos": None, "other_cos": None}
    if G < 2 or current_count <= 0:
        return zero, info
    if not (0 < current_count <= G):
        raise ValueError("current_count 必须位于 [0,G]")
    # fp32 计算 logits；归一化与 CE 仍连接当前块输入。
    zi = F.normalize(rows_i.float(), dim=-1)
    zt = F.normalize(rows_t.float(), dim=-1)
    if not math.isfinite(float(temperature)) or temperature <= 0:
        raise ValueError("paired_contrast_temperature 必须为正")
    logits = zi @ zt.t() / float(temperature)
    labels = torch.arange(G, device=rows_i.device)
    # 只保留末尾当前块的梯度通道；历史行和当前块之外的配对均为常量。
    keep = torch.zeros(G, dtype=torch.bool, device=rows_i.device)
    keep[G - current_count:] = True
    loss_i = F.cross_entropy(logits, labels, reduction="none")
    loss_t = F.cross_entropy(logits.t(), labels, reduction="none")
    # 与 PC2 的 1/(2G) 一致；只对当前块对应的行/列求导，历史项不重复反传。
    active = (loss_i * keep).sum() + (loss_t * keep).sum()
    loss = active / (2.0 * G)
    with torch.no_grad():
        sim = zi @ zt.t()
        own = sim.diag()
        other = (sim.sum(dim=1) - own) / max(G - 1, 1)
        info.update(valid=True, own_cos=float(own.mean()),
                    other_cos=float(other.mean()))
    return loss.to(rows_i.dtype), info



def counterfactual_source_ranking_loss(reader, decoder, query_z, target_ids, ce_valid,
                                       own_ce, other_z, other_valid, margin,
                                       other_detach=True, pad_id=0, query_valid=None,
                                       decoder_valid=False):
    """other-source 反事实排序；默认 other 分支 no_grad/detach。

    ``other_detach=False`` 时保留 other reader/decoder/query 的共享参数梯度，
    得到完整的 ``∇own−∇other``；other 源 Z 本身仍 detach。没有负源或有效目标时
    返回连接 query_z 的精确零。返回 ``(loss, info)``，info 只含 detached 标量。
    """
    zero = query_z.sum() * 0.0
    info = {"valid": False, "own_ce": None, "other_ce": None, "x": None}
    if other_z is None or int(ce_valid.sum().detach().cpu()) == 0:
        return zero, info
    if other_z.size(0) != query_z.size(0):
        return zero, info
    other_z = other_z.detach()
    other_valid = None if other_valid is None else other_valid.detach()

    def _other_ce():
        other_query = query_z.detach() if other_detach else query_z
        other_read = reader(other_query, other_z,
                            q_valid=query_valid, source_valid=other_valid)
        if query_valid is not None:
            other_read = other_read * query_valid.to(
                dtype=other_read.dtype).unsqueeze(-1)
        return text_reconstruction_loss(
            decoder, other_read, target_ids, pad_id=pad_id,
            source_is_text=False, valid=query_valid if decoder_valid else None,
            loss_valid=ce_valid)

    if other_detach:
        with torch.no_grad():
            other_ce, _, other_mask = _other_ce()
        other_ce_for_loss = other_ce.detach()
    else:
        other_ce, _, other_mask = _other_ce()
        other_ce_for_loss = other_ce
    if int(other_mask.sum()) == 0:
        return zero, info
    x = float(margin) + own_ce - other_ce_for_loss
    loss = F.softplus(x)
    info.update(valid=True, own_ce=float(own_ce.detach()),
                other_ce=float(other_ce.detach()),
                x=float((float(margin) + own_ce.detach() - other_ce.detach())))
    return loss, info



def hard_pair_token_routing_loss(reader, decoder, query_z, target_ids, ce_valid,
                                 own_ce, query_valid, query_key, bank, *,
                                 margin=0.1, pad_id=0, decoder_valid=False,
                                 teacher_query=None, teacher_gate=True,
                                 teacher_fn_tau=0.9, min_count=1):
    """B=1 hard-pair token-level 路由：从 token replay 选最难源，复用反事实 CE。

    只支持 B=1（``query_z.size(0)==1``）；B>1 精确旁路。bank 存源图像 token Z，
    用 pooled key 选择最难源，再调用 ``counterfactual_source_ranking_loss``。
    教师 gate 只屏蔽教师相似度 >= ``teacher_fn_tau`` 的源，不证明剩余源正确。
    """
    zero = query_z.sum() * 0.0
    info = {"valid": False, "n_sources": 0, "teacher_blocked": 0,
            "hard_sim": None, "hard_index": None}
    if bank is None or int(bank.count) < int(min_count):
        return zero, info
    if int(query_z.size(0)) != 1:
        return zero, info
    tokens, valid, keys, teacher_keys, teacher_valid = bank.snapshot()
    if int(tokens.size(0)) < int(min_count):
        return zero, info
    with torch.no_grad():
        q = F.normalize(query_key.reshape(1, -1).float(), dim=-1, eps=1e-8)
        k = F.normalize(keys.float().to(q), dim=-1, eps=1e-8)
        sim = (q @ k.t()).reshape(-1)
        allowed = torch.ones_like(sim, dtype=torch.bool)
        if (teacher_gate and teacher_query is not None
                and teacher_valid is not None and bool(teacher_valid.any())):
            tq = F.normalize(
                teacher_query.reshape(1, -1).float().to(q), dim=-1, eps=1e-8)
            tk = F.normalize(
                teacher_keys.float().to(q), dim=-1, eps=1e-8)
            tsim = (tq @ tk.t()).reshape(-1)
            allowed = (~teacher_valid.to(q.device)) | (tsim < float(teacher_fn_tau))
            info["teacher_blocked"] = int(
                (teacher_valid.to(q.device) & ~allowed).sum().item())
        if not bool(allowed.any()):
            return zero, info
        masked = sim.masked_fill(~allowed, float("-inf"))
        idx = int(masked.argmax().item())
        info["hard_sim"] = float(sim[idx].item())
        info["hard_index"] = idx
    other_z = tokens[idx:idx + 1].to(query_z)
    other_valid = valid[idx:idx + 1].to(query_z.device)
    loss, cf_info = counterfactual_source_ranking_loss(
        reader, decoder, query_z, target_ids, ce_valid, own_ce,
        other_z, other_valid, float(margin), other_detach=True,
        pad_id=pad_id, query_valid=query_valid, decoder_valid=decoder_valid)
    info.update(cf_info)
    info["n_sources"] = int(tokens.size(0))
    return loss, info



def hard_pair_text_token_routing_loss(reader, decoder, query_z, target_img, valid,
                                      own_mse, query_valid, query_key, bank, cfg, *,
                                      margin=0.0, teacher_query=None,
                                      teacher_gate=True, teacher_fn_tau=0.9,
                                      min_count=1):
    """B=1 对称 image→text token 路由：从文本 token replay 选最难源，做图像重建反事实。

    ``reader``/``decoder`` 应为 ``img_from_txt``/``image_decoder``；bank 存历史
    文本 token Z、valid mask、文本 pooled key 与教师文本 key。当前图像 pooled key
    选最难源（可选教师 gate），在 ``no_grad`` 下用该源重建当前图像，与 own MSE
    组成 ``softplus(margin + own - other)``。只支持 B=1；B>1、bank 不足
    ``min_count`` 或无有效源时返回连接 ``query_z`` 的精确零。MSE 单位与文本 CE
    的 nats 不同，margin 必须单独标定，不能沿用 ``hard_pair_token_margin``。
    """
    zero = query_z.sum() * 0.0
    info = {"valid": False, "n_sources": 0, "teacher_blocked": 0,
            "hard_sim": None, "hard_index": None}
    if bank is None or int(bank.count) < int(min_count):
        return zero, info
    if int(query_z.size(0)) != 1:
        return zero, info
    if int(valid.sum().detach().cpu()) == 0:
        return zero, info
    tokens, token_valid, keys, teacher_keys, teacher_valid = bank.snapshot()
    if int(tokens.size(0)) < int(min_count):
        return zero, info
    with torch.no_grad():
        q = F.normalize(query_key.reshape(1, -1).float(), dim=-1, eps=1e-8)
        k = F.normalize(keys.float().to(q), dim=-1, eps=1e-8)
        sim = (q @ k.t()).reshape(-1)
        allowed = torch.ones_like(sim, dtype=torch.bool)
        if (teacher_gate and teacher_query is not None
                and teacher_valid is not None and bool(teacher_valid.any())):
            tq = F.normalize(
                teacher_query.reshape(1, -1).float().to(q), dim=-1, eps=1e-8)
            tk = F.normalize(
                teacher_keys.float().to(q), dim=-1, eps=1e-8)
            tsim = (tq @ tk.t()).reshape(-1)
            allowed = (~teacher_valid.to(q.device)) | (tsim < float(teacher_fn_tau))
            info["teacher_blocked"] = int(
                (teacher_valid.to(q.device) & ~allowed).sum().item())
        if not bool(allowed.any()):
            return zero, info
        masked = sim.masked_fill(~allowed, float("-inf"))
        idx = int(masked.argmax().item())
        info["hard_sim"] = float(sim[idx].item())
        info["hard_index"] = idx
    other_z = tokens[idx:idx + 1].to(query_z)
    other_valid = token_valid[idx:idx + 1].to(query_z.device)
    with torch.no_grad():
        other_read = reader(query_z.detach(), other_z, q_valid=query_valid,
                            source_valid=other_valid)
        if query_valid is not None:
            other_read = other_read * query_valid.to(
                dtype=other_read.dtype).unsqueeze(-1)
        other_pred = decoder(other_read, valid=valid)
        other_mse = image_reconstruction_mse(cfg, other_pred, target_img)
    x = float(margin) + own_mse.float() - other_mse.float()
    loss = F.softplus(x).to(own_mse.dtype)
    info.update(valid=True, own_mse=float(own_mse.detach()),
                other_mse=float(other_mse.detach()),
                x=float(x.detach()))
    info["n_sources"] = int(tokens.size(0))
    return loss, info



def multi_source_ranking_loss(reader, decoder, query_z, target_ids, ce_valid,
                             own_ce, source_blocks, pad_id=0, query_valid=None,
                             decoder_valid=False, other_detach=False):
    """C111: logistic ranking over multiple same-query cross-encoder CEs.

    ``source_blocks`` is a sequence of detached ``(image_z, image_valid)`` with
    the same batch shape as ``query_z``.  All candidate CEs use the identical
    query, targets and CE mask.  Each block contributes ONE mean CE over all
    valid rows/target positions; B>1 is therefore block-level, not a per-query
    listwise loss.  Source Z is always detached; when ``other_detach`` is false,
    the shared query/reader/decoder still receive other-branch gradients.
    Empty history or empty targets returns an exact zero connected to
    ``query_z``.  No semantic-negative or top1 guarantee.
    """
    zero = query_z.sum() * 0.0
    info = {"valid": False, "sources": 0, "own_ce": None, "other_ce": None,
            "max_violation": None, "own_weight": None, "other_weights": None}
    valid_blocks = []
    if int(ce_valid.sum().detach().cpu()) == 0:
        return zero, info
    for source_z, source_valid in source_blocks:
        if source_z.ndim != 3 or source_z.size(0) != query_z.size(0):
            continue
        if source_z.size(1) == 0 or source_z.size(2) != query_z.size(2):
            continue
        valid_blocks.append((source_z.detach(),
                              None if source_valid is None else source_valid.detach()))
    if not valid_blocks:
        return zero, info

    other_ces = []
    for source_z, source_valid in valid_blocks:
        other_query = query_z.detach() if other_detach else query_z
        if other_detach:
            with torch.no_grad():
                other_ce, _, other_mask = text_reconstruction_loss(
                    decoder, reader(other_query, source_z, q_valid=query_valid,
                                    source_valid=source_valid),
                    target_ids, pad_id=pad_id, source_is_text=False,
                    valid=query_valid if decoder_valid else None,
                    loss_valid=ce_valid)
        else:
            other_ce, _, other_mask = text_reconstruction_loss(
                decoder, reader(other_query, source_z, q_valid=query_valid,
                                source_valid=source_valid),
                target_ids, pad_id=pad_id, source_is_text=False,
                valid=query_valid if decoder_valid else None,
                loss_valid=ce_valid)
        if int(other_mask.sum()) == 0:
            continue
        other_ces.append(other_ce)
    if not other_ces:
        return zero, info

    other = torch.stack([ce.detach() for ce in other_ces]).float()
    # fp32 log-sum-exp; casts preserve gradients to the original CE graphs.
    connected_x = torch.stack([own_ce.float() - ce.float() for ce in other_ces])
    connected_loss = torch.logsumexp(
        torch.cat([connected_x.new_zeros(1), connected_x]), dim=0)
    with torch.no_grad():
        x = connected_x.detach()
        exp_x = torch.exp(x)
        z = 1.0 + exp_x.sum()
        own_weight = exp_x.sum() / z
        other_weights = exp_x / z
        info.update(valid=True, sources=len(other_ces),
                    own_ce=float(own_ce.detach()),
                    other_ce=float(other.mean()),
                    max_violation=float(x.max()),
                    own_weight=float(own_weight),
                    other_weights=[float(v) for v in other_weights])
    return connected_loss, info



def target_logit_source_margin_loss(reader, decoder, query_z, target_ids, ce_valid,
                                    own_logits, other_z, other_valid, margin,
                                    other_detach=True, pad_id=0,
                                    query_valid=None, decoder_valid=False):
    """C100: softplus(m - mean S_own + mean S_other), without logsumexp.

    ``own_logits`` are the already computed own-CE logits at positions selected
    by ``ce_valid``.  Other source Z is always detached.  With
    ``other_detach=True`` the other reader/decoder/query graph is also no-grad;
    otherwise shared parameters receive the other-side derivative.  No valid
    target/source returns a zero connected to ``query_z``.
    """
    zero = query_z.sum() * 0.0
    info = {"valid": False, "own_score": None, "other_score": None,
            "x": None, "max_abs_logit": None}
    if other_z is None or int(ce_valid.sum().detach().cpu()) == 0:
        return zero, info
    if other_z.size(0) != query_z.size(0):
        return zero, info
    if not math.isfinite(float(margin)) or margin < 0.0:
        raise ValueError("target-logit margin 必须为有限非负数")
    other_z = other_z.detach()
    other_valid = None if other_valid is None else other_valid.detach()

    own_score = own_logits.float().gather(
        1, target_ids[ce_valid].unsqueeze(1)).mean()
    info["max_abs_logit"] = float(own_logits.detach().abs().max())

    def _other_score():
        other_query = query_z.detach() if other_detach else query_z
        other_read = reader(other_query, other_z,
                            q_valid=query_valid, source_valid=other_valid)
        if query_valid is not None:
            other_read = other_read * query_valid.to(
                dtype=other_read.dtype).unsqueeze(-1)
        _ce, logits, other_mask = text_reconstruction_loss(
            decoder, other_read, target_ids, pad_id=pad_id,
            source_is_text=False,
            valid=query_valid if decoder_valid else None,
            loss_valid=ce_valid)
        if int(other_mask.sum()) == 0:
            return None, other_mask, logits
        score = logits.float().gather(
            1, target_ids[other_mask].unsqueeze(1)).mean()
        return score, other_mask, logits

    if other_detach:
        with torch.no_grad():
            other_score, other_mask, other_logits = _other_score()
        if other_score is not None:
            other_score = other_score.detach()
    else:
        other_score, other_mask, other_logits = _other_score()
    if other_score is None:
        return zero, info

    x = float(margin) - own_score + other_score
    loss = F.softplus(x)
    info.update(valid=True, own_score=float(own_score.detach()),
                other_score=float(other_score.detach()),
                x=float(x.detach()),
                other_max_abs_logit=float(other_logits.detach().abs().max()))
    return loss, info



def source_answer_ce(logits, answer_ids, kappa=math.log(2.0)):
    """DEV §2.2.180：源条件答案的逐行全词表 CE 与充分-top1 铰链。

    ``logits`` 为 ``[N,V]``，``answer_ids`` 为逐行 donor 自己的答案。返回
    ``(ce, hinge)``，两者均为 ``[N]``；``kappa=log 2`` 时 CE<kappa 是目标词
    严格领先所有其他词的充分条件（Lean A3），不是必要条件。
    """
    ce = F.cross_entropy(logits.float(), answer_ids, reduction="none")
    return ce, torch.relu(ce - float(kappa))



def snc_content_loss(reader, decoder, query_z, target_ids, ce_valid, own_logits,
                     answer_pos, alt_ids, donor_diff_z, donor_diff_valid,
                     donor_same_z, donor_same_valid, tau, eps, pad_id=0,
                     query_valid=None, decoder_valid=False,
                     donor_answer_weight=0.0):
    """DEV §2.2.149：源必要内容对比（SNC）。

    每个样本一个答案位 ``j``（``answer_pos[b]``，-1 = 无），候选对是
    ``(w, w') = (target_ids[b, j], alt_ids[b])``，其中 ``w'`` 是「答案不同」donor
    自己 caption 里的答案词。三个源（own / donor≠ / donor=）共用同一 query 与同一
    候选对，于是

    ``Δ = M_own − M_≠``，``Δ_ctl = M_own − M_=``，``L = relu(τ−Δ) + deadzone_ε(Δ_ctl)``。

    单位与边界（对应 DEV §2.2.149 S1–S9）：加性先验在四个 margin 里相消（S1）；
    共模/presence 位移给 ``Δ=0``（S2）；源无关解恒为 ``τ``（S3）；只靠「own 与
    别的图不同」的身份信号下限为 ``τ−ε``（S4）；零点集 = ``{Δ≥τ, |Δ_ctl|≤ε}``（S5）。
    本函数只做代数与三支前向，不证明可达或泛化；donor 源 Z 恒 detach（历史样本），
    reader/decoder 参数仍从三支回传。

    无有效答案位/无 donor 时返回与 ``query_z`` 计算图相连的精确零。
    返回 ``(loss, info)``；``info`` 里是 detach 后的标量，供日志。
    """
    zero = query_z.sum() * 0.0
    donor_answer_weight = float(donor_answer_weight)
    if not math.isfinite(donor_answer_weight) or donor_answer_weight < 0.0:
        raise ValueError("donor_answer_weight 必须为有限非负数")
    info = {"valid": False, "pairs": 0, "delta": None, "delta_ctl": None,
            "own_margin": None, "diff_margin": None, "same_margin": None,
            "donor_answer_ce": None, "donor_answer_active_frac": None,
            "tau": float(tau), "eps": float(eps)}
    if donor_diff_z is None or donor_same_z is None:
        return zero, info
    if not math.isfinite(float(tau)) or float(tau) <= 0.0:
        raise ValueError("SNC tau 必须为有限正数")
    if not math.isfinite(float(eps)) or float(eps) < 0.0:
        raise ValueError("SNC eps 必须为有限非负数")
    batch, length = target_ids.shape
    if answer_pos.numel() != batch or alt_ids.numel() != batch:
        raise ValueError("SNC answer_pos/alt_ids 必须是 [B]")
    rows, idx = [], []
    for b in range(batch):
        pos = int(answer_pos[b])
        alt = int(alt_ids[b])
        if pos < 0 or alt < 0:
            continue
        if pos >= length:
            raise ValueError(f"SNC answer_pos {pos} 越界（长度 {length}）")
        if not bool(ce_valid[b, pos]):
            raise ValueError("SNC 答案位必须是参与跨模态 CE 的位置")
        if int(target_ids[b, pos]) == alt:
            raise ValueError("SNC 候选对的 w 与 w' 不能相同")
        rows.append(b)
        idx.append(pos)
    n_pairs = len(rows)
    if n_pairs == 0:
        return zero, info
    device = target_ids.device
    rows_t = torch.tensor(rows, dtype=torch.long, device=device)
    idx_t = torch.tensor(idx, dtype=torch.long, device=device)
    flat_pos = rows_t * length + idx_t
    # own_logits 的行按 ce_valid 的 row-major 顺序排列。
    ce_flat = ce_valid.reshape(-1).to(torch.long)
    row_in_logits = (torch.cumsum(ce_flat, dim=0) - 1)[flat_pos]
    w = target_ids[rows_t, idx_t]
    wp = alt_ids.to(device=device, dtype=torch.long)[rows_t]
    own = own_logits.float()
    m_own = own[row_in_logits, w] - own[row_in_logits, wp]

    loss_valid = torch.zeros(batch, length, dtype=torch.bool, device=device)
    loss_valid[rows_t, idx_t] = True

    def _margins(z, zv):
        read = reader(query_z, z.detach(), q_valid=query_valid, source_valid=zv)
        if query_valid is not None:
            read = read * query_valid.to(dtype=read.dtype).unsqueeze(-1)
        _ce, logits, mask = text_reconstruction_loss(
            decoder, read, target_ids, pad_id=pad_id, source_is_text=False,
            valid=query_valid if decoder_valid else None, loss_valid=loss_valid)
        if int(mask.sum()) != n_pairs or logits.shape[0] != n_pairs:
            raise RuntimeError(
                f"SNC donor 分支 CE 位置数 {int(mask.sum())} / logits 行数 "
                f"{int(logits.shape[0])} != 配对数 {n_pairs}")
        logits = logits.float()
        # text_reconstruction_loss 只返回 ce_valid 行，顺序与 rows_t 一致；
        # w/wp 是逐行候选 id，必须同时指定行与列。logits[:, w] 会生成
        # [n_pairs,n_pairs] 并与 m_own 错误广播（2026-12-16 审计修复）。
        _row = torch.arange(n_pairs, device=logits.device)
        return logits[_row, w] - logits[_row, wp]

    # Keep the full donor-diff logits for the optional source-answer CE.  The
    # margin path and this path share one reader/decoder forward; selecting
    # columns must remain row-wise because w/w' differ across samples.
    def _diff_logits():
        read = reader(query_z, donor_diff_z.detach(), q_valid=query_valid,
                      source_valid=donor_diff_valid)
        if query_valid is not None:
            read = read * query_valid.to(dtype=read.dtype).unsqueeze(-1)
        _ce, logits, mask = text_reconstruction_loss(
            decoder, read, target_ids, pad_id=pad_id, source_is_text=False,
            valid=query_valid if decoder_valid else None, loss_valid=loss_valid)
        if int(mask.sum()) != n_pairs or logits.shape[0] != n_pairs:
            raise RuntimeError(
                f"SNC donor 分支 CE 位置数 {int(mask.sum())} / logits 行数 "
                f"{int(logits.shape[0])} != 配对数 {n_pairs}")
        return logits.float()

    # Avoid running the diff branch twice: _margins is replaced here by the
    # same row-wise gather and retains logits for the optional CE.
    diff_logits = _diff_logits()
    _row = torch.arange(n_pairs, device=diff_logits.device)
    m_diff = diff_logits[_row, w] - diff_logits[_row, wp]
    m_same = _margins(donor_same_z, donor_same_valid)
    delta = m_own - m_diff
    delta_ctl = m_own - m_same
    snc_per_pair = (torch.relu(float(tau) - delta)
                    + torch.relu(delta_ctl - float(eps))
                    + torch.relu(-delta_ctl - float(eps)))
    answer_ce, answer_hinge = source_answer_ce(diff_logits, wp)
    # Direction exposure diagnostics use arbitrary token ids, not hard-coded
    # count words.  They are detached and do not alter the objective.
    pair_stats = {}
    for a, b, ce in zip(w.detach().tolist(), wp.detach().tolist(),
                        answer_ce.detach().tolist()):
        key = f"{int(a)}_{int(b)}"
        count, total = pair_stats.get(key, (0, 0.0))
        pair_stats[key] = (count + 1, total + float(ce))
    # donor_answer_weight is the lambda_a in DEV §2.2.180.  At its default 0,
    # multiplying the connected hinge by exactly 0 leaves SNC values and
    # gradients unchanged (apart from the already-computed CE diagnostics).
    per_pair = snc_per_pair + donor_answer_weight * answer_hinge
    loss = per_pair.mean()
    info.update(valid=True, pairs=n_pairs, answer_pair_stats=pair_stats,
                delta=float(delta.detach().mean()),
                delta_ctl=float(delta_ctl.detach().mean()),
                own_margin=float(m_own.detach().mean()),
                diff_margin=float(m_diff.detach().mean()),
                same_margin=float(m_same.detach().mean()),
                donor_answer_ce=float(answer_ce.detach().mean()),
                donor_answer_active_frac=float(
                    (answer_ce.detach() > math.log(2.0)).float().mean()),
                frac_delta_pos=float((delta.detach() > 0).float().mean()),
                # Preserve the original diagnostic meaning: the complete
                # per-pair objective, including an optional answer hinge.
                at_zero_frac=float((per_pair.detach() == 0).float().mean()))
    return loss, info



def minimal_pair_target_loss(target_ids, ce_valid, own_logits, pair_map, margin,
                            pad_id, clean_ids=None, scene_text_ids=None,
                            require_scene_filter=False, prior_logits=None):
    """C407 / DEV §2.2.128：同一 decoder 分布上的目标最小编辑 gap。

    目标 token id 只用于 CE 标签，不进入 decoder 输入；因此无需为负句重跑
    decoder。直接复用 ``own_logits`` 还保证两条 CE 的 query/source、dropout 与
    其他随机分支逐位相同。每行只编辑一个位置，``gap = CE(w'|h_j) - CE(w|h_j)``，
    损失为 ``softplus(m-gap)``；不再把未编辑位置的 CE 混入 gap。

    候选位置只能取自 ``ce_valid``（实际被 mask 且参与跨模态 CE 的位置）。
    ``clean_ids`` 是 mask 前的原 caption；给出时执行两项保守过滤：
    1) 原 id 在该行有效 token 中只出现一次，避免同句多次出现造成语义歧义；
    2) 替换 id 未在原句任何有效位置出现，降低“替换词其实也在句中”的伪负例。
    这只是同句过滤；同图其他 caption / Entities 标注过滤需由数据侧提供。

    空 pairs / 无命中行返回连接 ``own_logits`` 的精确零并置 valid=False。
    """
    zero = own_logits.sum() * 0.0
    info = {"valid": False, "rows": 0, "pairs": 0, "loss": None,
            "gap": None, "own_ce": None, "neg_ce": None,
            "filtered_repeated_src": 0, "filtered_present_dst": 0,
            "filtered_scene_dst": 0, "scene_filter_available": False}
    if not math.isfinite(float(margin)) or float(margin) < 0.0:
        raise ValueError("minimal_pair_margin 必须为有限非负数")
    device = own_logits.device
    if torch.is_tensor(pair_map):
        if pair_map.numel() == 0 or pair_map.ndim != 2 or pair_map.size(1) != 2:
            return zero, info
        pairs = pair_map.detach().to(device=device, dtype=torch.long)
    elif isinstance(pair_map, dict) and pair_map:
        pairs = torch.tensor(sorted((int(k), int(v)) for k, v in pair_map.items()),
                             dtype=torch.long, device=device)
    else:
        return zero, info
    if own_logits.ndim != 2 or own_logits.size(0) != int(ce_valid.sum()):
        raise ValueError("own_logits 必须与 ce_valid 的有效行一一对应")
    info["pairs"] = int(pairs.size(0))
    ce_mask = ce_valid.to(device=device, dtype=torch.bool) & (target_ids != pad_id)
    if not bool(ce_mask.any()):
        return zero, info

    # own_logits 是 text_reconstruction_loss 按 [B,L] 行主序抽出的有效位置。
    rows = ce_mask.nonzero(as_tuple=False)[:, 0]
    cols = ce_mask.nonzero(as_tuple=False)[:, 1]
    labels = target_ids[ce_mask]
    src = torch.cat([pairs[:, 0], pairs[:, 1]])
    dst = torch.cat([pairs[:, 1], pairs[:, 0]])
    eq = labels.unsqueeze(-1) == src
    has = eq.any(dim=-1)
    partner = dst[eq.to(torch.int8).argmax(dim=-1)]
    hit = has & (partner >= 0)
    if clean_ids is not None:
        clean = clean_ids.to(device=device)
        clean_rows = clean[rows]                 # [N,L]，与候选有效位置逐行对应
        valid_clean = clean_rows != pad_id
        # 对每个候选有效位置统计原 id 在同句中的出现次数；只保留唯一出现。
        same_src = (clean_rows == labels[:, None]) & valid_clean
        src_count = same_src.sum(dim=1)
        repeated = hit & (src_count != 1)
        info["filtered_repeated_src"] = int(repeated.sum().detach())
        hit &= src_count == 1
        # 替换词若已在原句出现，则不是“句中未陈述”的保守负例。
        dst_present = ((clean_rows == partner[:, None]) & valid_clean).any(dim=1)
        present = hit & dst_present
        info["filtered_present_dst"] = int(present.sum().detach())
        hit &= ~dst_present
    if scene_text_ids is not None:
        if len(scene_text_ids) != int(target_ids.size(0)):
            raise ValueError("scene_text_ids 必须与 batch 行对齐")
        info["scene_filter_available"] = True
        # 在 CPU 元数据上构造 [B,V] 存在矩阵，再按候选行/partner 批量查表；
        # 不把候选 id 逐个取回 Python。词表上限只取当前 pair 的最大 id。
        vocab_limit = int(src.max().detach().cpu()) + 1
        scene_present = torch.zeros(
            (len(scene_text_ids), vocab_limit), dtype=torch.bool)
        for b, token_lists in enumerate(scene_text_ids):
            if token_lists is None:
                if require_scene_filter:
                    raise ValueError(
                        "minimal_pair_require_scene_filter=1 但样本缺少 scene_text_ids")
                continue
            for seq in token_lists:
                ids_seq = [int(x) for x in seq
                           if int(x) != pad_id and 0 <= int(x) < vocab_limit]
                if ids_seq:
                    scene_present[b, torch.tensor(ids_seq, dtype=torch.long)] = True
        scene_present = scene_present.to(device=device)
        safe_partner = partner.clamp_min(0)
        scene_reject = hit & scene_present[rows, safe_partner]
        info["filtered_scene_dst"] = int(scene_reject.sum().detach())
        hit &= ~scene_reject
    elif require_scene_filter:
        raise ValueError(
            "minimal_pair_require_scene_filter=1 需要 include_scene_text=true 的数据流")
    if not bool(hit.any()):
        return zero, info

    # 每行只取最早一个合格编辑：rows 按 [B,L] 行主序，因此对行号做
    # unique_consecutive 即保留该行第一个 hit，无需 Python 集合/GPU 同步。
    hit_idx = hit.nonzero(as_tuple=False)[:, 0]
    hit_rows = rows[hit_idx]
    first_per_row = torch.empty_like(hit_rows, dtype=torch.bool)
    first_per_row[0] = True
    first_per_row[1:] = hit_rows[1:] != hit_rows[:-1]
    sel = hit_idx[first_per_row]
    own_logits_sel = own_logits[sel].float()
    own_labels = labels[sel]
    neg_labels = partner[sel]
    own_ce = F.cross_entropy(own_logits_sel, own_labels, reduction="none")
    neg_ce = F.cross_entropy(own_logits_sel, neg_labels, reduction="none")
    gap = neg_ce - own_ce
    if prior_logits is not None:
        if prior_logits.shape != own_logits.shape:
            raise ValueError("prior_logits 必须与 own_logits 同形")
        # 不 detach：delta 要同时对 own 与 zero-attention 两支求导，才能在
        # 源不敏感（两支分布相同）时让共同先验梯度严格抵消。
        prior_sel = prior_logits[sel].float()
        prior_own = F.cross_entropy(prior_sel, own_labels, reduction="none")
        prior_neg = F.cross_entropy(prior_sel, neg_labels, reduction="none")
        gap_prior = prior_neg - prior_own
        delta = gap - gap_prior
        # DEV §2.2.128 M1'/M2：启用可微参考后，优化的必须是源差分 δ，
        # 而不是总 gap；后者可完全由与图像无关的词先验满足。
        train_gap = delta
    else:
        gap_prior = torch.zeros_like(gap)
        delta = torch.zeros_like(gap)
        train_gap = gap
    loss = F.softplus(float(margin) - train_gap).mean()
    info.update(valid=True, rows=int(sel.numel()), loss=float(loss.detach()),
                gap=float(gap.mean().detach()),
                gap_prior=float(gap_prior.mean().detach()),
                delta=float(delta.mean().detach()),
                own_ce=float(own_ce.mean().detach()),
                neg_ce=float(neg_ce.mean().detach()),
                gap_median=float(gap.median().detach()),
                delta_median=float(delta.median().detach()),
                gap_q10=float(torch.quantile(gap, 0.1).detach()),
                gap_q90=float(torch.quantile(gap, 0.9).detach()),
                frac_gap_gt_m=float((gap > float(margin)).float().mean().detach()),
                frac_delta_gt_m=float((delta > float(margin)).float().mean().detach()),
                target_positions=cols[sel].detach().cpu().tolist())
    return loss.to(own_logits.dtype), info



def zero_attention_source_utility_loss(reader, decoder, query_z, target_ids, ce_valid,
                                       own_ce, source_z, source_valid, margin, pad_id=0,
                                       query_valid=None, decoder_valid=False):
    """C25: own CE should beat a detached zero-attention source baseline.

    The baseline patches only ``reader._attend`` to return zeros. It therefore
    retains query residual, norm1(0), MLP, query validity and decoder, unlike
    passing an empty source mask (which zeroes the whole reader output). The
    baseline is computed under no_grad and detached; source_z itself is not
    needed for the zero attention result but is passed to preserve the reader
    call signature. No cross-batch negative source is required.

    This rewards source attention being useful for the current CE; it does not
    prove image specificity, correct pairing, grounding or generalization.
    """
    zero = query_z.sum() * 0.0
    info = {"valid": False, "own_ce": None, "zero_ce": None, "x": None}
    if int(ce_valid.sum().detach().cpu()) == 0:
        return zero, info
    if source_valid is not None:
        valid_source = source_valid.to(device=query_z.device, dtype=torch.bool)
        if not bool(valid_source.any(dim=1).all()):
            # Empty-source rows suppress the entire reader state in forward();
            # they are not the zero-attention-with-residual baseline.
            return zero, info

    def _zero_attend(_q, source, _source_valid):
        # Keep dtype/device and a differentiable connection to query_z only in
        # the own path; baseline itself runs under no_grad below.
        return source.new_zeros((source.size(0), _q.size(1), reader.dim))

    with torch.no_grad(), mock.patch.object(reader, "_attend", side_effect=_zero_attend):
        zero_read = reader(query_z, source_z, q_valid=query_valid,
                           source_valid=source_valid)
        # The real reader multiplies q_valid after its residual/MLP. Keep the
        # same invariant even if a test double omits that final masking.
        if query_valid is not None:
            zero_read = zero_read * query_valid.to(dtype=zero_read.dtype).unsqueeze(-1)
        zero_ce, _, zero_mask = text_reconstruction_loss(
            decoder, zero_read, target_ids, pad_id=pad_id,
            source_is_text=False, valid=query_valid if decoder_valid else None,
            loss_valid=ce_valid)
    if int(zero_mask.sum()) == 0:
        return zero, info
    zero_ce = zero_ce.detach()
    x = float(margin) + own_ce - zero_ce
    loss = F.softplus(x)
    info.update(valid=True, own_ce=float(own_ce.detach()),
                zero_ce=float(zero_ce), x=float(x.detach()))
    return loss, info



def _position_spectral_term(model, mod, tokens, valid, dim, pos=None):
    """当前 optimizer window 的 pooled 位置残差谱（默认关闭的实验项）。

    ν=N-Q、r=min(dim,ν)、Σ=W/ν；历史块 detach。r=0 时返回连接 tokens 的精确零。
    这里不使用 DDP 全局矩，也不乘 world size；状态每步由 _reset_ac_buffer 清空。
    """
    attr = f"_pos_diag_{mod}"
    if pos is None:
        pos = position_centered_diagnostics(
            tokens, valid, getattr(model, attr, None), differentiable=True)
        setattr(model, attr, pos["state"])
    r = int(pos["r_pooled"])
    if r <= 0:
        loss = tokens.sum() * 0.0
        valid_rank = False
    else:
        loss, _, valid_rank = rank_adaptive_spectral_from_moments(
            pos["nu_tensor"], pos["W"], r=r)
    info = {"q": pos["q"], "nu": pos["nu"], "r": r, "valid": bool(valid_rank)}
    return loss, info, pos



def psa_project_residual(z, g, basis, mode="proj"):
    """§2.2.256 PSA：在固定教师共享正交基上计算 RTA 残差。

    proj: P(z-g)，只约束共享投影残差；remove: z-Pg，额外要求 z 的 private 分量为零。
    """
    z_s = (z @ basis) @ basis.t()
    g_s = (g @ basis) @ basis.t()
    if mode == "remove":
        return z - g_s
    if mode == "proj":
        return z_s - g_s
    raise ValueError(f"raw_teacher_shared_mode={mode} 不支持")



def wc_rta_residual(z, g, basis, weights):
    """§2.2.259 WC-RTA：逐样本加权 canonical 残差平方和。"""
    diff = (z - g) @ basis
    return diff.square() * weights.reshape(1, -1)
