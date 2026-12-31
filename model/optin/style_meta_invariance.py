"""DEV §2.2.332：共享语义读出上的 style/meta 反事实不变性（opt-in）。

本模块只实现损失代数核心；调用方（``training.losses.forward_losses``）负责
用现有文本语义读出（SAP semantic pool 或 semantic-masked sample pooling）计算
base/style/meta 读出向量。约定：

- 只使用 ``style`` 与 ``meta`` 两类配对；任何其它键（尤其 ``detail``）一律忽略，
  不做不变性、不做负样本对比。
- anchor 分支始终 stop-grad（``base_q.detach()``；若提供 ``anchor_q`` 也 detach），
  variant 分支保留梯度。
- 每个样本对可用 style/meta 配对求和，再对至少有 1 个有效配对的样本取均值；
  没有有效配对时损失为 0；不使用 batch 统计量/负样本，支持 B=1 与梯度累积。
- 归一化使用 float32 与 eps 保护；零范数配对跳过且计入 ``skipped_zero_norm``，
  不产生 NaN/Inf。

DEV §2.2.332 (f) 几何修复（全部 opt-in，默认 0/关闭；Lean L-SMI-12..15）：
- 参考锚点 ``anchorLoss(x, r; beta) = 1 - cos(x, r) + beta * ||x - r||^2``；
  ``r`` 为冻结参考读出（stop-grad），同时约束方向与范数；
- 跨图像分离 hinge ``relu(max_{b- in Q} cos(x, b-) - cos(x, q0) + m)``；
  ``Q`` 为历史 detached base 队列（FIFO，容量 K>=2，不是当前 batch 统计），
  队列不足 2 条时跳过该样本分离项（贡献 0）；
- SAP 参数信任域 ``weight * ||theta_SAP - theta_SAP*||^2``（theta* 为冻结快照）；
- ``scale_gradient`` 是 straight-through 梯度缩放（前向不变、只缩放 SMI 对 SAP
  的回传梯度），用于抵消 ``semantic_pool_lr_scale=10`` 对 SMI 梯度的放大。
"""

from __future__ import annotations

import math
from typing import Mapping

import torch
import torch.nn.functional as F


def _safe_unit(x: torch.Tensor, eps: float) -> tuple[torch.Tensor, torch.Tensor]:
    """按最后一维做 L2 归一化；返回 (unit, nonzero_mask)。``x`` 须为 [B,D]。"""
    xf = x.float()
    norm = xf.norm(dim=-1, keepdim=True)
    valid = norm.squeeze(-1) > float(eps)
    unit = xf / norm.clamp_min(float(eps))
    return unit, valid


def scale_gradient(x: torch.Tensor, scale: float) -> torch.Tensor:
    """straight-through 梯度缩放：前向恒为 ``x``，反向对 ``x`` 的梯度乘 ``scale``。"""
    s = float(scale)
    if s == 1.0:
        return x
    xd = x.detach()
    return xd + s * (x - xd)


def reference_anchor_loss(
    x: torch.Tensor,
    r: torch.Tensor,
    *,
    beta: float = 0.0,
    active: torch.Tensor | None = None,
    eps: float = 1e-8,
) -> tuple[torch.Tensor, dict[str, object]]:
    """冻结参考锚点损失 ``1 - cos(x, r) + beta * ||x - r||^2``（对有效行取均值）。

    ``x`` 保留梯度（当前 base 读出），``r`` 始终 stop-grad（冻结参考读出）。
    零范数或非 active 行跳过并计入 ``skipped``；无有效行时返回可反向零图。
    """
    if x.ndim != 2 or r.ndim != 2:
        raise ValueError(
            f"reference_anchor_loss 需要 [B,D]，收到 {tuple(x.shape)} / {tuple(r.shape)}")
    if tuple(x.shape) != tuple(r.shape):
        raise ValueError(
            f"reference_anchor_loss 形状不一致 {tuple(x.shape)} vs {tuple(r.shape)}")
    batch = int(x.size(0))
    device = x.device
    xf = x.float()
    rf = r.to(device=device).float().detach()
    x_dir, x_valid = _safe_unit(xf, eps)
    r_dir, r_valid = _safe_unit(rf, eps)
    if active is None:
        act = torch.ones(batch, device=device, dtype=torch.bool)
    else:
        act = torch.as_tensor(active, device=device).to(dtype=torch.bool).reshape(-1)
        if act.numel() != batch:
            raise ValueError(
                f"reference_anchor_loss active 长度必须为 {batch}，收到 {act.numel()}")
    valid = act & x_valid & r_valid
    skipped = (act & ~valid).to(dtype=torch.long).sum()
    cos = (x_dir * r_dir).sum(dim=-1)
    sq = (xf - rf).pow(2).sum(dim=-1)
    ell = (1.0 - cos) + float(beta) * sq
    row_sum = torch.where(valid, ell, torch.zeros_like(ell))
    count = valid.to(dtype=torch.long).sum()
    if int(count.detach().item()) == 0:
        loss = xf.sum() * 0.0
    else:
        loss = row_sum.sum() / count.to(row_sum.dtype)
    wmask = valid.to(row_sum.dtype)
    wsum = wmask.sum()
    cos_mean = (torch.where(valid, cos, torch.zeros_like(cos)).sum()
                / wsum.clamp_min(1.0))
    sq_mean = (torch.where(valid, sq, torch.zeros_like(sq)).sum()
               / wsum.clamp_min(1.0))
    info: dict[str, object] = {
        "rows": count,
        "skipped": skipped,
        "cos_mean": cos_mean,
        "sq_mean": sq_mean,
    }
    return loss, info


def semantic_pool_capture_params(module) -> dict[str, torch.Tensor]:
    """冻结快照 ``SemanticAttentionPool`` 参数（detach clone，不注册为子模块）。"""
    return {
        name: param.detach().clone()
        for name, param in module.named_parameters()
    }


def semantic_pool_readout_with_params(
    feat: torch.Tensor,
    mask: torch.Tensor | None,
    params: Mapping[str, torch.Tensor],
) -> torch.Tensor:
    """用给定参数快照复现 ``SemanticAttentionPool.forward`` 的读出（供冻结参考）。

    数学与 ``model.encoder.SemanticAttentionPool`` 一致：fp32 scores/softmax，
    加权和在输入 dtype 下完成，最后线性 head。调用方通常包在 ``torch.no_grad``。
    """
    if feat.ndim != 3:
        raise ValueError(f"semantic_pool 需要 [B,L,D] hidden，实际 {tuple(feat.shape)}")
    # 快照可在 CPU/低精度存档（checkpoint 迁移），按 feat 的 device/dtype 对齐。
    query = params["query"].to(device=feat.device).float()
    tower_dim = int(query.shape[0])
    scores = torch.matmul(feat.float(), query) / math.sqrt(tower_dim)
    if mask is not None:
        m = mask.to(device=feat.device, dtype=torch.bool)
        if tuple(m.shape) != tuple(scores.shape):
            raise ValueError(
                f"semantic_pool mask 形状 {tuple(m.shape)} 必须与 scores {tuple(scores.shape)} 一致")
        row_has = m.any(dim=1, keepdim=True)
        m = torch.where(row_has, m, torch.ones_like(m))
        scores = scores.masked_fill(~m, float("-inf"))
    attn = torch.softmax(scores, dim=1).to(dtype=feat.dtype)
    pooled = torch.sum(attn.unsqueeze(-1) * feat, dim=1)
    w = params["head.weight"].to(device=feat.device, dtype=pooled.dtype)
    b = params["head.bias"].to(device=feat.device, dtype=pooled.dtype)
    return F.linear(pooled, w, b)


def smi_state_to_checkpoint(
    state: Mapping[str, object] | None,
) -> dict[str, object] | None:
    """把内存 ``model._smi_state`` 转为可落盘的 CPU fp32 副本（供 resume）。

    - ``sap_params``：冻结 SAP 参数快照；全部 detach 到 CPU float32，独立于
      ``save_dtype=bf16`` 的权重降精度（参考口径需保持 fp32）。
    - ``queue_buf/queue_ptr/queue_count``：分离 hinge 的历史 base 单位读出 FIFO。
    - 状态为空/不存在时返回 ``None``，checkpoint 不写 ``smi_state`` 键（默认路径与
      旧格式逐位不变）。
    """
    if not isinstance(state, Mapping) or not state:
        return None
    out: dict[str, object] = {}
    sap = state.get("sap_params")
    if isinstance(sap, Mapping) and sap:
        params = {
            str(name): value.detach().to(
                device="cpu", dtype=torch.float32).clone()
            for name, value in sap.items()
            if torch.is_tensor(value)
        }
        if params:
            out["sap_params"] = params
    buf = state.get("queue_buf")
    if torch.is_tensor(buf) and buf.ndim == 2 and int(buf.size(0)) > 0:
        cap = int(buf.size(0))
        out["queue_buf"] = buf.detach().to(
            device="cpu", dtype=torch.float32).clone()
        out["queue_ptr"] = int(state.get("queue_ptr", 0)) % cap
        out["queue_count"] = max(
            0, min(int(state.get("queue_count", 0)), cap))
    return out or None


def smi_state_from_checkpoint(
    blob: Mapping[str, object] | None,
    *,
    device: torch.device | str,
    q_dim: int | None = None,
    queue_size: int | None = None,
    module=None,
) -> dict[str, object]:
    """从 checkpoint ``smi_state`` 恢复内存状态（含 device/dtype 迁移与兼容）。

    - 缺键/空：返回 ``{}``，调用方按首次激活重新捕获冻结参考。
    - ``sap_params``：迁移到 ``device``（fp32）；若给定 ``module``，参数名与形状
      必须完全匹配，否则丢弃该快照（避免恢复后信任域引用旧结构参数报错）。
    - 队列：若与当前 ``(queue_size, q_dim)`` 不匹配则丢弃队列但保留 SAP 快照；
      匹配时恢复 FIFO 缓冲、指针（取模）与计数（夹到 ``[0, K]``），后续 microbatch
      从原游标继续入队。
    """
    if blob is None:
        return {}
    if not isinstance(blob, Mapping):
        raise ValueError(f"smi_state 必须是 dict，收到 {type(blob).__name__}")
    out: dict[str, object] = {}
    sap = blob.get("sap_params")
    if isinstance(sap, Mapping) and sap:
        restored = {
            str(name): value.detach().to(
                device=device, dtype=torch.float32).clone()
            for name, value in sap.items()
            if torch.is_tensor(value)
        }
        ok = bool(restored)
        if ok and module is not None:
            expected = {
                str(name): tuple(param.shape)
                for name, param in module.named_parameters()
            }
            ok = (set(restored) == set(expected)
                  and all(tuple(restored[name].shape) == expected[name]
                          for name in expected))
        if ok:
            out["sap_params"] = restored
    buf = blob.get("queue_buf")
    if torch.is_tensor(buf) and buf.ndim == 2 and int(buf.size(0)) > 0:
        cap = int(buf.size(0))
        dim = int(buf.size(1))
        shape_ok = (q_dim is None or dim == int(q_dim))
        if queue_size is not None and int(queue_size) >= 2:
            shape_ok = shape_ok and cap == int(queue_size)
        if shape_ok:
            out["queue_buf"] = buf.detach().to(
                device=device, dtype=torch.float32).clone()
            out["queue_ptr"] = int(blob.get("queue_ptr", 0)) % cap
            out["queue_count"] = max(
                0, min(int(blob.get("queue_count", 0)), cap))
    return out


def sap_trust_region_sum_sq(
    params: list[torch.Tensor],
    ref_params: Mapping[str, torch.Tensor],
    names: list[str] | None = None,
) -> tuple[torch.Tensor, int]:
    """SAP 参数信任域 ``||theta - theta*||^2``（未乘外层权重），返回 (sum_sq, numel)。"""
    if not params:
        return torch.zeros(()), 0
    total = None
    numel = 0
    for idx, p in enumerate(params):
        name = names[idx] if names is not None else None
        if name is None:
            raise ValueError("sap_trust_region_sum_sq 需要参数名为参考键")
        if name not in ref_params:
            raise ValueError(f"信任域缺少参考参数 {name}")
        r = ref_params[name]
        if tuple(r.shape) != tuple(p.shape):
            raise ValueError(
                f"信任域参考形状不匹配 {name}: {tuple(r.shape)} vs {tuple(p.shape)}")
        diff = p.float() - r.to(device=p.device).float()
        term = diff.pow(2).sum()
        total = term if total is None else total + term
        numel += int(p.numel())
    assert total is not None
    return total, numel


def style_meta_invariance_loss(
    base_q: torch.Tensor,
    variants: Mapping[str, torch.Tensor | None] | None = None,
    *,
    active: Mapping[str, torch.Tensor] | None = None,
    anchor_q: torch.Tensor | None = None,
    eps: float = 1e-8,
    sep_queue: torch.Tensor | None = None,
    sep_weight: float = 0.0,
    sep_margin: float = 0.0,
    sep_min_queue: int = 2,
) -> tuple[torch.Tensor, dict[str, object]]:
    """计算 style/meta 反事实余弦不变性原始损失（未乘外层权重）。

    Args:
        base_q: ``[B,D]`` 共享语义读出；默认作为 stop-grad anchor。
        variants: ``{"style": Tensor[B,D], "meta": Tensor[B,D], ...}``；
            只读取 ``style``/``meta``，``detail`` 等其它键完全忽略。
        active: 可选 ``{"style": Bool[B], "meta": Bool[B]}`` 逐行配对掩码；
            未提供时对应存在的 variant 默认全 True。
        anchor_q: 可选 ``[B,D]`` 替代 anchor（例如未来 EMA target 读出）；同样 detach。
        eps: 零范数保护阈值。
        sep_queue: 可选 ``[K,D]`` 历史 detached base 读出队列（几何修复分离 hinge）；
            队列条目始终 stop-grad。不足 ``sep_min_queue`` 条有效条目时该样本分离项
            贡献 0 并计入 ``sep_skipped_short_queue``。
        sep_weight: 分离 hinge 内层权重（λ_sep，随 variant 项一起由外层 SMI 权重缩放）。
        sep_margin: 分离 hinge margin ``m``。
        sep_min_queue: 允许启用分离项的最小有效队列长度（默认 2，B=1 无 batch 负例）。

    Returns:
        (loss, info)。``loss`` 为标量 float32 tensor；``info`` 中的计数/余弦为
        tensor，便于调用方按诊断开关决定是否取标量。
    """
    if base_q.ndim != 2:
        raise ValueError(f"base_q 必须是 [B,D]，收到 {tuple(base_q.shape)}")
    batch, dim = int(base_q.size(0)), int(base_q.size(1))
    device = base_q.device
    variants = {} if variants is None else variants
    active = {} if active is None else active

    base_f = base_q.float()
    # stop-grad：anchor 不向 base 分支回传 SMI 梯度（base 分支仍由既有损失训练）。
    anchor_src = base_f if anchor_q is None else anchor_q.to(device=device).float()
    if anchor_src.ndim != 2 or anchor_src.size(0) != batch or anchor_src.size(1) != dim:
        raise ValueError(
            f"anchor_q 必须是 [{batch},{dim}]，收到 {tuple(anchor_src.shape)}")
    anchor_dir, anchor_valid = _safe_unit(anchor_src.detach(), eps)

    sep_w = float(sep_weight)
    if not math.isfinite(sep_w) or sep_w < 0.0:
        raise ValueError("sep_weight 必须为有限非负数")
    margin = float(sep_margin)
    if not math.isfinite(margin) or margin < 0.0:
        raise ValueError("sep_margin 必须为有限非负数")
    min_queue = max(1, int(sep_min_queue))

    if sep_queue is not None:
        if sep_queue.ndim != 2 or int(sep_queue.size(1)) != dim:
            raise ValueError(
                f"sep_queue 必须是 [K,{dim}]，收到 {tuple(sep_queue.shape)}")
        queue_src = sep_queue.to(device=device).float().detach()
        q_dir, q_valid = _safe_unit(queue_src, eps)
        q_dir = q_dir[q_valid]
        q_count = int(q_dir.size(0))
    else:
        q_dir = None
        q_count = 0
    queue_ready = bool(q_dir is not None and q_count >= min_queue)

    row_sum = torch.zeros(batch, device=device, dtype=torch.float32)
    row_has = torch.zeros(batch, device=device, dtype=torch.bool)
    any_variant = False
    skipped_zero = torch.zeros((), device=device, dtype=torch.long)
    pair_counts: dict[str, torch.Tensor] = {}
    cos_means: dict[str, torch.Tensor] = {}
    sep_pair_counts: dict[str, torch.Tensor] = {}
    sep_hinge_means: dict[str, torch.Tensor] = {}
    sep_skipped_short = torch.zeros((), device=device, dtype=torch.long)
    zero = torch.zeros((), device=device, dtype=torch.float32)

    for kind in ("style", "meta"):
        v = variants.get(kind)
        if v is None:
            continue
        any_variant = True
        if v.ndim != 2 or v.size(0) != batch or v.size(1) != dim:
            raise ValueError(
                f"variant[{kind!r}] 必须是 [{batch},{dim}]，收到 {tuple(v.shape)}")
        act_src = active.get(kind)
        if act_src is None:
            act = torch.ones(batch, device=device, dtype=torch.bool)
        else:
            act = torch.as_tensor(act_src, device=device).to(dtype=torch.bool).reshape(-1)
            if act.numel() != batch:
                raise ValueError(
                    f"active[{kind!r}] 长度必须为 {batch}，收到 {act.numel()}")
        v_dir, v_valid = _safe_unit(v, eps)
        valid_pair = act & anchor_valid & v_valid
        # 若提供 base_q 且与 anchor_q 不同，仍要求 base 侧非零；当前两者同源。
        if anchor_q is not None:
            _, base_valid = _safe_unit(base_f, eps)
            valid_pair = valid_pair & base_valid
        skipped_zero = skipped_zero + (
            act & ~valid_pair).to(dtype=torch.long).sum()
        cos = (v_dir * anchor_dir).sum(dim=-1)
        ell = 1.0 - cos
        row_contrib = ell
        sep_valid = torch.zeros(batch, device=device, dtype=torch.bool)
        if sep_w > 0.0:
            if queue_ready:
                # 队列已 detach；负例余弦 max over 历史 base 读出（非当前 batch）。
                neg = torch.matmul(v_dir.detach(), q_dir.t()).max(dim=-1).values
                # anchor 侧已 stop-grad；保留 variant v_dir 经 cos 的梯度。
                hinge = torch.relu(neg - cos + margin)
                sep_valid = valid_pair
                row_contrib = row_contrib + sep_w * torch.where(
                    sep_valid, hinge, torch.zeros_like(hinge))
            else:
                sep_skipped_short = sep_skipped_short + valid_pair.to(
                    dtype=torch.long).sum()
        row_sum = row_sum + torch.where(
            valid_pair, row_contrib, torch.zeros_like(row_contrib))
        row_has = row_has | valid_pair
        cnt = valid_pair.to(dtype=torch.long).sum()
        pair_counts[kind] = cnt
        cos_sum = torch.where(valid_pair, cos, torch.zeros_like(cos)).sum()
        cos_means[kind] = cos_sum / cnt.clamp_min(1).to(cos_sum.dtype)
        if sep_w > 0.0:
            scnt = sep_valid.to(dtype=torch.long).sum()
            sep_pair_counts[kind] = scnt
            if queue_ready:
                sep_sum = torch.where(
                    sep_valid, hinge, torch.zeros_like(hinge)).sum()
                sep_hinge_means[kind] = sep_sum / scnt.clamp_min(1).to(sep_sum.dtype)
            else:
                sep_hinge_means[kind] = zero

    active_rows = row_has.to(dtype=torch.long).sum()
    if not any_variant:
        # 仅 detail 或完全没有可用 variant：零损失；保持可反向的零图。
        loss = base_f.sum() * 0.0
    else:
        loss = row_sum.sum() / active_rows.clamp_min(1).to(row_sum.dtype)

    info: dict[str, object] = {
        "active_rows": active_rows,
        "style_pairs": pair_counts.get("style", zero.new_zeros((), dtype=torch.long)),
        "meta_pairs": pair_counts.get("meta", zero.new_zeros((), dtype=torch.long)),
        "style_cos": cos_means.get("style", zero),
        "meta_cos": cos_means.get("meta", zero),
        "skipped_zero_norm": skipped_zero,
        "detail_ignored": bool("detail" in variants),
        "variants_present": sorted(str(k) for k in variants.keys()),
        "queue_count": torch.full((), q_count, device=device, dtype=torch.long),
        "sep_ready": bool(queue_ready) and sep_w > 0.0,
        "sep_style_pairs": sep_pair_counts.get(
            "style", zero.new_zeros((), dtype=torch.long)),
        "sep_meta_pairs": sep_pair_counts.get(
            "meta", zero.new_zeros((), dtype=torch.long)),
        "sep_style_hinge": sep_hinge_means.get("style", zero),
        "sep_meta_hinge": sep_hinge_means.get("meta", zero),
        "sep_skipped_short_queue": sep_skipped_short,
    }
    return loss, info
