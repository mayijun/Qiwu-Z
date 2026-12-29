"""SPT（Z 内无噪状态路径输运）训练目标（DEV §4.1.14 / docs/z-state-path-transport.md）。

从 `training/losses.py` 迁出的 opt-in 损失 helper；默认训练路径不导入、不改变旧损失。
调用方需在 `spt_enabled=True` 时通过 `training.optin.spt_losses` 懒加载。
"""

import torch
import torch.nn.functional as F

from model.optin.geometry import (
    is_identity_metric,
    metric_quad,
    metric_residual_sq,
)


def _spt_broadcast_weight(mask, ref):
    """把共享/有效 mask 广播到 ref 形状的浮点权重；None 返回 None。"""
    if mask is None:
        return None
    m = mask if torch.is_tensor(mask) else torch.as_tensor(mask)
    m = m.to(device=ref.device, dtype=ref.dtype)
    if m.ndim == 1:
        if ref.ndim >= 2 and m.shape[0] == ref.shape[-2]:
            m = m.view(1, -1, 1)
        elif m.shape[0] == ref.shape[-1]:
            m = m.view(1, 1, -1)
        elif ref.ndim >= 3 and m.shape[0] == ref.shape[-3]:
            m = m.view(-1, 1, 1)
        else:
            raise ValueError(
                f"SPT 一维 mask 长度 {m.shape[0]} 与 ref 形状 {tuple(ref.shape)} 不兼容")
    elif m.ndim == 2:
        if ref.ndim == 3 and tuple(m.shape) == (ref.shape[0], ref.shape[1]):
            m = m.unsqueeze(-1)
        elif ref.ndim == 3 and tuple(m.shape) == (ref.shape[1], ref.shape[-1]):
            m = m.unsqueeze(0)
    try:
        return torch.broadcast_to(m, ref.shape)
    except RuntimeError as exc:
        raise ValueError(
            f"SPT mask 形状 {tuple(m.shape)} 无法广播到 {tuple(ref.shape)}") from exc


def _spt_masked_mean(error, weight):
    """masked 元素均值；空 mask 返回与 error 相连的精确零。"""
    denom = weight.sum()
    mean = (error * weight).sum() / denom.clamp_min(1.0)
    zero = error.sum() * 0.0
    return torch.where(denom > 0, mean, zero)


def _spt_masked_mean_per_sample(error, weight):
    """按样本求 masked 均值，返回 [B]；空 mask 样本返回精确零。"""
    if error.ndim == 1:
        denom = weight
        num = error * weight
        zero = error * 0.0
    else:
        dims = tuple(range(1, error.ndim))
        denom = weight.sum(dim=dims)
        num = (error * weight).sum(dim=dims)
        zero = error.sum(dim=dims) * 0.0
    return torch.where(denom > 0, num / denom.clamp_min(1.0), zero)


def spt_region_residual(z, z_target=None, box_low=None, box_high=None,
                        weight=None, metric=None):
    """计算状态 z 相对目标点/箱式区域的逐样本残差 [B]（用于门控伪标签）。

    与 spt_loss 的终点损失共享同一区域口径；调用方负责传入 stop-grad 目标。
    ``metric=None`` 或单位阵走欧氏退化路径；非单位 G_r 用逐 token G-平方距离。
    """
    if metric is not None and not is_identity_metric(metric, z.shape[-1]):
        error = metric_residual_sq(
            z, target=z_target, box_low=box_low, box_high=box_high, metric=metric)
        w = _spt_broadcast_weight(weight, z)
        if w is None:
            w = torch.ones_like(z)
        return _spt_masked_mean_per_sample(error, w.mean(dim=-1))
    if box_low is not None or box_high is not None:
        if box_low is None or box_high is None:
            raise ValueError("spt_region_residual box_low/box_high 必须同时提供")
        low = torch.as_tensor(box_low, device=z.device, dtype=z.dtype)
        high = torch.as_tensor(box_high, device=z.device, dtype=z.dtype)
        violation = F.relu(low - z) + F.relu(z - high)
        error = violation.pow(2)
    elif z_target is not None:
        target = z_target if torch.is_tensor(z_target) else torch.as_tensor(z_target)
        target = target.to(device=z.device, dtype=z.dtype)
        error = (z - target).pow(2)
    else:
        raise ValueError("spt_region_residual 需要 z_target 或 box_low/box_high")
    w = _spt_broadcast_weight(weight, z)
    if w is None:
        w = torch.ones_like(z)
    return _spt_masked_mean_per_sample(error, w)


def spt_gate_loss(gate_logits, gate_target, sample_weight=None):
    """门控 BCE 损失；样本权重为 0/空时返回与 gate_logits 相连的精确零。"""
    if gate_logits is None:
        raise ValueError("spt_gate_loss 需要 gate_logits（启用 SPTStatePath 学习门控）")
    logits = gate_logits if torch.is_tensor(gate_logits) else torch.as_tensor(gate_logits)
    logits = logits.to(dtype=logits.dtype if logits.is_floating_point() else torch.float32)
    target = gate_target if torch.is_tensor(gate_target) else torch.as_tensor(gate_target)
    target = target.to(device=logits.device, dtype=logits.dtype)
    if target.ndim == 0:
        target = target.expand_as(logits)
    try:
        target = torch.broadcast_to(target, logits.shape)
    except RuntimeError as exc:
        raise ValueError(
            f"spt_gate_loss gate_target 形状 {tuple(target.shape)} 无法广播到 "
            f"gate_logits {tuple(logits.shape)}") from exc
    per = F.binary_cross_entropy_with_logits(logits, target, reduction="none")
    zero = per.sum() * 0.0
    if sample_weight is None:
        return per.mean() if per.numel() else zero
    w = sample_weight if torch.is_tensor(sample_weight) else torch.as_tensor(sample_weight)
    w = w.to(device=logits.device, dtype=logits.dtype)
    try:
        w = torch.broadcast_to(w, logits.shape)
    except RuntimeError as exc:
        raise ValueError(
            f"spt_gate_loss sample_weight 形状 {tuple(w.shape)} 无法广播到 "
            f"gate_logits {tuple(logits.shape)}") from exc
    denom = w.sum()
    mean = (per * w).sum() / denom.clamp_min(1.0)
    return torch.where(denom > 0, mean, zero)


def spt_loss(
    spt,
    z_0,
    c=None,
    z_target=None,
    shared_mask=None,
    source_valid=None,
    target_valid=None,
    steps=None,
    box_low=None,
    box_high=None,
    intermediate_targets=None,
    intermediate_weight=0.0,
    stop_target=None,
    stop_weight=0.0,
    step_cost_weight=0.0,
    alignment_mask=None,
    active_mask=None,
    free_mask=None,
    free_weight=0.0,
    path_energy_weight=0.0,
    gate_target=None,
    gate_weight=0.0,
    gate_residual_threshold=None,
    gate_margin=0.0,
    id_weight=0.0,
    return_components=False,
    metric=None,
):
    """SPT 的无噪路径/区域/步长/停止训练目标。

    与 ``conditional_flow_loss`` 的关键区别：``z_0`` 是调用方给定的条件定点，
    不做 ``z_0 ~ N(0,I)`` 采样，也不构造加噪插值；损失只在 ``shared_mask``（若给定）
    与 ``target_valid`` 的交集上约束终点/区域，私有/切向方向不被迫回归单点。

    参数：
      - ``spt``：``SPTStatePath`` 或已经前向得到的输出 dict；
      - ``z_0``: [B,L,D] 起点定点；``z_target``: 可选目标点/样本；
      - ``shared_mask``: 可广播到 [B,L,D] 的共享/可预测 mask（1=约束，0=自由）；
      - ``target_valid``: [B,L] 有效 token mask；与 shared_mask 相乘；
      - ``alignment_mask``: 可选目标 token mask（与 z_final token 位置一致），
        用于排除不应进入终点/区域监督的位置；文本侧 chat 特殊 token 排除由
        forward_losses 的 text_alignment_mask + text_special_token_ids 完成；
      - ``active_mask``: 可选 [B] 状态输运激活 mask；需要把 z0 输运到目标区域的
        样本（输出可为文本或图像）为 1；描述性对齐/纯读出/已满足恒等样本为 0；
        为 0 时端点、路径代价、中间态与停止损失均不计入该样本；
      - ``box_low``/``box_high``: 若给出，终点改用区域约束
        ``relu(low-z)^2 + relu(z-high)^2``（取代目标点 MSE）；
      - ``intermediate_targets``: 可选 [K,B,L,D] 或 [B,L,D] 过程标签；
      - ``stop_target``: 可选 [K,B] 或 [B] 停止 BCE 目标；
      - ``step_cost_weight``: 总步长/步数代价权重（原 path_cost 分项）；
      - ``free_mask`` / ``free_weight``: 自由/切向/私有保持 mask 与权重，
        惩罚 ``(z_final - z_0)^2`` 在自由方向上的位移；
      - ``path_energy_weight``: 离散路径能量 ``Σ 0.5·Δ_k·mean‖v_k‖²`` 权重；
      - ``gate_target``: 可选 [B] 输运门控目标（0/1），省略时可由
        ``z_target``/``box_low``/``box_high`` 在 ``z_0`` 上的残差伪标签生成；
      - ``gate_weight``: 门控 BCE 权重；>0 且 ``gate_target`` 省略时必须给
        ``gate_residual_threshold``（可配合 ``gate_margin`` 忽略阈值附近样本）；
      - ``id_weight``: 恒等/已满足样本零位移正则权重（需要 gate_target 或
        active_mask 提供 closed 样本标识）；
      - ``return_components``: True 时返回分项 dict，否则返回 total 标量。
    """
    if isinstance(spt, dict):
        out = spt
    else:
        _spt_kw = dict(
            z0=z_0, c=c, steps=steps,
            source_valid=source_valid, target_valid=target_valid,
            active_mask=active_mask)
        if metric is not None:
            _spt_kw["metric"] = metric
        out = spt(**_spt_kw)
    if not isinstance(out, dict) or "z_final" not in out:
        raise ValueError("spt_loss 需要 SPTStatePath 输出 dict（含 z_final）")
    z_final = out["z_final"]
    trajectory = out.get("trajectory")
    step_sizes = out.get("step_sizes")
    stop_logits = out.get("stop_logits")

    weight = _spt_broadcast_weight(shared_mask, z_final)
    if target_valid is not None:
        tv = _spt_broadcast_weight(target_valid, z_final)
        weight = tv if weight is None else weight * tv
    if alignment_mask is not None:
        am = _spt_broadcast_weight(alignment_mask, z_final)
        # 对齐 mask 本身是 bool 语义；先转 0/1 再乘，避免非对齐/特殊 token 进入 SPT 损失。
        weight = am if weight is None else weight * am
    if weight is None:
        weight = torch.ones_like(z_final)
    base_weight = weight

    active = None
    if active_mask is not None:
        act = active_mask if torch.is_tensor(active_mask) else torch.as_tensor(active_mask)
        act = act.to(device=z_final.device, dtype=z_final.dtype)
        if act.ndim == 0:
            act = act.expand(z_final.shape[0])
        if act.ndim != 1 or act.shape[0] != z_final.shape[0]:
            raise ValueError(
                "spt_loss active_mask 形状必须为 [B] 或标量，"
                f"收到 {tuple(act.shape)}")
        active = act
        weight = weight * active.view(-1, 1, 1)

    z0_t = z_0 if torch.is_tensor(z_0) else torch.as_tensor(z_0)
    z0_t = z0_t.to(device=z_final.device, dtype=z_final.dtype)
    gate_logits = out.get("gate_logits")
    gate_probs = out.get("gate_probs")

    zero = z_final.sum() * 0.0

    endpoint = zero
    metric_on = metric is not None and not is_identity_metric(metric, z_final.shape[-1])
    if metric_on:
        if box_low is not None or box_high is not None or z_target is not None:
            quad = metric_residual_sq(
                z_final, target=z_target, box_low=box_low,
                box_high=box_high, metric=metric)
            endpoint = _spt_masked_mean(quad, weight.mean(dim=-1))
    elif box_low is not None or box_high is not None:
        if box_low is None or box_high is None:
            raise ValueError("spt_loss box_low/box_high 必须同时提供")
        low = torch.as_tensor(box_low, device=z_final.device, dtype=z_final.dtype)
        high = torch.as_tensor(box_high, device=z_final.device, dtype=z_final.dtype)
        violation = F.relu(low - z_final) + F.relu(z_final - high)
        endpoint = _spt_masked_mean(violation.pow(2), weight)
    elif z_target is not None:
        target = z_target if torch.is_tensor(z_target) else torch.as_tensor(z_target)
        target = target.to(device=z_final.device, dtype=z_final.dtype)
        endpoint = _spt_masked_mean((z_final - target).pow(2), weight)

    path_cost = zero
    if step_sizes is not None:
        if isinstance(step_sizes, (list, tuple)):
            step_sizes = torch.stack(step_sizes, dim=0) if len(step_sizes) else None
        if step_sizes is not None and step_sizes.numel() > 0:
            if active is not None:
                denom = active.sum()
                per_sample = (step_sizes * active.unsqueeze(0)).sum(dim=0)
                path_cost = torch.where(
                    denom > 0,
                    per_sample.sum() / denom.clamp_min(1.0),
                    zero,
                )
            else:
                path_cost = step_sizes.sum(dim=0).mean()

    intermediate = zero
    if intermediate_weight > 0.0 or intermediate_targets is not None:
        if intermediate_targets is not None:
            if trajectory is None or trajectory.numel() == 0:
                intermediate = zero
            else:
                targets = intermediate_targets
                if not torch.is_tensor(targets):
                    targets = torch.as_tensor(targets)
                targets = targets.to(device=trajectory.device, dtype=trajectory.dtype)
                if tuple(targets.shape) == tuple(z_final.shape):
                    targets = targets.unsqueeze(0).expand_as(trajectory)
                try:
                    targets = torch.broadcast_to(targets, trajectory.shape)
                except RuntimeError as exc:
                    raise ValueError(
                        "spt_loss intermediate_targets 形状无法广播到 trajectory "
                        f"{tuple(trajectory.shape)}") from exc
                w4 = weight.unsqueeze(0).expand_as(trajectory)
                err = (trajectory - targets).pow(2)
                intermediate = _spt_masked_mean(err, w4)

    stop = zero
    if stop_weight > 0.0 and stop_target is None:
        raise ValueError("spt_loss stop_weight>0 需要提供 stop_target")
    if stop_target is not None and stop_logits is not None and stop_logits.numel() > 0:
        st = stop_target if torch.is_tensor(stop_target) else torch.as_tensor(stop_target)
        st = st.to(device=stop_logits.device, dtype=stop_logits.dtype)
        if st.ndim == 1 and st.shape[0] == stop_logits.shape[-1]:
            st = st.unsqueeze(0)
        try:
            st = torch.broadcast_to(st, stop_logits.shape)
        except RuntimeError as exc:
            raise ValueError(
                "spt_loss stop_target 形状无法广播到 stop_logits "
                f"{tuple(stop_logits.shape)}") from exc
        if active is not None:
            per = F.binary_cross_entropy_with_logits(stop_logits, st, reduction="none")
            stop_mask = active.view(1, -1).expand_as(per)
            denom = stop_mask.sum()
            stop = torch.where(
                denom > 0, (per * stop_mask).sum() / denom.clamp_min(1.0), zero)
        else:
            stop = F.binary_cross_entropy_with_logits(stop_logits, st)

    path_energy = zero
    if path_energy_weight > 0.0 or out.get("step_energy") is not None:
        step_energy = out.get("step_energy")
        if isinstance(step_energy, (list, tuple)):
            step_energy = torch.stack(step_energy, dim=0) if len(step_energy) else None
        if (step_energy is None and trajectory is not None
                and step_sizes is not None and step_sizes.numel() > 0
                and trajectory.numel() > 0):
            prev = torch.cat([z0_t.unsqueeze(0), trajectory[:-1]], dim=0)
            delta_z = trajectory - prev
            eps = torch.finfo(delta_z.dtype).eps
            e = 0.5 * metric_quad(delta_z, metric).mean(dim=-1) / step_sizes.clamp_min(eps)
            step_energy = torch.where(step_sizes > 0, e, torch.zeros_like(e))
        if step_energy is not None and step_energy.numel() > 0:
            if active is not None:
                denom = active.sum()
                per_sample = (step_energy * active.unsqueeze(0)).sum(dim=0)
                path_energy = torch.where(
                    denom > 0, per_sample.sum() / denom.clamp_min(1.0), zero)
            else:
                path_energy = step_energy.sum(dim=0).mean()

    free = zero
    if free_mask is not None or free_weight > 0.0:
        if free_mask is None:
            raise ValueError("spt_loss free_weight>0 需要提供 free_mask")
        fw = _spt_broadcast_weight(free_mask, z_final)
        if target_valid is not None:
            tv_w = _spt_broadcast_weight(target_valid, z_final)
            fw = tv_w if fw is None else fw * tv_w
        if fw is None:
            fw = torch.ones_like(z_final)
        if metric_on:
            free = _spt_masked_mean(
                metric_quad(z_final - z0_t, metric), fw.mean(dim=-1))
        else:
            free = _spt_masked_mean((z_final - z0_t).pow(2), fw)

    gate = zero
    gate_target_used = None
    if gate_target is not None or gate_weight > 0.0:
        if gate_logits is None:
            raise ValueError(
                "spt_loss gate_weight>0/gate_target 需要 SPT 输出包含 gate_logits")
        if gate_target is not None:
            gt = gate_target if torch.is_tensor(gate_target) else torch.as_tensor(gate_target)
            gt = gt.to(device=gate_logits.device, dtype=gate_logits.dtype)
            if gt.ndim == 0:
                gt = gt.expand(gate_logits.shape)
            if gt.ndim == 2 and gt.shape[1] == 1:
                gt = gt.squeeze(1)
            if tuple(gt.shape) != tuple(gate_logits.shape):
                raise ValueError(
                    "spt_loss gate_target 形状必须为 [B] 或标量，收到 "
                    f"{tuple(gt.shape)}，gate_logits 形状 {tuple(gate_logits.shape)}")
            gate_target_used = gt
            gate = spt_gate_loss(gate_logits, gt)
        else:
            if gate_residual_threshold is None:
                raise ValueError(
                    "spt_loss 省略 gate_target 时需要 gate_residual_threshold")
            margin = float(gate_margin)
            if margin < 0.0:
                raise ValueError("spt_loss gate_margin 必须 >=0")
            thr = float(gate_residual_threshold)
            residual = spt_region_residual(
                z0_t, z_target=z_target, box_low=box_low, box_high=box_high,
                weight=base_weight, metric=metric)
            if margin > 0.0:
                low = residual < thr - margin
                high = residual > thr + margin
                gt = high.to(dtype=gate_logits.dtype)
                sw = (low | high).to(dtype=gate_logits.dtype)
                gate_target_used = gt
                gate = spt_gate_loss(gate_logits, gt, sample_weight=sw)
            else:
                gt = (residual > thr).to(dtype=gate_logits.dtype)
                gate_target_used = gt
                gate = spt_gate_loss(gate_logits, gt)

    id_loss = zero
    if id_weight > 0.0:
        if gate_target_used is not None:
            closed = (gate_target_used <= 0.5).to(dtype=z_final.dtype)
        elif active is not None:
            closed = (active <= 0.0).to(dtype=z_final.dtype)
        else:
            raise ValueError(
                "spt_loss id_weight>0 需要 gate_target 或 active_mask 标识 closed 样本")
        move = (z_final - z0_t).pow(2)
        w_id = base_weight * closed.view(-1, 1, 1)
        id_loss = _spt_masked_mean(move, w_id)

    total = (
        endpoint
        + float(step_cost_weight) * path_cost
        + float(path_energy_weight) * path_energy
        + float(intermediate_weight) * intermediate
        + float(stop_weight) * stop
        + float(free_weight) * free
        + float(gate_weight) * gate
        + float(id_weight) * id_loss
    )
    if return_components:
        return {
            "total": total,
            "endpoint": endpoint,
            "path_cost": path_cost,
            "path_energy": path_energy,
            "intermediate": intermediate,
            "stop": stop,
            "free": free,
            "gate": gate,
            "id": id_loss,
        }
    return total


def spt_step_box_penalty(step_sizes, step_min, step_max):
    """DEV §2.2.319：线性步长的盒约束软惩罚（盒内 0，盒外二次；默认权重 0 旁路）。"""
    smin = float(step_min)
    smax = float(step_max)
    return (
        torch.relu(smin - step_sizes).pow(2)
        + torch.relu(step_sizes - smax).pow(2)
    ).mean()
