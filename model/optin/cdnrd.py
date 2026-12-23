"""DEV §2.2.281：CD-NRD 条件 dropout 单条件共享预测器（opt-in）。

实现边界（见 math/dev.md §2.2.281；阶段 1 独立冻结探针 C855 PASS 后实现）：
- 单个共享线性条件预测器 f_theta(X;S) = b + 1[m∈S] W_m z_m + 1[o∈S] W_o o_m，
  在图像/文本两个目标模态间共享 (W_m, W_o, b)；W_m 恒等初始化、W_o 零初始化、
  b 零初始化（S={m} 初始严格退化为 TGC-RTA 残差）。
- 条件 S∈{empty, m, o, j} 逐样本由独立 CPU generator 确定性抽取（不消耗主训练
  RNG），严格 B=1 良定义，无 batch 统计/队列/自定义 backward。
  同模态条件 m 为在线 masked 上下文 pooled Z（梯度可回传 encoder）；
  跨模态条件 o 为另一模态完整教师中心化特征（stop-grad）。
  跨模态 drop：S 不含 o 时条件被丢弃；swap：S 含 o 时按概率替换为 donor
  的跨模态教师特征（B>1 用同批其他行；B=1 用持久 donor 环形缓冲；无 donor
  时回退为丢弃并记录 fallback）。
- 目标 Y_m 为 TGC 因果中心化冻结教师特征（stop-grad）。损失为采样条件的逐样本
  MSE 混合；采样概率 pi(S) 是配置常量。默认 soft_weight=0 时损失权重恒 1，
  与阶段 2 旧路径逐字节一致。
- 测量通道与默认优化权重分离：以 no_grad 在当前预测器上记录干净四条件风险
  risk_ema（持久 buffer，随 checkpoint 保存/恢复）；默认派生 g_m、g_o、g_{m|o}、
  g_{o|m}、iota 仅作诊断，不参与 loss 权重。
- §2.2.281 §11 B1-B4 阶段 3 opt-in（raw_teacher_cdnrd_soft_weight=1）：用历史
  慢 EMA（risk_ema, beta_slow）与快 EMA（risk_fast_ema, beta_fast）的干净条件风险
  状态计算 detached 学习进度权重
  w_S = (wmin+wmax)/2 + ((wmax-wmin)/2)*((m_S-f_S)/(m_S+f_S+eps))；
  权重在 optimizer step 首个 microbatch 由 prior-step EMA 快照计算，同一 step 的
  g 个 microbatch 复用同一 w_S 向量；slow/fast EMA 与 risk_count 每 optimizer step
  更新一次（用步内平均 clean risk；risk_count 是 step 计数；未传 micro_index/
  grad_accum 时按 g=1 处理）。权重 stop-grad、不进入目标，非负风险状态 + eps>0
  保证 w_S∈[wmin,wmax] 且 wmin>0（Lean B1-B4）；无 batch 统计，B=1 良定义。
- 不声称：不证明有限样本/高维风险差显著、优化收敛、语义/反塌缩/decoder
  源消费收益或共享 encoder 参数级解耦；阶段 3 100 步 pilot 需另立预注册。
"""

from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F


class CDNRDHead(nn.Module):
    """共享条件预测器 + 持久风险 EMA + 持久跨模态 donor 缓冲。"""

    def __init__(self, cfg):
        super().__init__()
        self.dim = int(cfg.dim)
        if self.dim < 1:
            raise ValueError("CD-NRD 需要 dim>=1")
        self.p_empty = float(getattr(cfg, "raw_teacher_cdnrd_p_empty", 0.25))
        self.p_m = float(getattr(cfg, "raw_teacher_cdnrd_p_m", 0.25))
        self.p_o = float(getattr(cfg, "raw_teacher_cdnrd_p_o", 0.25))
        self.p_j = float(getattr(cfg, "raw_teacher_cdnrd_p_j", 0.25))
        probs = (self.p_empty, self.p_m, self.p_o, self.p_j)
        if any((not math.isfinite(p) or p < 0.0) for p in probs):
            raise ValueError("CD-NRD 条件概率必须为有限非负数")
        if abs(sum(probs) - 1.0) > 1e-6:
            raise ValueError(
                f"CD-NRD 条件概率之和必须为 1，实际 {sum(probs):.8g}")
        self._probs = torch.tensor(probs, dtype=torch.float32)
        self.ema_beta = float(getattr(cfg, "raw_teacher_cdnrd_ema_beta", 0.05))
        if not math.isfinite(self.ema_beta) or not (0.0 < self.ema_beta <= 1.0):
            raise ValueError("CD-NRD ema_beta 必须在 (0,1]")
        self.swap_prob = float(getattr(cfg, "raw_teacher_cdnrd_swap_prob", 0.25))
        if not math.isfinite(self.swap_prob) or not (0.0 <= self.swap_prob <= 1.0):
            raise ValueError("CD-NRD swap_prob 必须在 [0,1]")
        self.donor_capacity = int(getattr(cfg, "raw_teacher_cdnrd_donor_capacity", 64))
        if self.donor_capacity < 1:
            raise ValueError("CD-NRD donor_capacity 必须 >=1")
        self.soft_weight = bool(int(
            getattr(cfg, "raw_teacher_cdnrd_soft_weight", 0) or 0))
        self.w_min = float(getattr(cfg, "raw_teacher_cdnrd_w_min", 0.5))
        self.w_max = float(getattr(cfg, "raw_teacher_cdnrd_w_max", 1.5))
        self.soft_eps = float(getattr(cfg, "raw_teacher_cdnrd_soft_eps", 0.25))
        self.fast_ema_beta = float(
            getattr(cfg, "raw_teacher_cdnrd_fast_ema_beta", 0.20))
        if (not math.isfinite(self.w_min) or self.w_min <= 0.0
                or not math.isfinite(self.w_max) or self.w_max < self.w_min):
            raise ValueError("CD-NRD w_min/w_max 必须有限且 0<w_min<=w_max")
        if not math.isfinite(self.soft_eps) or self.soft_eps <= 0.0:
            raise ValueError("CD-NRD soft_eps 必须为有限正数")
        if (not math.isfinite(self.fast_ema_beta)
                or not (0.0 < self.fast_ema_beta <= 1.0)):
            raise ValueError("CD-NRD fast_ema_beta 必须在 (0,1]")
        # §2.2.286 RTA-SP-CDNRD 变体 A：确定性循环 + stop-grad z 辅助项。
        self.rta_sp = bool(int(
            getattr(cfg, "raw_teacher_cdnrd_rta_sp", 0) or 0))
        self.rta_sp_lambda = float(
            getattr(cfg, "raw_teacher_cdnrd_rta_sp_lambda", 0.0) or 0.0)
        if self.rta_sp:
            if self.soft_weight:
                raise ValueError(
                    "RTA-SP-CDNRD 当前阶段要求 raw_teacher_cdnrd_soft_weight=0"
                    "（w_S≡1）")
            if (not math.isfinite(self.rta_sp_lambda)
                    or self.rta_sp_lambda < 0.0):
                raise ValueError(
                    "RTA-SP-CDNRD lambda 必须为有限非负数")

        self.self_proj = nn.Linear(self.dim, self.dim, bias=False)
        nn.init.eye_(self.self_proj.weight)
        self.cross_proj = nn.Linear(self.dim, self.dim, bias=False)
        nn.init.zeros_(self.cross_proj.weight)
        self.bias = nn.Parameter(torch.zeros(self.dim))

        # 测量通道（stop-grad，持久保存/恢复）：risk_ema 顺序 [empty, m, o, j]。
        self.register_buffer("risk_ema", torch.zeros(4, dtype=torch.float32),
                             persistent=True)
        self.register_buffer("risk_count", torch.zeros((), dtype=torch.long),
                             persistent=True)
        if self.soft_weight:
            # 仅 soft_weight=1 注册快 EMA buffer，保持旧路径 state_dict 完全不变。
            self.register_buffer("risk_fast_ema", torch.zeros(4, dtype=torch.float32),
                                 persistent=True)
        if self.soft_weight or self.rta_sp:
            # 步内累积不落盘（checkpoint 只在 optimizer step 结束写）；非持久化，
            # 不改变 state_dict 键集合。RTA-SP 也按 optimizer step 聚合干净风险。
            self.register_buffer("_risk_step_sum", torch.zeros(4, dtype=torch.float32),
                                 persistent=False)
            self.register_buffer("_risk_step_count", torch.zeros((), dtype=torch.long),
                                 persistent=False)
        # B=1 的跨模态 swap donor 历史（当前样本使用 prior donor，写入发生在之后）。
        self.register_buffer(
            "donor_image", torch.zeros(self.donor_capacity, self.dim,
                                       dtype=torch.float32),
            persistent=True)
        self.register_buffer(
            "donor_text", torch.zeros(self.donor_capacity, self.dim,
                                      dtype=torch.float32),
            persistent=True)
        self.register_buffer("donor_count", torch.zeros((), dtype=torch.long),
                             persistent=True)
        self.register_buffer("donor_cursor", torch.zeros((), dtype=torch.long),
                             persistent=True)

    def _sample_conditions(self, batch: int, device: torch.device, seed: int):
        """独立 CPU 随机流抽样 S∈{empty,m,o,j} 与跨模态 swap 请求。"""
        gen = torch.Generator(device="cpu").manual_seed(int(seed))
        idx = torch.multinomial(
            self._probs, int(batch), replacement=True, generator=gen).to(device)
        use_m = (idx == 1) | (idx == 3)
        use_o = (idx == 2) | (idx == 3)
        swap_u = torch.rand(int(batch), generator=gen).to(device)
        swap_req = use_o & (swap_u < float(self.swap_prob))
        return idx, use_m, use_o, swap_req

    def _donor_features(self, valid_mask: torch.Tensor, seed: int,
                        batch: int, device: torch.device,
                        g_image_centered: torch.Tensor,
                        g_text_centered: torch.Tensor, swap_req: torch.Tensor):
        """返回图像/文本目标各自可用的 donor 跨模态特征与 fallback 掩码。

        image 目标的跨模态条件是 text 教师，故使用 donor_text；text 目标反之。
        B>1 时优先使用同批其他行；B=1 时使用持久 donor 历史；均不可用则回退丢弃。
        """
        n_req = int(swap_req.sum().item())
        zero_mask = torch.zeros(batch, dtype=torch.bool, device=device)
        if n_req == 0:
            return None, None, zero_mask
        if batch > 1:
            gen = torch.Generator(device="cpu").manual_seed(int(seed) + 17)
            perm = torch.randperm(batch, generator=gen).to(device)
            # 保证不是自己：同批至少两行时，随机置换若碰巧固定点则循环右移。
            same = perm == torch.arange(batch, device=device)
            if bool(same.all()):
                perm = torch.roll(perm, shifts=1)
            else:
                # 对固定点用右移后的索引替换，保证 donor 不等于自身。
                shifted = torch.roll(torch.arange(batch, device=device), shifts=1)
                perm = torch.where(same, shifted, perm)
            donor_image = g_image_centered[perm].detach().float()
            donor_text = g_text_centered[perm].detach().float()
            return donor_image, donor_text, zero_mask
        count = int(self.donor_count.item())
        if count <= 0:
            return None, None, swap_req.to(dtype=torch.bool)
        gen = torch.Generator(device="cpu").manual_seed(int(seed) + 17)
        pick = torch.randint(0, count, (int(batch),), generator=gen).to(device)
        donor_image = self.donor_image[pick].to(device=device, dtype=torch.float32)
        donor_text = self.donor_text[pick].to(device=device, dtype=torch.float32)
        return donor_image, donor_text, zero_mask

    @torch.no_grad()
    def measure_clean_risks(self, z_image: torch.Tensor, z_text: torch.Tensor,
                            cross_image: torch.Tensor, cross_text: torch.Tensor,
                            target_image: torch.Tensor, target_text: torch.Tensor,
                            valid_mask: torch.Tensor, training: bool,
                            micro_index: int | None = None,
                            grad_accum: int | None = None):
        """no_grad 干净四条件风险测量。

        soft_weight=0 且 rta_sp=0：保持旧路径，training 时每个 microbatch 更新
        持久 EMA。
        soft_weight=1 或 rta_sp=1：按 optimizer step 聚合；micro_index 为步内
        microbatch 序号，grad_accum 为每步微批数（缺省视为 g=1）。仅当
        micro_index==0 重置步内累积，仅在最后微批用步内平均 clean risk 更新一次
        慢 EMA（soft_weight=1 时同时更新快 EMA）与 risk_count，其余微批保持 EMA
        不变。RTA-SP 的干净风险全部四条件 no_grad 且仅作诊断，不进入 loss 权重。
        """
        b = self.bias.float().unsqueeze(0).expand(int(z_image.size(0)), -1)
        si = F.linear(z_image.float(), self.self_proj.weight.float())
        st = F.linear(z_text.float(), self.self_proj.weight.float())
        ci = F.linear(cross_image.float(), self.cross_proj.weight.float())
        ct = F.linear(cross_text.float(), self.cross_proj.weight.float())
        pi = torch.stack([b, b + si, b + ci, b + si + ci], dim=0)
        pt = torch.stack([b, b + st, b + ct, b + st + ct], dim=0)
        ei = (pi - target_image.float().unsqueeze(0)).pow(2).mean(dim=-1)
        et = (pt - target_text.float().unsqueeze(0)).pow(2).mean(dim=-1)
        err = 0.5 * (ei + et)  # [4, B]
        risks = err[:, valid_mask].mean(dim=1).detach().float()
        if training:
            cur = risks.to(device=self.risk_ema.device, dtype=torch.float32)
            if not (self.soft_weight or self.rta_sp):
                n = int(self.risk_count.item()) + 1
                if n <= 1:
                    self.risk_ema.copy_(cur)
                else:
                    self.risk_ema.mul_(1.0 - self.ema_beta).add_(
                        cur, alpha=self.ema_beta)
                self.risk_count.fill_(n)
                return risks.detach()
            g = 1 if grad_accum is None else int(grad_accum)
            idx = 0 if micro_index is None else int(micro_index)
            if g < 1 or idx < 0 or idx >= g:
                raise ValueError(
                    f"CD-NRD micro_index={micro_index} 与 grad_accum={grad_accum} 非法")
            if idx == 0:
                self._risk_step_sum.zero_()
                self._risk_step_count.zero_()
            self._risk_step_sum.add_(cur)
            self._risk_step_count.add_(1)
            if idx == g - 1:
                count = max(1, int(self._risk_step_count.item()))
                step_cur = self._risk_step_sum / float(count)
                n = int(self.risk_count.item()) + 1
                if n <= 1:
                    self.risk_ema.copy_(step_cur)
                    if self.soft_weight:
                        self.risk_fast_ema.copy_(step_cur)
                else:
                    self.risk_ema.mul_(1.0 - self.ema_beta).add_(
                        step_cur, alpha=self.ema_beta)
                    if self.soft_weight:
                        self.risk_fast_ema.mul_(1.0 - self.fast_ema_beta).add_(
                            step_cur, alpha=self.fast_ema_beta)
                self.risk_count.fill_(n)
                self._risk_step_sum.zero_()
                self._risk_step_count.zero_()
        return risks.detach()

    def rta_sp_condition(self, step: int, micro_index: int | None,
                         grad_accum: int | None) -> tuple[int, int]:
        """§2.2.286 确定性循环 C=(m,o,j,∅) 的条件索引与全局微批序号 q。

        q = t*g + (r-1) = step*grad_accum + micro_index（step 为 1-based
        optimizer step，micro_index=r-1∈[0,g-1]）；cycle position = q mod 4，
        0→m,1→o,2→j,3→∅。返回 cond_idx（沿用 [∅,m,o,j] 顺序）与 q。
        """
        g = 1 if grad_accum is None else int(grad_accum)
        r = 0 if micro_index is None else int(micro_index)
        if g < 1 or r < 0 or r >= g:
            raise ValueError(
                f"RTA-SP-CDNRD micro_index={micro_index} 与 "
                f"grad_accum={grad_accum} 非法")
        t = int(step)
        if t < 1:
            raise ValueError("RTA-SP-CDNRD 需要 1-based optimizer step >=1")
        q = t * g + r
        pos = q % 4
        cond_idx = (pos + 1) % 4  # [m,o,j,empty] cycle -> [empty,m,o,j]
        return int(cond_idx), int(q)

    def _rta_sp_swap_request(self, use_o: bool, seed: int) -> torch.Tensor:
        """独立 CPU 随机流决定当前条件是否请求跨模态 donor swap。"""
        if not use_o:
            return torch.zeros(1, dtype=torch.bool)
        gen = torch.Generator(device="cpu").manual_seed(int(seed))
        u = float(torch.rand(1, generator=gen).item())
        return torch.tensor([u < float(self.swap_prob)], dtype=torch.bool)

    @torch.no_grad()
    def soft_weights(self) -> torch.Tensor:
        """§2.2.281 §11 B1-B4：由 prior-step 慢/快风险 EMA 计算 detached 软权重。

        返回顺序 [empty, m, o, j]。仅 soft_weight=1 使用历史状态；不读取当前
        loss/梯度，不含 batch 统计，B=1 同样良定义。未开启时固定返回全 1。
        """
        if not self.soft_weight:
            return torch.ones(4, dtype=torch.float32,
                              device=self.risk_ema.device)
        m = self.risk_ema.detach().float()
        f = self.risk_fast_ema.detach().float()
        # 干净风险非负且 soft_eps>0，故 m+f+eps>0（Lean B1 边界条件）。
        ratio = (m - f) / (m + f + float(self.soft_eps))
        w = ((float(self.w_min) + float(self.w_max)) * 0.5
             + (float(self.w_max) - float(self.w_min)) * 0.5 * ratio)
        return w.detach()

    @torch.no_grad()
    def update_donor_bank(self, g_image_centered: torch.Tensor,
                          g_text_centered: torch.Tensor,
                          valid_mask: torch.Tensor) -> None:
        """把当前有效样本的教师特征按 prior-only 语义写入 donor 环形缓冲。"""
        rows = valid_mask.nonzero(as_tuple=False).flatten().tolist()
        if not rows:
            return
        cursor = int(self.donor_cursor.item())
        count = int(self.donor_count.item())
        cap = self.donor_capacity
        dev = self.donor_image.device
        for r in rows:
            self.donor_image[cursor].copy_(
                g_image_centered[r].detach().float().to(device=dev))
            self.donor_text[cursor].copy_(
                g_text_centered[r].detach().float().to(device=dev))
            cursor = (cursor + 1) % cap
            count = min(count + 1, cap)
        self.donor_cursor.fill_(cursor)
        self.donor_count.fill_(count)


def cdnrd_loss_from_head(head: CDNRDHead | None,
                         z_image: torch.Tensor, z_text: torch.Tensor,
                         g_image_centered: torch.Tensor,
                         g_text_centered: torch.Tensor,
                         valid: torch.Tensor | None = None,
                         training: bool = False,
                         seed: int = 20261222,
                         micro_index: int | None = None,
                         grad_accum: int | None = None):
    """CD-NRD 条件 dropout 单条件共享预测器损失。返回 (loss_scalar, info_dict)。

    条件协议（§2.2.281）：
    - image 目标：self 条件 = z_image（在线 masked 上下文，可回传 encoder），
      cross 条件 = g_text_centered（另一模态完整教师特征，stop-grad）。
    - text 目标：self 条件 = z_text，cross 条件 = g_image_centered。
    - 目标 Y_image=g_image_centered、Y_text=g_text_centered（均已 TGC 中心化）。
    所有权重/偏置初始化与更新只影响共享预测器与 self 条件 encoder 路径；
    跨模态条件与目标均 stop-grad；风险 EMA 仅作测量不参与 loss 权重。
    """
    if head is None:
        return z_image.sum() * 0.0 + z_text.sum() * 0.0, {
            "active": False, "valid_rows": 0}
    if z_image.ndim != 2 or z_text.ndim != 2:
        raise ValueError("CD-NRD 输入 z_image/z_text 必须为 [B,d]")
    if z_image.shape != z_text.shape:
        raise ValueError("CD-NRD z_image/z_text 形状必须一致")
    B, d = int(z_image.size(0)), int(z_image.size(1))
    if d != head.dim:
        raise ValueError(f"CD-NRD 输入维度 {d} 与 head.dim={head.dim} 不一致")
    dev = z_image.device
    if valid is None:
        valid_mask = torch.ones(B, dtype=torch.bool, device=dev)
    else:
        valid_mask = valid.to(device=dev, dtype=torch.bool).reshape(-1)
        if valid_mask.numel() != B:
            raise ValueError("CD-NRD valid 行数必须与 batch 一致")
    if not bool(valid_mask.any()):
        return z_image.sum() * 0.0 + z_text.sum() * 0.0, {
            "active": False, "valid_rows": 0}
    if (g_image_centered.shape != (B, d)
            or g_text_centered.shape != (B, d)):
        raise ValueError("CD-NRD 教师目标形状必须与 z 一致")
    # 目标与跨模态条件全部 stop-grad；只有共享预测器与 self 条件可回传。
    target_i = g_image_centered.detach().float()
    target_t = g_text_centered.detach().float()
    cross_i = target_t  # image 目标的跨模态条件是 text 教师
    cross_t = target_i  # text 目标的跨模态条件是 image 教师

    cond_idx, use_m, use_o, swap_req = head._sample_conditions(
        B, dev, int(seed))
    donor_image, donor_text, fallback_mask = head._donor_features(
        valid_mask, int(seed), B, dev, target_i, target_t, swap_req)
    swap_fallback = int(fallback_mask.sum().item())
    effective_o = use_o & ~fallback_mask
    if donor_image is not None and donor_text is not None:
        req = swap_req & ~fallback_mask
        if bool(req.any()):
            # image 目标使用 donor_text；text 目标使用 donor_image。
            cross_i = torch.where(req.unsqueeze(-1), donor_text, cross_i)
            cross_t = torch.where(req.unsqueeze(-1), donor_image, cross_t)
    swap_applied = int((swap_req & ~fallback_mask).sum().item())
    swap_requested = int(swap_req.sum().item())

    b = head.bias.float().unsqueeze(0)
    si = F.linear(z_image.float(), head.self_proj.weight.float())
    st = F.linear(z_text.float(), head.self_proj.weight.float())
    ci = F.linear(cross_i.float(), head.cross_proj.weight.float())
    ct = F.linear(cross_t.float(), head.cross_proj.weight.float())
    mask_m = use_m.float().unsqueeze(-1)
    mask_o = effective_o.float().unsqueeze(-1)
    pred_i = b + mask_m * si + mask_o * ci
    pred_t = b + mask_m * st + mask_o * ct
    err_i = (pred_i - target_i).pow(2).mean(dim=-1)
    err_t = (pred_t - target_t).pow(2).mean(dim=-1)
    loss_i_unw = err_i[valid_mask].mean()
    loss_t_unw = err_t[valid_mask].mean()
    # swap 回退丢弃 o 时，实际生效条件为 cond_idx-2（o->empty, j->m）。
    cond_eff = torch.where(use_o & ~effective_o, cond_idx - 2, cond_idx)
    soft_w_vec = None
    if head.soft_weight:
        # B1-B4：优先用 step 前历史状态计算 detached 软权重，再计量/更新 EMA。
        soft_w_vec = head.soft_weights().to(device=dev, dtype=torch.float32)
        w_rows = soft_w_vec[cond_eff]
        loss_i = (err_i * w_rows)[valid_mask].mean()
        loss_t = (err_t * w_rows)[valid_mask].mean()
    else:
        loss_i = loss_i_unw
        loss_t = loss_t_unw
    loss = 0.5 * (loss_i + loss_t)

    # 测量通道：干净四条件风险 EMA；soft_weight=1 时按 optimizer step 聚合更新，
    # 同一步内只在最后微批更新一次 slow/fast EMA。
    risk_count_before = int(head.risk_count.item())
    ema_before = head.risk_ema.detach().float().tolist()
    fast_before = (head.risk_fast_ema.detach().float().tolist()
                   if head.soft_weight else None)
    risks_cur = head.measure_clean_risks(
        z_image.detach(), z_text.detach(), target_t, target_i,
        target_i, target_t, valid_mask, bool(training),
        micro_index=micro_index, grad_accum=grad_accum)
    if training:
        head.update_donor_bank(target_i, target_t, valid_mask)
    risk_vec = risks_cur.detach().float().tolist()
    if head.soft_weight:
        ema_vec = ema_before
        risk_count_log = risk_count_before + (1 if training else 0)
    else:
        ema_vec = head.risk_ema.detach().float().tolist()
        risk_count_log = int(head.risk_count.item())
    r0, r1, r2, r3 = ema_vec
    info = {
        "active": True,
        "valid_rows": int(valid_mask.sum().item()),
        "image_loss": float(loss_i_unw.detach()),
        "text_loss": float(loss_t_unw.detach()),
        "risk_empty_cur": float(risk_vec[0]),
        "risk_m_cur": float(risk_vec[1]),
        "risk_o_cur": float(risk_vec[2]),
        "risk_j_cur": float(risk_vec[3]),
        "risk_empty_ema": float(r0),
        "risk_m_ema": float(r1),
        "risk_o_ema": float(r2),
        "risk_j_ema": float(r3),
        "g_m_ema": float(r0 - r1),
        "g_o_ema": float(r0 - r2),
        "g_m_given_o_ema": float(r2 - r3),
        "g_o_given_m_ema": float(r1 - r3),
        "iota_ema": float(r1 + r2 - r0 - r3),
        "swap_requested": swap_requested,
        "swap_applied": swap_applied,
        "swap_fallback": swap_fallback,
        "swap_frac": (float(swap_applied) / float(B)) if B > 0 else 0.0,
        "donor_count": int(head.donor_count.item()),
        "risk_count": risk_count_log,
        "cond_counts": torch.bincount(
            cond_idx[valid_mask].to("cpu"), minlength=4).tolist(),
        "cond_eff_counts": torch.bincount(
            cond_eff[valid_mask].to("cpu"), minlength=4).tolist(),
    }
    if head.soft_weight:
        fast_vec = fast_before
        wv = soft_w_vec.detach().float().tolist()
        info.update({
            "soft_weight_enabled": True,
            "weighted_image_loss": float(loss_i.detach()),
            "weighted_text_loss": float(loss_t.detach()),
            "soft_weight_empty": float(wv[0]),
            "soft_weight_m": float(wv[1]),
            "soft_weight_o": float(wv[2]),
            "soft_weight_j": float(wv[3]),
            "soft_weight_min": float(min(wv)),
            "soft_weight_max": float(max(wv)),
            "risk_fast_empty_ema": float(fast_vec[0]),
            "risk_fast_m_ema": float(fast_vec[1]),
            "risk_fast_o_ema": float(fast_vec[2]),
            "risk_fast_j_ema": float(fast_vec[3]),
        })
    return loss, info


def rta_sp_cdnrd_loss_from_head(head: CDNRDHead | None,
                                z_image: torch.Tensor, z_text: torch.Tensor,
                                g_image_centered: torch.Tensor,
                                g_text_centered: torch.Tensor,
                                valid: torch.Tensor | None = None,
                                training: bool = False,
                                seed: int = 20261222,
                                step: int | None = None,
                                micro_index: int | None = None,
                                grad_accum: int | None = None):
    """§2.2.286 RTA-SP-CDNRD 变体 A 辅助项（返回未乘 λ 的 loss 与 info）。

    调度：q = step*grad_accum + micro_index，cycle q mod 4 = (m,o,j,∅)；
    B=1 严格定义（B>1 不在 §2.2.286 推导范围，直接报错）。
    变体 A：tilde z = sg(z)，故预测器辅助项对 encoder 参数零梯度，只训练
    θ_h=(b,W_self,W_cross)；主锚点 L_RTA 仍由 losses.py 的 raw_teacher_mean
    以系数 1 加入。跨模态 donor/swap 与四条件干净风险语义沿用 §2.2.281；
    干净风险按 optimizer step 聚合测量（见 measure_clean_risks），仅诊断。
    w_S≡1；不声称本阶段支持 soft weight 或 B>1 混合调度。
    """
    if head is None:
        return z_image.sum() * 0.0 + z_text.sum() * 0.0, {
            "active": False, "valid_rows": 0, "rta_sp_enabled": True}
    if not getattr(head, "rta_sp", False):
        raise ValueError("rta_sp_cdnrd_loss_from_head 需要 cfg.raw_teacher_cdnrd_rta_sp=1")
    if z_image.ndim != 2 or z_text.ndim != 2:
        raise ValueError("RTA-SP-CDNRD 输入 z_image/z_text 必须为 [B,d]")
    if z_image.shape != z_text.shape:
        raise ValueError("RTA-SP-CDNRD z_image/z_text 形状必须一致")
    B, d = int(z_image.size(0)), int(z_image.size(1))
    if B != 1:
        raise ValueError(
            f"RTA-SP-CDNRD §2.2.286 当前阶段仅定义 B=1，实际 B={B}")
    if d != head.dim:
        raise ValueError(
            f"RTA-SP-CDNRD 输入维度 {d} 与 head.dim={head.dim} 不一致")
    if step is None:
        raise ValueError("RTA-SP-CDNRD 需要 1-based optimizer step")
    dev = z_image.device
    if valid is None:
        valid_mask = torch.ones(B, dtype=torch.bool, device=dev)
    else:
        valid_mask = valid.to(device=dev, dtype=torch.bool).reshape(-1)
        if valid_mask.numel() != B:
            raise ValueError("RTA-SP-CDNRD valid 行数必须与 batch 一致")
    if not bool(valid_mask.any()):
        return z_image.sum() * 0.0 + z_text.sum() * 0.0, {
            "active": False, "valid_rows": 0, "rta_sp_enabled": True}
    if (g_image_centered.shape != (B, d)
            or g_text_centered.shape != (B, d)):
        raise ValueError("RTA-SP-CDNRD 教师目标形状必须与 z 一致")

    target_i = g_image_centered.detach().float()
    target_t = g_text_centered.detach().float()
    cross_i = target_t
    cross_t = target_i

    cond_scalar, q = head.rta_sp_condition(
        int(step), micro_index, grad_accum)
    cond_idx = torch.tensor([cond_scalar], dtype=torch.long, device=dev)
    use_m = (cond_idx == 1) | (cond_idx == 3)
    use_o = (cond_idx == 2) | (cond_idx == 3)
    swap_req = head._rta_sp_swap_request(
        bool(use_o.item()), int(seed)).to(device=dev)
    donor_image, donor_text, fallback_mask = head._donor_features(
        valid_mask, int(seed), B, dev, target_i, target_t, swap_req)
    swap_fallback = int(fallback_mask.sum().item())
    effective_o = use_o & ~fallback_mask
    if donor_image is not None and donor_text is not None:
        req = swap_req & ~fallback_mask
        if bool(req.any()):
            cross_i = torch.where(req.unsqueeze(-1), donor_text, cross_i)
            cross_t = torch.where(req.unsqueeze(-1), donor_image, cross_t)
    swap_applied = int((swap_req & ~fallback_mask).sum().item())
    swap_requested = int(swap_req.sum().item())

    # 变体 A：tilde z = sg(z)，只让预测器参数接收辅助项梯度。
    z_i_sg = z_image.detach().float()
    z_t_sg = z_text.detach().float()
    b = head.bias.float().unsqueeze(0)
    si = F.linear(z_i_sg, head.self_proj.weight.float())
    st = F.linear(z_t_sg, head.self_proj.weight.float())
    ci = F.linear(cross_i.float(), head.cross_proj.weight.float())
    ct = F.linear(cross_t.float(), head.cross_proj.weight.float())
    mask_m = use_m.float().unsqueeze(-1)
    mask_o = effective_o.float().unsqueeze(-1)
    pred_i = b + mask_m * si + mask_o * ci
    pred_t = b + mask_m * st + mask_o * ct
    err_i = (pred_i - target_i).pow(2).mean(dim=-1)
    err_t = (pred_t - target_t).pow(2).mean(dim=-1)
    loss_i_unw = err_i[valid_mask].mean()
    loss_t_unw = err_t[valid_mask].mean()
    loss = 0.5 * (loss_i_unw + loss_t_unw)

    cond_eff = torch.where(use_o & ~effective_o, cond_idx - 2, cond_idx)
    risk_count_before = int(head.risk_count.item())
    # step 聚合模式下步内所有 microbatch 记录 prior-step EMA 快照，便于日志按
    # micro 平均后仍严格等于上一步 EMA（EMA 仅最后微批更新一次）。
    ema_vec = head.risk_ema.detach().float().tolist()
    risks_cur = head.measure_clean_risks(
        z_image.detach(), z_text.detach(), target_t, target_i,
        target_i, target_t, valid_mask, bool(training),
        micro_index=micro_index, grad_accum=grad_accum)
    if training:
        head.update_donor_bank(target_i, target_t, valid_mask)
    risk_vec = risks_cur.detach().float().tolist()
    r0, r1, r2, r3 = ema_vec
    info = {
        "active": True,
        "valid_rows": int(valid_mask.sum().item()),
        "image_loss": float(loss_i_unw.detach()),
        "text_loss": float(loss_t_unw.detach()),
        "rta_sp_enabled": True,
        "rta_sp_lambda": float(head.rta_sp_lambda),
        "rta_sp_aux_unweighted": float(loss.detach()),
        "rta_sp_schedule_cond_idx": int(cond_idx.item()),
        "rta_sp_schedule_cond_label": (
            "empty", "m", "o", "j")[int(cond_idx.item())],
        "rta_sp_schedule_q": int(q),
        "rta_sp_schedule_cycle_pos": int(q % 4),
        "risk_empty_cur": float(risk_vec[0]),
        "risk_m_cur": float(risk_vec[1]),
        "risk_o_cur": float(risk_vec[2]),
        "risk_j_cur": float(risk_vec[3]),
        "risk_empty_ema": float(r0),
        "risk_m_ema": float(r1),
        "risk_o_ema": float(r2),
        "risk_j_ema": float(r3),
        "g_m_ema": float(r0 - r1),
        "g_o_ema": float(r0 - r2),
        "g_m_given_o_ema": float(r2 - r3),
        "g_o_given_m_ema": float(r1 - r3),
        "iota_ema": float(r1 + r2 - r0 - r3),
        "swap_requested": swap_requested,
        "swap_applied": swap_applied,
        "swap_fallback": swap_fallback,
        "swap_frac": (float(swap_applied) / float(B)) if B > 0 else 0.0,
        "donor_count": int(head.donor_count.item()),
        "risk_count": risk_count_before + (1 if training else 0),
        "cond_counts": torch.bincount(
            cond_idx[valid_mask].to("cpu"), minlength=4).tolist(),
        "cond_eff_counts": torch.bincount(
            cond_eff[valid_mask].to("cpu"), minlength=4).tolist(),
    }
    return loss, info
