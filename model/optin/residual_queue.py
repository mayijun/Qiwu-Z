r"""DEV §2.2.84 / §2.2.85：per-class EMA 残差记忆（FIFO 队列）+ 两种 opt-in 目标。

共享记忆 ``ClassResidualQueue``：

- ``class_mean``：每个 gold 词类的 EMA 均值 \(\mu_y\)（detach 更新），
  \(z=\mu_y+r\) 给出实例残差；
- 队列存**原始 pooled z + 类别 id**（不是入队时的残差）；用时以**当前**
  \(\mu_y\) 重算残差。C323 的混帧缺陷（队列存旧 \(\mu\) 下的残差）由此修复；
- 统计与损失都逐样本，无 batch 统计，B=1 有定义；EMA/队列在 ``no_grad``
  下更新，不向主干回传梯度。

两个目标（各自默认关闭）：

1. ``ResidualQueueInfoNCE``（§2.2.84，C323 阴性）：对称 InfoNCE + 队列
   均匀性核。C323 实测类内方差被压 3×，且负例 86–96% 是异类；保留作对照，
   不推荐默认启用。
2. ``ResidualQueueVICReg``（§2.2.85，C324）：\(1-\cos(r_I,\mathrm{sg}(r_T))\)
   + 图像残差队列的每维方差铰链（下限 \(\gamma\)）+ 协方差去相关。没有负例，
   因此没有"异类分类"捷径；方差铰链直接对抗类内方差收缩。

边界：方差铰链在 std=0 处因 eps 平滑而梯度为零（非塌缩区的恢复力，不是
逃逸证明）；对齐项无排斥；队列 z 仍随编码器漂移；不证收敛、梯度方差、
instance identity 或检索收益。
"""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


class ClassResidualQueue(nn.Module):
    r"""per-class EMA 类均值 + 双模态 FIFO pooled-z 队列（共享记忆）。

    ``loss`` 用当前（更新前）类均值算残差并读队列；``commit`` 在 optimizer
    step 之后提交本 step 的行：先入队原始 pooled z，再按类更新 EMA，因此
    队列始终保存"当时的表示"，而残差始终按最新 \(\mu_y\) 计算。
    """

    def __init__(self, dim, num_classes, *, capacity=256, beta=0.05,
                 eps=1e-6, lexicon_ids=()):
        super().__init__()
        dim = int(dim)
        num_classes = int(num_classes)
        capacity = int(capacity)
        if dim < 1:
            raise ValueError("residual queue dim 必须 >=1")
        if num_classes < 2:
            raise ValueError("residual queue num_classes 必须 >=2")
        if capacity < 2:
            raise ValueError("residual queue capacity 必须 >=2")
        if not 0.0 < float(beta) <= 1.0:
            raise ValueError("residual queue beta 必须在 (0,1]")
        if float(eps) <= 0.0:
            raise ValueError("residual queue eps 必须 >0")
        self.dim = dim
        self.num_classes = num_classes
        self.capacity = capacity
        self.beta = float(beta)
        self.eps = float(eps)
        self.register_buffer(
            "class_mean", torch.zeros(num_classes, dim), persistent=True)
        self.register_buffer(
            "class_rows", torch.zeros(num_classes, dtype=torch.long),
            persistent=True)
        self.register_buffer(
            "queue_image", torch.zeros(capacity, dim), persistent=True)
        self.register_buffer(
            "queue_text", torch.zeros(capacity, dim), persistent=True)
        self.register_buffer(
            "queue_class", torch.zeros(capacity, dtype=torch.long),
            persistent=True)
        self.register_buffer(
            "ptr", torch.zeros((), dtype=torch.long), persistent=True)
        self.register_buffer(
            "size", torch.zeros((), dtype=torch.long), persistent=True)
        ids = tuple(int(x) for x in lexicon_ids)
        if ids and len(ids) != num_classes:
            raise ValueError("residual queue lexicon_ids 长度必须等于 num_classes")
        self.register_buffer(
            "lexicon_ids", torch.tensor(ids, dtype=torch.long),
            persistent=True)

    @torch.no_grad()
    def reset(self):
        self.class_mean.zero_()
        self.class_rows.zero_()
        self.queue_image.zero_()
        self.queue_text.zero_()
        self.queue_class.zero_()
        self.ptr.zero_()
        self.size.zero_()

    def snapshot(self):
        """按入队顺序返回 ``(z_image, z_text, class_id)``，空队列返回空行。"""
        n = int(self.size.item())
        if n <= 0:
            return (self.queue_image.new_zeros((0, self.dim)),
                    self.queue_text.new_zeros((0, self.dim)),
                    self.queue_class.new_zeros((0,)))
        if n < self.capacity:
            return (self.queue_image[:n].clone(), self.queue_text[:n].clone(),
                    self.queue_class[:n].clone())
        p = int(self.ptr.item())
        return (torch.cat([self.queue_image[p:], self.queue_image[:p]], dim=0),
                torch.cat([self.queue_text[p:], self.queue_text[:p]], dim=0),
                torch.cat([self.queue_class[p:], self.queue_class[:p]], dim=0))

    def residuals(self, z_image, z_text, labels):
        r"""按**当前**类均值计算图文残差（\(\mu_y\) detach）。"""
        mean = self.class_mean.index_select(0, labels)
        return z_image - mean, z_text - mean

    def _active_inputs(self, z_image, z_text, labels, active):
        if z_image.shape != z_text.shape or z_image.ndim != 2:
            raise ValueError("residual queue 需要同形状 [B,d] 的图文 pooled Z")
        if z_image.size(-1) != self.dim:
            raise ValueError("residual queue pooled Z 维度与模块 dim 不一致")
        if labels.shape != z_image.shape[:1] or active.shape != labels.shape:
            raise ValueError("residual queue labels/active 形状必须为 [B]")
        device = z_image.device
        active = active.to(device=device, dtype=torch.bool)
        labels = labels.to(device=device, dtype=torch.long)
        z_image = z_image.float()
        z_text = z_text.float()
        # 只从图像侧保留图连接：文本侧在 VICReg 对齐里是 stop-grad 靶，
        # 不应因"空队列零项"获得一条零梯度路径。
        zero = z_image.sum() * 0.0
        return z_image, z_text, labels, active, zero

    def _queue_residuals(self):
        q_i, q_t, q_y = self.snapshot()
        if q_i.numel() == 0:
            return q_i, q_t, q_y
        qi, qt = self.residuals(q_i.float(), q_t.float(), q_y)
        return qi, qt, q_y

    @torch.no_grad()
    def commit(self, z_image, z_text, labels):
        """提交一个 optimizer step 的配对行：先入队 pooled z，再更新 EMA。

        EMA 用本 step 该类所有配对行的均值 `0.5*(mean z_I + mean z_T)` 做一次
        更新，速率不随 ``grad_accum`` 放大（Lean `ema_pair_midpoint`：等价于
        两模态各自按同一 beta 更新后取平均）。
        """
        if z_image.numel() == 0:
            return
        device = self.class_mean.device
        z_image = z_image.detach().to(device=device, dtype=torch.float32)
        z_text = z_text.detach().to(device=device, dtype=torch.float32)
        labels = labels.detach().to(device=device, dtype=torch.long)
        self._enqueue(z_image, z_text, labels)
        sums = torch.zeros_like(self.class_mean).index_add_(
            0, labels, 0.5 * (z_image + z_text))
        counts = torch.zeros(
            self.num_classes, device=device, dtype=torch.float32).index_add_(
                0, labels, torch.ones_like(labels, dtype=torch.float32))
        observed = counts > 0
        self.class_mean[observed] = (
            (1.0 - self.beta) * self.class_mean[observed]
            + self.beta * (sums[observed] / counts[observed].unsqueeze(-1)))
        self.class_rows.index_add_(
            0, labels, torch.ones_like(labels, dtype=torch.long))

    @torch.no_grad()
    def _enqueue(self, z_image, z_text, labels):
        n = int(z_image.size(0))
        if n <= 0:
            return
        if n >= self.capacity:
            self.queue_image.copy_(z_image[-self.capacity:])
            self.queue_text.copy_(z_text[-self.capacity:])
            self.queue_class.copy_(labels[-self.capacity:])
            self.size.fill_(self.capacity)
            self.ptr.zero_()
            return
        idx = (self.ptr + torch.arange(n, device=self.ptr.device)) % self.capacity
        self.queue_image[idx] = z_image
        self.queue_text[idx] = z_text
        self.queue_class[idx] = labels
        self.ptr.copy_((self.ptr + n) % self.capacity)
        self.size.fill_(min(int(self.size.item()) + n, self.capacity))

    def _base_info(self, labels, z_image, z_text):
        r_i, r_t = self.residuals(z_image, z_text, labels)
        return {
            "queue_size": int(self.size.item()),
            "class_rows_mean": float(self.class_rows.float().mean()),
            "class_mean_norm": float(
                self.class_mean.index_select(0, labels).detach()
                .norm(dim=-1).mean()),
            "residual_energy_ratio": float(
                ((r_i.detach().pow(2).sum(-1) + r_t.detach().pow(2).sum(-1))
                 / (z_image.detach().pow(2).sum(-1)
                    + z_text.detach().pow(2).sum(-1)).clamp_min(self.eps))
                .mean()),
        }

    def _recent_pair_cos(self, diagnostics):
        """最近 64 条队列图像残差的两两平均余弦（C323 曾误取最老行）。"""
        if not diagnostics:
            return None
        qi, _, _ = self._queue_residuals()
        if qi.size(0) < 2:
            return None
        recent = qi[-min(qi.size(0), 64):]
        qs = F.normalize(recent.float(), dim=-1, eps=self.eps)
        pair = qs @ qs.t()
        k = qs.size(0)
        return float((pair.sum() - pair.diagonal().sum()) / max(k * (k - 1), 1))


class ResidualQueueInfoNCE(ClassResidualQueue):
    """对称残差 InfoNCE + 队列均匀性核（§2.2.84，C323 阴性对照）。"""

    def __init__(self, dim, num_classes, *, capacity=256, beta=0.05, tau=0.07,
                 uniformity_weight=0.1, eps=1e-6, lexicon_ids=()):
        super().__init__(dim, num_classes, capacity=capacity, beta=beta, eps=eps,
                         lexicon_ids=lexicon_ids)
        if float(tau) <= 0.0:
            raise ValueError("residual_queue tau 必须 >0")
        if float(uniformity_weight) < 0.0:
            raise ValueError("residual_queue uniformity_weight 必须 >=0")
        self.tau = float(tau)
        self.uniformity_weight = float(uniformity_weight)

    def loss(self, z_image, z_text, labels, active, *, diagnostics=False):
        """在活动行上返回 ``(loss, info)``，``loss = nce + w_unif * unif``。"""
        z_image, z_text, labels, active, zero = self._active_inputs(
            z_image, z_text, labels, active)
        info = {
            "active_rows": int(active.sum().item()),
            "queue_size": int(self.size.item()),
            "valid": False,
        }
        if not bool(active.any()):
            return zero, info
        zi = z_image[active]
        zt = z_text[active]
        y = labels[active]
        r_i, r_t = self.residuals(zi, zt, y)
        info.update(self._base_info(y, zi, zt))
        info["valid"] = True
        ri = F.normalize(r_i, dim=-1, eps=self.eps)
        rt = F.normalize(r_t, dim=-1, eps=self.eps)
        cos_pos = (ri * rt).sum(dim=-1)
        info["pos_cos"] = float(cos_pos.detach().mean())
        qi, qt, q_y = self._queue_residuals()
        n_neg = int(qt.size(0))
        if n_neg > 0:
            qn_i = F.normalize(qi.float(), dim=-1, eps=self.eps)
            qn_t = F.normalize(qt.float(), dim=-1, eps=self.eps)
            cos_neg_t = ri @ qn_t.t()
            cos_neg_i = rt @ qn_i.t()
            logits_i = torch.cat([cos_pos.unsqueeze(1), cos_neg_t], dim=1) / self.tau
            logits_t = torch.cat([cos_pos.unsqueeze(1), cos_neg_i], dim=1) / self.tau
            loss_i = -F.log_softmax(logits_i, dim=1)[:, 0]
            loss_t = -F.log_softmax(logits_t, dim=1)[:, 0]
            nce = 0.5 * (loss_i.mean() + loss_t.mean())
            unif = 0.5 * (
                torch.exp(-4.0 * (1.0 - cos_neg_t)).mean()
                + torch.exp(-4.0 * (1.0 - cos_neg_i)).mean())
            same_class = (q_y.to(device=zi.device).unsqueeze(0) == y.unsqueeze(1))
            info.update({
                "nce_image": float(loss_i.detach().mean()),
                "nce_text": float(loss_t.detach().mean()),
                "unif": float(unif.detach()),
                "same_class_neg_frac": float(
                    same_class.to(cos_neg_t.dtype).mean()),
                "neg_cos_mean": float(cos_neg_t.detach().mean()),
            })
            pair_cos = self._recent_pair_cos(diagnostics)
            if pair_cos is not None:
                info["queue_pair_cos"] = pair_cos
        else:
            # 空队列：无负例时 InfoNCE 两方向都退化为 -log 1 = 0。
            nce = zero
            unif = zero
        return nce + self.uniformity_weight * unif, info


class ResidualQueueVICReg(ClassResidualQueue):
    r"""残差 VICReg：对齐 + 类内方差铰链 + 协方差去相关（§2.2.85，C324）。

    \(L=w_a(1-\cos(r_I,\mathrm{sg}(r_T)))+w_v\frac1d\sum_j\max(0,\gamma-\mathrm{std}_j)
    +w_c\frac1{d}\sum_{i\ne j}C_{ij}^2\)，统计量来自图像残差队列（用当前
    \(\mu_y\) 重算）。方差按 `n-1` 归一化；``std`` 用 `sqrt(var+eps)` 平滑。
    """

    def __init__(self, dim, num_classes, *, capacity=256, beta=0.05,
                 align_weight=0.1, var_weight=1.0, var_target=0.21,
                 cov_weight=0.04, eps=1e-6, lexicon_ids=()):
        super().__init__(dim, num_classes, capacity=capacity, beta=beta, eps=eps,
                         lexicon_ids=lexicon_ids)
        for name, value in (("align_weight", align_weight),
                            ("var_weight", var_weight),
                            ("cov_weight", cov_weight)):
            if float(value) < 0.0:
                raise ValueError(f"residual_vicreg {name} 必须 >=0")
        if float(var_target) <= 0.0:
            raise ValueError("residual_vicreg var_target 必须 >0")
        self.align_weight = float(align_weight)
        self.var_weight = float(var_weight)
        self.var_target = float(var_target)
        self.cov_weight = float(cov_weight)

    def loss(self, z_image, z_text, labels, active, *, diagnostics=False):
        """返回 ``(loss, info)``；``info`` 分开报告 align/var/cov。"""
        z_image, z_text, labels, active, zero = self._active_inputs(
            z_image, z_text, labels, active)
        info = {
            "active_rows": int(active.sum().item()),
            "queue_size": int(self.size.item()),
            "valid": False,
        }
        if not bool(active.any()):
            return zero, info
        zi = z_image[active]
        zt = z_text[active]
        y = labels[active]
        r_i, r_t = self.residuals(zi, zt, y)
        info.update(self._base_info(y, zi, zt))
        info["valid"] = True
        cos = (F.normalize(r_i, dim=-1, eps=self.eps)
               * F.normalize(r_t.detach(), dim=-1, eps=self.eps)).sum(-1)
        align = (1.0 - cos).mean()
        info["align"] = float(align.detach())
        info["align_cos"] = float(cos.detach().mean())
        var_loss = zero
        cov_loss = zero
        qi, _, _ = self._queue_residuals()
        if qi.size(0) >= 2:
            q = qi.float()
            centered = q - q.mean(dim=0, keepdim=True)
            n = q.size(0)
            var = centered.pow(2).sum(dim=0) / (n - 1)
            std = torch.sqrt(var + self.eps)
            var_loss = torch.relu(self.var_target - std).mean()
            cov = centered.t() @ centered / (n - 1)
            off = cov.pow(2).sum() - cov.diagonal().pow(2).sum()
            cov_loss = off / self.dim
            info["queue_std_mean"] = float(std.detach().mean())
            info["queue_std_min"] = float(std.detach().min())
            info["queue_var_loss"] = float(var_loss.detach())
            info["queue_cov_loss"] = float(cov_loss.detach())
        pair_cos = self._recent_pair_cos(diagnostics)
        if pair_cos is not None:
            info["queue_pair_cos"] = pair_cos
        total = (self.align_weight * align + self.var_weight * var_loss
                 + self.cov_weight * cov_loss)
        return total, info
