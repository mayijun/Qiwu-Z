r"""逐词角向宽度上限记忆（DEV §2.2.113，默认关闭）。

**要解决的问题（实测）。** C366 在 p0h 冻结 pooled Z 上测到两件不同的事：
逐词协方差作为**读出**无效（闭合集 17 词 gauss_full .201 vs ridge .192）；
但宽度本身是稳定、语义有别的量（颜色 κ≈38 vs 物体 κ≈66，
词级 CI [−39.2,−4.9]）。同时形状问题的两条旧路线已被实测排除：
C362/§2.2.107 的谱变化是尾部先塌且主因是**权重份额**（C359：w=.1→.03 后
PR/d .825×、centered 4.77×），§2.2.111/C364 的**全局池化谱带**把读出从
5.61× 打到 2.56×。剩下唯一未测过的形状干预是**逐词标量宽度上限**：
它不进读出、不做 d×d 线性映射，只在损失侧约束每个概念的角向集中度。

**机制。** 记固定原点 \(o\)（与读出同一中心化坐标）、\(c_i=z_i-o\)、
\(m_c=\frac1{n_c}\sum_i c_i\)，
\[
\bar R_c=\frac1{n_c}\sum_i\cos(c_i,m_c),\qquad
\kappa_c=\frac{r-1}{1-\bar R_c}\quad(r=\text{测量子空间维数}).
\tag{113.1}
\]
自锚 \(\kappa_c^0\) 取冻结参考（p0h 流特征），detach。按 T7，
\[
\kappa_c\le(1+\epsilon)\kappa_c^0
\iff
\bar R_c\le \bar R_c^{\rm cap}:=1-\frac{1-\bar R_c^0}{1+\epsilon}.
\tag{113.4}
\]
两者对任意固定 \(r\) 等价（\(r\) 在比值 \(\kappa_c/\kappa_c^0\) 中消去），所以本模块
直接约束 \(\bar R\)，零集与 (113.5) 完全相同，但避开了 \(\kappa\) 在
\(\bar R_c\to1\) 处的除法数值爆炸（hinge 的梯度被
\(\bar R_c^{\rm cap}\) 天然界定在 \([0,1]\)）：
\[
L_{\rm shape}=\lambda_w\cdot
\frac1{|\mathcal B|}\sum_{c\in\mathcal B}
\big[\bar R_c-\bar R_c^{\rm cap}\big]_+^2 .
\tag{113.5′}
\]
注意 \(L_{\rm shape}\) 惩罚的是**压窄**（\(\bar R\) 变大），不是变宽：宽度证书
只禁止把词区域压得比自锚更窄。

**B=1 可估。** 单个 microbatch 中每个词往往只有 1 个样本，
\(\bar R_c\) 无法从 batch 统计估计，因此用逐类 EMA 记忆（复用 §2.2.109
`ClassGramMemory` 的口径）：

- 写入（`no_grad`）：\(n_c\) 是本 microbatch 中词 \(c\) 的行数，
  \(\eta_c=\max(\eta,1/(N_c+1))\)（\(N_c\) 是累计计数），
  \(M_c\leftarrow(1-\eta_c)M_c+\eta_c\bar z_c\)，
  \(\bar R_c\leftarrow(1-\eta_c)\bar R_c+\eta_c\cos(z_i,M_c)\)；
- 读取（保梯度）：只有本 microbatch 出现的词保留梯度，
  \(M_c\)、历史 \(\bar R_c\) 一律 detach，梯度只经当前样本的余弦回传。

**不做的事。** 不碰读出 / 锚 / 正交桥 / 线性头（C366 的阴性不适用）；
不做 \(d\times d\) 全局映射（C364 已否决）；不约束总方差 / 预条件（C347、
§2.2.107 D4）；不用文本侧宽度（C340：文本路径词信息 −54%）。默认
`shape_width_weight=0` 时模块完全不创建，前向逐位不变。
"""

from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F


class ShapeWidthMemory(nn.Module):
    """逐词 $\bar R$ 的 EMA 记忆 + 宽度上限损失。

    约定：`pooled` 是 `[B,d]` 的 masked pooled 图像 Z，且**已按读出的同一原点
    居中**（`shared_concept_center` 生效时由调用方减去 `bridge.mu_x`）。原点必须
    在每个阶段内固定：T1 只保证"原点随数据一起搬运"时的不变性，换原点等于
    换度量，记忆必须 reset。
    """

    def __init__(self, n_classes: int, dim: int, *, eps_rel: float = 0.1,
                 eta: float = 0.05, min_count: int = 10,
                 delta: float = 1e-3, rbar0: torch.Tensor | None = None):
        super().__init__()
        if int(n_classes) < 2:
            raise ValueError("shape_width 需要至少 2 个类")
        if int(dim) <= 0:
            raise ValueError("shape_width dim 必须为正")
        if not math.isfinite(float(eps_rel)) or float(eps_rel) <= 0.0:
            raise ValueError("shape_width_eps 必须是有限正数")
        if not 0.0 < float(eta) <= 1.0:
            raise ValueError("shape_width_eta 必须在 (0,1]")
        if int(min_count) < 1:
            raise ValueError("shape_width_min_count 必须 >=1")
        if not 0.0 < float(delta) < 1.0:
            raise ValueError("shape_width_delta 必须在 (0,1)")
        self.n_classes = int(n_classes)
        self.dim = int(dim)
        self.eps_rel = float(eps_rel)
        self.eta = float(eta)
        self.min_count = int(min_count)
        self.delta = float(delta)
        self.register_buffer("memory", torch.zeros(self.n_classes, self.dim),
                             persistent=True)
        self.register_buffer("counts", torch.zeros(self.n_classes, dtype=torch.long),
                             persistent=True)
        # §2.2.113：逐词 R̄ 的 EMA（只作读出与诊断；损失读的是"历史 detach +
        # 当前 microbatch 保梯度"的合成值，见 loss()）。
        self.register_buffer("rbar", torch.zeros(self.n_classes),
                             persistent=True)
        # 冻结自锚 R̄⁰ 与有效掩码；未给锚的词不参与惩罚（记录覆盖率）。
        if rbar0 is None:
            _r0 = torch.full((self.n_classes,), float("nan"))
        else:
            _r0 = torch.as_tensor(rbar0, dtype=torch.float32).reshape(-1)
            if _r0.numel() != self.n_classes:
                raise ValueError("shape_width rbar0 长度必须等于类数")
        _valid = torch.isfinite(_r0)
        if bool(_valid.any()):
            if not bool(((_r0[_valid] >= -1.0) & (_r0[_valid] < 1.0)).all()):
                raise ValueError("shape_width rbar0 必须落在 [-1,1)")
        self.register_buffer(
            "rbar0", torch.where(_valid, _r0, torch.zeros(())), persistent=True)
        self.register_buffer("rbar0_valid", _valid, persistent=True)
        # R̄⁰ → R̄^cap：T7 的等价阈值（κ 上界 ⇔ R̄ 上界）。
        cap = 1.0 - (1.0 - self.rbar0) / (1.0 + self.eps_rel)
        self.register_buffer("rbar_cap", torch.where(_valid, cap, torch.zeros(())),
                             persistent=True)

    # ---- 记忆写入（无梯度） ----
    @torch.no_grad()
    def observe(self, pooled: torch.Tensor, present: torch.Tensor) -> int:
        """把本 microbatch 的类条件均值与逐词 R̄ 写进 EMA；返回被更新的类数。"""
        z = pooled.detach().to(device=self.memory.device, dtype=torch.float32)
        w = present.detach().to(device=self.memory.device, dtype=torch.float32)
        if z.ndim != 2 or z.size(1) != self.dim:
            raise ValueError("shape_width pooled 必须是 [B,d]")
        if w.shape != (z.size(0), self.n_classes):
            raise ValueError("shape_width present 必须是 [B,C]")
        n_c = w.sum(dim=0)
        touched = n_c > 0
        if not bool(touched.any()):
            return 0
        # 用更新前的记忆算余弦，保证 observe 与 loss 读到同一历史状态。
        um = F.normalize(self.memory.detach(), dim=1, eps=self.delta)
        u = F.normalize(z, dim=1, eps=self.delta)
        cos_bc = u @ um.t()                                   # [B,C]
        # 逐词对行取均值：cos_bc 与 present 逐元素相乘后按行求和。
        cur_rbar = (cos_bc * w).sum(dim=0) / n_c.clamp_min(1.0)
        sum_z = w.t() @ z
        mean_z = sum_z / n_c.clamp_min(1.0).unsqueeze(1)
        eta_c = torch.maximum(
            torch.full_like(n_c, self.eta),
            (self.counts.to(n_c.dtype) + 1.0).reciprocal())
        keep = torch.where(touched, 1.0 - eta_c, torch.ones_like(eta_c))
        add = torch.where(touched, eta_c, torch.zeros_like(eta_c))
        self.memory.mul_(keep.unsqueeze(1))
        self.memory.add_(add.unsqueeze(1) * mean_z)
        self.rbar.mul_(keep).add_(add * cur_rbar.reshape(-1))
        self.counts.add_(n_c.to(self.counts.dtype))
        return int(touched.sum())

    # ---- 读出 + 损失 ----
    def loss(self, pooled: torch.Tensor, present: torch.Tensor
             ) -> tuple[torch.Tensor, dict]:
        """返回 `(loss, info)`；`loss` 对 `pooled` 有梯度（只经当前出现的词）。"""
        if pooled.ndim != 2 or pooled.size(1) != self.dim:
            raise ValueError("shape_width pooled 必须是 [B,d]")
        w = present.to(device=pooled.device, dtype=torch.float32)
        if w.shape != (pooled.size(0), self.n_classes):
            raise ValueError("shape_width present 必须是 [B,C]")
        n_c = w.sum(dim=0)
        counts = self.counts.to(device=pooled.device)
        touched = n_c > 0
        info = {"valid": False, "covered": 0, "touched": int(touched.sum()),
                "coverage": float((counts > 0).float().mean()),
                "mean_rbar": 0.0, "mean_ratio": 0.0, "max_ratio": 0.0,
                "mean_penalty": 0.0, "min_count": self.min_count,
                "eps": self.eps_rel}
        zero = pooled.sum() * 0.0
        # 只在本 microbatch 出现、且累计观测足够、且有自锚的词上生效。
        ready = (touched
                 & self.rbar0_valid.to(device=pooled.device)
                 & ((counts + n_c) >= float(self.min_count)))
        n_ready = int(ready.sum())
        info["covered"] = n_ready
        if n_ready == 0:
            return zero, info

        mem = F.normalize(self.memory.detach(), dim=1, eps=self.delta)  # [C,d]
        u = F.normalize(pooled, dim=1, eps=self.delta)                  # [B,d]
        cos_bc = u @ mem.t()                                            # [B,C]
        cur = (cos_bc * w).sum(dim=0) / n_c.clamp_min(1.0)              # [C]，保梯度
        eta_c = torch.maximum(
            torch.full_like(n_c, self.eta),
            (counts.to(n_c.dtype) + 1.0).reciprocal())
        hist = self.rbar.detach().to(device=pooled.device, dtype=pooled.dtype)
        # 历史 detach、当前 microbatch 保梯度：B=1 下唯一可估且可微的口径。
        rbar_eff = torch.where(touched, (1.0 - eta_c) * hist + eta_c * cur, hist)
        one_minus = (1.0 - rbar_eff).clamp_min(self.delta)
        ratio = (1.0 - self.rbar0.detach().to(
            device=pooled.device, dtype=pooled.dtype)) / one_minus
        cap_ratio = 1.0 + self.eps_rel
        pen = torch.relu(ratio - cap_ratio).square()
        loss = pen[ready].mean()
        with torch.no_grad():
            info.update(
                valid=True,
                mean_rbar=float(rbar_eff[ready].detach().mean()),
                mean_ratio=float(ratio[ready].detach().mean()),
                max_ratio=float(ratio[ready].detach().max()),
                mean_penalty=float(pen[ready].detach().mean()))
        return loss, info
