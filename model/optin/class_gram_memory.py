r"""逐类 pooled Z 的 EMA 记忆 + 类均值余弦 Gram 对齐（DEV §2.2.109，默认关闭）。

**要解决的问题（实测）。** 100 步图像侧词 CE 把一阶 centered 零样本读数抬 6.5×，
但图像类均值 Gram 与锚行 Gram 的二阶结构（RSA）几乎不动（训练流 .1212→.1255，
§2.2.108 D4）；且 RSA 在正交群下不变（Lean `OrthogonalBridge` O6/O7）⇒ 桥/中心化
这类接口修复**不可能**推进它。§2.2.19 的窗口 Gram 对齐（TGA）失败于低秩捷径：
`G=4` 的目标 Gram 秩 ≤3。本模块把目标换成**类级** Gram（秩上界 = 类数），
约束数从 6 对增加到 \(C(C-1)/2\)。

**记忆空间改动（仓库允许的模块，需数学证明）。** 每个类维护一份图像 pooled Z 的
EMA（`[C,d]`，166×256 fp32 = 170 KB，`B=1` 逐样本可估，无跨样本 batch 统计）：

- 写入（`no_grad`）：\(\eta_c=\max(\eta,1/(n_c+1))\)，
  \(M_c\leftarrow(1-\eta_c)M_c+\eta_c\bar z_c\)，\(\bar z_c\) 是当前 microbatch
  中 caption 出现词 \(c\) 的图像 pooled 均值；
- 读取（保梯度）：\(\tilde M_c=(1-\eta_c)\mathrm{sg}(M_c)+\eta_c\bar z_c\)
  只对当前出现的类，其余类全 `detach`；这样梯度只经当前样本回传
  （Lean `ema_bias_iterate` 给偏差收缩界）。

**损失。** 两侧都去类均值共模（§2.2.108 D3 实测共模占比 .903→.961）再取余弦
Gram，逐条目平方误差：
\(L_G=C^{-2}\sum_{c,c'}(\hat G^{\mathrm{img}}_{cc'}-\hat G^{\mathrm{txt}}_{cc'})^2\)。

**不做的事**：不碰 reader/decoder/JEPA/Flow；不写 \(\bar M\)/FIFO 队列；不改前向
表示（`obs` 只写本模块 buffer）。默认 `class_gram_weight=0` 时完全不创建、不改前向。
"""

from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F



def gram_spectral_weight(g_txt: torch.Tensor, rho: float) -> torch.Tensor:
    r"""目标 Gram 的逆二阶谱加权矩阵 `M`（§2.2.109 D6）。

    设中心化余弦 Gram \(G^\star=U\Lambda U^\top\)，取相对地板
    \(\epsilon=\rho\,\lambda_{\max}\)，逐方向权重
    \(w_k=1/\max(\lambda_k,\epsilon)^2\)，再对 \(w\) 归一化到均值 1（于是
    \(\rho\to1\) 时 \(M\to I\)，损失逐位退化为 `mean(E²)`）。

    返回 \(M=U\,\mathrm{diag}(w)\,U^\top\)。注意 \(M\) 只由**冻结锚侧**决定，
    与学生的梯度无关（detach），所以它不改变梯度方向，只改变各谱方向的权重。

    为什么需要它（实测，§2.2.109 D6）：在 eval_fixed_1024 的 101 类上，

    - 当前学生 vs 目标的 Frobenius 误差 .0734、RSA .084；
    - 目标的 **top-22 截断** 误差 .0774（更差）但 RSA **.959**（好 11×）。

    ⇒ 平权平方误差与 RSA 可以**反向排序**：低 MSE 的解不必是高 RSA 的解。
    逆谱加权把每个方向的**相对**误差提到同权（\(E=\delta\lambda_k u_ku_k^\top\)
    时加权损失 \(=\delta^2\)，与 k 无关），因此与秩型读数对齐。
    """
    if not 0.0 <= float(rho) <= 1.0:
        raise ValueError("gram_spectral_weight rho 必须在 [0,1]")
    if float(rho) <= 0.0:
        return torch.eye(g_txt.size(0), dtype=g_txt.dtype, device=g_txt.device)
    lam, vec = torch.linalg.eigh(g_txt.detach().double())
    lam = lam.clamp_min(0.0)
    floor = max(float(rho) * float(lam.max()), 1e-12)
    w_k = 1.0 / lam.clamp_min(floor).square()
    w_k = w_k / w_k.mean()
    return ((vec * w_k.unsqueeze(0)) @ vec.t()).to(dtype=g_txt.dtype)

class ClassGramMemory(nn.Module):
    """逐类 EMA 记忆 + 类均值 Gram 对齐损失。

    约定：`pooled` 是 `[B,d]` 的 masked pooled 图像 Z；`present` 是 `[B,C]` bool
    （该行 caption 出现过的词表词）；锚行由调用方传入（`[C,d]`，冻结）。
    """

    def __init__(self, n_classes: int, dim: int, *, eta: float = 0.05,
                 min_count: int = 2, shrink: float = 8.0, eps: float = 1e-6,
                 spectral_balance: float = 0.0):
        super().__init__()
        if int(n_classes) < 4:
            raise ValueError("class_gram 需要至少 4 个类")
        if int(dim) <= 0:
            raise ValueError("class_gram dim 必须为正")
        if not 0.0 < float(eta) <= 1.0:
            raise ValueError("class_gram eta 必须在 (0,1]")
        if int(min_count) < 1:
            raise ValueError("class_gram min_count 必须 >=1")
        if float(shrink) < 0.0 or not math.isfinite(float(shrink)):
            raise ValueError("class_gram shrink 必须为有限非负数")
        if float(eps) <= 0.0:
            raise ValueError("class_gram eps 必须 >0")
        if not 0.0 <= float(spectral_balance) <= 1.0:
            raise ValueError("class_gram spectral_balance 必须在 [0,1]（0=关闭）")
        self.n_classes = int(n_classes)
        self.dim = int(dim)
        self.eta = float(eta)
        self.min_count = int(min_count)
        self.shrink = float(shrink)
        self.eps = float(eps)
        # §2.2.109：0=平权（旧行为，逐位不变）；>0 = 相对地板 ρ（λ̂=ρ·λ_max）的
        # 逆二阶谱加权，把尾部方向拉到与头部同权。
        self.spectral_balance = float(spectral_balance)
        self.register_buffer("memory", torch.zeros(self.n_classes, self.dim),
                             persistent=True)
        self.register_buffer("counts", torch.zeros(self.n_classes, dtype=torch.long),
                             persistent=True)

    # ---- 记忆写入（无梯度） ----
    @torch.no_grad()
    def observe(self, pooled: torch.Tensor, present: torch.Tensor) -> int:
        """把本 microbatch 的类条件均值写进 EMA；返回被更新的类数。"""
        z = pooled.detach().to(device=self.memory.device, dtype=torch.float32)
        w = present.detach().to(device=self.memory.device, dtype=torch.float32)
        if z.ndim != 2 or z.size(1) != self.dim:
            raise ValueError("class_gram pooled 必须是 [B,d]")
        if w.shape != (z.size(0), self.n_classes):
            raise ValueError("class_gram present 必须是 [B,C]")
        n_c = w.sum(dim=0)
        touched = n_c > 0
        if not bool(touched.any()):
            return 0
        sum_z = w.t() @ z
        mean_z = sum_z / n_c.clamp_min(1.0).unsqueeze(1)
        eta_c = torch.maximum(
            torch.full_like(n_c, self.eta),
            (self.counts.to(n_c.dtype) + 1.0).reciprocal())
        # 只有本 microbatch 出现的类才更新；未出现的类保持原值（否则会被逐 step 衰减）。
        keep = torch.where(touched, 1.0 - eta_c, torch.ones_like(eta_c))
        add = torch.where(touched, eta_c, torch.zeros_like(eta_c))
        self.memory.mul_(keep.unsqueeze(1))
        self.memory.add_(add.unsqueeze(1) * mean_z)
        self.counts.add_(n_c.to(self.counts.dtype))
        return int(touched.sum())

    # ---- 读出 + 损失 ----
    def loss(self, pooled: torch.Tensor, present: torch.Tensor,
             anchors: torch.Tensor) -> tuple[torch.Tensor, dict]:
        """返回 `(loss, info)`；`loss` 对 `pooled` 有梯度（只经当前出现的类）。"""
        if pooled.ndim != 2 or pooled.size(1) != self.dim:
            raise ValueError("class_gram pooled 必须是 [B,d]")
        w = present.to(device=pooled.device, dtype=torch.float32)
        if w.shape != (pooled.size(0), self.n_classes):
            raise ValueError("class_gram present 必须是 [B,C]")
        if anchors.ndim != 2 or anchors.shape != (self.n_classes, self.dim):
            raise ValueError("class_gram anchors 必须是 [C,d]")
        n_c = w.sum(dim=0)
        counts = self.counts.to(device=pooled.device)
        eff_counts = counts + n_c
        keep = eff_counts >= float(self.min_count)
        n_keep = int(keep.sum())
        zero = pooled.sum() * 0.0
        info = {"valid": False, "classes": n_keep, "touched": int((n_c > 0).sum()),
                "coverage": float((counts > 0).float().mean()), "mse": 0.0,
                "rsa_proxy": None, "mean_abs": 0.0,
                "spectral_balance": self.spectral_balance}
        if n_keep < 4:
            return zero, info

        mem = self.memory.detach().to(device=pooled.device, dtype=pooled.dtype)
        eta_c = torch.maximum(
            torch.full_like(n_c, self.eta),
            (counts.to(pooled.dtype) + 1.0).reciprocal())
        sum_z = w.t() @ pooled                      # [C,d]，保梯度
        mean_z = sum_z / n_c.clamp_min(1.0).unsqueeze(1)
        has = (n_c > 0).unsqueeze(1)
        # 只有当前出现的类保留梯度；其余类走 detach 的记忆。
        eff = torch.where(has, (1.0 - eta_c).unsqueeze(1) * mem
                          + eta_c.unsqueeze(1) * mean_z, mem)
        eff = eff[keep]
        cnt = eff_counts[keep]
        mu = eff.mean(dim=0, keepdim=True)
        centered = eff - mu
        if self.shrink > 0.0:
            beta = (self.shrink / (cnt + self.shrink)).unsqueeze(1)
            centered = (1.0 - beta) * centered
        u = F.normalize(centered, dim=1, eps=self.eps)
        g_img = u @ u.t()

        wa = anchors.to(device=pooled.device, dtype=pooled.dtype)[keep]
        wa = wa - wa.mean(dim=0, keepdim=True)
        uw = F.normalize(wa, dim=1, eps=self.eps)
        g_txt = uw @ uw.t()

        diff = g_img - g_txt
        if self.spectral_balance > 0.0:
            # 谱平衡（§2.2.109 D6）：权重只来自冻结锚侧，学生梯度方向不变。
            weight = gram_spectral_weight(g_txt, self.spectral_balance)
            loss = (diff * (weight @ diff)).mean()
        else:
            loss = diff.square().mean()
        with torch.no_grad():
            n = int(g_img.size(0))
            iu = torch.triu_indices(n, n, offset=1)
            a = g_img.detach()[iu[0], iu[1]]
            b = g_txt[iu[0], iu[1]]
            ra = torch.argsort(torch.argsort(a)).double()
            rb = torch.argsort(torch.argsort(b)).double()
            ra = ra - ra.mean()
            rb = rb - rb.mean()
            den = float((ra * ra).sum() * (rb * rb).sum()) ** 0.5
            info.update(valid=True, mse=float(loss.detach()),
                        mean_abs=float(diff.detach().abs().mean()),
                        rsa_proxy=(float((ra * rb).sum()) / den) if den > 0 else None)
        return loss, info
