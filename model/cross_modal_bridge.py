r"""无标签正交跨模态桥：把图像 pooled Z 旋进文本 pooled Z 的中心化坐标（DEV §2.2.101）。

**要解决的问题（实测，不是假设）**：Z 的文本侧与图像侧各自携带词身份，但两侧
的**线性坐标不同**。用训练流拟合的文本类锚直接读图像 Z 时，eval1024 上
macro 只有 1.93× 机会；而只用配对样本（**不含任何词标签**）在训练流上拟合一个
**正交**映射 \(R\)（Procrustes），把图像侧映射后再用**同一个**锚读出，macro
达 11.80× 机会（配对 bootstrap 差值 CI95 [+.069, +.125]，P(>0)=1.00）；
把配对打乱的零假设只有 0.71×。

**为什么是正交映射**（math/dev.md §2.2.101）：
- \(R\) 正交 \(\Rightarrow\) 逐样本范数与全部奇异值不变、`PR/d` 不变：桥**不可能**
  塌缩或放大表示；白化/岭映射不具备该性质（ridge 在本协议下只有 1.24–1.30×）。
- 最优性：\(R^\star=UV^\top\)（\(U\Sigma V^\top=\operatorname{SVD}(\Sigma_{xy})\)）
  在正交群里最小化 \(\|X R-Y\|_F\)；最小残差 = \(\operatorname{tr}\Sigma_{xx}+\operatorname{tr}\Sigma_{yy}-2\sum_i\sigma_i\)。
- 不增加信息：正交变换后**线性**读出集合不变，因此"拟合读出上限"不变；桥只改变
  **固定锚**的零样本读数——收益来自接口对齐，不是新信息。

**记忆空间改动（本模块的落点）**：\(\mu_x,\mu_y,\Sigma_{xx},\Sigma_{xy},\Sigma_{yy}\)
是跨样本二阶量，B=1 单样本不可估；这里以带 warmup 的 EMA 维护原始矩
（detach、无梯度、随 checkpoint 保存），每 `solve_every` 个 optimizer step 做一次
\(d\times d\) SVD 刷新 \(R\)。\(d=256\) 时一个 \(d\times d\) fp32 矩阵 0.26 MB、
SVD 约 \(O(d^3)\)≈1.7e7 FLOP，相对 0.3B 主干每步可忽略。

**默认关闭**：`cross_modal_bridge_enabled=0` 时不创建任何 buffer、不改前向。
"""
from __future__ import annotations

import math

import torch
import torch.nn as nn


class CrossModalBridge(nn.Module):
    r"""配对 pooled Z 的在线二阶矩记忆 + 正交 Procrustes 旋转。

    约定（与 §2.2.101 的记号一致）：

    - \(x\) = 图像 pooled Z，\(y\) = 文本 pooled Z，均为 **未中心化** 的 `[B,d]`；
    - 记忆保存 \(\mu_x,\mu_y\) 与 \(\Sigma_{xx},\Sigma_{xy},\Sigma_{yy}\)（加权矩）；
    - `apply(x) = (x - mu_x) @ R`：**不**把 \(\mu_y\) 加回去。实测把文本均值加回
      会让读出从 11.80× 掉到 1.87× 机会（附录 A），因此实现固定这一约定，
      并由 `dev/probe_bridge_readout.py` 复核。
    """

    def __init__(self, dim: int, beta: float = 0.0, min_rows: int = 256,
                 solve_every: int = 25):
        super().__init__()
        if int(dim) <= 0:
            raise ValueError("cross_modal_bridge dim 必须为正")
        # beta=0 表示**纯累积平均**（与离线估计器同一口径，无遗忘）；
        # beta>0 给出指数遗忘窗口（约 1/beta 次观测），用于长程分布漂移。
        if not 0.0 <= float(beta) <= 1.0 or not math.isfinite(float(beta)):
            raise ValueError("cross_modal_bridge beta 必须在 [0,1] 内")
        if int(min_rows) < 2:
            raise ValueError("cross_modal_bridge min_rows 必须 >=2")
        if int(solve_every) < 1:
            raise ValueError("cross_modal_bridge solve_every 必须 >=1")
        d = int(dim)
        self.dim = d
        self.beta = float(beta)
        self.min_rows = int(min_rows)
        self.solve_every = int(solve_every)
        # 原始矩（EMA，权重和=1）：sigma_* 是 E[xxᵀ] 而不是中心化协方差；
        # 中心化在 solve() 里做（cov = E[xxᵀ] − μμᵀ），避免 EMA 与中心化两份状态。
        self.register_buffer("mu_x", torch.zeros(d), persistent=True)
        self.register_buffer("mu_y", torch.zeros(d), persistent=True)
        self.register_buffer("m_xx", torch.zeros(d, d), persistent=True)
        self.register_buffer("m_xy", torch.zeros(d, d), persistent=True)
        self.register_buffer("m_yy", torch.zeros(d, d), persistent=True)
        self.register_buffer("rotation", torch.eye(d), persistent=True)
        self.register_buffer("rows", torch.zeros((), dtype=torch.long), persistent=True)
        self.register_buffer("solves", torch.zeros((), dtype=torch.long), persistent=True)
        self.register_buffer("ready", torch.zeros((), dtype=torch.bool), persistent=True)
        self.register_buffer("certificate", torch.zeros(()), persistent=True)

    # ---- 状态 ----
    @property
    def enabled(self) -> bool:
        return True

    def _warmup_beta(self) -> float:
        r"""EMA 速率 \(\beta_t=\max(\beta,1/(t+1))\)：`beta=0` 时即纯累积平均。"""
        return max(self.beta, 1.0 / float(int(self.rows.item()) + 1.0))

    @torch.no_grad()
    def observe(self, pool_i: torch.Tensor, pool_t: torch.Tensor,
                valid: torch.Tensor | None = None) -> int:
        """把本 microbatch 的配对 pooled Z 写进矩记忆；返回写入行数。

        `pool_i`/`pool_t` `[B,d]`；`valid` `[B]` bool（缺省全有效）。
        梯度不经过记忆：内部全部 detach + fp32。
        """
        if pool_i.ndim != 2 or pool_t.ndim != 2:
            raise ValueError("cross_modal_bridge 需要 [B,d] 的 pooled Z")
        if pool_i.shape != pool_t.shape or pool_i.size(1) != self.dim:
            raise ValueError("cross_modal_bridge 两个模态的 [B,d] 必须一致")
        if valid is not None:
            mask = valid.to(device=pool_i.device, dtype=torch.bool)
            if mask.shape != pool_i.shape[:1]:
                raise ValueError("cross_modal_bridge valid 必须是 [B]")
            pool_i, pool_t = pool_i[mask], pool_t[mask]
        n = int(pool_i.size(0))
        if n == 0:
            return 0
        x = pool_i.detach().to(device=self.mu_x.device, dtype=torch.float32)
        y = pool_t.detach().to(device=self.mu_y.device, dtype=torch.float32)
        beta = self._warmup_beta()
        keep = 1.0 - beta
        self.mu_x.mul_(keep).add_(x.mean(0), alpha=beta)
        self.mu_y.mul_(keep).add_(y.mean(0), alpha=beta)
        self.m_xx.mul_(keep).add_((x.t() @ x) / n, alpha=beta)
        self.m_yy.mul_(keep).add_((y.t() @ y) / n, alpha=beta)
        self.m_xy.mul_(keep).add_((x.t() @ y) / n, alpha=beta)
        self.rows.add_(n)
        return n

    def should_solve(self, optim_step: int) -> bool:
        """是否在本 optimizer step 刷新旋转（每 `solve_every` 步一次）。"""
        if not bool(self.ready.item()) and int(self.rows.item()) < self.min_rows:
            return False
        return int(optim_step) % self.solve_every == 0

    @torch.no_grad()
    def solve(self, diagnostics: bool = True) -> dict:
        r"""用当前矩估计中心化交叉协方差并刷新正交旋转 \(R=UV^\top\)。

        未达 `min_rows` 时不改变 `rotation`，返回 `{"ready": False}`。
        """
        if int(self.rows.item()) < self.min_rows:
            return {"ready": False, "rows": int(self.rows.item())}
        cx = self.m_xx - torch.outer(self.mu_x, self.mu_x)
        cy = self.m_yy - torch.outer(self.mu_y, self.mu_y)
        cxy = self.m_xy - torch.outer(self.mu_x, self.mu_y)
        cx = 0.5 * (cx + cx.t())
        cy = 0.5 * (cy + cy.t())
        u, sv, vh = torch.linalg.svd(cxy.double(), full_matrices=False)
        rot = (u @ vh).to(dtype=self.rotation.dtype)
        prev = self.rotation.clone()
        self.rotation.copy_(rot)
        self.ready.fill_(True)
        self.solves.add_(1)
        tr_x = float(torch.diagonal(cx).clamp_min(0.0).sum())
        tr_y = float(torch.diagonal(cy).clamp_min(0.0).sum())
        num = float(sv.sum())
        denom = math.sqrt(max(tr_x * tr_y, 0.0))
        # 证书 rho = Σσ / sqrt(trΣxx·trΣyy) ∈ [0,1]：Cauchy–Schwarz 型上界，
        # 等于 1 说明配对特征在同一谱尺度下被正交映射联系（§2.2.101 Q4）。
        rho = num / denom if denom > 0.0 else 0.0
        self.certificate.fill_(min(max(rho, 0.0), 1.0))
        # 正交性自检：‖RᵀR − I‖_F 必须为 0（数值上 ~1e-6）；写进诊断而不是日志噪声。
        ortho = float((rot.t() @ rot - torch.eye(
            self.dim, dtype=rot.dtype, device=rot.device)).norm())
        info = {"ready": True, "rows": int(self.rows.item()),
                "solves": int(self.solves.item()), "rho": rho,
                "sv_sum": num, "tr_x": tr_x, "tr_y": tr_y,
                "sv_top": float(sv[0]) if sv.numel() else 0.0,
                "ortho_defect": ortho,
                "rotation_drift": float((rot - prev).norm())}
        if diagnostics:
            info["sv_head"] = [float(v) for v in sv[:8]]
            info["cond_xx"] = float(
                torch.linalg.cond(cx.double()).item()) if tr_x > 0 else 0.0
        return info

    # ---- 读出接口 ----
    def apply(self, pool_i: torch.Tensor) -> torch.Tensor:
        r"""\(x\mapsto (x-\mu_x)R\)；未就绪时原样返回（`rotation=I`、`mu_x=0` 亦为恒等）。"""
        if not bool(self.ready.item()):
            return pool_i
        mu = self.mu_x.to(device=pool_i.device, dtype=pool_i.dtype)
        rot = self.rotation.to(device=pool_i.device, dtype=pool_i.dtype)
        return (pool_i - mu) @ rot

    def center_image(self, pool_i: torch.Tensor) -> torch.Tensor:
        return pool_i - self.mu_x.to(device=pool_i.device, dtype=pool_i.dtype)

    def center_text(self, pool_t: torch.Tensor) -> torch.Tensor:
        return pool_t - self.mu_y.to(device=pool_t.device, dtype=pool_t.dtype)
