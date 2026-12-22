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

**§2.2.140 扩展（全部默认关闭）**：
- `fifo_capacity>0` 时额外维护**精确配对行**的环形 FIFO（`rows_x/rows_y`）。
  `solve` 在 `filled ≥ min_rows` 时**从这些行精确重算** \(\mu,\Sigma\)，因为
  C361 实测在线累积矩陈旧（同一 ckpt 在线 \(R\) 只有 1.80× 机会，新鲜重估 4.66×）。
  按 Lean `chanScatterPair`，从行重算与 Chan 增量累积是同一个估计量；
  但 FIFO 驱逐会让窗口散度非单调（`chanScatterMono` 只覆盖追加），所以必须报
  `filled/capacity`。
- `cca_k>0` 时在 `solve` 里额外解一次岭化 CCA，给出 canonical 方向
  \(P_x,P_y\) 与 `canon_corr`。规范相关是**尺度盲**的（Lean
  `canonicalQuotient_scale`），因此不能由单侧缩放/白化伪造，适合当"内容是否增加"
  的判据；它不是训练目标。
- 这两项都**不进训练图**：帧与 CCA 方向是 non-trainable 缓冲，梯度为零。
  C404 同预算对照显示在线重解的 ridge 会把可对齐分量吸走（mean 读出
  `.0533/.0512`，ridge 读出 `.0273/.0298`），因此禁止把 R/CCA 放进反传链。

**默认关闭**：`cross_modal_bridge_enabled=0` 时不创建任何 buffer、不改前向。
"""
from __future__ import annotations

import math

import torch
import torch.nn as nn


def _sym_inv_sqrt(cov: torch.Tensor, ridge: float) -> torch.Tensor:
    r"""对称半正定矩阵的岭化逆平方根 \(V\operatorname{diag}(1/\sqrt{\lambda+\epsilon})V^\top\)。

    与 `model/shared_subspace_distill.py::_inverse_sqrt` 同一口径（§2.2.132）；
    这里保留一份本地实现，避免 bridge 反向依赖 SSD 模块。`eigh` 在 fp64 上做，
    `min=1e-8` 防止秩亏协方差（\(n<d\)）把逆平方根放大成 inf。
    """
    eigvals, eigvecs = torch.linalg.eigh(cov.double())
    lam = torch.clamp(eigvals + float(ridge), min=1e-8)
    return ((eigvecs * lam.rsqrt()) @ eigvecs.t()).to(dtype=cov.dtype)


class CrossModalBridge(nn.Module):
    r"""配对 pooled Z 的在线二阶矩记忆 + 正交 Procrustes 旋转（§2.2.101/§2.2.140）。

    约定（与 §2.2.101 的记号一致）：

    - \(x\) = 图像 pooled Z，\(y\) = 文本 pooled Z，均为 **未中心化** 的 `[B,d]`；
    - 记忆保存 \(\mu_x,\mu_y\) 与 \(\Sigma_{xx},\Sigma_{xy},\Sigma_{yy}\)（加权矩）；
    - `apply(x) = (x - mu_x) @ R`：**不**把 \(\mu_y\) 加回去。实测把文本均值加回
      会让读出从 11.80× 掉到 1.87× 机会（附录 A），因此实现固定这一约定，
      并由 `dev/probe_bridge_readout.py` 复核。
    """

    def __init__(self, dim: int, beta: float = 0.0, min_rows: int = 256,
                 solve_every: int = 25, fifo_capacity: int = 0,
                 cca_k: int = 0, cca_ridge: float = 0.1):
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
        if int(fifo_capacity) < 0:
            raise ValueError("cross_modal_bridge fifo_capacity 必须 >=0")
        if 0 < int(fifo_capacity) < int(min_rows):
            # 否则 FIFO 永远凑不满 min_rows，会静默退化成 EMA 路径却显示已开启。
            raise ValueError(
                "cross_modal_bridge fifo_capacity 必须为 0 或 >= min_rows")
        if int(cca_k) < 0:
            raise ValueError("cross_modal_bridge cca_k 必须 >=0")
        if int(cca_k) > int(dim):
            raise ValueError("cross_modal_bridge cca_k 不能超过 dim")
        if float(cca_ridge) < 0.0 or not math.isfinite(float(cca_ridge)):
            raise ValueError("cross_modal_bridge cca_ridge 必须为有限非负数")
        d = int(dim)
        self.dim = d
        self.beta = float(beta)
        self.min_rows = int(min_rows)
        self.solve_every = int(solve_every)
        self.fifo_capacity = int(fifo_capacity)
        self.cca_k = int(cca_k)
        self.cca_ridge = float(cca_ridge)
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
        # §2.2.140：精确配对行 FIFO（fifo_capacity=0 时不分配，逐位旧行为）。
        self.register_buffer("rows_x", torch.zeros(self.fifo_capacity, d),
                             persistent=True)
        self.register_buffer("rows_y", torch.zeros(self.fifo_capacity, d),
                             persistent=True)
        self.register_buffer("_cursor", torch.zeros((), dtype=torch.long),
                             persistent=True)
        self.register_buffer("_filled", torch.zeros((), dtype=torch.long),
                             persistent=True)
        # §2.2.140：CCA 方向（non-trainable；cca_k=0 时全为零，不参与任何路径）。
        self.register_buffer("cca_proj_x", torch.zeros(d, self.cca_k),
                             persistent=True)
        self.register_buffer("cca_proj_y", torch.zeros(d, self.cca_k),
                             persistent=True)
        self.register_buffer("canon_corr", torch.zeros(self.cca_k), persistent=True)
        self.register_buffer("fit_rows", torch.zeros((), dtype=torch.long),
                             persistent=True)
        self.register_buffer("from_fifo", torch.zeros((), dtype=torch.bool),
                             persistent=True)

    # ---- 状态 ----
    @property
    def enabled(self) -> bool:
        return True

    @property
    def fifo_filled(self) -> int:
        return int(self._filled)

    def _warmup_beta(self) -> float:
        r"""EMA 速率 \(\beta_t=\max(\beta,1/(t+1))\)：`beta=0` 时即纯累积平均。"""
        return max(self.beta, 1.0 / float(int(self.rows.item()) + 1.0))

    @torch.no_grad()
    def observe(self, pool_i: torch.Tensor, pool_t: torch.Tensor,
                valid: torch.Tensor | None = None) -> int:
        """把本 microbatch 的配对 pooled Z 写进矩记忆与行 FIFO；返回写入行数。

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
        if self.fifo_capacity > 0:
            self._push_rows(x, y)
        return n

    @torch.no_grad()
    def _push_rows(self, x: torch.Tensor, y: torch.Tensor) -> None:
        """环形写入精确配对行；超出容量时覆盖最旧行（驱逐使窗口矩非单调）。"""
        cap = self.fifo_capacity
        n = int(x.size(0))
        if n > cap:
            x, y = x[-cap:], y[-cap:]
            n = cap
        start = int(self._cursor)
        end = start + n
        if end <= cap:
            self.rows_x[start:end] = x
            self.rows_y[start:end] = y
        else:
            head = cap - start
            tail = end - cap
            self.rows_x[start:] = x[:head]
            self.rows_y[start:] = y[:head]
            self.rows_x[:tail] = x[head:]
            self.rows_y[:tail] = y[head:]
        self._cursor.fill_(end % cap)
        self._filled.fill_(min(cap, int(self._filled) + n))

    def should_solve(self, optim_step: int) -> bool:
        """是否在本 optimizer step 刷新旋转（每 `solve_every` 步一次）。"""
        if not bool(self.ready.item()) and int(self.rows.item()) < self.min_rows:
            return False
        return int(optim_step) % self.solve_every == 0

    @torch.no_grad()
    def _batch_moments(self):
        r"""返回 \((\mu_x,\mu_y,\Sigma_{xx},\Sigma_{yy},\Sigma_{xy},n,\text{source})\)。

        优先用 FIFO 精确行（§2.2.140 P1：从行重算与 Chan 累积是同一估计量）；
        未启用 FIFO 或行数不足时退回 EMA 原始矩，并在 `source` 里标明。
        """
        if self.fifo_capacity > 0 and int(self._filled) >= self.min_rows:
            n = int(self._filled)
            x = self.rows_x[:n].detach().float()
            y = self.rows_y[:n].detach().float()
            mu_x = x.mean(0)
            mu_y = y.mean(0)
            xc = x - mu_x
            yc = y - mu_y
            cxx = (xc.t() @ xc) / n
            cyy = (yc.t() @ yc) / n
            cxy = (xc.t() @ yc) / n
            return mu_x, mu_y, cxx, cyy, cxy, n, "fifo"
        rows = int(self.rows.item())
        if rows < self.min_rows:
            return None
        cx = self.m_xx - torch.outer(self.mu_x, self.mu_x)
        cy = self.m_yy - torch.outer(self.mu_y, self.mu_y)
        cxy = self.m_xy - torch.outer(self.mu_x, self.mu_y)
        cx = 0.5 * (cx + cx.t())
        cy = 0.5 * (cy + cy.t())
        return self.mu_x.clone(), self.mu_y.clone(), cx, cy, cxy, rows, "ema"

    @torch.no_grad()
    def solve(self, diagnostics: bool = True) -> dict:
        r"""用当前矩估计中心化交叉协方差并刷新正交旋转 \(R=UV^\top\) 与 CCA 方向。

        未达 `min_rows` 时不改变任何缓冲，返回 `{"ready": False}`。
        """
        batch = self._batch_moments()
        if batch is None:
            return {"ready": False, "rows": int(self.rows.item()),
                    "filled": int(self._filled)}
        mu_x, mu_y, cx, cy, cxy, n, source = batch
        u, sv, vh = torch.linalg.svd(cxy.double(), full_matrices=False)
        rot = (u @ vh).to(dtype=self.rotation.dtype)
        prev = self.rotation.clone()
        self.rotation.copy_(rot)
        self.ready.fill_(True)
        self.solves.add_(1)
        self.fit_rows.fill_(n)
        self.from_fifo.fill_(source == "fifo")
        tr_x = float(torch.diagonal(cx).clamp_min(0.0).sum())
        tr_y = float(torch.diagonal(cy).clamp_min(0.0).sum())
        num = float(sv.sum())
        denom = math.sqrt(max(tr_x * tr_y, 0.0))
        # 证书 rho = Σσ / sqrt(trΣxx·trΣyy) ∈ [0,1]：Cauchy–Schwarz 型上界，
        # 等于 1 说明配对特征在同一谱尺度下被正交映射联系（§2.2.101 Q4）。
        rho = num / denom if denom > 0.0 else 0.0
        self.certificate.fill_(min(max(rho, 0.0), 1.0))
        # 正交性自检：‖RᵀR − I‖_F 必须为 0（数值上 ~1e-6）；写进诊断而不是日志噪声。
        eye = torch.eye(self.dim, dtype=rot.dtype, device=rot.device)
        ortho = float((rot.t() @ rot - eye).norm())
        cca = self._solve_cca(cx, cy, cxy)
        info = {"ready": True, "rows": int(self.rows.item()),
                "solves": int(self.solves.item()), "rho": rho,
                "sv_sum": num, "tr_x": tr_x, "tr_y": tr_y,
                "sv_top": float(sv[0]) if sv.numel() else 0.0,
                "ortho_defect": ortho,
                "rotation_drift": float((rot - prev).norm()),
                "fit_rows": n,
                "from_fifo": bool(source == "fifo"),
                "fifo_filled": int(self._filled),
                "fifo_capacity": self.fifo_capacity}
        info.update(cca)
        if diagnostics:
            info["sv_head"] = [float(v) for v in sv[:8]]
            info["cond_xx"] = float(
                torch.linalg.cond(cx.double()).item()) if tr_x > 0 else 0.0
        return info

    @torch.no_grad()
    def _solve_cca(self, cx: torch.Tensor, cy: torch.Tensor,
                   cxy: torch.Tensor) -> dict:
        r"""岭化 CCA：\(\Sigma_{xx}^{-1/2}C_{xy}\Sigma_{yy}^{-1/2}=USV^\top\)。

        `cca_k=0` 时直接返回空诊断并清零缓冲（保持旧路径逐位不变）。
        相对岭 \(\lambda=\texttt{cca\_ridge}\cdot\overline{\mathrm{diag}}\) 与
        §2.2.132 的 SSD 同口径；\(n<d\) 时协方差秩亏，岭是求逆平方根的前提。
        """
        if self.cca_k <= 0:
            return {"cca_ready": False}
        mean_x = float(torch.diagonal(cx).clamp_min(0.0).mean())
        mean_y = float(torch.diagonal(cy).clamp_min(0.0).mean())
        if mean_x <= 0.0 or mean_y <= 0.0:
            self.cca_proj_x.zero_()
            self.cca_proj_y.zero_()
            self.canon_corr.zero_()
            return {"cca_ready": False}
        wx = _sym_inv_sqrt(cx.double(), self.cca_ridge * mean_x)
        wy = _sym_inv_sqrt(cy.double(), self.cca_ridge * mean_y)
        cross = wx @ cxy.double() @ wy
        u, s, vh = torch.linalg.svd(cross, full_matrices=False)
        k = min(self.cca_k, int(s.numel()))
        proj_x = (wx @ u[:, :k]).to(dtype=self.cca_proj_x.dtype)
        proj_y = (wy @ vh.t()[:, :k]).to(dtype=self.cca_proj_y.dtype)
        self.cca_proj_x.zero_()
        self.cca_proj_y.zero_()
        self.canon_corr.zero_()
        self.cca_proj_x[:, :k] = proj_x
        self.cca_proj_y[:, :k] = proj_y
        self.canon_corr[:k] = s[:k].to(dtype=self.canon_corr.dtype)
        # 规范相关必须 ≤1；>1 说明岭/数值口径错了，直接暴露而不是静默。
        return {"cca_ready": True, "cca_k": k,
                "cca_top": float(s[0]) if s.numel() else 0.0,
                "cca_tail": float(s[k - 1]) if k > 0 else 0.0,
                "cca_valid": bool(float(s[0]) <= 1.0 + 1e-6)}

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

    def canonical_image(self, pool_i: torch.Tensor) -> torch.Tensor | None:
        r"""§2.2.140：图像侧 canonical 坐标 \((x-\mu_x)P_x\)；未拟合时返回 None。"""
        if self.cca_k <= 0 or not bool(self.ready.item()):
            return None
        mu = self.mu_x.to(device=pool_i.device, dtype=pool_i.dtype)
        proj = self.cca_proj_x.to(device=pool_i.device, dtype=pool_i.dtype)
        return (pool_i - mu) @ proj

    def canonical_text(self, pool_t: torch.Tensor) -> torch.Tensor | None:
        r"""§2.2.140：文本侧 canonical 坐标 \((y-\mu_y)P_y\)；未拟合时返回 None。"""
        if self.cca_k <= 0 or not bool(self.ready.item()):
            return None
        mu = self.mu_y.to(device=pool_t.device, dtype=pool_t.dtype)
        proj = self.cca_proj_y.to(device=pool_t.device, dtype=pool_t.dtype)
        return (pool_t - mu) @ proj
