r"""DEV §2.2.101：配对记忆读出头（FIFO bank + 闭式岭回归，opt-in、默认不接入主训练）。

设计边界（与 `math/dev.md` §2.2.101 一一对应）：

- bank 存 ``(pooled Z, 词典金标)``，FIFO 覆盖；``add`` 在 ``no_grad`` 下写入，
  ``fit`` 只读 buffer，**不产生任何通往编码器的梯度**（B3：Z、PR/d、maxshare 不变）。
- 读出头是标准化岭回归
  \(W=(X^\top X+\lambda I)^{-1}X^\top Y\)，\(\lambda\) 在 bank 内部**时间尾部**
  15% 行上选（时间切分，避免同图泄漏）；求解在 float64 下做，存回 float32。
- B1（Lean `WordReadoutBank.lean`）：\(K<C\) 时不存在能精确拟合 bank 的 \(W\)；
  因此容量必须 ≥ 类数，实际容量由 §2.2.100 的预算曲线决定（K=1024 起）。
- B2（未形式化）：\(\lvert u_k(z)-u_k(z')\rvert\le\|W_k\|\|z-z'\|/\sigma_{\min}\)，
  所以重拟合频率应由实测漂移决定，而不是固定超参。
- 无新可训练参数、无随机数消耗（除 λ 网格的确定性遍历）；``fit`` 的复杂度
  \(O(Kd^2+d^3)\)，d=256、K=1024 时约 \(1.8\times10^7\) FLOP。
"""
from __future__ import annotations

import math

import torch
import torch.nn as nn


class WordReadoutBank(nn.Module):
    """FIFO 配对记忆 + 标准化岭回归读出头。"""

    def __init__(self, dim: int, num_classes: int, capacity: int = 1024,
                 ridge_lambdas: tuple[float, ...] = (1e-2, 1e-1, 1.0, 10.0, 100.0),
                 val_frac: float = 0.15, eps: float = 1e-6):
        super().__init__()
        if dim <= 0 or num_classes <= 0:
            raise ValueError("word_readout_bank dim/num_classes 必须为正")
        if capacity < 1:
            raise ValueError("word_readout_bank capacity 必须 >=1")
        if not 0.0 <= float(val_frac) < 1.0:
            raise ValueError("word_readout_bank val_frac 必须在 [0,1) 内")
        if not ridge_lambdas or any(float(v) <= 0 for v in ridge_lambdas):
            raise ValueError("word_readout_bank ridge_lambdas 必须为正")
        self.dim = int(dim)
        self.num_classes = int(num_classes)
        self.capacity = int(capacity)
        self.ridge_lambdas = tuple(float(v) for v in ridge_lambdas)
        self.val_frac = float(val_frac)
        self.eps = float(eps)
        self.register_buffer("feat", torch.zeros(capacity, dim), persistent=True)
        self.register_buffer("label", torch.zeros(capacity, dtype=torch.long),
                             persistent=True)
        self.register_buffer("ptr", torch.zeros((), dtype=torch.long), persistent=True)
        self.register_buffer("size", torch.zeros((), dtype=torch.long), persistent=True)
        self.register_buffer("mu", torch.zeros(dim), persistent=True)
        self.register_buffer("sd", torch.ones(dim), persistent=True)
        self.register_buffer("weight", torch.zeros(dim, num_classes), persistent=True)
        self.register_buffer("fit_count", torch.zeros((), dtype=torch.long),
                             persistent=True)
        self.register_buffer("ready", torch.zeros((), dtype=torch.bool),
                             persistent=True)

    # ---- 记忆 ----
    @torch.no_grad()
    def add(self, z: torch.Tensor, y: torch.Tensor) -> int:
        """按 FIFO 写入 ``(z, y)``；返回写入行数。``z`` 可在任意设备/精度。"""
        if z.ndim != 2 or z.size(1) != self.dim:
            raise ValueError(f"word_readout_bank 需要 [B,{self.dim}] 特征")
        if y.ndim != 1 or y.size(0) != z.size(0):
            raise ValueError("word_readout_bank 标签必须是 [B]")
        if int(y.min()) < 0 or int(y.max()) >= self.num_classes:
            raise ValueError("word_readout_bank 标签越界")
        z = z.detach().to(device=self.feat.device, dtype=self.feat.dtype)
        y = y.detach().to(device=self.label.device, dtype=torch.long)
        for i in range(z.size(0)):
            self.feat[int(self.ptr)] = z[i]
            self.label[int(self.ptr)] = y[i]
            self.ptr += 1
            if int(self.ptr) >= self.capacity:
                self.ptr.zero_()
            self.size.fill_(min(int(self.size) + 1, self.capacity))
        return int(z.size(0))

    def _chronological(self) -> tuple[torch.Tensor, torch.Tensor]:
        n = int(self.size)
        if n == 0:
            raise ValueError("word_readout_bank 为空，无法 fit")
        idx = (int(self.ptr) - n + torch.arange(n, device=self.feat.device)) % self.capacity
        return self.feat[idx], self.label[idx]

    # ---- 拟合 ----
    @torch.no_grad()
    def fit(self) -> dict:
        """在当前 bank 上重拟合；返回 ``{lambda, val_macro, rows, classes}``。"""
        x, y = self._chronological()
        n = int(x.size(0))
        n_val = int(math.floor(n * self.val_frac))
        if n_val > 0 and n - n_val >= 2:
            x_fit, y_fit = x[:n - n_val], y[:n - n_val]
            x_val, y_val = x[n - n_val:], y[n - n_val:]
        else:
            x_fit, y_fit, x_val, y_val = x, y, None, None
        mu = x_fit.mean(dim=0)
        sd = x_fit.std(dim=0, unbiased=False).clamp_min(self.eps)
        xn = (x_fit.double() - mu.double()) / sd.double()
        Y = torch.zeros(xn.size(0), self.num_classes, dtype=torch.float64,
                        device=xn.device)
        Y[torch.arange(xn.size(0)), y_fit] = 1.0
        gram = xn.t() @ xn
        rhs = xn.t() @ Y
        eye = torch.eye(self.dim, dtype=torch.float64, device=xn.device)
        best = None
        for lam in self.ridge_lambdas:
            W = torch.linalg.solve(gram + lam * eye, rhs)
            if x_val is None:
                score = 0.0
            else:
                xv = (x_val.double() - mu.double()) / sd.double()
                pred = (xv @ W).argmax(dim=1)
                hit = (pred == y_val).float()
                cls = torch.unique(y_val)
                per = [float(hit[y_val == c].mean()) for c in cls.tolist()
                       if int((y_val == c).sum()) > 0]
                score = float(sum(per) / max(len(per), 1))
            if best is None or score > best[0]:
                best = (score, lam, W)
        score, lam, W = best
        self.mu.copy_(mu)
        self.sd.copy_(sd)
        self.weight.copy_(W.to(dtype=self.feat.dtype))
        self.fit_count += 1
        self.ready.fill_(True)
        return {"lambda": lam, "val_macro": score, "rows": n,
                "classes": int(torch.unique(y).numel())}

    # ---- 读出 ----
    def logits(self, z: torch.Tensor) -> torch.Tensor:
        """返回 ``[B, C]`` 余弦前的线性 logits；bank 未拟合时报错。"""
        if not bool(self.ready):
            raise RuntimeError("word_readout_bank 尚未 fit")
        if z.ndim != 2 or z.size(1) != self.dim:
            raise ValueError(f"word_readout_bank 需要 [B,{self.dim}] 特征")
        zn = (z.detach().to(dtype=self.feat.dtype) - self.mu) / self.sd
        return zn @ self.weight
