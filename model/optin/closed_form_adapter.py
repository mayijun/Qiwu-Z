"""DEV §2.2.119 (9k)：闭式适配器蒸馏（CFD）的 non-trainable 线性适配器。

现有 C42 `native_pool_distill` 的学习型适配器在 100 步 × g=4 内没有拟合出
教师方向（日志 ``native_pool`` 全程 0.75–1.26，等价 cos≈0–0.25）；本模块保留
同一教师与逐样本余弦，只把适配器换成按 FIFO 行做岭回归的闭式缓冲：

    W* = argmin_W ||X W − Y||_F² + λ ||W||_F²

其中 ``X`` 是 detach 的学生 pooled 行、``Y`` 是 detach 的教师 pooler 行。
``W*`` 不是可训练参数：它只在 (i) 首次达到 ``warmup`` 行、(ii) 之后每新增
``refit`` 行时，在 CPU fp32 上重解一次，结果写回 ``weight`` buffer。

性质与边界见 `math/dev.md` §2.2.119 (9k) 与
`lean-math/LeanMath/Encoder/ClosedFormDistill.lean`：

* 拟合残差是学生行张成空间的样本侧正交补（不能创造共享信息）；
* 重拟合残差对学生张成空间单调（秩收缩不能降低它），但两次重拟合之间的
  固定 ``W`` 梯度仍可能压秩，必须用容量门单独判读；
* 完全常数塌缩不是零损失；
* 带重拟合时对可逆线性重参数化规范不变（不能定帧）；
* 窗口行数不超过特征维数时任意目标可被插值（零残差不含信息）。

因此 ``closed_form`` 只用于「让教师项真正拟合上」这一个目的，收益必须用
帧修正读数（``cone_procrustes`` / ``cone_cca_k``）验收。DDP world_size>1 时
各 rank 的 FIFO 不同，拟合会发散，``fit`` 直接报错而不是静默继续。
"""

import torch
import torch.distributed as dist
import torch.nn as nn
import torch.nn.functional as F


class ClosedFormAdapter(nn.Module):
    """按 FIFO 行闭式重估的线性适配器；``forward`` 与 ``nn.Linear(bias=False)`` 同形。

    ``center=True`` 时同时中心化拟合与余弦：拟合用 ``X-μx``、``Y-μy``，
    ``forward`` 返回 ``(x-μx)W``，调用方用 ``center_target(y)=y-μy`` 计算余弦。
    均值由同一 FIFO 行在每次 ``fit`` 时计算并存为 buffer；``center=False`` 时
    不创建均值键，旧 state_dict 逐键不变。
    """

    def __init__(self, d_in, d_out, capacity=1024, ridge=1e-3, warmup=512, refit=0,
                 center=False):
        super().__init__()
        if int(capacity) < 1:
            raise ValueError("ClosedFormAdapter capacity 必须 >=1")
        if int(warmup) < 1:
            raise ValueError("ClosedFormAdapter warmup 必须 >=1")
        if int(warmup) > int(capacity):
            raise ValueError("ClosedFormAdapter warmup 不能超过 capacity")
        if int(refit) < 0:
            raise ValueError("ClosedFormAdapter refit 必须 >=0")
        if float(ridge) < 0.0:
            raise ValueError("ClosedFormAdapter ridge 必须 >=0")
        self.d_in = int(d_in)
        self.d_out = int(d_out)
        self.capacity = int(capacity)
        self.ridge = float(ridge)
        self.warmup = int(warmup)
        self.refit = int(refit)
        self.center = bool(center)
        # 与 nn.Linear 相同的 (out, in) 布局；拟合前保持全 0，调用方必须先看 fitted。
        self.register_buffer("weight", torch.zeros(self.d_out, self.d_in))
        self.register_buffer("rows_x", torch.zeros(self.capacity, self.d_in))
        self.register_buffer("rows_y", torch.zeros(self.capacity, self.d_out))
        self.register_buffer("_cursor", torch.zeros((), dtype=torch.long))
        self.register_buffer("_filled", torch.zeros((), dtype=torch.long))
        self.register_buffer("_since_fit", torch.zeros((), dtype=torch.long))
        self.register_buffer("fit_rows", torch.zeros((), dtype=torch.long))
        self.register_buffer("fit_cos", torch.zeros(()))
        self.register_buffer("fitted", torch.zeros((), dtype=torch.bool))
        if self.center:
            # 只在中心化路径创建，避免 center=0 的旧 state_dict 多出键。
            self.register_buffer("mu_x", torch.zeros(self.d_in))
            self.register_buffer("mu_y", torch.zeros(self.d_out))

    def extra_repr(self):
        return (f"in={self.d_in}, out={self.d_out}, capacity={self.capacity}, "
                f"ridge={self.ridge}, warmup={self.warmup}, refit={self.refit}, "
                f"center={self.center}")

    @property
    def filled(self) -> int:
        return int(self._filled)

    @torch.no_grad()
    def observe(self, x, y):
        """把 detach 的 (学生 pooled, 教师 pooled) 行写入 FIFO；满时丢最旧行。"""
        x = x.detach().float()
        y = y.detach().float()
        if x.dim() != 2 or x.shape[1] != self.d_in:
            raise ValueError(f"observe x 形状应为 [n,{self.d_in}]，实际 {tuple(x.shape)}")
        if y.dim() != 2 or y.shape[1] != self.d_out:
            raise ValueError(f"observe y 形状应为 [n,{self.d_out}]，实际 {tuple(y.shape)}")
        if x.shape[0] != y.shape[0]:
            raise ValueError("observe 的 x/y 行数必须一致")
        n = int(x.shape[0])
        if n == 0:
            return
        if n > self.capacity:
            x = x[-self.capacity:]
            y = y[-self.capacity:]
            n = self.capacity
        x = x.to(device=self.rows_x.device, dtype=torch.float32)
        y = y.to(device=self.rows_y.device, dtype=torch.float32)
        start = int(self._cursor)
        end = start + n
        if end <= self.capacity:
            self.rows_x[start:end] = x
            self.rows_y[start:end] = y
        else:
            head = self.capacity - start
            self.rows_x[start:] = x[:head]
            self.rows_y[start:] = y[:head]
            self.rows_x[:end - self.capacity] = x[head:]
            self.rows_y[:end - self.capacity] = y[head:]
        self._cursor.fill_(end % self.capacity)
        self._filled.fill_(min(self.capacity, int(self._filled) + n))
        self._since_fit.add_(n)

    @torch.no_grad()
    def maybe_fit(self) -> bool:
        """未就绪或未到重估间隔时返回 False；真正拟合时返回 True。"""
        if int(self._filled) < self.warmup:
            return False
        if bool(self.fitted) and (self.refit <= 0 or int(self._since_fit) < self.refit):
            return False
        return self.fit()

    @torch.no_grad()
    def fit(self) -> bool:
        """在 CPU fp32 上解岭回归正规方程，把 W* 与训练行余弦写回 buffer。"""
        n = int(self._filled)
        if n < self.warmup:
            return False
        if dist.is_available() and dist.is_initialized() and dist.get_world_size() > 1:
            raise RuntimeError(
                "closed_form 适配器要求单进程训练：各 rank 的 FIFO 不同，"
                "分别拟合会让同一份权重在不同 rank 上发散")
        X = self.rows_x[:n].float().cpu()
        Y = self.rows_y[:n].float().cpu()
        if self.center:
            mu_x = X.mean(dim=0)
            mu_y = Y.mean(dim=0)
            Xc = X - mu_x
            Yc = Y - mu_y
        else:
            mu_x = mu_y = None
            Xc, Yc = X, Y
        xtx = Xc.t() @ Xc
        xty = Xc.t() @ Yc
        # 相对岭：λ = ridge · mean(diag(XᵀX))，使 λ 与特征尺度同量纲。
        scale = float(xtx.diagonal().mean()) if xtx.numel() > 0 else 0.0
        lam = max(0.0, self.ridge) * max(0.0, scale)
        if lam > 0.0:
            eye = torch.eye(self.d_in, dtype=xtx.dtype)
            w = torch.linalg.solve(xtx + lam * eye, xty)
        else:
            w = torch.linalg.lstsq(xtx, xty).solution
        pred = Xc @ w
        cos = F.cosine_similarity(pred, Yc, dim=-1, eps=1e-8).mean()
        self.weight.copy_(w.t().to(device=self.weight.device, dtype=self.weight.dtype))
        if self.center:
            self.mu_x.copy_(mu_x.to(device=self.mu_x.device, dtype=self.mu_x.dtype))
            self.mu_y.copy_(mu_y.to(device=self.mu_y.device, dtype=self.mu_y.dtype))
        self.fit_cos.fill_(float(cos))
        self.fit_rows.fill_(n)
        self._since_fit.zero_()
        self.fitted.fill_(True)
        return True

    def forward(self, x):
        weight = self.weight
        if weight.dtype != x.dtype:
            x = x.to(weight.dtype)
        if self.center:
            x = x - self.mu_x.to(device=x.device, dtype=x.dtype)
        return F.linear(x, weight)

    def center_target(self, y):
        """中心化损失目标；``center=False`` 时逐位返回输入。"""
        if not self.center:
            return y
        return y - self.mu_y.to(device=y.device, dtype=y.dtype)
