"""DEV §2.2.132：教师共享子空间的非对称蒸馏（SSD）的 non-trainable 目标构造。

C404 §23/§24 把直接 Z 对齐推到 2.2× 机会、只保留教师相对对齐的 ~6%，并排除了
事后 256×256 线性重映射；CFD (9k) 排除了「C42 学习型适配器没拟合」。Gate 0 进
一步定位到**文本分支**：学生 image→教师共享坐标 top1 43× 机会，text→s_i 只有
7×（与直接 t2i 同档）。本模块因此把蒸馏目标从完整 768-d 教师 pooler 换成教师
跨模态 CCA 的**共享坐标**，并且只训练一侧：

    FIFO 存 n 对教师 pooler (y_i, y_t) 与同行的学生 pooled Z_side；每 K 行
    （首次在 warmup 行）解一次岭化 CCA
        Σ_i = cov(y_i) + λ I,  Σ_t = cov(y_t) + λ I,
        T = Σ_i^{-1/2} C_it Σ_t^{-1/2} = U S Vᵀ,
        s_i = (y_i − μ_i) Σ_i^{-1/2} U_{:k},  s_t = (y_t − μ_t) Σ_t^{-1/2} V_{:k},
        s = (s_i + s_t)/2（average，默认；教师两侧噪声的均值）或 s_i（paired）,
    学生侧闭式适配器（non-trainable，随 CCA 一起重估）
        W = argmin ||Z_side W − S||_F² + λ' ||W||_F²,
    损失
        L_SSD = 1 − cos(z_side W, s).

性质与边界见 `math/dev.md` §2.2.132 与
`lean-math/LeanMath/Encoder/SharedSubspaceDistill.lean`：

* 共享子空间只看见共享方向（`cross_cov_eq` / `rank_cross_cov_le` /
  `private_left_null`）⇒ 教师私有分量不进入目标；
* 适配器不能创造共享内容（`zero_cross_cov_fit_zero`），精确拟合要求
  `rank S ≤ rank Z`（`exact_fit_rank_bound`），`Z = S` 时 `W = I` 可达；
* 闭式适配器按同一重参数化重拟合会吸收学生侧可逆帧（CFD (9k)(c)）⇒ SSD 是
  内容机制、不是定帧机制，raw cos 不作门禁；
* 共享坐标按构造居中，常数输出的平均余弦上界是目标均值范数 ⇒ 不奖励完全
  塌缩，但不排除部分塌缩，PR/rank 门禁仍必需。

DDP world_size>1 时各 rank 的 FIFO 不同，CCA 与适配器会发散，``fit`` 直接报错
而不是静默继续（与 ``ClosedFormAdapter`` 同一约束）。
"""

import torch
import torch.distributed as dist
import torch.nn as nn
import torch.nn.functional as F


def _inverse_sqrt(cov, ridge):
    """对称半正定矩阵的岭化逆平方根：V diag(1/√(λ+ridge)) Vᵀ（fp64 eigh）。"""
    cov64 = cov.double()
    eigvals, eigvecs = torch.linalg.eigh(cov64)
    lam = torch.clamp(eigvals + float(ridge), min=1e-8)
    return (eigvecs * lam.rsqrt()) @ eigvecs.t()


class TeacherSharedSubspace(nn.Module):
    """教师跨模态 CCA 共享坐标 + 学生侧闭式适配器。"""

    def __init__(self, d_student, d_image, d_text, k=16, capacity=512,
                 warmup=320, refit=128, cca_ridge=10.0, adapter_ridge=1e-2,
                 side="text", target="average"):
        super().__init__()
        if int(k) < 1:
            raise ValueError("shared_subspace k 必须 >=1")
        if int(capacity) < 1:
            raise ValueError("shared_subspace capacity 必须 >=1")
        if not 1 <= int(warmup) <= int(capacity):
            raise ValueError("shared_subspace warmup 必须 >=1 且不超过 capacity")
        if int(refit) < 0:
            raise ValueError("shared_subspace refit 必须 >=0")
        if float(cca_ridge) < 0.0 or float(adapter_ridge) < 0.0:
            raise ValueError("shared_subspace ridge 必须非负")
        if str(side) not in ("text", "image"):
            raise ValueError("shared_subspace side 只支持 text|image")
        if str(target) not in ("paired", "average"):
            raise ValueError("shared_subspace target 只支持 paired|average")
        self.d_student = int(d_student)
        self.d_image = int(d_image)
        self.d_text = int(d_text)
        self.k = int(k)
        self.capacity = int(capacity)
        self.warmup = int(warmup)
        self.refit = int(refit)
        self.cca_ridge = float(cca_ridge)
        self.adapter_ridge = float(adapter_ridge)
        self.side = str(side)
        self.target = str(target)
        self.register_buffer("rows_i", torch.zeros(self.capacity, self.d_image))
        self.register_buffer("rows_t", torch.zeros(self.capacity, self.d_text))
        self.register_buffer("rows_z", torch.zeros(self.capacity, self.d_student))
        self.register_buffer("_cursor", torch.zeros((), dtype=torch.long))
        self.register_buffer("_filled", torch.zeros((), dtype=torch.long))
        self.register_buffer("_since_fit", torch.zeros((), dtype=torch.long))
        # CCA 拟合产物（全部 non-trainable；梯度只经学生 pooled Z 回 encoder）。
        self.register_buffer("mu_i", torch.zeros(self.d_image))
        self.register_buffer("mu_t", torch.zeros(self.d_text))
        self.register_buffer("proj_i", torch.zeros(self.d_image, self.k))
        self.register_buffer("proj_t", torch.zeros(self.d_text, self.k))
        self.register_buffer("adapter", torch.zeros(self.d_student, self.k))
        self.register_buffer("canon_corr", torch.zeros(self.k))
        self.register_buffer("fit_cos", torch.zeros(()))
        self.register_buffer("fit_rows", torch.zeros((), dtype=torch.long))
        self.register_buffer("fitted", torch.zeros((), dtype=torch.bool))

    def extra_repr(self):
        return (f"student={self.d_student}, image={self.d_image}, text={self.d_text}, "
                f"k={self.k}, capacity={self.capacity}, warmup={self.warmup}, "
                f"refit={self.refit}, cca_ridge={self.cca_ridge}, "
                f"adapter_ridge={self.adapter_ridge}, side={self.side}, "
                f"target={self.target}")

    @property
    def filled(self) -> int:
        return int(self._filled)

    @torch.no_grad()
    def observe(self, y_i, y_t, z_side):
        """把 detach 的 (教师 image/text pooler, 学生 pooled Z) 行写入 FIFO。"""
        y_i = y_i.detach().float()
        y_t = y_t.detach().float()
        z_side = z_side.detach().float()
        if y_i.dim() != 2 or y_i.shape[1] != self.d_image:
            raise ValueError(
                f"observe y_i 形状应为 [n,{self.d_image}]，实际 {tuple(y_i.shape)}")
        if y_t.dim() != 2 or y_t.shape[1] != self.d_text:
            raise ValueError(
                f"observe y_t 形状应为 [n,{self.d_text}]，实际 {tuple(y_t.shape)}")
        if z_side.dim() != 2 or z_side.shape[1] != self.d_student:
            raise ValueError(
                f"observe z_side 形状应为 [n,{self.d_student}]，实际 {tuple(z_side.shape)}")
        if not (y_i.shape[0] == y_t.shape[0] == z_side.shape[0]):
            raise ValueError("observe 的 y_i/y_t/z_side 行数必须一致")
        n = int(y_i.shape[0])
        if n == 0:
            return
        if n > self.capacity:
            y_i, y_t, z_side = y_i[-self.capacity:], y_t[-self.capacity:], \
                z_side[-self.capacity:]
            n = self.capacity
        y_i = y_i.to(device=self.rows_i.device)
        y_t = y_t.to(device=self.rows_t.device)
        z_side = z_side.to(device=self.rows_z.device)
        start = int(self._cursor)
        end = start + n
        if end <= self.capacity:
            self.rows_i[start:end] = y_i
            self.rows_t[start:end] = y_t
            self.rows_z[start:end] = z_side
        else:
            head = self.capacity - start
            tail = end - self.capacity
            self.rows_i[start:] = y_i[:head]
            self.rows_t[start:] = y_t[:head]
            self.rows_z[start:] = z_side[:head]
            self.rows_i[:tail] = y_i[head:]
            self.rows_t[:tail] = y_t[head:]
            self.rows_z[:tail] = z_side[head:]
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
        """在 CPU fp64 上解岭化 CCA 与学生侧适配器，写回 buffer。

        相对岭：图像/文本两侧各取 λ = cca_ridge · mean(diag(cov))，适配器取
        λ' = adapter_ridge · mean(diag(XᵀX/n))，使两个岭系数与各自特征尺度同量纲。
        ``fit_cos`` 是拟合行上的适配器余弦（G0 的 in-sample 读数），不是验收指标。
        """
        n = int(self._filled)
        if n < self.warmup:
            return False
        if dist.is_available() and dist.is_initialized() and dist.get_world_size() > 1:
            raise RuntimeError(
                "shared_subspace_distill 要求单进程训练：各 rank 的 FIFO 不同，"
                "分别拟合会让同一份 CCA/适配器在不同 rank 上发散")
        Yi = self.rows_i[:n].detach().float().cpu().double()
        Yt = self.rows_t[:n].detach().float().cpu().double()
        X = self.rows_z[:n].detach().float().cpu().double()
        mu_i = Yi.mean(dim=0)
        mu_t = Yt.mean(dim=0)
        Zi = Yi - mu_i
        Zt = Yt - mu_t
        cov_i = Zi.t() @ Zi / n
        cov_t = Zt.t() @ Zt / n
        lam_i = self.cca_ridge * float(cov_i.diagonal().mean())
        lam_t = self.cca_ridge * float(cov_t.diagonal().mean())
        whiten_i = _inverse_sqrt(cov_i, lam_i)
        whiten_t = _inverse_sqrt(cov_t, lam_t)
        Ai = Zi @ whiten_i
        At = Zt @ whiten_t
        cross = (Ai.t() @ At) / n
        U, S, Vh = torch.linalg.svd(cross, full_matrices=False)
        kmax = min(self.k, int(S.numel()))
        U_k = U[:, :kmax]
        V_k = Vh.t()[:, :kmax]
        proj_i = whiten_i @ U_k
        proj_t = whiten_t @ V_k
        s_i = Zi @ proj_i
        s_t = Zt @ proj_t
        target = self._combine(s_i, s_t)
        # 学生侧适配器：输入是 detach 的 pooled Z 行，目标已按构造居中，不加偏置。
        xtx = X.t() @ X / n
        lam_a = self.adapter_ridge * float(xtx.diagonal().mean())
        eye = torch.eye(self.d_student, dtype=torch.float64)
        if lam_a > 0.0:
            w = torch.linalg.solve(xtx + lam_a * eye, X.t() @ target / n)
        else:
            w = torch.linalg.lstsq(xtx, X.t() @ target / n).solution
        pred = X @ w
        cos = F.cosine_similarity(pred, target, dim=-1, eps=1e-8).mean()
        self.mu_i.copy_(mu_i.to(self.mu_i.device, self.mu_i.dtype))
        self.mu_t.copy_(mu_t.to(self.mu_t.device, self.mu_t.dtype))
        self.proj_i.copy_(proj_i.to(self.proj_i.device, self.proj_i.dtype))
        self.proj_t.copy_(proj_t.to(self.proj_t.device, self.proj_t.dtype))
        self.adapter.copy_(w.to(self.adapter.device, self.adapter.dtype))
        cc = torch.zeros(self.k, dtype=torch.float64)
        cc[:kmax] = S[:kmax]
        self.canon_corr.copy_(cc.to(self.canon_corr.device, self.canon_corr.dtype))
        self.fit_cos.fill_(float(cos))
        self.fit_rows.fill_(n)
        self._since_fit.zero_()
        self.fitted.fill_(True)
        return True

    def _combine(self, s_i, s_t):
        """按 ``target`` 组合两侧共享坐标。

        paired：文本侧对齐教师**图像**侧共享坐标 s_i、图像侧对齐 s_t。CCA 的左右
        奇异方向都是同一共享子空间的基，但学生文本 Z 与教师文本同源，对 s_t 的
        线性可读性明显高于 s_i（C436 472 行：text→s_t cos .467/top1 .119，
        text→s_i .322/.025），用 s_t 当目标会把同模态捷径当成对齐。
        average：s=(s_i+s_t)/2，两噪声估计的均值（理论上更低的教师噪声）。
        """
        if self.target == "average":
            return 0.5 * (s_i + s_t)
        return s_i if self.side == "text" else s_t
    @torch.no_grad()
    def project_target(self, y_i, y_t):
        """用当前 CCA 坐标把教师对映到共享坐标（无梯度；target 决定 s_i/s_t/均值）。"""
        if not bool(self.fitted):
            return None
        y_i = y_i.detach().float()
        y_t = y_t.detach().float()
        s_i = (y_i - self.mu_i) @ self.proj_i
        s_t = (y_t - self.mu_t) @ self.proj_t
        return self._combine(s_i, s_t)

    def cosine_loss(self, z_side, target, eps=1e-12):
        """L_SSD = 1 − mean cos(z_side W, s)；未拟合时返回连接零。"""
        if target is None or not bool(self.fitted):
            return z_side.sum() * 0.0, {
                "valid": False, "cos": None, "fitted": bool(self.fitted),
                "rows": int(self.fit_rows), "fit_cos": None, "canon_corr": None}
        proj = F.linear(z_side.float(), self.adapter.t())
        cos = F.cosine_similarity(proj, target.float(), dim=-1, eps=eps)
        loss = (1.0 - cos).mean()
        return loss, {
            "valid": True,
            "cos": float(cos.mean().detach()),
            "fitted": True,
            "rows": int(self.fit_rows),
            "fit_cos": float(self.fit_cos),
            "canon_corr": [float(v) for v in self.canon_corr],
        }
