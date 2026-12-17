"""DEV §2.2.202：训练期自适应的保护坐标帧。

行向量约定：``q = z U``，``U`` 为 ``[d,k]``。硬保护使用正交投影
``P = U (UᵀU)⁻¹ Uᵀ``，令 ``z_out = z_core + (z_in-z_core)P``，从而
``z_out U = z_in U``。``U=[e_1,...,e_k]`` 时与旧的前 k 维保护逐位一致。

本模块只提供机制，不声称在线 CCA/ridge 自动产生语义。所有统计均为跨 microbatch
的 detached 累积；B=1 不使用秩为 1 的 batch 协方差。数学边界见
``math/dev.md`` §2.2.202 与 Lean ``AdaptiveCoordinateFrame``。
"""

from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F

_MODES = ("off", "center", "ridge", "cca", "learnable", "dual")


def _masked_rows(x: torch.Tensor, valid: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """把 [B,L,d] 按有效位池化为 [n,d]，并返回每行是否有内容。"""
    valid = valid.to(device=x.device, dtype=torch.bool)
    w = valid.unsqueeze(-1).to(x.dtype)
    count = w.sum(dim=1).clamp_min(1.0)
    mean = (x * w).sum(dim=1) / count
    has = valid.any(dim=1)
    return mean[has], has


def _inverse_gram(U: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """返回 ``G⁻¹`` 与左逆 ``G⁻¹Uᵀ``；调用方保证列满秩。"""
    u64 = U.double()
    gram = u64.t() @ u64
    inv = torch.linalg.inv(gram)
    return inv.float(), (inv @ u64.t()).float()


def _symmetrize_sign(U_new: torch.Tensor, U_old: torch.Tensor) -> torch.Tensor:
    """逐列翻转符号，使新帧尽量连续；不改变子空间或成对坐标的共同符号。"""
    k = min(int(U_new.size(1)), int(U_old.size(1)))
    out = U_new.clone()
    for j in range(k):
        if torch.dot(out[:, j].double(), U_old[:, j].double()).item() < 0.0:
            out[:, j].neg_()
    return out


class CoordinateFrameAdapter(nn.Module):
    """单个模态的保护坐标、运行均值与可选可学习基。"""

    def __init__(self, dim: int, hidden_dim: int, k: int, mode: str,
                 center: bool, track_stats: bool,
                 center_momentum: float = 0.02,
                 sync_readout: bool = False) -> None:
        super().__init__()
        if mode not in _MODES:
            raise ValueError(f"未知 adaptive_frame={mode!r}")
        if not 0 < k <= dim:
            raise ValueError(f"adaptive_frame k={k} 必须在 (0,dim={dim}]")
        if sync_readout and mode == "off":
            raise ValueError("adaptive_frame_sync_readout 需要 adaptive_frame!=off")
        self.dim = int(dim)
        self.hidden_dim = int(hidden_dim)
        self.k = int(k)
        self.mode = str(mode)
        self.center = bool(center)
        self.track_stats = bool(track_stats)
        self.center_momentum = float(center_momentum)
        # DEV §2.2.209：同步保护仿射读出，并把编码器出口规范化为
        # y=[zU, zV]，供固定布局的 decoder/reader 使用。默认 False=C632 旧路径。
        self.sync_readout = bool(sync_readout)
        U0 = torch.eye(self.dim, self.k)
        if mode == "learnable":
            self.U = nn.Parameter(U0)
        else:
            self.register_buffer("U", U0)
        self.register_buffer("left_inv", U0.t().clone(), persistent=False)
        self.register_buffer("frame_B", torch.eye(self.dim)[:, self.k:].clone())
        self.register_buffer("frame_M", torch.eye(self.dim))
        self.register_buffer("frame_M_inv", torch.eye(self.dim))
        self.register_buffer("readout_W", torch.zeros(self.k, self.hidden_dim))
        self.register_buffer("readout_b", torch.zeros(self.k))
        self.register_buffer("readout_ready", torch.zeros((), dtype=torch.bool))
        self.register_buffer("h_mean", torch.zeros(self.hidden_dim))
        self.register_buffer("ref_center", torch.zeros(self.k))
        self.register_buffer("center_initialized", torch.zeros((), dtype=torch.bool))
        self.register_buffer("dual_lambda", torch.zeros(()))
        self.aux_dual_loss = None
        self.last_dual_drift = None
        self.last_readout_coord_err = 0.0
        self._shared_U = False

    @torch.no_grad()
    def _rebuild_left_inv(self) -> None:
        U = self.U.detach()
        if self.mode == "learnable" and not self.sync_readout:
            # 旧 learnable 路径在 QR 回拉后 UᵀU=I；保持原计算口径。
            left = U.t()
        else:
            left = _inverse_gram(U)[1]
        self.left_inv.copy_(left)
        if self.sync_readout:
            self._rebuild_frame_map()

    @torch.no_grad()
    def _rebuild_frame_map(self) -> None:
        """构造可逆 ``M=[U,B]``，并尽量保持上一步补空间连续。

        ``B`` 只需与 U 共同张成满秩 d×d 矩阵，不要求 UᵀB=0：ridge/CCA 的
        U 允许各列尺度不同。优先投影旧 B 并 QR；极端跳变导致秩不足时，
        退化为对 [U,B_old] 做完全 QR 补全。所有线性求解在 fp64 中完成。
        """
        d, k = self.dim, self.k
        u = self.U.detach().double()
        if not torch.isfinite(u).all():
            raise ValueError("adaptive_frame U 含非有限值")
        left = self.left_inv.double()
        b_old = self.frame_B.double().to(u.device)
        if k == d:
            b = u.new_empty((d, 0))
        elif torch.equal(u, torch.eye(d, k, dtype=torch.float64, device=u.device)):
            # 初始/复位帧必须精确保持旧坐标，避免 QR 符号造成无关跳变。
            b = torch.eye(d, dtype=torch.float64, device=u.device)[:, k:]
        else:
            projected = b_old - u @ (left @ b_old)
            try:
                q, _r = torch.linalg.qr(projected, mode="reduced")
                if tuple(q.shape) == (d, d - k) and torch.isfinite(q).all():
                    score = (q.t() @ b_old).diagonal()
                    q = q * torch.where(
                        score < 0, -torch.ones_like(score),
                        torch.ones_like(score)).unsqueeze(0)
                    b = q
                else:
                    raise RuntimeError("补空间形状异常")
            except (RuntimeError, torch.linalg.LinAlgError):
                q, _r = torch.linalg.qr(u, mode="complete")
                b = q[:, k:]
        m = torch.cat([u, b], dim=1)
        try:
            inv = torch.linalg.inv(m)
        except torch.linalg.LinAlgError as exc:
            raise ValueError("adaptive_frame [U,B] 不可逆；拒绝静默降维") from exc
        if not torch.isfinite(inv).all():
            raise ValueError("adaptive_frame 规范映射含非有限逆")
        self.frame_B.copy_(b.float())
        self.frame_M.copy_(m.float())
        self.frame_M_inv.copy_(inv.float())

    def canonicalize(self, z: torch.Tensor) -> torch.Tensor:
        """物理 z → 固定布局 y=zM；前 k 列恰为 zU。"""
        if not self.sync_readout:
            return z
        m = self.frame_M.to(device=z.device, dtype=z.dtype)
        return z @ m

    def to_physical(self, y: torch.Tensor) -> torch.Tensor:
        """``canonicalize`` 的逆；供在线二阶矩继续使用同一物理坐标。"""
        if not self.sync_readout:
            return y
        inv = self.frame_M_inv.to(device=y.device, dtype=y.dtype)
        return y @ inv

    @torch.no_grad()
    def set_U(self, U: torch.Tensor, reset_center: bool = True) -> None:
        if tuple(U.shape) != (self.dim, self.k):
            raise ValueError(f"U 形状 {tuple(U.shape)} != {(self.dim, self.k)}")
        self.U.copy_(U.detach().float().to(self.U.device))
        self._rebuild_left_inv()
        if reset_center:
            self.center_initialized.fill_(False)

    @torch.no_grad()
    def copy_runtime_from(self, other: "CoordinateFrameAdapter", head=None) -> None:
        """online → EMA target/anchor：共享同一统计与坐标，不让 target 自行更新。"""
        self.U.copy_(other.U)
        self.left_inv.copy_(other.left_inv)
        self.frame_B.copy_(other.frame_B)
        self.frame_M.copy_(other.frame_M)
        self.frame_M_inv.copy_(other.frame_M_inv)
        self.readout_W.copy_(other.readout_W)
        self.readout_b.copy_(other.readout_b)
        self.readout_ready.copy_(other.readout_ready)
        self.h_mean.copy_(other.h_mean)
        self.ref_center.copy_(other.ref_center)
        self.center_initialized.copy_(other.center_initialized)
        self.dual_lambda.copy_(other.dual_lambda)
        if head is not None and self.sync_readout:
            self.enforce_readout_sync(head)

    @torch.no_grad()
    def retract_QR(self) -> None:
        if self.mode != "learnable":
            return
        q, r = torch.linalg.qr(self.U.double())
        diag = torch.diagonal(r, dim1=-2, dim2=-1)
        signs = torch.where(diag < 0, -torch.ones_like(diag), torch.ones_like(diag))
        q = q * signs.unsqueeze(0)
        self.U.copy_(q.float())
        self._rebuild_left_inv()

    @staticmethod
    def _linear_head_weight_bias(head) -> tuple[torch.Tensor, torch.Tensor]:
        weight = getattr(head, "weight", None)
        if not isinstance(weight, torch.Tensor) or weight.ndim != 2:
            raise ValueError(
                "adaptive_frame_sync_readout 需要普通二维 weight 的 nn.Linear head；"
                f"实际 {type(head).__name__}")
        bias = getattr(head, "bias", None)
        if bias is None:
            bias = weight.new_zeros(weight.size(0))
        return weight, bias

    @torch.no_grad()
    def initialize_readout(self, head) -> None:
        """在 W_raw/init-from 最终权重落定后标定 C=UᵀW、c=Uᵀb。"""
        if not self.sync_readout:
            return
        weight, bias = self._linear_head_weight_bias(head)
        if tuple(weight.shape) != (self.dim, self.hidden_dim):
            raise ValueError(
                f"head.weight {tuple(weight.shape)} 与同步帧 {(self.dim, self.hidden_dim)} 不符")
        u = self.U.detach().float()
        self.readout_W.copy_(u.t() @ weight.detach().float())
        self.readout_b.copy_(bias.detach().float() @ u)
        self.readout_ready.fill_(True)

    def ensure_readout(self, head) -> None:
        if self.sync_readout and not bool(self.readout_ready.item()):
            self.initialize_readout(head)

    def project_readout_grads(self, head) -> None:
        """裁剪前删除 G_W/G_b 的当前 U 保护分量（与 §2.2.207 同代数）。"""
        if not self.sync_readout:
            return
        self.ensure_readout(head)
        weight, bias = self._linear_head_weight_bias(head)
        u = self.U.detach().float()
        left = self.left_inv.float()
        if weight.grad is not None:
            gw = weight.grad
            # Uᵀ(G-LᵀUᵀG)=0；非正交 U 不能用 UUᵀ 正交投影。
            projected = left.t() @ (u.t() @ gw.float())
            gw.sub_(projected.to(dtype=gw.dtype))
        if bias.grad is not None:
            gb = bias.grad
            projected = (gb.float() @ u) @ left
            gb.sub_(projected.to(dtype=gb.dtype))

    @torch.no_grad()
    def enforce_readout_sync(self, head) -> None:
        """优化器后回缩，使当前 U 下仍有 UᵀW=C、bU=c。"""
        if not self.sync_readout:
            return
        self.ensure_readout(head)
        weight, bias = self._linear_head_weight_bias(head)
        u = self.U.detach().float()
        left = self.left_inv.float()
        w = weight.detach().float()
        b = bias.detach().float()
        residual_w = self.readout_W.float() - u.t() @ w
        residual_b = self.readout_b.float() - b @ u
        self.last_readout_coord_err = max(
            float(residual_w.abs().max().item()),
            float(residual_b.abs().max().item()))
        weight.add_((left.t() @ residual_w).to(dtype=weight.dtype))
        if getattr(head, "bias", None) is not None:
            bias.add_((residual_b @ left).to(dtype=bias.dtype))

    @torch.no_grad()
    def _update_h_mean(self, h: torch.Tensor, valid: torch.Tensor) -> None:
        rows, _ = _masked_rows(h, valid)
        if rows.numel() == 0:
            return
        value = rows.mean(dim=0).float()
        if not bool(self.center_initialized.item()):
            self.h_mean.copy_(value)
        else:
            self.h_mean.mul_(1.0 - self.center_momentum).add_(
                value, alpha=self.center_momentum)

    def _reference_offset(self, head, U: torch.Tensor, dtype: torch.dtype):
        if not self.center or not bool(self.center_initialized.item()):
            return None
        with torch.no_grad():
            hm = self.h_mean.to(dtype=dtype)
            z_mean = head(hm.reshape(1, 1, -1)).reshape(-1).float()
            q_ref = z_mean @ U.float()
            offset = q_ref - self.ref_center
        return offset

    def forward(self, z_in: torch.Tensor, z_core: torch.Tensor, h: torch.Tensor,
                valid: torch.Tensor, head, update_stats: bool = False) -> torch.Tensor:
        if self.mode == "off":
            return z_core
        U = self.U
        # 主训练损失不直接训练 U；学习臂的 InfoNCE 单独用未 detach 的 U。
        U_main = U.detach() if self.mode == "learnable" else U
        if update_stats and self.track_stats and self.center:
            self._update_h_mean(h, valid)
        # 首次更新 h_mean 后立刻固定 c0；target/anchor 的标志由 online 同步。
        if (update_stats and self.track_stats and self.center
                and not bool(self.center_initialized.item())):
            with torch.no_grad():
                hm = self.h_mean.to(dtype=z_in.dtype)
                z_mean = head(hm.reshape(1, 1, -1)).reshape(-1).float()
                self.ref_center.copy_(z_mean @ U_main.float())
                self.center_initialized.fill_(True)

        if self.mode == "dual":
            q_in = z_in.float() @ U_main.float()
            q_core = z_core.float() @ U_main.float()
            target = q_in.detach()
            denom = (target - target.mean(dim=1, keepdim=True)).square().mean()
            denom = denom + 1e-6
            drift = (q_core - target).square().mean() / denom
            self.last_dual_drift = drift.detach()
            self.aux_dual_loss = self.dual_lambda.detach() * drift.to(z_core.dtype)
            z = z_core
        else:
            P = U_main.float() @ self.left_inv.float()  # U (UᵀU)⁻¹ Uᵀ
            z = z_core + (z_in - z_core) @ P.to(dtype=z_core.dtype)

        offset = self._reference_offset(head, U_main, z_in.dtype)
        if offset is not None:
            # δz U = -offset ⇒ δz = -offset (UᵀU)⁻¹Uᵀ。
            delta = -offset.float() @ self.left_inv.float()
            delta = delta.to(z.dtype)
            z = z + delta.view(1, 1, self.dim)
        return z


class AdaptiveFrameEstimator(nn.Module):
    """跨样本配对二阶矩与周期性 ridge/CCA 选向（单卡；DDP all-reduce 留待后续）。"""

    def __init__(self, dim: int, k: int, mode: str, lam: float = 1e-2,
                 decay: float = 1.0, refresh_every: int = 25,
                 min_rows: int = 64) -> None:
        super().__init__()
        self.dim = int(dim)
        self.k = int(k)
        self.mode = str(mode)
        self.lam = float(lam)
        self.decay = float(decay)
        self.refresh_every = max(1, int(refresh_every))
        self.min_rows = max(2, int(min_rows))
        self.register_buffer("weight", torch.zeros(()))
        self.register_buffer("rows", torch.zeros((), dtype=torch.long))
        for name in ("sum_i", "sum_t"):
            self.register_buffer(name, torch.zeros(self.dim))
        for name in ("s_ii", "s_tt", "s_ti"):
            self.register_buffer(name, torch.zeros(self.dim, self.dim))
        self.register_buffer("base_var", torch.zeros(()))
        self.register_buffer("fit_count", torch.zeros((), dtype=torch.long))

    @torch.no_grad()
    def observe(self, z_i: torch.Tensor, z_t: torch.Tensor,
                valid_i: torch.Tensor | None = None,
                valid_t: torch.Tensor | None = None) -> int:
        if z_i.dim() == 2 and z_t.dim() == 2:
            xi, xt = z_i, z_t
        else:
            if valid_i is None or valid_t is None:
                raise ValueError("observe 的 token 形状需要 valid_i/valid_t")
            xi, _ = _masked_rows(z_i, valid_i)
            xt, _ = _masked_rows(z_t, valid_t)
        n = min(int(xi.size(0)), int(xt.size(0)))
        if n <= 0:
            return 0
        # 两个 masked mean 的有效行顺序都来自同一 batch；只保留两侧都有效的行。
        # 若某一侧整行 pad，_masked_rows 已分别压缩，不能直接按位置配对；因此
        # 调用方通常传入全有效图文。出现不等行数时拒绝观察，避免错配样本。
        if int(xi.size(0)) != int(xt.size(0)):
            return 0
        xi = xi[:n].detach().float()
        xt = xt[:n].detach().float()
        if self.decay < 1.0:
            keep = self.decay
            self.weight.mul_(keep)
            self.sum_i.mul_(keep)
            self.sum_t.mul_(keep)
            self.s_ii.mul_(keep)
            self.s_tt.mul_(keep)
            self.s_ti.mul_(keep)
        self.weight.add_(float(n))
        self.rows.add_(n)
        self.sum_i.add_(xi.sum(dim=0))
        self.sum_t.add_(xt.sum(dim=0))
        self.s_ii.add_(xi.t() @ xi)
        self.s_tt.add_(xt.t() @ xt)
        self.s_ti.add_(xt.t() @ xi)
        return n

    @torch.no_grad()
    def moments(self):
        w = float(self.weight.item())
        if w <= 0.0:
            return None
        mi = self.sum_i / w
        mt = self.sum_t / w
        ci = self.s_ii / w - mi.unsqueeze(1) @ mi.unsqueeze(0)
        ct = self.s_tt / w - mt.unsqueeze(1) @ mt.unsqueeze(0)
        cti = self.s_ti / w - mt.unsqueeze(1) @ mi.unsqueeze(0)
        # 消除浮点舍入造成的非对称项；交叉矩阵保持非对称。
        ci = 0.5 * (ci + ci.t())
        ct = 0.5 * (ct + ct.t())
        return ci, ct, cti

    @torch.no_grad()
    def refresh(self, image_adapter: CoordinateFrameAdapter,
                text_adapter: CoordinateFrameAdapter) -> dict:
        info = {"updated": False, "reason": "", "rows": int(self.rows.item()),
                "weight": float(self.weight.item()), "fits": int(self.fit_count.item())}
        if float(self.weight.item()) < self.min_rows:
            info["reason"] = "min_rows"
            return info
        mom = self.moments()
        if mom is None:
            info["reason"] = "empty"
            return info
        ci, ct, cti = (x.double() for x in mom)
        d = self.dim
        eye = torch.eye(d, dtype=torch.float64, device=ci.device)
        scale_i = torch.diagonal(ci).mean().clamp_min(1e-12)
        scale_t = torch.diagonal(ct).mean().clamp_min(1e-12)
        lam_i = self.lam * scale_i
        lam_t = self.lam * scale_t
        try:
            if self.mode == "ridge":
                B = torch.linalg.solve(ct + lam_t * eye, cti)
                _, _, Vh = torch.linalg.svd(B, full_matrices=False)
                Vi = Vh.t()[:, :self.k]
                Ut = B @ Vi
                Ui = Vi
            elif self.mode == "cca":
                ei, Qi = torch.linalg.eigh(ci + lam_i * eye)
                et, Qt = torch.linalg.eigh(ct + lam_t * eye)
                floor_i = max(float(lam_i), 1e-6)
                floor_t = max(float(lam_t), 1e-6)
                wi = (ei.clamp_min(floor_i) ** -0.5)
                wt = (et.clamp_min(floor_t) ** -0.5)
                Wi = (Qi * wi.unsqueeze(0)) @ Qi.t()
                Wt = (Qt * wt.unsqueeze(0)) @ Qt.t()
                M = Wt @ cti @ Wi
                A, _, Vh = torch.linalg.svd(M, full_matrices=False)
                Ui = Wi @ Vh.t()[:, :self.k]
                Ut = Wt @ A[:, :self.k]
            else:
                raise ValueError(f"estimator 不支持 mode={self.mode}")
        except (RuntimeError, torch.linalg.LinAlgError) as exc:
            info["reason"] = f"linalg:{type(exc).__name__}"
            return info
        if not (torch.isfinite(Ui).all() and torch.isfinite(Ut).all()):
            info["reason"] = "nonfinite"
            return info
        # 首次拟合记录初始 I_k 子空间的平均保护方差，作为两侧共同尺度目标。
        if float(self.base_var.item()) <= 0.0:
            U0 = torch.eye(d, self.k, dtype=torch.float64, device=ci.device)
            vi = torch.diagonal(U0.t() @ ci @ U0).mean()
            vt = torch.diagonal(U0.t() @ ct @ U0).mean()
            target = 0.5 * (vi + vt)
            if not torch.isfinite(target) or target <= 0:
                info["reason"] = "zero_base_variance"
                return info
            self.base_var.copy_(target.float())
        target = float(self.base_var.item())
        vi = torch.diagonal(Ui.t() @ ci @ Ui).mean().clamp_min(1e-12)
        vt = torch.diagonal(Ut.t() @ ct @ Ut).mean().clamp_min(1e-12)
        Ui = Ui * (target / vi).sqrt()
        Ut = Ut * (target / vt).sqrt()
        # 成对符号一起翻转；分别与旧帧比较，避免 SVD 符号导致坐标跳变。
        old_i = image_adapter.U.double()
        old_t = text_adapter.U.double()
        for j in range(self.k):
            score = torch.dot(Ui[:, j], old_i[:, j]) + torch.dot(Ut[:, j], old_t[:, j])
            if score < 0:
                Ui[:, j].neg_()
                Ut[:, j].neg_()
        image_adapter.set_U(Ui.float())
        text_adapter.set_U(Ut.float())
        self.fit_count.add_(1)
        info.update(updated=True, reason="ok", fits=int(self.fit_count.item()),
                    base_var=target, var_i=float(vi), var_t=float(vt))
        return info


@torch.no_grad()
def dual_project(lam: float, drift: float, eps: float, eta: float,
                 cap: float) -> float:
    """对偶投影更新：``min(cap, max(0, λ+η(D-ε)))``。"""
    return float(min(float(cap), max(0.0, float(lam) + float(eta) * (float(drift) - float(eps)))))


def adaptive_learnable_loss(q_i: torch.Tensor, q_t: torch.Tensor,
                            queue_i, queue_t, tau: float = 0.07,
                            var_gamma: float = 1.0,
                            var_weight: float = 0.01) -> tuple[torch.Tensor, dict]:
    """只通过 ``U`` 回传梯度的对称队列 InfoNCE + 队列方差 hinge。

    调用方必须传入 ``z.detach() @ U``。当前样本放在 key 的前 B 行，正标签为
    对应行；队列行 detached。B=1/g=1 也有定义，队列不足时仅当前 batch 为 key。
    """
    if q_i.shape != q_t.shape or q_i.dim() != 2 or q_i.size(1) == 0:
        raise ValueError("adaptive learnable loss 需要同形 [B,k] 输入")
    b = int(q_i.size(0))
    qi = q_i.float()
    qt = q_t.float()
    ki = torch.cat([qi.detach(), queue_i.snapshot().to(qi.device)], dim=0)
    kt = torch.cat([qt.detach(), queue_t.snapshot().to(qt.device)], dim=0)

    def _nce(q, k):
        qn = F.normalize(q, dim=-1)
        kn = F.normalize(k, dim=-1)
        logits = (qn @ kn.t()) / float(tau)
        labels = torch.arange(q.size(0), device=q.device)
        return F.cross_entropy(logits, labels)

    loss = 0.5 * (_nce(qi, kt) + _nce(qt, ki))
    var_i = qi.new_zeros(())
    var_t = qt.new_zeros(())
    n_i = n_t = 0
    if float(var_weight) > 0.0:
        from .sample_contrast import queue_vicreg
        ri = torch.cat([qi, queue_i.snapshot().to(qi.device)], dim=0)
        rt = torch.cat([qt, queue_t.snapshot().to(qt.device)], dim=0)
        var_i, info_i = queue_vicreg(
            ri, b, gamma=var_gamma, cov_weight=0.0, min_count=32,
            eps=1e-6, use_scale=False)
        var_t, info_t = queue_vicreg(
            rt, b, gamma=var_gamma, cov_weight=0.0, min_count=32,
            eps=1e-6, use_scale=False)
        n_i, n_t = int(info_i["n"]), int(info_t["n"])
        loss = loss + float(var_weight) * 0.5 * (var_i + var_t)
    queue_i.enqueue(qi.detach())
    queue_t.enqueue(qt.detach())
    return loss, {"valid": True, "batch": b, "queue_i": int(queue_i.size.item()),
                  "queue_t": int(queue_t.size.item()), "n_i": n_i, "n_t": n_t,
                  "var_i": float(var_i.detach()), "var_t": float(var_t.detach())}
