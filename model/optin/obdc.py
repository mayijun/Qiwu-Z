"""DEV §2.2.279：OBDC 固定正交坐标分块双通道目标。

实现边界（见 math/dev.md §2.2.279；C850 独立冻结探针 PASS 后 opt-in）：
- 冻结 C847 正交基 Q=[Q_s,Q_p]（k*=109,d=256）；固定互补正交投影
  P_s=Q_s Q_s^T、P_p=Q_p Q_p^T=I-P_s；无共享/私有可学习读出头。
- 共享通道坐标固定 y_sh=Q_s^T z，目标 s_m=Q_s^T(g_m-μ_g)（TGC 因果均值，
  stop-grad）；私有通道坐标固定 y_pr=Q_p^T z，目标
  p_m^⊥=Q_p^T(μ_m^pr-\bar μ_m^pr)（固定 C841 算子私有阶段预测先投影到
  互补块；因果私有均值 stop-grad）。
- 损失单位迹归一化：1/2 Σ_m [ ||Q_s^T z-s||²/(k* α_sh)
  + λ_p ||Q_p^T z-p^⊥||²/((d-k*) α_pr^⊥) ]；所有目标/算子/基/α stop-grad。
- Z 空间双通道梯度严格正交（Lean obdc_channel_gradients_orthogonal），
  但共享 encoder 参数级耦合仍需 block-preserving Jacobian 条件或实测审计
  （Lean obdc_pullback_nonorthogonal_witness）；B=1/g=1 逐样本良定义，
  无 batch 统计/队列；固定基非持久，TGC 均值 buffer 复用 rta_target_mean_*，
  私有均值 buffer 持久化在 OBDCHead 中随 checkpoint 保存/恢复。
"""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import torch
import torch.nn as nn
import torch.nn.functional as F

from .bltca import BLTCA_BASIS_SCHEMA, normalized_channel_mse
from .pgct import PGCTOperator


def load_obdc_basis_file(path: str, dim: int | None = None):
    """加载并校验 OBDC 固定正交坐标分块基（§2.2.279）。

    返回 (Q_s, Q_p, k_star)，Q_s=(d,k*)，Q_p=(d,d-k*)，列为正交基分量。
    """
    p = Path(path)
    if not p.exists():
        raise FileNotFoundError(f"raw_teacher_obdc_basis 不存在: {path}")
    obj = torch.load(p, map_location="cpu", weights_only=False)
    if not isinstance(obj, dict):
        raise ValueError("OBDC basis 文件必须为 dict")
    if str(obj.get("schema", "")) != BLTCA_BASIS_SCHEMA:
        raise ValueError(
            f"OBDC basis schema 必须为 {BLTCA_BASIS_SCHEMA}，实际 {obj.get('schema')}")
    Q = obj.get("Q")
    if not isinstance(Q, torch.Tensor):
        raise ValueError("OBDC basis 缺少张量 Q")
    Q = Q.float()
    if Q.ndim != 2:
        raise ValueError(f"OBDC Q 必须为二维，实际 {tuple(Q.shape)}")
    file_dim = int(obj.get("dim", Q.shape[0]) or 0)
    if dim is not None and file_dim != int(dim):
        raise ValueError(
            f"OBDC basis dim={file_dim} 与模型 dim={int(dim)} 不一致")
    if dim is None:
        dim = file_dim
    if dim < 2:
        raise ValueError("OBDC basis dim 必须 >=2")
    if Q.shape[0] != int(dim):
        raise ValueError(
            f"OBDC Q 行数必须为 dim={int(dim)}，实际 {Q.shape[0]}")
    if Q.shape[1] < int(dim):
        raise ValueError(
            f"OBDC Q 列数必须 >= dim={int(dim)}，实际 {Q.shape[1]}")
    if not torch.isfinite(Q).all():
        raise ValueError("OBDC Q 必须有限")
    k_star = int(obj.get("k_star", 0) or 0)
    if k_star < 1 or k_star >= int(dim):
        raise ValueError(
            f"OBDC k_star 必须在 [1,{int(dim) - 1}]（两通道都需非空），实际 {k_star}")
    Qfull = Q[:, :int(dim)]
    gram = Qfull.t() @ Qfull
    eye = torch.eye(int(dim), dtype=Q.dtype)
    if not torch.isfinite(gram).all() or not torch.allclose(gram, eye, atol=1e-4):
        err = float((gram - eye).abs().max()) if torch.isfinite(gram).all() else float("inf")
        raise ValueError(f"OBDC Q 列必须近似正交归一，Q^TQ 误差 {err:.6g}")
    Qs = Qfull[:, :k_star].contiguous()
    Qp = Qfull[:, k_star:].contiguous()
    return Qs, Qp, k_star


class OBDCHead(nn.Module):
    """固定正交坐标分块 + 冻结 PGCT 算子 + 私有均值 buffer（无可学习参数）。"""

    def __init__(self, cfg):
        super().__init__()
        self.dim = int(cfg.dim)
        basis_path = str(getattr(cfg, "raw_teacher_obdc_basis", "") or "")
        if not basis_path:
            raise ValueError("OBDC 需要 raw_teacher_obdc_basis 非空")
        Qs, Qp, k_star = load_obdc_basis_file(basis_path, self.dim)
        self.k_star = int(k_star)
        self.private_dim = int(self.dim - self.k_star)
        # 固定基非持久 buffer：从文件重建，不写入 checkpoint。
        self.register_buffer("basis_Qs", Qs, persistent=False)
        self.register_buffer("basis_Qp", Qp, persistent=False)
        op_path = str(getattr(cfg, "raw_teacher_obdc_operator", "") or "")
        if not op_path:
            raise ValueError("OBDC 需要 raw_teacher_obdc_operator 非空")
        op_cfg = SimpleNamespace(
            dim=self.dim,
            raw_teacher_pgct_mode="fixed",
            raw_teacher_pgct_basis=op_path,
            raw_teacher_pgct_private_weight=1.0,
            raw_teacher_pgct_metric_norm="none",
            raw_teacher_pgct_ridge=1e-2,
            raw_teacher_pgct_cov_ridge=1e-4,
            raw_teacher_pgct_online_capacity=64,
            raw_teacher_pgct_online_min_fit=32,
            raw_teacher_pgct_online_refit_every=20,
        )
        self.operator = PGCTOperator(op_cfg)
        if not self.operator.ready:
            raise ValueError("OBDC 固定 PGCT 算子未 ready")
        self.loss_mode = str(
            getattr(cfg, "raw_teacher_obdc_loss_mode", "trace") or "trace").lower()
        if self.loss_mode not in ("trace", "euclidean"):
            raise ValueError(
                f"raw_teacher_obdc_loss_mode={self.loss_mode!r} 不支持（trace|euclidean）")
        self.private_weight = float(
            getattr(cfg, "raw_teacher_obdc_private_weight", 1.0))
        if self.loss_mode == "euclidean" and abs(self.private_weight - 1.0) > 1e-9:
            raise ValueError(
                "OBDC euclidean 模式不使用 private_weight，必须保持 1.0")
        self.alpha_sh_image = float(
            getattr(cfg, "raw_teacher_obdc_alpha_sh_image", 1.0))
        self.alpha_sh_text = float(
            getattr(cfg, "raw_teacher_obdc_alpha_sh_text", 1.0))
        self.alpha_pr_image = float(
            getattr(cfg, "raw_teacher_obdc_alpha_pr_image", 1.0))
        self.alpha_pr_text = float(
            getattr(cfg, "raw_teacher_obdc_alpha_pr_text", 1.0))
        for _name in ("alpha_sh_image", "alpha_sh_text",
                      "alpha_pr_image", "alpha_pr_text"):
            _v = float(getattr(self, _name))
            if not torch.isfinite(torch.tensor(_v)) or _v <= 0.0:
                raise ValueError(f"OBDC {_name} 必须为有限正数")
        if not torch.isfinite(torch.tensor(self.private_weight)) \
                or self.private_weight <= 0.0:
            raise ValueError("OBDC private_weight 必须为有限正数")
        # 私有目标因果窗口均值：持久化运行状态，随 checkpoint 恢复。
        self.register_buffer("private_mean_image",
                             torch.zeros(self.dim, dtype=torch.float32),
                             persistent=True)
        self.register_buffer("private_mean_text",
                             torch.zeros(self.dim, dtype=torch.float32),
                             persistent=True)
        self.register_buffer("private_mean_count",
                             torch.zeros((), dtype=torch.long),
                             persistent=True)

    def readout_shared_coords(self, z: torch.Tensor) -> torch.Tensor:
        """固定共享坐标读出 y_sh=Q_s^T z（连续、无量化、无可学习旋转）。"""
        return F.linear(z.float(), self.basis_Qs.float().t())

    def readout_private_coords(self, z: torch.Tensor) -> torch.Tensor:
        """固定私有互补坐标读出 y_pr=Q_p^T z（p_perp=Q_p^T P_p mu_pr）。"""
        return F.linear(z.float(), self.basis_Qp.float().t())

    @torch.no_grad()
    def compute_targets(self, g_image_raw: torch.Tensor, g_text_raw: torch.Tensor,
                        c_image: torch.Tensor, c_text: torch.Tensor,
                        g_image_centered: torch.Tensor,
                        g_text_centered: torch.Tensor):
        """计算 stop-grad 坐标分块目标 (s_i,s_t,p_i,p_t,mu_pr_i,mu_pr_t)。"""
        s_i = F.linear(g_image_centered.float(), self.basis_Qs.float().t())
        s_t = F.linear(g_text_centered.float(), self.basis_Qs.float().t())
        _, _, mu_pr_i, _, _ = self.operator.predict(
            "image", g_text_raw.float(), c_image.float())
        _, _, mu_pr_t, _, _ = self.operator.predict(
            "text", g_image_raw.float(), c_text.float())
        mu_pr_i = mu_pr_i.float()
        mu_pr_t = mu_pr_t.float()
        p_i_full = mu_pr_i - self.private_mean_image.float().reshape(1, -1)
        p_t_full = mu_pr_t - self.private_mean_text.float().reshape(1, -1)
        p_i = F.linear(p_i_full, self.basis_Qp.float().t())
        p_t = F.linear(p_t_full, self.basis_Qp.float().t())
        return s_i, s_t, p_i, p_t, mu_pr_i, mu_pr_t

    @torch.no_grad()
    def update_private_mean(self, mu_pr_image: torch.Tensor,
                            mu_pr_text: torch.Tensor, valid: torch.Tensor,
                            window: int) -> None:
        """因果窗口推进：当前样本先用于目标，再进入下一时刻的私有均值。"""
        if not bool(valid.any()):
            return
        m = valid.to(dtype=torch.bool)
        bi = mu_pr_image.float()[m].mean(0).to(
            device=self.private_mean_image.device, dtype=torch.float32)
        bt = mu_pr_text.float()[m].mean(0).to(
            device=self.private_mean_text.device, dtype=torch.float32)
        n = int(self.private_mean_count.item()) + 1
        win = max(1, int(window))
        beta = 1.0 / float(min(n, win))
        if n <= 1:
            self.private_mean_image.copy_(bi)
            self.private_mean_text.copy_(bt)
        else:
            self.private_mean_image.mul_(1.0 - beta).add_(bi, alpha=beta)
            self.private_mean_text.mul_(1.0 - beta).add_(bt, alpha=beta)
        self.private_mean_count.fill_(n)


def obdc_loss_from_head(head: OBDCHead | None,
                        z_image: torch.Tensor, z_text: torch.Tensor,
                        g_image_raw: torch.Tensor, g_text_raw: torch.Tensor,
                        g_image_centered: torch.Tensor,
                        g_text_centered: torch.Tensor,
                        c_image: torch.Tensor, c_text: torch.Tensor,
                        valid: torch.Tensor | None = None,
                        training: bool = False,
                        center_window: int = 200,
                        shrink_pools=None,
                        shrink_raw_loss: bool = False):
    """OBDC 固定正交分块双通道 stop-grad 损失。返回 (loss_scalar, info_dict)。

    `shrink_pools=(image_pool, text_pool)` 可选；§2.2.283 CAS-BSP 时在训练中
    用原始私有输出与目标 p_m 更新两池的因果 OLS 幅度校准 buffer。
    `shrink_raw_loss=True`（§2.2.284 DC-BSP，仅 euclidean）：私有平方损失在
    `z` 还原出的 raw 私有坐标 `y_pr/s_det` 上计算（梯度不含输出缩放 s），
    前向 `z` 与固定目标评估仍使用 calibrated 私有输出。默认关闭。
    """
    z_zero = z_image.sum() * 0.0 + z_text.sum() * 0.0
    info = {"active": False, "valid_rows": 0}
    if head is None:
        return z_zero, info
    B = int(z_image.size(0))
    dev = z_image.device
    if valid is None:
        valid = torch.ones(B, dtype=torch.bool, device=dev)
    else:
        valid = valid.to(device=dev, dtype=torch.bool).reshape(-1)
    if valid.numel() != B:
        raise ValueError("OBDC valid mask 行数必须与输入 batch 一致")
    if not bool(valid.any()):
        return z_zero, info
    m = valid
    with torch.no_grad():
        s_i, s_t, p_i, p_t, mu_pr_i, mu_pr_t = head.compute_targets(
            g_image_raw, g_text_raw, c_image, c_text,
            g_image_centered, g_text_centered)
        s_i, s_t = s_i.detach(), s_t.detach()
        p_i, p_t = p_i.detach(), p_t.detach()
    y_sh_i = head.readout_shared_coords(z_image)
    y_sh_t = head.readout_shared_coords(z_text)
    y_pr_i = head.readout_private_coords(z_image)
    y_pr_t = head.readout_private_coords(z_text)
    to_z = lambda x: x.to(device=dev, dtype=torch.float32)
    if shrink_raw_loss:
        if head.loss_mode != "euclidean":
            raise ValueError(
                "raw_teacher_obdc_private_shrink_raw_loss=1 仅支持 "
                "loss_mode='euclidean'")
        if shrink_pools is None:
            raise ValueError(
                "raw_teacher_obdc_private_shrink_raw_loss=1 需要 "
                "shrink_pools")
        _pool_i_r, _pool_t_r = shrink_pools
        if (_pool_i_r is None or _pool_t_r is None
                or not getattr(_pool_i_r, "private_shrink", False)
                or not getattr(_pool_t_r, "private_shrink", False)):
            raise ValueError(
                "raw_teacher_obdc_private_shrink_raw_loss=1 需要两池启用 "
                "private_shrink")
        _s_r_i = float(_pool_i_r.private_scale.detach().to(
            device=y_pr_i.device, dtype=torch.float32).item())
        _s_r_t = float(_pool_t_r.private_scale.detach().to(
            device=y_pr_t.device, dtype=torch.float32).item())
        y_pr_raw_i = y_pr_i / max(_s_r_i, 1e-12)
        y_pr_raw_t = y_pr_t / max(_s_r_t, 1e-12)
    else:
        y_pr_raw_i = y_pr_i
        y_pr_raw_t = y_pr_t
    if head.loss_mode == "euclidean":
        # §2.2.280 E-OBDC：与 TGC-RTA 同量纲的等权欧氏 MSE，
        # 0.5*Σ_m ||z_m-z*_m||²/d = 0.5*Σ_m (||Δ_s||²+||Δ_p||²)/d；无 α/λ。
        dnorm = float(head.dim)
        def _block_euclid(y, target):
            diff = y[m] - to_z(target)[m]
            return diff.pow(2).sum(dim=-1).mean() / dnorm
        sh_i = _block_euclid(y_sh_i, s_i)
        sh_t = _block_euclid(y_sh_t, s_t)
        pr_cal_i = _block_euclid(y_pr_i, p_i)
        pr_cal_t = _block_euclid(y_pr_t, p_t)
        pr_i = _block_euclid(y_pr_raw_i, p_i) if shrink_raw_loss else pr_cal_i
        pr_t = _block_euclid(y_pr_raw_t, p_t) if shrink_raw_loss else pr_cal_t
        loss_i = sh_i + pr_i
        loss_t = sh_t + pr_t
    else:
        sh_i = normalized_channel_mse(y_sh_i[m], to_z(s_i)[m], head.alpha_sh_image)
        sh_t = normalized_channel_mse(y_sh_t[m], to_z(s_t)[m], head.alpha_sh_text)
        pr_i = normalized_channel_mse(y_pr_i[m], to_z(p_i)[m], head.alpha_pr_image)
        pr_t = normalized_channel_mse(y_pr_t[m], to_z(p_t)[m], head.alpha_pr_text)
        loss_i = sh_i + head.private_weight * pr_i
        loss_t = sh_t + head.private_weight * pr_t
    loss = 0.5 * (loss_i + loss_t)
    if training:
        if shrink_pools is not None:
            _pool_i, _pool_t = shrink_pools
            if getattr(_pool_i, 'private_shrink', False):
                _s_i = float(_pool_i.private_scale.detach().to(
                    device=y_pr_i.device, dtype=torch.float32).item())
                _raw_i = y_pr_i.detach().float() / max(_s_i, 1e-12)
                _pool_i.update_private_shrink(
                    _raw_i, p_i, valid=m, window=center_window)
            if getattr(_pool_t, 'private_shrink', False):
                _s_t = float(_pool_t.private_scale.detach().to(
                    device=y_pr_t.device, dtype=torch.float32).item())
                _raw_t = y_pr_t.detach().float() / max(_s_t, 1e-12)
                _pool_t.update_private_shrink(
                    _raw_t, p_t, valid=m, window=center_window)
        head.update_private_mean(mu_pr_i, mu_pr_t, m, center_window)
    with torch.no_grad():
        def _cos(a, b):
            return float(F.cosine_similarity(
                a[m].float(), b[m].float().to(a.device),
                dim=-1, eps=1e-12).mean())
        info = {
            "active": True,
            "valid_rows": int(m.sum().item()),
            "image_loss": float(loss_i.detach().mean()),
            "text_loss": float(loss_t.detach().mean()),
            "shared_image": float(sh_i.detach()),
            "shared_text": float(sh_t.detach()),
            "private_image": float(pr_i.detach()),
            "private_text": float(pr_t.detach()),
            "private_calibrated_image": (
                float(pr_cal_i.detach())
                if head.loss_mode == "euclidean"
                else float(pr_i.detach())),
            "private_calibrated_text": (
                float(pr_cal_t.detach())
                if head.loss_mode == "euclidean"
                else float(pr_t.detach())),
            "private_raw_image": (
                float(pr_i.detach())
                if head.loss_mode == "euclidean"
                else float(pr_i.detach())),
            "private_raw_text": (
                float(pr_t.detach())
                if head.loss_mode == "euclidean"
                else float(pr_t.detach())),
            "private_raw_loss_active": bool(shrink_raw_loss),
            "cos_shared_image": _cos(y_sh_i, s_i),
            "cos_shared_text": _cos(y_sh_t, s_t),
            "cos_private_image": _cos(y_pr_i, p_i),
            "cos_private_text": _cos(y_pr_t, p_t),
            "k_star": int(head.k_star),
            "private_dim": int(head.private_dim),
            "private_mean_count": int(head.private_mean_count.item()),
            "loss_mode": head.loss_mode,
        }
    if shrink_pools is not None:
        _pool_i, _pool_t = shrink_pools
        for _tag, _pool in (("image", _pool_i), ("text", _pool_t)):
            if getattr(_pool, "private_shrink", False):
                info[f"private_scale_{_tag}"] = float(
                    _pool.private_scale.detach().float().item())
                info[f"private_shrink_count_{_tag}"] = int(
                    _pool.private_shrink_count.item())
                info[f"private_shrink_P_{_tag}"] = float(
                    _pool.private_shrink_P.detach().float().item())
                info[f"private_shrink_C_{_tag}"] = float(
                    _pool.private_shrink_C.detach().float().item())
                info[f"private_shrink_T_{_tag}"] = float(
                    _pool.private_shrink_T.detach().float().item())
    return loss, info
