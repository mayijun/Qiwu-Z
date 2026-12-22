"""DEV §2.2.278：BL-TCA 双通道目标（共享锚 + 同模态私有可预测项）。

实现边界（见 math/dev.md §2.2.278）：
- 共享通道目标 s_m = Q_k^T (g_m - μ_g)（TGC 因果窗口均值，stop-grad）；
  私有通道目标 p_m = μ_m^pr - \bar μ_m^pr（固定 C841 PGCT 算子私有阶段
  预测，私有因果窗口均值，stop-grad）。
- 两通道分别由独立参数化的连续线性读出头从共同 pooled Z 读出（无量化瓶颈）：
  shared_readout: d→k*（跨模态共享参数，初始化 Q_k^T，保持公共坐标对齐）；
  private_readout_{image,text}: d→d（模态独立，零初始化，初始零输出损失
  由单位迹校准方差归一为 1）。
- 损失按 C841 校准每模态每坐标目标方差 α 归一（单位迹尺度）：
  1/2 Σ_m [ E||y_sh-s||²/(k* α_sh) + λ_p E||y_pr-p||²/(d α_pr) ]。
- 所有目标/算子/basis/方差常量均在 no_grad 下，只有读出头与 encoder 路径
  接收梯度；B=1/g=1 良定义，无 batch 统计/队列。
- TGC 教师均值 buffer 复用 model.rta_target_mean_*；私有目标均值 buffer
  持久化在 BLTCAHead 中（private_mean_*），随 checkpoint 保存与恢复。
"""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import torch
import torch.nn as nn
import torch.nn.functional as F

from .pgct import PGCTOperator

BLTCA_BASIS_SCHEMA = "jepa-bltca-basis/v1"


def load_bltca_basis_file(path: str, dim: int | None = None):
    """加载并校验冻结 BL-TCA 公共正交基文件（§2.2.278）。

    返回 (Q, k_star)，Q 形状为 (dim, >=k_star) 且列近似正交归一。
    """
    p = Path(path)
    if not p.exists():
        raise FileNotFoundError(f"raw_teacher_bltca_basis 不存在: {path}")
    obj = torch.load(p, map_location="cpu", weights_only=False)
    if not isinstance(obj, dict):
        raise ValueError("BL-TCA basis 文件必须为 dict")
    if str(obj.get("schema", "")) != BLTCA_BASIS_SCHEMA:
        raise ValueError(
            f"BL-TCA basis schema 必须为 {BLTCA_BASIS_SCHEMA}，实际 {obj.get('schema')}")
    Q = obj.get("Q")
    if not isinstance(Q, torch.Tensor):
        raise ValueError("BL-TCA basis 缺少张量 Q")
    Q = Q.float()
    if Q.ndim != 2:
        raise ValueError(f"BL-TCA Q 必须为二维，实际 {tuple(Q.shape)}")
    file_dim = int(obj.get("dim", Q.shape[0]) or 0)
    if dim is not None and file_dim != int(dim):
        raise ValueError(
            f"BL-TCA basis dim={file_dim} 与模型 dim={int(dim)} 不一致")
    if dim is None:
        dim = file_dim
    if dim < 1:
        raise ValueError("BL-TCA basis dim 必须 >=1")
    if Q.shape[0] != int(dim):
        raise ValueError(
            f"BL-TCA Q 行数必须为 dim={int(dim)}，实际 {Q.shape[0]}")
    if Q.shape[1] < int(dim):
        raise ValueError(
            f"BL-TCA Q 列数必须 >= dim={int(dim)}，实际 {Q.shape[1]}")
    if not torch.isfinite(Q).all():
        raise ValueError("BL-TCA Q 必须有限")
    k_star = int(obj.get("k_star", 0) or 0)
    if k_star < 1 or k_star > Q.shape[1]:
        raise ValueError(f"BL-TCA k_star 必须在 [1,{Q.shape[1]}]，实际 {k_star}")
    gram = Q.t() @ Q
    eye = torch.eye(Q.shape[1], dtype=Q.dtype)
    if not torch.isfinite(gram).all() or not torch.allclose(gram, eye, atol=1e-4):
        err = float((gram - eye).abs().max()) if torch.isfinite(gram).all() else float("inf")
        raise ValueError(f"BL-TCA Q 列必须近似正交归一，Q^TQ 误差 {err:.6g}")
    return Q.contiguous(), k_star


def normalized_channel_mse(y: torch.Tensor, target: torch.Tensor,
                           alpha: float) -> torch.Tensor:
    """单位迹归一化通道损失：E||y-target||²/(D*α) = mean_ij (y-target)²/α。

    与揭露公式一致；α 为目标每坐标方差（校准常量，非样本方差）。
    """
    a = float(alpha)
    if not torch.isfinite(torch.tensor(a)) or a <= 0.0:
        raise ValueError("BL-TCA alpha 必须为有限正数")
    return ((y.float() - target.float()).pow(2).mean(dim=-1) / a).mean()


class BLTCAHead(nn.Module):
    """固定公共基 + 双通道线性读出头 + 冻结 PGCT 固定算子 + 私有均值 buffer。"""

    def __init__(self, cfg):
        super().__init__()
        self.dim = int(cfg.dim)
        basis_path = str(getattr(cfg, "raw_teacher_bltca_basis", "") or "")
        if not basis_path:
            raise ValueError("BL-TCA 需要 raw_teacher_bltca_basis 非空")
        Q, k_star = load_bltca_basis_file(basis_path, self.dim)
        self.k_star = int(k_star)
        # 固定基非持久 buffer：d×k*，从文件重建，不写入 checkpoint。
        self.register_buffer("basis_Q", Q[:, :self.k_star].contiguous(),
                             persistent=False)
        op_path = str(getattr(cfg, "raw_teacher_bltca_operator", "") or "")
        if not op_path:
            raise ValueError("BL-TCA 需要 raw_teacher_bltca_operator 非空")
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
            raise ValueError("BL-TCA 固定 PGCT 算子未 ready")
        self.private_weight = float(
            getattr(cfg, "raw_teacher_bltca_private_weight", 1.0))
        self.alpha_sh_image = float(
            getattr(cfg, "raw_teacher_bltca_alpha_sh_image", 1.0))
        self.alpha_sh_text = float(
            getattr(cfg, "raw_teacher_bltca_alpha_sh_text", 1.0))
        self.alpha_pr_image = float(
            getattr(cfg, "raw_teacher_bltca_alpha_pr_image", 1.0))
        self.alpha_pr_text = float(
            getattr(cfg, "raw_teacher_bltca_alpha_pr_text", 1.0))
        for _name in ("alpha_sh_image", "alpha_sh_text",
                      "alpha_pr_image", "alpha_pr_text"):
            _v = float(getattr(self, _name))
            if not torch.isfinite(torch.tensor(_v)) or _v <= 0.0:
                raise ValueError(f"BL-TCA {_name} 必须为有限正数")
        if not torch.isfinite(torch.tensor(self.private_weight)) \
                or self.private_weight <= 0.0:
            raise ValueError("BL-TCA private_weight 必须为有限正数")

        # 独立通道读出头：共享通道跨模态共用同一线性读出（目标 s_m 在同一
        # 公共坐标），私有通道按模态独立；无 bias，目标已中心化。
        self.shared_readout = nn.Linear(self.dim, self.k_star, bias=False)
        with torch.no_grad():
            # Q_k^T 初始化：在已对齐 Z 上直接读出公共子空间坐标。
            self.shared_readout.weight.copy_(Q[:, :self.k_star].t())
        self.private_readout_image = nn.Linear(self.dim, self.dim, bias=False)
        self.private_readout_text = nn.Linear(self.dim, self.dim, bias=False)
        nn.init.zeros_(self.private_readout_image.weight)
        nn.init.zeros_(self.private_readout_text.weight)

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

    def readout_shared(self, z: torch.Tensor) -> torch.Tensor:
        return F.linear(z.float(), self.shared_readout.weight.float())

    def readout_private(self, modality: str, z: torch.Tensor) -> torch.Tensor:
        if modality == "image":
            head = self.private_readout_image
        elif modality == "text":
            head = self.private_readout_text
        else:
            raise ValueError(f"未知 BL-TCA 模态 {modality}")
        return F.linear(z.float(), head.weight.float())

    @torch.no_grad()
    def compute_targets(self, g_image_raw: torch.Tensor, g_text_raw: torch.Tensor,
                        c_image: torch.Tensor, c_text: torch.Tensor,
                        g_image_centered: torch.Tensor,
                        g_text_centered: torch.Tensor):
        """计算 stop-grad 双通道目标 (s_i,s_t,p_i,p_t,mu_pr_i,mu_pr_t)。"""
        s_i = g_image_centered.float() @ self.basis_Q.float()
        s_t = g_text_centered.float() @ self.basis_Q.float()
        _, _, mu_pr_i, _, _ = self.operator.predict(
            "image", g_text_raw.float(), c_image.float())
        _, _, mu_pr_t, _, _ = self.operator.predict(
            "text", g_image_raw.float(), c_text.float())
        mu_pr_i = mu_pr_i.float()
        mu_pr_t = mu_pr_t.float()
        p_i = mu_pr_i - self.private_mean_image.float().reshape(1, -1)
        p_t = mu_pr_t - self.private_mean_text.float().reshape(1, -1)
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


def bltca_loss_from_head(head: BLTCAHead | None,
                         z_image: torch.Tensor, z_text: torch.Tensor,
                         g_image_raw: torch.Tensor, g_text_raw: torch.Tensor,
                         g_image_centered: torch.Tensor,
                         g_text_centered: torch.Tensor,
                         c_image: torch.Tensor, c_text: torch.Tensor,
                         valid: torch.Tensor | None = None,
                         training: bool = False,
                         center_window: int = 200):
    """BL-TCA 双通道 stop-grad 损失。返回 (loss_scalar, info_dict)。"""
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
        raise ValueError("BL-TCA valid mask 行数必须与输入 batch 一致")
    if not bool(valid.any()):
        return z_zero, info
    m = valid
    with torch.no_grad():
        s_i, s_t, p_i, p_t, mu_pr_i, mu_pr_t = head.compute_targets(
            g_image_raw, g_text_raw, c_image, c_text,
            g_image_centered, g_text_centered)
        s_i, s_t = s_i.detach(), s_t.detach()
        p_i, p_t = p_i.detach(), p_t.detach()
    y_sh_i = head.readout_shared(z_image)
    y_sh_t = head.readout_shared(z_text)
    y_pr_i = head.readout_private("image", z_image)
    y_pr_t = head.readout_private("text", z_text)
    to_z = lambda x: x.to(device=dev, dtype=torch.float32)
    sh_i = normalized_channel_mse(y_sh_i[m], to_z(s_i)[m], head.alpha_sh_image)
    sh_t = normalized_channel_mse(y_sh_t[m], to_z(s_t)[m], head.alpha_sh_text)
    pr_i = normalized_channel_mse(y_pr_i[m], to_z(p_i)[m], head.alpha_pr_image)
    pr_t = normalized_channel_mse(y_pr_t[m], to_z(p_t)[m], head.alpha_pr_text)
    loss_i = sh_i + head.private_weight * pr_i
    loss_t = sh_t + head.private_weight * pr_t
    loss = 0.5 * (loss_i + loss_t)
    if training:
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
            "cos_shared_image": _cos(y_sh_i, s_i),
            "cos_shared_text": _cos(y_sh_t, s_t),
            "cos_private_image": _cos(y_pr_i, p_i),
            "cos_private_text": _cos(y_pr_t, p_t),
            "k_star": int(head.k_star),
            "private_mean_count": int(head.private_mean_count.item()),
        }
    return loss, info
