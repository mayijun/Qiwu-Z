"""动作条件转移 F_theta(z,a)（DEV §2.2.123 / G1；Lean DynamicsGauge.lean）。

F(z,a)=z+(A−I)z+Ba（linear）或 z+net([z, a_enc(a)])（mlp），两种形式在
初始化时都严格满足 F(z,a)=z：linear 的 A=I、B=0；mlp 的 net 末层零初始化。

动作是**共享的非内容条件**：它不进入 Z 内容，只决定转移。定帧依赖
R_k F(·,a)=F(·,a) R_k 对整族动作成立（§2.2.123 T1）；因此动作编码器必须
跨模态共享、F 必须冻结/版本化，不能与新模态前端联合训练。

默认不创建：只有 cfg.dynamics_gauge_enable=True 时由 MultimodalJEPA 构造。
本文件提供算子与一致性损失（DEV §2.2.123.1）：损失默认关闭，训练入口尚未接线。
"""

from __future__ import annotations

import torch
import torch.nn as nn


class ActionConditionedTransition(nn.Module):
    """共享动作条件转移；支持 [B,d] 与 [B,L,d]，动作可少一维自动广播。"""

    def __init__(self, dim: int, action_dim: int, kind: str = "linear",
                 hidden: int = 0) -> None:
        super().__init__()
        dim = int(dim)
        action_dim = int(action_dim)
        if dim <= 0:
            raise ValueError(f"dynamics: dim 必须 > 0，收到 {dim}")
        if action_dim <= 0:
            raise ValueError(
                f"dynamics: action_dim 必须 > 0，收到 {action_dim}；"
                "启用 dynamics_gauge 时必须提供动作维度")
        if kind not in ("linear", "mlp"):
            raise ValueError(
                f"dynamics: kind 必须是 'linear' 或 'mlp'，收到 {kind!r}")
        self.dim = dim
        self.action_dim = action_dim
        self.kind = kind
        self.hidden = int(hidden) if int(hidden) > 0 else 4 * dim

        # 动作归一化统计：默认恒等，训练脚本按数据 set_action_stats。
        self.register_buffer("action_mean", torch.zeros(action_dim))
        self.register_buffer("action_std", torch.ones(action_dim))

        if kind == "linear":
            self.A = nn.Linear(dim, dim, bias=False)
            with torch.no_grad():
                self.A.weight.copy_(torch.eye(dim))
            self.B = nn.Linear(action_dim, dim, bias=False)
            with torch.no_grad():
                self.B.weight.zero_()
        else:
            self.action_enc = nn.Sequential(
                nn.Linear(action_dim, self.hidden), nn.GELU(),
                nn.Linear(self.hidden, dim))
            self.net = nn.Sequential(
                nn.LayerNorm(2 * dim), nn.Linear(2 * dim, self.hidden),
                nn.GELU(), nn.Linear(self.hidden, dim))
            with torch.no_grad():
                self.net[-1].weight.zero_()
                self.net[-1].bias.zero_()

    @torch.no_grad()
    def set_action_stats(self, mean: torch.Tensor, std: torch.Tensor) -> None:
        """写入动作归一化统计（按 action_dim 校验）。"""
        mean = mean.detach().to(self.action_mean.device, self.action_mean.dtype)
        std = std.detach().to(self.action_std.device, self.action_std.dtype)
        if mean.shape != self.action_mean.shape or std.shape != self.action_std.shape:
            raise ValueError(
                f"dynamics: action stats 形状应为 {tuple(self.action_mean.shape)}，"
                f"收到 {tuple(mean.shape)} / {tuple(std.shape)}")
        self.action_mean.copy_(mean)
        self.action_std.copy_(std.clamp_min(1e-6))

    def forward(self, z: torch.Tensor, a: torch.Tensor) -> torch.Tensor:
        if z.shape[-1] != self.dim:
            raise ValueError(
                f"dynamics: z 最后一维应为 {self.dim}，收到 {z.shape[-1]}")
        if a.shape[-1] != self.action_dim:
            raise ValueError(
                f"dynamics: a 最后一维应为 {self.action_dim}，收到 {a.shape[-1]}")
        if a.dim() == z.dim() - 1:
            a = a.unsqueeze(-2)
        a = (a - self.action_mean) / self.action_std
        if self.kind == "linear":
            return self.A(z) + self.B(a)
        u = self.action_enc(a)
        if u.shape[:-1] != z.shape[:-1]:
            u = u.expand(*z.shape[:-1], u.shape[-1])
        return z + self.net(torch.cat([z, u], dim=-1))


def dynamics_consistency_loss(
    transition: ActionConditionedTransition,
    z: torch.Tensor,
    actions: torch.Tensor,
    *,
    horizon: int = 1,
    projector: torch.Tensor | None = None,
    freeze_transition: bool = True,
    min_action_rank: int = 1,
    tol: float = 1e-6,
) -> tuple[torch.Tensor, dict]:
    """动作条件一致性损失（DEV §2.2.123.1）。

    ``z`` 是新模态前端在一条轨迹上的输出 ``[B,T,d]``，``actions`` 是
    ``[B,T-1,m]`` 的 ``a_t``（作用于 ``t -> t+1``）。``horizon=1`` 为单步；
    ``H>1`` 只改变条件数，零集与单步相同（L1）：rollout 含 ``h=1`` 项，
    非负项之和为零当且仅当每项为零。

    ``projector`` 是 ``[d,d]`` 共享子空间行投影 ``M``，残差先乘 ``M``；
    ``None`` 为全空间。``M`` 秩不足会留下残余规范，纳入私有方向会把私有
    内容压成可预测分量（L4），因此调用方必须保证 ``M`` 有秩/能量下限。

    归一化按时间步与坐标取平均（``mean``，即每坐标 MSE），与
    $\\lVert\\cdot\\rVert^2$ 只差常数因子 ``d``，使 ``weight`` 不随维度漂移。

    ``freeze_transition=True`` 时若 ``F`` 仍有可训练参数就直接报错（L5），
    不静默 detach：联合训练会让 ``F`` 吸收相对帧。

    退化守卫（L3）：观测动作无激励，或 ``B`` 抹掉所有动作差异（含 ``B=0``
    与 MLP 恒等初始化）时，损失退化为时间平滑、常值前端即可塌缩到零。
    此时只返回与图相连的零和退化标志，不产生梯度。

    返回 ``(loss, info)``；``info`` 至少含 ``degenerate`` / ``terms`` /
    ``action_rank`` / ``image_rank`` / ``horizon`` / ``n_transitions``。
    """
    if z.dim() != 3:
        raise ValueError(f"dynamics: z 应为 [B,T,d]，收到 {tuple(z.shape)}")
    bsz, steps, dim = z.shape
    if dim != transition.dim:
        raise ValueError(
            f"dynamics: z 最后一维应为 {transition.dim}，收到 {dim}")
    if actions.dim() != 3 or actions.shape[0] != bsz or actions.shape[1] != steps - 1:
        raise ValueError(
            f"dynamics: actions 应为 [B,{steps - 1},m]，收到 {tuple(actions.shape)}")
    if actions.shape[-1] != transition.action_dim:
        raise ValueError(
            f"dynamics: actions 最后一维应为 {transition.action_dim}，"
            f"收到 {actions.shape[-1]}")
    horizon = int(horizon)
    if horizon < 1:
        raise ValueError(f"dynamics: horizon 必须 >= 1，收到 {horizon}")
    if steps < horizon + 1:
        raise ValueError(
            f"dynamics: 轨迹长度 {steps} 不足以做 horizon={horizon} 的 rollout"
            f"（至少需要 {horizon + 1} 步）")
    projector = None if projector is None else torch.as_tensor(projector)
    if projector is not None and tuple(projector.shape) != (dim, dim):
        raise ValueError(
            f"dynamics: projector 应为 [{dim},{dim}]，收到 {tuple(projector.shape)}")

    if freeze_transition:
        trainable = [name for name, p in transition.named_parameters() if p.requires_grad]
        if trainable:
            raise RuntimeError(
                "dynamics_consistency_loss: freeze_transition=True 但 F 仍有可训练参数 "
                f"{trainable[:4]}；联合训练会把相对帧吸收进 F（§2.2.123.1 L5）。"
                "请先 transition.requires_grad_(False)，或显式传 "
                "freeze_transition=False 训练 F。")

    # —— L3 退化守卫：动作激励与 B 的动作像 ——
    # 只做 [N,m] 的小 SVD（m=action_dim ≪ d）：rank(B·A_c) 等于 B 作用在 A_c
    # 行空间基上的秩，避免每步 O(N d^2) 的 [N,d] SVD。
    a_flat = actions.reshape(-1, actions.shape[-1])
    n_trans = a_flat.shape[0]
    if n_trans < 2:
        action_rank, image_rank = 0, 0
    else:
        centered = (a_flat - a_flat.mean(dim=0, keepdim=True)).detach()
        _, sv, vh = torch.linalg.svd(centered, full_matrices=False)
        if sv.numel() == 0 or float(sv[0]) <= 0.0:
            action_rank, image_rank = 0, 0
        else:
            keep = sv > sv[0] * max(centered.shape) * torch.finfo(sv.dtype).eps
            action_rank = int(keep.sum().item())
            if transition.kind == "linear":
                basis = vh[keep].transpose(0, 1)
                image = transition.B.weight.detach() @ basis
                image_rank = int(torch.linalg.matrix_rank(image).item())
            else:
                # 非线性没有显式 B：用反转动作序列探测 F 是否区分观测动作。
                with torch.no_grad():
                    z_flat = z[:, : steps - 1].reshape(n_trans, dim)
                    sens = (transition(z_flat, a_flat)
                            - transition(z_flat, actions.flip(1).reshape(n_trans, -1))
                            ).abs().max()
                image_rank = 1 if float(sens) > tol else 0
    if action_rank < int(min_action_rank) or image_rank == 0:
        info = {
            "degenerate": True,
            "loss": 0.0,
            "terms": [],
            "horizon": horizon,
            "action_rank": action_rank,
            "image_rank": image_rank,
            "n_transitions": n_trans,
            "frozen": bool(freeze_transition),
        }
        return z.sum() * 0.0, info

    terms = []
    for h in range(1, horizon + 1):
        pred = z[:, : steps - h]
        for k in range(h):
            pred = transition(pred, actions[:, k: steps - h + k])
        resid = pred - z[:, h:]
        if projector is not None:
            resid = resid @ projector.transpose(0, 1)
        terms.append(resid.pow(2).mean())
    loss = torch.stack(terms).mean()
    info = {
        "degenerate": False,
        "loss": float(loss.detach()),
        "terms": [float(t.detach()) for t in terms],
        "horizon": horizon,
        "action_rank": action_rank,
        "image_rank": image_rank,
        "n_transitions": n_trans,
        "frozen": bool(freeze_transition),
    }
    return loss, info
