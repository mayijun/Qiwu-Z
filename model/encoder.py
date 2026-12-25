"""编码器：图像 / 文本 → 共享潜空间 Z（math.md §2）。

E^I 与 E^T 各自把模态编译进同一个连续潜空间 Z = [B, L, d]，并支持掩码输入
（图像换 mask_token、文本换 mask_id），供 JEPA 潜预测使用。
"""

import logging
import math

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint

from model.spectral_floor import spectral_floor


def _from_pretrained_no_kernels(cls, model_name):
    """transformers v5 支持 use_kernels=False；4.x 没有该参数（也不走 hub kernel）。

    训练不应依赖联网/信任校验，v5 下显式关闭 hub kernel；4.x 直接退回默认加载，
    两条路径的权重与数值等价，只是 API 有无该关键字不同。
    """
    try:
        return cls.from_pretrained(model_name, use_kernels=False)
    except TypeError:
        return cls.from_pretrained(model_name)

from .psco import associative_scan
from .scan import get_mamba_selective_scan
from .head_geometry import (
    DenseResidualHead, JLResidualHead, LowRankJLHead, RunningTokenStandardizer)

log = logging.getLogger(__name__)


def content_position_ids(valid):
    """有效内容的排他序号 q[b,l]=#{k<l: valid[b,k]}（math/dev.md §2.2.14.22）。

    ``valid`` 为 bool ``[B,L]``。pad 槽统一返回 0，避免 cumsum-1 在首位产生 -1；
    这些位置不参与有效内容的位置编码。mask token 必须仍标为 valid。
    """
    valid = valid.to(dtype=torch.bool)
    q = valid.to(dtype=torch.long).cumsum(dim=1) - 1
    return torch.where(valid, q.clamp_min(0), torch.zeros_like(q))


def masked_token_mean(x, valid):
    """沿 token 维做有效位均值；全 pad 行返回与 x 同 dtype 的零向量。"""
    weights = valid.unsqueeze(-1).to(dtype=x.dtype)
    return (x * weights).sum(dim=1) / weights.sum(dim=1).clamp_min(1.0)


def dct_orthonormal_frame(dim, rank):
    """DEV §2.2.297 MT-LRA：固定 DCT-II 非零模式列正交帧 A [dim, rank]。

    A[:,k] = sqrt(2/dim) * cos(pi * (h+0.5) * (k+1) / dim)，k=0..rank-1；
    列正交（A^T A = I），不消耗 RNG，不进入 state_dict（非持久 buffer）。
    """
    dim = int(dim)
    rank = int(rank)
    if not (1 <= rank < dim):
        raise ValueError(f"MT-LRA rank 必须满足 1 <= rank < dim，得到 rank={rank}, dim={dim}")
    h = torch.arange(dim, dtype=torch.float64)
    k = torch.arange(1, rank + 1, dtype=torch.float64)
    frame = math.sqrt(2.0 / dim) * torch.cos(
        math.pi * (h[:, None] + 0.5) * k[None, :] / dim)
    return frame.to(torch.float32).contiguous()


class ImageConnectorTokenAdapter(nn.Module):
    """DEV §2.2.297 MT-LRA：冻结图像连接器 token 输出的零均值低秩残差。

    输入 tower token u_t [B,L,D]、冻结 connector 输出 p_t [B,L,H]；
    逐样本中心化 u~_t = u_t - mean_t(u_t)，Delta p_t = A B u~_t，
    p'_t = p_t + Delta p_t。A 固定正交（非持久 buffer），B 零初始化且是
    唯一新增可训练参数；B=0 时前向/旧参数梯度逐位保持旧路径。
    仅用于 image_frontend=siglip2；T2 均值保持仅在连接器输出层成立，
    下游冻结前端/core 的非线性混合不由本模块保证。
    """
    def __init__(self, hidden_dim, tower_dim, rank):
        super().__init__()
        self.hidden_dim = int(hidden_dim)
        self.tower_dim = int(tower_dim)
        self.rank = int(rank)
        self.register_buffer(
            "A", dct_orthonormal_frame(self.hidden_dim, self.rank), persistent=False)
        self.B = nn.Parameter(torch.zeros(self.rank, self.tower_dim))

    def forward(self, tokens, tower_feat):
        if tokens.ndim != 3 or tower_feat is None or tower_feat.ndim != 3:
            raise ValueError("MT-LRA 需要 tokens [B,L,H] 与 tower_feat [B,L,D]")
        if tokens.shape[:2] != tower_feat.shape[:2]:
            raise ValueError(
                f"MT-LRA tokens/tower_feat token 维不匹配: {tuple(tokens.shape)} vs "
                f"{tuple(tower_feat.shape)}")
        if int(tower_feat.shape[-1]) != self.tower_dim:
            raise ValueError(
                f"MT-LRA tower_feat dim {tower_feat.shape[-1]} != {self.tower_dim}")
        if tokens.shape[-1] != self.hidden_dim:
            raise ValueError(
                f"MT-LRA tokens dim {tokens.shape[-1]} != {self.hidden_dim}")
        compute_dtype = (
            torch.float32 if tokens.dtype in (torch.float16, torch.bfloat16)
            else tokens.dtype)
        A = self.A.to(device=tokens.device, dtype=compute_dtype)
        B = self.B.to(dtype=compute_dtype)
        u = tower_feat.to(dtype=compute_dtype)
        uc = u - u.mean(dim=1, keepdim=True)
        coeff = F.linear(uc, B)          # [B,L,r]
        delta = F.linear(coeff, A)        # [B,L,H]：A [H,r] 作为 out×in 权重
        return tokens + delta.to(dtype=tokens.dtype)


def _pooled_protect_matrix(path, side, rank, dim, mode="head"):
    """构造行向量前向使用的斜投影 ``R``（``[dim, dim]``）。

    令 ``Ux = D_x^{-1}U``、``Uy = D_yU``、``M = Ux^T Uy``。两种口径均幂等，
    且 ``z = xR + y(I-R)``：

    - ``head``：``R = Ux M^{-T} Uy^T``，故 ``zUx = xUx``，保护标准化
      head 读出泛函；对应 DEV §2.2.163 列向量公式的转置。
    - ``core``：``R = Uy M^{-1} Ux^T``，故 ``zUy = xUy``；这是
      2026-12-16 已跑训练臂的旧实现，不保护 ``Ux``。

    npz 需要 ``{side}_basis``（[dim, k]）、``{side}_std_head``、
    ``{side}_std_core``（各 [dim]，标定行上的逐维 std）。
    """
    z = np.load(path)
    keys = (f"{side}_basis", f"{side}_std_head", f"{side}_std_core")
    missing = [k for k in keys if k not in z]
    if missing:
        raise ValueError(f"{path} 缺少 {missing}（现有：{list(z.keys())}）")
    u = torch.from_numpy(np.asarray(z[f"{side}_basis"])).float()
    sx = torch.from_numpy(np.asarray(z[f"{side}_std_head"])).float().clamp_min(1e-6)
    sy = torch.from_numpy(np.asarray(z[f"{side}_std_core"])).float().clamp_min(1e-6)
    if u.dim() != 2 or int(u.size(0)) != int(dim):
        raise ValueError(f"{side}_basis 形状 {tuple(u.shape)} 与 dim={dim} 不符")
    if int(u.size(1)) < int(rank):
        raise ValueError(f"{side}_basis 列数 {u.size(1)} < pooled_protect_rank={rank}")
    if int(sx.numel()) != int(dim) or int(sy.numel()) != int(dim):
        raise ValueError(f"{side}_std_* 长度必须等于 dim={dim}")
    u = u[:, :int(rank)]
    ux = u / sx.unsqueeze(1)
    uy = u * sy.unsqueeze(1)
    m_inv = torch.linalg.inv(ux.t() @ uy)
    if mode == "head":
        return (ux @ m_inv.t() @ uy.t()).contiguous()
    if mode == "core":
        return (uy @ m_inv @ ux.t()).contiguous()
    raise ValueError(f"未知 pooled_protect_mode={mode!r}（只支持 head|core）")


def _pooled_protect_split(z_head, z_core, a):
    """``A z_head + (I - A) z_core``；``a`` 为 None 时逐位返回 ``z_core``。"""
    if a is None:
        return z_core
    a = a.to(dtype=z_core.dtype)
    return z_head @ a + z_core - z_core @ a


def protected_readout_basis(a, rank):
    """从行算子 ``A`` 提取被保护读出泛函的标准正交行 ``Q``。

    ``mode=head`` 时 ``A=Ux M^{-T} Uy^T`` 满足 ``A Ux=Ux``，其列空间就是
    ``span(Ux)``；``mode=core`` 时对应 ``Uy``。取 A 的**左**奇异向量作为
    Q 的行。两种情形都只需保持 ``Q @ weight`` 与 ``bias @ Q.T``，
    无需假设 ``Q`` 是前 k 个物理输出坐标。

    返回 ``[k, dim]`` 的 fp32 矩阵。SVD 只在安装/恢复约束时执行一次，
    不进入训练前向；秩不足或数值非有限时 fail-closed。
    """
    k = int(rank)
    if k <= 0:
        raise ValueError("protected_readout_basis 需要 rank>0")
    matrix = a.detach().float().cpu()
    if matrix.dim() != 2 or matrix.size(0) != matrix.size(1):
        raise ValueError(f"保护算子必须为方阵，实际 {tuple(matrix.shape)}")
    if k > int(matrix.size(0)):
        raise ValueError(f"rank={k} 超过 dim={int(matrix.size(0))}")
    try:
        u, s, _vh = torch.linalg.svd(matrix, full_matrices=False)
    except RuntimeError as exc:
        raise ValueError(f"保护算子 SVD 失败：{exc}") from exc
    if not torch.isfinite(s).all():
        raise ValueError("保护算子含非有限奇异值")
    # A 的秩应为 k；相对阈值只用于吸收 fp32 求逆/矩阵乘误差，不接受退化基。
    threshold = max(float(s[0].item()) * 1e-4, 1e-8)
    numerical_rank = int((s > threshold).sum().item())
    if numerical_rank != k:
        raise ValueError(
            f"保护算子数值秩必须恰为 k={k}，实际 {numerical_rank} "
            f"个奇异值 > {threshold:.3e}；拒绝静默丢失额外方向或接受退化基")
    # A 不一定对称：非零左奇异向量张成其列空间（A 的像），即受保护泛函空间。
    q = u[:, :k].t().contiguous()
    gram = q @ q.t()
    if not torch.allclose(gram, torch.eye(k), atol=2e-4, rtol=0.0):
        raise ValueError("保护基正交化失败")
    return q


def _sdpa_key_mask(valid):
    """返回 SDPA bool key mask ``[B,1,1,L]``，True=允许注意。

    全 pad 行没有任何有效 query；为避免全 False 行触发 softmax NaN，这些行临时
    允许全部 key，保证有限输出。其 pool/损失会再按 ``has_valid`` 置零或排除，
    因此该回退不会成为有效内容的注意力依据。
    """
    valid = valid.to(dtype=torch.bool)
    has_valid = valid.any(dim=1, keepdim=True)
    safe_valid = torch.where(has_valid, valid, torch.ones_like(valid))
    return safe_valid.unsqueeze(1).unsqueeze(1)


def _ckpt(fn, *args, enabled, training):
    """梯度检查点（显存优化）：训练且开启时重计算该层，省激活显存；否则直接前向。

    仅在线（grad enabled）路径做检查点；target 编码器在 no_grad 下（stop-gradient），
    输入不 requires_grad，use_reentrant=False 会报错，故用 is_grad_enabled 跳过。
    """
    if enabled and training and torch.is_grad_enabled():
        return checkpoint(fn, *args, use_reentrant=False)
    return fn(*args)


class ScalarRMSNorm(nn.Module):
    """标量增益 RMSNorm（DEV §2.2.119 (10r)，Lean `ScalarFrameTrunk`）。

    与 ``nn.LayerNorm`` 的差别是**没有逐维 gain/bias**：RMS 只依赖范数，归一化
    后的向量与正交帧交换；带 ``eps>0`` 与标量 gain 的版本分别由 Lean
    ``ScalarFrameTrunk.rms_norm_eps_covariant`` / ``scalar_gain_covariant`` 覆盖。
    LayerNorm 的去均值/方差归一化本身已不与一般正交帧交换（Lean
    ``layer_norm_not_covariant`` 2 维见证），逐维 affine 亦不交换。
    """

    def __init__(self, dim, eps=1e-6, learnable_gain=True):
        super().__init__()
        self.dim = int(dim)
        self.eps = float(eps)
        self.weight = nn.Parameter(torch.ones(())) if learnable_gain else None

    def extra_repr(self):
        return f"dim={self.dim}, eps={self.eps}, scalar_gain={self.weight is not None}"

    def forward(self, x):
        xf = x.float()
        rms = xf.pow(2).mean(dim=-1, keepdim=True).add(self.eps).rsqrt()
        y = xf * rms
        if self.weight is not None:
            y = y * self.weight.float()
        return y.to(x.dtype)


class PerDimRMSNorm(nn.Module):
    """逐维 gain RMSNorm（主流 LLM 的 RMSNorm；DEV §2.2.302，无中心化、无 bias）。

    ``y = x / sqrt(mean(x²)+eps) * γ``，``γ∈R^d`` 初值 1。相比
    ``ScalarRMSNorm`` 增加逐通道尺度校准能力，但不再与一般正交帧交换
    （Lean ``ScalarFrameTrunk.per_dim_rms_not_covariant`` 2 维见证）；与
    ``nn.LayerNorm`` 的区别是保留均值方向、无 bias。计算在 fp32 做 RMS 缩放
    与 gain 乘法，再转回输入 dtype；仅逐 token 统计，B=1 无 batch 依赖。
    """

    def __init__(self, dim, eps=1e-6):
        super().__init__()
        self.dim = int(dim)
        self.eps = float(eps)
        self.weight = nn.Parameter(torch.ones(dim))

    def extra_repr(self):
        return f"dim={self.dim}, eps={self.eps}, per_dim_gain=True"

    def forward(self, x):
        xf = x.float()
        rms = xf.pow(2).mean(dim=-1, keepdim=True).add(self.eps).rsqrt()
        y = xf * rms * self.weight.float()
        return y.to(x.dtype)


class SemanticAttentionPool(nn.Module):
    """§2.2.227 SAP：冻结塔原始 hidden token 上的可学习单查询注意力池化。

    输入 ``feat [B, L, D]``（图像 patch / 文本 no-mask hidden），输出 ``[B, dim]``
    语义池化 token；无 value projection，训练参数只有 query 与线性 head。
    softmax 权重在 fp32 计算，加权和在输入 dtype 下进行，避免 bf16 溢出。
    """

    def __init__(self, tower_dim, dim, block_split=False, block_split_basis="",
                 block_split_private_shrink=False, block_split_shrink_warmup=40):
        super().__init__()
        self.tower_dim = int(tower_dim)
        self.dim = int(dim)
        self.block_split = bool(block_split)
        self.private_shrink = bool(block_split_private_shrink)
        if self.private_shrink and not self.block_split:
            raise ValueError("semantic_pool private_shrink 需要 block_split=True")
        self.private_shrink_warmup = int(block_split_shrink_warmup)
        if self.private_shrink_warmup < 0:
            raise ValueError("semantic_pool shrink warmup 必须 >=0")
        if self.block_split:
            if not block_split_basis:
                raise ValueError("semantic_pool block_split 需要 block_split_basis 路径")
            from model.optin.obdc import load_obdc_basis_file
            Qs, Qp, k_star = load_obdc_basis_file(block_split_basis, self.dim)
            self.block_k_star = int(k_star)
            self.block_private_dim = int(self.dim - self.block_k_star)
            self.register_buffer("block_basis_Qs", Qs.contiguous(), persistent=False)
            self.register_buffer("block_basis_Qp", Qp.contiguous(), persistent=False)
            self.query_shared = nn.Parameter(
                torch.randn(self.tower_dim) / math.sqrt(self.tower_dim))
            self.query_private = nn.Parameter(
                torch.randn(self.tower_dim) / math.sqrt(self.tower_dim))
            self.head_shared = nn.Linear(self.tower_dim, self.block_k_star)
            self.head_private = nn.Linear(self.tower_dim, self.block_private_dim)
            for head in (self.head_shared, self.head_private):
                nn.init.normal_(head.weight, mean=0.0, std=0.02)
                nn.init.zeros_(head.bias)
            if self.private_shrink:
                # §2.2.283 CAS-BSP：私有块幅度与训练因果 OLS 统计（持久 buffer）。
                self.register_buffer(
                    "private_scale", torch.ones((), dtype=torch.float32),
                    persistent=True)
                self.register_buffer(
                    "private_shrink_P", torch.zeros((), dtype=torch.float32),
                    persistent=True)
                self.register_buffer(
                    "private_shrink_C", torch.zeros((), dtype=torch.float32),
                    persistent=True)
                self.register_buffer(
                    "private_shrink_T", torch.zeros((), dtype=torch.float32),
                    persistent=True)
                self.register_buffer(
                    "private_shrink_count", torch.zeros((), dtype=torch.long),
                    persistent=True)
        else:
            self.query = nn.Parameter(torch.randn(self.tower_dim) / math.sqrt(self.tower_dim))
            self.head = nn.Linear(self.tower_dim, self.dim)
            nn.init.normal_(self.head.weight, mean=0.0, std=0.02)
            nn.init.zeros_(self.head.bias)

    def _pool(self, feat, query, mask=None):
        scores = torch.matmul(feat.float(), query.float()) / math.sqrt(self.tower_dim)
        if mask is not None:
            m = mask.to(device=feat.device, dtype=torch.bool)
            if tuple(m.shape) != tuple(scores.shape):
                raise ValueError(
                    f"semantic_pool mask 形状 {tuple(m.shape)} 必须与 scores {tuple(scores.shape)} 一致")
            # 空 content 行回退到全部位置，避免 0/0；非空行严格只在 mask=True 的 token 上归一化。
            row_has = m.any(dim=1, keepdim=True)
            m = torch.where(row_has, m, torch.ones_like(m))
            scores = scores.masked_fill(~m, float("-inf"))
        attn = torch.softmax(scores, dim=1).to(dtype=feat.dtype)
        return torch.sum(attn.unsqueeze(-1) * feat, dim=1)

    def forward(self, feat, mask=None):
        if feat.ndim != 3:
            raise ValueError(f"semantic_pool 需要 [B,L,D] hidden，实际 {tuple(feat.shape)}")
        if feat.shape[1] <= 0:
            raise ValueError("semantic_pool 需要非空 token 序列")
        if not self.block_split:
            pooled = self._pool(feat, self.query, mask)
            return self.head(pooled)
        pooled_s = self._pool(feat, self.query_shared, mask)
        pooled_p = self._pool(feat, self.query_private, mask)
        y_s = self.head_shared(pooled_s)
        y_p = self.head_private(pooled_p)
        if self.private_shrink:
            # clone：buffer 会在同一训练步的 loss 内在线更新；前向/反向必须
            # 使用更新前的标量快照，避免 autograd 版本冲突。
            scale = self.private_scale.detach().to(
                device=y_p.device, dtype=y_p.dtype).clone()
            y_p = y_p * scale
        z = (F.linear(y_s.float(), self.block_basis_Qs.float())
             + F.linear(y_p.float(), self.block_basis_Qp.float()))
        return z.to(dtype=y_s.dtype)

    @torch.no_grad()
    def update_private_shrink(self, raw_private, target_private,
                              valid=None, window=200):
        """§2.2.283 CAS-BSP：用训练目标与原始私有输出的因果统计更新 s_m。

        `raw_private`/`target_private` 形状 [B, d-k*]，已由调用方对齐有效行；
        `P=mean||raw||²/d`、`C=mean(raw·target)/d`、`T=mean||target||²/d`，
        窗口平均同 `private_mean`（每调用一步，beta=1/min(n,window)）。
        热身 `private_shrink_warmup` 次调用内保持 s=1；随后
        s=clip(C/(P+eps), 1e-3, 1)。全程 stop-grad，不写参数梯度。
        """
        if not self.private_shrink:
            return
        raw = raw_private.detach().float()
        tgt = target_private.detach().float().to(device=raw.device)
        if raw.ndim != 2 or tgt.ndim != 2 or raw.shape != tgt.shape:
            raise ValueError(
                f"private_shrink 形状不一致: raw={tuple(raw.shape)}, "
                f"target={tuple(tgt.shape)}")
        if raw.shape[-1] != self.block_private_dim:
            raise ValueError(
                f"private_shrink 末维需为 {self.block_private_dim}，"
                f"实际 {raw.shape[-1]}")
        if valid is not None:
            m = valid.to(device=raw.device, dtype=torch.bool).reshape(-1)
            if m.numel() != raw.shape[0]:
                raise ValueError("private_shrink valid 行数不匹配")
            if not bool(m.any()):
                return
            raw = raw[m]
            tgt = tgt[m]
        if raw.shape[0] == 0:
            return
        d = float(self.dim)
        p_b = float(raw.pow(2).sum(dim=-1).mean().item() / d)
        c_b = float((raw * tgt).sum(dim=-1).mean().item() / d)
        t_b = float(tgt.pow(2).sum(dim=-1).mean().item() / d)
        if not (math.isfinite(p_b) and math.isfinite(c_b) and math.isfinite(t_b)):
            return
        n = int(self.private_shrink_count.item()) + 1
        win = max(1, int(window))
        beta = 1.0 / float(min(n, win))
        if n <= 1:
            self.private_shrink_P.fill_(p_b)
            self.private_shrink_C.fill_(c_b)
            self.private_shrink_T.fill_(t_b)
        else:
            self.private_shrink_P.mul_(1.0 - beta).add_(p_b, alpha=beta)
            self.private_shrink_C.mul_(1.0 - beta).add_(c_b, alpha=beta)
            self.private_shrink_T.mul_(1.0 - beta).add_(t_b, alpha=beta)
        self.private_shrink_count.fill_(n)
        if n <= self.private_shrink_warmup:
            self.private_scale.fill_(1.0)
            return
        p_ema = float(self.private_shrink_P.item())
        c_ema = float(self.private_shrink_C.item())
        raw_scale = c_ema / (p_ema + 1e-12)
        if not math.isfinite(raw_scale):
            return
        s_new = min(1.0, max(1e-3, raw_scale))
        self.private_scale.fill_(s_new)


def _make_norm(dim, kind="layernorm", eps=1e-6):
    """按 ``norm_kind`` 创建主干归一化；默认 LayerNorm（逐位旧路径）。"""
    kind = str(kind or "layernorm")
    if kind == "layernorm":
        return nn.LayerNorm(dim)
    if kind == "scalar_rms":
        return ScalarRMSNorm(dim, eps=eps)
    if kind == "rms":
        return PerDimRMSNorm(dim, eps=eps)
    raise ValueError(f"norm_kind 只支持 layernorm|scalar_rms|rms，实际 {kind}")


class ScalarEMABlock(nn.Module):
    """逐 token 标量门控 EMA 分支（DEV §2.2.119 (10r)）。

    门控 ``a_t = sigmoid(alpha · ‖x_t‖/√d + beta)`` 只依赖范数（旋转不变量），
    状态 ``s_t = a_t · s_{t-1} + (1-a_t) · x_t`` 因此与正交帧交换
    （Lean `ScalarFrameTrunk.ema_covariant`）。它替代 SSM 的“几何衰减 + 长程混合”
    角色，但只有单一记忆时标、无逐通道选择性；这是换掉 SSM 的容量代价。
    """

    def __init__(self, dim, mlp_ratio=4.0, residual_scale=1.0,
                 norm_kind="scalar_rms"):
        super().__init__()
        self.log_alpha = nn.Parameter(torch.zeros(()))
        self.bias = nn.Parameter(torch.zeros(()))
        self.norm = _make_norm(dim, norm_kind)
        hidden = int(dim * mlp_ratio)
        self.mlp = nn.Sequential(nn.Linear(dim, hidden), nn.GELU(), nn.Linear(hidden, dim))
        _rescale_residual(self.mlp[-1], residual_scale)

    def forward(self, x, valid=None):
        d = int(x.size(-1))
        rms = x.float().pow(2).mean(dim=-1, keepdim=True).sqrt()
        gate = torch.sigmoid(
            self.log_alpha.float() * rms / math.sqrt(d) + self.bias.float()).to(x.dtype)
        if valid is not None:
            keep = valid.unsqueeze(-1).to(x.dtype)
            gate = gate * keep + (1.0 - keep)   # pad：门控=1，状态保持
            xin = x * keep
        else:
            xin = x
        a = gate.expand(-1, -1, d)
        b = (1.0 - gate) * xin
        _, state, _ = associative_scan(
            a.transpose(0, 1).contiguous(), b.transpose(0, 1).contiguous())
        x = x + state.transpose(0, 1)
        x = x + self.mlp(self.norm(x))
        return x



def center_ssm_norm_input(x, valid, lam):
    """C12：仅去除进入 SSM norm1 的逐序列 token 共同偏移。

    x: [B,L,d]；valid: [B,L] 或 None。lam=0 时直接返回原对象，保证旧路径
    逐字等价。有效位置的均值保持可微；空序列计数 clamp 到 1，避免除零。
    无效行不参与均值，并在输出中保留原值（后续扫描仍按 valid 隔离）。
    """
    if lam == 0.0:
        return x
    if valid is None:
        mean = x.mean(dim=1, keepdim=True)
        return x - float(lam) * mean
    keep = valid.to(dtype=x.dtype).unsqueeze(-1)
    count = keep.sum(dim=1, keepdim=True)
    mean = (x * keep).sum(dim=1, keepdim=True) / count.clamp_min(1.0)
    centered = x - float(lam) * mean * keep
    return torch.where(keep.bool(), centered, x)


def _rescale_residual(linear, scale):
    """B″-2（math.md §2.2.8.1）：残差分支输出投影初始化缩放到 std=scale 且 bias 置零。

    抑制根因②（深层残差范数爆炸，InitCollapse.residual_norm_growth →
    bounded_diff_large_norm_collapse）：每块残差扰动 Δ_l 的输出范数随缩放下降，
    逐层累加的 ‖h^(L)‖ 不再线性膨胀；bias 置零同步消除残差分支的输入无关共模偏移。
    去 CLS 后 readout 自始输入依赖，缩放不会把读出冻死在输入无关初值（math.md §2.2.8.1）。
    """
    nn.init.normal_(linear.weight, mean=0.0, std=scale)
    if linear.bias is not None:
        nn.init.zeros_(linear.bias)


def _head_rms(x, eps=1e-6):
    """逐头 RMS 归一化（沿 head_dim），fp32 计算后转回原 dtype。

    DEV §2.2.119.10：只切断"Q/K 尺度随残差流各向异性漂移"这一条通道，
    不改变 QK 的相似度排序；Lean `QkRmsStability` 给出尺度不变与 logit 上界。
    """
    xf = x.float()
    inv = torch.rsqrt(xf.pow(2).mean(dim=-1, keepdim=True) + eps)
    return (xf * inv).to(x.dtype)


class SelfAttention(nn.Module):
    """多头自注意力（§2.2.5 成熟模块）：QKV 一次投影 + F.scaled_dot_product_attention。

    数学上与 nn.MultiheadAttention 等价（同为 softmax(QKᵀ/√d_h)V），仅换内核：
    GPU 上自动分派 FlashAttention / Memory-Efficient Attention，CPU 回退到原生实现，
    不改变注意力公式、输出形状或参数量级。满足 §2.2.5「中型优先接入 FlashAttention」。

    ``qk_norm=True``（默认 False，逐字旧路径）时在 softmax 前对 Q/K 做逐头 RMS
    （DEV §2.2.119.10，Lean `QkRmsStability`）：logit 对 Q/K 的各向同性缩放不变，
    且 |logit| ≤ √head_dim，用于替代标量增益 RMSNorm 缺失的逐通道校准能力。
    """

    def __init__(self, dim, heads, qk_norm=False, qk_norm_eps=1e-6):
        super().__init__()
        assert dim % heads == 0, f"dim({dim}) 必须能被 heads({heads}) 整除"
        self.dim = dim
        self.heads = heads
        self.head_dim = dim // heads
        self.qkv = nn.Linear(dim, 3 * dim, bias=True)
        self.out = nn.Linear(dim, dim, bias=True)
        self.qk_norm = bool(qk_norm)
        self.qk_norm_eps = float(qk_norm_eps)
        if self.qk_norm:
            # 逐头标量增益（初值 1）：不消耗全局 RNG，故开关不改变其他模块初始化。
            self.q_gain = nn.Parameter(torch.ones(1, heads, 1, 1))
            self.k_gain = nn.Parameter(torch.ones(1, heads, 1, 1))

    def forward(self, x, valid=None):
        B, L, _ = x.shape
        q, k, v = self.qkv(x).chunk(3, dim=-1)
        q = q.view(B, L, self.heads, self.head_dim).transpose(1, 2)
        k = k.view(B, L, self.heads, self.head_dim).transpose(1, 2)
        v = v.view(B, L, self.heads, self.head_dim).transpose(1, 2)
        if self.qk_norm:
            q = _head_rms(q, self.qk_norm_eps) * self.q_gain
            k = _head_rms(k, self.qk_norm_eps) * self.k_gain
        attn_mask = _sdpa_key_mask(valid) if valid is not None else None
        y = F.scaled_dot_product_attention(
            q, k, v, attn_mask=attn_mask
        )  # [B, heads, L, head_dim]
        y = y.transpose(1, 2).contiguous().view(B, L, self.dim)
        return self.out(y)


class SSMBranchReadout(nn.Module):
    """SSM 状态/局部输入的分支读出（C282，DEV §2.2.67）。

    ``state`` 不创建参数并逐字返回扫描状态，保持旧路径。``cd_rms`` 计算
    ``c*s + d*u + gamma*RMS(s)``；c=2*sigmoid(c_proj(h))、c_proj=0、d=0、
    gamma=0 时精确得到旧输出 s。c∈(0,2) 是光滑门，不在初始点截断梯度。
    RMS 只沿特征维归一化，不使用跨 token/样本统计。
    """

    def __init__(self, dim, kind="state", rms_eps=1e-6, init_std=0.0):
        super().__init__()
        if kind not in ("state", "cd_rms"):
            raise ValueError("ssm_readout 只支持 state|cd_rms")
        self.kind = kind
        self.rms_eps = float(rms_eps)
        if kind == "cd_rms":
            # 零初始化层不应消耗全局 RNG：否则 state/cd_rms 两臂后续模块初始化
            # 以及训练 mask/data 随机流会错位，破坏单变量配对。fork_rng 只隔离
            # CPU 构造随机数；随后仍显式置零。
            with torch.random.fork_rng(devices=[]):
                self.c_proj = nn.Linear(dim, dim)
            nn.init.zeros_(self.c_proj.weight)
            nn.init.zeros_(self.c_proj.bias)
            if init_std > 0:
                # 同样在隔离 RNG 中抽样，避免改变其他模块/数据的随机流。
                # 先构造普通张量再包装 Parameter，不能对 leaf Parameter 原地 normal_。
                with torch.random.fork_rng(devices=[]):
                    d_init = torch.empty(dim).normal_(0.0, init_std)
                    gamma_init = torch.empty(dim).normal_(0.0, init_std)
            else:
                d_init = torch.zeros(dim)
                gamma_init = torch.zeros(dim)
            self.d = nn.Parameter(d_init)
            self.gamma = nn.Parameter(gamma_init)

    def forward(self, state, local_input, normed_input):
        if self.kind == "state":
            return state
        c = 2.0 * torch.sigmoid(self.c_proj(normed_input))
        # fp32 均方避免 bf16 下平方和溢出/精度退化；再转回状态 dtype。
        state_f = state.float()
        inv_rms = torch.rsqrt(
            state_f.square().mean(dim=-1, keepdim=True) + self.rms_eps)
        rms_state = (state_f * inv_rms).to(dtype=state.dtype)
        return c * state + self.d * local_input + self.gamma * rms_state


def _apply_source_adaln(h, mod, idx):
    """DEV §4.1.15：pre-LN 后的有界源条件仿射调制；mod=None 时恒等。"""
    if mod is None:
        return h
    scale = mod[idx].to(dtype=h.dtype)
    shift = mod[idx + 1].to(dtype=h.dtype)
    return h * (1.0 + scale) + shift


class TransformerBlock(nn.Module):
    """注意力块；默认 Pre-LN，C169 可选残差相加后的 Post-LN。"""

    def __init__(self, dim, heads, mlp_ratio=4.0, residual_scale=1.0,
                 norm_position="pre", norm_kind="layernorm", qk_norm=False):
        super().__init__()
        if norm_position not in ("pre", "post"):
            raise ValueError("norm_position 只支持 pre|post")
        self.norm_position = norm_position
        self.norm1 = _make_norm(dim, norm_kind)
        self.attn = SelfAttention(dim, heads, qk_norm=qk_norm)
        self.norm2 = _make_norm(dim, norm_kind)
        hidden = int(dim * mlp_ratio)
        self.mlp = nn.Sequential(nn.Linear(dim, hidden), nn.GELU(), nn.Linear(hidden, dim))
        # B″-2：两个残差分支（attn.out 与 MLP 末层）输出投影都做增益缩放。
        _rescale_residual(self.attn.out, residual_scale)
        _rescale_residual(self.mlp[-1], residual_scale)

    def forward(self, x, valid=None, mod=None):
        if self.norm_position == "post":
            if mod is not None:
                raise ValueError("decoder_source_adaln 只支持 pre-norm block")
            x = self.norm1(x + self.attn(x, valid=valid))
            x = self.norm2(x + self.mlp(x))
        else:
            x = x + self.attn(_apply_source_adaln(self.norm1(x), mod, 0), valid=valid)
            x = x + self.mlp(_apply_source_adaln(self.norm2(x), mod, 2))
        return x


class TransformerEncoder(nn.Module):
    """堆叠若干 TransformerBlock，末尾 LayerNorm。"""

    def __init__(self, dim, heads, depth, mlp_ratio=4.0, grad_checkpoint=False,
                 residual_scale=1.0, attn_norm_position="pre",
                 norm_kind="layernorm", ema_blocks=0, qk_norm=False):
        super().__init__()
        blocks = [TransformerBlock(dim, heads, mlp_ratio, residual_scale,
                                   norm_position=attn_norm_position,
                                   norm_kind=norm_kind, qk_norm=qk_norm) for _ in range(depth)]
        blocks += [ScalarEMABlock(dim, mlp_ratio, residual_scale, norm_kind=norm_kind)
                   for _ in range(int(ema_blocks or 0))]
        self.blocks = nn.ModuleList(blocks)
        self.norm = _make_norm(dim, norm_kind)
        self.grad_checkpoint = grad_checkpoint

    def forward(self, x, valid=None, mods=None):
        if mods is None:
            for block in self.blocks:
                x = _ckpt(block, x, valid, enabled=self.grad_checkpoint, training=self.training)
            return self.norm(x)
        for i, block in enumerate(self.blocks):
            if i < len(mods):
                x = _ckpt(block, x, valid, mods[i], enabled=self.grad_checkpoint,
                          training=self.training)
            else:
                x = _ckpt(block, x, valid, enabled=self.grad_checkpoint, training=self.training)
        return self.norm(x)


class SSMBlock(nn.Module):
    """对角 SSM 块：z_{t+1} = a_t ⊙ z_t + b_t，输出连续（§2.6 契约）。

    用 psco.associative_scan 做并行前缀扫描（O(log L) 深度）；
    a_t 经谱夹层钳在 (δ, 1-γ)：上界 <1 保证收敛、下界 >δ 防瞬间塌缩（§3.7.3）。
    这是 Mamba/S4 对角状态空间（ZOH 离散化）的简化实现，满足「Z 全程连续、不量化」。
    """

    def __init__(self, dim, mlp_ratio=4.0, delta=0.05, gamma=0.10, residual_scale=1.0,
                 token_center=0.0, scan_residual_scale=1.0, ssm_readout="state",
                 ssm_readout_init_std=0.0, norm_kind="layernorm"):
        super().__init__()
        self.delta = delta
        self.gamma = gamma
        self.token_center = float(token_center)
        self.scan_residual_scale = float(scan_residual_scale)
        if not 0.0 <= self.scan_residual_scale <= 1.0:
            raise ValueError("ssm_scan_residual_scale 必须在 [0,1] 内")
        self.norm1 = _make_norm(dim, norm_kind)
        self.in_proj = nn.Linear(dim, dim * 2, bias=False)  # -> (a_raw, b)
        self.readout = SSMBranchReadout(
            dim, ssm_readout, init_std=ssm_readout_init_std)
        self.norm2 = _make_norm(dim, norm_kind)
        hidden = int(dim * mlp_ratio)
        self.mlp = nn.Sequential(nn.Linear(dim, hidden), nn.GELU(), nn.Linear(hidden, dim))
        # B″-2：SSM 扫描分支的增益已由谱夹层 a∈(δ,1-γ) 控制（§3.7.3），只缩放 MLP 残差分支。
        _rescale_residual(self.mlp[-1], residual_scale)

    def forward(self, x, valid=None, mod=None):
        h = center_ssm_norm_input(x, valid, self.token_center)
        hn = _apply_source_adaln(self.norm1(h), mod, 0)
        need_local = self.readout.kind == "cd_rms"
        scanned = self._scan(hn, valid=valid, return_input=need_local)
        state, local_input = scanned if need_local else (scanned, None)
        y = self.readout(state, local_input, hn)
        x = x + self.scan_residual_scale * y
        x = x + self.mlp(_apply_source_adaln(self.norm2(x), mod, 2))
        return x

    def _scan(self, h, valid=None, return_input=False):
        ab = self.in_proj(h)  # [B, L, 2d]
        a_raw, b = ab.chunk(2, dim=-1)
        a = self.delta + (1.0 - self.gamma - self.delta) * torch.sigmoid(a_raw)
        if valid is not None:
            # pad 位 a=1,b=0：保持前缀状态且不注入 pad 输入（E1S skip 契约）。
            keep = valid.unsqueeze(-1)
            a = torch.where(keep, a, torch.ones_like(a))
            b = b * keep.to(b.dtype)
        # 并行前缀扫描：psco.associative_scan 沿第 0 维（序列）扫描 [L, B, d]。
        a_seq = a.transpose(0, 1).contiguous()
        b_seq = b.transpose(0, 1).contiguous()
        _, b_pref, _ = associative_scan(a_seq, b_seq)
        state = b_pref.transpose(0, 1)  # 零初始状态：输出即累计状态轨迹
        return (state, b) if return_input else state


# 进程级缓存：每个 CUDA device 上 mamba 选择性扫描自检是否通过（首次使用时与 torch 参考对比一次）。
_MAMBA_SELF_TEST: dict[str, bool] = {}


def _make_ssm_block(dim, mlp_ratio, residual_scale, ssm_selective,
                    delta_min, delta_max, spec_gamma, token_center=0.0,
                    scan_residual_scale=1.0, ssm_readout="state",
                    ssm_readout_init_std=0.0, norm_kind="layernorm"):
    """按 ssm_selective 选择 SSM 块：True→SelectiveSSMBlock（§3.7.4），False→SSMBlock（旧行为）。"""
    if ssm_selective:
        return SelectiveSSMBlock(dim, mlp_ratio, delta_min=delta_min, delta_max=delta_max,
                                 spec_gamma=spec_gamma, residual_scale=residual_scale,
                                 token_center=token_center,
                                 scan_residual_scale=scan_residual_scale,
                                 ssm_readout=ssm_readout,
                                 ssm_readout_init_std=ssm_readout_init_std,
                                 norm_kind=norm_kind)
    return SSMBlock(dim, mlp_ratio, residual_scale=residual_scale,
                    token_center=token_center, scan_residual_scale=scan_residual_scale,
                    ssm_readout=ssm_readout,
                    ssm_readout_init_std=ssm_readout_init_std,
                    norm_kind=norm_kind)


class SelectiveSSMBlock(nn.Module):
    """对角选择性扫描 SSM（math.md §3.7.4，Lean SelectiveScanSpectral 已证无 sorry）。

    学到的连续时间 A=-exp(A_log)<0，输入依赖 Δ=clip(softplus(Δ_proj(h)), Δ_min, Δ_max)，
    ZOH 离散化 Ā=exp(Δ⊙A) 自动落 (0,1)（命题0：上界 ρ<1 自动、下界靠 Δ_min>0 不瞬间塌缩）；
    Δ/A 有界时 Ā 落谱夹层 sandwich（命题1）。CUDA+mamba_ssm 可用时走融合 selective_scan 核，
    否则回退同一递推的 psco associative_scan（CPU 冒烟可跑，数值与 GPU 等价）。
    接口 [B,L,d]→[B,L,d] 与 SSMBlock 完全一致，可在 MambaEncoder/HybridEncoder 中按
    ssm_selective 互换，不改变 attn+ssm 层混合与 x→Z 契约。

    L_spec = mean(relu(Ā-(1-γ))²) 软推上界远离 1（§3.7.4），每次 forward 后存 self.spec_loss
    供 training/losses 聚合；ssm_spec_weight=0 时不进总损失（逐字等价旧行为）。
    """

    def __init__(self, dim, mlp_ratio=4.0, delta_min=0.001, delta_max=1.0,
                 spec_gamma=0.05, residual_scale=1.0, token_center=0.0,
                 scan_residual_scale=1.0, ssm_readout="state",
                 ssm_readout_init_std=0.0, norm_kind="layernorm"):
        super().__init__()
        self.dim = dim
        self.token_center = float(token_center)
        self.scan_residual_scale = float(scan_residual_scale)
        if not 0.0 <= self.scan_residual_scale <= 1.0:
            raise ValueError("ssm_scan_residual_scale 必须在 [0,1] 内")
        self.delta_min = float(delta_min)
        self.delta_max = float(delta_max)
        self.spec_gamma = float(spec_gamma)
        self.norm1 = _make_norm(dim, norm_kind)
        self.in_proj = nn.Linear(dim, dim * 2, bias=False)  # -> (Δ_raw, u)，与 SSMBlock 同参数量
        self.A_log = nn.Parameter(torch.zeros(dim))         # A=-exp(A_log)，init A=-1 → Ā=exp(-Δ)∈(0,1)
        self.readout = SSMBranchReadout(
            dim, ssm_readout, init_std=ssm_readout_init_std)
        self.norm2 = _make_norm(dim, norm_kind)
        hidden = int(dim * mlp_ratio)
        self.mlp = nn.Sequential(nn.Linear(dim, hidden), nn.GELU(), nn.Linear(hidden, dim))
        _rescale_residual(self.mlp[-1], residual_scale)
        self.spec_loss = None           # 每次 forward 填入 L_spec 标量（带梯度，供 losses 聚合）
        self._last_abar = None          # detach 后 Ā，供 dev 监控 min/max/mean（不参与反传）

    def forward(self, x, valid=None, mod=None):
        h = center_ssm_norm_input(x, valid, self.token_center)
        hn = _apply_source_adaln(self.norm1(h), mod, 0)
        need_local = self.readout.kind == "cd_rms"
        scanned = self._scan(hn, valid=valid, return_input=need_local)
        state, local_input = scanned if need_local else (scanned, None)
        y = self.readout(state, local_input, hn)
        x = x + self.scan_residual_scale * y
        x = x + self.mlp(_apply_source_adaln(self.norm2(x), mod, 2))
        return x

    def _scan(self, h, valid=None, return_input=False):
        B, L, d = h.shape
        delta_raw, u = self.in_proj(h).chunk(2, dim=-1)                 # [B,L,d]
        delta = F.softplus(delta_raw).clamp(self.delta_min, self.delta_max)  # Δ>0
        A = -torch.exp(self.A_log)                                       # [d], <0
        abar = torch.exp(delta * A)                                      # [B,L,d] ∈(0,1) 命题0
        # L_spec：软惩罚 Ā 越过 1-γ（上界兜底；下界靠 Δ_min 硬 clip，§3.7.4 诚实边界）
        excess = F.relu(abar - (1.0 - self.spec_gamma)).pow(2)
        if valid is None:
            self.spec_loss = excess.mean()
        else:
            keep = valid.unsqueeze(-1).to(excess.dtype)
            self.spec_loss = (excess * keep).sum() / (
                keep.sum() * excess.size(-1)
            ).clamp_min(1.0)
        self._last_abar = abar.detach()
        if valid is not None:
            # Δ=0、Ā=1：pad 位不更新状态，且不把 pad 输入注入扫描。
            keep = valid.unsqueeze(-1)
            delta = torch.where(keep, delta, torch.zeros_like(delta))
            abar = torch.where(keep, abar, torch.ones_like(abar))
            u = u * keep.to(u.dtype)
        state = self._dispatch_scan(u, delta, A, abar)
        if not return_input:
            return state
        # D 旁路使用 delta*u，与离散化注入状态的局部量同单位；pad 位已清零。
        local_input = delta * u
        return state, local_input

    def _dispatch_scan(self, u, delta, A, abar):
        device = abar.device
        fn = get_mamba_selective_scan() if device.type == "cuda" else None
        if fn is not None and self._self_test_ok(device, fn):
            # 对角选择性扫描：D_inner=d, N=1；B=C=1 → 输出=状态轨迹，递推 z_t=Ā_t z_{t-1}+Δ_t u_t
            B, L, d = u.shape
            z = fn(u=u.transpose(1, 2).contiguous(),                      # [B,d,L]
                    delta=delta.transpose(1, 2).contiguous(),            # [B,d,L]
                    A=A.view(d, 1).contiguous(),                         # [d,1]
                    B=u.new_ones(B, 1, L), C=u.new_ones(B, 1, L),        # [B,1,L]
                    delta_softplus=False)                                # [B,d,L]
            return z.transpose(1, 2)                                      # [B,L,d]
        # CPU / 无 mamba / 自检未过：同一递推的 psco 并行前缀扫描（与 GPU 数值等价）
        b = delta * u
        _, b_pref, _ = associative_scan(
            abar.transpose(0, 1).contiguous(), b.transpose(0, 1).contiguous())
        return b_pref.transpose(0, 1)

    @torch.no_grad()
    def _self_test_ok(self, device, fn):
        """首次在该 device 上使用时：随机输入对比 mamba 核与 torch 参考，一致才走核（经验 700721 维度坑）。"""
        key = str(device)
        ok = _MAMBA_SELF_TEST.get(key)
        if ok is not None:
            return ok
        try:
            B, L, d = 1, 8, self.dim
            g = torch.Generator(device=device).manual_seed(0)
            delta = torch.empty(B, L, d, device=device).uniform_(self.delta_min, self.delta_max)
            A = -torch.exp(torch.randn(d, device=device, generator=g))
            u = torch.randn(B, L, d, device=device, generator=g)
            abar = torch.exp(delta * A)
            z_m = fn(u=u.transpose(1, 2).contiguous(),
                      delta=delta.transpose(1, 2).contiguous(),
                      A=A.view(d, 1).contiguous(),
                      B=u.new_ones(B, 1, L), C=u.new_ones(B, 1, L),
                      delta_softplus=False).transpose(1, 2)
            _, b_pref, _ = associative_scan(
                abar.transpose(0, 1).contiguous(), (delta * u).transpose(0, 1).contiguous())
            ok = torch.allclose(z_m, b_pref.transpose(0, 1), atol=1e-4, rtol=1e-4)
        except Exception as e:
            log.warning("SSM mamba 自检异常，回退 torch associative_scan：%s", e)
            ok = False
        _MAMBA_SELF_TEST[key] = ok
        if not ok:
            log.warning("SSM mamba 选择性扫描自检未通过（与 torch 参考不一致），device=%s 回退 torch 实现", key)
        return ok


class MambaEncoder(nn.Module):
    """全 SSM 主干：堆叠若干 SSMBlock（ssm_selective 时为 SelectiveSSMBlock）。"""

    def __init__(self, dim, depth, mlp_ratio=4.0, grad_checkpoint=False, residual_scale=1.0,
                 ssm_selective=False, ssm_delta_min=0.001, ssm_delta_max=1.0, ssm_spec_gamma=0.05,
                 token_center=0.0, scan_residual_scale=1.0, ssm_readout="state",
                 ssm_readout_init_std=0.0, norm_kind="layernorm", ema_blocks=0):
        super().__init__()
        blocks = [_make_ssm_block(dim, mlp_ratio, residual_scale, ssm_selective,
                                  ssm_delta_min, ssm_delta_max, ssm_spec_gamma, token_center,
                                  scan_residual_scale, ssm_readout, ssm_readout_init_std,
                                  norm_kind=norm_kind)
                  for _ in range(depth)]
        blocks += [ScalarEMABlock(dim, mlp_ratio, residual_scale, norm_kind=norm_kind)
                   for _ in range(int(ema_blocks or 0))]
        self.blocks = nn.ModuleList(blocks)
        self.norm = _make_norm(dim, norm_kind)
        self.grad_checkpoint = grad_checkpoint

    def forward(self, x, valid=None, mods=None):
        if mods is None:
            for block in self.blocks:
                x = _ckpt(block, x, valid, enabled=self.grad_checkpoint, training=self.training)
            return self.norm(x)
        for i, block in enumerate(self.blocks):
            if i < len(mods):
                x = _ckpt(block, x, valid, mods[i], enabled=self.grad_checkpoint,
                          training=self.training)
            else:
                x = _ckpt(block, x, valid, enabled=self.grad_checkpoint, training=self.training)
        return self.norm(x)


class HybridEncoder(nn.Module):
    """混合主干（§2.2.5 候选 2）：前 attn_layers 层注意力 + 其余 SSM。

    前段注意力抓局部/位置敏感模式，后段 SSM 做长程压缩，兼顾表达力与线性复杂度。
    """

    def __init__(self, dim, heads, depth, mlp_ratio=4.0, attn_layers=2, grad_checkpoint=False,
                 residual_scale=1.0, ssm_selective=False, ssm_delta_min=0.001,
                 ssm_delta_max=1.0, ssm_spec_gamma=0.05, token_center=0.0,
                 attn_norm_position="pre", scan_residual_scale=1.0, ssm_readout="state",
                 ssm_readout_init_std=0.0, norm_kind="layernorm", ema_blocks=0,
                 qk_norm=False):
        super().__init__()
        attn_layers = max(0, min(attn_layers, depth))
        blocks = [TransformerBlock(dim, heads, mlp_ratio, residual_scale,
                                   norm_position=attn_norm_position,
                                   norm_kind=norm_kind, qk_norm=qk_norm)
                  for _ in range(attn_layers)]
        blocks += [_make_ssm_block(dim, mlp_ratio, residual_scale, ssm_selective,
                                   ssm_delta_min, ssm_delta_max, ssm_spec_gamma, token_center,
                                   scan_residual_scale, ssm_readout, ssm_readout_init_std,
                                   norm_kind=norm_kind)
                   for _ in range(attn_layers, depth)]
        blocks += [ScalarEMABlock(dim, mlp_ratio, residual_scale, norm_kind=norm_kind)
                   for _ in range(int(ema_blocks or 0))]
        self.blocks = nn.ModuleList(blocks)
        self.norm = _make_norm(dim, norm_kind)
        self.grad_checkpoint = grad_checkpoint

    def forward(self, x, valid=None, mods=None):
        if mods is None:
            for block in self.blocks:
                x = _ckpt(block, x, valid, enabled=self.grad_checkpoint, training=self.training)
            return self.norm(x)
        for i, block in enumerate(self.blocks):
            if i < len(mods):
                x = _ckpt(block, x, valid, mods[i], enabled=self.grad_checkpoint,
                          training=self.training)
            else:
                x = _ckpt(block, x, valid, enabled=self.grad_checkpoint, training=self.training)
        return self.norm(x)


def build_backbone(backbone, dim, heads, depth, mlp_ratio=4.0, attn_layers=2, grad_checkpoint=False,
                   ssm_selective=False, ssm_delta_min=0.001, ssm_delta_max=1.0, ssm_spec_gamma=0.05,
                   ssm_token_center=0.0, attn_norm_position="pre",
                   ssm_scan_residual_scale=1.0, ssm_readout="state",
                   ssm_readout_init_std=0.0, norm_kind="layernorm", ema_blocks=0,
                   qk_norm=False):
    """按 §2.2.5 的主干选型返回序列编码器（transformer / mamba / hybrid）。

    ssm_selective=True 时 mamba/hybrid 的 SSM 层用 SelectiveSSMBlock（§3.7.4 真选择性扫描，
    CUDA+mamba 可用走融合核，否则回退同递推 torch 实现）；False 逐字等价旧 SSMBlock 行为。
    """
    # B″-2（math.md §2.2.8.1）：残差增益缩放 σ=0.02/√(2L)，由 depth 自动算出——
    # tiny(L=2)/small/3b(L=32) 同构生效，越深缩放越强，不引入仅 GPU 可用组件（三档规则）。
    residual_scale = 0.02 / math.sqrt(2.0 * max(depth, 1))
    ssm_kw = dict(ssm_selective=ssm_selective, ssm_delta_min=ssm_delta_min,
                  ssm_delta_max=ssm_delta_max, ssm_spec_gamma=ssm_spec_gamma,
                  token_center=ssm_token_center,
                  scan_residual_scale=ssm_scan_residual_scale,
                  ssm_readout=ssm_readout,
                  ssm_readout_init_std=ssm_readout_init_std)
    if backbone == "mamba":
        return MambaEncoder(dim, depth, mlp_ratio, grad_checkpoint, residual_scale, **ssm_kw,
                            norm_kind=norm_kind, ema_blocks=ema_blocks)
    if backbone == "hybrid":
        return HybridEncoder(dim, heads, depth, mlp_ratio, attn_layers, grad_checkpoint,
                             residual_scale, **ssm_kw,
                             attn_norm_position=attn_norm_position,
                             norm_kind=norm_kind, ema_blocks=ema_blocks,
                             qk_norm=qk_norm)
    return TransformerEncoder(dim, heads, depth, mlp_ratio, grad_checkpoint, residual_scale,
                              attn_norm_position=attn_norm_position,
                              norm_kind=norm_kind, ema_blocks=ema_blocks,
                              qk_norm=qk_norm)


def cache_frozen_siglip_pos_embeddings(vision):
    """Cache deterministic position-table interpolation for a frozen SigLIP tower.

    HF fixed-resolution SigLIP interpolates the same position table on every online,
    target and anchor forward when ``image_size`` differs from the native grid.  The
    vision tower is shared and frozen in the production configuration, so the result
    is constant for a given weight/device/dtype and grid.  Trainable weights always
    bypass the cache; no tensor or buffer is added to ``state_dict``.
    """
    embeddings = getattr(vision, "embeddings", None)
    if embeddings is None:
        # SiglipVisionModel / Siglip2VisionModel expose the encoder under
        # ``vision_model`` rather than at the top level.
        embeddings = getattr(getattr(vision, "vision_model", None),
                             "embeddings", None)
    position = getattr(embeddings, "position_embedding", None)
    if (embeddings is None or not isinstance(position, nn.Embedding)
            or not hasattr(embeddings, "interpolate_pos_encoding")
            or hasattr(embeddings, "_jepa_pos_cache")):
        return
    original = embeddings.interpolate_pos_encoding
    owner = embeddings
    cache = {}
    owner._jepa_pos_cache_enabled = True

    def cached_interpolate_pos_encoding(token_embeddings, height, width):
        pos = getattr(owner, "position_embedding", None)
        weight = getattr(pos, "weight", None)
        num_patches = int(token_embeddings.shape[1])
        # Preserve HF's native lookup exactly.  It depends on position_ids and is
        # already cheap; only the interpolated table is constant for a fixed grid.
        if (not owner._jepa_pos_cache_enabled
                or weight is None or weight.requires_grad or torch.jit.is_tracing()
                or (num_patches == weight.shape[0] and int(height) == int(width))):
            return original(token_embeddings, height, width)
        key = (int(height), int(width), num_patches, id(weight),
               weight._version, weight.device, weight.dtype)
        value = cache.get(key)
        if value is None:
            value = original(token_embeddings, height, width).detach()
            # Dynamic direct callers may use several resolutions.  Keep the cache
            # bounded; normal training has one configured image size.
            if len(cache) >= 8:
                cache.clear()
            cache[key] = value
        return value

    embeddings._jepa_pos_cache = cache
    embeddings.interpolate_pos_encoding = cached_interpolate_pos_encoding


class SigLIP2Frontend(nn.Module):
    """LLaDA-V 视觉前端：冻结的 SigLIP-2 视觉编码器 + 可训练 MLP 投影（§2.2.7）。

    LLaDA-V 用 SigLIP-2 提取连续 patch 特征（不量化），MLP 连接器投影到语言嵌入空间。
    这里把投影目标设为本框架的主干宽度 d_hidden，输出 [B, n_patches, d_hidden]，
    满足 §2.6「Z 全程连续、有损只在 token 层」的契约。

    运行依赖（仅 siglip2 前端需要，放 hf extra）：transformers（已有）+ 首次加载需
    联网下载 SigLIP-2 权重；图像预处理用 F.interpolate + SigLIP 归一化，无需 pillow。
    """

    def __init__(self, model_name, hidden_dim, image_size, freeze=True, shared_vision=None):
        super().__init__()
        if shared_vision is not None:
            self.vision = shared_vision
        else:
            from transformers import AutoConfig

            hf_cfg = AutoConfig.from_pretrained(model_name)
            model_type = getattr(hf_cfg, "model_type", "")
            if model_type == "siglip2":
                from transformers import Siglip2VisionModel
                vision_cls = Siglip2VisionModel
            elif model_type == "siglip":
                # 固定分辨率 SigLIP-2（含 base-patch16-224）沿用 SigLIP 结构与 model_type；
                # NaFlex/变长版本才是 siglip2。二者输入格式不同，不能按名字强行选类。
                from transformers import SiglipVisionModel
                vision_cls = SiglipVisionModel
            else:
                raise ValueError(f"不支持的 SigLIP 视觉 checkpoint 类型: {model_type!r}")
            # transformers v5 在装有 `kernels` 包时默认走 hub kernel（需联网/信任校验）；
            # 训练不应依赖网络，且 kernel 只是融合激活、数值等价，故显式关闭。
            self.vision = _from_pretrained_no_kernels(vision_cls, model_name)
        self.freeze = freeze
        if freeze:
            self.vision.eval()
            for p in self.vision.parameters():
                p.requires_grad_(False)
            cache_frozen_siglip_pos_embeddings(self.vision)
        vision_dim = self.vision.config.hidden_size
        self.vision_patch_size = int(getattr(self.vision.config, "patch_size", 16))
        if self.vision_patch_size != 16:
            raise ValueError(
                "SigLIP2Frontend 当前要求 patch_size=16，与 MJEPAConfig.vision_patch 一致；"
                f"实际模型为 {self.vision_patch_size}。"
            )
        # Transformers 新版 SigLIP-2 接收已 patchify 的 pixel_values + spatial_shapes；
        # 旧版接收 [B,C,H,W]。patch embedding 为 Linear 是新版输入约定的可靠结构标记。
        patch_embed = getattr(getattr(self.vision, "embeddings", None), "patch_embedding", None)
        self._expects_patch_inputs = isinstance(patch_embed, nn.Linear)
        self.image_size = image_size
        self.proj = nn.Sequential(
            nn.Linear(vision_dim, vision_dim * 4),
            nn.GELU(),
            nn.Linear(vision_dim * 4, hidden_dim),
        )

    def train(self, mode=True):
        super().train(mode)
        if self.freeze:
            self.vision.eval()
        return self

    def _prepare_inputs(self, x, patch_mask=None):
        """图像 [B,C,H,W] → 视觉塔输入；patch_mask=True 表示在 patchify 前遮蔽。

        必须在冻结双向 ViT 的注意力之前遮蔽原始 patch。若先提取完整图像特征再替换
        mask token，被掩内容已经通过注意力泄漏到可见位置，JEPA 上下文预测会走捷径。
        """
        x = F.interpolate(x, size=(self.image_size, self.image_size), mode="bilinear", align_corners=False)
        x = (x - 0.5) / 0.5
        p = self.vision_patch_size
        b, c, h, w = x.shape
        if h % p != 0 or w % p != 0:
            raise ValueError(f"SigLIP-2 图像边长必须能被 patch_size={p} 整除，实际 {h}x{w}")
        gh, gw = h // p, w // p
        if patch_mask is not None:
            patch_mask = patch_mask.to(device=x.device, dtype=torch.bool)
            if patch_mask.shape != (b, gh * gw):
                raise ValueError(
                    f"patch mask 形状应为 {(b, gh * gw)}，实际 {tuple(patch_mask.shape)}"
                )
            # SigLIP 像素归一化后的零点；mask patch 不含原图信息。
            patches = x.reshape(b, c, gh, p, gw, p).permute(0, 2, 4, 3, 5, 1)
            patches = patches.reshape(b, gh * gw, p * p * c)
            patches = torch.where(patch_mask.unsqueeze(-1), torch.zeros_like(patches), patches)
            x = patches.reshape(b, gh, gw, p, p, c).permute(0, 5, 1, 3, 2, 4)
            x = x.reshape(b, c, h, w)
        if not self._expects_patch_inputs:
            # 固定分辨率 checkpoint 原生为 224/196；实验使用 256/256 时按 HF 标准
            # 双三次插值位置编码，保持与随机 patch/16 对照组相同 token 数。
            return {"pixel_values": x, "interpolate_pos_encoding": True}
        patches = x.reshape(b, c, gh, p, gw, p).permute(0, 2, 4, 3, 5, 1)
        patches = patches.reshape(b, gh * gw, p * p * c)
        return {
            "pixel_values": patches,
            "pixel_attention_mask": torch.ones(
                b, gh * gw, dtype=torch.long, device=x.device
            ),
            "spatial_shapes": torch.tensor(
                [gh, gw], dtype=torch.long, device=x.device
            ).expand(b, 2),
        }

    def forward(self, x, patch_mask=None, return_feat=False):
        # x: [B, C, H, W]，值域 [0,1]；resize 到 image_size 并按 SigLIP 归一化。
        inputs = self._prepare_inputs(x, patch_mask=patch_mask)
        if self.freeze:
            with torch.no_grad():
                feat = self.vision(**inputs).last_hidden_state  # [B, n_patches, vision_dim]
        else:
            feat = self.vision(**inputs).last_hidden_state
        out = self.proj(feat)  # [B, n_patches, hidden_dim]
        return (out, feat) if return_feat else out


class ZOutputCenterMixin:
    """DEV §2.2.217 B1：Z 输出端按模态减因果 running mean μ（默认关闭）。"""

    def _apply(self, fn, recurse=True):
        super()._apply(fn, recurse)
        # μ 统计保持 fp32 精度，即使推理加载把其余浮点 buffer 转 bf16。
        buf = getattr(self, "z_out_mean", None)
        if buf is not None and buf.is_floating_point():
            buf.data = buf.data.float()
        return self

    @torch.no_grad()
    def _update_z_output_mean_from_raw(self, raw, valid=None):
        if not getattr(self, "z_output_center", False):
            return
        r = raw.detach().float()
        if valid is None:
            valid = torch.ones(r.shape[:2], dtype=torch.bool, device=r.device)
        valid = valid.to(device=r.device, dtype=torch.bool)
        if valid.shape != r.shape[:2]:
            raise ValueError(
                f"z_output_center valid 形状 {tuple(valid.shape)} 必须等于 {tuple(r.shape[:2])}")
        if not bool(valid.any()):
            return
        m = r[valid].mean(0).to(device=self.z_out_mean.device, dtype=torch.float32)
        n = int(self.z_out_mean_count.item()) + 1
        window = int(getattr(self, "z_output_center_window", 200))
        beta = 1.0 / float(min(n, window))
        if n <= 1:
            self.z_out_mean.copy_(m)
        else:
            self.z_out_mean.mul_(1.0 - beta).add_(m, alpha=beta)
        self.z_out_mean_count.fill_(n)

    @torch.no_grad()
    def update_z_output_mean(self, z_centered, valid=None):
        """用本次返回的中心化 token（clean online）更新 μ；raw = z_centered + prior μ。"""
        if not getattr(self, "z_output_center", False):
            return
        mu = self.z_out_mean.to(device=z_centered.device, dtype=torch.float32)
        raw = z_centered.detach().float() + mu
        self._update_z_output_mean_from_raw(raw, valid)

    @torch.no_grad()
    def sync_z_output_mean_from(self, other):
        if (not getattr(self, "z_output_center", False)
                or not getattr(other, "z_output_center", False)):
            return
        self.z_out_mean.copy_(
            other.z_out_mean.to(device=self.z_out_mean.device, dtype=torch.float32))
        self.z_out_mean_count.fill_(int(other.z_out_mean_count.item()))

    def _apply_z_output_center(self, z, valid):
        if not getattr(self, "z_output_center", False):
            return z
        mu = self.z_out_mean.to(device=z.device, dtype=z.dtype).view(1, 1, -1)
        out = z - mu
        # §2.2.217 B1：anchor 也先以 prior μ 输出、再用自身 raw token 更新 μ；
        # 当前样本不参与自己的中心化（与 online 的 causal 语义一致）。
        if getattr(self, "z_output_mean_self_update", False) and self.training:
            self._update_z_output_mean_from_raw(z.detach(), valid)
        return out

    def _apply_z_mean_feature_norm(self, z, valid):
        """DEV §2.2.268 NFM-Z：原生 token 均值通道逐样本特征归一化 + 零和残差。"""
        if not getattr(self, "z_mean_feature_norm", False):
            return z
        eps = float(getattr(self, "z_mean_feature_norm_eps", 1e-6))
        zf = z.float()
        vf = valid.to(dtype=zf.dtype).unsqueeze(-1)
        denom = vf.sum(dim=1, keepdim=True).clamp_min(1.0)
        m = (zf * vf).sum(dim=1, keepdim=True) / denom
        mc = m - m.mean(dim=-1, keepdim=True)
        rms = torch.sqrt(mc.square().mean(dim=-1, keepdim=True) + eps)
        # √d·lnDir：Lean lnDir 是欧氏单位向量（范数 1）；乘 √d 后 token-mean
        # 通道 RMS=1（欧氏范数 √d），与 teacher LayerNorm 特征尺度一致。
        # 注意 rms=||mc||/√d，故 mc/rms = √d·mc/||mc||（勿再乘 √d）。
        n_m = mc / rms
        res = torch.where(valid.unsqueeze(-1), zf - m, torch.zeros_like(zf))
        # n_m 广播到全部位置（与 semantic_pool 的共享均值通道一致）；valid 位置
        # 的均值精确为 n_m，残差保持零和。无效位置仅占位，由 valid mask 屏蔽。
        return (n_m + res).to(dtype=z.dtype)


def _init_z_output_center(mod, dim, enabled, window):
    mod.z_output_center = bool(enabled)
    mod.z_output_center_window = int(window)
    mod.z_output_mean_self_update = False
    if mod.z_output_center:
        mod.register_buffer("z_out_mean", torch.zeros(dim, dtype=torch.float32),
                            persistent=True)
        mod.register_buffer("z_out_mean_count", torch.zeros((), dtype=torch.long),
                            persistent=True)


class ImageEncoder(ZOutputCenterMixin, nn.Module):
    """E^I：把图像 [B,C,H,W] 编译为逐 token 共同 Z 与全有效位 mask。

    掩码时把被掩 patch 替换为可学习 mask_token，供 JEPA 推理使用。
    主干在 hidden_dim（d_hidden）内混合，再经 head 投影到潜空间 d（§2.2.7 解耦）。
    当前训练主路径不做 CLS 或 pooled readout。
    """

    def __init__(self, image_size, patch_size, channels, dim, heads, depth,
                 mlp_ratio=4.0, hidden_dim=0, backbone="hybrid", attn_layers=2,
                 image_frontend="patch", siglip2_model="google/siglip2-base-patch16-224",
                 freeze_vision=True, grad_checkpoint=False, shared_encoder=None,
                 ssm_selective=False, ssm_delta_min=0.001,
                 ssm_delta_max=1.0, ssm_spec_gamma=0.05, ssm_token_center=0.0,
                 ssm_scan_residual_scale=1.0, ssm_readout="state",
                 ssm_readout_init_std=0.0, shared_vision=None, frontend_depth=None, core_depth=0, core_attn_layers=1,
                 core_norm_position="pre", frontend_z_bypass=False,
                 core_backbone="", core_norm_kind="layernorm", core_ema_blocks=0,
                 core_qk_norm=False,
                 gauge_position="post_core", pooled_protect_rank=0,
                 pooled_protect_basis="", pooled_protect_mode="head",
                 adaptive_frame=None, z_output_center=False,
                 z_output_center_window=200, semantic_pool_token=False,
                 semantic_pool_stopgrad_non_rta=False,
                 semantic_core_residual=False,
                 semantic_pool_block_split=False,
                 semantic_pool_block_basis="",
                 semantic_pool_block_shrink=False,
                 semantic_pool_block_shrink_warmup=40,
                 z_mean_feature_norm=False, z_mean_feature_norm_eps=1e-6,
                 image_connector_token_adapter_rank=0):
        super().__init__()
        hidden_dim = hidden_dim or dim
        self.frontend_name = image_frontend
        if image_frontend == "siglip2":
            # LLaDA-V 前端：冻结 SigLIP-2 + MLP 投影 → [B, n_patches, d_hidden]。
            # shared_vision 只复用固定视觉塔；各编码器的 proj 仍独立创建。
            self.patch_embed = SigLIP2Frontend(
                siglip2_model, hidden_dim, image_size, freeze_vision,
                shared_vision=shared_vision,
            )
            self.n_patches = (image_size // 16) ** 2
        else:
            # B″-1（math.md §2.2.8.1）：patch_embed 不加 bias。Conv2d 默认非零 bias 是
            # 输入无关常数，被广播到每个 patch → 配对差分不变（bias 抵消）但范数被共模主导
            # → 余弦被压向 1（InitCollapse.bias_inflates_cosine），而 var/cov/gauss 居中后
            # 看不见该共模，导致起步塌缩时反塌缩正则无逃逸梯度。置零零成本、GPU 友善。
            self.patch_embed = nn.Conv2d(channels, hidden_dim, kernel_size=patch_size,
                                         stride=patch_size, bias=False)
            self.n_patches = (image_size // patch_size) ** 2
        # B″-2（math.md §2.2.8.1）：移除输入无关的 CLS，主干输入即纯 token 序列；
        # 完整 token 序列进入前端与共享核心，不在编码器末端做均值池化。
        self.pos_embed = nn.Parameter(torch.zeros(1, self.n_patches, hidden_dim))
        self.mask_token = nn.Parameter(torch.zeros(1, 1, hidden_dim))
        ssm_kw = dict(
            ssm_selective=ssm_selective, ssm_delta_min=ssm_delta_min,
            ssm_delta_max=ssm_delta_max, ssm_spec_gamma=ssm_spec_gamma,
            ssm_token_center=ssm_token_center,
            ssm_scan_residual_scale=ssm_scan_residual_scale,
            ssm_readout=ssm_readout,
            ssm_readout_init_std=ssm_readout_init_std,
        )
        self.frontend = build_backbone(
            backbone, hidden_dim, heads, frontend_depth or depth, mlp_ratio,
            attn_layers, grad_checkpoint, **ssm_kw,
        )
        self.head = nn.Linear(hidden_dim, dim) if hidden_dim != dim else nn.Identity()
        self.z_bypass = nn.Linear(hidden_dim, dim, bias=False) if frontend_z_bypass else None
        if self.z_bypass is not None:
            nn.init.zeros_(self.z_bypass.weight)
        self.core = (
            shared_encoder if shared_encoder is not None
            else build_backbone(core_backbone or backbone, dim, heads, core_depth, mlp_ratio,
                                core_attn_layers, grad_checkpoint, **ssm_kw,
                                attn_norm_position=core_norm_position,
                                norm_kind=core_norm_kind,
                                ema_blocks=core_ema_blocks,
                                qk_norm=core_qk_norm)
        )
        # DEV §2.2.119 (10r)：帧作用位置。pre_core 时 frame 在 head 输出、core 输入；
        # post_core 保持旧行为（core 输出后统一换基）。默认 post_core、逐位旧路径。
        self.gauge_position = str(gauge_position or "post_core")
        if self.gauge_position not in ("pre_core", "post_core"):
            raise ValueError("gauge_position 只支持 pre_core|post_core")
        # DEV §2.2.163 / README §3.36：池化侧坐标分配。非持久 buffer ⇒ 不进
        # state_dict（由 npz 在现场重建），因此 `--init-from` 与 target/EMA 复制都不受影响。
        self.register_buffer("pooled_protect", None, persistent=False)
        if int(pooled_protect_rank) > 0:
            if not pooled_protect_basis:
                raise ValueError("pooled_protect_rank>0 需要 pooled_protect_basis（npz 路径）")
            self.pooled_protect = _pooled_protect_matrix(
                pooled_protect_basis, "image", int(pooled_protect_rank), dim,
                mode=pooled_protect_mode)
        self.adaptive_frame = adaptive_frame
        _init_z_output_center(self, dim, z_output_center, z_output_center_window)
        self.z_mean_feature_norm = bool(z_mean_feature_norm)
        self.z_mean_feature_norm_eps = float(z_mean_feature_norm_eps)
        self.semantic_pool = None
        self.semantic_core_residual = None
        if bool(semantic_core_residual) and not bool(semantic_pool_token):
            raise ValueError("semantic_core_residual 需要 semantic_pool_token=True")
        self.semantic_pool_stopgrad_non_rta = bool(semantic_pool_stopgrad_non_rta)
        if bool(semantic_pool_token):
            if image_frontend != "siglip2":
                raise ValueError("semantic_pool_token 需要 image_frontend=siglip2")
            _tower_dim = int(self.patch_embed.vision.config.hidden_size)
            self.semantic_pool = SemanticAttentionPool(
                _tower_dim, dim,
                block_split=bool(semantic_pool_block_split),
                block_split_basis=str(semantic_pool_block_basis or ""),
                block_split_private_shrink=bool(semantic_pool_block_shrink),
                block_split_shrink_warmup=int(semantic_pool_block_shrink_warmup))
            if bool(semantic_core_residual):
                # §2.2.287 CORE-MS：零初始化每模态 W_m，s⁺ = s + W_m c。
                self.semantic_core_residual = nn.Linear(dim, dim, bias=False)
                nn.init.zeros_(self.semantic_core_residual.weight)
        self.connector_token_adapter = None
        _icr = int(image_connector_token_adapter_rank or 0)
        if _icr > 0:
            if image_frontend != "siglip2":
                raise ValueError(
                    "image_connector_token_adapter_rank>0 需要 image_frontend=siglip2")
            if _icr >= int(hidden_dim):
                raise ValueError(
                    f"image_connector_token_adapter_rank 必须 < hidden_dim={hidden_dim}，"
                    f"得到 {_icr}")
            _tower_dim = int(self.patch_embed.vision.config.hidden_size)
            self.connector_token_adapter = ImageConnectorTokenAdapter(
                hidden_dim, _tower_dim, _icr)
        nn.init.trunc_normal_(self.pos_embed, std=0.02)
        nn.init.trunc_normal_(self.mask_token, std=0.02)

    def forward(self, x, mask=None, return_frontend_pool=False,
                update_frame_stats=False):
        if self.frontend_name == "siglip2":
            # 原始 patch 掩码必须在双向视觉塔注意力之前生效；不能先编码完整图像再覆盖特征。
            if (self.semantic_pool is not None
                    or self.connector_token_adapter is not None):
                tokens, tower_feat = self.patch_embed(
                    x, patch_mask=mask, return_feat=True)  # [B,N,d_hidden], [B,N,D]
                if self.connector_token_adapter is not None:
                    tokens = self.connector_token_adapter(tokens, tower_feat)
            else:
                tokens = self.patch_embed(x, patch_mask=mask)  # [B,N,d_hidden]
                tower_feat = None
        else:
            tokens = self.patch_embed(x).flatten(2).transpose(1, 2)  # [B,N,d_hidden]
            if mask is not None:  # mask: [B,N] bool，True 处替换为 mask_token。
                tokens = torch.where(mask.unsqueeze(-1), self.mask_token, tokens)
        # 无 CLS / pooled readout：保留完整 patch token 序列供关系核心与后续任务读取。
        h = self.frontend(tokens + self.pos_embed)
        gauge_R = getattr(self, "gauge_R", None)
        _pos = getattr(self, "gauge_position", "post_core")
        z_in = self.head(h)
        if gauge_R is not None and _pos == "pre_core":
            z_in = z_in @ gauge_R.to(device=z_in.device, dtype=z_in.dtype)
        z_core = self.core(z_in)
        frame_valid = torch.ones(z_in.shape[:2], dtype=torch.bool, device=z_in.device)
        if self.adaptive_frame is not None:
            if gauge_R is not None:
                raise RuntimeError("adaptive_frame 与 image_gauge_fix 不能同时开启")
            z = self.adaptive_frame(
                z_in, z_core, h, frame_valid, self.head,
                update_stats=bool(update_frame_stats and self.training))
        else:
            z = z_core
            if self.pooled_protect is not None:
                if gauge_R is not None:
                    raise RuntimeError(
                        "pooled_protect 与 image_gauge_fix 不能同时开启：保护维是固定坐标，"
                        "post_core 换基会把它混掉（DEV §2.2.163）")
                z = _pooled_protect_split(z_in, z, self.pooled_protect)
        if self.z_bypass is not None:
            z = z + self.z_bypass(h)
        if self.semantic_pool is not None:
            # §2.2.227：语义池化 token 替换旧样本均值通道，残差保持逐 token 差。
            _sem = self.semantic_pool(tower_feat)
            if self.semantic_core_residual is not None:
                # §2.2.287 CORE-MS：W=0 时严格退化为 ctrl。
                _core_mean = z.mean(dim=1)
                _core_delta = self.semantic_core_residual(_core_mean)
                self._last_semantic_pool_base = _sem
                self._last_semantic_pool_delta = _core_delta.detach()
                _sem = _sem + _core_delta
            if self.semantic_pool_stopgrad_non_rta:
                # Stage 1：非 RTA 损失只看到 detached 语义通道；RTA 从
                # `_last_semantic_pool` 取 attached 向量。
                self._last_semantic_pool = _sem
                z = _sem.detach().unsqueeze(1) + (z - z.mean(dim=1, keepdim=True))
            else:
                z = _sem.unsqueeze(1) + (z - z.mean(dim=1, keepdim=True))
        valid = torch.ones(z.shape[:2], dtype=torch.bool, device=z.device)
        # §2.2.106 谱带证书：开启后前向输出即满足 PR/d ≥ rel²（含 eval）。
        rel = float(getattr(self, "spectral_floor_rel", 0.0) or 0.0)
        if rel > 0.0:
            z, self.last_spectral_floor_info = spectral_floor(z, valid, rel=rel)
        # DEV (10p) 图像侧 gauge fix：post_core 时在 core 输出后换基；pre_core 已在
        # core 输入端施加，这里不再重复。正交帧只换坐标，不改 Gram/PR。
        if gauge_R is not None and _pos != "pre_core":
            z = z @ gauge_R.to(device=z.device, dtype=z.dtype)
        z = self._apply_z_mean_feature_norm(z, valid)
        z = self._apply_z_output_center(z, valid)
        if return_frontend_pool:
            # DEV §2.2.179：规范坐标蒸馏的目标由冻结前端池化算出。
            return z, valid, masked_token_mean(h, valid)
        return z, valid


class SigLIPTextFrontend(nn.Module):
    """Frozen SigLIP text tower + trainable projection to hidden_dim.

    Input IDs must use the matching SigLIP tokenizer.  The tower has its own
    absolute positions, so TextEncoder must not add its content-position
    embedding on top.  Valid masks are returned downstream because pad positions
    still carry nonzero hidden states.
    """

    def __init__(self, model_name, hidden_dim, freeze=True, shared_text=None,
                 native_no_mask=False, adapter_rank=0, adapter_scale=1.0):
        super().__init__()
        self.native_no_mask = bool(native_no_mask)
        if shared_text is not None:
            self.text = shared_text
        else:
            from transformers import AutoModel
            full = _from_pretrained_no_kernels(AutoModel, model_name)
            self.text = full.text_model
        self.freeze = freeze
        if freeze:
            self.text.eval()
            for p in self.text.parameters():
                p.requires_grad_(False)
        text_dim = int(self.text.config.hidden_size)
        self.max_length = int(getattr(self.text.config, "max_position_embeddings", 0) or 0)
        self.proj = nn.Sequential(
            nn.Linear(text_dim, text_dim * 4), nn.GELU(),
            nn.Linear(text_dim * 4, hidden_dim),
        )
        # DEV §2.2.142（TCA）：冻结 connector 上的低秩旁路；B 零初始化使
        # 开启时逐位复现旧输出，训练只更新 A/B。
        self.adapter_rank = int(adapter_rank)
        self.adapter_scale = float(adapter_scale)
        if self.adapter_rank > 0:
            self.adapter_a = nn.Linear(text_dim, self.adapter_rank, bias=False)
            self.adapter_b = nn.Linear(self.adapter_rank, hidden_dim, bias=False)
            nn.init.zeros_(self.adapter_b.weight)
        else:
            self.adapter_a = None
            self.adapter_b = None

    def train(self, mode=True):
        super().train(mode)
        if self.freeze:
            self.text.eval()
        return self

    def forward(self, ids, valid, position_ids=None, return_feat=False):
        """返回 connector 输出；``return_feat=True`` 时一并返回塔原始 hidden。"""
        if self.max_length and ids.size(1) > self.max_length:
            raise ValueError(
                f"SigLIP 文本序列长度 {ids.size(1)} 超过塔位置上限 {self.max_length}；"
                "请下调 --text-max-len，不能复用旧 LLaDA 预设的 1024。"
            )
        attention_mask = None if self.native_no_mask else valid.to(dtype=torch.long)
        # 默认保持 HF 塔的物理绝对位置；只有调用方显式提供时才覆盖。此处仅改
        # 位置编号，不提供 packing 所需的段间 attention mask 或 SSM 状态重置。
        position_kw = {} if position_ids is None else {"position_ids": position_ids}
        if self.freeze:
            with torch.no_grad():
                feat = self.text(
                    input_ids=ids, attention_mask=attention_mask, **position_kw
                ).last_hidden_state
        else:
            feat = self.text(
                input_ids=ids, attention_mask=attention_mask, **position_kw
            ).last_hidden_state
        out = self.proj(feat)
        if self.adapter_rank > 0:
            out = out + self.adapter_scale * self.adapter_b(self.adapter_a(feat))
        return (out, feat) if return_feat else out


class TextEncoder(ZOutputCenterMixin, nn.Module):
    """E^T：把 token id 序列 [B,L] 编译为逐 token 共同 Z 与有效位 mask。

    掩码由「把部分 token 替换为 mask_id」实现，与 BERT 一致。
    主干在 hidden_dim 内混合，再投影到潜空间 d；pad 只通过 valid mask 隔离，
    不在编码器末端做 pooled readout。
    """

    def __init__(self, vocab_size, max_len, dim, heads, depth,
                 mlp_ratio=4.0, hidden_dim=0, backbone="hybrid", attn_layers=2,
                 embed_factor=0, grad_checkpoint=False, shared_encoder=None,
                 ssm_selective=False, ssm_delta_min=0.001,
                 ssm_delta_max=1.0, ssm_spec_gamma=0.05, ssm_token_center=0.0,
                 ssm_scan_residual_scale=1.0, ssm_readout="state",
                 ssm_readout_init_std=0.0, frontend_depth=None, core_depth=0, core_attn_layers=1,
                 text_frontend="patch", siglip2_text_model="google/siglip2-base-patch16-224",
                 freeze_text_tower=True, shared_text_tower=None,
                 native_text_no_mask=False, core_norm_position="pre",
                 core_backbone="", core_norm_kind="layernorm", core_ema_blocks=0,
                 core_qk_norm=False,
                 text_head_input_norm="none", text_head_norm_momentum=0.01,
                 text_head_residual_scale=0.0, text_head_jl_seed=20261211,
                 text_head_lowrank_rank=0, text_head_dense_residual=False,
                 frontend_z_bypass=False, text_connector_adapter_rank=0,
                 text_connector_adapter_scale=1.0, frontend_z_bypass_source="frontend",
                 pooled_protect_rank=0, pooled_protect_basis="",
                 pooled_protect_mode="head", adaptive_frame=None,
                 z_output_center=False, z_output_center_window=200,
                 semantic_pool_token=False,
                 semantic_pool_stopgrad_non_rta=False,
                 semantic_core_residual=False,
                 semantic_pool_block_split=False,
                 semantic_pool_block_basis="",
                 semantic_pool_block_shrink=False,
                 semantic_pool_block_shrink_warmup=40,
                 z_mean_feature_norm=False, z_mean_feature_norm_eps=1e-6):
        super().__init__()
        hidden_dim = hidden_dim or dim
        self.frontend_name = text_frontend
        if text_frontend == "siglip2_text":
            self.patch_embed = SigLIPTextFrontend(
                siglip2_text_model, hidden_dim, freeze=freeze_text_tower,
                shared_text=shared_text_tower, native_no_mask=native_text_no_mask,
                adapter_rank=int(text_connector_adapter_rank),
                adapter_scale=float(text_connector_adapter_scale))
            self.embedding = None
            self.embed_proj = None
            self.pos_embed = None
        else:
            if native_text_no_mask:
                raise ValueError("native_text_no_mask=1 仅支持 text_frontend=siglip2_text")
            # 词嵌入低秩分解（§2.2.7，ALBERT factorized embedding）：V×H → V×F + F×H。
            # 中型档 hidden_dim 大（1024–4096）× 词表大（~126k）时，embedding 可占 ~500M 参数，
            # 低秩分解到 F（如 128）可省一个量级，且不动主干、成熟低风险。
            if 0 < embed_factor < hidden_dim:
                self.embedding = nn.Embedding(vocab_size, embed_factor)
                self.embed_proj = nn.Linear(embed_factor, hidden_dim, bias=False)
            else:
                self.embedding = nn.Embedding(vocab_size, hidden_dim)
                self.embed_proj = None
            # B″-2（math.md §2.2.8.1）：移除 CLS，位置编码覆盖纯 token 序列（max_len）。
            self.pos_embed = nn.Parameter(torch.zeros(1, max_len, hidden_dim))
        ssm_kw = dict(
            ssm_selective=ssm_selective, ssm_delta_min=ssm_delta_min,
            ssm_delta_max=ssm_delta_max, ssm_spec_gamma=ssm_spec_gamma,
            ssm_token_center=ssm_token_center,
            ssm_scan_residual_scale=ssm_scan_residual_scale,
            ssm_readout=ssm_readout,
            ssm_readout_init_std=ssm_readout_init_std,
        )
        self.frontend = build_backbone(
            backbone, hidden_dim, heads, frontend_depth or depth, mlp_ratio,
            attn_layers, grad_checkpoint, **ssm_kw,
        )
        if text_head_input_norm not in ("none", "running_std"):
            raise ValueError("text_head_input_norm 只支持 none|running_std")
        self.head_norm = (
            RunningTokenStandardizer(hidden_dim, momentum=text_head_norm_momentum)
            if text_head_input_norm == "running_std" else None
        )
        if hidden_dim != dim:
            if bool(text_head_dense_residual):
                if float(text_head_residual_scale) != 0.0:
                    raise ValueError(
                        "text_head_dense_residual 与 text_head_residual_scale 不能同时启用")
                self.head = DenseResidualHead(dim, hidden_dim, int(text_head_jl_seed))
            elif int(text_head_lowrank_rank) > 0:
                self.head = LowRankJLHead(
                    dim, hidden_dim, int(text_head_jl_seed), int(text_head_lowrank_rank))
            elif float(text_head_residual_scale) != 0.0:
                self.head = JLResidualHead(
                    dim, hidden_dim, int(text_head_jl_seed), float(text_head_residual_scale))
            else:
                self.head = nn.Linear(hidden_dim, dim)
        else:
            self.head = nn.Identity()
        self.z_bypass_source = str(frontend_z_bypass_source)
        _z_bypass_in = hidden_dim
        if frontend_z_bypass and self.z_bypass_source == "tower":
            _tower = getattr(getattr(self, "patch_embed", None), "text", None)
            if _tower is None:
                raise ValueError(
                    "frontend_z_bypass_source=tower 需要 SigLIP 文本塔")
            _z_bypass_in = int(_tower.config.hidden_size)
        self.z_bypass = (nn.Linear(_z_bypass_in, dim, bias=False)
                         if frontend_z_bypass else None)
        if self.z_bypass is not None:
            nn.init.zeros_(self.z_bypass.weight)
        self.core = (
            shared_encoder if shared_encoder is not None
            else build_backbone(core_backbone or backbone, dim, heads, core_depth, mlp_ratio,
                                core_attn_layers, grad_checkpoint, **ssm_kw,
                                attn_norm_position=core_norm_position,
                                norm_kind=core_norm_kind,
                                ema_blocks=core_ema_blocks,
                                qk_norm=core_qk_norm)
        )
        if self.pos_embed is not None:
            nn.init.trunc_normal_(self.pos_embed, std=0.02)
        # DEV §2.2.163 / README §3.36：池化侧坐标分配（非持久 buffer，不进 state_dict）。
        self.register_buffer("pooled_protect", None, persistent=False)
        if int(pooled_protect_rank) > 0:
            if not pooled_protect_basis:
                raise ValueError("pooled_protect_rank>0 需要 pooled_protect_basis（npz 路径）")
            self.pooled_protect = _pooled_protect_matrix(
                pooled_protect_basis, "text", int(pooled_protect_rank), dim,
                mode=pooled_protect_mode)
        self.adaptive_frame = adaptive_frame
        _init_z_output_center(self, dim, z_output_center, z_output_center_window)
        self.z_mean_feature_norm = bool(z_mean_feature_norm)
        self.z_mean_feature_norm_eps = float(z_mean_feature_norm_eps)
        self.semantic_pool = None
        self.semantic_core_residual = None
        if bool(semantic_core_residual) and not bool(semantic_pool_token):
            raise ValueError("semantic_core_residual 需要 semantic_pool_token=True")
        self.semantic_pool_stopgrad_non_rta = bool(semantic_pool_stopgrad_non_rta)
        if bool(semantic_pool_token):
            if text_frontend != "siglip2_text":
                raise ValueError("semantic_pool_token 需要 text_frontend=siglip2_text")
            if not bool(native_text_no_mask):
                raise ValueError("semantic_pool_token 需要 native_text_no_mask=True")
            _tower_dim = int(self.patch_embed.text.config.hidden_size)
            self.semantic_pool = SemanticAttentionPool(
                _tower_dim, dim,
                block_split=bool(semantic_pool_block_split),
                block_split_basis=str(semantic_pool_block_basis or ""),
                block_split_private_shrink=bool(semantic_pool_block_shrink),
                block_split_shrink_warmup=int(semantic_pool_block_shrink_warmup))
            if bool(semantic_core_residual):
                # §2.2.287 CORE-MS：零初始化每模态 W_m，s⁺ = s + W_m c。
                self.semantic_core_residual = nn.Linear(dim, dim, bias=False)
                nn.init.zeros_(self.semantic_core_residual.weight)

    def forward(self, ids, pad_id=None, valid=None, position_ids=None,
                return_frontend_pool=False, update_frame_stats=False,
                semantic_mask=None):
        """ids ``[B,L]``；``valid=True`` 表示真实内容（mask token 仍有效）。

        ``semantic_mask`` 可选：只让 assistant caption content 进入 SemanticAttentionPool；
        None 时保持旧的全位置注意力池化行为。``valid`` 仍用于前端/主干 mask。

        给 ``valid``/``pad_id`` 时启用 key mask、SSM pad 隔离。patch 前端默认
        使用内容序号 q；SigLIP 前端默认保留预训练塔的物理绝对位置。显式
        ``position_ids`` 会传给对应位置实现，但它不是 packing 段 id 或段间 mask。
        ``pad_id=None`` 且未给 valid/position_ids 时保留完全旧路径。
        """
        if valid is None and pad_id is not None:
            valid = ids != pad_id
        if valid is not None:
            valid = valid.to(device=ids.device, dtype=torch.bool)
            if valid.shape != ids.shape:
                raise ValueError(f"valid 形状 {tuple(valid.shape)} 必须与 ids {tuple(ids.shape)} 相同")
        if position_ids is not None:
            position_ids = position_ids.to(device=ids.device, dtype=torch.long)
            if position_ids.shape != ids.shape:
                raise ValueError(
                    f"position_ids 形状 {tuple(position_ids.shape)} 必须与 ids {tuple(ids.shape)} 相同"
                )
        if self.frontend_name == "siglip2_text":
            if valid is None:
                valid = torch.ones(ids.shape, dtype=torch.bool, device=ids.device)
            if self.z_bypass is not None and self.z_bypass_source == "tower":
                x, _tower_feat = self.patch_embed(
                    ids, valid, position_ids=position_ids, return_feat=True)
            elif self.semantic_pool is not None:
                x, _tower_feat = self.patch_embed(
                    ids, valid, position_ids=position_ids, return_feat=True)
            else:
                x = self.patch_embed(ids, valid, position_ids=position_ids)
                _tower_feat = None
            h = self.frontend(x, valid=valid)
            if self.head_norm is not None:
                h = self.head_norm(h, valid=valid)
            z_in = self.head(h)
            z_core = self.core(z_in, valid=valid)
            if self.adaptive_frame is not None:
                z = self.adaptive_frame(
                    z_in, z_core, h, valid, self.head,
                    update_stats=bool(update_frame_stats and self.training))
            else:
                z = _pooled_protect_split(z_in, z_core, self.pooled_protect)
            if self.z_bypass is not None:
                z = z + self.z_bypass(
                    _tower_feat if self.z_bypass_source == "tower" else h)
            if self.semantic_pool is not None:
                # §2.2.227：文本按 valid token 取旧均值与残差；语义 token 来自
                # no-mask 原始塔 hidden 的注意力池化；有效位置残差和为零。
                # DEV §4.1.18：chat 模板下 semantic_mask 只保留 assistant caption content。
                _sem_mask = None
                if semantic_mask is not None:
                    _sem_mask = semantic_mask.to(device=ids.device, dtype=torch.bool)
                    if tuple(_sem_mask.shape) != tuple(ids.shape):
                        raise ValueError(
                            f"semantic_mask 形状 {tuple(_sem_mask.shape)} 必须与 ids {tuple(ids.shape)} 一致")
                _sem = self.semantic_pool(_tower_feat, mask=_sem_mask)
                _vf = valid.to(dtype=z.dtype).unsqueeze(-1)
                _mean_u = (z * _vf).sum(dim=1, keepdim=True) / _vf.sum(
                    dim=1, keepdim=True).clamp_min(1.0)
                _res = torch.where(valid.unsqueeze(-1), z - _mean_u,
                                   torch.zeros_like(z))
                if self.semantic_core_residual is not None:
                    # §2.2.287 CORE-MS：W=0 时严格退化为 ctrl。
                    _core_delta = self.semantic_core_residual(_mean_u.squeeze(1))
                    self._last_semantic_pool_base = _sem
                    self._last_semantic_pool_delta = _core_delta.detach()
                    _sem = _sem + _core_delta
                if self.semantic_pool_stopgrad_non_rta:
                    self._last_semantic_pool = _sem
                    z = _sem.detach().unsqueeze(1) + _res
                else:
                    z = _sem.unsqueeze(1) + _res
            z = self._apply_z_mean_feature_norm(z, valid)
            z = self._apply_z_output_center(z, valid)
            if return_frontend_pool:
                return z, valid, masked_token_mean(h, valid)
            return z, valid
        x = self.embedding(ids)
        if self.embed_proj is not None:
            x = self.embed_proj(x)  # 低秩分解：F → H
        L = x.size(1)
        if position_ids is None:
            if valid is not None:
                position_ids = content_position_ids(valid)
            else:
                position_ids = torch.arange(L, device=ids.device).unsqueeze(0).expand_as(ids)
        pos = F.embedding(position_ids, self.pos_embed[0])
        if valid is None:
            valid = torch.ones(ids.shape, dtype=torch.bool, device=ids.device)
        h = self.frontend(x + pos, valid=valid)
        if self.head_norm is not None:
            h = self.head_norm(h, valid=valid)
        z_in = self.head(h)
        z_core = self.core(z_in, valid=valid)
        if self.adaptive_frame is not None:
            z = self.adaptive_frame(
                z_in, z_core, h, valid, self.head,
                update_stats=bool(update_frame_stats and self.training))
        else:
            z = _pooled_protect_split(z_in, z_core, self.pooled_protect)
        if self.z_bypass is not None:
            z = z + self.z_bypass(h)
        z = self._apply_z_mean_feature_norm(z, valid)
        z = self._apply_z_output_center(z, valid)
        if return_frontend_pool:
            return z, valid, masked_token_mean(h, valid)
        return z, valid
