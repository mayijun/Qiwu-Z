"""源 token → 词表行的 logsumexp 读出路径（DEV §2.2.95，opt-in，默认不接入）。

背景：C328/C337 把"不读 source 的常数解"钉在 top1=1/K、CE=ln K，而 reader→decoder
的注意力通路即使直接看见源 token 也无法把 CE 压到 ln K 以下（train-fit 也不动）。
同期 token cloze（§2.2.87）用一个线性投影 P + logsumexp 池化在同一批冻结 token 上
得到 55–62% 的候选 top1。本模块把该函数类做成 decoder logits 的**加性读出项**：

    u_k = tau * logsumexp_{j in 有效源} cos(P s_j, w_k) / tau
    logits'_k = logits_k + weight * u_k

w_k 为文本 head 的候选行（调用方 detach）。cos 归一化让 u 有界 [-1, 1]，不随 token
数/范数漂移；tau→0 时退化为 max_j cos(P s_j, w_k)，即"每个词挑一个最像的源 token"。
逐 token 梯度只在 token softmax 权重上分配（§2.2.87 T1–T4），因此每个源 token 都能
拿到词特定的梯度，而不是注意力汇聚后的共模梯度。

边界：这是读出接口，不证明语义 grounding、实例检索、开放词表或训练收益；空有效源
返回图连接的零（与 `model/token_cloze.py` 的约定一致）。
"""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


def source_view_tokens(tokens: torch.Tensor, valid: torch.Tensor, view: str
                       ) -> tuple[torch.Tensor, torch.Tensor]:
    """按 DEV §2.2.110 变换源 token 视图（无参数、可微）。

    ``centered``：减去每样本有效 token 均值（去掉 bag 码、保留逐 token 变化）；
    ``mean``：把每个 token 换成该样本均值（只留 bag 码）；
    ``off``：逐位返回输入。

    依据 D6：均匀 reader 下 ``mean`` 视图的消息与原始视图的消息只差 bag 项，
    而 ``centered`` 视图让"均匀注意力"变成零消息——以它为训练源时，任何
    优于 zero-attention 的收益都必须来自非均匀（选择性）注意力。
    """
    if view == "off":
        return tokens, valid
    if view not in ("centered", "mean"):
        raise ValueError("source view 只支持 off|centered|mean")
    mask = valid.unsqueeze(-1).to(tokens.dtype)
    count = valid.sum(dim=1, keepdim=True).clamp_min(1).to(tokens.dtype)
    mean = (tokens * mask).sum(dim=1, keepdim=True) / count.unsqueeze(-1)
    if view == "centered":
        return (tokens - mean) * mask, valid
    return mean.expand_as(tokens) * mask, valid


class SourceWordReadout(nn.Module):
    """学习投影 P；恒等初始化，保持默认路径的读出语义。"""

    def __init__(self, dim: int, init_identity: bool = True):
        super().__init__()
        self.proj = nn.Linear(dim, dim, bias=False)
        if init_identity:
            nn.init.eye_(self.proj.weight)

    def forward(self, tokens: torch.Tensor) -> torch.Tensor:
        return self.proj(tokens)


def _chunk_logsumexp(tok: torch.Tensor, rows: torch.Tensor,
                     valid: torch.Tensor, tau: float) -> torch.Tensor:
    """单个 token 分块的读出：返回 [B,c] 的 ``logsumexp_j cos(tok, rows)/tau``。"""
    cos = tok @ rows.t()  # [B,c,V]；rows 已归一化
    cos = cos.masked_fill(~valid.unsqueeze(-1), float("-inf"))
    return torch.logsumexp(cos / tau, dim=1)


def source_word_scores(
    proj: torch.nn.Module,
    tokens: torch.Tensor,
    valid: torch.Tensor,
    head_weight: torch.Tensor,
    *,
    tau: float = 1.0,
    chunk: int = 64,
    eps: float = 1e-6,
    recompute: bool = True,
) -> torch.Tensor:
    """返回 [B, V] 的读出分数；对 token 顺序置换不变，对无效 token 不变。

    ``tokens`` [B,S,d]；``valid`` [B,S] bool；``head_weight`` [V,d]（调用方决定是否
    detach）；``tau>0``；``chunk`` 控制 [B,chunk,V] 中间张量的显存。
    """
    if tokens.ndim != 3 or head_weight.ndim != 2:
        raise ValueError("tokens 必须 [B,S,d]，head_weight 必须 [V,d]")
    if tau <= 0:
        raise ValueError("tau 必须为正")
    if chunk <= 0:
        raise ValueError("chunk 必须为正")
    b, s, _ = tokens.shape
    v = head_weight.shape[0]
    valid = valid.to(device=tokens.device, dtype=torch.bool)
    if valid.shape != (b, s):
        raise ValueError(f"valid 必须为 {(b, s)}，得到 {tuple(valid.shape)}")

    proj_tok = proj(tokens).float()  # [B,S,d]；fp32 计算 logsumexp，避免 bf16 丢精度
    proj_tok = F.normalize(proj_tok, dim=-1, eps=eps)
    rows = F.normalize(head_weight.float(), dim=-1, eps=eps)  # [V,d]
    # 反向重算分块：把 [B,S,V] 的保存量降到 [B,chunk,V]，代价是多一次分块 matmul。
    use_ckpt = bool(recompute) and torch.is_grad_enabled() and proj_tok.requires_grad
    out = tokens.new_full((b, v), float("-inf"))
    for start in range(0, s, chunk):
        end = min(start + chunk, s)
        tok = proj_tok[:, start:end]
        val = valid[:, start:end]
        if use_ckpt:
            lse = torch.utils.checkpoint.checkpoint(
                _chunk_logsumexp, tok, rows, val, float(tau),
                use_reentrant=False)
        else:
            lse = _chunk_logsumexp(tok, rows, val, float(tau))
        out = torch.logsumexp(torch.stack([out, lse]), dim=0)
    has_valid = valid.any(dim=1, keepdim=True)
    out = torch.where(has_valid, out, torch.zeros_like(out))
    return float(tau) * out


def add_source_word_readout(
    logits: torch.Tensor,
    ce_valid: torch.Tensor,
    readout: torch.Tensor,
    weight: float,
) -> torch.Tensor:
    """把 [B,V] 读出按 CE 位置的行索引加到 [N,V] logits 上（N=ce_valid.sum()）。"""
    if readout is None or weight == 0.0:
        return logits
    if readout.ndim != 2:
        raise ValueError("readout 必须 [B,V]")
    if logits.ndim != 2 or logits.size(1) != readout.size(1):
        raise ValueError(
            f"logits {tuple(logits.shape)} 与 readout {tuple(readout.shape)} 词表维不一致")
    rows = ce_valid.to(dtype=torch.bool).nonzero(as_tuple=False)[:, 0]
    if rows.numel() != logits.size(0):
        raise ValueError("ce_valid 行数与 logits 行数不一致")
    if rows.numel() and int(rows.max()) >= readout.size(0):
        raise ValueError("readout batch 维小于 ce_valid 行索引")
    return logits + float(weight) * readout[rows].to(dtype=logits.dtype)
