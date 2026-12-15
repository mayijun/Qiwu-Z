"""对应型证据的计算原语（DEV §2.2.141.2 / v103–v104；只读统计，不改前向）。

`modality_access.plan_semantic_attach` 需要三个数：配对检索 top1、置换零的
$(1-\alpha)$ 分位、配对数。本模块把这三件事放在**唯一**实现里，避免标定
（v103/v104 的探针）与部署（接入规划）各写一套口径。

口径（必须与 v103/v104 一致）：

- top1：$y_i$ 在全部 $x_j$ 里按 cosine 排名第 1 的比例；**并列不算更优**，
  即 `(sim > diag).sum() == 0`；
- 置换零：把 $y$ 的行随机置换等价于相似度矩阵的**列置换**，因此只需算一次
  $\mathrm{sim}=Y X^\top$，之后每次置换是 $O(n)$；
- 分位：在 `shuffles` 个置换样本上取经验 $(1-\alpha)$ 分位（Monte Carlo）。

边界：零分布是 Monte Carlo 分位，不是解析上界；配对不独立（同图多 caption）
或多次比较时需要调用方收紧 $\alpha$；本模块不判断"语义是否正确"。
"""

from __future__ import annotations

import math
from typing import Tuple

import torch


def similarity(x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    """cosine 相似度矩阵 `(n, n)`：第 i 行是 $y_i$ 对全部 $x_j$。"""
    if x.dim() != 2 or y.dim() != 2:
        raise ValueError("correspondence: x/y 必须是二维 (n, d)")
    if x.shape[0] != y.shape[0]:
        raise ValueError(
            f"correspondence: x/y 行数必须一致，收到 {x.shape[0]} vs {y.shape[0]}")
    xn = x / x.norm(dim=1, keepdim=True).clamp_min(1e-8)
    yn = y / y.norm(dim=1, keepdim=True).clamp_min(1e-8)
    return yn @ xn.T


def retrieval_top1(x: torch.Tensor, y: torch.Tensor) -> float:
    """$y\\to x$ 的 top1 命中率（并列不算更优，与 v103 口径一致）。"""
    sim = similarity(x, y)
    diag = torch.diagonal(sim)
    return float(((sim > diag.unsqueeze(1)).sum(dim=1) == 0).float().mean())


def permutation_null_top1(x: torch.Tensor, y: torch.Tensor, *,
                          shuffles: int = 400, alpha: float = 0.05,
                          seed: int = 0) -> Tuple[float, float]:
    """置换零的均值与 $(1-\\alpha)$ 分位（列置换，$O(\\mathrm{shuffles}\\cdot n)$）。"""
    if shuffles < 1:
        raise ValueError("correspondence: shuffles 必须 >= 1")
    if not (0.0 < alpha < 1.0):
        raise ValueError("correspondence: alpha 必须在 (0,1)")
    sim = similarity(x, y)
    n = sim.shape[0]
    if n < 2:
        raise ValueError("correspondence: 至少需要 2 对")
    best = sim.max(dim=1).values
    rows = torch.arange(n)
    g = torch.Generator().manual_seed(seed)
    rates = torch.empty(shuffles, dtype=torch.float64)
    for k in range(shuffles):
        perm = torch.randperm(n, generator=g)
        picked = sim[rows, perm]
        rates[k] = float((picked >= best).float().mean())
    q = float(torch.quantile(rates, torch.tensor(1.0 - alpha, dtype=torch.float64)))
    return float(rates.mean()), q


def correspondence_evidence(x: torch.Tensor, y: torch.Tensor, *,
                            frame_gap: float, shuffles: int = 400,
                            alpha: float = 0.05, candidates: int = 1,
                            seed: int = 0, readout_fit_pairs: int = 0,
                            null_source: str = "row_permutation"):
    """把 (top1, 零分位, 配对数, 跨半帧差) 打包成 `CorrespondenceEvidence`。

    `candidates=K` 时用 Šidák 水平 $1-(1-\\alpha)^{1/K}$ 取分位（v105），并把
    实际水平与候选数写进证据；`plan_semantic_attach` 会核对它们，防止"用单候选
    的 q95 去筛 K 个"。

    **读出过程（v113）**：本函数只能算**行置换零**（给定特征上置换 $y$ 的行），
    它对应"读出是固定变换"（居中/白化/冻结映射）。若 $x$ 或 $y$ 是由**配对拟合**
    出来的（v112：student Z 的对应只有有监督读出看得见），必须由调用方用
    "打乱配对后重拟合"算零并显式传 `readout_fit_pairs>0, null_source="shuffled_fit"`；
    否则规划器会以 `correspondence_null_mismatch` 拒绝——行置换零会把映射容量
    误读成节点对应。
    """
    from .modality_access import CorrespondenceEvidence

    if not (frame_gap >= 0.0 and math.isfinite(frame_gap)):
        raise ValueError("correspondence: frame_gap 必须是非负有限值")
    if int(candidates) < 1:
        raise ValueError("correspondence: candidates 必须 >= 1")
    level = 1.0 - (1.0 - alpha) ** (1.0 / int(candidates))
    _, q = permutation_null_top1(x, y, shuffles=shuffles, alpha=level, seed=seed)
    return CorrespondenceEvidence(top1=retrieval_top1(x, y), null_q95=q,
                                  n_pairs=int(x.shape[0]),
                                  frame_gap=float(frame_gap),
                                  alpha=float(level),
                                  candidates=int(candidates),
                                  readout_fit_pairs=int(readout_fit_pairs),
                                  null_source=str(null_source))
