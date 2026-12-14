r"""逐概念角宽度原语（DEV §2.2.113）。

被"导出自锚"（`dev/export_shape_width_anchor.py`）与宽度证书的门禁分析共用，
保证 $\bar R$ / $\kappa$ 只有一份口径：

- \(\bar R_c=\frac1{n_c}\sum_i\cos(z_i-o,\ m_c-o)\)，
  \(m_c\) 是词 \(c\) 的 pooled 行均值（与训练损失同一中心化坐标）；
- \(\kappa_c=\frac{r-1}{1-\bar R_c}\)，\(r\) 是测量子空间维数。

**边界（诚实）**：\(\bar R\) 依赖原点 \(o\) 的选取方式（T1 只保证"原点随数据一起
搬运"时不变），所以自锚与训练必须用同一 \(o\) 口径；各向异性重标定会改变 \(\bar R\)
（§2.2.113 T3 的数值见证），跨坐标系比较必须先固定度量。
"""

from __future__ import annotations

import json
import math

import torch


def load_lexicon(path: str) -> tuple[list[str], list[int]]:
    r"""读训练用的词表 JSON，返回 ``(words, ids)``。

    支持两种格式：``{"words": [...], "ids": [...]}``（训练入口
    ``--shared-concept-lexicon`` 读的就是其中 ``ids``）与纯 id 列表。
    行序就是 ``shared_concept_lexicon_ids`` 的行序——自锚文件必须与它逐位一致，
    否则某个词的宽度上限会落到另一个词上。
    """
    with open(path, "r", encoding="utf-8") as handle:
        blob = json.load(handle)
    if isinstance(blob, dict):
        ids = [int(x) for x in (blob.get("ids", ()) or ())]
        words = [str(x) for x in (blob.get("words", ()) or ())]
    else:
        ids = [int(x) for x in blob]
        words = []
    if len(ids) < 2:
        raise ValueError("词表至少需要两个 id")
    if words and len(words) != len(ids):
        raise ValueError(
            f"词表 words({len(words)}) 与 ids({len(ids)}) 长度不一致")
    return words, ids


def word_rbar(z: torch.Tensor, present: torch.Tensor, *,
              origin: torch.Tensor | None = None,
              eps: float = 1e-6) -> tuple[torch.Tensor, torch.Tensor]:
    r"""逐词返回 ``(rbar, counts)``。

    ``z`` 是 ``[N,d]`` 的 pooled Z，``present`` 是 ``[N,C]`` 的行-词隶属
    （bool 或 0/1，同句多词可为多热）。``origin`` 是 ``[d]`` 的中心化原点，
    ``None`` 表示不居中（原点 = 0）。

    ``rbar_c = mean_{i: c∈i} cos(z_i - o, m_c - o)``，``m_c`` 是该词行的均值。
    空词或类均值范数低于 ``eps`` 的词返回 ``rbar=nan, counts=0``；下游必须按
    缺失处理，不得把它当成"宽度为零"。
    """
    if z.ndim != 2:
        raise ValueError("z 必须是 [N,d]")
    if present.shape[0] != z.size(0):
        raise ValueError("present 的行数必须等于 z 的行数")
    work = z.detach().double()
    if origin is not None:
        o = torch.as_tensor(origin, dtype=torch.float64).reshape(-1)
        if o.numel() != z.size(1):
            raise ValueError("origin 长度必须等于 z 的维度")
        work = work - o.view(1, -1)
    w = present.detach().to(dtype=torch.float64)
    if bool((w < 0).any()):
        raise ValueError("present 不能有负值")
    n_c = w.sum(dim=0)
    rbar = torch.full((w.size(1),), float("nan"), dtype=torch.float64)
    counts = n_c.to(torch.long)
    for c in range(w.size(1)):
        rows = w[:, c] > 0
        if int(rows.sum()) < 2:
            continue
        block = work[rows]
        mean = block.mean(dim=0)
        mean_norm = float(mean.norm())
        if mean_norm <= eps:
            continue
        cos = (block @ mean) / (block.norm(dim=1) * mean_norm).clamp_min(eps)
        rbar[c] = cos.mean()
    return rbar, counts


def kappa_from_rbar(rbar: torch.Tensor, r: int) -> torch.Tensor:
    r"""\(\kappa=(r-1)/(1-\bar R)\)；只作诊断。

    门禁里的"κ 比" \(\kappa_c/\kappa_c^0=(1-\bar R_c^0)/(1-\bar R_c)\) 与 ``r``
    无关（§2.2.113 T7 的推论），所以不要用绝对 κ 值跨数据集比较。
    """
    if int(r) < 2:
        raise ValueError("kappa 需要 r>=2")
    rbar = torch.as_tensor(rbar, dtype=torch.float64)
    return (float(r) - 1.0) / (1.0 - rbar).clamp_min(1e-9)


def finite_or_none(value: float) -> float | None:
    """JSON 不接受 NaN；缺失值写成 ``null``。"""
    value = float(value)
    return value if math.isfinite(value) else None
