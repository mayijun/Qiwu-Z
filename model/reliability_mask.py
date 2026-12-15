r"""G3 组级可靠性掩码的决策器（DEV §2.2.124.4；纯决策，未接前向）。

attention 核心做故障隔离时要回答一个二值问题：某个 kv 组在当前路由下**从未
知可靠源**读数，应该整组掩掉，还是照常读？本模块把 v26/v37/v42 的粒度结论
与 v43/v44 的代价规则合成一个可审计决策，不碰模型结构。

数学（v43 的加性代价模型，Lean `MaskCost` 已过）。对一个决策单元（一个 kv
组，在**全部层**上同时掩 / 不掩），记故障先验 $\pi$、检测器漏检率 $p_{\rm fn}$、
误报率 $p_{\rm fp}$、泄漏 $\ell$（故障未拦截的期望误差增量）、掩码成本 $c$
（该组不参与读出的期望误差增量）：

* 不掩：$u=\pi\ell$；
* 掩：$m=c[\pi(1-p_{\rm fn})+(1-\pi)p_{\rm fp}]+\pi p_{\rm fn}\ell$
  （只有检测到故障或误报才支付成本；漏检仍然泄漏）。

于是 $u-m=\pi(1-p_{\rm fn})\ell-c[\pi(1-p_{\rm fn})+(1-\pi)p_{\rm fp}]$，
**掩码严格更好 ⟺ $\kappa c<\ell$**，$\kappa=1+\frac{(1-\pi)p_{\rm fp}}{\pi(1-p_{\rm fn})}$。
$\kappa$ 对 $\pi$ 递减、对 $p_{\rm fp}$ 与 $p_{\rm fn}$ 递增（Lean 三条单调性）：
故障更常见更容易掩，检测器越差越难掩。相等时取**不掩**（不付成本）。

粒度不变量。决策单元是组而不是行/头：输出 `mask` 是 $[L][G]$ 的布尔矩阵且
**每列恒定**——v42 的"只掩最后一层 $L=3$ 仍留 .649/.606/.649、只掩第一层
.667/.667/.686"说明逐层分别决策会漏；v26 的"只掩 head0 在 180° 留 3.07/1.20"
与 v37 的"MHA 单 head 只消除 .111、MQA 必须全 head"说明掩码要覆盖组内全部
query head。`to_attention_mask` 负责把组决策展开到 head 维，供
$[B,H,L_q,L_k]$ 广播；它拒绝任何列不恒定的输入。

端点支配（v43）。$G$ 个同质单元只掩 $k$ 个时总误差 $E(k)=k\,m+(G-k)u$
是 $k$ 的仿射函数，最小值必在 $k=0$ 或 $k=G$（Lean `endpoint_dominance`）：
组级决策只需比较两个端点，不做"部分掩"。异质组（v44：leak/cost 差 10–30 倍）
不破坏结论——总误差是各组之和，逐组取端点即可。

fail-closed（v79 同一纪律）。以下单元一律**掩**并写入 `reasons`，令
`plan.ok=False`：`calibrated=False`、leak/cost 非有限或为负、组缺失（没有
上报单元）。`ok=False` 表示"有单元被强制掩"，不是"计划无效"。
$\kappa$ 必须由调用方用 held-out 代价与检测器 ROC 标定（v15/v16/v17/v18），
本模块不猜。

多故障。v45：逐 (组, 模态) 的 κ 规则在 $\kappa$=1.5 时与联合最优 12/12 一致
（后悔 ≤1.6%），$\kappa$=20 时求和会被主导组否决（后悔 8.88×）⇒ 本模块只接受
**调用方已聚合**的单条 leak；逐模态汇总策略属于调用方，模块不隐式合并。

边界：加性线性化不覆盖 v25 的深度超线性泄漏、异质单元 leak/cost 的估计误差、
检测器 ROC 的统计置信，也不承诺任何训练收益；本模块**未接前向**，默认不改
任何模型行为。
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Sequence, Tuple

__all__ = [
    "MaskUnit",
    "MaskDecision",
    "MaskPlan",
    "mask_threshold",
    "decide_mask",
    "to_attention_mask",
    "expected_error",
]


@dataclass(frozen=True)
class MaskUnit:
    """一个 kv 组的代价上报：`leak` 与 `cost` 都是期望误差增量。"""
    group: int
    leak: float
    cost: float
    calibrated: bool = True


@dataclass(frozen=True)
class MaskDecision:
    group: int
    masked: bool
    leak: float
    cost: float
    threshold: float
    reason: str


@dataclass(frozen=True)
class MaskPlan:
    threshold: float
    layers: int
    groups: int
    mask: Tuple[Tuple[bool, ...], ...]
    decisions: Tuple[MaskDecision, ...]
    reasons: Tuple[str, ...]
    ok: bool

    def masked_groups(self) -> Tuple[int, ...]:
        if not self.mask:
            return ()
        return tuple(g for g, m in enumerate(self.mask[0]) if m)


def mask_threshold(pi: float, p_fp: float, p_fn: float) -> float:
    r"""$\kappa=1+\frac{(1-\pi)p_{\rm fp}}{\pi(1-p_{\rm fn})}$（v43）。

    非法配置直接报错而不是静默放行：$\pi\notin(0,1]$、$p_{\rm fp}\notin[0,1)$、
    $p_{\rm fn}\notin[0,1)$ 都是调用方 bug，掩码方向由它们决定。
    """
    pi = float(pi)
    p_fp = float(p_fp)
    p_fn = float(p_fn)
    if not (0.0 < pi <= 1.0):
        raise ValueError("reliability_mask: pi 必须在 (0, 1]")
    if not (0.0 <= p_fp < 1.0):
        raise ValueError("reliability_mask: p_fp 必须在 [0, 1)")
    if not (0.0 <= p_fn < 1.0):
        raise ValueError("reliability_mask: p_fn 必须在 [0, 1)")
    return 1.0 + (1.0 - pi) * p_fp / (pi * (1.0 - p_fn))


def decide_mask(units: Sequence[MaskUnit], *, layers: int, groups: int,
                pi: float, p_fp: float, p_fn: float,
                require_calibrated: bool = True) -> MaskPlan:
    """逐组给出掩 / 不掩，返回 $[L][G]$ 的列恒定掩码矩阵。

    单元缺失、未标定或数值非法时**掩**（fail-closed）并记 `reasons`；
    `require_calibrated=False` 只给"已知标定"的调用方用，等价于显式豁免
    未标定单元，属有意后门。
    """
    if layers < 1:
        raise ValueError("reliability_mask: layers 必须 >= 1")
    if groups < 1:
        raise ValueError("reliability_mask: groups 必须 >= 1")
    threshold = mask_threshold(pi, p_fp, p_fn)

    by_group: dict[int, MaskUnit] = {}
    for unit in units:
        if not (0 <= unit.group < groups):
            raise ValueError(f"reliability_mask: group {unit.group} 越界")
        if unit.group in by_group:
            raise ValueError(f"reliability_mask: group {unit.group} 重复上报")
        by_group[unit.group] = unit

    reasons = []
    decisions = []
    masked_col = []
    for g in range(groups):
        unit = by_group.get(g)
        if unit is None:
            masked_col.append(True)
            decisions.append(MaskDecision(g, True, float("nan"), float("nan"),
                                          threshold, "missing_unit_masked"))
            reasons.append(f"missing_unit:{g}")
            continue
        leak = float(unit.leak)
        cost = float(unit.cost)
        if not (math.isfinite(leak) and math.isfinite(cost)) or leak < 0 or cost < 0:
            masked_col.append(True)
            decisions.append(MaskDecision(g, True, leak, cost, threshold,
                                          "invalid_unit_masked"))
            reasons.append(f"invalid_unit:{g}")
            continue
        if require_calibrated and not unit.calibrated:
            masked_col.append(True)
            decisions.append(MaskDecision(g, True, leak, cost, threshold,
                                          "uncalibrated_unit_masked"))
            reasons.append(f"uncalibrated_unit:{g}")
            continue
        masked = leak > threshold * cost
        masked_col.append(masked)
        decisions.append(MaskDecision(g, masked, leak, cost, threshold,
                                      "leak_above_threshold" if masked
                                      else "cost_within_budget"))

    column = tuple(masked_col)
    mask = tuple(column for _ in range(layers))
    return MaskPlan(threshold, layers, groups, mask, tuple(decisions),
                    tuple(reasons), not reasons)


def to_attention_mask(mask: Sequence[Sequence[bool]], *,
                      heads_per_group: int) -> Tuple[Tuple[bool, ...], ...]:
    """把 $[L][G]$ 组掩码展开成 $[L][H]$ 的 query-head 掩码。

    要求每列恒定（v42：不允许逐层分别决策）；不满足即报错，不静默修补。
    调用方再按 $[B,H,L_q,L_k]$ 广播，每个被掩 head 的整行 key 位置置 True
    （既是"该 head 不读该源"，也是 v26 的全 head 覆盖）。
    """
    if heads_per_group < 1:
        raise ValueError("reliability_mask: heads_per_group 必须 >= 1")
    if not mask:
        raise ValueError("reliability_mask: mask 不能为空")
    layers = len(mask)
    groups = len(mask[0])
    if groups < 1:
        raise ValueError("reliability_mask: 每组至少 1 个 kv 组")
    out = []
    for layer, row in enumerate(mask):
        if len(row) != groups:
            raise ValueError("reliability_mask: 各行组数不一致")
        expanded = []
        for g, flag in enumerate(row):
            if bool(flag) != bool(mask[0][g]):
                raise ValueError(
                    f"reliability_mask: 第 {layer} 层第 {g} 组与前层不一致")
            expanded.extend([bool(flag)] * heads_per_group)
        out.append(tuple(expanded))
    return tuple(out)


def expected_error(*, leak: float, cost: float, pi: float, p_fp: float,
                   p_fn: float, masked_units: int, units: int) -> float:
    r"""加性模型的期望总误差（审计 / 测试用，不参与决策）。

    `masked_units` 个单元掩、其余不掩：$E=k\,m+(G-k)u$。`units`=0 时返回 0。
    """
    if units < 0:
        raise ValueError("reliability_mask: units 必须 >= 0")
    if not (0 <= masked_units <= units):
        raise ValueError("reliability_mask: masked_units 必须在 [0, units]")
    if units == 0:
        return 0.0
    u = pi * leak
    m = cost * (pi * (1.0 - p_fn) + (1.0 - pi) * p_fp) + pi * p_fn * leak
    return masked_units * m + (units - masked_units) * u
