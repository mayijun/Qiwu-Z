r"""跨边定帧的环一致性与单边故障定位（DEV §2.2.141；纯检查，未接训练）。

每条边给出相对帧 $R_{ab}$（约定：$y_b = y_a R_{ab}$，行向量）。若存在全局
节点帧 $F_i$（$y_i = x F_i$），则 $R_{ab}=F_a^\top F_b$，任何环的环积
$\Pi=R_{ab}R_{bc}R_{ca}=1$。这就是"定帧可自检"的全部依据：

- 环积在**全局重定帧**下不变（Lean `GaugeCycle.edge_invariant`）⇒ 残差是
  可观测的，不依赖选哪个全局规范；
- 单边故障 $R\mapsto CR$ 把环积精确抬成 $C$（Lean `GaugeCycle.cycle_shift`）
  ⇒ 故障**一定**在环上留下残差；
- 但**树没有环**：$k$ 个节点的生成树只有 $k-1$ 条边、零个独立环，任何单边
  故障都能被"整体重定帧"吸收 ⇒ 树结构下不可检测（v66 的 d=... 实验）。
- **一个环只能检出、不能定位**：残差只说明"环上某条边坏了"；定位来自
  多个坏环的**交集**（$\bigcap_{\text{bad cycles}}\text{edges}$），所以需要
  冗余环（每多一条边多一个独立环）。

多故障时交集必空（每个环只命中部分故障），必须改求**最小命中集**（v67：
$m$=3 的星形图上双故障的定位率取决于是否唯一可解，见 `min_hitting_sets`）。

多故障时交集必空（每个环只命中部分故障），必须改求**最小命中集**（v67：
$m$=3 的星形图上双故障的定位率取决于是否唯一可解，见 `min_hitting_sets`）。

本模块只做检查：不估计帧（那是 `frame_estimator`）、不读注册表、不改前向。
"""

from __future__ import annotations

import itertools
from dataclasses import dataclass
from typing import Iterable, Mapping, Sequence, Tuple

import torch


@dataclass(frozen=True)
class CycleCheck:
    cycle: Tuple[str, ...]
    residual: float
    ok: bool
    edges: Tuple[Tuple[str, str], ...] = ()


@dataclass(frozen=True)
class Localization:
    detected: bool
    suspects: Tuple[Tuple[str, str], ...]
    bad_cycles: int
    ambiguous: bool
    solutions: Tuple[Tuple[Tuple[str, str], ...], ...] = ()
    solutions: Tuple[Tuple[Tuple[str, str], ...], ...] = ()


def _key(a: str, b: str) -> Tuple[str, str]:
    return (a, b) if a <= b else (b, a)


def _rotation(edges: Mapping[Tuple[str, str], torch.Tensor], a: str,
              b: str) -> torch.Tensor:
    r"""取 $R_{ab}$；存的是 $R_{ba}$ 时转置。"""
    direct = (a, b)
    if direct in edges:
        return edges[direct]
    rev = (b, a)
    if rev in edges:
        return edges[rev].transpose(0, 1)
    raise KeyError(f"frame_consistency: 缺少边 {a}->{b}")


def cycle_residual(edges: Mapping[Tuple[str, str], torch.Tensor],
                   cycle: Sequence[str]) -> float:
    r"""环积 $\lVert R_{ab}R_{bc}\cdots-1\rVert_F$（`cycle` 首尾自动闭合）。"""
    nodes = list(cycle)
    if len(nodes) < 3:
        raise ValueError("frame_consistency: 环至少需要 3 个节点")
    prod = None
    for i, a in enumerate(nodes):
        b = nodes[(i + 1) % len(nodes)]
        step = _rotation(edges, a, b)
        prod = step if prod is None else prod @ step
    ident = torch.eye(prod.shape[0], dtype=prod.dtype)
    return float(torch.linalg.matrix_norm(prod - ident))


def check_cycles(edges: Mapping[Tuple[str, str], torch.Tensor],
                 cycles: Iterable[Sequence[str]], *,
                 tol: float = 1e-2) -> Tuple[CycleCheck, ...]:
    r"""逐环检查；`tol` 是 $\lVert\Pi-1\rVert_F$ 的阈值（用空载残差标定）。"""
    out = []
    for cyc in cycles:
        nodes = tuple(cyc)
        res = cycle_residual(edges, nodes)
        keys = tuple(_key(nodes[i], nodes[(i + 1) % len(nodes)])
                     for i in range(len(nodes)))
        out.append(CycleCheck(cycle=nodes, residual=res, ok=res <= tol,
                              edges=keys))
    return tuple(out)


def min_hitting_sets(bad_edges: Sequence[Sequence[Tuple[str, str]]], *,
                     max_faults: int = 3,
                     cap: int = 16) -> Tuple[Tuple[Tuple[str, str], ...], ...]:
    r"""坏环边集的**全部最小基数命中集**（多故障定位，v67）。

    单故障时命中集 = 交集；多故障时交集退化为空集，必须求最小命中集
    $H$：$H\cap E(\text{cycle})\ne\varnothing$ 对所有坏环成立。
    精确枚举（边数很小），按基数从小到大；返回全部同基数解，多于一个即
    结构性歧义（不能靠"猜一条边"退役）。
    """
    cycles = [tuple(c) for c in bad_edges if c]
    if not cycles:
        return ()
    universe = sorted({e for c in cycles for e in c})
    limit = max(1, min(max_faults, len(universe)))
    for size in range(1, limit + 1):
        found = []
        for combo in itertools.combinations(universe, size):
            chosen = set(combo)
            if all(chosen & set(c) for c in cycles):
                found.append(combo)
            if len(found) > cap:
                break
        if found:
            return tuple(found[:cap])
    return ()


def localize(edges: Mapping[Tuple[str, str], torch.Tensor],
             cycles: Iterable[Sequence[str]], *, tol: float = 1e-2,
             mode: str = "intersection", max_faults: int = 3
             ) -> Localization:
    r"""单边故障定位：坏环边集的交集。

    - 没有坏环 ⇒ `detected=False`（可能无故障，也可能结构上没有环）；
    - `mode="intersection"`（单故障，v66）：坏环边集的交集；恰好一条边
      ⇒ 唯一嫌疑；多故障下交集为空，会返回 `ambiguous=True`；
    - `mode="hitting_set"`（多故障，v67）：全部最小基数命中集；唯一 ⇒
      `suspects` 就是它，多于一个 ⇒ `suspects` 取并集并置 `ambiguous=True`。
    """
    checks = check_cycles(edges, cycles, tol=tol)
    bad = [c for c in checks if not c.ok]
    if not bad:
        return Localization(False, (), 0, True)
    if mode == "hitting_set":
        sols = min_hitting_sets([c.edges for c in bad],
                                max_faults=max_faults)
        if not sols:
            return Localization(True, (), len(bad), True, ())
        if len(sols) == 1:
            return Localization(True, tuple(sorted(sols[0])), len(bad),
                                False, sols)
        union = tuple(sorted({e for s in sols for e in s}))
        return Localization(True, union, len(bad), True, sols)
    if mode != "intersection":
        raise ValueError(f"frame_consistency: 未知 mode {mode!r}")
    common = set(bad[0].edges)
    for c in bad[1:]:
        common &= set(c.edges)
    suspects = tuple(sorted(common))
    return Localization(True, suspects, len(bad), len(suspects) != 1)


def independent_cycles(n_nodes: int, n_edges: int) -> int:
    r"""图的独立环数（cyclomatic number）$m-n+c$（单连通时 $=m-n+1$）。"""
    if n_nodes < 1:
        raise ValueError("frame_consistency: n_nodes 必须 >= 1")
    return max(n_edges - n_nodes + 1, 0)


def frames_to_edges(frames: Mapping[str, torch.Tensor]
                    ) -> dict[Tuple[str, str], torch.Tensor]:
    r"""由全局帧构造边：$R_{ab}=F_a^\top F_b$（用于自检与实验）。"""
    out: dict[Tuple[str, str], torch.Tensor] = {}
    names = list(frames)
    for i, a in enumerate(names):
        for b in names[i + 1:]:
            rab = frames[a].transpose(0, 1) @ frames[b]
            out[_key(a, b)] = rab if (a, b) == _key(a, b) else rab.transpose(0, 1)
    return out
