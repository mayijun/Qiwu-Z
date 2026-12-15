r"""相对的帧估计：Procrustes + 共享子空间秩诊断（DEV §2.2.141；纯估计，未接训练）。

配对数据满足 $y_i \approx x_i R$（行向量约定，$R$ 正交）。本模块只回答两件事：

1. **估计**：$\hat R = UV^\top$，其中 $X^\top Y = U\Sigma V^\top$（正交 Procrustes）；
2. **可辨识性**：数据只在 $X$ 的行空间上约束 $R$。若 $\mathrm{rank}(X)=r<d$，
   则任何满足 $XQ=X$ 的正交 $Q$ 都给出**逐位相同**的 $Y$（Lean
   `FrameNonIdentifiability.coset_solution`），残差无法排除它；只有
   `rank == d`（`unique_of_orthonormal_rows`）时解才唯一。

因此本模块的 `ok` 判据**不是**残差小，而是"满秩 + 残差小"：残差对行空间
补集上的任意旋转都不变（v55 的同一现象在秩亏版本上的重述）。v65 实测：
$r<d$ 时残差与 $r=d$ 同量级（≈ 噪声），只用残差验证会 100% 误放。

估计器不假设配对样本同帧（那是认证的事），也不检查时序/内容错配；调用方
必须保证 $x,y$ 是**同一时刻、同一实例**的配对，否则估到的是混合变换。
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Tuple

import torch


@dataclass(frozen=True)
class FrameEstimate:
    r"""一次相对帧估计的结果。

    `rotation` 是 $\hat R$（正交）；`rank_shared = rank(X)` 是可辨识维数；
    `residual_rel` 是 $\lVert X\hat R-Y\rVert_F/\lVert Y\rVert_F$；`cond` 是
    共享子空间上的谱条件数 $s_{\max}/s_{\min}$（v85：按线性上界 $\kappa^1$
    进入样本预算；秩亏时为 `inf`）。

    `scale` / `scale_floor_rel` 是 v102 的尺度诊断：$s=\lVert Y\rVert_F/\lVert X\rVert_F$，
    下界 $|s-1|/s$。对**任意**正交 $\hat R$ 都有 `residual_rel >= scale_floor_rel`
    （Lean `ScaleFrameFloor.rel_floor`；矩阵版用 Frobenius 范数与正交不变性），
    且 $Y=s\bullet XR$ 时取等（`ScaleFrameFloor.scaled_residual_eq`）。因此当残差被拒
    却贴着下界时，原因是**两侧尺度不匹配**而不是旋转/语义/估计器——先做尺度归一，再谈帧。
    """
    rotation: torch.Tensor
    rank_shared: int
    dim: int
    residual_rel: float
    ok: bool
    reasons: Tuple[str, ...] = ()
    bad_dirs: int = 0
    cond: float = 1.0
    scale: float = 1.0
    scale_floor_rel: float = 0.0


def _rank(x: torch.Tensor, rtol: float) -> int:
    s = torch.linalg.svdvals(x)
    if s.numel() == 0:
        return 0
    tol = max(x.shape) * rtol * float(s[0])
    return int((s > tol).sum())


def estimate_relative_frame(x: torch.Tensor, y: torch.Tensor, *,
                            rtol: float = 1e-6,
                            residual_tol: float = 5e-2,
                            require_full_rank: bool = True,
                            energy_rtol: float = 1e-2,
                            max_bad_dirs: int = 1) -> FrameEstimate:
    r"""从配对样本估计相对帧并给出可辨识性诊断。

    - `x, y`：形状 `(n, d)` 的配对批次（行是样本）；必须是同一时刻的配对；
    - `rtol`：数值秩的相对阈值（按 `max(n, d) * rtol * s_max`）；
    - `residual_tol`：相对残差上限；
    - `require_full_rank=True`（默认，fail-closed）：秩亏一律 `ok=False`；
    - `energy_rtol` / `max_bad_dirs`：v70 的"病态方向数"判据——奇异值低于
      `energy_rtol * s_max` 的方向记一个 `bad_dirs`，超过 `max_bad_dirs`（默认 1）
      即 `too_many_ill_conditioned`（v70：1 个方向可由正交约束补齐，`\ge2` 个
      会按 $\kappa^{0.58}$ 放大误差）。

    另报 v102 的尺度诊断 `scale` / `scale_floor_rel`（不改 `ok` 判据）：残差永远
    不低于尺度下界，贴着下界说明该拒是**尺度**问题（先归一），不是帧或语义问题。

    返回的 `rotation` 在秩亏时**仍然**是最优 Procrustes 解，但它在行空间
    补集上的分量是任意的（SVD 数值选择），不得当作可辨识量使用。
    """
    if x.dim() != 2 or y.dim() != 2:
        raise ValueError("frame_estimator: x/y 必须是二维 (n, d)")
    if x.shape != y.shape:
        raise ValueError(
            f"frame_estimator: x/y 形状必须一致，收到 {tuple(x.shape)} vs {tuple(y.shape)}")
    if not (torch.isfinite(x).all() and torch.isfinite(y).all()):
        raise ValueError("frame_estimator: x/y 含非有限值")
    n, d = x.shape
    if n < 1 or d < 1:
        raise ValueError("frame_estimator: 形状必须非空")

    m = x.transpose(0, 1) @ y
    u, _, vt = torch.linalg.svd(m)
    rotation = u @ vt

    denom = float(torch.linalg.matrix_norm(y))
    num = float(torch.linalg.matrix_norm(x @ rotation - y))
    residual = num / denom if denom > 0 else 0.0

    # v102 尺度诊断：s = ‖Y‖/‖X‖，下界 |s−1|/s。正交 R 不改 ‖X‖（Frobenius 不变），
    # 故反向三角不等式给出 residual ≥ |‖Y‖−‖X‖|/‖Y‖ = |s−1|/s，且 Y=s·XR 时取等。
    x_norm = float(torch.linalg.matrix_norm(x))
    scale = (denom / x_norm) if x_norm > 0 else 1.0
    scale_floor = abs(scale - 1.0) / scale if scale > 0 else 0.0

    rank_shared = _rank(x, rtol)
    svals = torch.linalg.svdvals(x)
    bad_dirs = int((svals <= energy_rtol * float(svals[0])).sum()) if svals.numel() else d
    cond = (float(svals[0] / svals[rank_shared - 1])
            if rank_shared >= 1 and svals.numel() else float("inf"))
    reasons = []
    if require_full_rank and rank_shared < d:
        reasons.append("rank_deficient")
    if bad_dirs > max_bad_dirs:
        reasons.append("too_many_ill_conditioned")
    if residual > residual_tol:
        reasons.append("residual_too_large")
    return FrameEstimate(rotation=rotation, rank_shared=rank_shared, dim=d,
                         residual_rel=residual, ok=not reasons,
                         reasons=tuple(reasons), bad_dirs=bad_dirs, cond=cond,
                         scale=scale, scale_floor_rel=scale_floor)


def required_rows(est: FrameEstimate, *, max_error: float = 5e-2,
                  c: float = 0.64, kappa: float | None = None,
                  alpha: float = 1.0) -> int:
    r"""v68 标度的反解：$n\ge(c\,\kappa^\alpha\,\sigma\,d/\varepsilon)^2$。

    残差 $\approx\sigma$ 且**不随 $n$ 下降**（v68），所以 `ok` 不能说明帧估得准；
    这里用可观测代理 $\sigma\leftarrow$ `residual_rel`、$d\leftarrow$ `dim`、条件数
    $\kappa\leftarrow$ `cond`（默认；也可显式传入）反解达到误差预算
    $\varepsilon$ 所需的最少配对数。$c$ 是 v68 的实测系数（各向同性 0.64）；
    $\alpha$ 默认 1（v74 的线性上界，fail-closed 方向——真实指数更小意味着这个
    预算只会更保守）。返回值至少 1。
    """
    if not (0.0 < max_error < 1.0):
        raise ValueError("frame_estimator: max_error 必须在 (0, 1)")
    if not (c > 0.0):
        raise ValueError("frame_estimator: c 必须 > 0")
    if not (0.0 < alpha <= 1.0):
        raise ValueError("frame_estimator: alpha 必须在 (0, 1]")
    if not math.isfinite(est.residual_rel) or est.residual_rel < 0.0:
        raise ValueError("frame_estimator: residual_rel 必须有限且非负")
    k = float(est.cond) if kappa is None else float(kappa)
    if not math.isfinite(k) or k < 1.0:
        raise ValueError("frame_estimator: kappa 必须有限且 >= 1")
    if est.residual_rel == 0.0:
        return 1
    need = (c * k ** alpha * est.residual_rel * est.dim / max_error) ** 2
    return max(1, math.ceil(need - 1e-12))


def rotation_error_bound(est: FrameEstimate, *, rows: int, c: float = 0.64,
                         kappa: float | None = None,
                         alpha: float = 1.0) -> float:
    r"""v68 标度的正向：给定配对数，给出旋转误差上界估计
    $\hat\varepsilon=c\,\kappa^\alpha\,\sigma\,d/\sqrt n$（$\sigma\leftarrow$
    `residual_rel`、$\kappa\leftarrow$ `cond`）。

    与 `required_rows` 严格互逆（Lean `FrameSampleBudget.err_scale_le_iff`）：
    `rows >= required_rows(est, max_error=eps)` 当且仅当
    `rotation_error_bound(est, rows=rows) <= eps`。v95 的闭环门要的正是这个
    $\varepsilon$——调完 `feedback_gate(frame_error_bound=...)` 即可，不必手填。
    """
    if rows < 1:
        raise ValueError("frame_estimator: rows 必须 >= 1")
    if not (c > 0.0):
        raise ValueError("frame_estimator: c 必须 > 0")
    if not (0.0 < alpha <= 1.0):
        raise ValueError("frame_estimator: alpha 必须在 (0, 1]")
    if not math.isfinite(est.residual_rel) or est.residual_rel < 0.0:
        raise ValueError("frame_estimator: residual_rel 必须有限且非负")
    k = float(est.cond) if kappa is None else float(kappa)
    if not math.isfinite(k) or k < 1.0:
        raise ValueError("frame_estimator: kappa 必须有限且 >= 1")
    return c * k ** alpha * est.residual_rel * est.dim / math.sqrt(rows)
