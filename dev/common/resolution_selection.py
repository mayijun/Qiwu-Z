"""RICD-RS 绝对可预测能量分辨率选择（DEV §2.2.345 / 只读 census 选择步）。

纯统计后处理：输入按 (目标模态, 条件, 条件角色, 分辨率) 组织的 held-out census
估计（`g_hat`、`delta_g_hat` 与 95% CI、`cost`、`nesting` 标记等），输出：

1. **选择规则**（§2.2.345）：`i*(S,C) = argmax_{c_i <= C} g_hat_i`；并列时取可行
   最粗者（最小 cost；同 cost 取最大 resolution_index）。嵌套且无反转时，在
   D017 的 S1 证据门控下：从可行最粗分辨率起，只有连续细化步均 `fine_gain_supported`
   才纳入候选，等价于 RAS-4 的最细可行最优；没有支持的细化增量时退回最粗可行。
2. **D017 判据 + 偏差修正**：
   - **null 基线偏差**：`null_g_hat` 有限且 `bias_correct=True` 时，以点估计做偏差校正
     `g_adj = g_hat - null_g_hat`，`delta_adj = delta_hat - (null_fine - null_coarse)`
     （CI 按同一常数平移；null 自身无 CI，故为近似校正，同时保留 raw 字段）；
   - **S1**（细化增量）：在 `delta_adj` 上要求 CI 下界 > 0 且
     `delta_adj >= max(tau_step, min_rel_gain * |g_adj_coarser|)` →
     `fine_gain_supported`；CI 上界 < 0 → `fine_gain_negative`；否则 `inconclusive`。
     相对下限避免显著但可忽略（如 0.2%）的微小差异被当成有效增益；
   - **N1**（`cross_coarse` 条件 Δ≈0）：CI 含 0 **或** `|delta_adj| <= n1_rel_tol *
     max(|g_adj_fine|, |g_adj_coarse|)`（等价带）→ `consistent`；否则 `contradiction`；
   - **N2**（非嵌套绝对能量反转）：细分辨率 `g` CI 上界低于粗分辨率 CI 下界 →
     `nonnested_reversal_detected`，该链改用逐分辨率 `argmax g_adj`（含相对平局容差
     `tie_rel_tol`），不假设最细可行。
3. **整轮 verdict**：依据偏差校正后的 S1；仅 `cross_fine`/`same` 合法细条件计入 S1；若存在任一步
   `fine_gain_supported` → `fine_gain_supported`；若存在合法细条件但全为
   `inconclusive/negative/missing` → `census_stop_no_fine_absolute_gain`；没有
   合法细条件（仅粗条件或 `not_estimable`）→ `no_fine_condition_cells`。

边界：只做只读统计选择，不读 ckpt、不训练、不改模型/默认；不声称有限样本估计
一致性或 CI 覆盖。输入/容量/阈值全部参数化。
"""
from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path
from typing import Any

SCHEMA_IN = "ricd-rs-census/v1"
SCHEMA_OUT = "ricd-rs-selection/v1"
FINE_ROLES = ("cross_fine", "same")
COARSE_ROLE = "cross_coarse"


def _finite_float(value: Any, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{name} 必须为有限数，得到 {value!r}")
    out = float(value)
    if not math.isfinite(out):
        raise ValueError(f"{name} 必须有限，得到 {value!r}")
    return out


def _optional_float(value: Any, name: str) -> float | None:
    if value is None:
        return None
    return _finite_float(value, name)


def _ci95(value: Any, name: str) -> tuple[float, float] | None:
    if value is None:
        return None
    if not isinstance(value, (list, tuple)) or len(value) != 2:
        raise ValueError(f"{name} 必须为 [lo, hi] 或 null，得到 {value!r}")
    lo = _finite_float(value[0], f"{name}[0]")
    hi = _finite_float(value[1], f"{name}[1]")
    if lo > hi:
        raise ValueError(f"{name} 下界大于上界：{lo} > {hi}")
    return lo, hi


def classify_delta(delta_hat: float | None, ci: tuple[float, float] | None,
                   tau_step: float) -> str:
    """S1 细化增量判据：supported / negative / inconclusive / missing。"""
    if delta_hat is None:
        return "missing"
    if delta_hat >= tau_step and ci is not None and ci[0] > 0.0:
        return "fine_gain_supported"
    if ci is not None and ci[1] < 0.0:
        return "fine_gain_negative"
    return "inconclusive"


def _coarse_n1(delta_hat: float | None, ci: tuple[float, float] | None,
               equiv_tol: float = 0.0) -> tuple[str, bool, bool]:
    """返回 (status, ci_contains_zero, practically_flat)。"""
    if delta_hat is None or ci is None:
        return "not_evaluated", False, False
    ci_zero = bool(ci[0] <= 0.0 <= ci[1])
    flat = bool(abs(delta_hat) <= equiv_tol)
    status = "consistent" if (ci_zero or flat) else "contradiction"
    return status, ci_zero, flat


def _normalize_cell(raw: Any, idx: int, bias_correct: bool) -> dict[str, Any]:
    if not isinstance(raw, dict):
        raise ValueError(f"cells[{idx}] 必须为对象")
    for key in ("modality_target", "modality_condition", "condition_role",
                "resolution", "resolution_index", "cost", "g_hat"):
        if key not in raw:
            raise ValueError(f"cells[{idx}] 缺少字段 {key!r}")
    ri = raw["resolution_index"]
    if isinstance(ri, bool) or not isinstance(ri, int) or ri < 0:
        raise ValueError(f"cells[{idx}].resolution_index 必须为非负整数，得到 {ri!r}")
    nesting = str(raw.get("nesting", "unknown")).strip().lower()
    if nesting not in ("yes", "no", "unknown"):
        nesting = "unknown"
    g_hat = _finite_float(raw["g_hat"], f"cells[{idx}].g_hat")
    g_ci = _ci95(raw.get("g_ci95"), f"cells[{idx}].g_ci95")
    null_g = _optional_float(raw.get("null_g_hat"), f"cells[{idx}].null_g_hat")
    if bias_correct and null_g is not None:
        g_adj = g_hat - null_g
        g_adj_ci = (g_ci[0] - null_g, g_ci[1] - null_g) if g_ci is not None else None
    else:
        g_adj = g_hat
        g_adj_ci = g_ci
    cell = {
        "resolution": str(raw["resolution"]),
        "resolution_index": ri,
        "cost": _finite_float(raw["cost"], f"cells[{idx}].cost"),
        "g_hat": g_hat,
        "g_ci": g_ci,
        "g_adj": g_adj,
        "g_adj_ci": g_adj_ci,
        "null_g_hat": null_g,
        "bias_applied": bool(bias_correct and null_g is not None),
        "v_hat": _optional_float(raw.get("v_hat"), f"cells[{idx}].v_hat"),
        "rho_hat": _optional_float(raw.get("rho_hat"), f"cells[{idx}].rho_hat"),
        "delta_input": _optional_float(raw.get("delta_g_hat"), f"cells[{idx}].delta_g_hat"),
        "delta_ci": _ci95(raw.get("delta_g_ci95"), f"cells[{idx}].delta_g_ci95"),
        "nesting": nesting,
        "residual_g_hat": _optional_float(raw.get("residual_g_hat"),
                                          f"cells[{idx}].residual_g_hat"),
        "residual_g_ci": _ci95(raw.get("residual_g_ci95"),
                               f"cells[{idx}].residual_g_ci95"),
        "input_verdict": raw.get("verdict"),
    }
    if cell["cost"] < 0.0:
        raise ValueError(f"cells[{idx}].cost 不能为负：{cell['cost']}")
    return cell


def _pick_tie_break(candidates: list[dict[str, Any]], tie_tol: float,
                    tie_rel_tol: float = 0.0) -> dict[str, Any] | None:
    """按偏差校正 `g_adj` 取最大；平局（绝对或相对容差）取最小 cost / 最大索引。"""
    if not candidates:
        return None
    gmax = max(c["g_adj"] for c in candidates)
    tol = max(tie_tol, tie_rel_tol * abs(gmax))
    tied = [c for c in candidates if abs(c["g_adj"] - gmax) <= tol]
    tied.sort(key=lambda c: (c["cost"], -c["resolution_index"]))
    return tied[0]


def _detect_nonnested_reversal(cells: list[dict[str, Any]]) -> tuple[bool, bool]:
    """返回 (ci_reversal, point_reversal)：细分辨率 g 低于粗分辨率且 CI 分离/点反向。"""
    point_rev = False
    ci_rev = False
    for a in range(len(cells)):
        for b in range(a + 1, len(cells)):
            fine, coarse = cells[a], cells[b]
            if fine["g_adj"] < coarse["g_adj"]:
                point_rev = True
            fci, cci = fine["g_adj_ci"], coarse["g_adj_ci"]
            if fci is not None and cci is not None and fci[1] < cci[0]:
                ci_rev = True
    return ci_rev, point_rev


def _chain_nesting(cells: list[dict[str, Any]]) -> str:
    vals = {c["nesting"] for c in cells}
    if vals == {"yes"}:
        return "yes"
    if "no" in vals:
        return "no"
    return "unknown"


def _process_chain(key: tuple[str, str, str, str], raw_cells: list[dict[str, Any]],
                   capacity: float, tau_step: float, tie_tol: float,
                   min_rel_gain: float, n1_rel_tol: float,
                   tie_rel_tol: float) -> dict[str, Any]:
    cells = sorted(raw_cells, key=lambda c: c["resolution_index"])
    idxs = [c["resolution_index"] for c in cells]
    if len(set(idxs)) != len(idxs):
        raise ValueError(f"链 {key} 存在重复 resolution_index：{idxs}")
    role = key[2]
    nesting = _chain_nesting(cells)
    cost_monotone = all(cells[i]["cost"] >= cells[i + 1]["cost"]
                        for i in range(len(cells) - 1))
    # 逐细化步评估
    steps: list[dict[str, Any]] = []
    for i in range(len(cells) - 1):
        finer, coarser = cells[i], cells[i + 1]
        delta_raw = finer["delta_input"]
        delta_source = "input"
        if delta_raw is None:
            delta_raw = finer["g_hat"] - coarser["g_hat"]
            delta_source = "derived_from_g"
        raw_ci = finer["delta_ci"]
        delta_adj = finer["g_adj"] - coarser["g_adj"]
        shift = delta_adj - delta_raw
        adj_ci = (raw_ci[0] + shift, raw_ci[1] + shift) if raw_ci is not None else None
        bias_step = bool(finer["bias_applied"] and coarser["bias_applied"])
        raw_verdict = None
        n1_status = None
        n1_ci_zero = None
        n1_flat = None
        equiv_tol = None
        floor = tau_step
        if role in FINE_ROLES:
            raw_verdict = classify_delta(delta_raw, raw_ci, tau_step)
            floor = max(tau_step, min_rel_gain * max(abs(coarser["g_adj"]), 0.0))
            verdict = classify_delta(delta_adj, adj_ci, floor)
        elif role == COARSE_ROLE:
            equiv_tol = max(tau_step, n1_rel_tol * max(abs(finer["g_adj"]),
                                                       abs(coarser["g_adj"])))
            n1_status, n1_ci_zero, n1_flat = _coarse_n1(delta_adj, adj_ci, equiv_tol)
            verdict = "coarse_condition_not_fine_support"
            floor = equiv_tol
        else:
            verdict = "unknown_condition_role"
        steps.append({
            "finer_resolution": finer["resolution"],
            "coarser_resolution": coarser["resolution"],
            "finer_resolution_index": finer["resolution_index"],
            "coarser_resolution_index": coarser["resolution_index"],
            "delta_g_hat": delta_raw,
            "delta_g_ci95": list(raw_ci) if raw_ci else None,
            "delta_g_adj": delta_adj,
            "delta_g_adj_ci95": list(adj_ci) if adj_ci else None,
            "delta_source": delta_source,
            "bias_corrected": bias_step,
            "effect_floor": floor,
            "delta_verdict": verdict,
            "delta_verdict_raw": raw_verdict,
            "n1_status": n1_status,
            "n1_ci_contains_zero": n1_ci_zero,
            "n1_practically_flat": n1_flat,
            "n1_equiv_tol": equiv_tol,
            "supported": bool(role in FINE_ROLES and verdict == "fine_gain_supported"),
        })
    ci_rev, point_rev = _detect_nonnested_reversal(cells)
    reversal_detected = bool(ci_rev)

    feasible = [c for c in cells if c["cost"] <= capacity]
    feasible_idx = {c["resolution_index"] for c in feasible}
    finest_feasible = (min(feasible, key=lambda c: c["resolution_index"])
                       if feasible else None)
    argmax_pick = _pick_tie_break(feasible, tie_tol, tie_rel_tol)

    supported_steps = {s["finer_resolution_index"]: s["supported"] for s in steps}
    if nesting == "yes" and not reversal_detected:
        mode = "nested_monotone_gated_chain"
        coarsest_feasible = (max(feasible, key=lambda c: c["resolution_index"])
                             if feasible else None)
        candidates: list[dict[str, Any]] = []
        if coarsest_feasible is not None:
            candidates.append(coarsest_feasible)
            candidate_idxs = {coarsest_feasible["resolution_index"]}
            # 从可行最粗者逐级向更细扩展：该步必须可行且被 S1 支持
            pos = cells.index(coarsest_feasible)
            for j in range(pos - 1, -1, -1):
                finer = cells[j]
                coarser = cells[j + 1]
                if (finer["resolution_index"] in feasible_idx
                        and coarser["resolution_index"] in candidate_idxs
                        and supported_steps.get(finer["resolution_index"], False)):
                    candidates.append(finer)
                    candidate_idxs.add(finer["resolution_index"])
            selected = _pick_tie_break(candidates, tie_tol, tie_rel_tol)
        else:
            selected = None
        selected_reason = ("supported_finest_feasible"
                           if len(candidates) > 1 else "no_supported_fine_gain_coarsest")
        supported_resolutions = [c["resolution"] for c in candidates]
    else:
        mode = "direct_argmax_g"
        selected = argmax_pick
        if reversal_detected:
            selected_reason = "nonnested_reversal_direct_argmax"
        else:
            selected_reason = "nesting_not_verified_direct_argmax"
        supported_resolutions = []
    if selected is None:
        selected_reason = "no_feasible_resolution"

    # N1 粗条件摘要（偏差校正 + 等价带）
    n1_statuses: list[dict[str, Any]] = []
    if role == COARSE_ROLE:
        for s in steps:
            finer = next(c for c in cells if c["resolution"] == s["finer_resolution"])
            n1_statuses.append({
                "finer_resolution": s["finer_resolution"],
                "coarser_resolution": s["coarser_resolution"],
                "delta_g_hat": s["delta_g_hat"],
                "delta_g_ci95": s["delta_g_ci95"],
                "delta_g_adj": s["delta_g_adj"],
                "delta_g_adj_ci95": s["delta_g_adj_ci95"],
                "n1_status": s["n1_status"],
                "n1_ci_contains_zero": s["n1_ci_contains_zero"],
                "n1_practically_flat": s["n1_practically_flat"],
                "n1_equiv_tol": s["n1_equiv_tol"],
                "residual_g_hat": finer["residual_g_hat"],
                "residual_g_ci95": list(finer["residual_g_ci"]) if finer["residual_g_ci"] else None,
            })

    return {
        "chain_key": {
            "modality_target": key[0],
            "modality_condition": key[1],
            "condition_role": key[2],
            "condition_name": key[3],
        },
        "condition_role": role,
        "nesting": nesting,
        "cost_monotone": cost_monotone,
        "mode": mode,
        "nonnested_reversal_detected": reversal_detected,
        "nonnested_point_reversal": point_rev,
        "steps": steps,
        "coarse_n1": n1_statuses,
        "feasible_resolutions": [c["resolution"] for c in feasible],
        "finest_feasible_resolution": finest_feasible["resolution"] if finest_feasible else None,
        "supported_resolutions": supported_resolutions,
        "argmax_g_resolution": argmax_pick["resolution"] if argmax_pick else None,
        "argmax_g_adj_resolution": argmax_pick["resolution"] if argmax_pick else None,
        "selected_resolution": selected["resolution"] if selected else None,
        "selected_resolution_index": selected["resolution_index"] if selected else None,
        "selected_cost": selected["cost"] if selected else None,
        "selected_g_hat": selected["g_hat"] if selected else None,
        "selected_g_adj": selected["g_adj"] if selected else None,
        "selected_reason": selected_reason,
    }


def select_from_census(round_doc: dict[str, Any], capacity: float,
                       tau_step: float = 0.0, tie_tol: float = 0.0, *,
                       bias_correct: bool = True,
                       min_rel_gain: float = 0.01,
                       n1_rel_tol: float = 0.05,
                       tie_rel_tol: float = 0.01) -> dict[str, Any]:
    """对一轮 census 估计应用 RICD-RS 选择规则、D017 判据与偏差修正（纯函数）。"""
    if not isinstance(round_doc, dict):
        raise ValueError("round_doc 必须为对象")
    raw_cells = round_doc.get("cells")
    if not isinstance(raw_cells, list) or not raw_cells:
        raise ValueError("round_doc.cells 必须为非空列表")
    capacity = _finite_float(capacity, "capacity")
    tau_step = _finite_float(tau_step, "tau_step")
    tie_tol = _finite_float(tie_tol, "tie_tol")
    min_rel_gain = _finite_float(min_rel_gain, "min_rel_gain")
    n1_rel_tol = _finite_float(n1_rel_tol, "n1_rel_tol")
    tie_rel_tol = _finite_float(tie_rel_tol, "tie_rel_tol")
    if tau_step < 0.0:
        raise ValueError("tau_step 不能为负")
    if tie_tol < 0.0:
        raise ValueError("tie_tol 不能为负")
    if min_rel_gain < 0.0 or n1_rel_tol < 0.0 or tie_rel_tol < 0.0:
        raise ValueError("min_rel_gain/n1_rel_tol/tie_rel_tol 不能为负")

    groups: dict[tuple[str, str, str, str], list[dict[str, Any]]] = {}
    for i, raw in enumerate(raw_cells):
        cell = _normalize_cell(raw, i, bool(bias_correct))
        k = (str(raw["modality_target"]), str(raw["modality_condition"]),
             str(raw["condition_role"]).strip(), str(raw.get("condition_name", "")).strip())
        groups.setdefault(k, []).append(cell)

    chains = []
    for key in sorted(groups, key=lambda t: tuple(str(x) for x in t)):
        chains.append(_process_chain(key, groups[key], capacity, tau_step, tie_tol,
                                     min_rel_gain, n1_rel_tol, tie_rel_tol))

    fine_verdicts: list[str] = []
    coarse_statuses: list[str] = []
    for ch in chains:
        for s in ch["steps"]:
            if ch["condition_role"] in FINE_ROLES:
                fine_verdicts.append(s["delta_verdict"])
            elif ch["condition_role"] == COARSE_ROLE:
                # 粗条件本身不计入 S1；仅汇总 N1（在 coarse_n1 里）
                pass
        for n1 in ch["coarse_n1"]:
            coarse_statuses.append(n1["n1_status"])
    supported = sum(v == "fine_gain_supported" for v in fine_verdicts)
    negative = sum(v == "fine_gain_negative" for v in fine_verdicts)
    missing = sum(v == "missing" for v in fine_verdicts)
    inconclusive = sum(v == "inconclusive" for v in fine_verdicts)
    if not fine_verdicts:
        verdict = "no_fine_condition_cells"
    elif supported > 0:
        verdict = "fine_gain_supported"
    else:
        verdict = "census_stop_no_fine_absolute_gain"

    return {
        "schema": SCHEMA_OUT,
        "capacity": capacity,
        "tau_step": tau_step,
        "tie_tol": tie_tol,
        "bias_correct": bool(bias_correct),
        "min_rel_gain": min_rel_gain,
        "n1_rel_tol": n1_rel_tol,
        "tie_rel_tol": tie_rel_tol,
        "verdict": verdict,
        "counts": {
            "n_chains": len(chains),
            "n_cells": len(raw_cells),
            "n_fine_steps": len(fine_verdicts),
            "fine_gain_supported": supported,
            "fine_gain_negative": negative,
            "inconclusive": inconclusive,
            "missing": missing,
            "bias_corrected_steps": sum(1 for ch in chains for s in ch["steps"]
                                        if s.get("bias_corrected")),
            "nonnested_reversal_chains": sum(1 for c in chains
                                              if c["nonnested_reversal_detected"]),
            "coarse_steps": len(coarse_statuses),
            "coarse_n1_consistent": sum(s == "consistent" for s in coarse_statuses),
            "coarse_n1_contradiction": sum(s == "contradiction" for s in coarse_statuses),
            "coarse_n1_not_evaluated": sum(s == "not_evaluated" for s in coarse_statuses),
        },
        "chains": chains,
    }


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def run_selection_probe(input_path: str | Path, capacity: float,
                        tau_step: float = 0.0, tie_tol: float = 0.0, *,
                        bias_correct: bool = True,
                        min_rel_gain: float = 0.01,
                        n1_rel_tol: float = 0.05,
                        tie_rel_tol: float = 0.01) -> dict[str, Any]:
    """读取 `ricd-rs-census/v1` JSON 并输出 `ricd-rs-selection/v1` 结果。"""
    p = Path(input_path)
    if not p.is_file():
        raise FileNotFoundError(str(p))
    doc = json.loads(p.read_text(encoding="utf-8"))
    if not isinstance(doc, dict) or doc.get("schema") != SCHEMA_IN:
        raise ValueError(f"输入 schema 必须为 {SCHEMA_IN!r}，得到 "
                         f"{doc.get('schema') if isinstance(doc, dict) else type(doc).__name__!r}")
    result = select_from_census(
        doc, capacity, tau_step=tau_step, tie_tol=tie_tol,
        bias_correct=bias_correct, min_rel_gain=min_rel_gain,
        n1_rel_tol=n1_rel_tol, tie_rel_tol=tie_rel_tol)
    result["input"] = {"path": str(p), "sha256": _sha256_file(p), "schema": doc.get("schema")}
    return result


def self_test() -> dict[str, Any]:
    """合成 census 自检：选择、容量、平局、粗条件、非嵌套反转与 verdict。"""
    def cell(idx: int, res: str, cost: float, g: float, gci: list[float],
             delta: float | None, dci: list[float] | None, nesting: str = "yes",
             role: str = "cross_fine", residual: float | None = None) -> dict[str, Any]:
        d: dict[str, Any] = {
            "modality_target": "text", "modality_condition": "image",
            "condition_role": role, "resolution": res, "resolution_index": idx,
            "cost": cost, "g_hat": g, "g_ci95": gci, "v_hat": 1.0,
            "rho_hat": g, "delta_g_hat": delta, "delta_g_ci95": dci,
            "nesting": nesting, "null_g_hat": 0.0,
        }
        if residual is not None:
            d["residual_g_hat"] = residual
            d["residual_g_ci95"] = [-0.01, 0.01]
        return d

    nested_cells = [
        cell(0, "tok", 100.0, 1.0, [0.9, 1.1], 0.2, [0.1, 0.3]),
        cell(1, "word", 50.0, 0.8, [0.7, 0.9], 0.5, [0.4, 0.6]),
        cell(2, "caption", 10.0, 0.3, [0.2, 0.4], None, None),
    ]
    r1 = select_from_census({"schema": SCHEMA_IN, "cells": nested_cells}, 80.0)
    r2 = select_from_census({"schema": SCHEMA_IN, "cells": nested_cells}, 20.0)
    coarse_cells = [
        cell(0, "tok", 100.0, 0.5, [0.4, 0.6], 0.0, [-0.05, 0.05], role="cross_coarse",
             residual=0.0),
        cell(1, "caption", 10.0, 0.5, [0.4, 0.6], None, None, role="cross_coarse",
             residual=0.0),
    ]
    r3 = select_from_census({"schema": SCHEMA_IN, "cells": coarse_cells}, 100.0)
    reversal_cells = [
        cell(0, "tok", 100.0, 0.04, [0.03, 0.05], -0.32, [-0.40, -0.24], nesting="no"),
        cell(1, "caption", 10.0, 0.36, [0.30, 0.42], None, None, nesting="no"),
    ]
    r4 = select_from_census({"schema": SCHEMA_IN, "cells": reversal_cells}, 200.0)
    tie_cells = [
        cell(0, "tok", 100.0, 0.5, [0.4, 0.6], 0.0, [-0.05, 0.05], nesting="yes"),
        cell(1, "caption", 10.0, 0.5, [0.4, 0.6], None, None, nesting="yes"),
    ]
    r5 = select_from_census({"schema": SCHEMA_IN, "cells": tie_cells}, 100.0)
    tiny_n1_cells = [
        cell(0, "tok", 100.0, 0.3485, [0.3372, 0.3595], -0.000836,
             [-0.00124, -0.000511], role="cross_coarse"),
        cell(1, "caption", 10.0, 0.3493, [0.3379, 0.3605], None, None, role="cross_coarse"),
    ]
    r6 = select_from_census({"schema": SCHEMA_IN, "cells": tiny_n1_cells}, 100.0)
    null_biased_cells = [
        {**cell(0, "tok", 100.0, 1.0, [0.9, 1.1], 0.05, [0.01, 0.09]), "null_g_hat": 0.06},
        {**cell(1, "caption", 10.0, 0.95, [0.85, 1.05], None, None), "null_g_hat": 0.01},
    ]
    r7 = select_from_census({"schema": SCHEMA_IN, "cells": null_biased_cells}, 100.0)
    r7_raw = select_from_census({"schema": SCHEMA_IN, "cells": null_biased_cells}, 100.0,
                                bias_correct=False)
    checks = {
        "nested_capacity_selects_finest_feasible":
            r1["chains"][0]["selected_resolution"] == "word",
        "nested_capacity_bound_selects_coarsest":
            r2["chains"][0]["selected_resolution"] == "caption",
        "nested_supported_verdict":
            r1["verdict"] == "fine_gain_supported",
        "coarse_only_no_fine_cells":
            r3["verdict"] == "no_fine_condition_cells"
            and r3["chains"][0]["selected_resolution"] == "caption"
            and r3["counts"]["coarse_n1_consistent"] == 1,
        "nonnested_reversal_direct_argmax":
            r4["chains"][0]["mode"] == "direct_argmax_g"
            and r4["chains"][0]["nonnested_reversal_detected"]
            and r4["chains"][0]["selected_resolution"] == "caption"
            and r4["verdict"] == "census_stop_no_fine_absolute_gain",
        "tie_break_coarsest":
            r5["chains"][0]["selected_resolution"] == "caption"
            and r5["verdict"] == "census_stop_no_fine_absolute_gain",
        "tiny_n1_flat_is_consistent":
            r6["counts"]["coarse_n1_consistent"] == 1
            and r6["counts"]["coarse_n1_contradiction"] == 0
            and r6["chains"][0]["coarse_n1"][0]["n1_practically_flat"],
        "null_bias_correction_flips_support":
            r7["verdict"] == "census_stop_no_fine_absolute_gain"
            and r7["counts"]["bias_corrected_steps"] == 1
            and r7_raw["verdict"] == "fine_gain_supported",
    }
    return {"ok": all(checks.values()), "schema": SCHEMA_OUT, "checks": checks}
