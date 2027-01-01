"""反例三元组 (A, θ_bad, M) 最小检查器（CPU 冒烟阶段通用原语）。

对应门禁的最小数学增强：每个方案在预注册/冒烟前给出
  * A  : 前提台账（可执行检查 + 显式 manual 证据）；
  * θ_bad : 退化见证（常量/均值/类先验/共模/rank-1/源置换或常数/单 key）；
  * M  : 评测门负见证（坏解必须被门禁拒绝，且干净特征通过正对照）。

本模块只做有限样本、已登记 witness 族的机械检查；PASS 的语义是
「spec 登记的坏解均被拒绝」，不是「不存在其他捷径」。它不替代机器学习
推导、Lean 证明或预注册 GPU 实验，也不修改模型权重（grad_path 只清梯度）。
**推荐作为提前判别 / 反思工具，不是强制门禁**：其 PROBE/BLOCK 裁决不阻断
实验路线，是否采纳由推导、前提台账与预注册决定。

最小 spec（JSON）::

    {
      "schema": "ce-triple-spec/v1",
      "experiment": "name",
      "target": {"name": "pairing", "metric": "paired_margin",
                 "direction": "higher_is_better", "threshold": 0.1},
      "loss": {"kind": "metric", "metric": "paired_ce",
               "params": {"temperature": 0.1}},
      "gate": {"metrics": [
        {"name": "g1", "metric": "paired_margin",
         "direction": "higher_is_better", "threshold": 0.1},
        {"name": "g2", "metric": "centered_rms_over_mean_norm",
         "direction": "higher_is_better", "threshold": 0.02}
      ]},
      "assumptions": [
        {"id": "A1", "stmt": "encoder 参数接收梯度",
         "check": {"type": "grad_path", "module": "image_online"}},
        {"id": "A2", "stmt": "人工前提", "on_fail": "probe",
         "check": {"type": "manual", "evidence": "math/dev.md §..."}}
      ],
      "witnesses": {"families": ["constant", "mean", "common_mode", "rank1",
                                  "source_shuffle", "single_key"]}
    }

使用说明（推荐提前判别，不要当成唯一门禁）:
  * 指标方向：PR/rank99/top1_energy/excitation_score 是谱形状读数，
    ``METRIC_DEFAULT_DIRECTION`` 标为 ``descriptive``（不存在“越高越健康”的
    默认方向）；spec 中的 gate/target 仍必须显式给出 ``higher_is_better`` 或
    ``lower_is_better`` 并按实验预注册阈值解释。
  * 指标范围：内建指标测输入特征行上的直接余弦/配对与几何量（含
    excitation_score/PR/top1_energy/rank99/mean_share 等 pooled_geometry 口径）；
    PR/rank99/top1_energy/excitation_score 的默认方向是 descriptive，不是“越高
    越健康”；若实验主读出是 ridge/CCA `z→u`、frame AP、decoder CE 等，内建指标不等于实验
    主门。可先只做前提/几何/退化检查，或用 ``register_metric`` 注入与实验一致的自定义指标。
  * loss 口径：``loss`` 应映射真实训练目标（或至少与主读出同向的代理）；若没有
    忠实代理，设 ``loss.kind="none"`` 跳过 L 区分检查，避免 paired_ce 在近 chance
    特征上制造 ``shortcut_found`` 假象。
  * 阈值标定：先用干净基线/参考 ckpt 标定 target 与 gate 阈值；baseline 未过只说明
    spec 与当前特征口径不一致，先核查 tap/mask/frame/readout，再解释机制。
  * 不可执行前提：feature-only 运行下 grad_path/state_compat 等为 ``unknown``；
    默认只写 info，不判 PROBE；需要严格强制时显式设 ``strict_unverified=true``。
  * 不可用 witness：缺 token/label 的 witness 默认只写 info（``witness_skipped``）；
    需要严格覆盖时设 ``witnesses.strict_coverage=true``。
  * 常见过强场景：直接把历史实验的 ridge/frame 主读出替换成 raw cosine；用
    paired CE 代替真实训练损失；未标定阈值高于干净基线；在 pooled-only 特征上
    请求 single_key/class_prior；用与训练不同的 tap/mask/frame/特征空间。
"""

from __future__ import annotations

import copy
import dataclasses
import json
import math
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any, Callable, Mapping

import torch
import torch.nn.functional as F

from dev.common import geometry, retrieval_geometry
from dev.common import stats as common_stats
from dev.common.ckpt import (
    build_model,
    build_preset_model,
    feature_meta,
    feature_tensor,
    load_any_blob,
    load_blob,
)
from dev.common.eval_set import load_fixed_eval
from model.encoder import masked_token_mean

SPEC_SCHEMA = "ce-triple-spec/v1"
REPORT_SCHEMA = "ce-triple-report/v1"
__all__ = [
    "SPEC_SCHEMA", "REPORT_SCHEMA", "DIRECTIONS", "WITNESS_FAMILIES",
    "ASSUMPTION_CHECK_TYPES", "METRIC_FUNCTIONS", "WITNESS_GENERATORS",
    "ASSUMPTION_CHECKS", "SpecError", "FeatureBundle", "CheckContext",
    "validate_spec", "load_spec", "load_feature_bundle", "extract_model_bundle",
    "evaluate_metric", "evaluate_loss", "generate_witness", "run_assumption_checks",
    "register_metric", "register_witness", "register_assumption_check",
    "run_check", "summarize_report", "self_test",
]
DIRECTIONS = ("higher_is_better", "lower_is_better")
DESCRIPTIVE_DIRECTION = "descriptive"
SPECTRUM_DESCRIPTIVE_METRICS = ("centered_pr_over_d", "rank99", "top1_energy", "excitation_score")
DEFAULT_LOSS = {"kind": "metric", "metric": "paired_ce", "params": {"temperature": 0.1}}
DEFAULT_LOSS_TOLERANCE = 1e-9
WITNESS_FAMILIES = (
    "constant",
    "mean",
    "class_prior",
    "common_mode",
    "rank1",
    "source_shuffle",
    "source_constant",
    "single_key",
)
ASSUMPTION_CHECK_TYPES = ("grad_path", "state_compat", "tap_mask_consistency", "manual")

REFLECTION_PROMPTS = [
    "失败的 A 检查是代码实现违约，还是定理/推导边界外推？需要在 math/dev.md 或 Lean 前提出补哪条？",
    "找到的 θ_bad 是否从初始化可达？若 L 无法区分，是补约束 C，还是把实验降级为『动力学能否逃离捷径』的诊断？",
    "哪个门禁指标放行了 θ_bad？先修指标/口径，还是补正对照后再烧训练？",
    "若 witness 因缺 token/label 被跳过，是补数据口径还是从预注册移除该族？",
]


class SpecError(ValueError):
    pass


def _jsonable(value: Any) -> Any:
    if value is None or isinstance(value, (str, bool, int)):
        return value
    if isinstance(value, float):
        return value if math.isfinite(value) else None
    if isinstance(value, torch.Tensor):
        if value.numel() <= 64:
            return _jsonable(value.detach().cpu().tolist())
        return {"tensor_shape": list(value.shape), "dtype": str(value.dtype)}
    if hasattr(value, "tolist") and not isinstance(value, (list, tuple, dict)):
        try:
            seq = value.tolist()
            if not isinstance(seq, (list, tuple)):
                return _jsonable(seq)
            return _jsonable(seq) if len(str(seq)) <= 2048 else {"array_shape": list(getattr(value, "shape", ()))}
        except Exception:
            return str(value)
    if isinstance(value, Mapping):
        return {str(k): _jsonable(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_jsonable(v) for v in value]
    return str(value)


def _finite_or_none(value: Any) -> float | None:
    try:
        out = float(value)
    except (TypeError, ValueError):
        return None
    return out if math.isfinite(out) else None


def _passes(value: float | None, direction: str, threshold: float) -> bool:
    if value is None:
        return False
    if direction == "higher_is_better":
        return value > threshold
    return value < threshold


def _validate_metric_entry(entry: Mapping[str, Any], where: str, *, need_name: bool = False) -> None:
    if not isinstance(entry, Mapping):
        raise SpecError(f"{where} 必须是对象")
    metric = entry.get("metric")
    if metric not in METRIC_FUNCTIONS:
        raise SpecError(f"{where}.metric={metric!r} 不在已登记指标 {sorted(METRIC_FUNCTIONS)} 中")
    direction = entry.get("direction")
    if direction not in DIRECTIONS:
        raise SpecError(f"{where}.direction 必须是 {DIRECTIONS} 之一，得到 {direction!r}")
    threshold = entry.get("threshold")
    if isinstance(threshold, bool) or not isinstance(threshold, (int, float)) or not math.isfinite(float(threshold)):
        raise SpecError(f"{where}.threshold 必须是有限数值")
    if "params" in entry and not isinstance(entry["params"], Mapping):
        raise SpecError(f"{where}.params 必须是对象")
    if need_name and not str(entry.get("name", "")).strip():
        raise SpecError(f"{where}.name 不能为空")


def _validate_loss_spec(spec: Mapping[str, Any]) -> None:
    kind = str(spec.get("kind", "metric"))
    if kind in ("none", "skip"):
        return
    if kind == "metric":
        metric = spec.get("metric", "paired_ce")
        if metric not in METRIC_FUNCTIONS:
            raise SpecError(f"loss.metric={metric!r} 不在已登记指标中")
        if "params" in spec and not isinstance(spec["params"], Mapping):
            raise SpecError("loss.params 必须是对象")
        return
    if kind == "weighted_sum":
        terms = spec.get("terms")
        if not isinstance(terms, list) or not terms:
            raise SpecError("loss.terms 必须是非空列表")
        for i, term in enumerate(terms):
            if not isinstance(term, Mapping):
                raise SpecError(f"loss.terms[{i}] 必须是对象")
            metric = term.get("metric")
            if metric not in METRIC_FUNCTIONS:
                raise SpecError(f"loss.terms[{i}].metric={metric!r} 未登记")
            if "params" in term and not isinstance(term["params"], Mapping):
                raise SpecError(f"loss.terms[{i}].params 必须是对象")
            for key in ("weight", "sign"):
                if key in term and (isinstance(term[key], bool) or not isinstance(term[key], (int, float))):
                    raise SpecError(f"loss.terms[{i}].{key} 必须是数值")
        return
    raise SpecError(f"loss.kind={kind!r} 不支持（metric|weighted_sum|none）")


def validate_spec(spec: Mapping[str, Any]) -> None:
    if not isinstance(spec, Mapping):
        raise SpecError("spec 必须是 JSON 对象")
    if spec.get("schema") != SPEC_SCHEMA:
        raise SpecError(f"spec.schema 必须为 {SPEC_SCHEMA!r}，得到 {spec.get('schema')!r}")
    if not str(spec.get("experiment", "")).strip():
        raise SpecError("spec.experiment 不能为空")

    target = spec.get("target")
    if not isinstance(target, Mapping):
        raise SpecError("spec.target 必须是对象")
    _validate_metric_entry(target, "target")
    if not str(target.get("name", "")).strip():
        raise SpecError("target.name 不能为空")

    loss_spec = spec.get("loss", DEFAULT_LOSS)
    if not isinstance(loss_spec, Mapping):
        raise SpecError("spec.loss 必须是对象")
    _validate_loss_spec(loss_spec)

    gate = spec.get("gate")
    if not isinstance(gate, Mapping):
        raise SpecError("spec.gate 必须是对象")
    metrics = gate.get("metrics")
    if not isinstance(metrics, list) or not metrics:
        raise SpecError("gate.metrics 必须是非空列表")
    for i, entry in enumerate(metrics):
        _validate_metric_entry(entry, f"gate.metrics[{i}]", need_name=False)

    assumptions = spec.get("assumptions")
    if not isinstance(assumptions, list) or not assumptions:
        raise SpecError("assumptions 必须是非空列表（至少显式写出前提台账）")
    seen_ids: set[str] = set()
    for i, entry in enumerate(assumptions):
        if not isinstance(entry, Mapping):
            raise SpecError(f"assumptions[{i}] 必须是对象")
        aid = str(entry.get("id", "")).strip()
        if not aid:
            raise SpecError(f"assumptions[{i}].id 不能为空")
        if aid in seen_ids:
            raise SpecError(f"assumptions 重复 id={aid!r}")
        seen_ids.add(aid)
        if not str(entry.get("stmt", "")).strip():
            raise SpecError(f"assumptions[{i}].stmt 不能为空")
        check = entry.get("check")
        if not isinstance(check, Mapping):
            raise SpecError(f"assumptions[{i}].check 必须是对象")
        ctype = check.get("type")
        if ctype not in ASSUMPTION_CHECKS:
            raise SpecError(f"assumptions[{i}].check.type={ctype!r} 不在 {sorted(ASSUMPTION_CHECKS)}")
        if ctype == "manual" and not str(check.get("evidence", "")).strip():
            raise SpecError(f"assumptions[{i}] manual 检查需要非空 evidence")
        on_fail = entry.get("on_fail", "block")
        if on_fail not in ("block", "probe", "ignore"):
            raise SpecError(f"assumptions[{i}].on_fail 必须是 block|probe|ignore")
        if ctype == "grad_path" and not str(check.get("module", "")).strip():
            raise SpecError(f"assumptions[{i}] grad_path 需要 module")

    witnesses = spec.get("witnesses")
    if not isinstance(witnesses, Mapping):
        raise SpecError("spec.witnesses 必须是对象")
    families = witnesses.get("families")
    if not isinstance(families, list) or not families:
        raise SpecError("witnesses.families 必须是非空列表")
    for i, item in enumerate(families):
        if not isinstance(item, str) or item not in WITNESS_GENERATORS:
            raise SpecError(f"witnesses.families[{i}]={item!r} 不在 {sorted(WITNESS_GENERATORS)}")
    if "params" in witnesses and not isinstance(witnesses["params"], Mapping):
        raise SpecError("witnesses.params 必须是对象")
    if "strict_coverage" in witnesses and not isinstance(witnesses["strict_coverage"], bool):
        raise SpecError("witnesses.strict_coverage 必须是布尔值")

    tol = spec.get("loss_tolerance", DEFAULT_LOSS_TOLERANCE)
    if isinstance(tol, bool) or not isinstance(tol, (int, float)) or not math.isfinite(float(tol)) or float(tol) < 0.0:
        raise SpecError("spec.loss_tolerance 必须是非负有限数值")
    if "strict_unverified" in spec and not isinstance(spec["strict_unverified"], bool):
        raise SpecError("spec.strict_unverified 必须是布尔值")


def load_spec(path: str | Path) -> dict[str, Any]:
    with open(path, "r", encoding="utf-8") as handle:
        spec = json.load(handle)
    validate_spec(spec)
    return spec


@dataclass
class FeatureBundle:
    image: torch.Tensor
    text: torch.Tensor
    image_tokens: torch.Tensor | None = None
    text_tokens: torch.Tensor | None = None
    image_valid: torch.Tensor | None = None
    text_valid: torch.Tensor | None = None
    labels: torch.Tensor | None = None
    meta: dict[str, Any] = field(default_factory=dict)
    provenance: dict[str, Any] = field(default_factory=dict)


@dataclass
class CheckContext:
    spec: dict[str, Any]
    bundle: FeatureBundle
    model: torch.nn.Module | None = None
    cfg: Any | None = None
    tokenizer: Any | None = None
    blob: dict[str, Any] | None = None
    device: torch.device = field(default_factory=lambda: torch.device("cpu"))
    images: torch.Tensor | None = None
    text_ids: torch.Tensor | None = None
    pad_id: int = 0
    mask_id: int = 4
    seed: int = 0


# ---------------------------------------------------------------------------
# 指标与损失（复用 dev.common.geometry / retrieval_geometry）
# ---------------------------------------------------------------------------


def _pair_scores(bundle: FeatureBundle) -> torch.Tensor:
    if bundle.image is None or bundle.text is None:
        raise ValueError("缺少 image/text 特征")
    if bundle.image.ndim != 2 or bundle.text.ndim != 2:
        raise ValueError("image/text 必须是池化后的 [N,d] 行")
    if bundle.image.size(0) != bundle.text.size(0):
        raise ValueError(f"image/text 行数不一致：{bundle.image.size(0)} vs {bundle.text.size(0)}")
    if bundle.image.size(0) < 2:
        raise ValueError("至少需要 2 对配对行")
    return retrieval_geometry.cosine_scores(bundle.image.float(), bundle.text.float())


def _metric_retrieval_top1(bundle: FeatureBundle, params: Mapping[str, Any]) -> dict[str, Any]:
    metrics = retrieval_geometry.retrieval_metrics(_pair_scores(bundle), include_ranks=False)
    return {
        "value": float(metrics["mean_top1"]),
        "details": {
            "i2t_top1": float(metrics["i2t"]["top1"]),
            "t2i_top1": float(metrics["t2i"]["top1"]),
            "chance_top1": float(metrics["chance_top1"]),
            "n": int(metrics["n"]),
        },
    }


def _metric_paired_margin(bundle: FeatureBundle, params: Mapping[str, Any]) -> dict[str, Any]:
    metrics = retrieval_geometry.retrieval_metrics(_pair_scores(bundle), include_ranks=False)
    value = 0.5 * (float(metrics["i2t_own_minus_other"]) + float(metrics["t2i_own_minus_other"]))
    return {
        "value": value,
        "details": {
            "i2t_own_minus_other": float(metrics["i2t_own_minus_other"]),
            "t2i_own_minus_other": float(metrics["t2i_own_minus_other"]),
            "chance_top1": float(metrics["chance_top1"]),
            "n": int(metrics["n"]),
        },
    }


def _metric_paired_ce(bundle: FeatureBundle, params: Mapping[str, Any]) -> dict[str, Any]:
    tau = float(params.get("temperature", 0.1))
    if not tau > 0.0:
        raise ValueError("paired_ce 需要 temperature > 0")
    scores = _pair_scores(bundle)
    n = int(scores.size(0))
    logits = scores / tau
    target = torch.arange(n, device=logits.device)
    ce_i2t = F.cross_entropy(logits, target)
    ce_t2i = F.cross_entropy(logits.t(), target)
    value = 0.5 * (ce_i2t + ce_t2i)
    acc_i2t = float((logits.argmax(dim=1) == target).double().mean())
    acc_t2i = float((logits.t().argmax(dim=1) == target).double().mean())
    return {
        "value": float(value),
        "details": {
            "temperature": tau,
            "ce_i2t": float(ce_i2t),
            "ce_t2i": float(ce_t2i),
            "acc_i2t": acc_i2t,
            "acc_t2i": acc_t2i,
            "log_n": math.log(n),
            "n": n,
        },
    }


def _modality_names(params: Mapping[str, Any], default: str = "both") -> list[str]:
    modality = str(params.get("modality", default))
    if modality not in ("image", "text", "both"):
        raise ValueError(f"modality 必须是 image|text|both，得到 {modality!r}")
    return ["image", "text"] if modality == "both" else [modality]


def _metric_geometry(bundle: FeatureBundle, params: Mapping[str, Any], key: str) -> dict[str, Any]:
    per: dict[str, float | None] = {}
    for name in _modality_names(params):
        x = getattr(bundle, name)
        if x is None:
            raise ValueError(f"缺少 {name} 特征")
        xd = x.detach().double()
        if key == "mean_energy_fraction":
            mean = xd.mean(dim=0)
            energy = float(xd.square().sum(dim=1).mean())
            val = float(mean.square().sum()) / max(energy, 1e-12)
            val = _finite_or_none(val)
        elif key == "centered_rms_over_mean_norm":
            mean = xd.mean(dim=0)
            centered_trace = float((xd - mean).square().sum(dim=1).mean())
            mean_norm = float(mean.norm())
            if mean_norm <= 1e-12:
                val = 0.0 if centered_trace <= 1e-12 else None
            else:
                val = math.sqrt(max(centered_trace, 0.0)) / mean_norm
        elif key == "centered_pr_over_d":
            report = geometry.spectrum_report(xd, center=True, topk=())
            val = _finite_or_none(report.get("pr_over_d"))
        else:
            raise ValueError(f"未知几何指标 {key}")
        per[name] = val
    vals = list(per.values())
    if any(v is None for v in vals):
        aggregate = None
    elif key == "mean_energy_fraction":
        aggregate = max(float(v) for v in vals)
    else:
        aggregate = min(float(v) for v in vals)
    return {"value": aggregate, "details": {"per_modality": per, "aggregate": "max" if key == "mean_energy_fraction" else "min"}}


def _metric_excitation(bundle: FeatureBundle, params: Mapping[str, Any]) -> dict[str, Any]:
    """SADL 型 excitation score（与 dev/common/stats.representation_geometry 同口径）。"""
    per: dict[str, float | None] = {}
    for name in _modality_names(params):
        x = getattr(bundle, name)
        if x is None:
            raise ValueError(f"缺少 {name} 特征")
        result = common_stats.excitation_score(x)
        per[name] = _finite_or_none(result.get("score")) if result.get("valid") else None
    vals = list(per.values())
    aggregate = None if any(v is None for v in vals) else min(float(v) for v in vals)
    return {"value": aggregate, "details": {"per_modality": per, "aggregate": "min"}}


def _metric_spectrum_scalar(bundle: FeatureBundle, params: Mapping[str, Any], key: str) -> dict[str, Any]:
    per: dict[str, float | None] = {}
    for name in _modality_names(params):
        x = getattr(bundle, name)
        if x is None:
            raise ValueError(f"缺少 {name} 特征")
        report = geometry.spectrum_report(x.detach().double(), center=True, topk=())
        per[name] = _finite_or_none(report.get(key))
    vals = list(per.values())
    if any(v is None for v in vals):
        aggregate = None
    elif key == "top1_energy":
        aggregate = max(float(v) for v in vals)
    else:
        aggregate = min(float(v) for v in vals)
    return {"value": aggregate, "details": {"per_modality": per, "aggregate": "max" if key == "top1_energy" else "min"}}


def _simple_metric_value(name: str, bundle: FeatureBundle, params: Mapping[str, Any]) -> float | None:
    if name not in ("paired_margin", "paired_ce", "retrieval_top1"):
        raise ValueError(f"source_pairing_delta.base 不支持 {name!r}")
    result = evaluate_metric(name, bundle, params)
    return result["value"]


def _metric_source_pairing_delta(bundle: FeatureBundle, params: Mapping[str, Any]) -> dict[str, Any]:
    base = str(params.get("base", "paired_margin"))
    if base not in ("paired_margin", "paired_ce", "retrieval_top1"):
        raise ValueError("source_pairing_delta.base 必须是 paired_margin|paired_ce|retrieval_top1")
    modality = str(params.get("modality", "text"))
    if modality not in ("image", "text"):
        raise ValueError("source_pairing_delta.modality 必须是 image|text")
    repeats = max(1, int(params.get("repeats", 5)))
    base_params = params.get("base_params") or {}
    direction = METRIC_DEFAULT_DIRECTION[base]
    clean = _simple_metric_value(base, bundle, base_params)
    if clean is None:
        return {"value": None, "details": {"base": base, "reason": "clean_unavailable"}}
    gen = torch.Generator(device="cpu").manual_seed(int(params.get("seed", 0)))
    n = int(bundle.image.size(0))
    deltas: list[float] = []
    for _ in range(repeats):
        perm = torch.randperm(n, generator=gen)
        if modality == "text":
            witness_bundle = replace(
                bundle,
                text=bundle.text[perm].clone(),
                text_tokens=None if bundle.text_tokens is None else bundle.text_tokens[perm].clone(),
                text_valid=None if bundle.text_valid is None else bundle.text_valid[perm].clone(),
            )
        else:
            witness_bundle = replace(
                bundle,
                image=bundle.image[perm].clone(),
                image_tokens=None if bundle.image_tokens is None else bundle.image_tokens[perm].clone(),
                image_valid=None if bundle.image_valid is None else bundle.image_valid[perm].clone(),
            )
        permuted = _simple_metric_value(base, witness_bundle, base_params)
        if permuted is None:
            continue
        degrade = (clean - permuted) if direction == "higher_is_better" else (permuted - clean)
        deltas.append(float(degrade))
    value = float(sum(deltas) / len(deltas)) if deltas else None
    return {
        "value": value,
        "details": {
            "base": base,
            "modality": modality,
            "repeats": repeats,
            "seed": int(params.get("seed", 0)),
            "clean": clean,
            "degradations": deltas,
        },
    }


METRIC_FUNCTIONS: dict[str, Callable[[FeatureBundle, Mapping[str, Any]], dict[str, Any]]] = {
    "retrieval_top1": _metric_retrieval_top1,
    "paired_margin": _metric_paired_margin,
    "paired_ce": _metric_paired_ce,
    "mean_energy_fraction": lambda b, p: _metric_geometry(b, p, "mean_energy_fraction"),
    "mean_share": lambda b, p: _metric_geometry(b, p, "mean_energy_fraction"),
    "centered_rms_over_mean_norm": lambda b, p: _metric_geometry(b, p, "centered_rms_over_mean_norm"),
    "centered_pr_over_d": lambda b, p: _metric_geometry(b, p, "centered_pr_over_d"),
    "excitation_score": _metric_excitation,
    "top1_energy": lambda b, p: _metric_spectrum_scalar(b, p, "top1_energy"),
    "rank99": lambda b, p: _metric_spectrum_scalar(b, p, "rank99"),
    "source_pairing_delta": _metric_source_pairing_delta,
}

METRIC_DEFAULT_DIRECTION: dict[str, str] = {
    "retrieval_top1": "higher_is_better",
    "paired_margin": "higher_is_better",
    "paired_ce": "lower_is_better",
    "mean_energy_fraction": "lower_is_better",
    "mean_share": "lower_is_better",
    "centered_rms_over_mean_norm": "higher_is_better",
    "centered_pr_over_d": DESCRIPTIVE_DIRECTION,
    "excitation_score": DESCRIPTIVE_DIRECTION,
    "top1_energy": DESCRIPTIVE_DIRECTION,
    "rank99": DESCRIPTIVE_DIRECTION,
    "source_pairing_delta": "higher_is_better",
}


def evaluate_metric(name: str, bundle: FeatureBundle, params: Mapping[str, Any] | None = None) -> dict[str, Any]:
    if name not in METRIC_FUNCTIONS:
        raise ValueError(f"未登记指标 {name!r}；可选 {sorted(METRIC_FUNCTIONS)}")
    result = METRIC_FUNCTIONS[name](bundle, params or {})
    value = _finite_or_none(result.get("value"))
    return {
        "metric": name,
        "value": value,
        "default_direction": METRIC_DEFAULT_DIRECTION[name],
        "details": _jsonable(result.get("details") or {}),
    }


def evaluate_loss(loss_spec: Mapping[str, Any], bundle: FeatureBundle) -> dict[str, Any]:
    kind = str(loss_spec.get("kind", "metric"))
    if kind in ("none", "skip"):
        return {"value": None, "kind": kind, "skipped": True, "terms": {}, "details": {}}
    if kind == "metric":
        name = str(loss_spec.get("metric", "paired_ce"))
        result = evaluate_metric(name, bundle, loss_spec.get("params") or {})
        return {"value": result["value"], "kind": kind, "terms": {name: result["value"]}, "details": {name: result["details"]}}
    if kind == "weighted_sum":
        total = 0.0
        terms: dict[str, float | None] = {}
        details: dict[str, Any] = {}
        for i, term in enumerate(loss_spec.get("terms") or []):
            name = str(term["metric"])
            result = evaluate_metric(name, bundle, term.get("params") or {})
            value = result["value"]
            label = str(term.get("name") or f"{name}[{i}]")
            terms[label] = value
            details[label] = result["details"]
            if value is None:
                return {"value": None, "kind": kind, "terms": terms, "details": details, "reason": f"term {label} unavailable"}
            weight = float(term.get("weight", 1.0))
            sign = float(term.get("sign", 1.0))
            total += weight * sign * float(value)
        return {"value": _finite_or_none(total), "kind": kind, "terms": terms, "details": details}
    raise ValueError(f"未知 loss.kind={kind!r}")


# ---------------------------------------------------------------------------
# 特征装载 / 模型抽取
# ---------------------------------------------------------------------------


def _as_bool_valid(value: Any) -> torch.Tensor | None:
    if value is None:
        return None
    tensor = feature_tensor(value)
    return tensor.detach().cpu().bool()


def _pool_if_needed(value: Any, valid_value: Any, name: str) -> tuple[torch.Tensor, torch.Tensor | None, torch.Tensor | None]:
    tensor = feature_tensor(value).detach().cpu().float()
    valid = _as_bool_valid(valid_value)
    if tensor.ndim == 2:
        if valid is not None and valid.ndim == 2:
            raise ValueError(f"{name}: 2D 行特征不接受 2D valid mask")
        return tensor, None, None
    if tensor.ndim != 3:
        raise ValueError(f"{name}: 特征必须是 [N,d] 或 [N,L,d]，得到 {tuple(tensor.shape)}")
    if valid is None:
        valid = torch.ones(tensor.shape[:2], dtype=torch.bool)
    if tuple(valid.shape) != tuple(tensor.shape[:2]):
        raise ValueError(f"{name}: valid 形状 {tuple(valid.shape)} 与 tokens {tuple(tensor.shape[:2])} 不一致")
    pooled = masked_token_mean(tensor, valid).float()
    return pooled, tensor, valid


def _pick_blob_key(blob: Mapping[str, Any], explicit: str, candidates: tuple[str, ...], label: str) -> str | None:
    if explicit:
        if explicit not in blob:
            raise ValueError(f"{label} 键 {explicit!r} 不存在；现有键：{sorted(map(str, blob.keys()))[:16]}")
        return explicit
    for key in candidates:
        if key in blob:
            return key
    return None


def load_feature_bundle(path: str | Path, data_spec: Mapping[str, Any] | None = None) -> tuple[FeatureBundle, dict[str, Any]]:
    blob = load_any_blob(path)
    if not isinstance(blob, Mapping):
        raise ValueError(f"{path} 不是特征字典（需要同时含 image/text 两模态）")
    data_spec = data_spec or {}
    image_key = _pick_blob_key(blob, str(data_spec.get("image_key", "") or ""), ("image_final_mean", "image_pooled", "image_mean", "image", "img"), "image")
    text_key = _pick_blob_key(blob, str(data_spec.get("text_key", "") or ""), ("text_final_mean", "text_pooled", "text_mean", "text", "txt"), "text")
    if image_key is None or text_key is None:
        raise ValueError(f"特征字典缺少 image/text 键；现有键：{sorted(map(str, blob.keys()))[:20]}")
    image_tokens_key = str(data_spec.get("image_tokens_key", "") or "")
    text_tokens_key = str(data_spec.get("text_tokens_key", "") or "")
    if image_tokens_key and image_tokens_key not in blob:
        raise ValueError(f"image_tokens_key={image_tokens_key!r} 不存在")
    if text_tokens_key and text_tokens_key not in blob:
        raise ValueError(f"text_tokens_key={text_tokens_key!r} 不存在")
    image_valid_key = str(data_spec.get("image_valid_key", "") or "") or "image_valid"
    text_valid_key = str(data_spec.get("text_valid_key", "") or "") or "text_valid"
    labels_key = _pick_blob_key(blob, str(data_spec.get("labels_key", "") or ""), ("labels", "label"), "labels")
    image_valid_value = blob.get(image_valid_key) if image_valid_key in blob else None
    text_valid_value = blob.get(text_valid_key) if text_valid_key in blob else None
    image_rows, image_tokens, image_valid = _pool_if_needed(blob[image_key], image_valid_value, "image")
    text_rows, text_tokens, text_valid = _pool_if_needed(blob[text_key], text_valid_value, "text")
    if image_tokens_key:
        image_tokens, extra_valid = _extract_tokens_only(blob[image_tokens_key], image_valid_value, "image_tokens")
        if extra_valid is not None:
            image_valid = extra_valid
    if text_tokens_key:
        text_tokens, extra_valid = _extract_tokens_only(blob[text_tokens_key], text_valid_value, "text_tokens")
        if extra_valid is not None:
            text_valid = extra_valid
    if image_rows.size(0) != text_rows.size(0):
        raise ValueError(f"image/text 行数不一致：{image_rows.size(0)} vs {text_rows.size(0)}")
    if image_rows.size(0) < 2:
        raise ValueError("至少需要 2 对配对行")
    if not torch.isfinite(image_rows).all() or not torch.isfinite(text_rows).all():
        raise ValueError("image/text 特征包含非有限值")
    labels = None
    if labels_key is not None:
        labels = feature_tensor(blob[labels_key]).detach().cpu()
    meta_raw = feature_meta(blob)
    meta = dict(meta_raw) if isinstance(meta_raw, Mapping) else {}
    provenance = {
        "source": "features",
        "path": str(path),
        "keys": {
            "image": image_key,
            "text": text_key,
            "image_tokens": image_tokens_key or None,
            "text_tokens": text_tokens_key or None,
            "labels": labels_key,
        },
        "shapes": {
            "image": list(image_rows.shape),
            "text": list(text_rows.shape),
            "image_tokens": None if image_tokens is None else list(image_tokens.shape),
            "text_tokens": None if text_tokens is None else list(text_tokens.shape),
        },
    }
    bundle = FeatureBundle(
        image=image_rows,
        text=text_rows,
        image_tokens=image_tokens,
        text_tokens=text_tokens,
        image_valid=image_valid,
        text_valid=text_valid,
        labels=labels,
        meta=meta,
        provenance=provenance,
    )
    return bundle, provenance


def _extract_tokens_only(value: Any, valid_value: Any, name: str) -> tuple[torch.Tensor, torch.Tensor | None]:
    tensor = feature_tensor(value).detach().cpu().float()
    if tensor.ndim != 3:
        raise ValueError(f"{name} 必须是 [N,L,d]，得到 {tuple(tensor.shape)}")
    valid = _as_bool_valid(valid_value)
    if valid is None:
        valid = torch.ones(tensor.shape[:2], dtype=torch.bool)
    if tuple(valid.shape) != tuple(tensor.shape[:2]):
        raise ValueError(f"{name}: valid 形状与 tokens 不一致")
    return tensor, valid


def _model_param_dtype(model: torch.nn.Module) -> torch.dtype:
    try:
        return next(model.parameters()).dtype
    except StopIteration:
        return torch.float32


def extract_model_bundle(
    model: torch.nn.Module,
    cfg: Any,
    tokenizer: Any,
    images: torch.Tensor,
    text_ids: torch.Tensor,
    device: torch.device,
    *,
    pad_id: int | None = None,
) -> tuple[FeatureBundle, dict[str, Any]]:
    pad = int(getattr(tokenizer, "pad_id", 0) or 0) if pad_id is None else int(pad_id)
    dtype = _model_param_dtype(model)
    img = images.detach().cpu().float()
    if img.numel() and float(img.max()) > 1.5:
        img = img / 255.0
    img = img.to(device=device, dtype=dtype)
    ids = text_ids.detach().cpu().long().to(device)
    was_training = model.training
    model.eval()
    try:
        with torch.no_grad():
            img_out = model.image_online(img)
            z_img, valid_img = img_out if isinstance(img_out, tuple) else (img_out, None)
            txt_out = model.text_online(ids, pad_id=pad)
            z_txt, valid_txt = txt_out if isinstance(txt_out, tuple) else (txt_out, None)
            if valid_img is None:
                valid_img = torch.ones(z_img.shape[:2], dtype=torch.bool, device=z_img.device)
            if valid_txt is None:
                valid_txt = torch.ones(z_txt.shape[:2], dtype=torch.bool, device=z_txt.device)
            pooled_i = masked_token_mean(z_img.float(), valid_img).float().cpu()
            pooled_t = masked_token_mean(z_txt.float(), valid_txt).float().cpu()
            tokens_i = z_img.float().cpu()
            tokens_t = z_txt.float().cpu()
            valid_i = valid_img.detach().cpu().bool()
            valid_t = valid_txt.detach().cpu().bool()
    finally:
        model.train(mode=was_training)
    if pooled_i.size(0) != pooled_t.size(0):
        raise ValueError("模型抽取的 image/text 行数不一致")
    meta = {"cfg_dim": int(getattr(cfg, "dim", 0) or 0), "text_len": int(getattr(cfg, "text_len", 0) or 0), "image_size": int(getattr(cfg, "image_size", 0) or 0)}
    provenance = {
        "source": "model",
        "samples": int(pooled_i.size(0)),
        "pad_id": pad,
        "shapes": {
            "image": list(pooled_i.shape),
            "text": list(pooled_t.shape),
            "image_tokens": list(tokens_i.shape),
            "text_tokens": list(tokens_t.shape),
        },
    }
    bundle = FeatureBundle(
        image=pooled_i,
        text=pooled_t,
        image_tokens=tokens_i,
        text_tokens=tokens_t,
        image_valid=valid_i,
        text_valid=valid_t,
        meta=meta,
        provenance=provenance,
    )
    return bundle, provenance


# ---------------------------------------------------------------------------
# 退化见证 θ_bad
# ---------------------------------------------------------------------------


def _pooled_witness(bundle: FeatureBundle, *, image: torch.Tensor | None = None, text: torch.Tensor | None = None, note: str) -> FeatureBundle:
    prov = dict(bundle.provenance)
    transforms = list(prov.get("witness_transforms") or [])
    transforms.append(note)
    prov["witness_transforms"] = transforms
    return replace(
        bundle,
        image=bundle.image if image is None else image,
        text=bundle.text if text is None else text,
        image_tokens=None,
        text_tokens=None,
        image_valid=None,
        text_valid=None,
        provenance=prov,
    )


def _fill_rows(x: torch.Tensor, kind: str) -> torch.Tensor:
    if kind == "mean":
        return x.mean(dim=0, keepdim=True).expand_as(x).clone()
    if kind == "first":
        return x[:1].expand_as(x).clone()
    if kind == "zero":
        return torch.zeros_like(x)
    raise ValueError(f"fill 不支持 {kind!r}")

def _witness_constant(bundle: FeatureBundle, params: Mapping[str, Any]) -> dict[str, Any]:
    return {"status": "ok", "bundle": _pooled_witness(bundle, image=_fill_rows(bundle.image, "first"), text=_fill_rows(bundle.text, "first"), note="constant")}


def _witness_mean(bundle: FeatureBundle, params: Mapping[str, Any]) -> dict[str, Any]:
    return {"status": "ok", "bundle": _pooled_witness(bundle, image=_fill_rows(bundle.image, "mean"), text=_fill_rows(bundle.text, "mean"), note="mean")}


def _witness_class_prior(bundle: FeatureBundle, params: Mapping[str, Any]) -> dict[str, Any]:
    labels = bundle.labels
    if labels is None:
        return {"status": "skipped", "reason": "missing_labels"}
    labels = labels.detach().cpu()
    if labels.ndim not in (1, 2):
        return {"status": "skipped", "reason": f"unsupported_labels_ndim:{labels.ndim}"}
    def replace_classes(x: torch.Tensor) -> torch.Tensor:
        if labels.ndim == 1:
            out = torch.zeros_like(x)
            valid = labels >= 0
            global_mean = x[valid].mean(0, keepdim=True) if bool(valid.any()) else x.mean(0, keepdim=True)
            for value in torch.unique(labels[valid]).tolist():
                mask = labels == value
                if bool(mask.any()):
                    out[mask] = x[mask].mean(0, keepdim=True)
            if bool((~valid).any()):
                out[~valid] = global_mean
            return out
        membership = labels.bool()
        global_mean = x.mean(0, keepdim=True)
        class_means = []
        for k in range(membership.size(1)):
            mk = membership[:, k]
            class_means.append(x[mk].mean(0) if bool(mk.any()) else global_mean[0])
        class_means = torch.stack(class_means, dim=0).to(dtype=x.dtype)
        counts = membership.sum(dim=1, keepdim=True).to(dtype=x.dtype)
        weighted = membership.to(dtype=x.dtype) @ class_means
        return torch.where(counts > 0, weighted / counts.clamp_min(1.0), global_mean.expand_as(x))
    return {"status": "ok", "bundle": _pooled_witness(bundle, image=replace_classes(bundle.image), text=replace_classes(bundle.text), note="class_prior")}


def _common_mode_rows(x: torch.Tensor) -> torch.Tensor:
    mean = x.mean(dim=0, keepdim=True)
    norm = mean.norm()
    if float(norm) <= 1e-12:
        return torch.zeros_like(x)
    direction = mean / norm
    return (x @ direction.t()) @ direction


def _witness_common_mode(bundle: FeatureBundle, params: Mapping[str, Any]) -> dict[str, Any]:
    return {"status": "ok", "bundle": _pooled_witness(bundle, image=_common_mode_rows(bundle.image), text=_common_mode_rows(bundle.text), note="common_mode")}


def _rank1_rows(x: torch.Tensor) -> torch.Tensor:
    xf = x.float()
    if xf.numel() == 0:
        return xf
    try:
        u, s, vh = torch.linalg.svd(xf, full_matrices=False)
    except RuntimeError:
        return xf
    if s.numel() == 0 or float(s[0]) <= 1e-12:
        return torch.zeros_like(xf)
    recon = (u[:, :1] * s[:1]) @ vh[:1, :]
    return recon.to(dtype=x.dtype)


def _witness_rank1(bundle: FeatureBundle, params: Mapping[str, Any]) -> dict[str, Any]:
    return {"status": "ok", "bundle": _pooled_witness(bundle, image=_rank1_rows(bundle.image), text=_rank1_rows(bundle.text), note="rank1")}


def _witness_source_shuffle(bundle: FeatureBundle, params: Mapping[str, Any]) -> dict[str, Any]:
    modality = str(params.get("modality", "text"))
    if modality not in ("image", "text"):
        raise ValueError("source_shuffle.modality 必须是 image|text")
    n = int(bundle.image.size(0))
    gen = torch.Generator(device="cpu").manual_seed(int(params.get("seed", 0)))
    perm = torch.randperm(n, generator=gen)
    if modality == "text":
        wb = replace(
            bundle,
            text=bundle.text[perm].clone(),
            text_tokens=None if bundle.text_tokens is None else bundle.text_tokens[perm].clone(),
            text_valid=None if bundle.text_valid is None else bundle.text_valid[perm].clone(),
        )
    else:
        wb = replace(
            bundle,
            image=bundle.image[perm].clone(),
            image_tokens=None if bundle.image_tokens is None else bundle.image_tokens[perm].clone(),
            image_valid=None if bundle.image_valid is None else bundle.image_valid[perm].clone(),
        )
    prov = dict(wb.provenance)
    transforms = list(prov.get("witness_transforms") or [])
    transforms.append(f"source_shuffle:{modality}:seed={int(params.get('seed', 0))}")
    prov["witness_transforms"] = transforms
    return {"status": "ok", "bundle": replace(wb, provenance=prov)}


def _witness_source_constant(bundle: FeatureBundle, params: Mapping[str, Any]) -> dict[str, Any]:
    modality = str(params.get("modality", "text"))
    fill = str(params.get("fill", "mean"))
    if modality not in ("image", "text"):
        raise ValueError("source_constant.modality 必须是 image|text")
    if modality == "text":
        return {"status": "ok", "bundle": _pooled_witness(bundle, text=_fill_rows(bundle.text, fill), note=f"source_constant:text:{fill}")}
    return {"status": "ok", "bundle": _pooled_witness(bundle, image=_fill_rows(bundle.image, fill), note=f"source_constant:image:{fill}")}


def _collapse_tokens(tokens: torch.Tensor, valid: torch.Tensor | None, *, selection: str, token_index: int | None) -> tuple[torch.Tensor, torch.Tensor]:
    if valid is None:
        valid = torch.ones(tokens.shape[:2], dtype=torch.bool, device=tokens.device)
    valid = valid.to(dtype=torch.bool, device=tokens.device)
    collapsed = tokens.clone()
    pooled = torch.zeros((tokens.size(0), tokens.size(2)), dtype=tokens.dtype, device=tokens.device)
    for i in range(int(tokens.size(0))):
        idxs = valid[i].nonzero(as_tuple=False).flatten()
        if idxs.numel() == 0:
            continue
        if selection == "first_valid":
            chosen = int(idxs[0])
        elif selection == "last_valid":
            chosen = int(idxs[-1])
        elif selection == "max_norm":
            norms = tokens[i, idxs].norm(dim=-1)
            chosen = int(idxs[int(norms.argmax())])
        elif selection == "index":
            chosen = min(max(int(token_index if token_index is not None else 0), 0), int(tokens.size(1)) - 1)
        else:
            raise ValueError(f"single_key.selection 不支持 {selection!r}")
        chosen_token = tokens[i, chosen]
        collapsed[i, idxs] = chosen_token
        pooled[i] = chosen_token
    return pooled, collapsed


def _witness_single_key(bundle: FeatureBundle, params: Mapping[str, Any]) -> dict[str, Any]:
    modality = str(params.get("modality", "both"))
    if modality not in ("image", "text", "both"):
        raise ValueError("single_key.modality 必须是 image|text|both")
    selection = str(params.get("selection", "first_valid"))
    token_index = params.get("token_index")
    names = ["image", "text"] if modality == "both" else [modality]
    updates: dict[str, Any] = {}
    notes: list[str] = []
    for name in names:
        tokens = getattr(bundle, f"{name}_tokens")
        valid = getattr(bundle, f"{name}_valid")
        if tokens is None:
            if modality != "both":
                return {"status": "skipped", "reason": f"missing_{name}_token_rows"}
            continue
        pooled, collapsed = _collapse_tokens(tokens, valid, selection=selection, token_index=token_index)
        updates[name] = pooled
        updates[f"{name}_tokens"] = collapsed
        updates[f"{name}_valid"] = torch.ones(tokens.shape[:2], dtype=torch.bool, device=tokens.device) if valid is None else valid.bool()
        notes.append(f"single_key:{name}:{selection}")
    if not notes:
        return {"status": "skipped", "reason": "missing_token_rows"}
    prov = dict(bundle.provenance)
    transforms = list(prov.get("witness_transforms") or [])
    transforms.extend(notes)
    prov["witness_transforms"] = transforms
    wb = replace(bundle, provenance=prov, **updates)
    return {"status": "ok", "bundle": wb}


WITNESS_GENERATORS: dict[str, Callable[[FeatureBundle, Mapping[str, Any]], dict[str, Any]]] = {
    "constant": _witness_constant,
    "mean": _witness_mean,
    "class_prior": _witness_class_prior,
    "common_mode": _witness_common_mode,
    "rank1": _witness_rank1,
    "source_shuffle": _witness_source_shuffle,
    "source_constant": _witness_source_constant,
    "single_key": _witness_single_key,
}


def generate_witness(name: str, bundle: FeatureBundle, params: Mapping[str, Any] | None = None) -> dict[str, Any]:
    if name not in WITNESS_GENERATORS:
        raise ValueError(f"未登记 witness {name!r}；可选 {sorted(WITNESS_GENERATORS)}")
    return WITNESS_GENERATORS[name](bundle, params or {})


# ---------------------------------------------------------------------------
# 前提台账检查 A
# ---------------------------------------------------------------------------


def _resolve_path(ctx: CheckContext, path: str) -> tuple[str, Any]:
    if not isinstance(path, str) or not path:
        return "missing", f"非法路径 {path!r}"
    if path.startswith("cfg."):
        obj, key = ctx.cfg, path[4:]
    elif path.startswith("meta."):
        obj, key = ctx.bundle.meta, path[5:]
    elif path.startswith("blob."):
        obj, key = ctx.blob, path[5:]
    elif path.startswith("tokenizer."):
        obj, key = ctx.tokenizer, path[10:]
    else:
        obj, key = ctx.cfg, path
    if obj is None:
        return "unavailable", None
    if isinstance(obj, Mapping):
        if key in obj:
            return "ok", obj[key]
        return "missing", None
    if hasattr(obj, key):
        return "ok", getattr(obj, key)
    return "missing", None


def _check_grad_path(ctx: CheckContext, params: Mapping[str, Any]) -> dict[str, Any]:
    if ctx.model is None:
        return {"status": "unknown", "reason": "no model loaded"}
    module_name = str(params.get("module", ""))
    try:
        module = ctx.model.get_submodule(module_name)
    except AttributeError:
        return {"status": "fail", "reason": f"module_not_found:{module_name}"}
    contains = str(params.get("param_contains", "") or "")
    named = [(n, p) for n, p in module.named_parameters() if (not contains or contains in n)]
    if not named:
        return {"status": "fail", "reason": "module_has_no_parameters", "details": {"module": module_name}}
    expect_grad = bool(params.get("expect_grad", True))
    requires = [n for n, p in named if p.requires_grad]
    details: dict[str, Any] = {
        "module": module_name,
        "n_parameters": len(named),
        "n_requires_grad": len(requires),
        "expect_grad": expect_grad,
    }
    if expect_grad and not requires:
        return {"status": "fail", "reason": "all_params_frozen", "details": details}
    if not expect_grad and not requires:
        return {"status": "pass", "details": details}
    if ctx.images is None or ctx.text_ids is None:
        return {"status": "unknown", "reason": "no_batch_for_grad_probe", "details": details}
    was_training = ctx.model.training
    ctx.model.eval()
    ctx.model.zero_grad(set_to_none=True)
    dtype = _model_param_dtype(ctx.model)
    try:
        images = ctx.images.to(device=ctx.device, dtype=dtype)
        ids = ctx.text_ids.to(device=ctx.device, dtype=torch.long)
        out = ctx.model(images, ids, pad_id=int(ctx.pad_id), mask_id=int(ctx.mask_id), step=1, total_steps=10, diagnostics=False)
        total = out[0] if isinstance(out, tuple) else out
        if not torch.isfinite(total).all():
            return {"status": "fail", "reason": "non_finite_loss", "details": details}
        total.backward()
        grad_rows = []
        total_norm = 0.0
        finite_all = True
        for name, param in named:
            grad = param.grad
            if grad is None:
                continue
            norm = float(grad.detach().float().norm())
            finite = bool(torch.isfinite(grad).all())
            finite_all = finite_all and finite
            total_norm += norm * norm
            grad_rows.append({"name": name, "grad_norm": norm, "finite": finite})
        grad_rows.sort(key=lambda row: -float(row["grad_norm"]))
        nonzero = sum(1 for row in grad_rows if float(row["grad_norm"]) > 0.0)
        details.update({
            "grad_norm": math.sqrt(total_norm),
            "n_grad_tensors": len(grad_rows),
            "n_grad_nonzero": nonzero,
            "finite": finite_all,
            "top_grad_params": grad_rows[:5],
        })
        if not finite_all:
            return {"status": "fail", "reason": "non_finite_grad", "details": details}
        if expect_grad and nonzero == 0:
            return {"status": "fail", "reason": "zero_grad_path", "details": details}
        return {"status": "pass", "details": details}
    except Exception as exc:
        return {"status": "unknown", "reason": f"forward_backward_error:{type(exc).__name__}:{exc}", "details": details}
    finally:
        ctx.model.zero_grad(set_to_none=True)
        ctx.model.train(mode=was_training)


def _check_state_compat(ctx: CheckContext, params: Mapping[str, Any]) -> dict[str, Any]:
    if ctx.blob is None:
        return {"status": "skipped", "reason": "no_external_checkpoint"}
    if ctx.model is None:
        return {"status": "unknown", "reason": "no_model_loaded"}
    ckpt_state = ctx.blob.get("model") or ctx.blob.get("state_dict")
    if not isinstance(ckpt_state, Mapping) or not ckpt_state:
        return {"status": "fail", "reason": "checkpoint_missing_model_state"}
    model_state = ctx.model.state_dict_for_save() if hasattr(ctx.model, "state_dict_for_save") else ctx.model.state_dict()
    try:
        from model.jepa import normalize_state_dict_key
    except Exception:
        def normalize_state_dict_key(key: str) -> str:
            if key.startswith("module."):
                key = key[len("module."):]
            return key.replace("._orig_mod.", ".").replace("_orig_mod.", "")
    ckpt_keys = {normalize_state_dict_key(str(k)) for k in ckpt_state.keys()}
    model_keys = {normalize_state_dict_key(str(k)) for k in model_state.keys()}
    ignore = tuple(str(item) for item in (params.get("ignore_prefixes") or []) if str(item))
    def keep(key: str) -> bool:
        return not any(key.startswith(prefix) for prefix in ignore)
    not_loaded = sorted(k for k in ckpt_keys - model_keys if keep(k))
    not_in_ckpt = sorted(k for k in model_keys - ckpt_keys if keep(k))
    shape_mismatches: list[dict[str, Any]] = []
    ckpt_norm = {normalize_state_dict_key(str(k)): v for k, v in ckpt_state.items()}
    model_norm = {normalize_state_dict_key(str(k)): v for k, v in model_state.items()}
    for key in sorted(ckpt_keys & model_keys):
        a = ckpt_norm.get(key)
        b = model_norm.get(key)
        if hasattr(a, "shape") and hasattr(b, "shape") and tuple(a.shape) != tuple(b.shape):
            shape_mismatches.append({"key": key, "ckpt": list(a.shape), "model": list(b.shape)})
    max_not_loaded = int(params.get("max_not_loaded", 0))
    max_not_in_ckpt = int(params.get("max_not_in_ckpt", 0))
    details = {
        "ignore_prefixes": list(ignore),
        "n_ckpt_keys": len(ckpt_keys),
        "n_model_keys": len(model_keys),
        "n_not_loaded": len(not_loaded),
        "n_not_in_ckpt": len(not_in_ckpt),
        "n_shape_mismatches": len(shape_mismatches),
        "not_loaded_sample": not_loaded[:20],
        "not_in_ckpt_sample": not_in_ckpt[:20],
        "shape_mismatch_sample": shape_mismatches[:20],
    }
    if len(not_loaded) > max_not_loaded or len(not_in_ckpt) > max_not_in_ckpt or shape_mismatches:
        return {"status": "fail", "reason": "state_dict_key_or_shape_mismatch", "details": details}
    return {"status": "pass", "details": details}


def _norm_compare(value: Any) -> str:
    return json.dumps(_jsonable(value), ensure_ascii=False, sort_keys=True, separators=(",", ":"))


def _check_tap_mask_consistency(ctx: CheckContext, params: Mapping[str, Any]) -> dict[str, Any]:
    required = params.get("required") or {}
    pairs = params.get("pairs") or []
    mismatches: list[dict[str, Any]] = []
    unresolved: list[dict[str, Any]] = []
    checked = 0
    for path, expected in required.items():
        status, value = _resolve_path(ctx, str(path))
        if status == "ok":
            checked += 1
            if _norm_compare(value) != _norm_compare(expected):
                mismatches.append({"kind": "required", "path": str(path), "expected": _jsonable(expected), "actual": _jsonable(value)})
        else:
            unresolved.append({"kind": "required", "path": str(path), "status": status})
    if not isinstance(pairs, list):
        return {"status": "fail", "reason": "pairs 必须是列表"}
    for i, pair in enumerate(pairs):
        if isinstance(pair, Mapping):
            left, right = pair.get("left"), pair.get("right")
        elif isinstance(pair, (list, tuple)) and len(pair) == 2:
            left, right = pair
        else:
            return {"status": "fail", "reason": f"pairs[{i}] 必须是 [left,right] 或 {{left,right}}"}
        status_l, value_l = _resolve_path(ctx, str(left))
        status_r, value_r = _resolve_path(ctx, str(right))
        if status_l == "ok" and status_r == "ok":
            checked += 1
            if _norm_compare(value_l) != _norm_compare(value_r):
                mismatches.append({"kind": "pair", "left": str(left), "right": str(right), "left_value": _jsonable(value_l), "right_value": _jsonable(value_r)})
        else:
            unresolved.append({"kind": "pair", "left": str(left), "right": str(right), "left_status": status_l, "right_status": status_r})
    details = {"checked": checked, "mismatches": mismatches, "unresolved": unresolved}
    if mismatches:
        return {"status": "fail", "reason": "config_or_meta_mismatch", "details": details}
    if unresolved and checked == 0:
        return {"status": "unknown", "reason": "paths_unresolved", "details": details}
    if unresolved:
        return {"status": "unknown", "reason": "partial_paths_unresolved", "details": details}
    return {"status": "pass", "details": details}


def _check_manual(ctx: CheckContext, params: Mapping[str, Any]) -> dict[str, Any]:
    evidence = str(params.get("evidence", "")).strip()
    if not evidence:
        return {"status": "unknown", "reason": "manual check requires evidence"}
    return {"status": "manual", "details": {"evidence": evidence}}


ASSUMPTION_CHECKS: dict[str, Callable[[CheckContext, Mapping[str, Any]], dict[str, Any]]] = {
    "grad_path": _check_grad_path,
    "state_compat": _check_state_compat,
    "tap_mask_consistency": _check_tap_mask_consistency,
    "manual": _check_manual,
}


def register_metric(name: str, fn: Callable[[FeatureBundle, Mapping[str, Any]], dict[str, Any]], default_direction: str) -> Callable:
    """注册自定义指标（如 ridge/CCA 读出、decoder CE 代理），供 spec.metric 引用。

    fn(bundle, params) 返回 ``{"value": float|None, "details": {...}}``；不得覆盖内建指标。
    """
    key = str(name).strip()
    if not key or key in METRIC_FUNCTIONS:
        raise ValueError(f"metric 名称非法或已存在：{name!r}")
    if default_direction not in DIRECTIONS and default_direction != DESCRIPTIVE_DIRECTION:
        raise ValueError(f"default_direction 必须是 {DIRECTIONS} 或 {DESCRIPTIVE_DIRECTION!r} 之一")
    if not callable(fn):
        raise TypeError("metric fn 必须可调用")
    METRIC_FUNCTIONS[key] = fn
    METRIC_DEFAULT_DIRECTION[key] = default_direction
    return fn


def register_witness(name: str, fn: Callable[[FeatureBundle, Mapping[str, Any]], dict[str, Any]]) -> Callable:
    """注册自定义 witness 生成器；fn(bundle, params) 返回 ``{"status": "ok", "bundle": ...}``。"""
    key = str(name).strip()
    if not key or key in WITNESS_GENERATORS:
        raise ValueError(f"witness 名称非法或已存在：{name!r}")
    if not callable(fn):
        raise TypeError("witness fn 必须可调用")
    WITNESS_GENERATORS[key] = fn
    return fn


def register_assumption_check(name: str, fn: Callable[[CheckContext, Mapping[str, Any]], dict[str, Any]]) -> Callable:
    """注册自定义前提检查；fn(ctx, params) 返回 ``{"status": pass|fail|unknown|skipped|manual, ...}``。"""
    key = str(name).strip()
    if not key or key in ASSUMPTION_CHECKS:
        raise ValueError(f"assumption check 名称非法或已存在：{name!r}")
    if not callable(fn):
        raise TypeError("assumption check fn 必须可调用")
    ASSUMPTION_CHECKS[key] = fn
    return fn


def run_assumption_checks(ctx: CheckContext) -> list[dict[str, Any]]:
    results: list[dict[str, Any]] = []
    for entry in ctx.spec["assumptions"]:
        check = dict(entry["check"])
        ctype = str(check.pop("type"))
        on_fail = str(entry.get("on_fail", "block"))
        try:
            outcome = ASSUMPTION_CHECKS[ctype](ctx, check)
        except Exception as exc:
            outcome = {"status": "unknown", "reason": f"{type(exc).__name__}: {exc}"}
        status = str(outcome.get("status", "unknown"))
        if status not in ("pass", "fail", "unknown", "skipped", "manual"):
            status = "unknown"
        results.append({
            "id": str(entry["id"]),
            "stmt": str(entry["stmt"]),
            "check_type": ctype,
            "on_fail": on_fail,
            "status": status,
            "pass": status in ("pass", "manual"),
            "reason": outcome.get("reason"),
            "details": _jsonable(outcome.get("details") or {}),
        })
    return results


# ---------------------------------------------------------------------------
# 总检查流程
# ---------------------------------------------------------------------------


def _prepare_context(
    spec: Mapping[str, Any],
    *,
    features: str | None,
    ckpt: str | None,
    preset: str | None,
    eval_pt: str | None,
    samples: int,
    seed: int,
    device: str,
) -> tuple[CheckContext, dict[str, Any]]:
    torch_device = torch.device(str(device))
    if ckpt and preset:
        raise ValueError("--ckpt 与 --preset 互斥：模型上下文只能选一个")
    model = None
    cfg = None
    tokenizer = None
    blob = None
    images = None
    text_ids = None
    data_provenance: dict[str, Any] = {}
    if ckpt:
        blob = load_blob(ckpt)
        cfg, tokenizer, model = build_model(blob, torch_device, eval_mode=True)
        model.eval()
        data_provenance["ckpt"] = str(ckpt)
        data_provenance["step"] = blob.get("step") or blob.get("global_step")
    elif preset:
        cfg, model = build_preset_model(preset, vocab_size=32, device=torch_device, seed=seed)
        data_provenance["preset"] = str(preset)
    if model is not None and (eval_pt or preset):
        if eval_pt:
            images_all, text_ids_all, _captions, meta = load_fixed_eval(eval_pt)
            n = min(int(samples), int(images_all.size(0)))
            if n < 2:
                raise ValueError(f"eval_pt 至少需要 2 个样本，得到 {n}")
            images = images_all[:n].detach().cpu().float()
            if float(images.max()) > 1.5:
                images = images / 255.0
            text_ids = text_ids_all[:n].detach().cpu().long()
            data_provenance["data"] = {"source": "eval_pt", "path": str(eval_pt), "samples": n, "meta": _jsonable(meta)}
        else:
            n = max(2, int(samples))
            size = int(cfg.image_size)
            text_len = int(cfg.text_len)
            gen = torch.Generator(device="cpu").manual_seed(int(seed))
            images = torch.rand(n, 3, size, size, generator=gen)
            text_ids = torch.randint(1, 32, (n, text_len), generator=gen)
            data_provenance["data"] = {"source": "synthetic_preset", "samples": n, "seed": int(seed)}
    if features:
        bundle, prov = load_feature_bundle(features, spec.get("data"))
        data_provenance["features"] = prov
    elif model is not None and images is not None and text_ids is not None:
        pad_id = int(getattr(tokenizer, "pad_id", 0) or 0)
        bundle, enc_prov = extract_model_bundle(model, cfg, tokenizer, images, text_ids, torch_device, pad_id=pad_id)
        data_provenance["extracted"] = enc_prov
    else:
        raise ValueError("需要 --features，或 --ckpt/--preset 提供模型上下文；ckpt 需配合 --eval-pt 或同时给 --features")
    pad_id = int(getattr(tokenizer, "pad_id", 0) or 0)
    mask_id = int(getattr(tokenizer, "mask_id", 4) or 4)
    if ckpt is None and preset is None:
        data_provenance["model_context"] = False
    return CheckContext(
        spec=dict(spec),
        bundle=bundle,
        model=model,
        cfg=cfg,
        tokenizer=tokenizer,
        blob=blob,
        device=torch_device,
        images=images,
        text_ids=text_ids,
        pad_id=pad_id,
        mask_id=mask_id,
        seed=int(seed),
    ), data_provenance


def _normalized_witnesses(spec: Mapping[str, Any]) -> list[dict[str, Any]]:
    witnesses = spec["witnesses"]
    global_params = witnesses.get("params") or {}
    out = []
    for item in witnesses["families"]:
        name = str(item)
        params = dict(global_params.get(name) or {})
        out.append({"name": name, "params": params})
    return out


def _finding(level: str, code: str, message: str, **extra: Any) -> dict[str, Any]:
    out = {"level": level, "code": code, "message": message}
    out.update({k: _jsonable(v) for k, v in extra.items()})
    return out


def run_check(
    spec: Mapping[str, Any],
    *,
    features: str | None = None,
    ckpt: str | None = None,
    preset: str | None = None,
    eval_pt: str | None = None,
    samples: int = 32,
    seed: int = 0,
    device: str = "cpu",
    spec_path: str | None = None,
) -> dict[str, Any]:
    validate_spec(spec)
    ctx, data_provenance = _prepare_context(
        spec, features=features, ckpt=ckpt, preset=preset, eval_pt=eval_pt,
        samples=samples, seed=seed, device=device,
    )
    bundle = ctx.bundle
    findings: list[dict[str, Any]] = []
    info_notes: list[dict[str, Any]] = []

    # Baseline: T / L / M 正对照
    target_spec = spec["target"]
    target_name = str(target_spec["name"])
    target_metric = str(target_spec["metric"])
    target_direction = str(target_spec["direction"])
    target_threshold = float(target_spec["threshold"])
    target_params = target_spec.get("params") or {}
    try:
        baseline_target_res = evaluate_metric(target_metric, bundle, target_params)
        baseline_target_value = baseline_target_res["value"]
        baseline_target_pass = _passes(baseline_target_value, target_direction, target_threshold)
        target_error = None
    except Exception as exc:
        baseline_target_res = {"metric": target_metric, "value": None, "details": {}}
        baseline_target_value = None
        baseline_target_pass = False
        target_error = f"{type(exc).__name__}: {exc}"
    baseline_target = {
        "name": target_name,
        "metric": target_metric,
        "direction": target_direction,
        "threshold": target_threshold,
        "params": _jsonable(target_params),
        "value": baseline_target_value,
        "pass": baseline_target_pass,
        "details": baseline_target_res.get("details") or {},
        "error": target_error,
    }
    if target_error:
        findings.append(_finding("probe", "target_metric_error", f"目标指标计算失败：{target_error}", target=target_name))
    elif not baseline_target_pass:
        findings.append(_finding("probe", "target_baseline_fail", f"干净特征未通过目标阈值：{target_name}={baseline_target_value}（阈值 {target_direction} {target_threshold}）"))

    loss_spec = dict(spec.get("loss") or DEFAULT_LOSS)
    loss_skipped = str(loss_spec.get("kind", "metric")) in ("none", "skip")
    try:
        baseline_loss = evaluate_loss(loss_spec, bundle)
    except Exception as exc:
        baseline_loss = {"value": None, "kind": str(loss_spec.get("kind", "metric")), "terms": {}, "reason": f"{type(exc).__name__}: {exc}"}
    baseline_loss_value = baseline_loss.get("value")
    if baseline_loss_value is None and not loss_skipped:
        findings.append(_finding("probe", "loss_unavailable", "干净特征上无法计算 spec.loss，无法判断 θ_bad 是否被 L 区分", loss=loss_spec))

    gate_specs = list(spec["gate"]["metrics"])
    gate_metrics: list[dict[str, Any]] = []
    gate_positive_unmet: list[str] = []
    for idx, entry in enumerate(gate_specs):
        gname = str(entry.get("name") or f"gate_{idx}_{entry['metric']}")
        metric_name = str(entry["metric"])
        direction = str(entry["direction"])
        threshold = float(entry["threshold"])
        params = entry.get("params") or {}
        try:
            res = evaluate_metric(metric_name, bundle, params)
            value = res["value"]
            error = None
        except Exception as exc:
            value = None
            error = f"{type(exc).__name__}: {exc}"
        passed = _passes(value, direction, threshold)
        gate_metrics.append({
            "name": gname,
            "metric": metric_name,
            "direction": direction,
            "threshold": threshold,
            "params": _jsonable(params),
            "baseline_value": value,
            "baseline_pass": passed,
            "error": error,
        })
        if error:
            findings.append(_finding("probe", "gate_metric_error", f"门禁指标 {gname} 计算失败：{error}", metric=metric_name))
        elif not passed:
            gate_positive_unmet.append(gname)
    if gate_positive_unmet:
        findings.append(_finding("probe", "gate_positive_control_unmet", f"干净特征未通过门禁正对照：{gate_positive_unmet}", metrics=gate_positive_unmet))

    assumptions = run_assumption_checks(ctx)
    strict_unverified = bool(spec.get("strict_unverified", False))
    manual_assumptions: list[dict[str, Any]] = []
    for item in assumptions:
        if item["status"] == "manual":
            manual_assumptions.append({"id": item["id"], "stmt": item["stmt"], "evidence": (item.get("details") or {}).get("evidence")})
            continue
        if item["status"] in ("pass", "skipped"):
            continue
        if item["on_fail"] == "ignore":
            continue
        if item["status"] == "fail":
            level = "block" if item["on_fail"] == "block" else "probe"
            code = "assumption_failed"
        else:
            # unknown 不等于失败：默认只作建议信息，避免 feature-only/缺运行环境时误杀路线
            level = "probe" if strict_unverified else "info"
            code = "assumption_unverified"
        note = _finding(
            level, code,
            f"前提 {item['id']} [{item['check_type']}] {item['status']}：{item.get('reason') or item['stmt']}",
            assumption_id=item["id"], check_type=item["check_type"], details=item.get("details") or {},
        )
        if level == "info":
            info_notes.append(note)
        else:
            findings.append(note)

    witnesses: list[dict[str, Any]] = []
    negative_controls: list[dict[str, Any]] = []
    blind_spots: list[dict[str, Any]] = []
    strict_coverage = bool(spec["witnesses"].get("strict_coverage", False))
    loss_tol = float(spec.get("loss_tolerance", DEFAULT_LOSS_TOLERANCE))
    witness_entries = _normalized_witnesses(spec)
    for entry in witness_entries:
        wname = entry["name"]
        wparams = entry["params"]
        try:
            generated = generate_witness(wname, bundle, wparams)
        except Exception as exc:
            generated = {"status": "skipped", "reason": f"generator_error:{type(exc).__name__}:{exc}"}
        if generated.get("status") != "ok":
            reason = str(generated.get("reason", "unknown"))
            witnesses.append({
                "name": wname,
                "params": _jsonable(wparams),
                "status": "skipped",
                "reason": reason,
                "satisfies_A": None,
                "space_compatible": None,
            })
            note = _finding(
                "probe" if strict_coverage else "info",
                "witness_skipped",
                f"witness {wname} 跳过：{reason}",
                witness=wname,
            )
            if strict_coverage:
                findings.append(note)
            else:
                info_notes.append(note)
            continue
        wb = generated["bundle"]
        space_compatible = (
            wb.image.ndim == 2 and wb.text.ndim == 2
            and tuple(wb.image.shape) == tuple(bundle.image.shape)
            and tuple(wb.text.shape) == tuple(bundle.text.shape)
            and bool(torch.isfinite(wb.image).all()) and bool(torch.isfinite(wb.text).all())
        )
        if not space_compatible:
            findings.append(_finding("probe", "witness_space_incompatible", f"witness {wname} 改变了特征形状/产生非有限值", witness=wname))
        try:
            loss_res = evaluate_loss(loss_spec, wb)
            witness_loss_value = loss_res.get("value")
            loss_error = None
        except Exception as exc:
            loss_res = {}
            witness_loss_value = None
            loss_error = f"{type(exc).__name__}: {exc}"
        try:
            target_res = evaluate_metric(target_metric, wb, target_params)
            witness_target_value = target_res["value"]
            target_error_w = None
        except Exception as exc:
            target_res = {}
            witness_target_value = None
            target_error_w = f"{type(exc).__name__}: {exc}"
        target_pass = _passes(witness_target_value, target_direction, target_threshold)
        violates_target = (not target_pass) and (witness_target_value is not None)
        loss_delta = None
        if witness_loss_value is not None and baseline_loss_value is not None:
            loss_delta = float(witness_loss_value) - float(baseline_loss_value)
        loss_separated = None if loss_delta is None else bool(loss_delta > loss_tol)
        shortcut_found = bool(violates_target and loss_delta is not None and loss_delta <= loss_tol)
        metric_results: dict[str, Any] = {}
        for gate in gate_metrics:
            try:
                res = evaluate_metric(gate["metric"], wb, gate["params"])
                value = res["value"]
                error = None
            except Exception as exc:
                value = None
                error = f"{type(exc).__name__}: {exc}"
            passed = _passes(value, gate["direction"], float(gate["threshold"]))
            metric_results[gate["name"]] = {
                "value": value,
                "pass": passed,
                "rejected": not passed,
                "error": error,
            }
        gate_rejected = any(not item["pass"] for item in metric_results.values())
        if violates_target:
            if shortcut_found:
                findings.append(_finding(
                    "probe", "shortcut_found",
                    f"witness {wname} 使目标失败且 L 不更高：ΔL={loss_delta:.6g} ≤ {loss_tol:g}",
                    witness=wname, loss_delta=loss_delta, witness_value=witness_target_value, baseline_value=baseline_target_value,
                ))
            elif loss_delta is None and not loss_skipped:
                findings.append(_finding("probe", "loss_unavailable_for_witness", f"witness {wname} 无法计算 L 差值，无法判断损失是否区分捷径", witness=wname))
            if not gate_rejected:
                blind = {
                    "witness": wname,
                    "metrics_passed": [name for name, item in metric_results.items() if item["pass"]],
                    "metrics_failed": [name for name, item in metric_results.items() if not item["pass"]],
                }
                blind_spots.append(blind)
                findings.append(_finding("probe", "gate_blind_spot", f"witness {wname} 未触发目标但仍通过整组门禁 M", **blind))
        elif witness_target_value is not None and target_pass:
            findings.append(_finding(
                "probe", "target_metric_insensitive",
                f"witness {wname} 预期破坏目标，但目标指标仍通过：{witness_target_value}",
                witness=wname, witness_value=witness_target_value,
            ))
        witnesses.append({
            "name": wname,
            "params": _jsonable(wparams),
            "status": "evaluated",
            "satisfies_A": True if space_compatible else False,
            "satisfies_A_scope": "同一特征形状/空间；结构前提由 A 台账单独检查",
            "space_compatible": space_compatible,
            "target_value": witness_target_value,
            "target_pass": target_pass if witness_target_value is not None else None,
            "violates_target": violates_target,
            "loss_value": witness_loss_value,
            "loss_delta": loss_delta,
            "loss_separated": loss_separated,
            "loss_skipped": loss_skipped,
            "shortcut_found": shortcut_found,
            "loss_error": loss_error,
            "target_error": target_error_w,
            "gate_rejected": gate_rejected,
            "gate_metrics": metric_results,
        })
        negative_controls.append({
            "witness": wname,
            "target_pass": target_pass if witness_target_value is not None else None,
            "gate_rejected": gate_rejected,
            "metrics": metric_results,
        })

    blocking = [item for item in findings if item["level"] == "block"]
    probe = [item for item in findings if item["level"] == "probe"]
    verdict = "BLOCK" if blocking else ("PROBE" if probe else "PASS")
    next_probes: list[str] = []
    for item in blocking + probe:
        code = item["code"]
        if code == "assumption_failed":
            next_probes.append(f"修复前提 {item.get('assumption_id')}（{item.get('check_type')}）：{item['message']}")
        elif code == "assumption_unverified":
            next_probes.append(f"补前提 {item.get('assumption_id')} 的可执行证据或运行环境（{item.get('check_type')}）：{item['message']}")
        elif code == "shortcut_found":
            next_probes.append(f"为 witness {item.get('witness')} 补约束 C 或把实验改为逃离捷径的动力学诊断：ΔL={item.get('loss_delta')}")
        elif code == "gate_blind_spot":
            next_probes.append(f"修门禁 M：witness {item.get('witness')} 通过了 {item.get('metrics_passed')}，先补负见证指标/口径")
        elif code == "gate_positive_control_unmet":
            next_probes.append(f"检查门禁正对照（干净特征未过）：{item.get('metrics')}")
        elif code == "target_baseline_fail":
            next_probes.append("核实目标阈值/指标口径与特征 tap；干净特征尚未过 T")
        elif code == "target_metric_insensitive":
            next_probes.append(f"检查目标指标是否对 witness {item.get('witness')} 不敏感，或该 witness 实际不违反 T")
        elif code == "witness_skipped":
            next_probes.append(f"witness {item.get('witness')} 被跳过：{item['message']}；补 token/label 口径或从预注册移除")
        elif code == "loss_unavailable":
            next_probes.append("补齐 spec.loss 对应指标/参数，使 L 在干净与 witness 上可计算")
        elif code == "loss_unavailable_for_witness":
            next_probes.append(f"补齐 witness {item.get('witness')} 的 L 计算，确认是否被损失惩罚")
        elif code == "gate_metric_error" or code == "target_metric_error":
            next_probes.append(f"修复指标计算错误：{item['message']}")
    # 去重保序
    seen: set[str] = set()
    deduped = []
    for text in next_probes:
        if text not in seen:
            seen.add(text)
            deduped.append(text)
    coverage = {
        "witness_families_requested": [entry["name"] for entry in witness_entries],
        "witnesses_evaluated": [w["name"] for w in witnesses if w["status"] == "evaluated"],
        "witnesses_skipped": [{"name": w["name"], "reason": w["reason"]} for w in witnesses if w["status"] == "skipped"],
        "assumption_status": {a["id"]: a["status"] for a in assumptions},
        "gate_metrics": len(gate_metrics),
        "loss_skipped": loss_skipped,
        "strict_unverified": strict_unverified,
        "strict_coverage": strict_coverage,
    }
    all_codes = {item.get("code") for item in blocking + probe + info_notes}
    diagnosis_hints: list[str] = []
    if all_codes & {"target_baseline_fail", "gate_positive_control_unmet", "target_metric_error", "gate_metric_error"}:
        diagnosis_hints.append("核对 target/gate 指标是否与实验真实主读出同口径：若实验用 ridge/CCA z→u、frame AP 或 decoder CE，内建直读余弦/几何量未过阈值可能只是口径不匹配；用 register_metric 注入一致指标，或只做前提/几何检查。")
        diagnosis_hints.append("阈值应先用干净基线/参考 ckpt 标定；baseline 未过先核查 tap、mask、frame、特征空间与 eval 行协议。")
    if "shortcut_found" in all_codes:
        diagnosis_hints.append("shortcut_found 依赖 spec.loss：确认 L 对应真实训练目标或忠实代理；若只是代理或特征近 chance，改 loss.kind='none' 跳过 L 区分，或补齐 weighted_sum/自定义 metric。")
    if "target_metric_insensitive" in all_codes:
        diagnosis_hints.append("目标指标对 witness 不敏感：纯几何量看不到源置换；改用 source_pairing_delta 或与实验主门一致的自定义指标。")
    if "assumption_unverified" in all_codes:
        diagnosis_hints.append("前提检查 unknown 不等于失败：补 --ckpt/--eval-pt 模型上下文或标 manual；默认只写 info，strict_unverified=true 才升级为 PROBE。")
    if "witness_skipped" in all_codes:
        diagnosis_hints.append("被跳过的 witness 缺 token/label 数据：从 spec 移除不适用族或提供对应特征；需要严格覆盖时设 witnesses.strict_coverage=true。")
    if loss_skipped:
        diagnosis_hints.append("loss.kind=none 已跳过 L 区分检查：报告只覆盖 T/M 与前提，不判断损失是否能区分捷径。")
    report = {
        "schema": REPORT_SCHEMA,
        "advisory": True,
        "enforcement": "advisory_not_mandatory",
        "spec": {
            "experiment": str(spec["experiment"]),
            "schema": spec.get("schema"),
            "path": str(spec_path) if spec_path else None,
        },
        "provenance": data_provenance,
        "verdict": verdict,
        "reflection_required": verdict != "PASS",
        "target": baseline_target,
        "loss": {
            "spec": _jsonable(loss_spec),
            "baseline_value": baseline_loss_value,
            "baseline": baseline_loss,
            "skipped": loss_skipped,
        },
        "assumptions": assumptions,
        "witnesses": witnesses,
        "gate": {
            "metrics": gate_metrics,
            "negative_controls": negative_controls,
            "blind_spots": blind_spots,
        },
        "findings": {
            "blocking": blocking,
            "probe": probe,
            "manual": manual_assumptions,
            "info": info_notes,
        },
        "coverage": coverage,
        "diagnosis_hints": diagnosis_hints,
        "next_probes": deduped,
        "reflection_prompts": list(REFLECTION_PROMPTS) if verdict != "PASS" else [],
        "limitations": [
            "PASS 仅表示 spec 登记的有限 witness 族被当前 M 拒绝，不证明不存在其他捷径。",
            "feature-space witness 保持输入特征形状/空间，不改变模型参数；结构前提必须由 A 台账单独核对。",
            "内建指标只测输入特征行上的直接余弦/配对/几何量；不等价于实验的 ridge/CCA 读出、frame AP、decoder CE 或真实训练损失，口径不一致时容易过强。",
            "PR/rank99/top1_energy/excitation_score 默认方向为 descriptive：它们只是谱形状读数，不能单独判塌缩健康或信息保留；联合判读需 trace/能量 + held-out 线性 R² 与显式阈值。",
            "loss 为 spec 选定的特征层目标；若真实训练损失含其他项，需在 loss.weighted_sum 中显式映射；无忠实代理时用 loss.kind=none 跳过。",
            "阈值需按干净基线/参考 ckpt 标定；feature-only 或缺运行环境时前提检查 unknown 默认只是 info，strict_unverified/strict_coverage 才会升级为 PROBE。",
            "CPU 冒烟/有限样本预检不替代预注册 GPU 实验、数学推导或 Lean 证明。",
        ],
    }
    return report


def summarize_report(report: Mapping[str, Any]) -> dict[str, Any]:
    """CLI/调用方共用的轻量摘要（不重算证据，任何报告 schema 兼容对象均可复用）。"""
    findings = report.get("findings") or {}
    return {
        "advisory": bool(report.get("advisory", True)),
        "verdict": report.get("verdict"),
        "reflection_required": report.get("reflection_required"),
        "blocking": len(findings.get("blocking") or []),
        "probe_findings": [item.get("code") for item in (findings.get("probe") or [])],
        "info_findings": [item.get("code") for item in (findings.get("info") or [])],
        "n_witnesses": len(report.get("witnesses") or []),
        "blind_spots": len((report.get("gate") or {}).get("blind_spots") or []),
        "diagnosis_hints": list(report.get("diagnosis_hints") or []),
        "next_probes": list(report.get("next_probes") or [])[:8],
    }


def self_test(seed: int = 0) -> dict[str, Any]:
    """合成数据自检：验证 PASS / PROBE / BLOCK 三态与三族 witness。"""
    gen = torch.Generator().manual_seed(int(seed))
    n, d, r = 48, 16, 4
    shared = torch.randn(n, r, generator=gen)
    proj = torch.randn(d, r, generator=gen)
    offset_i = 1.0 * torch.randn(d, generator=gen)
    offset_t = 1.0 * torch.randn(d, generator=gen)
    image = shared @ proj.t() + 0.05 * torch.randn(n, d, generator=gen) + offset_i
    text = shared @ proj.t() + 0.05 * torch.randn(n, d, generator=gen) + offset_t
    labels = torch.arange(n) % 4
    bundle = FeatureBundle(image=image.float(), text=text.float(), labels=labels)
    base_spec = {
        "schema": SPEC_SCHEMA,
        "experiment": "self_test",
        "target": {"name": "pairing", "metric": "paired_margin", "direction": "higher_is_better", "threshold": 0.3},
        "loss": {"kind": "metric", "metric": "paired_ce", "params": {"temperature": 0.1}},
        "gate": {
            "metrics": [
                {"name": "paired_margin_gate", "metric": "paired_margin", "direction": "higher_is_better", "threshold": 0.3},
                {"name": "common_mode_gate", "metric": "centered_rms_over_mean_norm", "direction": "higher_is_better", "threshold": 0.02},
            ]
        },
        "assumptions": [
            {"id": "A1", "stmt": "self-test manual premise", "check": {"type": "manual", "evidence": "self_test"}},
        ],
        "witnesses": {"families": ["constant", "mean", "common_mode", "rank1", "source_shuffle", "class_prior"]},
    }
    # 直接复用 run_check 的纯 features 路径需要真实文件；这里通过临时文件验证完整入口。
    import tempfile
    with tempfile.TemporaryDirectory() as tmp:
        feat = Path(tmp) / "features.pt"
        torch.save({"image": bundle.image, "text": bundle.text, "labels": labels, "meta": {"stub": "x"}}, feat)
        spec_pass = dict(base_spec)
        report_pass = run_check(spec_pass, features=str(feat), samples=n, seed=seed)
        # 门禁故意放过 common_mode 的 geometry 指标 -> 应判 PROBE
        spec_probe = copy.deepcopy(base_spec)
        spec_probe["gate"]["metrics"] = [
            {"name": "loose_gate", "metric": "mean_energy_fraction", "direction": "lower_is_better", "threshold": 1.5}
        ]
        report_probe = run_check(spec_probe, features=str(feat), samples=n, seed=seed)
        # 前提必然不成立 -> 应判 BLOCK（挂在特征 bundle 的 meta 上）
        spec_block = copy.deepcopy(base_spec)
        spec_block["assumptions"] = [
            {"id": "A_bad", "stmt": "required mismatch", "on_fail": "block",
             "check": {"type": "tap_mask_consistency", "required": {"meta.stub": "y"}}}
        ]
        report_block = run_check(spec_block, features=str(feat), samples=n, seed=seed)
    ok = (
        report_pass["verdict"] == "PASS"
        and report_probe["verdict"] == "PROBE"
        and report_block["verdict"] == "BLOCK"
    )
    return {
        "ok": bool(ok),
        "verdicts": {"pass_case": report_pass["verdict"], "probe_case": report_probe["verdict"], "block_case": report_block["verdict"]},
        "witness_count": len(report_pass["witnesses"]),
    }
