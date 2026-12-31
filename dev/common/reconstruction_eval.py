"""Read-only decoder reconstruction protocol evaluator (A/B/C).

Implements the frozen protocol draft ``.trae/decoder-reconstruction-eval-protocol-draft.md``
for evaluation only: no model/training/default edits, no optimizer, no checkpoint writes.

A. single-modal self-reconstruction (only that modality's Z; target observed sample)
B. controlled multimodal reconstruction (masked query + source; span ground truth)
C. counterfactual source-change agreement (own/donor/shuffle/zero/query-only branches)

Boundary rules enforced in output:
- source own CE / other-own / zeroattn-own are reference-annotation conditional
  NLL diagnostics, never primary semantic correctness or single-modal fidelity gates;
- B metrics require controlled spans/ground truth; unclassified positions accept
  undetermined prior completion (novelty neutral), and no uncalibrated judge is used;
- A fidelity always comes from single-modality input path only.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import random
import traceback
from collections import OrderedDict
from pathlib import Path
from typing import Any, Callable

import torch
import torch.nn.functional as F

from model.image_recon import denormalize_image, image_reconstruction_mse

SCHEMA = "decoder-reconstruction-eval/v1"
INPUT_SETS = {
    "text_self": {"target_modality": "text", "input_set": "single_text_self"},
    "image_self": {"target_modality": "image", "input_set": "single_image_self"},
    "text_query+image_source": {
        "target_modality": "text",
        "input_set": "masked_text_query+image_source",
    },
    "image_query+text_source": {
        "target_modality": "image",
        "input_set": "masked_image_query+text_source",
    },
}
BRANCHES = ("own", "donor", "shuffle", "zero", "query_only")
ROLE_VALUES = ("source_decidable", "query_context", "undetermined")
PREDICTABILITY_GATE_CONTRACT = "predictability-grounded-source-gate/v1"
CONDITION_CELLS = ("CM-NP", "CM-P", "CV-NP", "CV-P")
CONDITION_CELL_ALIASES = {
    "CM-NP": ("CM-NP", "cm_noprompt_masked", "cm_np", "cm_noprompt"),
    "CM-P": ("CM-P", "cm_prompt_masked", "cm_p", "cm_prompt"),
    "CV-NP": ("CV-NP", "cv_noprompt_visible", "cv_np", "cv_noprompt"),
    "CV-P": ("CV-P", "cv_prompt_visible", "cv_p", "cv_prompt"),
}
DEFAULT_PREDICTABILITY_THRESHOLDS = {
    "tau_hi_shared": 0.15,
    "tau_lo": 0.02,
    "tau_hi_private": 0.03,
}
PREDICTABILITY_STRATA = ("shared", "private", "resid")
_POSITION_LOGIT_BUDGET = 2 << 30  # target-position logits fp32 字节预算（2GiB）
_IMAGE_FEATURE_CACHE_BYTES = 2 << 30  # image_online 特征缓存预算（2GiB）


def _sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def file_sha256(path: str | Path) -> str:
    return _sha256_bytes(Path(path).read_bytes())


def boundary_contract() -> dict:
    return {
        "reference_conditioned_nll_is_primary_gate": False,
        "reference_nll_diagnostics": [
            "text own CE / conditional CE / branch CE; other-own and zeroattn-own",
            "image MSE; branch MSE",
        ],
        "primary_single_modal_fidelity": (
            "A: input contains only target modality Z and target is the observed sample "
            "(text_self or image_self); own CE on multimodal inputs is NOT a fidelity gate."
        ),
        "grounded_protocol": (
            "B: controlled spans with roles source_decidable/query_context/undetermined; "
            "allowed token sets define supported predictions; contradiction token sets "
            "define contradictions; undetermined/novelty_allowed predictions are neutral "
            "unless unsupported within grounded spans; no uncalibrated judge is used."
        ),
        "counterfactual_protocol": (
            "C: fixed query/target distribution; paired own/donor/shuffle/zero/query_only "
            "branches; report change concentration (source-span change rate - query-context "
            "change rate), source-faithful preference and context preservation with paired "
            "bootstrap CI; CE deltas remain diagnostic."
        ),
        "source_faithfulness_contract": "source-faithfulness/v2",
        "source_faithfulness_v1_fields_preserved": True,
        "predictability_gate_contract": PREDICTABILITY_GATE_CONTRACT,
        "architecture_2_6_multimodal_exact_token_is_diagnostic": True,
        "metric_definitions": {
            "grounded_token_accuracy": "supported predictions at grounded span positions / grounded positions (diagnostic under Architecture §2.6 for multimodal conditional inputs; not a sole primary gate)",
            "grounded_token_precision": "same token-level supported ratio (accepted alternatives count supported)",
            "grounded_span_exact_rate": "spans with every position satisfying allowed/contradiction/novelty rules / spans",
            "contradiction_rate": "predicted contradiction tokens / positions carrying contradiction sets",
            "unsupported_novelty_rate": "unsupported predictions in non-grounded, non-novelty-allowed positions / such positions",
            "allowed_mass": "sum of softmax probability on allowed token ids at a controlled position (conditional distribution coverage diagnostic)",
            "contradiction_mass": "sum of softmax probability on contradiction token ids at a position",
            "support_log_odds": "log p(allowed ids) - log p(contradiction ids) at a controlled position (allowed/contradiction support margin)",
            "support_faithfulness": "v2: v1 role-mean support_log_odds / allowed_logprob / allowed_mass own-minus-branch paired differences and branch means with iid record bootstrap CI; adds cluster bootstrap CI (variant_id / source token-pair), design effect / MDE80, source_decidable subtype strata and record/variant/token-pair/subtype-balanced means; source_decidable is primary, query_context is specificity control",
            "cluster_bootstrap_ci95": "percentile CI over resampled clusters (variant_id and source_decidable allowed/contradiction token pair from manifest; fallback record id when absent), concatenating all records in sampled clusters; deterministic seed; v2 addition while v1 iid CI fields are preserved",
            "design_effect": "(SE_cluster/SE_iid)^2 estimated from percentile CI half-widths / 1.95996 (diagnostic)",
            "mde80": "(z_0.975+z_0.80)*SE = 2.80159*SE for two-sided alpha=.05 and power=.80; SE estimated from percentile CI half-width / 1.95996",
            "strata": "source_decidable subtype breakdown (e.g. color/object/number/action): record count, cluster counts, own/branch means and paired difference iid + variant/token-pair cluster CI and MDE80",
            "balanced_means": "record-weighted vs variant-balanced / token-pair-balanced / subtype-balanced means of per-record paired differences for support_log_odds, allowed_mass and contradiction_mass",
            "singleton_support_log_odds": "when allowed and contradiction token sets are singleton, support_log_odds is exactly z(w)-z(c) and own-minus-branch is the single-token double difference invariant to source-independent additive per-token priors (Lean S1/S2); multi-token LSE is a distribution-coverage diagnostic",
            "change_agreement": "source_span_change_rate - query_context_change_rate (own vs branch top1)",
            "source_faithful_preference_rate": "source-span positions where own top1==reference and branch top1!=reference / source-span positions where own top1==reference",
            "context_preservation_rate": "query-context positions where branch top1==own top1",
            "paired_bootstrap_ci95": "percentile CI over per-record paired values (deterministic seed)",
            "predictability_strata": "S_shared = source_decidable & p_cross >= tau_hi_shared; S_private = query_context & p_cross < tau_lo & p_same >= tau_hi_private; S_resid = undetermined. When no predictability weights manifest is supplied, falls back to role strata (source_decidable/query_context/undetermined) and records strata_source=roles_fallback",
            "P1_dspec": "source specificity on a stratum: CE donor - own (positive = own better) and support log-odds own - donor (positive = own better)",
            "P2_dprior": "source gain over valid zero-source prior: CE zero - own (positive = own better) and support log-odds own - zero; query_only is diagnostic only because all-false source_valid zeroes Z through CrossModalReader has_source",
            "condition_matrix": "2x2 cells CM-NP/CM-P/CV-NP/CV-P; per-cell strata endpoints with iid + image-cluster bootstrap CI/design effect/MDE80; G1 compares CV/CM Delta_spec ratios against rho and requires positive Delta_prior in all four cells",
        },
    }


def _is_finite(value: Any) -> bool:
    return isinstance(value, (int, float)) and math.isfinite(float(value))


def _mean(vals: list[float | None]) -> float | None:
    clean = [float(v) for v in vals if _is_finite(v)]
    return sum(clean) / len(clean) if clean else None


def _rate(num: int, den: int) -> float | None:
    return float(num) / float(den) if den else None


def bootstrap_ci(
    vals: list[float],
    *,
    reps: int = 1000,
    seed: int = 0,
    alpha: float = 0.05,
) -> dict | None:
    """Paired per-record bootstrap CI for the mean (deterministic seed)."""
    clean = [float(v) for v in vals if _is_finite(v)]
    if len(clean) < 2:
        return None
    rng = random.Random(int(seed))
    n = len(clean)
    means = []
    for _ in range(max(1, int(reps))):
        total = 0.0
        for _ in range(n):
            total += clean[rng.randrange(n)]
        means.append(total / n)
    means.sort()
    lo = means[int(alpha * 0.5 * (len(means) - 1))]
    hi = means[int((1.0 - alpha * 0.5) * (len(means) - 1))]
    mean = sum(clean) / n
    return {
        "mean": mean,
        "lo": lo,
        "hi": hi,
        "contains_zero": bool(lo <= 0.0 <= hi),
        "n": n,
        "reps": max(1, int(reps)),
        "seed": int(seed),
    }


Z_95 = 1.959963984540054
MDE_Z = Z_95 + 0.8416212335729143


def _ci_se(ci: dict | None) -> float | None:
    if not ci or ci.get("lo") is None or ci.get("hi") is None:
        return None
    return (float(ci["hi"]) - float(ci["lo"])) / (2.0 * Z_95)


def cluster_bootstrap_ci(
    vals: list[float],
    labels: list[Any],
    *,
    reps: int = 1000,
    seed: int = 0,
    alpha: float = 0.05,
) -> dict | None:
    """Cluster percentile bootstrap CI for the mean (resample whole clusters)."""
    clean = [(float(v), str(l)) for v, l in zip(vals, labels) if _is_finite(v)]
    if not clean:
        return None
    groups: dict[str, list[float]] = {}
    for v, l in clean:
        groups.setdefault(l, []).append(v)
    if len(groups) < 2:
        return None
    keys = sorted(groups)
    sums = [sum(groups[k]) for k in keys]
    counts = [len(groups[k]) for k in keys]
    k = len(keys)
    rng = random.Random(int(seed))
    n_reps = max(1, int(reps))
    means = []
    for _ in range(n_reps):
        total = 0.0
        n = 0
        for _ in range(k):
            idx = rng.randrange(k)
            total += sums[idx]
            n += counts[idx]
        means.append(total / n)
    means.sort()
    lo = means[int(alpha * 0.5 * (len(means) - 1))]
    hi = means[int((1.0 - alpha * 0.5) * (len(means) - 1))]
    return {
        "mean": _mean([v for v, _ in clean]),
        "balanced_mean": _mean([_mean(groups[k]) for k in keys]),
        "lo": lo,
        "hi": hi,
        "contains_zero": bool(lo <= 0.0 <= hi),
        "n": len(clean),
        "clusters": k,
        "reps": n_reps,
        "seed": int(seed),
    }


def cluster_balanced_mean(vals: list[float], labels: list[Any]) -> float | None:
    groups: dict[str, list[float]] = {}
    for v, l in zip(vals, labels):
        if _is_finite(v):
            groups.setdefault(str(l), []).append(float(v))
    if not groups:
        return None
    return _mean([_mean(g) for g in groups.values()])


def _cluster_summary(ci: dict | None, iid_ci: dict | None) -> dict | None:
    if ci is None:
        return None
    se_i = _ci_se(iid_ci)
    se_c = _ci_se(ci)
    return {
        "lo": ci["lo"],
        "hi": ci["hi"],
        "ci95": [ci["lo"], ci["hi"]],
        "contains_zero": ci["contains_zero"],
        "n": ci["n"],
        "clusters": ci["clusters"],
        "reps": ci["reps"],
        "seed": ci["seed"],
        "balanced_mean": ci["balanced_mean"],
        "design_effect": None if (se_i is None or not se_i or se_c is None) else (se_c / se_i) ** 2,
        "mde80": None if se_c is None else MDE_Z * se_c,
        "iid_mde80": None if se_i is None else MDE_Z * se_i,
    }


def _record_strata(record: dict) -> dict:
    """Manifest-derived cluster/strata labels used by v2 summary (no model input)."""
    spans = record.get("spans") or []
    allowed: set[int] = set()
    contra: set[int] = set()
    has_source = False
    for sp in spans:
        if str(sp.get("role", "")) != "source_decidable":
            continue
        has_source = True
        allowed.update(int(x) for x in (sp.get("allowed_token_ids") or []))
        contra.update(int(x) for x in (sp.get("contradiction_token_ids") or []))
        for vals in (sp.get("allowed_by_position") or {}).values():
            allowed.update(int(x) for x in (vals or []))
        for vals in (sp.get("contradiction_by_position") or {}).values():
            contra.update(int(x) for x in (vals or []))
    token_pair = f"{sorted(allowed)}->{sorted(contra)}" if has_source else None
    variant = record.get("variant_id")
    subtype = record.get("subtype", record.get("category"))
    image = record.get("image_index", record.get("image_id", record.get("image_path")))
    return {
        "variant_id": None if variant is None or variant == "" else str(variant),
        "subtype": None if subtype is None or subtype == "" else str(subtype),
        "token_pair": token_pair,
        "image_id": None if image is None or image == "" else str(image),
    }


def _strata_label(record_out: dict, key: str) -> str:
    st = record_out.get("strata") if isinstance(record_out, dict) else None
    v = st.get(key) if isinstance(st, dict) else None
    if v is None or v == "":
        if key == "subtype":
            return "unknown"
        return f"record:{record_out.get('id', '') if isinstance(record_out, dict) else ''}"
    return str(v)


def _resolve_path(obj: dict, path: str):
    cur: Any = obj
    for key in path.split("."):
        if isinstance(cur, dict) and key in cur:
            cur = cur[key]
        else:
            return None
    return cur


def evaluate_gates(summary: dict, gates_spec: dict | None) -> list[dict]:
    if not gates_spec:
        return []
    gates = gates_spec.get("gates", gates_spec) if isinstance(gates_spec, dict) else gates_spec
    out = []
    for gate in gates or []:
        name = str(gate.get("name", "gate"))
        metric_path = str(gate.get("metric", ""))
        op = str(gate.get("op", "<="))
        base = {"summary": summary}
        value = _resolve_path(base, metric_path)
        if value is None and not metric_path.startswith("summary."):
            value = _resolve_path(base, "summary." + metric_path)
        threshold = gate.get("threshold")
        row = {
            "name": name,
            "metric": metric_path,
            "op": op,
            "threshold": threshold,
            "value": value,
        }
        if not _is_finite(value) or not _is_finite(threshold):
            row["status"] = "incomplete"
            row["reason"] = "metric or threshold missing/non-finite"
        else:
            a, b = float(value), float(threshold)
            ok = {
                "<=": a <= b,
                "<": a < b,
                ">=": a >= b,
                ">": a > b,
                "==": abs(a - b) <= 1e-12,
            }.get(op)
            if ok is None:
                row["status"] = "incomplete"
                row["reason"] = f"unsupported op {op!r}"
            else:
                row["status"] = "pass" if ok else "fail"
        out.append(row)
    return out


def evaluate_trajectory_guard(step_summaries: list[dict], spec: dict | None) -> dict:
    """Check pre-registered legal set at multiple trajectory steps, not only step 100.

    ``step_summaries`` items are ``{step: int, summary: dict}``. ``spec`` contains
    optional ``interval``, ``steps`` (explicit expected steps), and ``limits``
    (same gate rows accepted by :func:`evaluate_gates`). Missing expected steps,
    non-finite metrics or failed limits are recorded; status is ``fail`` if any
    limit fails, else ``incomplete`` if coverage is missing, else ``pass``.
    """
    if not spec:
        return {"status": "incomplete", "reason": "no trajectory spec"}
    interval = int(spec.get("interval", 1)) if spec.get("interval") is not None else 1
    limits = spec.get("limits", spec.get("gates", []))
    by_step: dict[int, dict] = {}
    for item in step_summaries or []:
        if not isinstance(item, dict) or "step" not in item:
            continue
        step = int(item["step"])
        summary = item.get("summary")
        if summary is None and isinstance(item.get("report"), dict):
            summary = item["report"].get("summary")
        if isinstance(summary, dict):
            by_step[step] = summary
    explicit = spec.get("steps")
    if explicit is not None:
        expected_steps = sorted({int(s) for s in explicit})
    elif spec.get("max_step") is not None:
        expected_steps = list(range(0, int(spec["max_step"]) + 1, max(1, interval)))
    else:
        expected_steps = sorted(by_step)
    missing_steps = [s for s in expected_steps if s not in by_step]
    step_results = []
    any_fail = False
    any_incomplete = bool(missing_steps)
    for step in sorted(by_step):
        if interval > 1 and step % interval != 0 and explicit is None:
            any_incomplete = True
            step_results.append({"step": step, "status": "incomplete", "reason": "step outside interval"})
            continue
        gates = evaluate_gates(by_step[step], {"gates": limits})
        status = "pass"
        if any(g["status"] == "fail" for g in gates):
            status = "fail"
            any_fail = True
        elif any(g["status"] == "incomplete" for g in gates):
            status = "incomplete"
            any_incomplete = True
        step_results.append({"step": step, "status": status, "gates": gates})
    overall = "fail" if any_fail else ("incomplete" if any_incomplete else "pass")
    return {
        "status": overall,
        "interval": interval,
        "expected_steps": expected_steps,
        "present_steps": sorted(by_step),
        "missing_steps": missing_steps,
        "step_results": step_results,
    }


def _text_tokens(record: dict, tokenizer, text_len: int, *, prefix: str = "") -> torch.Tensor:
    key = f"{prefix}tokens"
    if key in record:
        ids = list(record[key])
    elif f"{prefix}caption" in record:
        text = str(record[f"{prefix}caption"])
        if tokenizer is None:
            raise ValueError(f"record {record.get('id')} has {prefix}caption but no tokenizer")
        ids = list(tokenizer.encode(text, int(text_len)))
    elif prefix == "" and "caption" in record:
        if tokenizer is None:
            raise ValueError(f"record {record.get('id')} has caption but no tokenizer")
        ids = list(tokenizer.encode(str(record["caption"]), int(text_len)))
    elif prefix == "query_" and "caption" in record:
        ids = list(record.get("tokens", []))
    else:
        raise ValueError(f"record {record.get('id')} missing text input for {prefix or 'target'}")
    if len(ids) < int(text_len):
        pad = _pad_id(tokenizer, record)
        ids.extend([pad] * (int(text_len) - len(ids)))
    return torch.tensor(ids[: int(text_len)], dtype=torch.long).unsqueeze(0)


def _pad_id(tokenizer, record: dict) -> int:
    if tokenizer is not None and getattr(tokenizer, "pad_id", None) is not None:
        return int(tokenizer.pad_id)
    return int(record.get("pad_id", 0))


def _mask_id(tokenizer, record: dict) -> int:
    if tokenizer is not None and getattr(tokenizer, "mask_id", None) is not None:
        return int(tokenizer.mask_id)
    return int(record.get("mask_id", 4))


def _query_tokens(
    record: dict, tokenizer, text_len: int, target_positions: list[int], pad_id: int, mask_id: int
) -> torch.Tensor:
    if "query_tokens" in record:
        ids = list(record["query_tokens"])
        if len(ids) < text_len:
            ids.extend([pad_id] * (text_len - len(ids)))
        return torch.tensor(ids[:text_len], dtype=torch.long).unsqueeze(0)
    if "query_caption" in record:
        return _text_tokens(record, tokenizer, text_len, prefix="query_")
    target = _text_tokens(record, tokenizer, text_len)
    ids = target.clone()
    for pos in target_positions:
        if 0 <= int(pos) < ids.size(1):
            ids[0, int(pos)] = int(mask_id)
    return ids


def _target_positions(record: dict, valid: torch.Tensor, valid_mask: torch.Tensor | None = None) -> list[int]:
    if "target_positions" in record and record["target_positions"] is not None:
        pos = [int(p) for p in record["target_positions"]]
    else:
        v = valid[0].bool() if valid.ndim == 2 else valid.bool()
        pos = [int(i) for i in torch.nonzero(v, as_tuple=False).flatten().tolist()]
    if valid_mask is not None:
        vm = valid_mask[0].bool() if valid_mask.ndim == 2 else valid_mask.bool()
        pos = [p for p in pos if 0 <= p < vm.numel() and bool(vm[p])]
    return sorted(dict.fromkeys(p for p in pos if 0 <= p < valid.shape[-1]))


def _load_image_tensor(record: dict, cfg, image_loader: Callable[[dict], torch.Tensor] | None) -> torch.Tensor:
    if "image_tensor" in record and torch.is_tensor(record["image_tensor"]):
        img = record["image_tensor"]
    elif "image" in record and torch.is_tensor(record["image"]):
        img = record["image"]
    elif image_loader is not None:
        img = image_loader(record)
    else:
        raise ValueError(f"record {record.get('id')} missing image tensor/path")
    if not torch.is_tensor(img):
        raise ValueError("image loader must return a tensor")
    if img.ndim == 3:
        img = img.unsqueeze(0)
    if img.ndim != 4:
        raise ValueError(f"image must be [B,C,H,W], got {tuple(img.shape)}")
    if img.shape[1] != int(getattr(cfg, "image_channels", img.shape[1])):
        raise ValueError("image channel mismatch")
    return img.float()


def _top1_and_ce(
    logits: torch.Tensor,
    tokens: torch.Tensor,
    positions: list[int],
) -> tuple[list[int], float | None]:
    if not positions:
        return [], None
    idx = torch.tensor(positions, dtype=torch.long, device=logits.device)
    pos_logits = logits[0, idx].float()
    pred = pos_logits.argmax(dim=-1).tolist()
    target = tokens[0, idx].to(logits.device)
    ce = F.cross_entropy(pos_logits, target, reduction="mean").item()
    return [int(p) for p in pred], float(ce)


def _top1_and_ce_pos(
    pos_logits: torch.Tensor,
    target_ids: torch.Tensor,
) -> tuple[list[int], float | None]:
    """target-position logits ``[P,V]`` 上的 top1 / CE（与 ``_top1_and_ce`` 同口径）。"""
    if pos_logits.size(0) == 0:
        return [], None
    pred = pos_logits.argmax(dim=-1).tolist()
    ce = F.cross_entropy(pos_logits, target_ids, reduction="mean").item()
    return [int(p) for p in pred], float(ce)


def _span_metrics(
    record: dict,
    tokens: torch.Tensor,
    predictions: dict[str, list[int]],
    target_positions: list[int],
) -> dict:
    spans = record.get("spans") or []
    out: dict[str, Any] = {
        "present": bool(spans),
        "grounded_token_accuracy": None,
        "grounded_token_precision": None,
        "grounded_span_exact_rate": None,
        "contradiction_rate": None,
        "unsupported_novelty_rate": None,
        "neutral_novelty_rate": None,
        "counts": {
            "grounded_positions": 0,
            "grounded_supported": 0,
            "contradictions": 0,
            "contradiction_positions": 0,
            "unsupported_novelty": 0,
            "novelty_positions": 0,
            "neutral_novelty": 0,
            "span_count": 0,
            "span_exact": 0,
        },
        "prediction": predictions,
    }
    if not spans:
        return out
    pos_set = set(int(p) for p in target_positions)
    pos_index = {int(p): i for i, p in enumerate(target_positions)}
    ref_ids = tokens[0].detach().cpu().tolist()

    def _token_set(raw) -> set[int]:
        if raw is None:
            return set()
        return {int(x) for x in raw}

    for span in spans:
        positions = [int(p) for p in (span.get("positions") or []) if int(p) in pos_set]
        if not positions:
            continue
        role = str(span.get("role", "undetermined"))
        if role not in ROLE_VALUES:
            raise ValueError(f"record {record.get('id')} span has invalid role {role!r}")
        allowed = _token_set(span.get("allowed_token_ids"))
        allowed_by_pos = span.get("allowed_by_position")
        contradiction = _token_set(span.get("contradiction_token_ids"))
        contradiction_by_pos = span.get("contradiction_by_position")
        novelty_allowed = bool(span.get("novelty_allowed", role == "undetermined"))
        grounded = bool(span.get("grounded", role in ("source_decidable", "query_context")))
        pred_ids = predictions.get("own")
        if pred_ids is None:
            continue
        out["counts"]["span_count"] += 1
        all_exact = True
        for pos in positions:
            ref = int(ref_ids[pos])
            pred = int(pred_ids[pos_index[pos]])
            allow = set(allowed)
            if isinstance(allowed_by_pos, dict) and str(pos) in allowed_by_pos:
                allow |= _token_set(allowed_by_pos[str(pos)])
            if not allow:
                allow = {ref}
            contra = set(contradiction)
            if isinstance(contradiction_by_pos, dict) and str(pos) in contradiction_by_pos:
                contra |= _token_set(contradiction_by_pos[str(pos)])
            has_contra = bool(contra)
            if has_contra:
                out["counts"]["contradiction_positions"] += 1
            is_contra = pred in contra
            if is_contra:
                out["counts"]["contradictions"] += 1
                all_exact = False
            if grounded:
                out["counts"]["grounded_positions"] += 1
                if (not is_contra) and pred in allow:
                    out["counts"]["grounded_supported"] += 1
                else:
                    all_exact = False
                continue
            if is_contra:
                continue
            # ungrounded/undetermined: neutral novelty unless explicitly disallowed
            out["counts"]["novelty_positions"] += 1
            if pred not in allow:
                if novelty_allowed:
                    out["counts"]["neutral_novelty"] += 1
                else:
                    out["counts"]["unsupported_novelty"] += 1
                    all_exact = False
            elif pred != ref and novelty_allowed:
                # accepted alternative is neutral, not unsupported
                out["counts"]["neutral_novelty"] += 1
        if all_exact:
            out["counts"]["span_exact"] += 1
    c = out["counts"]
    out["grounded_token_accuracy"] = _rate(c["grounded_supported"], c["grounded_positions"])
    out["grounded_token_precision"] = out["grounded_token_accuracy"]
    out["grounded_span_exact_rate"] = _rate(c["span_exact"], c["span_count"])
    out["contradiction_rate"] = _rate(c["contradictions"], c["contradiction_positions"])
    out["unsupported_novelty_rate"] = _rate(c["unsupported_novelty"], c["novelty_positions"])
    out["neutral_novelty_rate"] = _rate(c["neutral_novelty"], c["novelty_positions"])
    return out


def _support_role_metrics_from_pos(
    record: dict,
    logp: torch.Tensor,
    ref_pos_ids: list[int],
    pred_pos_ids: list[int],
    pos_to_row: dict[int, int],
) -> dict:
    """v2 support metrics from target-position log-probs ``[P,V]``（单次 host 回传）。

    与按全序列 logits 逐位置 ``.item()`` 的旧实现同口径；所有 logsumexp 先在
    device 上累积，再一次性转回 host，避免逐位置 GPU 同步。
    """
    spans = record.get("spans") or []
    roles = {
        r: {
            "positions": 0,
            "margin_positions": 0,
            "entries": [],
            "exact_top1_supported": 0,
        }
        for r in ROLE_VALUES
    }
    if not spans or int(logp.size(0)) == 0:
        return {"present": bool(spans), "roles": {}}
    pos_set = set(pos_to_row)
    seen: dict[int, str] = {}

    def _token_set(raw) -> set[int]:
        if raw is None:
            return set()
        return {int(x) for x in raw}

    for span in spans:
        role = str(span.get("role", "undetermined"))
        if role not in roles:
            continue
        allowed = _token_set(span.get("allowed_token_ids"))
        allowed_by_pos = span.get("allowed_by_position")
        contra = _token_set(span.get("contradiction_token_ids"))
        contra_by_pos = span.get("contradiction_by_position")
        for p in span.get("positions") or []:
            p = int(p)
            if p not in pos_set or p in seen:
                continue
            seen[p] = role
            row = pos_to_row[p]
            allow = set(allowed)
            if isinstance(allowed_by_pos, dict) and str(p) in allowed_by_pos:
                allow |= _token_set(allowed_by_pos[str(p)])
            if not allow:
                allow = {int(ref_pos_ids[row])}
            cset = set(contra)
            if isinstance(contra_by_pos, dict) and str(p) in contra_by_pos:
                cset |= _token_set(contra_by_pos[str(p)])
            allow_idx = torch.tensor(sorted(allow), dtype=torch.long, device=logp.device)
            lp_allow_t = torch.logsumexp(logp[row, allow_idx], dim=0)
            lp_contra_t = None
            pred_p = int(pred_pos_ids[row])
            st = roles[role]
            st["positions"] += 1
            if pred_p in allow and pred_p not in cset:
                st["exact_top1_supported"] += 1
            if cset:
                c_idx = torch.tensor(sorted(cset), dtype=torch.long, device=logp.device)
                lp_contra_t = torch.logsumexp(logp[row, c_idx], dim=0)
                st["margin_positions"] += 1
            st["entries"].append((lp_allow_t, lp_contra_t))
    out_roles: dict[str, Any] = {}
    for role, st in roles.items():
        entries = st["entries"]
        if st["positions"] == 0 or not entries:
            continue
        allow_vals = torch.stack([e[0] for e in entries]).detach().cpu().tolist()
        contra_idx = [i for i, e in enumerate(entries) if e[1] is not None]
        contra_vals = (
            torch.stack([entries[i][1] for i in contra_idx]).detach().cpu().tolist()
            if contra_idx else []
        )
        allowed_lp: list[float] = []
        allowed_mass: list[float] = []
        contra_lp: list[float] = []
        contra_mass: list[float] = []
        support_lo: list[float] = []
        c_ptr = 0
        for k, (_a, c_t) in enumerate(entries):
            lp_allow = float(allow_vals[k])
            allowed_lp.append(lp_allow)
            allowed_mass.append(float(math.exp(max(min(lp_allow, 0.0), -745.0))))
            if c_t is not None:
                lp_contra = float(contra_vals[c_ptr])
                c_ptr += 1
                contra_lp.append(lp_contra)
                contra_mass.append(float(math.exp(max(min(lp_contra, 0.0), -745.0))))
                support_lo.append(lp_allow - lp_contra)
        out_roles[role] = {
            "positions": st["positions"],
            "margin_positions": st["margin_positions"],
            "allowed_logprob": _mean(allowed_lp),
            "allowed_mass": _mean(allowed_mass),
            "contradiction_logprob": _mean(contra_lp),
            "contradiction_mass": _mean(contra_mass),
            "support_log_odds": _mean(support_lo),
            "exact_top1_supported_rate": _rate(
                st["exact_top1_supported"], st["positions"]),
        }
    return {"present": True, "roles": out_roles}


def _support_role_metrics(
    record: dict,
    logits: torch.Tensor,
    tokens: torch.Tensor,
    target_positions: list[int],
) -> dict:
    """Source-faithfulness v2 base (v1 metrics preserved): role-wise support mass / log-odds at controlled spans.

    `allowed` = allowed_token_ids (or allowed_by_position[pos], else reference token);
    `contradiction` = contradiction_token_ids / contradiction_by_position[pos].
    Both probability mass and support log-odds are read from the full softmax/logits;
    no token-level exact-match decision is used here.
    """
    if not record.get("spans") or not target_positions:
        return {"present": bool(record.get("spans")), "roles": {}}
    idx = torch.tensor([int(p) for p in target_positions], dtype=torch.long,
                       device=logits.device)
    logp = F.log_softmax(logits[0, idx].float(), dim=-1)
    ref_pos_ids = tokens[0, idx].detach().cpu().tolist()
    pred_pos_ids = logp.argmax(dim=-1).detach().cpu().tolist()
    pos_to_row = {int(p): i for i, p in enumerate(target_positions)}
    return _support_role_metrics_from_pos(
        record, logp, ref_pos_ids, pred_pos_ids, pos_to_row)


def _role_positions(record: dict, target_positions: list[int]) -> dict[str, list[int]]:
    """Map target positions to span roles; no spans => all target positions are source_decidable."""
    by_role: dict[str, list[int]] = {r: [] for r in ROLE_VALUES}
    tset = {int(p) for p in target_positions}
    spans = record.get("spans") or []
    if not spans:
        by_role["source_decidable"] = sorted(tset)
        return by_role
    for span in spans:
        role = str(span.get("role", "undetermined"))
        if role not in by_role:
            continue
        for p in span.get("positions") or []:
            p = int(p)
            if p in tset:
                by_role[role].append(p)
    return {k: sorted(dict.fromkeys(v)) for k, v in by_role.items()}


def _span_sets_at(record: dict, pos: int, ref_id: int) -> tuple[set[int], set[int]]:
    """Allowed/contradiction token sets at one position (same precedence as v2 support metrics)."""
    allowed: set[int] = set()
    contra: set[int] = set()
    found = False
    pos = int(pos)
    for span in record.get("spans") or []:
        if pos not in {int(x) for x in (span.get("positions") or [])}:
            continue
        found = True
        allowed.update(int(x) for x in (span.get("allowed_token_ids") or []))
        contra.update(int(x) for x in (span.get("contradiction_token_ids") or []))
        abp = span.get("allowed_by_position")
        cbp = span.get("contradiction_by_position")
        if isinstance(abp, dict) and str(pos) in abp:
            allowed.update(int(x) for x in (abp[str(pos)] or []))
        if isinstance(cbp, dict) and str(pos) in cbp:
            contra.update(int(x) for x in (cbp[str(pos)] or []))
    if found and not allowed:
        allowed.add(int(ref_id))
    return allowed, contra


def _compute_strata_positions(
    record: dict,
    target_positions: list[int],
    weights_row: dict | None,
    thresholds: dict | None = None,
) -> dict[str, list[int]]:
    """Compute predictability strata positions for one record.

    With weights_row: S_shared = source_decidable & p_cross >= tau_hi_shared;
    S_private = query_context & p_cross < tau_lo & p_same >= tau_hi_private;
    S_resid = undetermined. Without weights_row: fallback to role strata.
    """
    roles = _role_positions(record, target_positions)
    if weights_row is None:
        return {
            "shared": list(roles.get("source_decidable", [])),
            "private": list(roles.get("query_context", [])),
            "resid": list(roles.get("undetermined", [])),
        }
    cfg = {**DEFAULT_PREDICTABILITY_THRESHOLDS, **(thresholds or {})}
    positions = [int(p) for p in (weights_row.get("positions") or [])]
    p_cross = [float(x) for x in (weights_row.get("p_cross") or [])]
    p_same_raw = weights_row.get("p_same")
    if p_same_raw is None:
        p_same_raw = weights_row.get("p_same_half")
    if p_same_raw is None:
        raise ValueError("predictability weights require p_same (or p_same_half)")
    p_same = [float(x) for x in p_same_raw]
    if not (len(positions) == len(p_cross) == len(p_same)):
        raise ValueError("predictability weights positions/p_cross/p_same length mismatch")
    if len(set(positions)) != len(positions):
        raise ValueError("predictability weights positions contain duplicates")
    wmap = {p: (p_cross[i], p_same[i]) for i, p in enumerate(positions)}
    missing = [int(p) for p in target_positions if int(p) not in wmap]
    if missing:
        raise ValueError(
            f"predictability weights missing target positions {missing[:5]} "
            f"(id={record.get('id')})"
        )
    tau_hi_shared = float(cfg["tau_hi_shared"])
    tau_lo = float(cfg["tau_lo"])
    tau_hi_private = float(cfg["tau_hi_private"])
    shared = [
        int(p) for p in roles.get("source_decidable", [])
        if wmap[int(p)][0] >= tau_hi_shared
    ]
    private = [
        int(p) for p in roles.get("query_context", [])
        if wmap[int(p)][0] < tau_lo and wmap[int(p)][1] >= tau_hi_private
    ]
    resid = [int(p) for p in roles.get("undetermined", [])]
    return {"shared": shared, "private": private, "resid": resid}


def _stratum_branch_metrics_from_pos(
    record: dict,
    pos_logp: torch.Tensor,
    pos_to_row: dict[int, int],
    positions: list[int],
    target_ids_pos: list[int],
    ref_pos_ids: list[int],
    pred_pos_ids: list[int],
    span_sets_tbl: dict[int, tuple[set[int], set[int]]] | None = None,
) -> dict:
    """Per-stratum CE/top1/support metrics from target-position log-probs（无逐位置同步）。"""
    if not positions:
        return {"n_positions": 0, "n_support_positions": 0, "ce": None, "top1": None,
                "support_log_odds": None, "allowed_logprob": None, "allowed_mass": None,
                "contradiction_logprob": None, "contradiction_mass": None,
                "exact_top1_supported_rate": None}
    rows = [pos_to_row[int(p)] for p in positions]
    row_idx = torch.tensor(rows, dtype=torch.long, device=pos_logp.device)
    lp = pos_logp[row_idx]
    target = torch.tensor([int(target_ids_pos[r]) for r in rows],
                          dtype=torch.long, device=lp.device)
    ce_vals = (-lp.gather(-1, target[:, None]).squeeze(-1)).detach().cpu().tolist()
    pred_rows = [int(pred_pos_ids[r]) for r in rows]
    top1_vals = [1.0 if pred_rows[k] == int(target_ids_pos[r]) else 0.0
                 for k, r in enumerate(rows)]
    entries: list[tuple[torch.Tensor, torch.Tensor | None]] = []
    support_hit = 0
    for k, p in enumerate(positions):
        p_int = int(p)
        if span_sets_tbl is not None and p_int in span_sets_tbl:
            allow, cset = span_sets_tbl[p_int]
        else:
            allow, cset = _span_sets_at(record, p_int, int(ref_pos_ids[rows[k]]))
        if not allow:
            continue
        if pred_rows[k] in allow and pred_rows[k] not in cset:
            support_hit += 1
        a_idx = torch.tensor(sorted(allow), dtype=torch.long, device=lp.device)
        allow_t = torch.logsumexp(lp[k, a_idx], dim=0)
        contra_t = None
        if cset:
            c_idx = torch.tensor(sorted(cset), dtype=torch.long, device=lp.device)
            contra_t = torch.logsumexp(lp[k, c_idx], dim=0)
        entries.append((allow_t, contra_t))
    support_n = len(entries)
    allow_vals = (
        torch.stack([e[0] for e in entries]).detach().cpu().tolist()
        if entries else []
    )
    contra_idx = [i for i, e in enumerate(entries) if e[1] is not None]
    contra_vals = (
        torch.stack([entries[i][1] for i in contra_idx]).detach().cpu().tolist()
        if contra_idx else []
    )
    allowed_lp: list[float] = []
    allowed_mass: list[float] = []
    contra_lp: list[float] = []
    contra_mass: list[float] = []
    support_lo: list[float] = []
    c_ptr = 0
    for k, (_a, c_t) in enumerate(entries):
        lp_allow = float(allow_vals[k])
        allowed_lp.append(lp_allow)
        allowed_mass.append(float(math.exp(max(min(lp_allow, 0.0), -745.0))))
        if c_t is not None:
            lp_contra = float(contra_vals[c_ptr])
            c_ptr += 1
            contra_lp.append(lp_contra)
            contra_mass.append(float(math.exp(max(min(lp_contra, 0.0), -745.0))))
            support_lo.append(lp_allow - lp_contra)
    return {
        "n_positions": len(positions),
        "n_support_positions": support_n,
        "ce": _mean(ce_vals),
        "top1": _mean(top1_vals),
        "support_log_odds": _mean(support_lo),
        "allowed_logprob": _mean(allowed_lp),
        "allowed_mass": _mean(allowed_mass),
        "contradiction_logprob": _mean(contra_lp),
        "contradiction_mass": _mean(contra_mass),
        "exact_top1_supported_rate": _rate(support_hit, support_n),
    }


def _stratum_branch_metrics(
    record: dict,
    logits: torch.Tensor,
    tokens: torch.Tensor,
    positions: list[int],
) -> dict:
    """Per-stratum CE/top1/support metrics for one branch (positions are target positions)."""
    if not positions:
        return {"n_positions": 0, "n_support_positions": 0, "ce": None, "top1": None,
                "support_log_odds": None, "allowed_logprob": None, "allowed_mass": None,
                "contradiction_logprob": None, "contradiction_mass": None,
                "exact_top1_supported_rate": None}
    idx = torch.tensor([int(p) for p in positions], dtype=torch.long, device=logits.device)
    lp = F.log_softmax(logits[0, idx].float(), dim=-1)
    target_ids_pos = tokens[0, idx].detach().cpu().tolist()
    ref_pos_ids = target_ids_pos
    pred_pos_ids = lp.argmax(dim=-1).detach().cpu().tolist()
    pos_to_row = {int(p): i for i, p in enumerate(positions)}
    return _stratum_branch_metrics_from_pos(
        record, lp, pos_to_row, positions, target_ids_pos, ref_pos_ids,
        pred_pos_ids)


def _endpoint_summary(vals: list[float], labels: list[Any], seed: int, bootstrap_reps: int) -> dict:
    """Per-record paired endpoint summary with iid + image-cluster bootstrap and MDE80."""
    clean = [(float(v), str(l)) for v, l in zip(vals, labels) if _is_finite(v)]
    if not clean:
        return {"n": 0, "mean": None, "ci95": None, "contains_zero": None,
                "clusters": None, "design_effect": None, "mde80": None, "iid": None, "cluster": None}
    v = [x[0] for x in clean]
    l = [x[1] for x in clean]
    iid = bootstrap_ci(v, reps=bootstrap_reps, seed=seed)
    vci = cluster_bootstrap_ci(v, l, reps=bootstrap_reps, seed=seed)
    cs = _cluster_summary(vci, iid)
    return {
        "n": len(v),
        "mean": _mean(v),
        "ci95": None if cs is None else cs.get("ci95"),
        "contains_zero": None if cs is None else cs.get("contains_zero"),
        "clusters": None if cs is None else cs.get("clusters"),
        "design_effect": None if cs is None else cs.get("design_effect"),
        "mde80": None if cs is None else cs.get("mde80"),
        "iid_mde80": None if cs is None else cs.get("iid_mde80"),
        "iid": iid,
        "cluster": cs,
    }


def _summarize_predictability_strata(records_out: list[dict], seed: int, bootstrap_reps: int) -> dict:
    """Aggregate per-record predictability-strata metrics into P1/P2 endpoint summaries."""
    out: dict[str, Any] = {
        "contract": PREDICTABILITY_GATE_CONTRACT,
        "strata_source": None,
        "thresholds": None,
        "strata": {},
    }
    for r in records_out:
        st = (r.get("C") or {}).get("strata")
        if isinstance(st, dict) and st:
            out["strata_source"] = st.get("source")
            out["thresholds"] = st.get("thresholds")
            break
    branch_metrics = ("ce", "top1", "support_log_odds", "allowed_logprob", "allowed_mass",
                      "contradiction_mass", "exact_top1_supported_rate")
    endpoint_specs = {
        "P1_dspec_ce": ("ce", "donor", "own"),
        "P2_dprior_ce": ("ce", "zero", "own"),
        "P2_dprior_query_only_ce": ("ce", "query_only", "own"),
        "P1_dspec_support": ("support_log_odds", "own", "donor"),
        "P2_dprior_support": ("support_log_odds", "own", "zero"),
        "P2_dprior_query_only_support": ("support_log_odds", "own", "query_only"),
    }
    for sname in PREDICTABILITY_STRATA:
        branch_vals: dict[str, dict[str, list[float]]] = {
            b: {m: [] for m in branch_metrics} for b in BRANCHES
        }
        ep_vals: dict[str, list[float]] = {k: [] for k in endpoint_specs}
        ep_labels: dict[str, list[str]] = {k: [] for k in endpoint_specs}
        n_records = 0
        n_positions = 0
        for r in records_out:
            st = ((r.get("C") or {}).get("strata") or {}).get("strata", {}).get(sname)
            if not isinstance(st, dict) or int(st.get("n_positions") or 0) == 0:
                continue
            n_records += 1
            n_positions += int(st.get("n_positions") or 0)
            bm = st.get("branches") or {}
            for b, m in bm.items():
                if b not in branch_vals or not isinstance(m, dict):
                    continue
                for metric in branch_metrics:
                    val = m.get(metric)
                    if _is_finite(val):
                        branch_vals[b][metric].append(float(val))
            label = _strata_label(r, "image_id")
            for ename, (metric, a_branch, b_branch) in endpoint_specs.items():
                av = ((bm.get(a_branch) or {}).get(metric))
                bv = ((bm.get(b_branch) or {}).get(metric))
                if _is_finite(av) and _is_finite(bv):
                    ep_vals[ename].append(float(av) - float(bv))
                    ep_labels[ename].append(label)
        strata_out: dict[str, Any] = {
            "n_records": n_records,
            "n_positions": n_positions,
            "branch_means": {
                b: {m: _mean(vals) for m, vals in mdict.items()}
                for b, mdict in branch_vals.items()
                if any(vals for vals in mdict.values())
            },
            "endpoints": {
                k: _endpoint_summary(ep_vals[k], ep_labels[k], seed, bootstrap_reps)
                for k in endpoint_specs
            },
        }
        if n_records > 0:
            out["strata"][sname] = strata_out
    return out


def _normalize_predictability(predictability: dict | None) -> dict | None:
    if not predictability:
        return None
    thresholds = {**DEFAULT_PREDICTABILITY_THRESHOLDS, **(predictability.get("thresholds") or {})}
    weights_by_id = predictability.get("weights_by_id")
    if not isinstance(weights_by_id, dict) or not weights_by_id:
        raise ValueError("predictability requires non-empty weights_by_id mapping")
    return {
        "thresholds": thresholds,
        "weights_by_id": weights_by_id,
        "source": str(predictability.get("source") or "predictability_weights"),
        "path": predictability.get("path"),
        "sha256": predictability.get("sha256"),
    }


def load_predictability_manifest(path: str | Path, thresholds: dict | None = None) -> dict:
    """Load per-record soft predictability weights (JSONL/JSON) for evaluation strata."""
    p = Path(path)
    records, _meta = load_records(p)
    weights_by_id: dict[str, dict] = {}
    for row in records:
        if not isinstance(row, dict) or "id" not in row:
            raise ValueError(f"predictability manifest row missing id: {path}")
        rid = str(row["id"])
        positions = [int(x) for x in (row.get("positions") or [])]
        p_cross = [float(x) for x in (row.get("p_cross") or [])]
        p_same_raw = row.get("p_same")
        if p_same_raw is None:
            p_same_raw = row.get("p_same_half")
        if p_same_raw is None:
            raise ValueError(f"predictability manifest id={rid} missing p_same/p_same_half")
        p_same = [float(x) for x in p_same_raw]
        if not (len(positions) == len(p_cross) == len(p_same)):
            raise ValueError(f"predictability manifest id={rid} positions/p_cross/p_same length mismatch")
        if rid in weights_by_id:
            raise ValueError(f"predictability manifest duplicate id={rid}")
        weights_by_id[rid] = {"positions": positions, "p_cross": p_cross, "p_same": p_same}
    return {
        "weights_by_id": weights_by_id,
        "thresholds": {**DEFAULT_PREDICTABILITY_THRESHOLDS, **(thresholds or {})},
        "source": "predictability_weights",
        "path": str(p),
        "sha256": file_sha256(p),
    }


def _canonical_condition_cells(cells: dict[str, list[dict]]) -> dict[str, list[dict]]:
    if not isinstance(cells, dict):
        raise ValueError("condition matrix cells must be a mapping cell -> records")
    by_cell: dict[str, list[dict]] = {}
    for canonical, aliases in CONDITION_CELL_ALIASES.items():
        hits = [k for k in aliases if k in cells]
        if not hits:
            raise ValueError(f"condition matrix missing cell {canonical} (accepted aliases {aliases})")
        if len(hits) > 1:
            raise ValueError(f"condition matrix cell {canonical} provided multiple times: {hits}")
        by_cell[canonical] = list(cells[hits[0]])
    ref = by_cell[CONDITION_CELLS[0]]
    ref_ids = [str(r.get("id", i)) for i, r in enumerate(ref)]
    for cell in CONDITION_CELLS[1:]:
        rows = by_cell[cell]
        ids = [str(r.get("id", i)) for i, r in enumerate(rows)]
        if len(rows) != len(ref) or ids != ref_ids:
            raise ValueError(
                f"condition matrix cell {cell} length/id order mismatch vs {CONDITION_CELLS[0]}"
            )
    return by_cell


def _resolve_condition_cell_files(directory: str | Path) -> dict[str, Path]:
    d = Path(directory)
    out: dict[str, Path] = {}
    for cell, aliases in CONDITION_CELL_ALIASES.items():
        found = None
        for alias in aliases:
            for suffix in (".jsonl", ".json"):
                cand = d / f"{alias}{suffix}"
                if cand.is_file():
                    found = cand
                    break
            if found is not None:
                break
        if found is None:
            raise FileNotFoundError(f"condition matrix cell {cell} not found under {d}")
        out[cell] = found
    return out


def _change_metrics(
    record: dict,
    tokens: torch.Tensor,
    own_top1: list[int],
    branch_top1: list[int],
    target_positions: list[int],
) -> dict:
    spans = record.get("spans") or []
    ref = tokens[0].detach().cpu().tolist()
    by_role: dict[str, list[int]] = {r: [] for r in ROLE_VALUES}
    if spans:
        for span in spans:
            role = str(span.get("role", "undetermined"))
            for p in span.get("positions") or []:
                p = int(p)
                if p in target_positions and role in by_role:
                    by_role[role].append(p)
    else:
        # Without spans, all target positions are an undifferentiated source-change pool.
        by_role["source_decidable"] = list(target_positions)

    pos_index = {int(p): i for i, p in enumerate(target_positions)}

    def _rate_on(role: str, fn) -> tuple[int, int]:
        pos = by_role.get(role, [])
        hit = sum(1 for p in pos if fn(p))
        return hit, len(pos)

    def _change(p):
        i = pos_index.get(p)
        return i is not None and i < len(own_top1) and i < len(branch_top1) and branch_top1[i] != own_top1[i]

    def _context_keep(p):
        i = pos_index.get(p)
        return i is not None and i < len(own_top1) and i < len(branch_top1) and branch_top1[i] == own_top1[i]

    def _own_ref_correct(p):
        i = pos_index.get(p)
        return i is not None and i < len(own_top1) and own_top1[i] == int(ref[p])

    src_change_n, src_n = _rate_on("source_decidable", _change)
    ctx_change_n, ctx_n = _rate_on("query_context", _change)
    ctx_keep_n, ctx_keep_n_tot = _rate_on("query_context", _context_keep)
    faithful_tot_n, _ = _rate_on("source_decidable", _own_ref_correct)
    faithful_hit, _ = _rate_on("source_decidable", lambda p: _own_ref_correct(p) and _change(p))
    src_rate = _rate(src_change_n, src_n)
    ctx_rate = _rate(ctx_change_n, ctx_n)
    agreement = (src_rate - ctx_rate) if (src_rate is not None and ctx_rate is not None) else None
    return {
        "source_span_change_rate": src_rate,
        "query_context_change_rate": ctx_rate,
        "change_agreement": agreement,
        "source_faithful_preference_rate": _rate(faithful_hit, faithful_tot_n),
        "context_preservation_rate": _rate(ctx_keep_n, ctx_keep_n_tot),
        "counts": {
            "source_positions": src_n,
            "query_context_positions": ctx_n,
            "source_change_count": src_change_n,
            "query_context_change_count": ctx_change_n,
            "own_reference_correct_source_positions": faithful_tot_n,
            "source_faithful_change_count": faithful_hit,
            "query_context_preserved_count": ctx_keep_n,
        },
    }


def _image_feature(model, img: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    z, valid = model.image_online(img)
    return z, valid


def _text_feature(model, ids: torch.Tensor, pad_id: int) -> tuple[torch.Tensor, torch.Tensor]:
    z, valid = model.text_online(ids, pad_id=pad_id)
    return z, valid


class _FeatureCache:
    """按图像身份缓存 image_online 特征的小型 LRU（支持可选跨进程磁盘缓存）。

    condition matrix 四个 cell 共享同一批记录图像；cyclic donor 又是下一条记录的
    own image。缓存避免同一图像被重复编码，并受字节预算约束防止大模型 OOM。
    设置 ``disk_dir``/``namespace`` 后，``("path", ...)`` 键的特征会落盘供同一 ckpt
    的不同 eval probe（如 E089 的 p013/grounded/p011/reconstruction）跨进程复用。
    """

    def __init__(self, max_bytes: int = _IMAGE_FEATURE_CACHE_BYTES,
                 disk_dir: str | Path | None = None, namespace: str = "",
                 device=None):
        self.max_bytes = int(max_bytes)
        self.device = device
        self._entries: OrderedDict[Any, tuple[torch.Tensor, torch.Tensor]] = OrderedDict()
        self._nbytes = 0
        self._disk_dir = None
        if disk_dir:
            try:
                root = Path(disk_dir) / (str(namespace) if namespace else "_default")
                root.mkdir(parents=True, exist_ok=True)
                self._disk_dir = root
            except Exception:
                self._disk_dir = None

    @staticmethod
    def _size(value: tuple[torch.Tensor, torch.Tensor]) -> int:
        z, valid = value
        return int(z.numel() * z.element_size() + valid.numel() * valid.element_size())

    @staticmethod
    def _disk_key_ok(key) -> bool:
        return (isinstance(key, tuple) and len(key) >= 2
                and key[0] in ("path", "path_mask", "path_dtype",
                               "text", "text_dtype"))

    def _disk_path(self, key) -> Path:
        payload = json.dumps(list(key), sort_keys=True, ensure_ascii=False,
                             default=str).encode("utf-8")
        return self._disk_dir / (hashlib.sha256(payload).hexdigest() + ".pt")

    def _drop(self, key) -> None:
        self._nbytes -= self._size(self._entries.pop(key))

    def _put_mem(self, key, value: tuple[torch.Tensor, torch.Tensor]) -> bool:
        if key in self._entries:
            self._drop(key)
        nbytes = self._size(value)
        if nbytes > self.max_bytes:
            return False
        while self._entries and self._nbytes + nbytes > self.max_bytes:
            self._drop(next(iter(self._entries)))
        self._entries[key] = value
        self._nbytes += nbytes
        return True

    def get(self, key):
        if key in self._entries:
            self._entries.move_to_end(key)
            return self._entries[key]
        if self._disk_dir is not None and self._disk_key_ok(key):
            path = self._disk_path(key)
            if path.is_file():
                try:
                    value = torch.load(path, map_location="cpu",
                                       weights_only=True)
                    if (isinstance(value, tuple) and len(value) == 2
                            and all(torch.is_tensor(v) for v in value)):
                        if self.device is not None:
                            value = tuple(
                                v.to(self.device) if torch.is_tensor(v) else v
                                for v in value)
                        self._put_mem(key, value)
                        return value
                except Exception:
                    return None
        return None

    def put(self, key, value: tuple[torch.Tensor, torch.Tensor]) -> None:
        stored = self._put_mem(key, value)
        if (stored and self._disk_dir is not None
                and self._disk_key_ok(key)):
            path = self._disk_path(key)
            if not path.is_file():
                try:
                    tmp = path.with_suffix(f".{os.getpid()}.tmp")
                    torch.save(tuple(v.detach().cpu() for v in value), tmp)
                    os.replace(tmp, path)
                except Exception:
                    try:
                        tmp.unlink(missing_ok=True)
                    except Exception:
                        pass


def _image_cache_key(record: dict, loader=None):
    """图像身份 key：内嵌张量按对象身份；路径仅在 loader 声明确定性变换时可缓存。"""
    for field in ("image_tensor", "image", "_img"):
        value = record.get(field)
        if torch.is_tensor(value):
            return (field, id(value))
    path = record.get("image_path")
    if not isinstance(path, str):
        path = record.get("image")
    if isinstance(path, str) and getattr(loader, "deterministic_cacheable", False):
        return ("path", path)
    return None


def _ckpt_sha256_short(ckpt_path) -> str:
    h = hashlib.sha256()
    with open(ckpt_path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()[:16]


def make_eval_feature_cache(ckpt_path=None, device=None,
                            max_bytes: int = _IMAGE_FEATURE_CACHE_BYTES):
    """创建跨 probe 共享的特征缓存（CUDA 远程默认落盘；本地/测试保持内存缓存）。"""
    if os.environ.get("JEPA_EVAL_CACHE_DISABLE", "").strip().lower() in (
            "1", "true", "yes", "on"):
        return _FeatureCache(max_bytes=max_bytes, device=device)
    disk_dir = os.environ.get("JEPA_EVAL_CACHE_DIR", "").strip()
    if not disk_dir and device is not None:
        try:
            is_cuda = torch.device(device).type == "cuda"
        except Exception:
            is_cuda = str(device).startswith("cuda")
        if is_cuda and Path("/root/autodl-tmp").is_dir():
            disk_dir = "/root/autodl-tmp/jepa_eval_feature_cache"
    ns = os.environ.get("JEPA_EVAL_CACHE_NS", "").strip()
    if disk_dir and not ns:
        if ckpt_path:
            try:
                ns = "ckpt-" + _ckpt_sha256_short(ckpt_path)
            except Exception:
                disk_dir = ""
        else:
            disk_dir = ""
    if not disk_dir:
        return _FeatureCache(max_bytes=max_bytes, device=device)
    return _FeatureCache(max_bytes=max_bytes, disk_dir=disk_dir,
                         namespace=ns, device=device)


def _mask_cache_key(mask) -> str:
    if mask is None:
        return "clean"
    if torch.is_tensor(mask):
        shape = tuple(int(x) for x in mask.shape)
        if bool(mask.detach().all()):
            return f"all_true:{shape}:{mask.dtype}"
        raw = mask.detach().cpu().contiguous().to(torch.uint8).numpy().tobytes()
        return f"tensor:{shape}:{hashlib.sha256(raw).hexdigest()[:16]}"
    return f"obj:{mask!r}"[:80]


def _cached_image_feature(
    model,
    record: dict,
    cfg,
    image_loader: Callable[[dict], torch.Tensor] | None,
    device: torch.device,
    cache: _FeatureCache | None,
) -> tuple[torch.Tensor, torch.Tensor]:
    key = _image_cache_key(record, image_loader) if cache is not None else None
    if key is not None:
        hit = cache.get(key)
        if hit is not None:
            return hit
    img = _load_image_tensor(record, cfg, image_loader).to(device)
    z, valid = _image_feature(model, img)
    if cache is not None and key is not None:
        cache.put(key, (z, valid))
    return z, valid


def _cached_image_online(
    model,
    record: dict,
    cfg,
    image_loader: Callable[[dict], torch.Tensor] | None,
    device: torch.device,
    cache: _FeatureCache | None,
    mask=None,
    dtype=None,
    img: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """带可选 patch mask 的 image_online 缓存（按路径 + mask 内容 + dtype 键）。"""
    if dtype is None:
        try:
            dtype = next(model.image_online.parameters()).dtype
        except StopIteration:
            dtype = torch.float32
    key = None
    base = _image_cache_key(record, image_loader) if cache is not None else None
    if base is not None and isinstance(base, tuple) and base[0] == "path":
        if mask is None and dtype == torch.float32:
            key = base
        elif mask is None:
            key = ("path_dtype", base[1], str(dtype))
        else:
            mk = _mask_cache_key(mask)
            key = ("path_mask", base[1], mk, str(dtype))
    if key is not None:
        hit = cache.get(key)
        if hit is not None:
            return hit
    if img is None:
        img = _load_image_tensor(record, cfg, image_loader)
    img = img.to(device=device, dtype=dtype)
    if img.ndim == 3:
        img = img.unsqueeze(0)
    if mask is None:
        z, valid = model.image_online(img)
    else:
        z, valid = model.image_online(img, mask=mask)
    if cache is not None and key is not None:
        cache.put(key, (z, valid))
    return z, valid


def _text_cache_key(ids_row: torch.Tensor, pad_id: int, sem_row, dtype) -> tuple:
    row = ids_row.detach().cpu().contiguous().to(torch.int64)
    digest = hashlib.sha256(row.numpy().tobytes()).hexdigest()[:32]
    shape = tuple(int(x) for x in row.shape)
    mask_key = _mask_cache_key(sem_row)
    dt = torch.float32 if dtype is None else dtype
    if dt == torch.float32:
        return ("text", digest, shape, int(pad_id), mask_key)
    return ("text_dtype", digest, shape, int(pad_id), mask_key, str(dt))


def _cached_text_online(
    model,
    ids: torch.Tensor,
    pad_id: int,
    cache: _FeatureCache | None = None,
    semantic_mask=None,
    dtype=None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """按 token ids/semantic_mask/dtype 逐行缓存 text_online（支持跨 probe 复用）。"""
    if ids.dim() == 1:
        ids = ids.unsqueeze(0)
    bsz = int(ids.size(0))
    if semantic_mask is not None and semantic_mask.dim() == 1:
        semantic_mask = semantic_mask.unsqueeze(0)
    if (semantic_mask is not None and int(semantic_mask.size(0)) == 1
            and bsz > 1):
        semantic_mask = semantic_mask.expand(bsz, *semantic_mask.shape[1:])
    if dtype is None:
        try:
            dtype = next(model.text_online.parameters()).dtype
        except StopIteration:
            dtype = torch.float32
    z_rows: list[torch.Tensor | None] = [None] * bsz
    v_rows: list[torch.Tensor | None] = [None] * bsz
    keys: list[tuple | None] = [None] * bsz
    miss: list[int] = []
    for i in range(bsz):
        sm_i = None if semantic_mask is None else semantic_mask[i:i + 1]
        if cache is not None:
            key = _text_cache_key(ids[i:i + 1], pad_id, sm_i, dtype)
            keys[i] = key
            hit = cache.get(key)
            if hit is not None:
                z_rows[i] = hit[0].to(ids.device)
                v_rows[i] = hit[1].to(ids.device)
                continue
        miss.append(i)
    if miss:
        miss_ids = torch.cat([ids[i:i + 1] for i in miss], dim=0)
        miss_sm = (None if semantic_mask is None
                   else torch.cat([semantic_mask[i:i + 1] for i in miss], dim=0))
        if miss_sm is not None:
            miss_sm = miss_sm.to(ids.device)
        z_m, v_m = model.text_online(miss_ids, pad_id=pad_id,
                                     semantic_mask=miss_sm)
        for j, i in enumerate(miss):
            zi, vi = z_m[j:j + 1], v_m[j:j + 1]
            z_rows[i], v_rows[i] = zi, vi
            if cache is not None and keys[i] is not None:
                cache.put(keys[i], (zi, vi))
    return torch.cat(z_rows, dim=0), torch.cat(v_rows, dim=0)


def _expand_leading(t: torch.Tensor, bsz: int) -> torch.Tensor:
    if t.dim() == 1:
        t = t.unsqueeze(0)
    if int(t.size(0)) == 1 and bsz > 1:
        return t.expand(bsz, *t.shape[1:])
    return t


def _batched_position_logits(
    model,
    q_z: torch.Tensor,
    q_valid: torch.Tensor,
    src_stack: torch.Tensor,
    src_valid_stack: torch.Tensor,
    valid: torch.Tensor,
    pos_idx: torch.Tensor,
    *,
    decoder_source: bool,
) -> torch.Tensor:
    """Branch-batched reader+decoder 前向，仅在 target positions 上物化 head logits。

    backbone 仍按全序列运行（位置编码/attention 依赖上下文），但 head 与后续
    log_softmax 只作用于被评测的少量位置（典型 8–51 个），避免 ``[B,L,V]``
    全序列 logits 的显存与带宽；按 logits 字节预算分块以兼容大词表/长序列。
    """
    bsz = int(src_stack.size(0))
    q_b = _expand_leading(q_z, bsz)
    qv_b = _expand_leading(q_valid, bsz)
    valid_b = _expand_leading(valid, bsz)
    head = model.text_decoder.head
    vocab = int(getattr(head, "out_features", 0))
    pos_count = int(pos_idx.numel())
    per_row_bytes = max(1, pos_count) * max(1, vocab) * 4
    chunk = max(1, min(bsz, int(_POSITION_LOGIT_BUDGET // per_row_bytes)))
    outs: list[torch.Tensor] = []
    for start in range(0, bsz, chunk):
        end = min(bsz, start + chunk)
        src_c = src_stack[start:end]
        sv_c = src_valid_stack[start:end]
        z = model.txt_from_img(
            q_b[start:end], src_c, q_valid=qv_b[start:end], source_valid=sv_c)
        if decoder_source:
            h = model.text_decoder(
                z, valid=valid_b[start:end], return_logits=False,
                source=src_c, source_valid=sv_c)
        else:
            h = model.text_decoder(
                z, valid=valid_b[start:end], return_logits=False)
        h_pos = h[:, pos_idx, :]
        if pos_count == 0:
            outs.append(h_pos.new_zeros((end - start, 0, vocab)))
        else:
            outs.append(head(h_pos).float())
    return torch.cat(outs, dim=0)


def _evaluate_record(
    model,
    cfg,
    record: dict,
    *,
    declaration: dict,
    tokenizer,
    image_loader: Callable[[dict], torch.Tensor] | None,
    donor_record: dict | None,
    donor_image_loader: Callable[[dict], torch.Tensor] | None,
    seed: int,
    donor_policy: str,
    strata_input: dict | None = None,
    feature_cache: _FeatureCache | None = None,
) -> dict:
    rid = str(record.get("id", ""))
    input_key = str(declaration.get("input_set", ""))
    target_modality = str(declaration.get("target_modality", ""))
    errors: list[str] = []
    if input_key not in INPUT_SETS:
        return {"id": rid, "error": f"unknown input_set {input_key!r}", "record": record.get("id")}
    spec = INPUT_SETS[input_key]
    if target_modality and target_modality != spec["target_modality"]:
        errors.append(
            f"input_set {input_key} target_modality={spec['target_modality']} != declared {target_modality}"
        )
    for k in ("input_set", "target_modality", "target_distribution"):
        if k in record and k in declaration and record[k] is not None:
            rv, dv = record[k], declaration[k]
            if rv != dv:
                errors.append(f"record {k}={rv!r} != declaration {dv!r}")

    out: dict[str, Any] = {
        "id": rid,
        "input_set": input_key,
        "target_modality": spec["target_modality"],
        "input_set_match": not errors,
        "errors": errors,
        "strata": _record_strata(record),
        "A": None,
        "B": None,
        "C": None,
    }
    if errors:
        return out

    pad_id = _pad_id(tokenizer, record)
    mask_id = _mask_id(tokenizer, record)
    prev_train = getattr(model, "training", False)
    model.eval()
    with torch.no_grad():
      try:
        if input_key == "text_self":
            tokens = _text_tokens(record, tokenizer, int(cfg.text_len)).to(next(model.parameters()).device if any(True for _ in model.parameters()) else "cpu")
            valid = tokens != pad_id
            target_positions = _target_positions(record, valid)
            z_t, valid_t = _cached_text_online(
                model, tokens, pad_id, cache=feature_cache)
            logits = model.text_decoder(z_t, valid=valid)
            pred, ce = _top1_and_ce(logits, tokens, target_positions)
            out["A"] = {
                "path": "text_self",
                "self_text_ce": ce,
                "self_text_top1": _rate(
                    sum(1 for p, q in zip(target_positions, pred)
                        if int(tokens[0, p]) == int(q)), len(target_positions)),
                "target_positions": target_positions,
                "prediction": {"own": pred},
            }
        elif input_key == "image_self":
            img = _load_image_tensor(record, cfg, image_loader)
            device = (next(model.parameters()).device
                      if any(True for _ in model.parameters())
                      else torch.device("cpu"))
            img = img.to(device)
            img_z, valid_i = _cached_image_online(
                model, record, cfg, image_loader, device, feature_cache,
                mask=None, img=img)
            pred_img = model.image_decoder(img_z, valid=valid_i)
            mse = float(image_reconstruction_mse(cfg, pred_img, img).item())
            pixel_pred = denormalize_image(cfg, pred_img, clamp=True)
            pixel_mse = float(F.mse_loss(pixel_pred, img).item())
            out["A"] = {
                "path": "image_self",
                "self_image_mse": mse,
                "self_image_pixel_mse": pixel_mse,
            }
        elif input_key == "text_query+image_source":
            tokens = _text_tokens(record, tokenizer, int(cfg.text_len))
            valid = tokens != pad_id
            target_positions = _target_positions(record, valid)
            query = _query_tokens(record, tokenizer, int(cfg.text_len), target_positions, pad_id, mask_id)
            has_params = any(True for _ in model.parameters())
            device = next(model.parameters()).device if has_params else torch.device("cpu")
            tokens = tokens.to(device)
            valid = valid.to(device)
            query = query.to(device)
            q_z, q_valid = _cached_text_online(
                model, query, pad_id, cache=feature_cache)
            own_img_z, own_valid = _cached_image_feature(
                model, record, cfg, image_loader, device, feature_cache)
            # Precompute branch source features
            sources: dict[str, tuple[torch.Tensor | None, torch.Tensor | None]] = {
                "own": (own_img_z, own_valid),
                "shuffle": (
                    own_img_z[:, torch.randperm(own_img_z.size(1), generator=torch.Generator(device=own_img_z.device).manual_seed(int(seed) + len(rid)), device=own_img_z.device), :],
                    own_valid,
                ),
                "zero": (torch.zeros_like(own_img_z), own_valid),
                "query_only": (torch.zeros_like(own_img_z), torch.zeros_like(own_valid)),
                "donor": (None, None),
            }
            if donor_record is not None and donor_policy != "none":
                donor_img_z, donor_valid = _cached_image_feature(
                    model, donor_record, cfg, donor_image_loader, device, feature_cache)
                sources["donor"] = (donor_img_z, donor_valid)
            active = [b for b in BRANCHES
                      if sources.get(b, (None, None))[0] is not None]
            pos_idx = torch.tensor([int(p) for p in target_positions],
                                   dtype=torch.long, device=device)
            target_ids = tokens[0, pos_idx]
            target_ids_pos = target_ids.detach().cpu().tolist()
            ref_pos_ids = target_ids_pos
            pos_to_row = {int(p): i for i, p in enumerate(target_positions)}
            # C911：训练侧 `text_reconstruction_loss` 在 `decoder_source_cross_attn=True`
            # （或 `cross_text_source_access="append"`）时会把图像源 Z token 传给
            # `text_decoder`；评测侧此前漏传会让 decoder source cross-attn 整条旁路失效。
            _decoder_source_on = (
                bool(getattr(cfg, "decoder_source_cross_attn", False))
                or str(getattr(cfg, "cross_text_source_access", "off")) == "append"
            )
            pred_top1: dict[str, list[int]] = {}
            ce_by_branch: dict[str, float | None] = {}
            pos_logp_by_branch: dict[str, torch.Tensor] = {}
            if active:
                src_stack = torch.cat([sources[b][0] for b in active], dim=0)
                sv_stack = torch.cat([
                    sources[b][1].to(device=device, dtype=torch.bool)
                    for b in active
                ], dim=0)
                pos_logits_all = _batched_position_logits(
                    model, q_z, q_valid, src_stack, sv_stack, valid, pos_idx,
                    decoder_source=_decoder_source_on)
                for bi, branch in enumerate(active):
                    pos_logits_b = pos_logits_all[bi]
                    pred, ce = _top1_and_ce_pos(pos_logits_b, target_ids)
                    pred_top1[branch] = pred
                    ce_by_branch[branch] = ce
                    pos_logp_by_branch[branch] = (
                        F.log_softmax(pos_logits_b, dim=-1)
                        if pos_logits_b.size(0) > 0 else pos_logits_b
                    )
            span_metrics = _span_metrics(record, tokens, pred_top1, target_positions)
            own_ce = ce_by_branch.get("own")
            support_by_branch = {
                b: _support_role_metrics_from_pos(
                    record, pos_logp_by_branch[b], ref_pos_ids, pred_top1[b], pos_to_row)
                for b in active
            }
            branch_changes = {}
            for branch in BRANCHES:
                if branch == "own" or branch not in pred_top1:
                    continue
                ch = _change_metrics(record, tokens, pred_top1["own"], pred_top1[branch], target_positions)
                ch["ce_delta_vs_own"] = (
                    ce_by_branch.get(branch) - own_ce
                    if ce_by_branch.get(branch) is not None and own_ce is not None
                    else None
                )
                branch_changes[branch] = ch
            strata_out: dict[str, Any] = {}
            strata_source = None
            strata_thresholds = None
            if strata_input is not None:
                strata_source = strata_input.get("source")
                strata_thresholds = strata_input.get("thresholds")
                weights_row = strata_input.get("weights")
                strata_pos = _compute_strata_positions(
                    record, target_positions, weights_row, strata_thresholds
                )
                span_sets_tbl = {
                    int(p): _span_sets_at(
                        record, int(p), int(ref_pos_ids[pos_to_row[int(p)]]))
                    for p in target_positions
                }
                for sname, poslist in strata_pos.items():
                    branches_s: dict[str, Any] = {}
                    for branch in active:
                        branches_s[branch] = _stratum_branch_metrics_from_pos(
                            record, pos_logp_by_branch[branch], pos_to_row,
                            poslist, target_ids_pos, ref_pos_ids,
                            pred_top1[branch], span_sets_tbl)
                    strata_out[sname] = {
                        "n_positions": len(poslist),
                        "positions": poslist,
                        "branches": branches_s,
                    }
            out["B"] = {
                "masked_query": True,
                "target_positions": target_positions,
                "conditional_ce_diagnostic": own_ce,
                "spans": span_metrics,
                "support": support_by_branch.get("own"),
                "prediction": pred_top1,
            }
            out["C"] = {
                "branches": branch_changes,
                "support_by_branch": support_by_branch,
                "own_ce_diagnostic": own_ce,
                "query_only_ce_diagnostic": ce_by_branch.get("query_only"),
                "zero_ce_diagnostic": ce_by_branch.get("zero"),
                "shuffle_ce_diagnostic": ce_by_branch.get("shuffle"),
                "donor_ce_diagnostic": ce_by_branch.get("donor"),
                "source_span_change_agreement": {
                    b: m.get("change_agreement") for b, m in branch_changes.items()
                },
            }
            if strata_input is not None:
                out["C"]["strata"] = {
                    "source": strata_source,
                    "thresholds": strata_thresholds,
                    "strata": strata_out,
                }
        elif input_key == "image_query+text_source":
            img = _load_image_tensor(record, cfg, image_loader)
            src_tokens = _text_tokens(record, tokenizer, int(cfg.text_len), prefix="source_")
            if src_tokens is None:
                raise ValueError("missing source text tokens")
            device = next(model.parameters()).device if any(True for _ in model.parameters()) else img.device
            img = img.to(device)
            src_tokens = src_tokens.to(device)
            img_z, img_valid = _cached_image_online(
                model, record, cfg, image_loader, device, feature_cache,
                mask=None, img=img)
            src_z, src_valid = _cached_text_online(
                model, src_tokens, pad_id, cache=feature_cache)
            sources = {
                "own": (src_z, src_valid),
                "shuffle": (src_z[:, torch.randperm(src_z.size(1), generator=torch.Generator(device=src_z.device).manual_seed(int(seed) + len(rid)), device=src_z.device), :], src_valid),
                "zero": (torch.zeros_like(src_z), src_valid),
                "query_only": (torch.zeros_like(src_z), torch.zeros_like(src_valid)),
                "donor": None,
            }
            if donor_record is not None and donor_policy != "none":
                dt = _text_tokens(donor_record, tokenizer, int(cfg.text_len), prefix="source_")
                if dt is not None:
                    sources["donor"] = _cached_text_online(
                        model, dt.to(device), pad_id, cache=feature_cache)
            mse_by_branch = {}
            for branch, src in sources.items():
                if src is None:
                    continue
                z = model.img_from_txt(img_z, src[0], q_valid=img_valid, source_valid=src[1])
                pred_img = model.image_decoder(z, valid=img_valid)
                mse_by_branch[branch] = float(image_reconstruction_mse(cfg, pred_img, img).item())
            own_mse = mse_by_branch.get("own")
            out["B"] = {
                "conditional_ce_diagnostic": own_mse,
                "spans": {"present": False, "grounded_token_accuracy": None,
                          "grounded_span_exact_rate": None, "contradiction_rate": None,
                          "unsupported_novelty_rate": None},
            }
            out["C"] = {
                "branches": {b: {"mse_delta_vs_own": (v - own_mse if own_mse is not None else None),
                                 "mse": v}
                             for b, v in mse_by_branch.items() if b != "own"},
                "own_mse_diagnostic": own_mse,
                "mse_by_branch": mse_by_branch,
            }
      except Exception as exc:  # keep inference diagnostic instead of crashing one record
        tb = traceback.format_exc().splitlines()
        where = next((line.strip() for line in reversed(tb) if line.strip().startswith("File ")), "")
        out["errors"].append(f"{type(exc).__name__}: {exc}; {where}")
        out["input_set_match"] = False
      finally:
        if prev_train:
            model.train()
    return out


def _resolve_donors(records: list[dict], donor_policy: str) -> list[int | None]:
    n = len(records)
    by_id = {str(r.get("id", i)): i for i, r in enumerate(records)}
    out: list[int | None] = []
    for i, r in enumerate(records):
        if donor_policy == "none":
            out.append(None)
            continue
        di = r.get("donor_index")
        if di is not None and 0 <= int(di) < n:
            out.append(int(di))
            continue
        did = r.get("donor_id")
        if did is not None and str(did) in by_id and by_id[str(did)] != i:
            out.append(by_id[str(did)])
            continue
        if donor_policy == "next":
            candidates = [j for j in range(n) if j != i]
            out.append(candidates[0] if candidates else None)
        elif donor_policy == "prev":
            candidates = [j for j in range(n - 1, -1, -1) if j != i]
            out.append(candidates[0] if candidates else None)
        elif donor_policy == "cyclic":
            out.append((i + 1) % n if n > 1 else None)
        else:
            out.append(None)
    return out


def _summarize_records(records_out: list[dict], seed: int, bootstrap_reps: int) -> dict:
    def collect(path):
        vals = []
        for r in records_out:
            cur = r
            for key in path.split("."):
                cur = cur.get(key) if isinstance(cur, dict) else None
                if cur is None:
                    break
            vals.append(cur if _is_finite(cur) else None)
        return vals

    a_text_ce = collect("A.self_text_ce")
    a_image_mse = collect("A.self_image_mse")
    b_ground_acc = collect("B.spans.grounded_token_accuracy")
    b_contra = collect("B.spans.contradiction_rate")
    b_novel = collect("B.spans.unsupported_novelty_rate")
    b_ceil = collect("B.spans.grounded_span_exact_rate")
    summary: dict[str, Any] = {
        "n_records": len(records_out),
        "n_input_set_match": sum(1 for r in records_out if r.get("input_set_match")),
        "A": {
            "self_text_ce": _mean(a_text_ce),
            "self_image_mse": _mean(a_image_mse),
            "self_text_top1": _mean(collect("A.self_text_top1")),
            "available": any(v is not None for v in a_text_ce + a_image_mse),
        },
        "B": {
            "conditional_ce_diagnostic": _mean(collect("B.conditional_ce_diagnostic")),
            "grounded_token_accuracy": _mean(b_ground_acc),
            "grounded_token_precision": _mean(collect("B.spans.grounded_token_precision")),
            "grounded_span_exact_rate": _mean(b_ceil),
            "contradiction_rate": _mean(b_contra),
            "unsupported_novelty_rate": _mean(b_novel),
            "neutral_novelty_rate": _mean(collect("B.spans.neutral_novelty_rate")),
            "spans_present_records": sum(1 for r in records_out if (r.get("B") or {}).get("spans", {}).get("present")),
            "available": any(v is not None for v in b_ground_acc + b_ceil + b_contra + b_novel),
        },
        "C": {"available": any((r.get("C") or {}).get("branches") for r in records_out)},
    }
    c_pairs = {
        "donor.change_agreement": [],
        "donor.source_span_change_rate": [],
        "donor.query_context_change_rate": [],
        "donor.source_faithful_preference_rate": [],
        "shuffle.change_agreement": [],
        "zero.change_agreement": [],
        "query_only.change_agreement": [],
        "donor.ce_delta_vs_own": [],
        "zero.ce_delta_vs_own": [],
        "query_only.ce_delta_vs_own": [],
    }
    for r in records_out:
        br = (r.get("C") or {}).get("branches") or {}
        for branch in ("donor", "shuffle", "zero", "query_only"):
            m = br.get(branch)
            if not m:
                continue
            for key in ("change_agreement", "source_span_change_rate", "query_context_change_rate",
                        "source_faithful_preference_rate", "ce_delta_vs_own"):
                k = f"{branch}.{key}"
                if k in c_pairs:
                    v = m.get(key)
                    if _is_finite(v):
                        c_pairs[k].append(float(v))
    for branch in ("donor", "shuffle", "zero", "query_only"):
        m = collect(f"C.branches.{branch}.change_agreement")
        if any(v is not None for v in m):
            summary["C"][f"{branch}_change_agreement"] = _mean(m)
    for k, vals in c_pairs.items():
        if vals:
            summary["C"][k + "_mean"] = _mean(vals)
            summary["C"][k + "_paired_bootstrap_ci95"] = bootstrap_ci(vals, reps=bootstrap_reps, seed=seed)
    # Source-faithfulness v2: all v1 fields preserved; adds cluster bootstrap CI,
    # design effect / MDE80, subtype strata and balanced-weight diagnostics.
    support_summary: dict[str, Any] = {
        "contract": "source-faithfulness/v2",
        "roles": {},
        "clusters": {
            "n_records": len(records_out),
            "variant": len({_strata_label(r, "variant_id") for r in records_out}),
            "token_pair": len({_strata_label(r, "token_pair") for r in records_out}),
            "subtype": len({_strata_label(r, "subtype") for r in records_out}),
            "image": len({_strata_label(r, "image_id") for r in records_out}),
        },
    }
    support_metrics = (
        "allowed_logprob", "allowed_mass", "contradiction_logprob",
        "contradiction_mass", "support_log_odds", "exact_top1_supported_rate",
    )
    strata_metrics = (
        "support_log_odds", "allowed_mass", "contradiction_mass",
        "allowed_logprob", "contradiction_logprob",
    )
    weight_metrics = ("support_log_odds", "allowed_mass", "contradiction_mass")
    strata_summary: dict[str, Any] = {}
    weighting_summary: dict[str, Any] = {}
    for role in ("source_decidable", "query_context"):
        role_out: dict[str, Any] = {}
        strata_role: dict[str, Any] = {}
        weight_role: dict[str, Any] = {}
        for branch in ("donor", "shuffle", "zero", "query_only"):
            branch_stats: dict[str, Any] = {}
            for metric in support_metrics:
                own_vals: list[float] = []
                branch_vals: list[float] = []
                diffs: list[float] = []
                diff_variant: list[str] = []
                diff_token_pair: list[str] = []
                diff_subtype: list[str] = []
                per_subtype: dict[str, list[tuple[float, str, str]]] = {}
                own_subtype: dict[str, list[float]] = {}
                branch_subtype: dict[str, list[float]] = {}
                for r in records_out:
                    sb = (r.get("C") or {}).get("support_by_branch") or {}
                    own = ((sb.get("own") or {}).get("roles") or {}).get(role) or {}
                    other = ((sb.get(branch) or {}).get("roles") or {}).get(role) or {}
                    ov, bv = own.get(metric), other.get(metric)
                    if _is_finite(ov):
                        own_vals.append(float(ov))
                    if _is_finite(bv):
                        branch_vals.append(float(bv))
                    if _is_finite(ov) and _is_finite(bv):
                        d = float(ov) - float(bv)
                        diffs.append(d)
                        lv = _strata_label(r, "variant_id")
                        lp = _strata_label(r, "token_pair")
                        ls = _strata_label(r, "subtype")
                        diff_variant.append(lv)
                        diff_token_pair.append(lp)
                        diff_subtype.append(ls)
                        per_subtype.setdefault(ls, []).append((d, lv, lp))
                        own_subtype.setdefault(ls, []).append(float(ov))
                        branch_subtype.setdefault(ls, []).append(float(bv))
                if own_vals or branch_vals:
                    branch_stats[f"{metric}.own_mean"] = _mean(own_vals)
                    branch_stats[f"{metric}.{branch}_mean"] = _mean(branch_vals)
                    if diffs:
                        iid = bootstrap_ci(diffs, reps=bootstrap_reps, seed=seed)
                        branch_stats[f"{metric}.own_minus_{branch}"] = iid
                        vci = cluster_bootstrap_ci(diffs, diff_variant, reps=bootstrap_reps, seed=seed)
                        pci = cluster_bootstrap_ci(diffs, diff_token_pair, reps=bootstrap_reps, seed=seed)
                        branch_stats[f"{metric}.own_minus_{branch}_cluster"] = {
                            "variant": _cluster_summary(vci, iid),
                            "token_pair": _cluster_summary(pci, iid),
                        }
                        if metric in weight_metrics:
                            weight_role.setdefault(branch, {})[metric] = {
                                "record_weighted": _mean(diffs),
                                "variant_balanced": cluster_balanced_mean(diffs, diff_variant),
                                "token_pair_balanced": cluster_balanced_mean(diffs, diff_token_pair),
                                "subtype_balanced": cluster_balanced_mean(diffs, diff_subtype),
                            }
                        if role == "source_decidable" and metric in strata_metrics:
                            st_out: dict[str, Any] = {}
                            for subtype in sorted(per_subtype):
                                items = per_subtype[subtype]
                                vals_s = [x[0] for x in items]
                                labs_v = [x[1] for x in items]
                                labs_p = [x[2] for x in items]
                                iid_s = bootstrap_ci(vals_s, reps=bootstrap_reps, seed=seed)
                                vci_s = cluster_bootstrap_ci(vals_s, labs_v, reps=bootstrap_reps, seed=seed)
                                pci_s = cluster_bootstrap_ci(vals_s, labs_p, reps=bootstrap_reps, seed=seed)
                                st_out[subtype] = {
                                    "n": len(vals_s),
                                    "clusters_variant": len(set(labs_v)),
                                    "clusters_token_pair": len(set(labs_p)),
                                    "own_mean": _mean(own_subtype.get(subtype, [])),
                                    f"{branch}_mean": _mean(branch_subtype.get(subtype, [])),
                                    f"own_minus_{branch}": iid_s,
                                    f"own_minus_{branch}_cluster": {
                                        "variant": _cluster_summary(vci_s, iid_s),
                                        "token_pair": _cluster_summary(pci_s, iid_s),
                                    },
                                }
                            if st_out:
                                strata_role.setdefault(branch, {})[metric] = st_out
            if branch_stats:
                role_out[branch] = branch_stats
        if role_out:
            support_summary["roles"][role] = role_out
        if strata_role:
            strata_summary[role] = strata_role
        if weight_role:
            weighting_summary[role] = weight_role
    if support_summary["roles"]:
        if strata_summary:
            support_summary["strata"] = strata_summary
        if weighting_summary:
            support_summary["weighting"] = weighting_summary
        summary["C"]["support_faithfulness"] = support_summary
    pred_summary = _summarize_predictability_strata(records_out, seed, bootstrap_reps)
    if pred_summary["strata"]:
        summary["C"]["predictability_strata"] = pred_summary
    return summary


def evaluate_records(
    model,
    cfg,
    records: list[dict],
    declaration: dict,
    *,
    tokenizer=None,
    image_loader: Callable[[dict], torch.Tensor] | None = None,
    donor_policy: str = "cyclic",
    seed: int = 42,
    bootstrap_reps: int = 1000,
    predictability: dict | None = None,
    feature_cache: _FeatureCache | None = None,
) -> dict:
    """Evaluate records in memory; returns JSON-serializable report without model edits.

    predictability: optional dict with weights_by_id (id -> {positions,p_cross,p_same})
    and thresholds; if omitted, strata fall back to span roles.
    feature_cache: optional shared image-feature cache（同一 model/cfg/loader 内复用）。
    """
    model.eval()
    if feature_cache is None:
        feature_cache = _FeatureCache()
    donors = _resolve_donors(records, donor_policy)
    pred_norm = _normalize_predictability(predictability)
    out_records = []
    for i, record in enumerate(records):
        donor = records[donors[i]] if donors[i] is not None else None
        strata_input: dict[str, Any]
        if pred_norm is not None:
            rid = str(record.get("id", ""))
            wrow = pred_norm["weights_by_id"].get(rid)
            if wrow is None and isinstance(record.get("predictability"), dict):
                wrow = record["predictability"]
            if wrow is None:
                raise ValueError(f"predictability weights missing for record id={rid!r}")
            strata_input = {
                "weights": wrow,
                "thresholds": pred_norm["thresholds"],
                "source": pred_norm["source"],
            }
        else:
            strata_input = {
                "weights": None,
                "thresholds": dict(DEFAULT_PREDICTABILITY_THRESHOLDS),
                "source": "roles_fallback",
            }
        out_records.append(_evaluate_record(
            model, cfg, record,
            declaration=declaration,
            tokenizer=tokenizer,
            image_loader=image_loader,
            donor_record=donor,
            donor_image_loader=image_loader,
            seed=seed + i,
            donor_policy=donor_policy,
            strata_input=strata_input,
            feature_cache=feature_cache,
        ))
    summary = _summarize_records(out_records, seed=seed, bootstrap_reps=bootstrap_reps)
    summary["input_set_match_all"] = bool(out_records) and all(r.get("input_set_match") for r in out_records)
    return {
        "schema": SCHEMA,
        "declaration": dict(declaration),
        "boundary": boundary_contract(),
        "summary": summary,
        "records": out_records,
    }


def _cell_predictability(mapping: dict | None, cell: str) -> dict | None:
    if mapping is None:
        return None
    if "weights_by_id" in mapping:
        return mapping
    if cell in mapping:
        return mapping[cell]
    for alias in CONDITION_CELL_ALIASES[cell]:
        if alias in mapping:
            return mapping[alias]
    return None


def evaluate_condition_matrix(
    model,
    cfg,
    cells: dict[str, list[dict]],
    declaration: dict,
    *,
    tokenizer=None,
    image_loader: Callable[[dict], torch.Tensor] | None = None,
    donor_policy: str = "cyclic",
    seed: int = 42,
    bootstrap_reps: int = 1000,
    predictability: dict | None = None,
    predictability_by_cell: dict | None = None,
    rho: float = 0.8,
    feature_cache: _FeatureCache | None = None,
) -> dict:
    """Evaluate the 2x2 condition matrix (CM-NP/CM-P/CV-NP/CV-P) and P1/P2/G1 endpoints.

    The four cells must share record ids in the same order. `predictability_by_cell`
    maps cell -> weights dict (see evaluate_records); a single weights dict is applied
    to every cell only if passed as `predictability`. Without weights, strata fall
    back to span roles.
    """
    canonical = _canonical_condition_cells(cells)
    if str(declaration.get("input_set", "")) != "text_query+image_source":
        raise ValueError("condition matrix requires input_set=text_query+image_source")
    cell_reports: dict[str, dict] = {}
    if feature_cache is None:
        feature_cache = _FeatureCache()
    for cell in CONDITION_CELLS:
        pred = _cell_predictability(predictability_by_cell, cell)
        if pred is None:
            pred = predictability
        cell_reports[cell] = evaluate_records(
            model, cfg, canonical[cell], declaration,
            tokenizer=tokenizer, image_loader=image_loader,
            donor_policy=donor_policy, seed=seed,
            bootstrap_reps=bootstrap_reps, predictability=pred,
            feature_cache=feature_cache,
        )
    endpoints: dict[str, dict] = {}
    strata_sources: dict[str, str | None] = {}
    thresholds_by_cell: dict[str, dict | None] = {}
    for cell in CONDITION_CELLS:
        pred_summary = cell_reports[cell]["summary"].get("C", {}).get("predictability_strata") or {}
        strata_sources[cell] = pred_summary.get("strata_source")
        thresholds_by_cell[cell] = pred_summary.get("thresholds")
        endpoints[cell] = {
            sname: ((pred_summary.get("strata") or {}).get(sname) or {}).get("endpoints", {})
            for sname in PREDICTABILITY_STRATA
        }

    def _mean(cell: str, stratum: str, key: str) -> float | None:
        ep = (endpoints.get(cell, {}).get(stratum, {}) or {}).get(key) or {}
        val = ep.get("mean")
        return float(val) if _is_finite(val) else None

    def _ratio(num: float | None, den: float | None) -> float | None:
        if num is None or den is None or abs(den) <= 1e-12:
            return None
        return float(num) / float(den)

    ratio_keys = {}
    for key in ("P1_dspec_ce", "P1_dspec_support"):
        ratio_keys[f"{key}_prompt"] = _ratio(
            _mean("CV-P", "shared", key), _mean("CM-P", "shared", key)
        )
        ratio_keys[f"{key}_noprompt"] = _ratio(
            _mean("CV-NP", "shared", key), _mean("CM-NP", "shared", key)
        )
    dprior_positive: dict[str, dict[str, bool]] = {}
    for cell in CONDITION_CELLS:
        ce = _mean(cell, "shared", "P2_dprior_ce")
        sup = _mean(cell, "shared", "P2_dprior_support")
        dprior_positive[cell] = {
            "P2_dprior_ce_positive": bool(ce is not None and ce > 0.0),
            "P2_dprior_support_positive": bool(sup is not None and sup > 0.0),
        }
    ratios_ok = all(v is not None and v >= float(rho) for v in ratio_keys.values())
    all_prior_ce_positive = all(v["P2_dprior_ce_positive"] for v in dprior_positive.values())
    all_prior_support_positive = all(v["P2_dprior_support_positive"] for v in dprior_positive.values())
    g1 = {
        "rho": float(rho),
        "ratios": ratio_keys,
        "all_cells_dprior_positive": dprior_positive,
        "ratios_ok": bool(ratios_ok),
        "all_prior_ce_positive": bool(all_prior_ce_positive),
        "all_prior_support_positive": bool(all_prior_support_positive),
        "pass": bool(ratios_ok and all_prior_ce_positive and all_prior_support_positive),
    }
    cm = {
        "contract": PREDICTABILITY_GATE_CONTRACT,
        "cells": {
            cell: {
                "n_records": cell_reports[cell]["summary"].get("n_records"),
                "n_input_set_match": cell_reports[cell]["summary"].get("n_input_set_match"),
                "strata_source": strata_sources[cell],
                "thresholds": thresholds_by_cell[cell],
                "summary": cell_reports[cell]["summary"],
            }
            for cell in CONDITION_CELLS
        },
        "endpoints": endpoints,
        "guards": {"G1_context_shortcut": g1},
        "strata_source_consistent": len(set(strata_sources.values())) <= 1,
    }
    return {
        "schema": SCHEMA,
        "declaration": dict(declaration),
        "boundary": boundary_contract(),
        "condition_matrix": cm,
        "summary": {"condition_matrix": cm},
        "cells": cell_reports,
    }


def evaluate_windows(
    model,
    cfg,
    records: list[dict],
    declaration: dict,
    *,
    tokenizer=None,
    image_loader=None,
    donor_policy: str = "cyclic",
    seed: int = 42,
    bootstrap_reps: int = 1000,
    window_skips: list[int] | None = None,
    window_size: int | None = None,
    predictability: dict | None = None,
    feature_cache: _FeatureCache | None = None,
) -> dict:
    skips = list(window_skips) if window_skips else [0]
    reports = []
    if feature_cache is None:
        feature_cache = _FeatureCache()
    for skip in skips:
        skip = max(0, int(skip))
        if window_size and int(window_size) > 0:
            subset = records[skip: skip + int(window_size)]
        else:
            subset = records[skip:]
        rep = evaluate_records(
            model, cfg, subset, declaration,
            tokenizer=tokenizer, image_loader=image_loader,
            donor_policy=donor_policy, seed=seed + skip,
            bootstrap_reps=bootstrap_reps, predictability=predictability,
            feature_cache=feature_cache,
        )
        reports.append({"skip": skip, "window_size": window_size, **rep})
    # pooled records across windows (deduplicate by window index when overlapping)
    seen = set()
    pooled = []
    for rep in reports:
        for r in rep["records"]:
            key = r.get("id")
            if key is not None and key in seen:
                continue
            if key is not None:
                seen.add(key)
            pooled.append(r)
    summary = _summarize_records(pooled, seed=seed, bootstrap_reps=bootstrap_reps)
    summary["input_set_match_all"] = bool(pooled) and all(r.get("input_set_match") for r in pooled)
    return {
        "schema": SCHEMA,
        "declaration": dict(declaration),
        "boundary": boundary_contract(),
        "windows": reports,
        "summary": summary,
        "records": pooled,
    }


def load_records(path: str | Path) -> tuple[list[dict], dict]:
    p = Path(path)
    text = p.read_text(encoding="utf-8")
    if p.suffix.lower() == ".jsonl":
        records = [json.loads(line) for line in text.splitlines() if line.strip()]
        meta = {"format": "jsonl"}
    else:
        data = json.loads(text)
        if isinstance(data, list):
            records = data
            meta = {"format": "json_list"}
        elif isinstance(data, dict) and isinstance(data.get("records"), list):
            records = data["records"]
            meta = {k: v for k, v in data.items() if k != "records"}
        else:
            raise ValueError("records JSON must be a list, JSONL, or {records:[...]}")
    return records, meta


def make_cli_image_loader(cfg):
    def load(record: dict) -> torch.Tensor:
        from PIL import Image
        from data_prepare.hf_datasets import image_transform

        path = record.get("image_path", record.get("image"))
        if not isinstance(path, str):
            raise ValueError(f"record {record.get('id')} missing image_path/image filename")
        with Image.open(path) as im:
            im = im.convert("RGB")
            arr = image_transform(im, int(cfg.image_size), train=False)
        if not torch.is_tensor(arr):
            arr = torch.as_tensor(arr)
        if arr.ndim == 3:
            arr = arr.unsqueeze(0)
        return arr.float()
    # 标注：同一 image_path 的变换是确定性的，可安全按路径缓存 image_online 特征。
    load.deterministic_cacheable = True
    return load


def _thresholds_from_args(args) -> dict:
    return {
        "tau_hi_shared": float(getattr(args, "tau_hi_shared", DEFAULT_PREDICTABILITY_THRESHOLDS["tau_hi_shared"])),
        "tau_lo": float(getattr(args, "tau_lo", DEFAULT_PREDICTABILITY_THRESHOLDS["tau_lo"])),
        "tau_hi_private": float(getattr(args, "tau_hi_private", DEFAULT_PREDICTABILITY_THRESHOLDS["tau_hi_private"])),
    }


def _finalize_cli_output(args, out: dict) -> dict:
    if args.gates_json:
        gates_spec = json.loads(Path(args.gates_json).read_text(encoding="utf-8"))
        out["frozen"]["gates_sha256"] = file_sha256(args.gates_json)
        out["gates"] = evaluate_gates(out["summary"], gates_spec)
        out["gates_protocol"] = gates_spec.get("protocol") if isinstance(gates_spec, dict) else None
    else:
        out["gates"] = []
    traj_json = getattr(args, "trajectory_json", "")
    if traj_json:
        traj_spec = json.loads(Path(args.trajectory_spec_json).read_text(encoding="utf-8")) if getattr(args, "trajectory_spec_json", "") else None
        out["trajectory_guard"] = evaluate_trajectory_guard(json.loads(Path(traj_json).read_text(encoding="utf-8")), traj_spec)
        out["frozen"]["trajectory_sha256"] = file_sha256(traj_json)
    if args.out:
        Path(args.out).write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    return out


def _run_condition_matrix_cli(args) -> dict:
    from dev.common.ckpt import build_model, load_blob

    if not args.ckpt:
        raise SystemExit("--ckpt required for condition matrix")
    if str(args.input_set) != "text_query+image_source":
        raise SystemExit("condition matrix requires --input-set text_query+image_source")
    cell_files = _resolve_condition_cell_files(args.condition_matrix_dir)
    cells: dict[str, list[dict]] = {}
    metas: dict[str, dict] = {}
    for cell, path in cell_files.items():
        rows, meta = load_records(path)
        cells[cell] = rows
        metas[cell] = meta
    declaration = {
        "input_set": args.input_set,
        "target_modality": args.target_modality,
        "target_distribution": args.target_distribution,
        "manifest": args.manifest or f"condition_matrix:{args.condition_matrix_dir}",
        "split": args.split,
        "tokenizer": args.tokenizer,
        "precision": args.precision,
        "decoder_valid": "declared in model forward; target positions from manifest/--target-positions",
        "seed": int(args.seed),
        "donor_policy": args.donor_policy,
        "condition_cells": {
            cell: {"path": str(path), "sha256": file_sha256(path), "n_records": len(cells[cell])}
            for cell, path in cell_files.items()
        },
    }
    for cell, meta in metas.items():
        for key in ("input_set", "target_modality", "target_distribution"):
            if key in meta and meta[key] is not None and meta[key] != declaration.get(key):
                raise SystemExit(
                    f"declaration mismatch in cell {cell}: manifest {key}={meta[key]!r} "
                    f"vs CLI {declaration.get(key)!r}"
                )
    thresholds = _thresholds_from_args(args)
    pred_by_cell: dict[str, dict] = {}
    pred_dir = str(getattr(args, "predictability_manifest_dir", "") or "")
    pred_file = str(getattr(args, "predictability_manifest", "") or "")
    if pred_dir:
        pred_files = _resolve_condition_cell_files(pred_dir)
        for cell, path in pred_files.items():
            pred_by_cell[cell] = load_predictability_manifest(path, thresholds)
    elif pred_file:
        raise SystemExit(
            "condition matrix with predictability weights requires --predictability-manifest-dir "
            "(per-cell token positions differ across prompt/no-prompt cells)"
        )
    blob = load_blob(args.ckpt)
    cfg, tok, model = build_model(blob, args.device, disable_gauge=bool(args.disable_gauge))
    image_loader = make_cli_image_loader(cfg)
    feature_cache = make_eval_feature_cache(args.ckpt, device=args.device)
    out = evaluate_condition_matrix(
        model, cfg, cells, declaration,
        tokenizer=tok,
        image_loader=image_loader,
        donor_policy=args.donor_policy,
        seed=int(args.seed),
        bootstrap_reps=int(args.bootstrap_reps),
        predictability_by_cell=pred_by_cell or None,
        rho=float(getattr(args, "rho", 0.8)),
        feature_cache=feature_cache,
    )
    out["frozen"] = {
        "protocol_schema": SCHEMA,
        "script_sha256": file_sha256(__file__),
        "declaration_sha256": _sha256_bytes(json.dumps(declaration, sort_keys=True, ensure_ascii=False).encode()),
        "condition_cell_sha256": {cell: file_sha256(p) for cell, p in cell_files.items()},
        "predictability_sha256": {
            cell: pred["sha256"] for cell, pred in pred_by_cell.items() if pred.get("sha256")
        },
    }
    return _finalize_cli_output(args, out)


def run_cli(args) -> dict:
    from dev.common.ckpt import build_model, load_blob, restore_tok

    if getattr(args, "self_test", False):
        return _self_test()
    if getattr(args, "condition_matrix_dir", ""):
        return _run_condition_matrix_cli(args)
    if not args.ckpt:
        raise SystemExit("--ckpt required unless --self-test")
    if not args.records:
        raise SystemExit("--records required unless --self-test")
    records, meta = load_records(args.records)
    declaration = {
        "input_set": args.input_set,
        "target_modality": args.target_modality,
        "target_distribution": args.target_distribution,
        "manifest": args.manifest or meta.get("manifest"),
        "split": args.split or meta.get("split"),
        "tokenizer": args.tokenizer or meta.get("tokenizer"),
        "precision": args.precision,
        "decoder_valid": "declared in model forward; target positions from manifest/--target-positions",
        "seed": int(args.seed),
        "window_skips": list(args.window_skips or [0]),
        "window_size": args.window_size,
        "donor_policy": args.donor_policy,
    }
    for key, value in meta.items():
        if key in declaration and value is not None:
            if key in ("input_set", "target_modality", "target_distribution") and value != declaration.get(key):
                raise SystemExit(
                    f"declaration mismatch: manifest {key}={value!r} vs CLI {declaration.get(key)!r}"
                )
    blob = load_blob(args.ckpt)
    cfg, tok, model = build_model(blob, args.device, disable_gauge=bool(args.disable_gauge))
    image_loader = make_cli_image_loader(cfg)
    predictability = None
    pred_file = str(getattr(args, "predictability_manifest", "") or "")
    if pred_file:
        predictability = load_predictability_manifest(pred_file, _thresholds_from_args(args))
    out = evaluate_windows(
        model, cfg, records, declaration,
        tokenizer=tok,
        image_loader=image_loader,
        donor_policy=args.donor_policy,
        seed=int(args.seed),
        bootstrap_reps=int(args.bootstrap_reps),
        window_skips=list(args.window_skips or [0]),
        window_size=args.window_size,
        predictability=predictability,
        feature_cache=make_eval_feature_cache(args.ckpt, device=args.device),
    )
    out["frozen"] = {
        "protocol_schema": SCHEMA,
        "script_sha256": file_sha256(__file__),
        "records_sha256": file_sha256(args.records),
        "declaration_sha256": _sha256_bytes(json.dumps(declaration, sort_keys=True, ensure_ascii=False).encode()),
    }
    if predictability is not None and predictability.get("sha256"):
        out["frozen"]["predictability_sha256"] = predictability["sha256"]
    return _finalize_cli_output(args, out)


def _self_test() -> dict:
    """CPU tiny-model integration test for A/B/C metrics and mismatch boundary."""
    from dev.common.ckpt import build_preset_model

    cfg, model = build_preset_model("tiny", vocab_size=32, device="cpu", seed=7)
    image_loader = lambda r: r["_img"]
    tokens = [1, 2, 3, 4, 0]
    target_pos = [1, 2, 3]
    spans = [
        {"name": "source_attr", "positions": [1, 2], "role": "source_decidable",
         "allowed_token_ids": [2, 3], "contradiction_token_ids": [9]},
        {"name": "context", "positions": [3], "role": "query_context",
         "allowed_token_ids": [4]},
        {"name": "open", "positions": [4], "role": "undetermined", "novelty_allowed": True},
    ]
    records = [
        {"id": "a", "variant_id": "variant_a", "subtype": "color",
         "tokens": tokens, "target_positions": target_pos, "spans": spans,
         "_img": torch.rand(1, 3, 32, 32, generator=torch.Generator().manual_seed(1))},
        {"id": "b", "variant_id": "variant_b", "subtype": "object",
         "tokens": tokens, "target_positions": target_pos, "spans": spans,
         "_img": torch.rand(1, 3, 32, 32, generator=torch.Generator().manual_seed(2))},
    ]
    w_loader = lambda r: r["_img"]
    decl_a = {"input_set": "text_self", "target_modality": "text",
              "target_distribution": "observed_sample_self"}
    ra = evaluate_records(model, cfg, records, decl_a, tokenizer=None, image_loader=w_loader,
                          donor_policy="cyclic", seed=0, bootstrap_reps=20)
    decl_i = {"input_set": "image_self", "target_modality": "image",
              "target_distribution": "observed_sample_self"}
    ri = evaluate_records(model, cfg, records, decl_i, tokenizer=None, image_loader=w_loader,
                          donor_policy="none", seed=0, bootstrap_reps=20)
    decl_c = {"input_set": "text_query+image_source", "target_modality": "text",
              "target_distribution": "multimodal_conditional_controlled"}
    rc = evaluate_windows(model, cfg, records, decl_c, tokenizer=None, image_loader=w_loader,
                          donor_policy="cyclic", seed=0, bootstrap_reps=20,
                          window_skips=[0, 1], window_size=1)
    rd = evaluate_records(model, cfg, records, decl_c, tokenizer=None, image_loader=w_loader,
                          donor_policy="cyclic", seed=0, bootstrap_reps=20)
    # exact B span metric checks: contradiction denominator = all positions carrying
    # contradiction sets; contradiction hits still count as grounded positions but not supported.
    span_record = {
        "id": "span_unit",
        "spans": [{
            "role": "source_decidable",
            "positions": [1, 2],
            "allowed_by_position": {"1": [11], "2": [22]},
            "contradiction_by_position": {"1": [99], "2": [99]},
            "grounded": True,
            "novelty_allowed": False,
        }],
    }
    span_tokens = torch.tensor([[0, 11, 22, 0]])
    b_perfect = _span_metrics(span_record, span_tokens, {"own": [11, 22]}, [1, 2])
    b_half = _span_metrics(span_record, span_tokens, {"own": [99, 22]}, [1, 2])
    b_all = _span_metrics(span_record, span_tokens, {"own": [99, 99]}, [1, 2])
    toy_logits = torch.full((1, 4, 128), -100.0)
    toy_logits[0, 1, 11] = 3.0
    toy_logits[0, 1, 99] = 1.0
    toy_logits[0, 2, 22] = 2.0
    toy_logits[0, 2, 99] = 1.0
    sup = _support_role_metrics(span_record, toy_logits, span_tokens, [1, 2])
    sup_src = sup["roles"].get("source_decidable", {})
    # mismatch: declaring image_self while records are text-only must flag mismatch, not crash silently
    decl_bad = {"input_set": "image_self", "target_modality": "text",
                "target_distribution": "observed_sample_self"}
    rbad = evaluate_records(model, cfg, records[:1], decl_bad, tokenizer=None,
                            image_loader=w_loader, donor_policy="none", seed=0, bootstrap_reps=20)
    # Predictability strata unit checks (weights + fallback; zero vs query_only distinction).
    strata_record = {
        "id": "strata_unit",
        "spans": [
            {"role": "source_decidable", "positions": [1, 2]},
            {"role": "query_context", "positions": [3]},
            {"role": "undetermined", "positions": [4]},
        ],
    }
    strata_weights = {
        "positions": [1, 2, 3, 4],
        "p_cross": [0.2, 0.01, 0.0, 0.0],
        "p_same": [0.0, 0.0, 0.05, 0.0],
    }
    strata_pos = _compute_strata_positions(strata_record, [1, 2, 3, 4], strata_weights,
                                           DEFAULT_PREDICTABILITY_THRESHOLDS)
    fallback_pos = _compute_strata_positions(strata_record, [1, 2, 3, 4], None,
                                             DEFAULT_PREDICTABILITY_THRESHOLDS)
    pred_records = []
    for i, (img, own_ce, don_ce, zero_ce, qo_ce) in enumerate([
            ("img0", 1.0, 2.0, 1.5, 10.0),
            ("img1", 2.0, 3.0, 2.5, 11.0),
            ("img2", 1.5, 2.5, 2.0, 12.0)]):
        pred_records.append({
            "id": f"p{i}",
            "strata": {"image_id": img},
            "C": {"strata": {
                "source": "predictability_weights",
                "thresholds": DEFAULT_PREDICTABILITY_THRESHOLDS,
                "strata": {"shared": {
                    "n_positions": 1,
                    "branches": {
                        "own": {"ce": own_ce, "support_log_odds": 1.0},
                        "donor": {"ce": don_ce, "support_log_odds": 0.0},
                        "zero": {"ce": zero_ce, "support_log_odds": 0.2},
                        "query_only": {"ce": qo_ce, "support_log_odds": 0.3},
                    },
                }},
            }},
        })
    pred_summary = _summarize_predictability_strata(pred_records, 0, 20)
    pred_shared = pred_summary["strata"]["shared"]["endpoints"]
    # Condition matrix tiny-model integration with weighted strata.
    pred_map = {
        "weights_by_id": {
            "a": {**strata_weights, "positions": [1, 2, 3], "p_cross": [0.2, 0.01, 0.0],
                  "p_same": [0.0, 0.0, 0.05]},
            "b": {**strata_weights, "positions": [1, 2, 3], "p_cross": [0.2, 0.01, 0.0],
                  "p_same": [0.0, 0.0, 0.05]},
        },
        "thresholds": DEFAULT_PREDICTABILITY_THRESHOLDS,
    }
    cm = evaluate_condition_matrix(
        model, cfg,
        {"CM-NP": records, "CM-P": records, "CV-NP": records, "CV-P": records},
        decl_c, tokenizer=None, image_loader=w_loader, donor_policy="cyclic",
        seed=0, bootstrap_reps=20, predictability=pred_map, rho=0.8,
    )
    cm_summary = cm["summary"]["condition_matrix"]
    cm_ep = cm_summary["endpoints"]["CM-P"]
    checks = {
        "a_text_available": ra["summary"]["A"]["available"] and ra["summary"]["A"]["self_text_ce"] is not None,
        "a_image_available": ri["summary"]["A"]["available"] and ri["summary"]["A"]["self_image_mse"] is not None,
        "b_available": rc["summary"]["B"]["available"] or any((r.get("B") or {}).get("spans", {}).get("present") for r in rc["records"]),
        "c_available": bool(rc["summary"]["C"]["available"])
        and any((r.get("C") or {}).get("branches") for r in rc["records"]),
        "c_donor_branch_available": all(
            (r.get("C") or {}).get("branches", {}).get("donor") is not None for r in rd["records"]
        ),
        "windows_two": len(rc["windows"]) == 2,
        "mismatch_detected": not rbad["summary"]["input_set_match_all"],
        "b_contradiction_denominator_zero_rate": (
            b_perfect["contradiction_rate"] == 0.0
            and b_perfect["counts"]["contradiction_positions"] == 2
            and b_perfect["counts"]["contradictions"] == 0
            and b_perfect["grounded_token_accuracy"] == 1.0
            and b_perfect["grounded_span_exact_rate"] == 1.0
        ),
        "b_contradiction_hit_mixed_rate": (
            b_half["contradiction_rate"] == 0.5
            and b_half["counts"]["contradiction_positions"] == 2
            and b_half["counts"]["contradictions"] == 1
            and b_half["counts"]["grounded_positions"] == 2
            and b_half["grounded_token_accuracy"] == 0.5
            and b_half["grounded_span_exact_rate"] == 0.0
        ),
        "b_contradiction_all_hit_rate": (
            b_all["contradiction_rate"] == 1.0
            and b_all["counts"]["contradiction_positions"] == 2
            and b_all["counts"]["contradictions"] == 2
            and b_all["counts"]["grounded_positions"] == 2
            and b_all["grounded_token_accuracy"] == 0.0
        ),
        "b_support_log_odds_unit": (
            sup_src.get("positions") == 2
            and sup_src.get("margin_positions") == 2
            and abs(float(sup_src.get("support_log_odds")) - 1.5) < 1e-6
            and float(sup_src.get("allowed_mass", 0.0)) > 0.0
            and float(sup_src.get("contradiction_mass", 0.0)) > 0.0
        ),
        "c_support_faithfulness_available": (
            rc["summary"].get("C", {}).get("support_faithfulness", {}).get("contract")
            == "source-faithfulness/v2"
            and "source_decidable" in rc["summary"]["C"]["support_faithfulness"]["roles"]
            and "shuffle" in rc["summary"]["C"]["support_faithfulness"]["roles"]["source_decidable"]
        ),
        "c_support_faithfulness_v2_cluster": (
            "support_log_odds.own_minus_donor_cluster"
            in rd["summary"]["C"]["support_faithfulness"]["roles"]["source_decidable"]["donor"]
            and rd["summary"]["C"]["support_faithfulness"]["roles"]["source_decidable"]["donor"][
                "support_log_odds.own_minus_donor_cluster"
            ]["variant"]["clusters"] == 2
            and rd["summary"]["C"]["support_faithfulness"]["roles"]["source_decidable"]["donor"][
                "support_log_odds.own_minus_donor_cluster"
            ]["variant"]["mde80"] is not None
        ),
        "c_support_faithfulness_v2_strata_weighting": (
            set(rd["summary"]["C"]["support_faithfulness"].get("strata", {}).get("source_decidable", {})
                .get("donor", {}).get("support_log_odds", {})) == {"color", "object"}
            and "weighting" in rd["summary"]["C"]["support_faithfulness"]
            and rd["summary"]["C"]["support_faithfulness"]["weighting"]["source_decidable"]["donor"]
            ["support_log_odds"]["record_weighted"] is not None
        ),
        "cluster_bootstrap_balanced_mean_unit": (
            abs(cluster_balanced_mean([10.0, 10.0, 1.0], ["a", "a", "b"]) - 5.5) < 1e-9
            and cluster_bootstrap_ci([10.0, 10.0, 1.0], ["a", "a", "b"], reps=20, seed=0)["clusters"] == 2
        ),
        "boundary_source_faithfulness_contract": (
            ra["boundary"].get("source_faithfulness_contract") == "source-faithfulness/v2"
            and ra["boundary"].get("predictability_gate_contract") == PREDICTABILITY_GATE_CONTRACT
            and ra["boundary"].get("architecture_2_6_multimodal_exact_token_is_diagnostic") is True
            and all(k in ra["boundary"].get("metric_definitions", {})
                    for k in ("cluster_bootstrap_ci95", "design_effect", "mde80", "strata", "balanced_means",
                              "predictability_strata", "P1_dspec", "P2_dprior", "condition_matrix"))
        ),
        "predictability_strata_thresholds": (
            strata_pos == {"shared": [1], "private": [3], "resid": [4]}
            and fallback_pos == {"shared": [1, 2], "private": [3], "resid": [4]}
        ),
        "predictability_endpoints_zero_vs_query_only": (
            abs(pred_shared["P1_dspec_ce"]["mean"] - 1.0) < 1e-9
            and abs(pred_shared["P2_dprior_ce"]["mean"] - 0.5) < 1e-9
            and abs(pred_shared["P2_dprior_query_only_ce"]["mean"] - 9.5) < 1e-9
            and pred_shared["P1_dspec_ce"]["clusters"] == 3
            and pred_shared["P1_dspec_ce"]["mde80"] is not None
            and pred_summary["strata_source"] == "predictability_weights"
        ),
        "condition_matrix_endpoints_and_guard": (
            cm_summary.get("contract") == PREDICTABILITY_GATE_CONTRACT
            and set(cm_summary.get("endpoints", {})) == set(CONDITION_CELLS)
            and "P1_dspec_ce" in cm_ep.get("shared", {})
            and "P2_dprior_ce" in cm_ep.get("shared", {})
            and "P1_dspec_support" in cm_ep.get("shared", {})
            and "P2_dprior_support" in cm_ep.get("shared", {})
            and cm_summary["cells"]["CM-P"]["strata_source"] == "predictability_weights"
            and cm_summary["strata_source_consistent"] is True
            and set(cm_summary["guards"]["G1_context_shortcut"]["ratios"])
            == {"P1_dspec_ce_prompt", "P1_dspec_ce_noprompt",
                "P1_dspec_support_prompt", "P1_dspec_support_noprompt"}
            and cm_summary["cells"]["CM-P"]["n_records"] == 2
        ),
        "boundary_non_primary": ra["boundary"]["reference_conditioned_nll_is_primary_gate"] is False,
        "gates_incomplete_without_threshold": (
            [g["status"] for g in evaluate_gates(ra["summary"], {"gates": [{"name": "missing", "metric": "A.self_image_mse", "op": "<=", "threshold": 1.0}]})][0] == "incomplete"
        ),
        "gates_pass_and_fail": (
            [g["status"] for g in evaluate_gates(ra["summary"], {"gates": [
                {"name": "p", "metric": "A.self_text_ce", "op": "<=", "threshold": 999.0},
                {"name": "f", "metric": "A.self_text_ce", "op": "<=", "threshold": -1.0},
            ]})] == ["pass", "fail"]
        ),
        "trajectory_guard_missing_fail": (
            evaluate_trajectory_guard(
                [{"step": 0, "summary": ra["summary"]},
                 {"step": 10, "summary": ra["summary"]}],
                {"interval": 10, "steps": [0, 10, 20],
                 "limits": [{"name": "ce<=999", "metric": "A.self_text_ce", "op": "<=", "threshold": 999.0}]},
            )["status"] == "incomplete"
        ),
    }
    ok = all(checks.values())
    result = {
        "schema": SCHEMA + "/self-test",
        "ok": ok,
        "checks": checks,
        "summary": {"text_self": ra["summary"], "image_self": ri["summary"], "conditional": rc["summary"]},
    }
    if not ok:
        raise AssertionError(json.dumps(result, ensure_ascii=False, indent=2))
    return result
