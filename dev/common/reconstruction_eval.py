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
import random
import traceback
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
        ref_ids = tokens[0].detach().cpu().tolist()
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
    spans = record.get("spans") or []
    roles = {
        r: {
            "positions": 0,
            "margin_positions": 0,
            "allowed_logprob_vals": [],
            "allowed_mass_vals": [],
            "contradiction_logprob_vals": [],
            "contradiction_mass_vals": [],
            "support_log_odds_vals": [],
            "exact_top1_supported": 0,
        }
        for r in ROLE_VALUES
    }
    if not spans or not target_positions:
        return {"present": bool(spans), "roles": {}}
    pos_set = set(int(p) for p in target_positions)
    ref_ids = tokens[0].detach().cpu().tolist()
    pred_ids = logits[0].argmax(dim=-1).detach().cpu().tolist()
    pos_logits = logits[0].float()
    logp = F.log_softmax(pos_logits, dim=-1)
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
            allow = set(allowed)
            if isinstance(allowed_by_pos, dict) and str(p) in allowed_by_pos:
                allow |= _token_set(allowed_by_pos[str(p)])
            if not allow:
                allow = {int(ref_ids[p])}
            cset = set(contra)
            if isinstance(contra_by_pos, dict) and str(p) in contra_by_pos:
                cset |= _token_set(contra_by_pos[str(p)])
            allow_idx = torch.tensor(sorted(allow), dtype=torch.long, device=logp.device)
            lp_allow = torch.logsumexp(logp[p, allow_idx], dim=0).item()
            pred_p = int(pred_ids[p])
            st = roles[role]
            st["positions"] += 1
            st["allowed_logprob_vals"].append(float(lp_allow))
            st["allowed_mass_vals"].append(float(math.exp(max(min(lp_allow, 0.0), -745.0))))
            if pred_p in allow and pred_p not in cset:
                st["exact_top1_supported"] += 1
            if cset:
                c_idx = torch.tensor(sorted(cset), dtype=torch.long, device=logp.device)
                lp_contra = torch.logsumexp(logp[p, c_idx], dim=0).item()
                st["margin_positions"] += 1
                st["contradiction_logprob_vals"].append(float(lp_contra))
                st["contradiction_mass_vals"].append(float(math.exp(max(min(lp_contra, 0.0), -745.0))))
                st["support_log_odds_vals"].append(float(lp_allow - lp_contra))
    out_roles: dict[str, Any] = {}
    for role, st in roles.items():
        if st["positions"] == 0:
            continue
        out_roles[role] = {
            "positions": st["positions"],
            "margin_positions": st["margin_positions"],
            "allowed_logprob": _mean(st["allowed_logprob_vals"]),
            "allowed_mass": _mean(st["allowed_mass_vals"]),
            "contradiction_logprob": _mean(st["contradiction_logprob_vals"]),
            "contradiction_mass": _mean(st["contradiction_mass_vals"]),
            "support_log_odds": _mean(st["support_log_odds_vals"]),
            "exact_top1_supported_rate": _rate(st["exact_top1_supported"], st["positions"]),
        }
    return {"present": True, "roles": out_roles}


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
            z_t, valid_t = _text_feature(model, tokens, pad_id)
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
            img = img.to(next(model.parameters()).device)
            img_z, valid_i = _image_feature(model, img)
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
            img = _load_image_tensor(record, cfg, image_loader)
            device = next(model.parameters()).device if any(True for _ in model.parameters()) else img.device
            tokens = tokens.to(device)
            valid = valid.to(device)
            query = query.to(device)
            img = img.to(device)
            q_z, q_valid = _text_feature(model, query, pad_id)
            own_img_z, own_valid = _image_feature(model, img)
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
                donor_img = _load_image_tensor(donor_record, cfg, donor_image_loader)
                donor_img = donor_img.to(device)
                sources["donor"] = _image_feature(model, donor_img)
            logits_by_branch: dict[str, torch.Tensor] = {}
            pred_top1: dict[str, list[int]] = {}
            ce_by_branch: dict[str, float | None] = {}
            # C911：训练侧 `text_reconstruction_loss` 在 `decoder_source_cross_attn=True`
            # （或 `cross_text_source_access="append"`）时会把图像源 Z token 传给
            # `text_decoder`；评测侧此前漏传会让 decoder source cross-attn 整条旁路失效。
            _decoder_source_on = (
                bool(getattr(cfg, "decoder_source_cross_attn", False))
                or str(getattr(cfg, "cross_text_source_access", "off")) == "append"
            )
            for branch in BRANCHES:
                src_z, src_valid = sources[branch]
                if src_z is None:
                    continue
                z = model.txt_from_img(q_z, src_z, q_valid=q_valid, source_valid=src_valid)
                _src_kwargs = {"source": src_z, "source_valid": src_valid} if _decoder_source_on else {}
                logits = model.text_decoder(z, valid=valid, **_src_kwargs)
                logits_by_branch[branch] = logits
                pred, ce = _top1_and_ce(logits, tokens, target_positions)
                pred_top1[branch] = pred
                ce_by_branch[branch] = ce
            spans = record.get("spans") or []
            span_metrics = _span_metrics(record, tokens, pred_top1, target_positions)
            own_ce = ce_by_branch.get("own")
            support_by_branch = {
                b: _support_role_metrics(record, logits_by_branch[b], tokens, target_positions)
                for b in BRANCHES
                if b in logits_by_branch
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
        elif input_key == "image_query+text_source":
            img = _load_image_tensor(record, cfg, image_loader)
            src_tokens = _text_tokens(record, tokenizer, int(cfg.text_len), prefix="source_")
            if src_tokens is None:
                raise ValueError("missing source text tokens")
            device = next(model.parameters()).device if any(True for _ in model.parameters()) else img.device
            img = img.to(device)
            src_tokens = src_tokens.to(device)
            img_z, img_valid = _image_feature(model, img)
            src_z, src_valid = _text_feature(model, src_tokens, pad_id)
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
                    sources["donor"] = _text_feature(model, dt.to(device), pad_id)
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
) -> dict:
    """Evaluate records in memory; returns JSON-serializable report without model edits."""
    model.eval()
    donors = _resolve_donors(records, donor_policy)
    out_records = []
    for i, record in enumerate(records):
        donor = records[donors[i]] if donors[i] is not None else None
        out_records.append(_evaluate_record(
            model, cfg, record,
            declaration=declaration,
            tokenizer=tokenizer,
            image_loader=image_loader,
            donor_record=donor,
            donor_image_loader=image_loader,
            seed=seed + i,
            donor_policy=donor_policy,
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
) -> dict:
    skips = list(window_skips) if window_skips else [0]
    reports = []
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
            bootstrap_reps=bootstrap_reps,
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
    return load


def run_cli(args) -> dict:
    from dev.common.ckpt import build_model, load_blob, restore_tok

    if getattr(args, "self_test", False):
        return _self_test()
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
    out = evaluate_windows(
        model, cfg, records, declaration,
        tokenizer=tok,
        image_loader=image_loader,
        donor_policy=args.donor_policy,
        seed=int(args.seed),
        bootstrap_reps=int(args.bootstrap_reps),
        window_skips=list(args.window_skips or [0]),
        window_size=args.window_size,
    )
    out["frozen"] = {
        "protocol_schema": SCHEMA,
        "script_sha256": file_sha256(__file__),
        "records_sha256": file_sha256(args.records),
        "declaration_sha256": _sha256_bytes(json.dumps(declaration, sort_keys=True, ensure_ascii=False).encode()),
    }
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
            and ra["boundary"].get("architecture_2_6_multimodal_exact_token_is_diagnostic") is True
            and all(k in ra["boundary"].get("metric_definitions", {})
                    for k in ("cluster_bootstrap_ci95", "design_effect", "mde80", "strata", "balanced_means"))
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
