"""源使用双端点 + 拆守卫门禁协议（source-usage-dual-endpoint-gate/v1）。

背景：A818/E072 显示 decoder source usage 的主效应可由**全局源均值**解释，
`zero_full` 等路径结构量在源身份从直连 cross-attn 迁入 z 路径时会自然下降，
不能当作退化守卫；而 token 残差内容端点在 baseline/DSC 都≈0。

本模块提供协议常量、指标分类、逐记录派生、配对 bootstrap、门禁判定与
预注册守卫自查，供 dev/probe.py source_path_decomp 与所有后续 source 机制
预注册复用；不训练、不改默认、不改历史实验裁决。

契约（v1）：
- 主机制端点（content）：`masked_z_donor_resid`（masked cross-attn source 下，
  z 由 own 全局均值 + donor token 残差构造，相对 no_src 的 CE 惩罚）；辅助
  content：`z_own_donor_resid_effect`。机制必须在 content 端点配对差 CI 下界 > 0，
  只有 mean 端点显著时判 `mean_shortcut_only`。
- 均值端点（diagnostic/secondary）：`masked_donor_z`、`masked_z_donor_mean`、
  `src_mean_effect`、`z_own_donor_mean_effect`；必须报告，但不能替代主端点。
- 守卫（degradation）：`sd_ce_own`（默认上界 ≤ +0.15）与
  `sd_ce_delta_donor_full`（默认下界 ≥ −0.10）；预注册可显式声明更强/更弱的
  margins，但必须写在 prereg 中冻结。shared(n=53) 默认探索性，不默认作守卫。
- 路径结构诊断（不是守卫）：`zero_full`、`zero_z_only`、`zero_src_only`、
  `zero_interaction`、`donor_z_only`、`donor_src_only`、`donor_interaction`、
  `no_src` 代价、`logit_rms_*`、`z_rms`、`D_*` 等；只用于解释路径再分配。
  预注册把上述任一列作 guard 时 `validate_prereg_guards` fail-closed。

契约（v2，`source-usage-dual-endpoint-gate/v2`，新预注册使用；v1 保持原样供历史复现）：
- 机制路径声明 `mechanism_path ∈ {z_path, source_sca, both}`：
  - `z_path` 主端点 = `sd_masked_z_donor_resid`（屏蔽 cross-attn source 的 z 路径）；
  - `source_sca` 主端点 = `sd_z_own_donor_resid_effect`（own source 在场，source SCA
    可执行；仅改 source SCA 的机制必须用此路径，避免 E079/E081/E091 这类
    “机制只在 source 在场时生效、主端点评测分支 source_valid 全 false”的路径错位）；
  - `both` = 两个端点都必须过。
- 每个主端点输出功效诊断（配对记录均值差 block 的 se / MDE80 / 观测功效）；
  当主端点 CI 跨 0、点估计为正且观测功效 < 0.80 时判 `content_mechanism_inconclusive_underpowered`
  （证据不足，不当作确定性否定；重开须新预注册+固定预算复核，不改历史裁决）。
- 新预注册必须声明 `screen_early_gates`（把 promotion 级早退门提前到 screen 报告）：
  涉及 grounding / geometry / generation 的机制须在 screen 阶段即报告并冻结
  `zero_minus_own` / `prefix_usage_gain` / `anisotropy_delta` / `offdiag_delta` 等，
  避免 E087/E095 类 200 步 promotion 才暴露失败。
"""
from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path
from statistics import NormalDist

import torch

GATE_CONTRACT = "source-usage-dual-endpoint-gate/v1"
GATE_CONTRACT_V2 = "source-usage-dual-endpoint-gate/v2"
CONTENT_ENDPOINTS = {
    "z_path": ("sd_masked_z_donor_resid",),
    "source_sca": ("sd_z_own_donor_resid_effect",),
    "both": ("sd_masked_z_donor_resid", "sd_z_own_donor_resid_effect"),
}
POWER_Z_ALPHA = 1.959963984540054
POWER_Z_BETA80 = 0.8416212335729143
UNDERPOWERED_POWER_FLOOR = 0.80
PROMOTION_EARLY_GATES = {
    "grounding": ("zero_minus_own", "donor_minus_own", "ce_own",
                  "prefix_usage_gain"),
    "geometry": ("anisotropy_delta", "offdiag_delta", "norm_std_ratio"),
    "generation": ("own_mse", "zero_minus_own", "donor_minus_own"),
}

SUBSET_PREFIXES = ("all_tgt_", "shared_", "sd_lo_", "sd_", "qc_")

FIRST_ORDER_CONTENT = ("masked_z_donor_resid", "z_own_donor_resid_effect",
                       "masked_z_donor_minus_own_perm")
MEAN_ENDPOINTS = ("masked_donor_z", "masked_z_donor_mean", "src_mean_effect",
                  "z_own_donor_mean_effect")
SHORTCUT_CONTROLS = (
    "masked_z_own_resid_shift", "masked_z_mean_minus_resid",
    "masked_z_own_mean", "masked_z_own_perm", "src_own_resid_shift_effect",
    "src_own_mean_effect", "src_own_perm_effect",
    "z_own_own_resid_shift_effect", "z_own_own_mean_effect",
    "z_own_own_perm_effect", "donor_z_mean_effect", "donor_z_resid_effect",
    "D_donor_mean", "D_donor_resid",
)
GUARD_METRICS = ("ce_own", "ce_delta_donor_full")
DEFAULT_MARGINS = {"ce_own_sd_upper": 0.15, "donor_full_sd_lower": -0.10}

DERIVED_PAIRS = {
    "masked_donor_z": ("donor_z_no_src", "no_src"),
    "masked_zero_z": ("zero_z_no_src", "no_src"),
    "masked_donor_minus_zero": ("donor_z_no_src", "zero_z_no_src"),
    "masked_z_donor_mean": ("z_donor_mean_src_no_src", "no_src"),
    "masked_z_donor_resid": ("z_donor_resid_src_no_src", "no_src"),
    "masked_z_own_mean": ("z_own_mean_src_no_src", "no_src"),
    "masked_z_own_perm": ("z_own_perm_src_no_src", "no_src"),
    "masked_z_own_resid_shift": ("z_own_resid_shift_src_no_src", "no_src"),
    "masked_z_mean_minus_resid": (
        "z_donor_mean_src_no_src", "z_donor_resid_src_no_src"),
    "masked_z_donor_minus_own_perm": (
        "z_donor_resid_src_no_src", "z_own_perm_src_no_src"),
    "src_mean_effect": ("donor_mean", "own"),
    "src_resid_effect": ("donor_resid", "own"),
    "src_own_perm_effect": ("own_perm", "own"),
    "src_own_mean_effect": ("own_mean", "own"),
    "src_own_resid_shift_effect": ("own_resid_shift", "own"),
    "z_own_donor_mean_effect": ("z_donor_mean_src_own", "own"),
    "z_own_donor_resid_effect": ("z_donor_resid_src_own", "own"),
    "z_own_own_perm_effect": ("z_own_perm_src_own", "own"),
    "z_own_own_mean_effect": ("z_own_mean_src_own", "own"),
    "z_own_own_resid_shift_effect": ("z_own_resid_shift_src_own", "own"),
    "donor_z_mean_effect": ("donor_z_donor_mean", "own"),
    "donor_z_resid_effect": ("donor_z_donor_resid", "own"),
}

PATH_DIAGNOSTIC_BASES = {
    "ce_delta_zero_full", "ce_delta_zero_z_only", "ce_delta_zero_src_only",
    "zero_interaction", "ce_delta_donor_z_only", "ce_delta_donor_src_only",
    "donor_interaction", "ce_delta_no_src", "ce_delta_query_only",
    "ce_delta_donor_z_no_src", "ce_delta_zero_z_no_src", "ce_no_src",
    "masked_zero_z", "masked_donor_minus_zero", "ce_delta_own",
    "zero_interaction", "z_rms",
}


def sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def bootstrap_ci(vals, reps=2000, seed=42):
    if not vals:
        return None
    g = torch.Generator(device="cpu")
    g.manual_seed(int(seed))
    x = torch.tensor(vals, dtype=torch.float64)
    n = int(x.numel())
    idx = torch.randint(0, n, (int(reps), n), generator=g)
    means = x[idx].mean(dim=1)
    q = torch.quantile(means, torch.tensor([0.025, 0.5, 0.975],
                                           dtype=torch.float64))
    return {"mean": float(x.mean()),
            "std": float(x.std(unbiased=True)) if n > 1 else 0.0,
            "ci95_lo": float(q[0]), "median": float(q[1]),
            "ci95_hi": float(q[2]), "n": n, "reps": int(reps)}


def strip_subset(key: str):
    for p in SUBSET_PREFIXES:
        if key.startswith(p):
            return p[:-1], key[len(p):]
    return None, key


def classify_metric(key: str) -> str:
    _sub, base = strip_subset(key)
    if base in DERIVED_PAIRS and base in FIRST_ORDER_CONTENT:
        return "content_endpoint"
    if base in MEAN_ENDPOINTS:
        return "mean_endpoint"
    if base in SHORTCUT_CONTROLS:
        return "shortcut_control"
    if base in GUARD_METRICS:
        return "guard"
    if base in PATH_DIAGNOSTIC_BASES or base.startswith("logit_rms_") \
            or base.startswith("D_"):
        return "path_diagnostic"
    return "descriptive"


def validate_prereg_guards(guard_metrics):
    """Fail-closed if prereg lists path-structure diagnostics as guards."""
    bad = []
    for k in guard_metrics:
        if classify_metric(str(k)) == "path_diagnostic":
            bad.append(str(k))
    if bad:
        raise ValueError(
            f"{GATE_CONTRACT} forbids path-structure diagnostics as guards: "
            f"{bad}; use them only as diagnostics; guards must be degradation "
            f"metrics such as sd_ce_own / sd_ce_delta_donor_full")
    return True


def _discover_subsets(row):
    subs = []
    for k in row:
        if k.endswith("_ce_own"):
            subs.append(k[:-len("_ce_own")])
    return sorted(set(subs))


def derive_row_metrics(row):
    """Add derived masked/mean/resid/perm and interaction metrics to a raw row."""
    out = dict(row)
    for sub in _discover_subsets(row):
        p = f"{sub}_"
        ce = lambda name: row.get(f"{p}ce_{name}")
        own = ce("own")
        no_src = ce("no_src")
        for out_key, (a, b) in DERIVED_PAIRS.items():
            if f"{p}{out_key}" in out:
                continue
            av = ce(a)
            bv = ce(b)
            if av is not None and bv is not None:
                out[f"{p}{out_key}"] = float(av) - float(bv)
        # path decomposition interactions: I = ce_full - ce_z - ce_src + ce_own
        if own is not None:
            for tag, full, z_only, s_only in (
                ("zero_interaction", "zero_full", "zero_z_only",
                 "zero_src_only"),
                ("donor_interaction", "donor_full", "donor_z_only",
                 "donor_src_only"),
            ):
                key = f"{p}{tag}"
                if key in out:
                    continue
                cf, cz, cs = ce(full), ce(z_only), ce(s_only)
                if cf is not None and cz is not None and cs is not None:
                    out[key] = float(cf) - float(cz) - float(cs) + float(own)
    return out


def rows_from_probe_json(path_or_obj):
    """Load probe JSON (or dict) rows -> dict[record_id] with derived metrics."""
    if isinstance(path_or_obj, (str, Path)):
        d = json.loads(Path(path_or_obj).read_text(encoding="utf-8"))
    else:
        d = path_or_obj
    rows = {}
    for r in d["rows"]:
        rid = str(r["record_id"])
        rows[rid] = derive_row_metrics(r)
    return rows


def paired_stats(rows_a, rows_b, keys, reps=2000, seed=42):
    """Paired record bootstrap for keys present in both row dicts."""
    ra = {str(k): derive_row_metrics(v) for k, v in rows_a.items()} \
        if rows_a else {}
    rb = {str(k): derive_row_metrics(v) for k, v in rows_b.items()} \
        if rows_b else {}
    common = sorted(set(ra) & set(rb))
    out = {}
    for key in keys:
        av, bv, diffs = [], [], []
        for rid in common:
            x = ra[rid].get(key)
            y = rb[rid].get(key)
            if x is None or y is None:
                continue
            x = float(x)
            y = float(y)
            av.append(x)
            bv.append(y)
            diffs.append(y - x)
        if not diffs:
            out[key] = None
            continue
        out[key] = {
            "n": len(diffs),
            "a_mean": sum(av) / len(av),
            "b_mean": sum(bv) / len(bv),
            "diff": bootstrap_ci(diffs, reps=reps, seed=seed),
        }
    return out


def assess_pair(rows_a, rows_b, reps=2000, seed=42, margins=None):
    """Evaluate dual endpoints + split guards on a paired arm comparison."""
    m = dict(DEFAULT_MARGINS)
    if margins:
        m.update({k: float(v) for k, v in margins.items()})
    keys = [
        # primary content endpoint
        "sd_masked_z_donor_resid", "sd_z_own_donor_resid_effect",
        # secondary/mean endpoints
        "sd_masked_donor_z", "sd_masked_z_donor_mean", "sd_src_mean_effect",
        "sd_z_own_donor_mean_effect",
        # shortcut / control
        "sd_masked_z_own_resid_shift", "sd_masked_z_own_mean",
        "sd_masked_z_own_perm", "sd_D_base", "sd_D_donor_mean",
        "sd_D_donor_resid",
        # guards
        "sd_ce_own", "sd_ce_delta_donor_full", "shared_ce_own",
        # path-structure diagnostics (never guards)
        "sd_ce_delta_zero_full", "sd_ce_delta_zero_z_only",
        "sd_ce_delta_zero_src_only", "sd_zero_interaction",
        "sd_ce_delta_donor_z_only", "sd_ce_delta_donor_src_only",
        "sd_donor_interaction", "sd_ce_delta_no_src",
        "sd_ce_no_src", "sd_ce_delta_query_only",
        "sd_ce_delta_donor_z_no_src", "sd_ce_delta_zero_z_no_src",
        "sd_masked_zero_z", "sd_masked_donor_minus_zero",
        "sd_z_rms", "sd_logit_rms_own", "sd_logit_rms_no_src",
    ]
    stats = paired_stats(rows_a, rows_b, keys, reps=reps, seed=seed)
    content = stats.get("sd_masked_z_donor_resid")
    if content is None:
        raise ValueError(
            "source-usage gate needs sd_masked_z_donor_resid per-record rows")
    guard_own = stats.get("sd_ce_own")
    guard_donor = stats.get("sd_ce_delta_donor_full")
    if guard_own is None or guard_donor is None:
        raise ValueError("source-usage gate needs sd_ce_own and "
                         "sd_ce_delta_donor_full guards")
    content_pass = content["diff"]["ci95_lo"] > 0.0
    mean = stats.get("sd_masked_donor_z")
    mean_pass = bool(mean and mean["diff"]["ci95_lo"] > 0.0)
    guard_own_pass = guard_own["diff"]["ci95_hi"] <= m["ce_own_sd_upper"]
    guard_donor_pass = \
        guard_donor["diff"]["ci95_lo"] >= m["donor_full_sd_lower"]
    guards_pass = guard_own_pass and guard_donor_pass
    if content_pass and guards_pass:
        verdict = "content_mechanism_pass_guards_pass"
    elif content_pass and not guards_pass:
        verdict = "content_mechanism_pass_guard_fail"
    elif mean_pass and not content_pass:
        verdict = "mean_shortcut_only"
    else:
        verdict = "content_mechanism_not_supported"
    # path decomposition identity for zero_full (if components exist)
    decomp = {}
    if all(stats.get(k) is not None for k in (
            "sd_ce_delta_zero_full", "sd_ce_delta_zero_z_only",
            "sd_ce_delta_zero_src_only", "sd_zero_interaction")):
        df = stats["sd_ce_delta_zero_full"]["diff"]["mean"]
        dz = stats["sd_ce_delta_zero_z_only"]["diff"]["mean"]
        ds = stats["sd_ce_delta_zero_src_only"]["diff"]["mean"]
        di = stats["sd_zero_interaction"]["diff"]["mean"]
        decomp = {
            "zero_full_diff": df, "zero_z_only_diff": dz,
            "zero_src_only_diff": ds, "zero_interaction_diff": di,
            "identity_residual": df - dz - ds - di,
            "note": "path-structure diagnostic only; never a guard",
        }
    return {
        "contract": GATE_CONTRACT,
        "verdict": verdict,
        "content_primary_pass": content_pass,
        "mean_endpoint_pass": mean_pass,
        "guards": {
            "sd_ce_own": {"pass": guard_own_pass,
                          "upper_bound": m["ce_own_sd_upper"]},
            "sd_ce_delta_donor_full": {
                "pass": guard_donor_pass,
                "lower_bound": m["donor_full_sd_lower"]},
        },
        "margins": m,
        "stats": stats,
        "path_decomposition": decomp,
        "boundary": (
            "paired record bootstrap; content endpoint is primary; mean "
            "endpoint alone is not mechanism success; path-structure metrics "
            "are diagnostics, not guards; descriptive gate contract, not a "
            "training/default authorization"),
    }


def paired_power(diff, power_floor=UNDERPOWERED_POWER_FLOOR):
    """Power diagnostics for a paired mean-diff block (mean/std/n)."""
    if not diff:
        return None
    n = int(diff.get("n", 0))
    sd = float(diff.get("std", 0.0))
    mean = float(diff.get("mean", 0.0))
    if n <= 1 or sd <= 0:
        if n > 1 and sd <= 0 and abs(mean) > 0:
            return {"n": n, "mean": mean, "std": sd, "se": 0.0, "mde80": 0.0,
                    "z_observed": math.copysign(math.inf, mean),
                    "power_at_observed": 1.0,
                    "power_floor": float(power_floor),
                    "underpowered": False,
                    "underpowered_positive": False}
        return {"n": n, "mean": mean, "std": sd, "se": None, "mde80": None,
                "z_observed": None, "power_at_observed": None,
                "power_floor": float(power_floor),
                "underpowered": True, "underpowered_positive": mean > 0}
    se = sd / math.sqrt(n)
    mde80 = (POWER_Z_ALPHA + POWER_Z_BETA80) * se
    z = mean / se
    az = abs(z)
    nd = NormalDist()
    power = (1.0 - nd.cdf(POWER_Z_ALPHA - az)) \
        + nd.cdf(-POWER_Z_ALPHA - az)
    underpowered = power < float(power_floor)
    return {"n": n, "mean": mean, "std": sd, "se": se, "mde80": mde80,
            "z_observed": z, "power_at_observed": power,
            "power_floor": float(power_floor),
            "underpowered": bool(underpowered),
            "underpowered_positive": bool(underpowered and mean > 0)}


def validate_prereg_v2(prereg):
    """Fail-closed validation for new v2 source-usage preregs."""
    if not isinstance(prereg, dict):
        raise ValueError("v2 prereg must be a mapping")
    if prereg.get("gate_contract") != GATE_CONTRACT_V2:
        raise ValueError(
            f"prereg gate_contract must be {GATE_CONTRACT_V2!r}")
    mp = prereg.get("mechanism_path")
    if mp not in CONTENT_ENDPOINTS:
        raise ValueError(
            f"mechanism_path must be one of {sorted(CONTENT_ENDPOINTS)}, "
            f"got {mp!r}")
    guards = prereg.get("guards")
    if not guards:
        raise ValueError(
            "v2 prereg must declare non-empty guards "
            "(e.g. ['sd_ce_own', 'sd_ce_delta_donor_full'])")
    validate_prereg_guards(guards)
    early = prereg.get("screen_early_gates")
    if not early or not isinstance(early, (list, tuple)):
        raise ValueError(
            "v2 prereg must declare screen_early_gates (promotion-level "
            "gates lifted to screen); e.g. ['zero_minus_own', "
            "'prefix_usage_gain', 'anisotropy_delta']")
    return {
        "contract": GATE_CONTRACT_V2,
        "mechanism_path": mp,
        "primary_endpoints": list(CONTENT_ENDPOINTS[mp]),
        "guards": list(guards),
        "screen_early_gates": [str(k) for k in early],
    }


def assess_pair_v2(rows_a, rows_b, mechanism_path, reps=2000, seed=42,
                   margins=None, guard_metrics=None):
    """v2 gate: path-aware primary endpoint + power diagnostics + tri-state.

    Built on v1 `assess_pair` (same paired bootstrap / guards); v1 behavior
    and historical verdicts are unchanged. When the primary endpoint CI
    crosses 0 with a positive point estimate whose observed power < 0.80,
    the verdict is `content_mechanism_inconclusive_underpowered` instead of
    a decisive negative.
    """
    if mechanism_path not in CONTENT_ENDPOINTS:
        raise ValueError(
            f"mechanism_path must be one of {sorted(CONTENT_ENDPOINTS)}")
    if guard_metrics:
        validate_prereg_guards(guard_metrics)
    base = assess_pair(rows_a, rows_b, reps=reps, seed=seed, margins=margins)
    stats = base["stats"]
    endpoints = CONTENT_ENDPOINTS[mechanism_path]
    power = {}
    primary_pass = True
    any_underpowered_positive = False
    for ep in endpoints:
        st = stats.get(ep)
        if st is None:
            raise ValueError(
                f"v2 gate needs per-record rows for primary endpoint {ep}")
        pw = paired_power(st["diff"])
        power[ep] = pw
        if not (st["diff"]["ci95_lo"] > 0.0):
            primary_pass = False
        if pw and pw.get("underpowered_positive"):
            any_underpowered_positive = True
    mean = stats.get("sd_masked_donor_z")
    mean_pass = bool(mean and mean["diff"]["ci95_lo"] > 0.0)
    guards = base["guards"]
    guards_pass = all(g["pass"] for g in guards.values())
    if primary_pass and guards_pass:
        verdict = "content_mechanism_pass_guards_pass"
    elif primary_pass and not guards_pass:
        verdict = "content_mechanism_pass_guard_fail"
    elif mean_pass:
        verdict = "mean_shortcut_only"
    elif any_underpowered_positive:
        verdict = "content_mechanism_inconclusive_underpowered"
    else:
        verdict = "content_mechanism_not_supported"
    return {
        "contract": GATE_CONTRACT_V2,
        "mechanism_path": mechanism_path,
        "primary_endpoints": list(endpoints),
        "verdict": verdict,
        "content_primary_pass": bool(primary_pass),
        "inconclusive_underpowered": bool(
            (not primary_pass) and any_underpowered_positive),
        "mean_endpoint_pass": mean_pass,
        "power": power,
        "guards": guards,
        "margins": base["margins"],
        "stats": stats,
        "path_decomposition": base["path_decomposition"],
        "boundary": (
            "v2 paired record bootstrap; path-aware primary endpoint; "
            "inconclusive_underpowered is not a pass and does not reopen "
            "historical verdicts; mean endpoint alone is not mechanism "
            "success; path-structure metrics are diagnostics, not guards; "
            "descriptive gate contract, not a training/default authorization"),
    }


def self_test():
    torch.manual_seed(0)
    n = 8
    rows_a, rows_b = {}, {}
    for i in range(n):
        rid = f"r{i}"
        # A: baseline; B: content endpoint improves by +0.2, mean +0.3,
        # guards: own CE +0.02 (<=0.15), donor_full -0.01 (>=-0.10)
        r = {
            "record_id": rid,
            "sd_masked_z_donor_resid": 0.01 + 0.001 * i,
            "sd_z_own_donor_resid_effect": 0.01 + 0.001 * i,
            "sd_masked_donor_z": 0.30 + 0.001 * i,
            "sd_masked_z_donor_mean": 0.30 + 0.001 * i,
            "sd_src_mean_effect": 0.50 + 0.001 * i,
            "sd_z_own_donor_mean_effect": 0.30 + 0.001 * i,
            "sd_masked_z_own_resid_shift": 0.30 + 0.001 * i,
            "sd_masked_z_own_mean": 0.01,
            "sd_masked_z_own_perm": 0.001,
            "sd_D_base": 36.0, "sd_D_donor_mean": 36.8,
            "sd_D_donor_resid": 0.99,
            "sd_ce_own": 4.94 + 0.01 * i,
            "sd_ce_delta_donor_full": 1.07 + 0.001 * i,
            "shared_ce_own": 4.5 + 0.01 * i,
            "sd_ce_delta_zero_full": 1.05 + 0.001 * i,
            "sd_ce_delta_zero_z_only": 0.56 + 0.001 * i,
            "sd_ce_delta_zero_src_only": 0.29 + 0.001 * i,
            "sd_zero_interaction": 0.20 + 0.001 * i,
            "sd_ce_delta_donor_z_only": 0.12 + 0.001 * i,
            "sd_ce_delta_donor_src_only": 0.51 + 0.001 * i,
            "sd_donor_interaction": 0.44 + 0.001 * i,
            "sd_ce_delta_no_src": 0.28 + 0.001 * i,
            "sd_ce_no_src": 5.22 + 0.01 * i,
            "sd_ce_delta_query_only": 0.40 + 0.001 * i,
            "sd_ce_delta_donor_z_no_src": 0.70 + 0.001 * i,
            "sd_ce_delta_zero_z_no_src": 1.04 + 0.001 * i,
            "sd_masked_zero_z": 0.76 + 0.001 * i,
            "sd_masked_donor_minus_zero": -0.42 + 0.001 * i,
            "sd_z_rms": 1.0, "sd_logit_rms_own": 100.0,
            "sd_logit_rms_no_src": 100.0,
        }
        rb = dict(r)
        rb.update({
            "sd_masked_z_donor_resid": r["sd_masked_z_donor_resid"] + 0.2,
            "sd_z_own_donor_resid_effect":
                r["sd_z_own_donor_resid_effect"] + 0.2,
            "sd_masked_donor_z": r["sd_masked_donor_z"] + 0.3,
            "sd_masked_z_donor_mean": r["sd_masked_z_donor_mean"] + 0.3,
            "sd_ce_own": r["sd_ce_own"] + 0.02,
            "sd_ce_delta_donor_full": r["sd_ce_delta_donor_full"] - 0.01,
        })
        rows_a[rid] = r
        rows_b[rid] = rb
    res = assess_pair(rows_a, rows_b, reps=200, seed=42)
    assert res["verdict"] == "content_mechanism_pass_guards_pass", res["verdict"]
    assert res["content_primary_pass"] and res["guards"]["sd_ce_own"]["pass"]
    assert abs(res["path_decomposition"]["identity_residual"]) < 1e-9
    # mean-only arm -> mean_shortcut_only
    rows_c = {k: dict(v) for k, v in rows_a.items()}
    for rid, r in rows_c.items():
        r["sd_masked_donor_z"] = rows_b[rid]["sd_masked_donor_z"]
        r["sd_masked_z_donor_mean"] = rows_b[rid]["sd_masked_z_donor_mean"]
        r["sd_z_own_donor_mean_effect"] = \
            rows_b[rid]["sd_z_own_donor_mean_effect"]
    res2 = assess_pair(rows_a, rows_c, reps=200, seed=42)
    assert res2["verdict"] == "mean_shortcut_only", res2["verdict"]
    # guard split validation
    assert classify_metric("sd_ce_delta_zero_full") == "path_diagnostic"
    assert classify_metric("sd_ce_own") == "guard"
    assert classify_metric("sd_masked_z_donor_resid") == "content_endpoint"
    try:
        validate_prereg_guards(["sd_ce_own", "sd_ce_delta_zero_full"])
        raise AssertionError("validate_prereg_guards should reject zero_full")
    except ValueError:
        pass
    validate_prereg_guards(["sd_ce_own", "sd_ce_delta_donor_full"])
    # derive_row_metrics on raw ce row
    raw = {
        "record_id": "x",
        "sd_ce_own": 5.0,
        "sd_ce_no_src": 5.2,
        "sd_ce_donor_z_no_src": 5.5,
        "sd_ce_z_donor_mean_src_no_src": 5.6,
        "sd_ce_z_donor_resid_src_no_src": 5.21,
        "sd_ce_zero_full": 6.0, "sd_ce_zero_z_only": 5.4,
        "sd_ce_zero_src_only": 5.3,
    }
    d = derive_row_metrics(raw)
    assert abs(d["sd_masked_donor_z"] - 0.3) < 1e-9
    assert abs(d["sd_masked_z_donor_mean"] - 0.4) < 1e-9
    assert abs(d["sd_masked_z_donor_resid"] - 0.01) < 1e-9
    assert abs(d["sd_zero_interaction"] - (6.0 - 5.4 - 5.3 + 5.0)) < 1e-9
    # v2: same rows -> pass for z_path / source_sca / both (both endpoints +0.2)
    for mp in ("z_path", "source_sca", "both"):
        v2 = assess_pair_v2(rows_a, rows_b, mechanism_path=mp, reps=200,
                            seed=42)
        assert v2["verdict"] == "content_mechanism_pass_guards_pass", \
            (mp, v2["verdict"])
        assert v2["content_primary_pass"] and not v2["inconclusive_underpowered"]
    for ep in ("sd_masked_z_donor_resid", "sd_z_own_donor_resid_effect"):
        assert v2["power"][ep]["power_at_observed"] is not None
        assert v2["power"][ep]["mde80"] is not None
        assert v2["power"][ep]["mde80"] >= 0.0
    # v2: small positive effect with CI crossing 0 and power < 0.8 ->
    # inconclusive_underpowered (not a decisive fail, not a pass)
    n_pw = 64
    pa, pb = {}, {}
    for i in range(n_pw):
        rid = f"p{i}"
        ra = {
            "record_id": rid,
            "sd_masked_z_donor_resid": 0.01,
            "sd_z_own_donor_resid_effect": 0.01,
            "sd_masked_donor_z": 0.30,
            "sd_ce_own": 5.0,
            "sd_ce_delta_donor_full": 1.0,
        }
        delta = 0.001 if i % 2 == 0 else -0.00075
        rb = dict(ra)
        rb["sd_masked_z_donor_resid"] = 0.01 + delta
        rb["sd_z_own_donor_resid_effect"] = 0.01 + delta
        pa[rid], pb[rid] = ra, rb
    v2_inc = assess_pair_v2(pa, pb, mechanism_path="z_path", reps=200,
                            seed=42)
    assert v2_inc["verdict"] == \
        "content_mechanism_inconclusive_underpowered", v2_inc["verdict"]
    assert v2_inc["inconclusive_underpowered"]
    assert not v2_inc["content_primary_pass"]
    assert v2_inc["power"]["sd_masked_z_donor_resid"]["underpowered_positive"]
    # v2: negative point estimate small magnitude -> decisive not_supported
    pa_neg, pb_neg = {}, {}
    for i in range(n_pw):
        rid = f"n{i}"
        ra = dict(pa[f"p{i}"])
        rb = dict(ra)
        delta = -0.0005 if i % 2 == 0 else 0.00025
        rb["sd_masked_z_donor_resid"] = 0.01 + delta
        rb["sd_z_own_donor_resid_effect"] = 0.01 + delta
        pa_neg[rid], pb_neg[rid] = ra, rb
    v2_neg = assess_pair_v2(pa_neg, pb_neg, mechanism_path="z_path",
                            reps=200, seed=42)
    assert v2_neg["verdict"] == "content_mechanism_not_supported", \
        v2_neg["verdict"]
    assert not v2_neg["inconclusive_underpowered"]
    # v2: prereg validation fail-closed
    ok_prereg = {
        "gate_contract": GATE_CONTRACT_V2,
        "mechanism_path": "source_sca",
        "guards": ["sd_ce_own", "sd_ce_delta_donor_full"],
        "screen_early_gates": ["zero_minus_own", "prefix_usage_gain"],
    }
    assert validate_prereg_v2(ok_prereg)["primary_endpoints"] == [
        "sd_z_own_donor_resid_effect"]
    for bad in (
        dict(ok_prereg, gate_contract=GATE_CONTRACT),
        dict(ok_prereg, mechanism_path="nope"),
        dict(ok_prereg, guards=["sd_ce_own", "sd_ce_delta_zero_full"]),
        dict(ok_prereg, guards=[]),
        dict(ok_prereg, screen_early_gates=[]),
    ):
        try:
            validate_prereg_v2(bad)
            raise AssertionError(f"validate_prereg_v2 should reject {bad}")
        except ValueError:
            pass
    print(json.dumps({"ok": True, "contract": GATE_CONTRACT,
                      "contract_v2": GATE_CONTRACT_V2,
                      "self_test": "PASS"}, ensure_ascii=False))
    return {"ok": True, "contract": GATE_CONTRACT,
            "contract_v2": GATE_CONTRACT_V2}


if __name__ == "__main__":
    self_test()
