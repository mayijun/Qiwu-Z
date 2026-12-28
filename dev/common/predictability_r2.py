"""独立 R²(μ) 可预测分量探针（``dev/probe.py predictability_r2`` 的逻辑库）。

沿用 C803–C808 的 held-out 条件期望 KRR 协议（仅测量、不训练、不绑定 ckpt/run/数据集）：

1. 用 teacher 配对特征 ``(x_t, y_t)`` 在训练 split 上拟合 RBF KRR，得到条件期望
   ``mu = E[y_t | x_t]``，残差 ``r = y_t - mu``；
2. 对每个 student 特征 ``x_s`` 在训练 split 上拟合 ridge，分别预测
   ``y_t``（全量）、``mu``（可预测分量）与 ``r``（残差），在 held-out test split
   上计算 ``R²``；
3. 在多个 split seed 上重复，报告每臂均值与 ``delta_R2(mu)`` 的均值/最小值/CI；
4. 可选 ``delta_ni``：按 ``ΔR²(μ) >= 0 且 CI 下界 >= -delta_ni`` 输出非劣性判定。

边界：本探针只回答 held-out 线性/核读出能否保留 teacher 条件期望分量，不证明
因果、互信息、训练收敛或跨域泛化；split seed 数少时 CI 仅作描述性参考。
"""
from __future__ import annotations

import hashlib
import math
import random
from pathlib import Path
from typing import Any

import torch

SCHEMA = "predictability-r2-probe/v1"
DEFAULT_SPLIT_SEEDS = (42, 43, 44, 45, 46)
AUTO_KEYS = ("image_final_mean", "features", "image_pool", "text_pool", "mu", "z")


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def parse_named_spec(spec: str) -> tuple[str, str]:
    """解析 ``name=path``；无分隔符时 name 取文件主名。"""
    if "=" in spec:
        name, path = spec.split("=", 1)
        name, path = name.strip(), path.strip()
        if name and path:
            return name, path
    path = spec.strip()
    return Path(path).stem, path


def _to_2d_tensor(value: Any) -> torch.Tensor:
    if torch.is_tensor(value):
        t = value.detach().cpu().to(torch.float64)
    else:
        try:
            t = torch.as_tensor(value, dtype=torch.float64)
        except Exception as exc:  # noqa: BLE001
            raise ValueError(f"cannot convert feature value to tensor: {exc}") from exc
    if t.ndim != 2:
        raise ValueError(f"feature matrix must be 2D, got shape {tuple(t.shape)}")
    if t.shape[0] < 2 or t.shape[1] < 1:
        raise ValueError(f"feature matrix too small: {tuple(t.shape)}")
    if not bool(torch.isfinite(t).all()):
        raise ValueError("feature matrix contains non-finite values")
    return t


def load_feature_matrix(path: str | Path, key: str = "") -> tuple[torch.Tensor, dict]:
    """Load a 2D feature matrix from .pt/.npy/.npz (dict keys configurable)."""
    p = Path(path)
    if not p.is_file():
        raise FileNotFoundError(str(p))
    suffix = p.suffix.lower()
    if suffix == ".npy":
        import numpy as np

        arr = np.load(p, allow_pickle=False)
        if key:
            raise ValueError("--key is not supported for .npy input")
        t = _to_2d_tensor(arr)
        used_key = None
    elif suffix == ".npz":
        import numpy as np

        with np.load(p, allow_pickle=False) as z:
            names = list(z.files)
            if key:
                if key not in z:
                    raise ValueError(f"{p} missing npz key {key!r}; available={names}")
                arr = z[key]
            else:
                if len(names) != 1:
                    raise ValueError(f"{p} has multiple npz arrays {names}; pass --key")
                arr = z[names[0]]
                key = names[0]
            t = _to_2d_tensor(arr)
        used_key = key
    elif suffix in (".pt", ".pth", ".bin"):
        obj = torch.load(p, map_location="cpu", weights_only=False)
        if isinstance(obj, dict):
            if key:
                if key not in obj:
                    raise ValueError(f"{p} missing key {key!r}; available={sorted(map(str, obj))}")
                val = obj[key]
                used_key = key
            else:
                used_key = None
                for cand in AUTO_KEYS:
                    if cand in obj and torch.is_tensor(obj[cand]) and obj[cand].ndim == 2:
                        val = obj[cand]
                        used_key = cand
                        break
                else:
                    twod = [k for k, v in obj.items()
                            if torch.is_tensor(v) and v.ndim == 2]
                    if len(twod) != 1:
                        raise ValueError(
                            f"{p} has no unambiguous 2D tensor; pass --key; keys={sorted(map(str, obj))}"
                        )
                    used_key = str(twod[0])
                    val = obj[twod[0]]
            t = _to_2d_tensor(val)
        else:
            if key:
                raise ValueError(f"{p} is a bare tensor; --key not applicable")
            t = _to_2d_tensor(obj)
            used_key = None
    else:
        raise ValueError(f"unsupported feature file suffix {suffix!r} for {p}")
    return t, {
        "path": str(p),
        "sha256": _sha256_file(p),
        "key": used_key,
        "shape": [int(t.shape[0]), int(t.shape[1])],
        "dtype": "float64",
    }


def rbf_krr(X: torch.Tensor, Y: torch.Tensor, lam: float = 1e-2) -> dict:
    """C803 RBF KRR conditional-mean fit (median-heuristic gamma, centered features/targets)."""
    if X.ndim != 2 or Y.ndim != 2 or X.shape[0] != Y.shape[0]:
        raise ValueError("rbf_krr requires aligned [N,D] matrices")
    n = int(X.shape[0])
    if n < 2:
        raise ValueError("rbf_krr requires at least 2 training samples")
    Xm, Ym = X.mean(0, keepdim=True), Y.mean(0, keepdim=True)
    Xc, Yc = X - Xm, Y - Ym
    d2 = torch.cdist(Xc, Xc).square()
    pos = d2[d2 > 0]
    med = torch.median(pos).clamp_min(1e-12) if pos.numel() > 0 else torch.tensor(1.0, dtype=X.dtype)
    gamma = 1.0 / med
    K = torch.exp(-gamma * d2)
    alpha = torch.linalg.solve(
        K + float(lam) * n * torch.eye(n, dtype=K.dtype, device=K.device), Yc
    )
    return {"Xm": Xm, "Xc": Xc, "Ym": Ym, "gamma": gamma, "alpha": alpha}


def krr_pred(model: dict, X: torch.Tensor) -> torch.Tensor:
    d2 = torch.cdist(X - model["Xm"], model["Xc"]).square()
    return torch.exp(-model["gamma"] * d2) @ model["alpha"] + model["Ym"]


def ridge_fit(X: torch.Tensor, Y: torch.Tensor, lam: float = 1e-2) -> dict:
    if X.ndim != 2 or Y.ndim != 2 or X.shape[0] != Y.shape[0]:
        raise ValueError("ridge_fit requires aligned [N,D] matrices")
    n = int(X.shape[0])
    if n < 1:
        raise ValueError("ridge_fit requires at least 1 sample")
    Xm, Ym = X.mean(0, keepdim=True), Y.mean(0, keepdim=True)
    Xc, Yc = X - Xm, Y - Ym
    A = Xc.t() @ Xc + float(lam) * n * torch.eye(X.shape[1], dtype=X.dtype, device=X.device)
    W = torch.linalg.solve(A, Xc.t() @ Yc)
    return {"Xm": Xm, "Ym": Ym, "W": W}


def ridge_r2(model: dict, X: torch.Tensor, Y: torch.Tensor) -> float:
    pred = (X - model["Xm"]) @ model["W"] + model["Ym"]
    Yc = Y - Y.mean(0, keepdim=True)
    resid = Y - pred
    return float(1.0 - resid.square().sum() / Yc.square().sum().clamp_min(1e-12))


def probe_split(
    teacher_x: torch.Tensor,
    teacher_y: torch.Tensor,
    students: dict[str, torch.Tensor],
    *,
    seed: int,
    train_frac: float = 0.5,
    krr_lambda: float = 1e-2,
    ridge_lambda: float = 1e-2,
    baseline: str | None = None,
) -> dict:
    """One held-out split: fit KRR mu/residual and per-arm ridge readouts, return R²."""
    tx = _to_2d_tensor(teacher_x)
    ty = _to_2d_tensor(teacher_y)
    n = int(tx.shape[0])
    if int(ty.shape[0]) != n:
        raise ValueError(f"teacher_x/teacher_y row mismatch: {tx.shape[0]} vs {ty.shape[0]}")
    if not students:
        raise ValueError("probe_split requires at least one student arm")
    for name, mat in students.items():
        if int(mat.shape[0]) != n:
            raise ValueError(f"student {name} row count {mat.shape[0]} != teacher rows {n}")
    h = max(1, min(n - 1, int(math.floor(n * float(train_frac)))))
    perm = torch.randperm(n, generator=torch.Generator().manual_seed(int(seed)))
    tr = perm[:h].sort().values
    te = perm[h:].sort().values
    mk = rbf_krr(tx[tr], ty[tr], lam=krr_lambda)
    mu = krr_pred(mk, tx)
    gt = ty
    res = gt - mu
    arms: dict[str, dict[str, float]] = {}
    for name, nx in students.items():
        arms[name] = {
            "R2_actual": ridge_r2(ridge_fit(nx[tr], gt[tr], ridge_lambda), nx[te], gt[te]),
            "R2_mu": ridge_r2(ridge_fit(nx[tr], mu[tr], ridge_lambda), nx[te], mu[te]),
            "R2_residual": ridge_r2(ridge_fit(nx[tr], res[tr], ridge_lambda), nx[te], res[te]),
        }
    base = baseline or next(iter(students))
    if base not in arms:
        raise ValueError(f"baseline arm {base!r} not in students {list(students)}")
    deltas = {
        name: {
            "delta_R2_actual": vals["R2_actual"] - arms[base]["R2_actual"],
            "delta_R2_mu": vals["R2_mu"] - arms[base]["R2_mu"],
            "delta_R2_residual": vals["R2_residual"] - arms[base]["R2_residual"],
        }
        for name, vals in arms.items()
    }
    return {
        "seed": int(seed),
        "n": n,
        "n_train": int(h),
        "n_test": int(n - h),
        "baseline": base,
        "arms": arms,
        "deltas": deltas,
        "krr": {"gamma": float(mk["gamma"]), "krr_lambda": float(krr_lambda),
                "ridge_lambda": float(ridge_lambda)},
    }


def _split_bootstrap_ci(values: list[float], *, reps: int, seed: int) -> dict | None:
    vals = [float(v) for v in values if math.isfinite(float(v))]
    if len(vals) < 2:
        return None
    rng = random.Random(int(seed))
    n = len(vals)
    means = []
    for _ in range(max(1, int(reps))):
        means.append(sum(vals[rng.randrange(n)] for _ in range(n)) / n)
    means.sort()
    lo = means[int(0.025 * (len(means) - 1))]
    hi = means[int(0.975 * (len(means) - 1))]
    return {
        "mean": sum(vals) / n,
        "lo": float(lo),
        "hi": float(hi),
        "contains_zero": bool(lo <= 0.0 <= hi),
        "n": n,
        "reps": max(1, int(reps)),
        "seed": int(seed),
    }


def run_r2_probe(
    teacher_x_path: str,
    teacher_y_path: str,
    student_specs: list[str],
    *,
    teacher_x_key: str = "",
    teacher_y_key: str = "",
    student_key: str = "",
    split_seeds: list[int] | tuple[int, ...] = DEFAULT_SPLIT_SEEDS,
    train_frac: float = 0.5,
    krr_lambda: float = 1e-2,
    ridge_lambda: float = 1e-2,
    baseline: str = "",
    delta_ni: float | None = None,
    bootstrap_reps: int = 1000,
    seed: int = 0,
) -> dict:
    tx, tx_meta = load_feature_matrix(teacher_x_path, teacher_x_key)
    ty, ty_meta = load_feature_matrix(teacher_y_path, teacher_y_key)
    if int(tx.shape[0]) != int(ty.shape[0]):
        raise ValueError(f"teacher rows mismatch: x={tx.shape[0]} y={ty.shape[0]}")
    if not student_specs:
        raise ValueError("at least one --student NAME=PATH is required")
    students: dict[str, torch.Tensor] = {}
    student_meta: dict[str, dict] = {}
    for spec in student_specs:
        name, path = parse_named_spec(spec)
        if name in students:
            raise ValueError(f"duplicate student arm name {name!r}")
        mat, meta = load_feature_matrix(path, student_key)
        if int(mat.shape[0]) != int(tx.shape[0]):
            raise ValueError(f"student {name} rows {mat.shape[0]} != teacher rows {tx.shape[0]}")
        students[name] = mat
        student_meta[name] = meta
    out = run_r2_probe_from_tensors(
        tx, ty, students,
        split_seeds=split_seeds, train_frac=train_frac,
        krr_lambda=krr_lambda, ridge_lambda=ridge_lambda,
        baseline=baseline, delta_ni=delta_ni,
        bootstrap_reps=bootstrap_reps, seed=seed,
    )
    out["inputs"] = {
        "teacher_x": tx_meta,
        "teacher_y": ty_meta,
        "students": student_meta,
    }
    return out


def self_test(seed: int = 0) -> dict:
    """Synthetic CPU self-test: signal arm must beat noise arm on R²(mu) deterministically."""
    g = torch.Generator().manual_seed(int(seed) + 17)
    n, d_x, d_y = 120, 8, 6
    tx = torch.randn(n, d_x, generator=g, dtype=torch.float64)
    w = torch.randn(d_x, d_y, generator=g, dtype=torch.float64) / math.sqrt(d_x)
    mu_true = tx @ w
    ty = mu_true + 0.05 * torch.randn(n, d_y, generator=g, dtype=torch.float64)
    noise = torch.randn(n, d_y, generator=g, dtype=torch.float64)
    students = {
        "noise": noise * mu_true.std().clamp_min(1e-6),
        "signal": mu_true + 0.02 * torch.randn(n, d_y, generator=g, dtype=torch.float64),
    }
    splits = [
        probe_split(tx, ty, students, seed=s, train_frac=0.5, baseline="noise")
        for s in (42, 43, 44)
    ]
    delta_mu = [s["deltas"]["signal"]["delta_R2_mu"] for s in splits]
    r1 = run_r2_probe_from_tensors(tx, ty, students, split_seeds=[42, 43, 44], baseline="noise",
                                   delta_ni=0.05, bootstrap_reps=200, seed=0)
    r2 = run_r2_probe_from_tensors(tx, ty, students, split_seeds=[42, 43, 44], baseline="noise",
                                   delta_ni=0.05, bootstrap_reps=200, seed=0)
    # ridge exact linear recovery check
    x_lin = torch.randn(40, 4, generator=g, dtype=torch.float64)
    y_lin = x_lin @ torch.randn(4, 3, generator=g, dtype=torch.float64)
    m = ridge_fit(x_lin[:20], y_lin[:20], lam=1e-8)
    r2_lin = ridge_r2(m, x_lin[20:], y_lin[20:])
    checks = {
        "split_rows": all(s["n_train"] + s["n_test"] == n for s in splits),
        "delta_mu_positive": all(d > 0.2 for d in delta_mu),
        "noninferiority_pass": bool(r1["summary"]["noninferiority"]["signal"]["pass"]),
        "deterministic": r1 == r2,
        "ridge_linear_recovery": r2_lin > 0.99,
        "krr_shapes": krr_pred(rbf_krr(tx[:20], ty[:20]), tx[20:]).shape == (n - 20, d_y),
    }
    ok = all(checks.values())
    return {
        "schema": SCHEMA + "/self-test",
        "ok": ok,
        "checks": checks,
        "summary": r1["summary"],
    }


def run_r2_probe_from_tensors(
    teacher_x: torch.Tensor,
    teacher_y: torch.Tensor,
    students: dict[str, torch.Tensor],
    *,
    split_seeds: list[int] | tuple[int, ...] = DEFAULT_SPLIT_SEEDS,
    train_frac: float = 0.5,
    krr_lambda: float = 1e-2,
    ridge_lambda: float = 1e-2,
    baseline: str = "",
    delta_ni: float | None = None,
    bootstrap_reps: int = 1000,
    seed: int = 0,
) -> dict:
    """In-memory variant of run_r2_probe (used by self-test and embedders)."""
    tx = _to_2d_tensor(teacher_x)
    ty = _to_2d_tensor(teacher_y)
    if int(tx.shape[0]) != int(ty.shape[0]):
        raise ValueError("teacher rows mismatch")
    mats = {k: _to_2d_tensor(v) for k, v in students.items()}
    for k, mat in mats.items():
        if int(mat.shape[0]) != int(tx.shape[0]):
            raise ValueError(f"student {k} rows mismatch")
    base = baseline.strip() or next(iter(mats))
    if base not in mats:
        raise ValueError(f"baseline arm {base!r} not in students {list(mats)}")
    seeds = [int(s) for s in split_seeds]
    splits = [
        probe_split(tx, ty, mats, seed=s, train_frac=train_frac,
                    krr_lambda=krr_lambda, ridge_lambda=ridge_lambda, baseline=base)
        for s in seeds
    ]
    arms_summary = {}
    for name in mats:
        arms_summary[name] = {}
        for metric in ("R2_actual", "R2_mu", "R2_residual"):
            vals = [s["arms"][name][metric] for s in splits]
            arms_summary[name][f"{metric}_mean"] = sum(vals) / len(vals)
            arms_summary[name][f"{metric}_min"] = min(vals)
            arms_summary[name][f"{metric}_max"] = max(vals)
    delta_summary = {}
    noninf = {} if delta_ni is not None else None
    for name in mats:
        if name == base:
            continue
        ds = {}
        for metric in ("delta_R2_actual", "delta_R2_mu", "delta_R2_residual"):
            vals = [s["deltas"][name][metric] for s in splits]
            ci = _split_bootstrap_ci(vals, reps=bootstrap_reps, seed=seed)
            ds[metric] = {
                "mean": sum(vals) / len(vals),
                "min": min(vals),
                "max": max(vals),
                "ci95": None if ci is None else [ci["lo"], ci["hi"]],
                "contains_zero": None if ci is None else ci["contains_zero"],
            }
        delta_summary[name] = ds
        if noninf is not None:
            mu = ds["delta_R2_mu"]
            ci_lower = mu["ci95"][0] if mu["ci95"] is not None else mu["min"]
            noninf[name] = {
                "delta_ni": float(delta_ni),
                "mean_delta_R2_mu": float(mu["mean"]),
                "ci_lower": float(ci_lower),
                "min_delta_R2_mu": float(mu["min"]),
                "mean_nonnegative": bool(mu["mean"] >= 0.0),
                "ci_lower_ge_neg_delta_ni": bool(ci_lower >= -float(delta_ni)),
                "pass": bool(mu["mean"] >= 0.0 and ci_lower >= -float(delta_ni)),
            }
    verdict = "descriptive_only"
    if noninf is not None:
        verdict = "predictable_component_preserved" if all(v["pass"] for v in noninf.values()) else "noninferiority_fail"
    return {
        "schema": SCHEMA,
        "config": {
            "split_seeds": seeds,
            "train_frac": float(train_frac),
            "krr_lambda": float(krr_lambda),
            "ridge_lambda": float(ridge_lambda),
            "baseline": base,
            "delta_ni": None if delta_ni is None else float(delta_ni),
            "bootstrap_reps": int(bootstrap_reps),
            "seed": int(seed),
        },
        "splits": splits,
        "summary": {"arms": arms_summary, "deltas": delta_summary, "noninferiority": noninf},
        "verdict": verdict,
    }
