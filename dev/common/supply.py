"""Paper-defined SADL supply/demand geometry from sufficient row moments.

This module is deliberately diagnostic-only and float64 oriented.  It implements
the normalized excitation and ridge-CCA transmission formulas used by SADL
(arXiv:2611.21596), but does not add a loss, gate or trainable state.

All ``C`` arguments below are *centered Gram sums* over ``n`` rows, not
covariances: ``Sigma = C / n``.  ``mu`` is the row mean.  Token rows are not
independent samples merely because ``n`` is large.
"""

from __future__ import annotations

import math

import torch

try:  # imported as ``dev.common.supply`` or as a top-level ``common.supply``
    from .stats import crossfit_transmission
except ImportError:  # pragma: no cover - path-dependent, resolved at runtime
    from dev.common.stats import crossfit_transmission


def _finite_nonempty(n, *tensors):
    try:
        n_value = float(n)
    except (TypeError, ValueError):
        return False
    return n_value > 1.0 and all(bool(torch.isfinite(t).all()) for t in tensors)


def excitation_from_moments(n, mu, C, *, gamma=9.0, energy_floor=1e-12):
    """Normalized log-det excitation ``F_exc`` and energy diagnostics.

    ``e = (tr(C) + n||mu||^2)/(n d)`` is the *uncentered* mean energy per
    coordinate.  Keeping ``mu`` in this denominator makes a dominant common
    mean reduce the score.  ``m=min(d,n-1)`` is the finite-sample rank cap.
    """
    n = float(n)
    d = int(C.size(0))
    out = {"n": n, "d": d, "m": min(d, max(0, int(n) - 1)), "gamma": gamma}
    if n <= 1.0 or d < 1 or not _finite_nonempty(n, mu, C):
        out.update(valid=False, reason="N_LE_1_OR_NONFINITE")
        return out
    mu = mu.detach().double()
    C = C.detach().double()
    Sigma = 0.5 * (C / n + (C / n).t())
    trace = float(C.diagonal().sum())
    mean_norm_sq = float(mu.square().sum())
    energy = max((trace + n * mean_norm_sq) / (n * d), energy_floor)
    centered_trace_per_dim = trace / (n * d)
    if trace <= 0.0 or energy <= energy_floor:
        out.update(valid=False, reason="ZERO_CENTERED_OR_UNCENTERED_ENERGY",
                   energy=energy, centered_trace_per_dim=centered_trace_per_dim)
        return out
    eig = torch.linalg.eigvalsh(Sigma).clamp_min(0.0)
    logdet = float(torch.log1p(gamma * eig / energy).sum())
    m = min(d, int(n) - 1)
    denominator = m * math.log1p(gamma * d / m)
    score = logdet / denominator if denominator > 0 else float("nan")
    out.update(
        valid=True, score=score, logdet=logdet, denominator=denominator,
        energy=energy, centered_trace_per_dim=centered_trace_per_dim,
        sample_energy_fraction=centered_trace_per_dim / energy,
        mean_norm_sq=mean_norm_sq,
        # ``energy`` is per-coordinate uncentered energy; ``mean_norm_sq`` is
        # the squared norm over all d coordinates.  Divide by d so this is the
        # common-mean share and complements sample_energy_fraction to 1.
        mean_norm_sq_over_energy=mean_norm_sq / (d * energy),
        top_eigenvalue=float(eig.max()),
    )
    return out


def regularizer_readouts(n, C, *, std_eps=1e-6):
    """Reference ``q_reg`` for gauss and the per-dimension escape hinge.

    These are computed in float64 for diagnostic comparison.  The production
    losses use their own fp32 paths; callers should separately reconcile C.
    ``D_gauss(0)=1`` and ``D_escape(0)=1-sqrt(std_eps)``.  Unlike escape,
    gauss can exceed its zero-input value, so clipping ``q_reg`` to zero is a
    real gate limitation rather than evidence of health.
    """
    n = float(n)
    d = int(C.size(0))
    Sigma = C.detach().double() / max(n, 1.0)
    Sigma = 0.5 * (Sigma + Sigma.t())
    D_gauss = float(((Sigma - torch.eye(d, dtype=Sigma.dtype)) ** 2).sum() / d)
    std = (Sigma.diagonal().clamp_min(0.0) + std_eps).sqrt()
    D_escape = float(torch.relu(1.0 - std).mean())
    D0_escape = 1.0 - math.sqrt(std_eps)

    def qreg(d_value, d0):
        return min(1.0, max(0.0, 1.0 - d_value / d0))

    return {
        "gauss_D": D_gauss,
        "gauss_D0": 1.0,
        "qreg_gauss": qreg(D_gauss, 1.0),
        "escape_D": D_escape,
        "escape_D0": D0_escape,
        "qreg_escape": qreg(D_escape, D0_escape),
        "mean_std": float(std.mean()),
        "dead_std_fraction": float((std <= 0.01).double().mean()),
    }


def _inverse_sqrt_regularized(Sigma, tau, rho):
    d = int(Sigma.size(0))
    eye = torch.eye(d, dtype=Sigma.dtype)
    A = 0.5 * (Sigma + Sigma.t()) + float(rho * tau) * eye
    eig, vec = torch.linalg.eigh(A)
    inv = eig.clamp_min(torch.finfo(eig.dtype).tiny).rsqrt()
    return (vec * inv.unsqueeze(0)) @ vec.t()


def transmission_from_moments(n, CH, CZ, CHZ, *, rho=1e-3, gamma=9.0):
    """Normalized ridge-CCA transmission ``F_tr`` from centered covariances.

    ``CH/CZ/CHZ`` are centered Gram sums.  Relative ridge scales are
    ``tau_H=tr(Sigma_H)/d_H`` and similarly for Z.  Only second-order linear
    association is measured; zero cross-covariance gives zero score and
    nonlinear information is invisible.
    """
    n = float(n)
    dh, dz = int(CH.size(0)), int(CZ.size(0))
    m = min(dh, dz, max(0, int(n) - 1))
    out = {"n": n, "d_h": dh, "d_z": dz, "m": m, "rho": rho, "gamma": gamma}
    tensors = (CH, CZ, CHZ)
    if n <= 1.0 or m < 1 or not all(bool(torch.isfinite(t).all()) for t in tensors):
        out.update(valid=False, reason="N_LE_1_OR_NONFINITE")
        return out
    SigmaH = CH.detach().double() / n
    SigmaZ = CZ.detach().double() / n
    SigmaHZ = CHZ.detach().double() / n
    tau_h = float(SigmaH.diagonal().mean())
    tau_z = float(SigmaZ.diagonal().mean())
    if tau_h <= 1e-12 or tau_z <= 1e-12:
        out.update(valid=False, reason="ZERO_CENTERED_ENERGY",
                   tau_h=tau_h, tau_z=tau_z)
        return out
    AH = _inverse_sqrt_regularized(SigmaH, tau_h, rho)
    AZ = _inverse_sqrt_regularized(SigmaZ, tau_z, rho)
    K = AH @ SigmaHZ @ AZ
    singular = torch.linalg.svdvals(K)[:m]
    score = float(torch.log1p(gamma * singular.square()).sum()
                  / (m * math.log1p(gamma)))
    out.update(valid=True, score=score, tau_h=tau_h, tau_z=tau_z,
               singular_values=[float(v) for v in singular],
               top_squared_canonical_value=(
                   float(singular[0].square()) if singular.numel() else None))
    return out


def combine_capacity(qexc, kexc, ktr, qreg):
    """Combine detached demand/supply scores without defining a total loss."""
    k = min(kexc, ktr)
    out = {
        "qexc": qexc, "kexc": kexc, "ktr": ktr, "k": k,
        "k_which": "exc" if kexc <= ktr else "tr",
        "active_qexc_gt_k": bool(k < qexc),
        "qexc_minus_k": qexc - k,
    }
    for name in ("gauss", "escape"):
        qr = float(qreg[f"qreg_{name}"])
        q = math.sqrt(qr * qexc)
        eps = 1e-6
        out[f"qreg_{name}"] = qr
        out[f"q_{name}"] = q
        out[f"q_{name}_minus_k"] = q - k
        out[f"active_q_{name}_gt_k"] = bool(k < q)
        out[f"SADL_S_{name}"] = max(
            0.0, math.log((q + eps) / (k + eps))) ** 2
    return out


# ---------------------------------------------------------------------------
# Head identity-retention geometry (read-only).
#
# Protocol: ``.trae/sadl-supply-audit-20261213/protocol-head-identity-retention.md``.
# Nothing here fits a loss, touches an optimizer or writes a checkpoint.  For a
# rank-``k`` linear map in ``d_in`` inputs, a random unit direction falls inside
# ``row(W)`` with probability ``k/d_in``; that analytic value is the null the
# protocol compares against, so it is recomputed from the live ``W``.
# ---------------------------------------------------------------------------

_TINY = torch.finfo(torch.float64).tiny


def effective_head_linear(module):
    """Effective ``W`` of a head module, including non-``weight`` heads.

    ``LowRankJLHead`` stores ``W = base + u v^T`` with a non-persistent JL base;
    ``JLResidualHead`` stores ``W = weight + scale * jl_proj``.  Reading only
    ``module.weight`` would silently measure the wrong matrix for those.  The
    returned ``base`` is the frozen part alone, used as a decomposition control.
    """
    import torch.nn as nn

    if isinstance(module, nn.Identity):
        raise ValueError("head is nn.Identity: there is no linear bottleneck to measure")
    with torch.no_grad():
        base = None
        residual_rank = None
        if isinstance(module, nn.Linear):
            weight = module.weight
            kind = "linear"
        elif hasattr(module, "base") and hasattr(module, "u") and hasattr(module, "v"):
            weight = module.base + module.u @ module.v.t()
            base = module.base
            residual_rank = int(getattr(module, "rank", module.v.shape[1]))
            kind = "lowrank_jl"
        elif (hasattr(module, "jl_proj") and hasattr(module, "scale")
              and hasattr(module, "weight")):
            weight = module.weight + float(module.scale) * module.jl_proj
            base = module.jl_proj
            kind = "jl_residual"
        else:
            raise TypeError(f"unsupported head module {type(module).__name__}")
        w = weight.detach().double().cpu().contiguous()
        out = {"kind": kind, "module_class": type(module).__name__,
               "param_dtype": str(weight.dtype), "W": w}
        if base is not None:
            b = base.detach().double().cpu().contiguous()
            out["base"] = b
            out["residual_rank"] = residual_rank
            out["residual_relative_norm"] = float(
                (w - b).norm() / b.norm().clamp_min(_TINY))
    return out


def row_space_basis(W, *, rtol=1e-8):
    """Orthonormal basis of ``row(W)`` plus shape/rank/singular-value audit."""
    W = torch.as_tensor(W).detach().double()
    if W.ndim != 2 or W.numel() == 0:
        raise ValueError("row_space_basis expects a non-empty 2-D matrix")
    if not bool(torch.isfinite(W).all()):
        return {"valid": False, "reason": "NON_FINITE"}
    _u, s, vh = torch.linalg.svd(W, full_matrices=False)
    if s.numel() == 0 or float(s[0]) <= 0.0:
        return {"valid": False, "reason": "ZERO_MATRIX"}
    keep = s > float(rtol) * float(s[0])
    rank = int(keep.sum())
    return {
        "valid": True, "shape": [int(W.shape[0]), int(W.shape[1])],
        "rank": rank, "d_in": int(W.shape[1]), "d_out": int(W.shape[0]),
        "analytic_null": rank / float(W.shape[1]), "rtol": float(rtol),
        "s_max": float(s[0]), "s_min_kept": float(s[rank - 1]),
        "s_next": float(s[rank]) if rank < int(s.numel()) else None,
        "row_basis": vh[keep].t().contiguous(),
    }


def subspace_retention(W, basis, *, geometry=None):
    """Mean squared projection of a unit subspace onto ``row(W)``.

    ``rho = (1/r) sum_j ||P_row(W) u_j||^2`` with ``P_row(W) = V V^T`` from the
    live SVD of ``W``.  This is an analytic geometric readout, not evidence that
    the head "uses" or "ignores" those directions in a loss.  ``geometry`` may
    reuse an existing ``row_space_basis(W)`` result.
    """
    geo = row_space_basis(W) if geometry is None else geometry
    B = torch.as_tensor(basis).detach().double()
    if B.ndim != 2:
        raise ValueError("basis must be [d_in, r]")
    if geo.get("valid") is not True:
        return {"valid": False, "reason": geo.get("reason")}
    if int(B.shape[0]) != geo["d_in"]:
        raise ValueError(f"basis rows {int(B.shape[0])} != d_in {geo['d_in']}")
    q, _r = torch.linalg.qr(B)
    orth_err = float(((q.t() @ q) - torch.eye(q.shape[1], dtype=q.dtype)).abs().max())
    per = ((geo["row_basis"].t() @ q).square()).sum(0)
    return {
        "valid": True, "r": int(q.shape[1]), "rho": float(per.mean()),
        "rho_per_direction": [float(x) for x in per],
        "row_space_rank": geo["rank"], "analytic_null": geo["analytic_null"],
        "orthonormality_error": orth_err,
    }


def pca_subspace(rows, r):
    """Top-``r`` PCA directions of ``rows`` (control N2), in ambient space."""
    X = torch.as_tensor(rows).detach().double()
    if X.ndim != 2:
        raise ValueError("pca_subspace expects [N, d]")
    r = int(r)
    if r < 1 or r > min(int(X.shape[0]) - 1, int(X.shape[1])):
        raise ValueError(f"r={r} outside 1..min(N-1,d)")
    _u, _s, vh = torch.linalg.svd(X - X.mean(0), full_matrices=False)
    return vh[:r].t().contiguous()


def random_subspace(d, r, generator=None):
    """Random orthonormal ``[d, r]`` subspace (control N1)."""
    a = torch.randn(int(d), int(r), generator=generator, dtype=torch.float64)
    q, _r = torch.linalg.qr(a)
    return q


def match_subspace(a, b):
    """Mean squared cosine between two equal-rank subspaces (1.0 = identical)."""
    qa, _ = torch.linalg.qr(torch.as_tensor(a).detach().double())
    qb, _ = torch.linalg.qr(torch.as_tensor(b).detach().double())
    if qa.shape[1] != qb.shape[1]:
        raise ValueError("match_subspace needs equal rank")
    return float((torch.linalg.svdvals(qa.t() @ qb).square()).mean())


def _fold_ids(n, folds, seed):
    """Same fixed fold partition as ``stats.crossfit_transmission``."""
    gen = torch.Generator(device="cpu").manual_seed(int(seed))
    perm = torch.randperm(int(n), generator=gen)
    ids = torch.empty(int(n), dtype=torch.long)
    ids[perm] = torch.arange(int(n), dtype=torch.long) % int(folds)
    return ids


def identifying_subspace(image_rows, text_rows, *, folds=4, ridge=0.01, rank_cap=32,
                         permutations=16, seed=1729, null_percentile=99.0,
                         ridge_eps=1e-12):
    """Cross-fitted text/image identity subspace and its held-out rank.

    An ``image -> text`` ridge map is fitted on each training fold; its right
    singular vectors are the directions in *text* (``H``) space.  The rank ``r``
    is the smallest truncation whose pooled held-out retrieval top-1 exceeds the
    within-fold permutation null percentile, capped at ``rank_cap``.  ``r=None``
    means the identity is not linearly readable at this layer (protocol outcome
    ``R``), which must never be rewritten as support.
    """
    X = torch.as_tensor(image_rows).detach().double()
    Y = torch.as_tensor(text_rows).detach().double()
    if X.ndim != 2 or Y.ndim != 2 or X.shape[0] != Y.shape[0]:
        raise ValueError("identifying_subspace needs aligned [N, d] rows")
    n = int(X.shape[0])
    folds = int(folds)
    cap = int(rank_cap)
    out = {
        "valid": True, "n": n, "d_image": int(X.shape[1]), "d_text": int(Y.shape[1]),
        "folds": folds, "ridge": float(ridge), "rank_cap": cap, "seed": int(seed),
        "permutations": int(permutations), "null_percentile": float(null_percentile),
        "orientation": "image->text ridge; right singular vectors live in text space",
        "unmeasurable": False, "r": None, "basis": None,
    }
    if n < 2 * folds:
        return {**out, "valid": False, "reason": "N_LT_2_FOLDS"}
    if not bool(torch.isfinite(X).all()) or not bool(torch.isfinite(Y).all()):
        return {**out, "valid": False, "reason": "NON_FINITE"}
    ids = _fold_ids(n, folds, seed)
    perm_gen = torch.Generator(device="cpu").manual_seed(int(seed) + 1)
    fold_bases, top1_by_fold = [], []
    null_by_rank = [[] for _ in range(cap)]
    for fold in range(folds):
        train = ids != fold
        test = ids == fold
        n_test = int(test.sum())
        if int(train.sum()) <= 1 or n_test <= 1:
            return {**out, "valid": False, "reason": "EMPTY_FOLD"}
        x_tr, y_tr = X[train], Y[train]
        mu_x, mu_y = x_tr.mean(0), y_tr.mean(0)
        xc, yc = x_tr - mu_x, y_tr - mu_y
        lam = float(ridge) * max(float(xc.square().mean()), float(ridge_eps))
        gram = xc.t() @ xc
        gram = gram + lam * torch.eye(gram.shape[0], dtype=gram.dtype)
        ridge_map = torch.linalg.solve(gram, xc.t() @ yc)  # [d_image, d_text]
        u, s, vh = torch.linalg.svd(ridge_map, full_matrices=False)
        v = vh.t().contiguous()  # [d_text, m]
        y_te = Y[test] - mu_y
        gallery = y_te / y_te.norm(dim=1, keepdim=True).clamp_min(_TINY)
        z_te = (X[test] - mu_x) @ u  # [n_test, m]
        truth = torch.arange(n_test)
        top1 = []
        for rank in range(1, cap + 1):
            if rank > int(s.numel()):
                top1.append(0.0)
                null_by_rank[rank - 1].extend([0.0] * int(permutations))
                continue
            pred = (z_te[:, :rank] * s[:rank]) @ v[:, :rank].t()
            pred = pred / pred.norm(dim=1, keepdim=True).clamp_min(_TINY)
            sim = pred @ gallery.t()
            hits = (sim.argmax(1) == truth).double()
            top1.append(float(hits.mean()))
            for _ in range(int(permutations)):
                perm = torch.randperm(n_test, generator=perm_gen)
                null_by_rank[rank - 1].append(
                    float((sim.argmax(1) == perm).double().mean()))
        top1_by_fold.append(top1)
        fold_bases.append(v[:, :min(cap, int(v.shape[1]))].clone())
    top1_by_rank = [sum(f[i] for f in top1_by_fold) / folds for i in range(cap)]
    q = float(null_percentile) / 100.0
    null_p99 = [float(torch.tensor(v, dtype=torch.float64).quantile(q))
                for v in null_by_rank]
    null_mean = [float(torch.tensor(v, dtype=torch.float64).mean())
                 for v in null_by_rank]
    passed = [r for r in range(1, cap + 1) if top1_by_rank[r - 1] > null_p99[r - 1]]
    out.update(top1_by_rank=top1_by_rank, null_p99_by_rank=null_p99,
               null_mean_by_rank=null_mean, fold_top1_by_rank=top1_by_fold,
               fold_ids=[int(x) for x in ids], fold_bases=fold_bases)
    if not passed:
        out["unmeasurable"] = True
        out["reason"] = "RANK_CAP_NOT_REACHED"
        return out
    r = int(min(passed))
    stacked = torch.cat([b[:, :r] for b in fold_bases], dim=1)
    u_all, _s_all, _vh_all = torch.linalg.svd(stacked, full_matrices=False)
    out.update(r=r, basis=u_all[:, :r].contiguous(),
               top1_at_r=top1_by_rank[r - 1], null_p99_at_r=null_p99[r - 1])
    return out


def bootstrap_retention(W, image_rows, text_rows, r, *, draws=200, folds=4,
                        ridge=0.01, seed=1729, percentiles=(2.5, 97.5)):
    """Row bootstrap CI for ``rho(S_r)`` and the paired ``rho(S_r)-rho(PCA_r)``.

    ``r`` is held fixed at the value selected on the full sample, so the CI
    reflects subspace-estimation noise rather than rank-selection noise.  The
    ridge fit uses the exact solve; the truncated SVD uses ``svd_lowrank`` under
    an isolated RNG so the draw is reproducible without touching global state.
    """
    X = torch.as_tensor(image_rows).detach().double()
    Y = torch.as_tensor(text_rows).detach().double()
    n = int(X.shape[0])
    r = int(r)
    out = {"draws": int(draws), "r": r, "percentiles": [float(p) for p in percentiles]}
    if int(draws) < 2:
        return {**out, "valid": False, "reason": "DRAWS_LT_2"}
    ids = _fold_ids(n, folds, seed)
    gen = torch.Generator(device="cpu").manual_seed(int(seed) + 11)
    q_rank = min(max(2 * r, r + 8), min(int(X.shape[1]), int(Y.shape[1])))
    geometry = row_space_basis(W)
    rho, rho_pca, diff = [], [], []
    for draw in range(int(draws)):
        idx = torch.randint(0, n, (n,), generator=gen)
        xb, yb, idb = X[idx], Y[idx], ids[idx]
        parts = []
        for fold in range(int(folds)):
            train = idb != fold
            if int(train.sum()) <= r + 1:
                parts = []
                break
            x_tr, y_tr = xb[train], yb[train]
            xc, yc = x_tr - x_tr.mean(0), y_tr - y_tr.mean(0)
            lam = float(ridge) * max(float(xc.square().mean()), 1e-12)
            gram = xc.t() @ xc
            gram = gram + lam * torch.eye(gram.shape[0], dtype=gram.dtype)
            a = torch.linalg.solve(gram, xc.t() @ yc)
            with torch.random.fork_rng(devices=[]):
                torch.manual_seed(int(seed) * 1000 + draw * 10 + fold)
                _u, _s, v = torch.svd_lowrank(a, q=q_rank, niter=4)
            parts.append(v[:, :r])
        if not parts:
            continue
        stacked = torch.cat(parts, dim=1)
        u_all, _s_all, _vh = torch.linalg.svd(stacked, full_matrices=False)
        basis = u_all[:, :r].contiguous()
        value = subspace_retention(W, basis, geometry=geometry)["rho"]
        pca_value = subspace_retention(
            W, pca_subspace(yb, r), geometry=geometry)["rho"]
        rho.append(value)
        rho_pca.append(pca_value)
        diff.append(value - pca_value)
    if len(rho) < 2:
        return {**out, "valid": False, "reason": "NO_VALID_DRAWS"}
    lo, hi = (float(p) for p in percentiles)

    def _summary(values):
        t = torch.tensor(values, dtype=torch.float64)
        return {"mean": float(t.mean()), "ci_low": float(t.quantile(lo / 100.0)),
                "ci_high": float(t.quantile(hi / 100.0))}

    return {**out, "valid": True, "used": len(rho),
            "rho": _summary(rho), "rho_pca": _summary(rho_pca), "diff": _summary(diff)}


def window_verdict(*, rho=None, rho_ci_high=None, rho_pca=None, diff_ci_high=None,
                   tau=None, tau_null_p95=None, sanity_ok=False, r=None,
                   bootstrap_done=False):
    """Apply the pre-registered per-window criteria without reinterpretation."""
    crit = {
        "c1_rho_below_020_with_ci_excluding_null": bool(
            rho is not None and rho < 0.20
            and rho_ci_high is not None and rho_ci_high < 0.25),
        "c2_rho_below_pca_by_005_with_paired_ci": bool(
            rho is not None and rho_pca is not None and diff_ci_high is not None
            and rho < rho_pca - 0.05 and diff_ci_high < 0.0),
        "c3_tau_below_random_p95": bool(
            tau is not None and tau_null_p95 is not None and tau < tau_null_p95),
        "c4_sanity_gates": bool(sanity_ok),
    }
    if r is None or not sanity_ok:
        status = "unmeasurable"
    elif not bootstrap_done:
        status = "incomplete"
    elif all(crit.values()):
        status = "supported"
    else:
        status = "refuted"
    return {"status": status, "criteria": crit,
            "bootstrap_done": bool(bootstrap_done)}


def identity_retention_report(*, text_layers, image_layers, head_module=None,
                              head_input_layer="frontend_norm", core_layer="core",
                              layers=("embed", "frontend_norm", "head", "core", "pooled"),
                              folds=4, ridge=0.01, rank_cap=32, permutations=16,
                              seed=1729, bootstrap=0, random_draws=5,
                              null_percentile=99.0):
    """Assemble the pre-registered head identity-retention readout.

    ``text_layers``/``image_layers`` map layer name -> ``[N, d]`` sequence rows in
    the same pair order.  The retention subspace ``S_r`` is the text-space
    direction that identifies the paired image at ``head_input_layer``; ``rho``
    asks how much of it survives the text head ``W``.  Returns JSON-able values.
    """
    if head_module is None:
        raise ValueError("identity_retention_report needs the text head module")
    head = effective_head_linear(head_module)
    geo = row_space_basis(head["W"])
    report = {
        "config": {
            "head_input_layer": head_input_layer, "core_layer": core_layer,
            "layers": list(layers), "folds": int(folds), "ridge": float(ridge),
            "rank_cap": int(rank_cap), "permutations": int(permutations),
            "seed": int(seed), "bootstrap": int(bootstrap),
            "random_draws": int(random_draws),
            "null_percentile": float(null_percentile),
            "identity_map": "image[L] -> text[L] ridge; S_r in text space",
            "tau_null": "95th percentile over N1 random subspaces, same rows/folds",
        },
        "head": {
            "kind": head["kind"], "module_class": head["module_class"],
            "param_dtype": head["param_dtype"],
            "shape": geo.get("shape"), "rank": geo.get("rank"),
            "d_in": geo.get("d_in"), "d_out": geo.get("d_out"),
            "analytic_null": geo.get("analytic_null"),
            "s_max": geo.get("s_max"), "s_min_kept": geo.get("s_min_kept"),
            "s_next": geo.get("s_next"), "rtol": geo.get("rtol"),
            "residual_rank": head.get("residual_rank"),
            "residual_relative_norm": head.get("residual_relative_norm"),
            "valid": geo.get("valid", False), "reason": geo.get("reason"),
        },
        "readability": {}, "retention": {}, "controls": {},
        "transmission": {}, "verdict": {},
    }
    subs = {}
    for layer in layers:
        if layer in text_layers and layer in image_layers:
            sub = identifying_subspace(
                image_layers[layer], text_layers[layer], folds=folds, ridge=ridge,
                rank_cap=rank_cap, permutations=permutations, seed=seed,
                null_percentile=null_percentile)
            subs[layer] = sub
            report["readability"][layer] = {
                "valid": sub.get("valid", False), "reason": sub.get("reason"),
                "unmeasurable": bool(sub.get("unmeasurable")), "r": sub.get("r"),
                "top1_at_r": sub.get("top1_at_r"),
                "null_p99_at_r": sub.get("null_p99_at_r"),
                "top1_by_rank": sub.get("top1_by_rank"),
                "null_p99_by_rank": sub.get("null_p99_by_rank"),
                "n": sub.get("n"), "d_text": sub.get("d_text"),
                "d_image": sub.get("d_image"),
            }
    if not geo.get("valid", False):
        report["verdict"] = {"status": "unmeasurable", "criteria": {}, "reason": "HEAD_INVALID"}
        return report
    if head_input_layer not in text_layers or head_input_layer not in image_layers:
        report["verdict"] = {"status": "unmeasurable", "criteria": {},
                             "reason": "HEAD_INPUT_LAYER_MISSING"}
        return report
    h_rows = text_layers[head_input_layer]
    sub = subs.get(head_input_layer)
    if sub is None:
        sub = identifying_subspace(
            image_layers[head_input_layer], h_rows, folds=folds, ridge=ridge,
            rank_cap=rank_cap, permutations=permutations, seed=seed,
            null_percentile=null_percentile)
    report["retention"] = {
        "subspace": {
            "valid": sub.get("valid", False), "reason": sub.get("reason"),
            "unmeasurable": bool(sub.get("unmeasurable")), "r": sub.get("r"),
            "top1_at_r": sub.get("top1_at_r"),
            "null_p99_at_r": sub.get("null_p99_at_r"),
            "top1_by_rank": sub.get("top1_by_rank"),
            "null_p99_by_rank": sub.get("null_p99_by_rank"),
        },
        "rho0_analytic_null": geo["analytic_null"],
    }
    mu = h_rows.mean(0)
    mu_row_energy = float(
        (geo["row_basis"].t() @ mu).square().sum() / mu.square().sum().clamp_min(_TINY))
    sanity_ok = abs(mu_row_energy - geo["analytic_null"]) <= 0.03
    report["retention"]["mean_H_row_energy"] = mu_row_energy
    report["retention"]["sanity_ok"] = bool(sanity_ok)
    img_head = image_layers.get("head")
    txt_head = text_layers.get("head")
    if head.get("base") is not None and img_head is not None and txt_head is not None:
        def _score(source):
            out = crossfit_transmission(
                source, img_head, folds=folds, ridge=ridge, gamma=9.0,
                modes=8, permutations=2)
            return out.get("score") if out.get("valid") else None

        gen_proj = torch.Generator(device="cpu").manual_seed(int(seed) + 13)
        d_in = int(h_rows.shape[1])
        d_out = int(head["W"].shape[0])
        report["head_projection"] = {
            "text_H_to_image_head": _score(h_rows),
            "text_head_to_image_head": _score(txt_head),
            "frozen_base_to_image_head": _score(h_rows @ head["base"].t()),
            "random_to_dout_to_image_head": [
                _score(h_rows @ random_subspace(d_in, d_out, gen_proj))
                for _ in range(int(random_draws))],
            "modes": 8,
            "scope": ("paired sequence-row linear association through the text head; "
                      "not retrieval top-1 and not proof of identity removal"),
        }
    if sub.get("r") is None:
        report["verdict"] = window_verdict(
            r=None, sanity_ok=sanity_ok, bootstrap_done=False)
        report["verdict"]["reason"] = "R_IDENTITY_NOT_LINEARLY_READABLE"
        return report
    r = int(sub["r"])
    basis = sub["basis"]
    ret = subspace_retention(head["W"], basis, geometry=geo)
    pca_basis = pca_subspace(h_rows, r)
    ret_pca = subspace_retention(head["W"], pca_basis, geometry=geo)
    gen = torch.Generator(device="cpu").manual_seed(int(seed) + 7)
    rand_rho = [subspace_retention(
        head["W"], random_subspace(int(h_rows.shape[1]), r, gen),
        geometry=geo)["rho"]
        for _ in range(int(random_draws))]
    report["retention"].update(
        r=r, rho=ret["rho"], rho_pca=ret_pca["rho"],
        rho_per_direction=ret["rho_per_direction"],
        orthonormality_error=ret["orthonormality_error"])
    report["controls"] = {
        "N0_analytic_null": geo["analytic_null"],
        "N1_random_rho": rand_rho,
        "N1_random_rho_mean": sum(rand_rho) / len(rand_rho) if rand_rho else None,
        "N2_pca_rho": ret_pca["rho"],
        "N2_pca_match": match_subspace(basis, pca_basis),
    }
    if head.get("base") is not None:
        base_rho = subspace_retention(head["base"], basis)["rho"]
        report["controls"]["frozen_base_only_rho"] = base_rho
        report["controls"]["frozen_base_rho_shift"] = ret["rho"] - base_rho
    boot = bootstrap_retention(
        head["W"], image_layers[head_input_layer], h_rows, r,
        draws=bootstrap, folds=folds, ridge=ridge, seed=seed)
    report["bootstrap"] = boot
    core_rows = text_layers.get(core_layer)
    tau = tau_null_p95 = None
    if core_rows is not None and core_rows.shape[0] == h_rows.shape[0]:
        hc = h_rows.double() - h_rows.double().mean(0)
        tau_out = crossfit_transmission(
            hc @ basis, core_rows, folds=folds, ridge=ridge, gamma=9.0,
            modes=min(8, r), permutations=2)
        tau = tau_out.get("score") if tau_out.get("valid") else None
        rand_tau = []
        for _ in range(int(random_draws)):
            rb = random_subspace(int(h_rows.shape[1]), r, gen)
            t = crossfit_transmission(
                hc @ rb, core_rows, folds=folds, ridge=ridge, gamma=9.0,
                modes=min(8, r), permutations=2)
            if t.get("valid"):
                rand_tau.append(float(t["score"]))
        if rand_tau:
            tau_null_p95 = float(torch.tensor(rand_tau, dtype=torch.float64).quantile(0.95))
        report["transmission"] = {
            "tau": tau, "tau_null_p95": tau_null_p95,
            "N1_random_tau": rand_tau, "core_layer": core_layer,
            "scope": "held-out linear recoverability of S_r coefficients; not Jacobian",
        }
    diff_ci_high = boot["diff"]["ci_high"] if boot.get("valid") else None
    rho_ci_high = boot["rho"]["ci_high"] if boot.get("valid") else None
    report["verdict"] = window_verdict(
        rho=ret["rho"], rho_ci_high=rho_ci_high, rho_pca=ret_pca["rho"],
        diff_ci_high=diff_ci_high, tau=tau, tau_null_p95=tau_null_p95,
        sanity_ok=sanity_ok, r=r, bootstrap_done=bool(boot.get("valid")))
    return report


class RowMoments:
    """Exact cumulative first/second moments for paired H and Z token rows.

    Update with detached rows ``[N,dH]`` and ``[N,dZ]``.  Float64 accumulators
    make the combined optimizer-window statistics independent of microbatch
    boundaries.  No rows or graphs are retained.
    """

    def __init__(self, dh, dz, device="cpu"):
        self.dh, self.dz = int(dh), int(dz)
        self.device = device
        self.n = 0
        self.muh = torch.zeros(dh, dtype=torch.float64, device=device)
        self.muz = torch.zeros(dz, dtype=torch.float64, device=device)
        self.CH = torch.zeros(dh, dh, dtype=torch.float64, device=device)
        self.CZ = torch.zeros(dz, dz, dtype=torch.float64, device=device)
        self.CHZ = torch.zeros(dh, dz, dtype=torch.float64, device=device)

    @torch.no_grad()
    def update(self, h, z):
        h = h.detach().double().to(self.device)
        z = z.detach().double().to(self.device)
        if h.ndim != 2 or z.ndim != 2 or h.shape[0] != z.shape[0]:
            raise ValueError("RowMoments requires aligned [N,dH] and [N,dZ] rows")
        if h.shape[1] != self.dh or z.shape[1] != self.dz:
            raise ValueError("RowMoments dimension changed")
        nb = int(h.shape[0])
        if nb == 0:
            return
        muh_b, muz_b = h.mean(0), z.mean(0)
        hb, zb = h - muh_b, z - muz_b
        CHb, CZb, CHZb = hb.t() @ hb, zb.t() @ zb, hb.t() @ zb
        na = self.n
        if na == 0:
            self.n = nb
            self.muh, self.muz = muh_b, muz_b
            self.CH, self.CZ, self.CHZ = CHb, CZb, CHZb
            return
        nt = na + nb
        dh = muh_b - self.muh
        dz = muz_b - self.muz
        cross = na * nb / nt
        self.CH = self.CH + CHb + cross * dh.unsqueeze(1) @ dh.unsqueeze(0)
        self.CZ = self.CZ + CZb + cross * dz.unsqueeze(1) @ dz.unsqueeze(0)
        self.CHZ = self.CHZ + CHZb + cross * dh.unsqueeze(1) @ dz.unsqueeze(0)
        self.muh = (na * self.muh + nb * muh_b) / nt
        self.muz = (na * self.muz + nb * muz_b) / nt
        self.n = nt

    def moments(self):
        if self.n <= 0:
            return None
        return {"n": float(self.n), "mu_h": self.muh, "mu_z": self.muz,
                "CH": 0.5 * (self.CH + self.CH.t()),
                "CZ": 0.5 * (self.CZ + self.CZ.t()), "CHZ": self.CHZ}
