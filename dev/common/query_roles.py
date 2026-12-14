"""Q/V/H role accounting for same-query JEPA context audits.

Q = fixed query, V = visible non-query at this context level,
H = hidden non-query.  Role *contributions* use one shared denominator
``N_all_valid`` so Q+V+H=L_all; role *means* divide by N_role.
"""

from __future__ import annotations

import torch


ROLES = ("Q", "V", "H")


def role_masks(query, visible, eligible):
    q = query & eligible
    nonquery = eligible & ~q
    v = nonquery & visible
    h = nonquery & ~visible
    return {"Q": q, "V": v, "H": h, "all": eligible, "nonquery": nonquery}


def energy_matrix(pred, target, eps=1e-8):
    p = pred.detach().float()
    y = target.detach().float()
    return 1.0 - torch.nn.functional.cosine_similarity(p, y, dim=-1, eps=eps)


def role_values(energy, masks):
    """Per-row sums/counts; supports B>1 and keeps empty roles explicit."""
    if energy.shape != masks["all"].shape:
        raise ValueError("energy and role mask shapes differ")
    rows = []
    for b in range(int(energy.shape[0])):
        item = {}
        n_all = int(masks["all"][b].sum())
        item["n_all"] = n_all
        for role in ROLES:
            mask = masks[role][b]
            n = int(mask.sum())
            total = float((energy[b] * mask.to(energy.dtype)).sum())
            item[f"n_{role}"] = n
            item[f"sum_{role}"] = total
            item[f"mean_{role}"] = total / n if n else None
        item["sum_all"] = float((energy[b] * masks["all"][b].to(energy.dtype)).sum())
        item["mean_all"] = item["sum_all"] / n_all if n_all else None
        n_nq = int(masks["nonquery"][b].sum())
        sum_nq = float((energy[b] * masks["nonquery"][b].to(energy.dtype)).sum())
        item["n_nonquery"] = n_nq
        item["sum_nonquery"] = sum_nq
        item["mean_nonquery"] = sum_nq / n_nq if n_nq else None
        rows.append(item)
    return rows


def aggregate_rows(rows):
    """Aggregate per-row sums; empty role mean is None, never fake zero."""
    out = {"n_sequences": len(rows)}
    n_all = sum(r["n_all"] for r in rows)
    out["n_all"] = n_all
    out["sum_all"] = sum(r["sum_all"] for r in rows)
    out["L_all"] = out["sum_all"] / n_all if n_all else None
    for role in ROLES:
        n = sum(r[f"n_{role}"] for r in rows)
        total = sum(r[f"sum_{role}"] for r in rows)
        out[f"n_{role}"] = n
        out[f"sum_{role}"] = total
        out[f"mean_{role}"] = total / n if n else None
        seq_values = [r[f"mean_{role}"] for r in rows if r[f"mean_{role}"] is not None]
        out[f"sequence_mean_{role}"] = (
            sum(seq_values) / len(seq_values) if seq_values else None)
        out[f"n_nonempty_{role}_sequences"] = len(seq_values)
        out[f"contribution_{role}"] = total / n_all if n_all else None
    n_nq = sum(r["n_nonquery"] for r in rows)
    sum_nq = sum(r["sum_nonquery"] for r in rows)
    out["n_nonquery"] = n_nq
    out["mean_nonquery"] = sum_nq / n_nq if n_nq else None
    nq_seq = [r["mean_nonquery"] for r in rows if r["mean_nonquery"] is not None]
    out["sequence_mean_nonquery"] = sum(nq_seq) / len(nq_seq) if nq_seq else None
    all_seq = [r["mean_all"] for r in rows if r["mean_all"] is not None]
    out["sequence_mean_all"] = sum(all_seq) / len(all_seq) if all_seq else None
    contributions = [out[f"contribution_{r}"] for r in ROLES]
    if n_all and all(v is not None for v in contributions):
        out["role_contribution_sum"] = sum(contributions)
        out["reconciliation_abs"] = abs(out["role_contribution_sum"] - out["L_all"])
    else:
        out["reconciliation_abs"] = None
    return out


def paired_bootstrap_delta(clean, permuted, *, seed=288, replicates=2000,
                           comparison="perturbed_minus_clean",
                           metric="sequence-level mean cosine distance"):
    """Paired sequence-level perturbed-minus-base lower-is-better bootstrap."""
    pairs = [(c, p) for c, p in zip(clean, permuted)
             if c is not None and p is not None]
    if not pairs:
        return {"valid": False, "reason": "NO_PAIRED_SEQUENCES"}
    deltas = torch.tensor([p - c for c, p in pairs], dtype=torch.float64)
    n = int(deltas.numel())
    generator = torch.Generator().manual_seed(seed)
    means = []
    for _ in range(int(replicates)):
        idx = torch.randint(0, n, (n,), generator=generator)
        means.append(float(deltas[idx].mean()))
    means.sort()
    lo = means[int(0.025 * (len(means) - 1))]
    hi = means[int(0.975 * (len(means) - 1))]
    return {
        "valid": True,
        "n": n,
        "comparison": comparison,
        "delta_mean": float(deltas.mean()),
        "delta_median": float(deltas.median()),
        # All audited losses are lower-is-better.  Positive b-a therefore
        # means the perturbed arm is worse, not improved.
        "worse_by_perturbation": int((deltas > 0).sum()),
        "improved_by_perturbation": int((deltas < 0).sum()),
        "unchanged": int((deltas == 0).sum()),
        "bootstrap_95_ci": [lo, hi],
        "replicates": int(replicates),
        "seed": seed,
        "unit": f"paired {metric}; positive means perturbation hurts",
    }


def length_bucket(length, edges=(8, 11)):
    if length <= edges[0]:
        return "short"
    if length <= edges[1]:
        return "middle"
    return "long"
