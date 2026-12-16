"""Shared primitives for DEV §4.1.13 S1/S2 trajectory-budget audits.

The probe is deliberately read-only and parameterized by checkpoint/eval data.
It measures numerical flow convergence, constant pullback-metric path costs,
paired CE and same-candidate selection decomposition.  It does not estimate
Riemannian curvature or provide a deployable semantic verifier.
"""
from __future__ import annotations

import hashlib
import math
from pathlib import Path

import numpy as np
import torch

from dev.common.ckpt import build_model, load_blob, text_content_mask
from dev.common.eval_set import load_fixed_eval
from training.losses import text_reconstruction_loss


def sha256_file(path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for block in iter(lambda: handle.read(8 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def bootstrap_mean(values, *, draws=2000, seed=123) -> dict:
    data = np.asarray([float(v) for v in values if math.isfinite(float(v))],
                      dtype=np.float64)
    if data.size == 0:
        return {"n": 0, "mean": None, "ci95": None}
    mean = float(data.mean())
    if draws <= 0 or data.size < 2:
        return {"n": int(data.size), "mean": mean, "ci95": None}
    rng = np.random.default_rng(seed)
    ix = rng.integers(0, data.size, size=(int(draws), data.size))
    samples = data[ix].mean(axis=1)
    return {"n": int(data.size), "mean": mean,
            "ci95": [float(x) for x in np.quantile(samples, [0.025, 0.975])]}


def paired_benefit(baseline, arm, *, draws=2000, seed=123,
                   higher_is_better=False) -> dict:
    """Paired benefit: positive means arm is better (lower CE by default)."""
    a = np.asarray(baseline, dtype=np.float64)
    b = np.asarray(arm, dtype=np.float64)
    if a.shape != b.shape or a.size == 0:
        raise ValueError("paired arrays must be nonempty and have equal shape")
    delta = b - a if higher_is_better else a - b
    out = {"n": int(delta.size), "benefit_mean": float(delta.mean()),
           "baseline_mean": float(a.mean()), "arm_mean": float(b.mean())}
    if draws > 0 and delta.size >= 2:
        rng = np.random.default_rng(seed)
        ix = rng.integers(0, delta.size, size=(int(draws), delta.size))
        samples = delta[ix].mean(axis=1)
        out["benefit_ci95"] = [
            float(x) for x in np.quantile(samples, [0.025, 0.975])]
    else:
        out["benefit_ci95"] = None
    return out


def target_mask(ids, tokenizer, pad_id, *, all_valid=False):
    valid = ids != pad_id
    if all_valid:
        return valid
    content = text_content_mask(ids, tokenizer, pad_id)
    order = content.long().cumsum(dim=1) - 1
    return content & (order % 2 == 1) & (content.sum() >= 4)


def ce_of(decoder, z, ids, pad_id, mask) -> float:
    loss, _, _ = text_reconstruction_loss(
        decoder, z, ids, pad_id, source_is_text=False, valid=None,
        loss_valid=mask)
    if not torch.isfinite(loss):
        raise RuntimeError("non-finite trajectory-budget CE")
    return float(loss.detach().float().cpu())


def metric_components(readout_weight, *, eps=1e-6):
    """Return V_r and singular values so Wv norms are preserved exactly."""
    weight = readout_weight.detach().float()
    _, singular, vh = torch.linalg.svd(weight, full_matrices=False)
    rank = int((singular > eps * singular.max()).sum().item())
    return vh[:rank].T.contiguous(), singular[:rank].contiguous()


def sample_trajectory(model, z0, *, steps, c, source_valid, vr=None,
                      singular=None, projection=None, solver="euler"):
    """Euler/midpoint/Heun rollout with read-only path accounting.

    Returns the endpoint and normalized Euclidean/head-pullback path costs.
    The recurrence mirrors model.flow.euler_sample; no production state is
    mutated and no gradient is recorded.
    """
    if solver not in {"euler", "midpoint", "heun"}:
        raise ValueError("trajectory accounting supports euler/midpoint/heun")
    velocity = model.velocity
    b = z0.size(0)
    dt = 1.0 / max(1, int(steps))

    def eval_at(z, t):
        if source_valid is None:
            return velocity(z, t, c=c)
        return velocity(z, t, c=c, source_valid=source_valid)

    def project(v):
        return v if projection is None else projection(v)

    z = z0
    l2 = 0.0
    lg = 0.0
    n_eval = 0
    per_step = []
    for i in range(int(steps)):
        t = torch.full((b,), i * dt, device=z.device)
        if solver == "euler":
            v = project(eval_at(z, t))
            dz = v * dt
            n_eval += 1
        elif solver == "midpoint":
            k1 = project(eval_at(z, t))
            k2 = project(eval_at(z + 0.5 * k1 * dt, t + 0.5 * dt))
            dz = k2 * dt
            n_eval += 2
        else:
            k1 = project(eval_at(z, t))
            k2 = project(eval_at(z + k1 * dt, t + dt))
            dz = 0.5 * (k1 + k2) * dt
            n_eval += 2
        flat = dz.float()
        # Per-active-row RMS of the vector norm: sqrt(mean_L ||dz_l||²).
        # B is one in this probe.  Unlike mean-over-d, this makes s_i=1,r=d
        # exactly coincide with the Euclidean path cost.
        step_l2 = float(torch.sqrt(
            flat.square().sum(dim=-1).mean().clamp_min(0)).cpu())
        if vr is not None and singular is not None:
            coeff = (flat @ vr) * singular.to(flat.dtype)
            step_g = float(torch.sqrt(
                coeff.square().sum(dim=-1).mean().clamp_min(0)).cpu())
        else:
            step_g = step_l2
        l2 += step_l2
        lg += step_g
        per_step.append({"l2": step_l2, "lg": step_g})
        z = z + dz
    return {"z": z, "l2": l2, "lg": lg, "n_velocity_eval": n_eval,
            "steps": int(steps), "per_step": per_step}


def noise_for(model, target_len, source_z, *, seed):
    gen = torch.Generator(device="cpu").manual_seed(int(seed))
    return torch.randn(1, int(target_len), int(model.dim), generator=gen).to(
        device=source_z.device, dtype=source_z.dtype)


def fm_residual(model, ids, image, pad_id, *, seed=9173):
    """Held-out conditional FM residual using the training EMA target/c.

    Training uses ``z1=txt_tgt`` and ``c=img_tgt`` (see losses.py around
    flow_cond_t), not online text Z.  We evaluate at fixed t=0.5 and one
    deterministic noise draw; this is a residual diagnostic, not an estimate
    of the full random-t training loss.
    """
    with torch.no_grad():
        target_dtype = next(model.image_target.parameters()).dtype
        z1, target_valid = model.text_target(ids, pad_id=pad_id)
        c, source_valid = model.image_target(image.to(dtype=target_dtype))
        gen = torch.Generator(device="cpu").manual_seed(int(seed))
        z0 = torch.randn(z1.shape, generator=gen).to(z1.device, z1.dtype)
        t = torch.full((ids.size(0),), 0.5, device=ids.device)
        zt = 0.5 * (z0 + z1)
        pred = model.velocity(zt, t, c=c, source_valid=source_valid)
        target = z1 - z0
        keep = target_valid.unsqueeze(-1).to(pred.dtype)
        denom = keep.sum().clamp_min(1.0) * pred.size(-1)
        mse = ((pred - target).float().square() * keep).sum() / denom
        target_mse = (target.float().square() * keep).sum() / denom
        return {"velocity_rmse": float(torch.sqrt(mse).cpu()),
                "target_rms": float(torch.sqrt(target_mse).cpu()),
                "protocol": "EMA text_target z1 + image_target c; t=0.5; all non-pad target positions"}


def selection_summary(ces, l2, lg):
    """Same-pool oracle/random/path-selector decomposition for one query."""
    import numpy as np
    losses = np.asarray(ces, dtype=np.float64)
    l2a = np.asarray(l2, dtype=np.float64)
    lga = np.asarray(lg, dtype=np.float64)
    if losses.ndim != 1 or losses.size == 0 or l2a.shape != losses.shape or lga.shape != losses.shape:
        raise ValueError("candidate CE/path arrays must be equal nonempty 1-D")
    i_best = int(losses.argmin())
    i_l2 = int(l2a.argmin())
    i_lg = int(lga.argmin())
    mean = float(losses.mean())
    return {
        "k": int(losses.size),
        "mean_ce": mean,
        "oracle_ce": float(losses[i_best]),
        "oracle_index": i_best,
        "l2_selected_ce": float(losses[i_l2]),
        "lg_selected_ce": float(losses[i_lg]),
        "l2_selected_index": i_l2,
        "lg_selected_index": i_lg,
        "l2_selection_gain": mean - float(losses[i_l2]),
        "lg_selection_gain": mean - float(losses[i_lg]),
        "l2_regret": float(losses[i_l2] - losses[i_best]),
        "lg_regret": float(losses[i_lg] - losses[i_best]),
        "l2_lg_same_index": bool(i_l2 == i_lg),
        "ce_spread": float(losses.max() - losses.min()),
    }


def self_check() -> dict:
    """V6 CPU positive controls; no checkpoint or dataset required."""
    import numpy as np
    q, delta, x0 = 0.5, 1.0, 0.0
    values = []
    x = x0
    for k in range(7):
        if k:
            x = q * x + delta
        closed = q**k * x0 + delta * sum(q**i for i in range(k))
        assert abs(x - closed) < 1e-12
        values.append(x)
    assert abs(values[-1] - (2.0 - 2.0**-5)) < 1e-12

    a, b = 2.0, 1.0
    s_star = a / (a + b)
    assert abs(s_star - 2.0 / 3.0) < 1e-12
    assert abs(0.5 - 1.0 / 2.0) < 1e-12
    assert a * b / (a + b) >= 0

    assert selection_summary([3.0, 1.0, 2.0], [3.0, 2.0, 1.0],
                             [3.0, 2.0, 1.0])["oracle_ce"] == 1.0
    empty = selection_summary([5.0], [1.0], [1.0])
    assert empty["oracle_ce"] == 5.0 and empty["l2_regret"] == 0.0

    rng = np.random.default_rng(7)
    x = rng.normal(size=(20, 3))
    # Isotropic scaling preserves pairwise ordering exactly up to float error.
    d0 = ((x[:, None] - x[None, :]) ** 2).sum(-1)
    d1 = 4.0 * d0
    assert np.all((d0[:, :, None] <= d0[None, :, :]) ==
                   (d1[:, :, None] <= d1[None, :, :]))
    return {"pass": True, "affine_iterates": values,
            "biased_limit": delta / (1 - q), "projection_s_star": s_star,
            "checks": ["affine_bias", "constrained_projection",
                       "selection_oracle", "isotropic_order"]}


def run_audit(args) -> dict:
    if args.k <= 0 or not args.steps_list:
        raise ValueError("k and steps-list must be positive/nonempty")
    device = torch.device(args.device)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA requested but unavailable")
    blob = load_blob(args.ckpt)
    cfg, tokenizer, model = build_model(blob, device)
    if tokenizer is None:
        raise RuntimeError("checkpoint has no tokenizer")
    if model.velocity is None:
        raise RuntimeError("checkpoint has no velocity field")
    del blob
    if device.type == "cpu":
        model.float()
    model.eval()
    model.text_decoder.float()
    pad_id = int(tokenizer.pad_id)
    images, text_ids, _captions, eval_meta = load_fixed_eval(args.eval_pt)
    rows = []
    reference = []
    steps_values = [int(x) for x in args.steps_list.split(",") if x.strip()]
    primary_steps = max(steps_values)

    vr, singular = metric_components(model.text_decoder.head.weight)
    vr = vr.to(device)
    singular = singular.to(device)
    cache = getattr(model, "_flow_projection_cache", None)
    if cache is None:
        cache = {}
        model._flow_projection_cache = cache
    projection = None
    if args.use_projection:
        projection = None  # only populated for non-identity rank below
        from model.flow import cached_projection
        projection = cached_projection(cache, "text", model.text_decoder.head.weight)

    for i in range(args.samples):
        own_row = args.skip + i
        donor_row = own_row + 1
        if donor_row >= int(images.size(0)):
            break
        image = images[own_row].float().div(255.0).unsqueeze(0).to(device)
        donor_image = images[donor_row].float().div(255.0).unsqueeze(0).to(device)
        ids = text_ids[own_row].long().unsqueeze(0).to(device)
        donor_ids = text_ids[donor_row].long().unsqueeze(0).to(device)
        valid = ids != pad_id
        content = text_content_mask(ids, tokenizer, pad_id)
        target = target_mask(ids, tokenizer, pad_id,
                             all_valid=args.all_valid_targets)
        donor_target = target_mask(
            donor_ids, tokenizer, pad_id, all_valid=args.all_valid_targets)
        if int(target.sum()) == 0:
            continue
        query = ids.clone()
        query[content if not args.all_valid_targets else valid] = int(tokenizer.mask_id)
        param_dtype = next(model.image_online.parameters()).dtype
        with torch.no_grad():
            query_z, _ = model.text_online(query, pad_id=pad_id)
            image_z, image_valid = model.image_online(image.to(dtype=param_dtype))
            donor_z, donor_valid = model.image_online(donor_image.to(dtype=param_dtype))
            base_z = model.txt_from_img(query_z, image_z, q_valid=valid,
                                        source_valid=image_valid)
            base_ce = ce_of(model.text_decoder, base_z, ids, pad_id, target)
            fm = fm_residual(model, ids, image, pad_id,
                             seed=args.seed + 100003 * i + 7919)

        row = {"query": own_row, "donor": donor_row,
               "n_target_tokens": int(target.sum()), "base_own_ce": base_ce,
               "fm": fm, "depths": {}}
        for nf in steps_values:
            own_candidates = []
            shuf_candidates = []
            for j in range(args.k):
                seed = args.seed + 100003 * i + 101 * j
                z0 = noise_for(model, ids.size(1), image_z, seed=seed)
                with torch.no_grad():
                    traj = sample_trajectory(
                        model, z0, steps=nf, c=image_z,
                        source_valid=image_valid, vr=vr, singular=singular,
                        projection=projection, solver=args.solver)
                    ce = ce_of(model.text_decoder, traj["z"], ids, pad_id, target)
                    own_candidates.append({k: traj[k] for k in ("l2", "lg", "n_velocity_eval")})
                    own_candidates[-1]["ce"] = ce
                    if int(donor_target.sum()) > 0:
                        own_candidates[-1]["donor_target_ce"] = ce_of(
                            model.text_decoder, traj["z"], donor_ids, pad_id,
                            donor_target)
                if args.include_shuffled:
                    z0s = noise_for(model, ids.size(1), donor_z, seed=seed)
                    with torch.no_grad():
                        traj_s = sample_trajectory(
                            model, z0s, steps=nf, c=donor_z,
                            source_valid=donor_valid, vr=vr, singular=singular,
                            projection=projection, solver=args.solver)
                        ce_s = ce_of(model.text_decoder, traj_s["z"], ids, pad_id, target)
                        shuf_candidates.append({"l2": traj_s["l2"], "lg": traj_s["lg"],
                                                "ce": ce_s})
            own_sel = selection_summary(
                [x["ce"] for x in own_candidates],
                [x["l2"] for x in own_candidates],
                [x["lg"] for x in own_candidates])
            depth_row = {"own": own_sel,
                         "own_candidates": own_candidates}
            if all("donor_target_ce" in c for c in own_candidates):
                null_index = int(np.argmin([
                    c["donor_target_ce"] for c in own_candidates]))
                null_ce = float(own_candidates[null_index]["ce"])
                depth_row["donor_target_selector"] = {
                    "selected_index": null_index,
                    "own_target_ce": null_ce,
                    "selection_gain_vs_mean": own_sel["mean_ce"] - null_ce,
                    "regret_vs_oracle": null_ce - own_sel["oracle_ce"],
                    "same_as_oracle_index": bool(
                        null_index == own_sel["oracle_index"]),
                }
            if shuf_candidates:
                depth_row["shuffled"] = selection_summary(
                    [x["ce"] for x in shuf_candidates],
                    [x["l2"] for x in shuf_candidates],
                    [x["lg"] for x in shuf_candidates])
                depth_row["oracle_best_gap_shuf_minus_own"] = (
                    depth_row["shuffled"]["oracle_ce"] - own_sel["oracle_ce"])
            row["depths"][str(nf)] = depth_row

        if args.reference_steps > primary_steps and i < args.reference_samples:
            z0 = noise_for(model, ids.size(1), image_z,
                           seed=args.seed + 100003 * i)
            with torch.no_grad():
                ref = sample_trajectory(
                    model, z0, steps=args.reference_steps, c=image_z,
                    source_valid=image_valid, projection=projection,
                    solver=args.solver)
            ref_z = ref["z"]
            ref_row = {}
            # Re-run only j=0 at each Nf to compare exactly matched noise.
            for nf in steps_values:
                z0 = noise_for(model, ids.size(1), image_z,
                               seed=args.seed + 100003 * i)
                with torch.no_grad():
                    cur = sample_trajectory(
                        model, z0, steps=nf, c=image_z,
                        source_valid=image_valid, projection=projection,
                        solver=args.solver)
                    dist = torch.sqrt((cur["z"].float() - ref_z.float()).square().mean())
                ref_row[str(nf)] = float(dist.cpu())
            row["reference_endpoint_rms"] = ref_row
            reference.append({"query": own_row, **ref_row})
        rows.append(row)
        print(f"[trajectory-budget] {i+1}/{args.samples} query={own_row} "
              f"base={base_ce:.4f} fm_rmse={fm['velocity_rmse']:.4f}", flush=True)

    if not rows:
        raise RuntimeError("no eligible query rows")

    summary = {"n_rows": len(rows), "depths": {}}
    for nf in steps_values:
        key = str(nf)
        own = [r["depths"][key]["own"] for r in rows]
        entry = {
            "own_mean_ce": bootstrap_mean([x["mean_ce"] for x in own],
                                          draws=args.bootstrap, seed=args.seed),
            "oracle_ce": bootstrap_mean([x["oracle_ce"] for x in own],
                                        draws=args.bootstrap, seed=args.seed),
            "l2_selected_ce": bootstrap_mean([x["l2_selected_ce"] for x in own],
                                             draws=args.bootstrap, seed=args.seed),
            "lg_selected_ce": bootstrap_mean([x["lg_selected_ce"] for x in own],
                                             draws=args.bootstrap, seed=args.seed),
            "l2_vs_lg_benefit": paired_benefit(
                [x["l2_selected_ce"] for x in own],
                [x["lg_selected_ce"] for x in own],
                draws=args.bootstrap, seed=args.seed),
            "oracle_headroom_mean": float(np.mean([
                x["mean_ce"] - x["oracle_ce"] for x in own])),
            "oracle_headroom": bootstrap_mean([
                x["mean_ce"] - x["oracle_ce"] for x in own],
                draws=args.bootstrap, seed=args.seed),
            "l2_regret": bootstrap_mean([x["l2_regret"] for x in own],
                                         draws=args.bootstrap, seed=args.seed),
            "lg_regret": bootstrap_mean([x["lg_regret"] for x in own],
                                        draws=args.bootstrap, seed=args.seed),
            "l2_regret_mean": float(np.mean([x["l2_regret"] for x in own])),
            "lg_regret_mean": float(np.mean([x["lg_regret"] for x in own])),
            "donor_target_selector_ce": bootstrap_mean([
                r["depths"][key]["donor_target_selector"]["own_target_ce"]
                for r in rows if "donor_target_selector" in r["depths"][key]],
                draws=args.bootstrap, seed=args.seed),
            "donor_target_selector_gain": bootstrap_mean([
                r["depths"][key]["donor_target_selector"]["selection_gain_vs_mean"]
                for r in rows if "donor_target_selector" in r["depths"][key]],
                draws=args.bootstrap, seed=args.seed)
                if any("donor_target_selector" in r["depths"][key] for r in rows) else None,
            "donor_target_selector_regret": bootstrap_mean([
                r["depths"][key]["donor_target_selector"]["regret_vs_oracle"]
                for r in rows if "donor_target_selector" in r["depths"][key]],
                draws=args.bootstrap, seed=args.seed)
                if any("donor_target_selector" in r["depths"][key] for r in rows) else None,
            "l2_lg_same_index_rate": float(np.mean([x["l2_lg_same_index"] for x in own])),
            "path_length_l2_mean": float(np.mean([
                c["l2"] for r in rows for c in r["depths"][key]["own_candidates"]])),
            "path_length_lg_mean": float(np.mean([
                c["lg"] for r in rows for c in r["depths"][key]["own_candidates"]])),
        }
        if args.include_shuffled:
            gaps = [r["depths"][key]["oracle_best_gap_shuf_minus_own"]
                    for r in rows if "oracle_best_gap_shuf_minus_own" in r["depths"][key]]
            entry["oracle_best_gap_shuf_minus_own"] = bootstrap_mean(
                gaps, draws=args.bootstrap, seed=args.seed)
        summary["depths"][key] = entry
    baseline_nf = str(steps_values[0])
    summary["paired_nf_benefit_vs_" + baseline_nf] = {}
    for nf in steps_values[1:]:
        key = str(nf)
        summary["paired_nf_benefit_vs_" + baseline_nf][key] = paired_benefit(
            [r["depths"][baseline_nf]["own"]["mean_ce"] for r in rows],
            [r["depths"][key]["own"]["mean_ce"] for r in rows],
            draws=args.bootstrap, seed=args.seed)
    if reference:
        summary["reference_endpoint_rms"] = {
            nf: bootstrap_mean([r[nf] for r in reference], draws=args.bootstrap,
                               seed=args.seed)
            for nf in steps_values}
    summary["fm_residual"] = {
        "velocity_rmse": bootstrap_mean([r["fm"]["velocity_rmse"] for r in rows],
                                        draws=args.bootstrap, seed=args.seed),
        "target_rms": bootstrap_mean([r["fm"]["target_rms"] for r in rows],
                                     draws=args.bootstrap, seed=args.seed),
    }
    return {
        "schema": "trajectory-budget/v1",
        "math": "DEV §4.1.13 V0–V6; finite read-only diagnostics, no curvature proof",
        "ckpt": str(args.ckpt), "ckpt_sha256": sha256_file(args.ckpt),
        "eval_pt": str(args.eval_pt), "eval_pt_sha256": sha256_file(args.eval_pt),
        "eval_meta": eval_meta,
        "protocol": vars(args),
        "metric": {"rank": int(vr.size(1)), "d": int(vr.size(0)),
                   "singular_values": [float(x) for x in singular.detach().cpu()],
                   "isotropic_c": float((singular.float() ** 2).mean().cpu()),
                   "path_definition": "sum over outer solver steps of sqrt(mean_L ||dz_l||²) and sqrt(mean_L ||(dz_l @ Vr) * singular||²); not continuous geodesic length"},
        "summary": summary,
        "rows": rows,
        "boundary": (
            "No gradients/optimizer/EMA/checkpoint writes. CE uses gold targets "
            "for offline evaluation and oracle only. Path selectors minimize "
            "L2 or constant head pullback length; they are not learned verifiers. "
            "G(z) curvature, deployable S2 verification, semantic correctness, "
            "training stability and GPU speedup are not established."),
    }
