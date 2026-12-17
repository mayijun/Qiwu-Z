"""Shared primitives for DEV §4.1.13 S1/S2 trajectory-budget audits.

The probe is deliberately read-only and parameterized by checkpoint/eval data.
It measures numerical flow convergence, constant pullback-metric path costs,
paired CE, same-candidate selection decomposition, and (V7) conditional
velocity residuals with a source-sensitivity / re-init provenance control.
It does not estimate Riemannian curvature or provide a deployable semantic
verifier.
"""
from __future__ import annotations

import hashlib
import json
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
                      singular=None, projection=None, solver="euler",
                      record_path=False):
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
    path_states = []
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
        if record_path:
            path_states.append((z.detach(), dz.detach()))
        z = z + dz
    result = {"z": z, "l2": l2, "lg": lg, "n_velocity_eval": n_eval,
              "steps": int(steps), "per_step": per_step}
    if record_path:
        result["path_states"] = path_states
    return result


def hidden_directional_speed(model, z, dz, *, eps=1e-3):
    """Central finite-diff norm of J_h(z) dz for the text decoder hidden h.

    This is a directional output-geometry sketch, not a full Jacobian or a
    curvature estimate.  Two decoder forwards per evaluation; no autograd.
    """
    decoder = model.text_decoder
    with torch.no_grad():
        hp = decoder(z.float() + eps * dz.float(), return_logits=False)
        hm = decoder(z.float() - eps * dz.float(), return_logits=False)
        jdz = (hp - hm) / (2.0 * eps)
        return float(torch.sqrt(
            jdz.float().square().sum(dim=-1).mean().clamp_min(0)).cpu())


def noise_for(model, target_len, source_z, *, seed):
    gen = torch.Generator(device="cpu").manual_seed(int(seed))
    return torch.randn(1, int(target_len), int(model.dim), generator=gen).to(
        device=source_z.device, dtype=source_z.dtype)


def _masked_rms(value, keep) -> float:
    """RMS over active target rows and channels; keep is [B, L] in 0/1."""
    weight = keep.unsqueeze(-1).to(value.dtype)
    denom = weight.sum().clamp_min(1.0) * value.size(-1)
    return float(torch.sqrt(
        (value.float().square() * weight).sum() / denom).cpu())


def fm_condition_residuals(model, ids, image, donor_image, pad_id, *,
                           t_values=(0.1, 0.5, 0.9), seed=9173) -> dict:
    """V7 conditional FM residual and source sensitivity (read-only).

    The independent flow stage in ``model._forward_flow`` regresses
    ``u = z1 - z0`` with ``z1 = EMA text target`` and ``c = online image
    encoding`` (see ``model/jepa.py`` ``_forward_flow``).  This probe therefore
    evaluates ``c_on`` as the primary arm and keeps ``c_tgt`` (EMA image
    encoder), ``c_shuf`` (donor online), ``c_zero`` (zero condition with the
    own validity mask) and ``c_none`` (no condition argument) as controls.

    Residuals are reported at fixed time points on one deterministic noise
    draw, so they are a conditional-speed diagnostic rather than the random-t
    training loss.  ``S_v`` is the source sensitivity of the velocity itself.
    """
    velocity = model.velocity
    vel_dtype = next(velocity.parameters()).dtype
    with torch.no_grad():
        z1, target_valid = model.text_target(ids, pad_id=pad_id)
        c_on, valid_on = model.image_online(image.to(dtype=vel_dtype))
        c_tgt, valid_tgt = model.image_target(image.to(dtype=vel_dtype))
        c_shuf, valid_shuf = model.image_online(donor_image.to(dtype=vel_dtype))
        c_zero = torch.zeros_like(c_on)
        gen = torch.Generator(device="cpu").manual_seed(int(seed))
        z0 = torch.randn(z1.shape, generator=gen).to(z1.device, z1.dtype)
        z0 = z0.to(vel_dtype)
        z1 = z1.to(vel_dtype)
        keep = target_valid.to(torch.bool)
        target = z1 - z0
        out = {}
        for t_scalar in t_values:
            t = float(t_scalar)
            zt = (1.0 - t) * z0 + t * z1
            tt = torch.full((ids.size(0),), t, device=ids.device)
            v_on = velocity(zt, tt, c=c_on, source_valid=valid_on)
            v_tgt = velocity(zt, tt, c=c_tgt, source_valid=valid_tgt)
            v_shuf = velocity(zt, tt, c=c_shuf, source_valid=valid_shuf)
            v_zero = velocity(zt, tt, c=c_zero, source_valid=valid_on)
            v_none = velocity(zt, tt, c=None)
            sv_num = _masked_rms(v_on - v_shuf, keep) ** 2
            sv_den = _masked_rms(v_on, keep) ** 2 + 1e-12
            out[str(t)] = {
                "residual": {
                    "on": _masked_rms(v_on - target, keep),
                    "tgt": _masked_rms(v_tgt - target, keep),
                    "shuf": _masked_rms(v_shuf - target, keep),
                    "zero": _masked_rms(v_zero - target, keep),
                    "none": _masked_rms(v_none - target, keep),
                },
                "velocity_rms": {"on": _masked_rms(v_on, keep),
                                 "none": _masked_rms(v_none, keep)},
                "source_sensitivity": float(sv_num / sv_den),
                "target_rms": _masked_rms(target, keep),
            }
    return {"t": out,
            "protocol": ("z1=EMA text_target; zt=(1-t)z0+t z1; u=z1-z0; "
                         "c_on/c_shuf=online image encoder (own/donor), "
                         "c_tgt=EMA image encoder, c_zero=0 with own mask, "
                         "c_none=c omitted; single deterministic z0 draw; "
                         "RMS over non-pad target rows; S_v=|v_on-v_shuf|^2/"
                         "(|v_on|^2+1e-12)")}


def velocity_reinit_control(model, zt, t, c, source_valid, *, seed=4242) -> dict:
    """V7-2 control: does the loaded velocity weight actually drive outputs?

    Replaces every velocity parameter by a deterministic random draw with the
    same per-tensor scale, re-runs one forward, then restores the original
    state dict exactly.  A near-zero ``relative_shift`` means the weights are
    not participating (unloaded or bypassed); a nonzero shift only proves
    participation, never sufficiency of training.
    """
    velocity = model.velocity
    original = {k: v.detach().clone() for k, v in velocity.state_dict().items()}
    gen = torch.Generator(device="cpu").manual_seed(int(seed))
    with torch.no_grad():
        base = velocity(zt, t, c=c, source_valid=source_valid).detach().float()
        for _name, param in velocity.named_parameters():
            if param.dim() == 0:
                continue
            scale = float(param.detach().float().std().cpu())
            noise = torch.randn(param.shape, generator=gen, dtype=torch.float32)
            param.copy_((noise * (scale if scale > 0 else 1.0)).to(
                device=param.device, dtype=param.dtype))
        pert = velocity(zt, t, c=c, source_valid=source_valid).detach().float()
        velocity.load_state_dict(original)
    restored = all(torch.equal(original[k], v)
                   for k, v in velocity.state_dict().items())
    base_rms = float(torch.sqrt(base.square().mean().clamp_min(1e-12)).cpu())
    diff_rms = float(torch.sqrt(
        (pert - base).square().mean().clamp_min(1e-12)).cpu())
    return {"velocity_rms": base_rms, "reinit_rms_diff": diff_rms,
            "relative_shift": diff_rms / max(base_rms, 1e-12),
            "restored_exactly": bool(restored),
            "boundary": ("nonzero shift只证明权重参与计算，不证明训练充分；"
                         "该对照不写盘、不改 checkpoint")}


def checkpoint_source_audit(blob, model) -> dict:
    """V7-1 provenance fields available inside the checkpoint (read-only).

    ``init_from`` is not persisted by ``save_checkpoint``; the init chain and
    training log must be traced outside the checkpoint.
    """
    cfg = blob.get("cfg") or {}

    def _cfg(name):
        if hasattr(cfg, name):
            return getattr(cfg, name)
        if isinstance(cfg, dict):
            return cfg.get(name)
        return None

    flow_optimizer = blob.get("flow_optimizer")
    param_groups = None
    if isinstance(flow_optimizer, dict):
        groups = flow_optimizer.get("param_groups") or []
        param_groups = [{"lr": g.get("lr"), "n_params": len(g.get("params") or []),
                         "weight_decay": g.get("weight_decay")}
                        for g in groups]
    flow_step = int(blob.get("flow_step", -1))
    return {
        "train_step": int(blob.get("step", -1)),
        "flow_step": flow_step,
        "flow_target_steps": int(blob.get("flow_target_steps", -1)),
        "has_flow_optimizer_state": isinstance(flow_optimizer, dict),
        "flow_optimizer_param_groups": param_groups,
        "cfg_flow_enabled": _cfg("flow_enabled"),
        "cfg_flow_cond_enabled": _cfg("flow_cond_enabled"),
        "cfg_flow_weight": _cfg("flow_weight"),
        "cfg_flow_cond_weight": _cfg("flow_cond_weight"),
        "has_velocity_module": getattr(model, "velocity", None) is not None,
        "provenance_status": "U" if flow_step <= 0 else "T-flow-stage",
        "boundary": ("init-from 链与训练日志不在 checkpoint 内；flow_step>0 只说明"
                     "独立 Flow 阶段执行过，仍需与 run 日志/产物对应"),
    }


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
    source_audit = checkpoint_source_audit(blob, model)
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
    done_queries = set()
    if getattr(args, "resume", False) and getattr(args, "output", None):
        resume_path = Path(args.output)
        if resume_path.exists():
            old = json.loads(resume_path.read_text(encoding="utf-8"))
            if old.get("schema") != "trajectory-budget/rows-checkpoint/v1":
                raise ValueError("resume 文件不是逐行 checkpoint")
            old_proto = old.get("protocol") or {}
            for key in ("ckpt", "eval_pt", "samples", "skip", "k", "steps_list",
                        "solver", "seed", "include_shuffled", "use_projection",
                        "all_valid_targets", "reference_steps", "fm_t",
                        "reinit_control"):
                if old_proto.get(key) != vars(args).get(key):
                    raise ValueError(f"resume 协议不一致字段: {key}")
            rows = list(old.get("rows") or [])
            done_queries = {int(r["query"]) for r in rows}
            for row in rows:
                if "reference_endpoint_rms" in row:
                    reference.append({"query": row["query"],
                                     **row["reference_endpoint_rms"]})
            print(f"[trajectory-budget] resume {len(rows)} completed rows",
                  flush=True)

    vr, singular = metric_components(model.text_decoder.head.weight)
    vr = vr.to(device)
    singular = singular.to(device)
    fm_t_values = [float(x) for x in str(args.fm_t).split(",") if x.strip()]
    if not fm_t_values:
        raise ValueError("--fm-t 必须给出至少一个时间点")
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
        if own_row in done_queries:
            continue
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
            fm = fm_condition_residuals(
                model, ids, image, donor_image, pad_id,
                t_values=fm_t_values, seed=args.seed + 100003 * i + 7919)

        row = {"query": own_row, "donor": donor_row,
               "n_target_tokens": int(target.sum()), "base_own_ce": base_ce,
               "fm": fm, "depths": {}}
        if getattr(args, "reinit_control", True) and i == 0:
            t0 = fm_t_values[0]
            with torch.no_grad():
                z1c, tgt_valid = model.text_target(ids, pad_id=pad_id)
                vel_dtype = next(model.velocity.parameters()).dtype
                z1c = z1c.to(vel_dtype)
                c_on, valid_on = model.image_online(image.to(dtype=vel_dtype))
                gen = torch.Generator(device="cpu").manual_seed(
                    int(args.seed) + 7919)
                z0c = torch.randn(z1c.shape, generator=gen).to(
                    z1c.device, z1c.dtype)
                ztc = (1.0 - t0) * z0c + t0 * z1c
                ttc = torch.full((ids.size(0),), t0, device=ids.device)
                row["velocity_reinit_control"] = velocity_reinit_control(
                    model, ztc, ttc, c_on, valid_on, seed=int(args.seed) + 4242)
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
                        projection=projection, solver=args.solver,
                        record_path=bool(getattr(args, "nonlinear_metric", False)
                        and i < getattr(args, "nonlinear_samples", 4)))
                    if traj.get("path_states"):
                        lh0 = 0.0
                        lhz = 0.0
                        for z_before, dz_step in traj["path_states"]:
                            lh0 += hidden_directional_speed(model, z0, dz_step)
                            lhz += hidden_directional_speed(model, z_before, dz_step)
                        traj["lh0"] = lh0
                        traj["lhz"] = lhz
                    ce = ce_of(model.text_decoder, traj["z"], ids, pad_id, target)
                    own_candidates.append({k: traj[k] for k in (
                        "l2", "lg", "n_velocity_eval") if k in traj})
                    for extra in ("lh0", "lhz"):
                        if extra in traj:
                            own_candidates[-1][extra] = traj[extra]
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
        if getattr(args, "output", None):
            checkpoint = {"schema": "trajectory-budget/rows-checkpoint/v1",
                          "completed": False, "protocol": vars(args), "rows": rows}
            out = Path(args.output)
            out.parent.mkdir(parents=True, exist_ok=True)
            tmp = out.with_suffix(out.suffix + ".tmp")
            tmp.write_text(json.dumps(checkpoint, ensure_ascii=False,
                                      allow_nan=False), encoding="utf-8")
            tmp.replace(out)
        print(f"[trajectory-budget] {i+1}/{args.samples} query={own_row} "
              f"base={base_ce:.4f} fm_on="
              f"{fm['t'][str(fm_t_values[0])]['residual']['on']:.4f}", flush=True)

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
        nonlinear = []
        for r in rows:
            candidates = r["depths"][key].get("own_candidates") or []
            if not candidates or not all("lh0" in c and "lhz" in c for c in candidates):
                continue
            i0 = int(np.argmin([c["lh0"] for c in candidates]))
            iz = int(np.argmin([c["lhz"] for c in candidates]))
            ib = int(np.argmin([c["ce"] for c in candidates]))
            nonlinear.append({
                "lh0_selected_ce": candidates[i0]["ce"],
                "lhz_selected_ce": candidates[iz]["ce"],
                "same_index": i0 == iz,
                "lhz_oracle_index": iz == ib,
                "lh0_regret": candidates[i0]["ce"] - candidates[ib]["ce"],
                "lhz_regret": candidates[iz]["ce"] - candidates[ib]["ce"],
            })
        if nonlinear:
            entry["nonlinear_hidden"] = {
                "n_rows": len(nonlinear),
                "frozen_vs_state_dependent_benefit": paired_benefit(
                    [x["lh0_selected_ce"] for x in nonlinear],
                    [x["lhz_selected_ce"] for x in nonlinear],
                    draws=args.bootstrap, seed=args.seed),
                "same_index_rate": float(np.mean([x["same_index"] for x in nonlinear])),
                "lhz_oracle_index_rate": float(np.mean([x["lhz_oracle_index"] for x in nonlinear])),
                "lh0_regret": bootstrap_mean([x["lh0_regret"] for x in nonlinear],
                                             draws=args.bootstrap, seed=args.seed),
                "lhz_regret": bootstrap_mean([x["lhz_regret"] for x in nonlinear],
                                             draws=args.bootstrap, seed=args.seed),
                "boundary": "finite-difference decoder hidden speed only; no curvature, logits metric or geodesic",
            }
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
            nf: bootstrap_mean([r[str(nf)] for r in reference], draws=args.bootstrap,
                               seed=args.seed)
            for nf in steps_values}
    fm_t_seen = sorted({k for r in rows for k in r["fm"]["t"]}, key=float)
    summary["fm_conditions"] = {}
    for t_key in fm_t_seen:
        present = [r["fm"]["t"][t_key] for r in rows if t_key in r["fm"]["t"]]
        if not present:
            continue
        entry = {
            "n_rows": len(present),
            "residual": {
                cond: bootstrap_mean([x["residual"][cond] for x in present],
                                     draws=args.bootstrap, seed=args.seed)
                for cond in ("on", "tgt", "shuf", "zero", "none")},
            "source_sensitivity": bootstrap_mean(
                [x["source_sensitivity"] for x in present],
                draws=args.bootstrap, seed=args.seed),
            "target_rms": bootstrap_mean([x["target_rms"] for x in present],
                                         draws=args.bootstrap, seed=args.seed),
            # positive means the EMA-target condition has the smaller residual
            "paired_on_minus_tgt": paired_benefit(
                [x["residual"]["on"] for x in present],
                [x["residual"]["tgt"] for x in present],
                draws=args.bootstrap, seed=args.seed),
            "paired_on_minus_none": paired_benefit(
                [x["residual"]["on"] for x in present],
                [x["residual"]["none"] for x in present],
                draws=args.bootstrap, seed=args.seed),
        }
        summary["fm_conditions"][t_key] = entry
    controls = [r["velocity_reinit_control"] for r in rows
                if "velocity_reinit_control" in r]
    if controls:
        summary["velocity_reinit_control"] = controls[0]
    return {
        "schema": "trajectory-budget/v2",
        "completed": True,
        "math": "DEV §4.1.13 V7–V10; finite read-only diagnostics, no curvature proof",
        "source_audit": source_audit,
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
            "Condition residuals use one deterministic z0 draw at fixed t and are "
            "not the random-t training loss; flow_step<=0 (provenance U) forbids "
            "any 'after training' claim. G(z) curvature, deployable S2 "
            "verification, semantic correctness, training stability and GPU "
            "speedup are not established."),
    }
