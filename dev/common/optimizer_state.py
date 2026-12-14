"""Small, dependency-light helpers for read-only optimizer-state attribution."""
from __future__ import annotations

import torch


def dequantize_adam8bit_state(state: dict, dequantize_blockwise,
                              *, blocksize: int | None = None) -> dict:
    """Decode a bitsandbytes AdamW8bit momentum state.

    ``dequantize_blockwise`` is injected so local CPU tests can import this
    module without bitsandbytes/CUDA.  Dense bf16/fp32 moments are returned
    unchanged.  The caller must verify parameter-order mapping first.

    Project checkpoints cast all floating optimizer tensors to bf16 when
    ``save_dtype=bf16``.  qmap/absmax are quantization metadata, not ordinary
    moments: restore fp32 before calling the official decoder (training resume
    already does this for the whole optimizer state).  ``blocksize`` must be
    supplied by the caller or inferred exactly as ``numel / len(absmax)`` from
    the saved state; the bitsandbytes default of 4096 is NOT valid for p0h's
    256-element blocks.  Non-finite decoded moments fail closed instead of
    producing a plausible but meaningless Adam direction.
    """
    out = {}
    for moment in ("state1", "state2"):
        value = state.get(moment)
        if value is None:
            raise ValueError(f"missing {moment}")
        if value.dtype == torch.uint8:
            absmax = state.get(f"absmax{moment[-1]}")
            code = state.get(f"qmap{moment[-1]}")
            if absmax is None or code is None:
                raise ValueError(f"missing quantization metadata for {moment}")
            if absmax.ndim != 1 or code.ndim != 1 or code.numel() != 256:
                raise ValueError(f"unexpected quantization metadata shape for {moment}: "
                                 f"absmax={tuple(absmax.shape)} code={tuple(code.shape)}")
            inferred = value.numel() // absmax.numel()
            if inferred <= 0 or value.numel() % absmax.numel():
                raise ValueError(f"invalid absmax block count for {moment}: "
                                 f"q={value.numel()} absmax={absmax.numel()}")
            actual_blocksize = inferred if blocksize is None else int(blocksize)
            if actual_blocksize != inferred:
                raise ValueError(
                    f"blocksize={actual_blocksize} does not match saved absmax: "
                    f"q={value.numel()} absmax={absmax.numel()} implies {inferred}")
            if not torch.cuda.is_available():
                raise ValueError(
                    "official blockwise dequantization requires CUDA in this diagnostics "
                    "path; refusing the non-finite CPU fallback")
            value = dequantize_blockwise(
                value.cuda(), absmax=absmax.float().cuda(),
                code=code.float().cuda(), blocksize=actual_blocksize)
        out[moment] = value.float()
        if not torch.isfinite(out[moment]).all():
            raise ValueError(f"non-finite decoded {moment}; quantization layout unverified")
    step = state.get("step")
    if torch.is_tensor(step):
        step = int(step.item())
    if not isinstance(step, int) or step <= 0:
        raise ValueError(f"invalid Adam step: {step!r}")
    out["step"] = step
    return out


def adamw_counterfactual_update(
    grad: torch.Tensor,
    param: torch.Tensor,
    first: dict,
    group: dict,
    *,
    step: int | None = None,
) -> dict:
    """Predict the next AdamW step for a *new* gradient, without stepping.

    The saved first/second moments are taken as the pre-step state at ``step``.
    Bias corrections use ``step + 1`` for the new update.  This is explicitly a
    counterfactual on newly observed data, not a reconstruction of the last
    historical update.  PAC alpha/t_alpha schedules are not extrapolated.
    """
    if grad.shape != param.shape:
        raise ValueError("grad/param shape mismatch")
    m = first["state1"].to(device=param.device, dtype=torch.float32)
    v = first["state2"].to(device=param.device, dtype=torch.float32)
    if m.shape != param.shape or v.shape != param.shape:
        raise ValueError("optimizer moment/parameter shape mismatch")
    beta1, beta2 = (float(x) for x in group.get("betas", (0.9, 0.999)))
    eps = float(group.get("eps", 1e-8))
    lr = float(group["lr"])
    weight_decay = float(group.get("weight_decay", 0.0))
    t = int(first["step"] + 1 if step is None else step)
    g = grad.float()
    m_hat = (beta1 * m + (1.0 - beta1) * g) / (1.0 - beta1 ** t)
    v_hat = (beta2 * v + (1.0 - beta2) * g.square()) / (1.0 - beta2 ** t)
    adaptive = m_hat / (v_hat.sqrt() + eps)
    decay = 1.0 - lr * weight_decay
    # Keep the two terms separate; callers must not mistake decay for a
    # data-dependent gradient direction.
    delta = -lr * adaptive - lr * weight_decay * param.float()
    return {
        "delta": delta,
        "decayed_param_factor": decay,
        "lr": lr,
        "weight_decay": weight_decay,
        "beta1": beta1,
        "beta2": beta2,
        "eps": eps,
        "update_step": t,
        "adaptive_rms": float(adaptive.square().mean().sqrt()),
        "delta_rms": float(delta.square().mean().sqrt()),
        "m_saved_rms": float(m.square().mean().sqrt()),
        "v_saved_rms": float(v.clamp_min(0).mean().sqrt()),
    }
