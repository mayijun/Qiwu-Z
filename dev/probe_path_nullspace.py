#!/usr/bin/env python3
"""Path-wise zero-response and gradient-coverage audit for JEPA.

This tool separates four statements that are often conflated:

1. structural invariance: F(x + eps*u) == F(x) for allowed inputs;
2. local forward null response: J_F(x) u ~= 0 at a captured input;
3. loss-direction insensitivity: <dL/dx, u> ~= 0, despite possibly nonzero J_F;
4. parameter unreachability: frozen, unused (grad None), exact-zero, or nonzero.

It does not claim a global nonlinear null space from finite samples.  Token
rows are not independent samples.  A direction covariance rank cap and every
unexecuted module/call are reported explicitly.

CPU structural checks use real TransformerBlock/CrossModalReader/TextDecoder
and training.losses.text_reconstruction_loss.  The checkpoint mode is read-only
with respect to optimizer/EMA/checkpoints; memory commits are disabled and
named buffers/pending window state are restored after the replay.

Examples
--------
uv run python dev/probe_path_nullspace.py --cpu-structure-only \
  --output /tmp/path_structure.json

uv run python dev/probe_path_nullspace.py CKPT --eval-pt EVAL.pt \
  --output path_audit.json --samples 8 --skip 0 --device cuda \
  --directions 8 --jvp-module 'txt_from_img|text_decoder' --jvp-eps 1e-3

No run-specific checkpoint, event directory, remote host, or output default is
hard-coded.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import re
import sys
from collections import defaultdict
from pathlib import Path

import torch
import torch.nn.functional as F

REPO = Path(__file__).resolve().parents[1]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from model.decoder import TextDecoder  # noqa: E402
from model.encoder import TransformerBlock  # noqa: E402
from model.representation import CrossModalReader, ReaderSpikingAdapter  # noqa: E402
from training.losses import text_reconstruction_loss  # noqa: E402

EPS = 1e-12


def finite(value):
    if value is None:
        return None
    value = float(value)
    return value if math.isfinite(value) else None


def tensor_norm(t):
    if t is None:
        return None
    return finite(t.detach().float().norm())


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def classify_gradient(g, *, requires_grad=True):
    """Classify one parameter/activation gradient without conflating None/0."""
    if not requires_grad:
        return "frozen_requires_grad_false"
    if g is None:
        return "unused_grad_none"
    if not bool(torch.isfinite(g).all()):
        return "nonfinite"
    if not bool(torch.any(g != 0)):
        return "used_exact_zero"
    return "nonzero_finite"


def linear_map_report(weight, *, rank_rtol=1e-5):
    """Numerical row/nullity report for W:R^d_in -> R^d_out via Gram eigvals.

    W may have a large vocabulary/output dimension.  W^T W is d_in x d_in and
    avoids a full SVD of a huge LM head.  Numerical rank is not an exact proof;
    CPU structural tests use float64 and explicit low-rank examples.
    """
    w = weight.detach()
    w = w.double() if w.dtype == torch.float64 else w.float()
    if w.ndim != 2:
        raise ValueError("weight must be [out,in]")
    d = int(w.shape[1])
    gram = w.t() @ w
    try:
        eig = torch.linalg.eigvalsh(gram)
    except RuntimeError as exc:
        return {"available": False, "reason": f"eigvalsh: {exc}"}
    eig = eig.float().cpu()
    scale = float(eig.max().clamp_min(0))
    tol = max(scale * rank_rtol, 1e-20)
    rank = int((eig > tol).sum())
    return {
        "available": True,
        "shape": list(w.shape),
        "input_dim": d,
        "numerical_rank": rank,
        "structural_or_numerical_nullity": d - rank,
        "rank_tolerance_on_gram_eigenvalue": tol,
        "eigenvalue_min": finite(eig.min()) if eig.numel() else None,
        "eigenvalue_max": finite(eig.max()) if eig.numel() else None,
        "note": "nullity is in input hidden coordinates; numerical rank is not an exact global proof",
    }


def deterministic_directions(dim, count, *, seed=123, device="cpu", dtype=torch.float32):
    """Seeded Gaussian directions normalized in hidden coordinates."""
    if count <= 0:
        return []
    gen = torch.Generator(device="cpu")
    gen.manual_seed(int(seed))
    matrix = torch.randn(dim, count, generator=gen, dtype=torch.float32)
    q, _ = torch.linalg.qr(matrix, mode="reduced")
    # QR may return fewer than count orthonormal columns when count > dim.
    return [q[:, i].to(device=device, dtype=dtype) for i in range(q.size(1))]


def direction_response(g, directions):
    """Common-additive and per-row projection statistics for activation grad g.

    g has [B,L,d].  For a direction u added to every row, the exact derivative
    is <g.sum(dim=(0,1)),u>.  row_energy_fraction instead measures gu at every
    row and does not allow cancellation across positions.
    """
    if g is None:
        return {"available": False, "reason": "GRADIENT_NONE"}
    gf = g.detach().float()
    if gf.ndim != 3:
        return {"available": False, "reason": f"expected [B,L,d], got {tuple(gf.shape)}"}
    flat = gf.reshape(-1, gf.size(-1))
    total_sq = float(flat.square().sum())
    common = gf.sum(dim=(0, 1))
    common_norm = float(common.norm())
    rows = []
    for i, u0 in enumerate(directions):
        u = u0.to(device=gf.device, dtype=gf.dtype)
        u = u / u.norm().clamp_min(EPS)
        common_dot = float(common @ u)
        projected = flat @ u
        projected_sq = float(projected.square().sum())
        rows.append({
            "index": i,
            "common_derivative": common_dot,
            "common_cosine": finite(common_dot / common_norm) if common_norm > EPS else None,
            "row_projected_energy_fraction": finite(projected_sq / total_sq)
            if total_sq > EPS else None,
        })
    return {
        "available": True,
        "shape": list(g.shape),
        "grad_norm": math.sqrt(total_sq),
        "common_grad_norm": common_norm,
        "total_sq": total_sq,
        "directions": rows,
        "interpretation": "near-zero projection with nonzero grad is directional loss insensitivity, not proof of J_F u=0",
    }


def finite_difference_jvp(module, args, kwargs, input_index, direction, *,
                          eps_rel=1e-3, eval_mode_for_jvp=True):
    """Centered JVP for a captured tensor input of a module.

    The direction is shared over all B/L rows.  Perturbation magnitude is
    eps_rel * RMS(X) * unit(u).  Only no-grad module replay is performed; no
    optimizer/state update is expected for the audited pure modules.  Reader
    q and source use input_index=0 and 1 respectively.
    """
    if input_index >= len(args) or not torch.is_tensor(args[input_index]):
        return {"available": False, "reason": f"input_index {input_index} is not a positional tensor"}
    x = args[input_index]
    if not x.is_floating_point() or x.ndim < 1 or x.size(-1) != direction.numel():
        return {"available": False, "reason": "unsupported input shape/dtype"}
    was_training = module.training
    if eval_mode_for_jvp:
        module.eval()
    try:
        xf = x.detach().float()
        rms = float(xf.square().mean().sqrt())
        u = direction.to(device=x.device, dtype=x.dtype)
        u = u / u.norm().clamp_min(EPS)
        delta = float(eps_rel) * max(rms, EPS) * u

        def replay(sign):
            new_args = list(args)
            new_args[input_index] = x.detach() + sign * delta.to(x.dtype)
            with torch.no_grad():
                y = module(*new_args, **kwargs)
            if not torch.is_tensor(y):
                raise TypeError("JVP currently supports tensor module outputs")
            return y.detach().float()

        y_plus = replay(1.0)
        y_minus = replay(-1.0)
        # Base output is reconstructed from the plus/minus midpoint only for
        # scale; exact base is cheaper and clearer from a separate replay.
        with torch.no_grad():
            y0 = module(*args, **kwargs).detach().float()
        dy = (y_plus - y_minus) / 2.0
        h = max(float(eps_rel) * max(rms, EPS), EPS)
        delta_rms = float(delta.float().square().mean().sqrt())
        input_output_scale = max(delta_rms / max(rms, EPS), EPS)
        output_response = float(dy.norm() / y0.norm().clamp_min(EPS))
        return {
            "available": True,
            "input_index": input_index,
            "eps_relative_rms": float(eps_rel),
            "delta_rms": delta_rms,
            "input_rms": rms,
            "jvp_norm_over_h": float(dy.norm() / h),
            "output_norm": float(y0.norm()),
            "finite_difference_half_change_over_output_norm": output_response,
            "relative_jvp_over_input_relative_rms": finite(
                output_response / input_output_scale),
            "finite_difference_output_change_norm": float((y_plus - y_minus).norm()),
            "note": "single-point finite difference; two eps scales are needed to check numerical linearity",
        }
    except Exception as exc:  # diagnostic must identify unsupported branches
        return {"available": False, "reason": f"{type(exc).__name__}: {exc}"}
    finally:
        if eval_mode_for_jvp and was_training:
            module.train()


def _tiny_config(**overrides):
    from model.config import build_config
    kwargs = dict(
        dim=16, hidden_dim=16, depth=1, heads=4, image_size=16, patch_size=8,
        text_max_len=8, flow_enabled=False, score_enabled=False, psi_enabled=False,
        anchor_frozen=True, cross_mask=False, token_spectral_weight=0.0,
        escape_loss_weight=0.0, higher_order_weight=0.0, gram_anchor_weight=0.0,
        token_center_anchor_weight=0.0, pac_enabled=False, curriculum_enabled=False,
    )
    kwargs.update(overrides)
    return build_config("tiny", **kwargs)


def _check(name, passed, detail):
    return {"name": name, "passed": bool(passed), "detail": detail}


def run_cpu_structure():
    """Run exact structural controls on real project modules in float64."""
    torch.manual_seed(7)
    torch.set_num_threads(max(1, min(4, torch.get_num_threads())))
    checks = []

    # 1. masked-mean pooled PC: sum-zero token perturbations are invisible.
    q = torch.randn(1, 5, 8, dtype=torch.float64)
    valid = torch.tensor([[True, True, True, False, False]])
    token_delta = torch.randn(1, 5, 8, dtype=torch.float64)
    token_delta[0, ~valid[0]] = 0
    token_delta = token_delta - token_delta[0, valid[0]].mean(0)
    pooled = (q * valid.unsqueeze(-1)).sum(1) / valid.sum(1, keepdim=True).unsqueeze(-1)
    shifted = (q + token_delta) * valid.unsqueeze(-1)
    pooled2 = shifted.sum(1) / valid.sum(1, keepdim=True).unsqueeze(-1)
    err = float((pooled - pooled2).abs().max().detach())
    checks.append(_check(
        "masked_pool_has_zero_sum_token_null_directions", err < 1e-12,
        {"max_abs_pool_change": err, "note": "within valid-token zero-sum perturbations; not a core/decoder null space"}))

    # 2. LayerNorm translation and Pre-LN residual identity.
    block = TransformerBlock(16, 4, mlp_ratio=2).double().eval()
    x = torch.randn(1, 5, 16, dtype=torch.float64)
    u = torch.ones(16, dtype=torch.float64) / 4.0
    eps = 1e-5
    norm_change = float((block.norm1(x + eps * u) - block.norm1(x - eps * u)).abs().max().detach())
    yp = block(x + eps * u)
    ym = block(x - eps * u)
    jvp = (yp - ym) / (2 * eps)
    residual_err = float((jvp - u).abs().max().detach())
    checks.append(_check(
        "pre_ln_translation_is_null_for_branch_not_residual_main_path",
        norm_change < 1e-10 and residual_err < 1e-7,
        {"ln_plus_minus_max_abs": norm_change, "full_block_jvp_minus_u_max_abs": residual_err,
         "note": "J_block u=u when both Pre-LN branches ignore the common translation; never call full block null"}))

    # 3. Reader empty source and invalid-key counterfactual.
    reader = CrossModalReader(16, 4, mlp_ratio=2).double().eval()
    qr = torch.randn(2, 4, 16, dtype=torch.float64)
    source = torch.randn(2, 6, 16, dtype=torch.float64, requires_grad=True)
    source_valid = torch.tensor([[True, True, False, True, False, False],
                                 [False, False, False, False, False, False]])
    q_valid = torch.ones(2, 4, dtype=torch.bool)
    out = reader(qr, source, q_valid=q_valid, source_valid=source_valid)
    empty_norm = float(out[1].abs().sum().detach())
    out.sum().backward()
    empty_source_grad_norm = tensor_norm(source.grad[1])
    changed = source.detach().clone()
    changed[0, ~source_valid[0]] += 3.7
    with torch.no_grad():
        out_changed = reader(qr, changed, q_valid=q_valid, source_valid=source_valid)
    invalid_key_change = float((out[0] - out_changed[0]).abs().max().detach())
    passed = empty_norm == 0.0 and empty_source_grad_norm == 0.0 and invalid_key_change < 1e-10
    checks.append(_check(
        "reader_empty_source_row_and_invalid_keys_are_structural_zeros", passed,
        {"empty_row_output_l1": empty_norm, "empty_row_source_grad_norm": empty_source_grad_norm,
         "invalid_key_counterfactual_max_abs": invalid_key_change,
         "note": "whole empty-source row is masked after q residual; this is not the zero-attention-but-valid-source baseline"}))

    # 4. q_valid false positions are zero and have zero direct output derivative.
    q2 = torch.randn(1, 4, 16, dtype=torch.float64, requires_grad=True)
    sv = torch.ones(1, 5, dtype=torch.bool)
    qv = torch.tensor([[True, True, False, False]])
    out2 = reader(q2, torch.randn(1, 5, 16, dtype=torch.float64), q_valid=qv, source_valid=sv)
    out2.sum().backward()
    invalid_q_out = float(out2[0, ~qv[0]].abs().sum().detach())
    invalid_q_grad = float(q2.grad[0, ~qv[0]].abs().sum())
    checks.append(_check(
        "reader_invalid_query_positions_are_zero", invalid_q_out == 0.0 and invalid_q_grad == 0.0,
        {"invalid_query_output_l1": invalid_q_out, "invalid_query_q_grad_l1": invalid_q_grad}))

    # 5. Empty CE target set is a connected exact zero; unselected logits get no
    # direct CE gradient (hidden states may still receive attention gradients).
    decoder = TextDecoder(32, 8, 16, 4, 1, mlp_ratio=2, backbone="transformer",
                          attn_layers=1).double().eval()
    tokens = torch.randn(1, 5, 16, dtype=torch.float64, requires_grad=True)
    ids = torch.tensor([[4, 5, 6, 7, 0]])
    valid = torch.tensor([[True, True, True, True, False]])
    no_targets = torch.zeros_like(valid)
    loss, _logits, ce_valid = text_reconstruction_loss(
        decoder, tokens, ids, pad_id=0, valid=valid, loss_valid=no_targets)
    loss.backward()
    zero_loss = float(loss.detach())
    token_grad_norm = tensor_norm(tokens.grad)
    decoder.zero_grad(set_to_none=True)
    logits = decoder(tokens.detach().requires_grad_(True), return_logits=True, valid=valid)
    selected = torch.zeros_like(valid)
    selected[0, 0] = True
    ce = F.cross_entropy(logits[selected], ids[selected])
    logits_grad = torch.autograd.grad(ce, logits)[0]
    unselected_logit_grad = float(logits_grad[~selected].abs().sum())
    checks.append(_check(
        "empty_ce_is_connected_zero_and_unselected_logits_have_no_direct_ce_grad",
        zero_loss == 0.0 and token_grad_norm == 0.0 and unselected_logit_grad == 0.0,
        {"empty_ce_loss": zero_loss, "empty_ce_input_grad_norm": token_grad_norm,
         "unselected_logits_grad_l1": unselected_logit_grad, "selected_targets": int(ce_valid.sum()),
         "warning": "decoder hidden unselected positions can still receive indirect attention gradients"}))

    # 6. LIF no-spike outside surrogate box: adapter input grad zero, while q
    # residual remains active.  This is distinct from an empty source mask.
    adapter = ReaderSpikingAdapter(16, mode="lif", ratio=0.5, beta=0.0,
                                   threshold=0.5, steps=2).double().eval()
    with torch.no_grad():
        adapter.inp.weight.zero_()
        adapter.inp.bias.fill_(-2.0)
        adapter.out.weight.mul_(0.1)
    qa = torch.randn(1, 3, 16, dtype=torch.float64, requires_grad=True)
    spikes = adapter._activation(qa)
    ya = adapter(qa)
    ya.sum().backward()
    spike_sum = float(spikes.sum().detach())
    inp_grad = tensor_norm(adapter.inp.weight.grad)
    q_grad = tensor_norm(qa.grad)
    checks.append(_check(
        "lif_no_spike_blocks_adapter_input_but_not_direct_q_residual",
        spike_sum == 0.0 and inp_grad == 0.0 and q_grad > 0.0,
        {"spike_sum": spike_sum, "inp_weight_grad_norm": inp_grad, "q_grad_norm": q_grad,
         "out_weight_grad_norm": tensor_norm(adapter.out.weight.grad),
         "note": "zero inp grad here is surrogate-box inactivity, not a global Jacobian null space"}))

    # 7. Zero-attention-but-valid-source baseline preserves q residual in reader.
    reader0 = CrossModalReader(16, 4, mlp_ratio=2).double().eval()
    q0 = torch.randn(1, 4, 16, dtype=torch.float64, requires_grad=True)
    source0 = torch.randn(1, 5, 16, dtype=torch.float64, requires_grad=True)
    sv0 = torch.ones(1, 5, dtype=torch.bool)
    with torch.no_grad():
        # Replace attention message with zero while retaining valid source mask.
        reader0._attend = lambda *_a, **_k: torch.zeros(1, 4, 16, dtype=q0.dtype)
    y0 = reader0(q0, source0, q_valid=torch.ones(1, 4, dtype=torch.bool), source_valid=sv0)
    y0.sum().backward()
    checks.append(_check(
        "zero_attention_valid_source_keeps_q_and_mlp_path",
        tensor_norm(q0.grad) > 0.0 and float(y0.abs().sum().detach()) > 0.0,
        {"q_grad_norm": tensor_norm(q0.grad), "output_l1": float(y0.abs().sum().detach()),
         "source_grad_norm": tensor_norm(source0.grad)}))

    # 8. LM head numerical nullity: full column rank versus known rank-2 map.
    full = torch.randn(64, 16, dtype=torch.float64)
    low = torch.randn(64, 2, dtype=torch.float64) @ torch.randn(2, 16, dtype=torch.float64)
    full_report = linear_map_report(full)
    low_report = linear_map_report(low)
    passed = full_report["numerical_rank"] == 16 and low_report["numerical_rank"] == 2 \
        and low_report["structural_or_numerical_nullity"] == 14
    checks.append(_check("lm_head_gram_rank_detects_known_nullity", passed,
                         {"full": full_report, "rank2": low_report,
                          "note": "a large vocab dimension alone does not imply full column rank"}))

    return {
        "schema": "path-nullspace-cpu-structure/v1",
        "dtype": "float64",
        "checks": checks,
        "passed": all(c["passed"] for c in checks),
        "boundary": "These are constructed structural controls, not p0h coverage or evidence about trained-core/decoder global null spaces.",
    }


def _clone_state(value):
    if torch.is_tensor(value):
        return value.detach().clone()
    if isinstance(value, list):
        return [_clone_state(v) for v in value]
    if isinstance(value, tuple):
        return tuple(_clone_state(v) for v in value)
    if isinstance(value, dict):
        return {k: _clone_state(v) for k, v in value.items()}
    return value


class _ReadOnlyReplay:
    """Restore buffers and common pending-window attrs after diagnostic forward."""

    def __init__(self, model):
        self.model = model
        self.buffer_names = [n for n, _ in model.named_buffers()]
        self.buffer_values = {}
        self.attr_values = {}
        for name, value in vars(model).items():
            if name.endswith("_pending") or name.endswith("_rows") or "cpd" in name or "centroid" in name:
                self.attr_values[name] = _clone_state(value)
        memory = getattr(model, "memory_bank", None)
        self.memory = memory
        self.memory_methods = {}

    def __enter__(self):
        for name, buf in self.model.named_buffers():
            self.buffer_values[name] = buf.detach().clone()
        if self.memory is not None:
            for method in ("_commit_window", "_accumulate_pending_ema"):
                if hasattr(self.memory, method):
                    self.memory_methods[method] = getattr(self.memory, method)
                    setattr(self.memory, method, lambda *_a, **_k: None)
        return self

    def __exit__(self, exc_type, exc, tb):
        for name, buf in self.model.named_buffers():
            if name in self.buffer_values:
                buf.data.copy_(self.buffer_values[name].to(buf.device, buf.dtype))
        for name, value in self.attr_values.items():
            if hasattr(self.model, name):
                setattr(self.model, name, _clone_state(value))
        for method, original in self.memory_methods.items():
            setattr(self.memory, method, original)
        return False


class _ActivationCapture:
    def __init__(self, model, patterns, max_calls, jvp_pattern, jvp_input_index,
                 jvp_eps, directions, jvp_max_modules):
        self.model = model
        self.pattern = re.compile(patterns)
        self.jvp_pattern = re.compile(jvp_pattern) if jvp_pattern else None
        self.max_calls = max_calls
        self.jvp_input_index = jvp_input_index
        self.jvp_eps = jvp_eps
        self.directions = directions
        self.jvp_max_modules = jvp_max_modules
        self.counts = defaultdict(int)
        self.records = {}
        self.handles = []
        self.selected = []
        self.enabled = True

    def install(self):
        for name, module in self.model.named_modules():
            if not name or not self.pattern.search(name):
                continue
            self.selected.append(name)
            self.handles.append(module.register_forward_hook(self._hook(name), with_kwargs=True))
        return self

    def _hook(self, name):
        def hook(_module, args, kwargs, output):
            if not self.enabled:
                return None
            index = self.counts[name]
            self.counts[name] += 1
            if index >= self.max_calls or not torch.is_tensor(output):
                return None
            rec = {"call": index, "args": args, "kwargs": kwargs, "output": output,
                   "module": _module}
            self.records[(name, index)] = rec
            return None
        return hook

    def remove(self):
        for h in self.handles:
            h.remove()

    def gradient_report(self, loss, loss_name, parameter_watches, all_parameters):
        activation_rows = []
        output_keys = list(self.records)
        outputs = [self.records[k]["output"] for k in output_keys]
        differentiable = [i for i, t in enumerate(outputs) if t.requires_grad]
        grads = torch.autograd.grad(
            loss, [outputs[i] for i in differentiable]
            + [p for _, p in parameter_watches if p.requires_grad],
            retain_graph=True, allow_unused=True, materialize_grads=False)
        out_grads = {i: g for i, g in zip(differentiable, grads[:len(differentiable)])}
        p_grads = grads[len(differentiable):]
        for i, key in enumerate(output_keys):
            name, call = key
            rec = self.records[key]
            g = out_grads.get(i)
            status = ("output_requires_grad_false" if not rec["output"].requires_grad
                      else classify_gradient(g, requires_grad=True))
            row = {
                "module": name, "call": call,
                "output_shape": list(rec["output"].shape),
                "status": status,
                "grad_norm": tensor_norm(g),
                "directions": direction_response(g, self.directions),
                "jvp": [],
            }
            if self.jvp_pattern and self.jvp_pattern.search(name) and call < self.jvp_max_modules:
                old_enabled = self.enabled
                self.enabled = False
                try:
                    for eps in self.jvp_eps:
                        row["jvp"].append(finite_difference_jvp(
                            rec["module"], rec["args"], rec["kwargs"], self.jvp_input_index,
                            self.directions[0] if self.directions else torch.zeros(rec["output"].size(-1)),
                            eps_rel=eps))
                finally:
                    self.enabled = old_enabled
            activation_rows.append(row)
        parameter_rows = []
        trainable_grads = dict(zip(
            [name for name, p in parameter_watches if p.requires_grad], p_grads))
        watched_names = {n for n, _ in parameter_watches}
        for name, p in parameter_watches:
            g = trainable_grads.get(name) if p.requires_grad else None
            parameter_rows.append({
                "name": name,
                "watched": True,
                "status": classify_gradient(g, requires_grad=p.requires_grad),
                "grad_norm": tensor_norm(g),
            })
        for name, p in all_parameters:
            if name in watched_names:
                continue
            parameter_rows.append({
                "name": name,
                "watched": False,
                "status": "not_watched" if p.requires_grad else "frozen_requires_grad_false",
                "grad_norm": None,
            })
        return {
            "loss": loss_name,
            "activations": activation_rows,
            "parameters": parameter_rows,
            "executed_call_counts": dict(self.counts),
        }


def run_checkpoint_audit(args):
    from dev.common.ckpt import build_model, load_blob
    from dev.common.eval_set import load_fixed_eval
    from training.losses import maybe_autocast

    device = torch.device(args.device)
    if device.type == "cuda":
        free, total = torch.cuda.mem_get_info()
        used = (total - free) / 2**20
        if used > args.allow_gpu_memory_mib:
            raise SystemExit(f"REFUSE_GPU_BUSY used_MiB={used:.0f}")
    blob = load_blob(args.ckpt)
    cfg, tok, model = build_model(blob, device, eval_mode=True)
    if args.float32:
        model.float()
    eval_images, eval_ids, _captions, eval_meta = load_fixed_eval(args.eval_pt)
    if args.skip < 0 or args.skip + args.samples > len(eval_images):
        raise SystemExit("requested eval rows outside archive")
    all_parameters = list(model.named_parameters())
    # Avoid differentiating huge trainable frontends unless explicitly wanted.
    # The complete manifest remains visible; "not_watched" is not a zero state.
    watch_pattern = re.compile(args.parameter_pattern)
    parameter_watches = [(n, p) for n, p in all_parameters if watch_pattern.search(n)]
    dim = int(cfg.dim)
    directions = deterministic_directions(
        dim, args.directions, seed=args.seed, device=device,
        dtype=torch.float32 if args.float32 else torch.bfloat16)
    head_reports = {}
    for name, module in model.named_modules():
        if name.endswith("decoder.head") and hasattr(module, "weight") \
                and (not args.head_pattern or re.search(args.head_pattern, name)):
            head_reports[name] = linear_map_report(module.weight)

    result = {
        "schema": "path-nullspace-checkpoint/v1",
        "checkpoint": {"path": args.ckpt, "step": blob.get("step"),
                       "sha256": sha256_file(args.ckpt)},
        "eval_pt": {"path": args.eval_pt, "sha256": sha256_file(args.eval_pt),
                    "meta": eval_meta, "skip": args.skip, "samples": args.samples},
        "protocol": {k: (list(v) if isinstance(v, list) else v)
                     for k, v in vars(args).items()},
        "dim": dim,
        "directions": {"count": len(directions), "kind": "seeded orthonormal Gaussian hidden directions",
                       "rank_cap_warning": "few eval sequences cannot estimate a 256D population covariance; no global null basis is claimed"},
        "lm_head_rank": head_reports,
        "parameter_manifest": [
            {"name": n, "requires_grad": bool(p.requires_grad), "shape": list(p.shape),
             "numel": p.numel()} for n, p in all_parameters],
        "windows": [],
        "boundary": "finite input-point audit only; unexecuted calls are coverage gaps, not null spaces",
    }
    capture = _ActivationCapture(
        model, args.module_pattern, args.max_calls, args.jvp_module,
        args.jvp_input_index, args.jvp_eps, directions, args.jvp_max_modules).install()
    try:
        with _ReadOnlyReplay(model):
            for within in range(args.samples):
                row = args.skip + within
                image = eval_images[row].float().unsqueeze(0).to(device) / 255.0
                ids = eval_ids[row].long().unsqueeze(0).to(device)
                torch.manual_seed(args.seed + within)
                if device.type == "cuda":
                    torch.cuda.manual_seed_all(args.seed + within)
                model.zero_grad(set_to_none=True)
                capture.counts.clear()
                capture.records.clear()
                autocast_context = (torch.autocast(device_type="cuda", dtype=torch.bfloat16)
                                    if device.type == "cuda" and not args.no_autocast
                                    else maybe_autocast(torch.device("cpu")))
                with autocast_context:
                    total, parts, _stats, _contrib, weighted = model(
                        image, ids, pad_id=tok.pad_id, mask_id=tok.mask_id,
                        step=args.step, total_steps=args.total_steps,
                        diagnostics=False, return_contrib=True, return_weighted=True)
                available_terms = {"total": total}
                term_status = {"total": "available"}
                for key in args.loss_term:
                    if key == "total":
                        continue
                    value = weighted.get(key)
                    if value is None:
                        term_status[key] = "missing_weighted_term"
                    elif not torch.is_tensor(value):
                        term_status[key] = "non_tensor_term"
                    elif not value.requires_grad:
                        term_status[key] = "term_requires_grad_false"
                    else:
                        available_terms[key] = value
                        term_status[key] = "available"
                block = {"within": within, "row": row,
                         "loss_parts": {k: float(v) for k, v in parts.items()
                                       if isinstance(v, (int, float))},
                         "available_weighted_terms": sorted(weighted),
                         "requested_term_status": term_status,
                         "losses": []}
                names = list(available_terms)
                for i, name in enumerate(names):
                    # The current helper retains graph internally for every
                    # call; each invocation independently uses retain_graph.
                    report = capture.gradient_report(
                        available_terms[name], name, parameter_watches, all_parameters)
                    block["losses"].append(report)
                result["windows"].append(block)
                print(json.dumps({"row": row, "losses": {
                    k: float(v.detach()) for k, v in available_terms.items()}}), flush=True)
                if args.output:
                    Path(args.output).parent.mkdir(parents=True, exist_ok=True)
                    tmp = Path(args.output).with_suffix(".tmp")
                    tmp.write_text(json.dumps(result, ensure_ascii=False), encoding="utf-8")
                    tmp.replace(args.output)
    finally:
        capture.remove()
    result["coverage"] = {
        "selected_modules": capture.selected,
        "executed_call_counts": dict(capture.counts),
        "not_executed": [n for n in capture.selected if capture.counts[n] == 0],
        "note": "calls beyond --max-calls execute but are not retained; their counts remain visible",
    }
    if args.output:
        Path(args.output).write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")
    return result


def build_parser():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("ckpt", nargs="?")
    ap.add_argument("--eval-pt")
    ap.add_argument("--output", required=True)
    ap.add_argument("--cpu-structure-only", action="store_true")
    ap.add_argument("--samples", type=int, default=8)
    ap.add_argument("--skip", type=int, default=0)
    ap.add_argument("--seed", type=int, default=123)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--allow-gpu-memory-mib", type=int, default=4096)
    ap.add_argument("--float32", action="store_true", help="model params fp32 (recommended for direction metrics)")
    ap.add_argument("--no-autocast", action="store_true")
    ap.add_argument("--step", type=int, default=1)
    ap.add_argument("--total-steps", type=int, default=100)
    ap.add_argument("--directions", type=int, default=8)
    ap.add_argument("--max-calls", type=int, default=4)
    ap.add_argument("--module-pattern",
                    default=r"(?:shared_online|image_online\.core|text_online\.core|img_from_txt|txt_from_img|text_decoder(?:\.decoder)?|image_decoder(?:\.decoder)?)(?:\.blocks\.\d+)?$",
                    help="regex selected from named_modules(); default includes one trailing .blocks.N; "
                         "inspect coverage.selected_modules and extend for nested backbone/block names")
    ap.add_argument("--parameter-pattern",
                    default=r"(?:shared_online|img_from_txt|txt_from_img|text_decoder|image_decoder|image_online\.head|text_online\.head)\.",
                    help="only matching trainable parameters receive autograd.grad; others stay in manifest as not_watched/frozen")
    ap.add_argument("--head-pattern", default=r"decoder\.head$")
    ap.add_argument("--loss-term", action="append", default=[],
                    help="extra key in forward_losses weighted dict; total is always included")
    ap.add_argument("--jvp-module", default="",
                    help="regex for modules on which centered finite-difference JVP is replayed")
    ap.add_argument("--jvp-input-index", type=int, default=0,
                    help="0=q/core/decoder input; 1=source for CrossModalReader")
    ap.add_argument("--jvp-eps", type=float, nargs="+", default=[1e-3, 1e-2])
    ap.add_argument("--jvp-max-modules", type=int, default=1)
    return ap


def main(argv=None):
    args = build_parser().parse_args(argv)
    if args.cpu_structure_only:
        result = run_cpu_structure()
        Path(args.output).parent.mkdir(parents=True, exist_ok=True)
        Path(args.output).write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")
        print(json.dumps({"passed": result["passed"],
                          "checks": [{ "name": c["name"], "passed": c["passed"]}
                                     for c in result["checks"]]}, indent=2))
        return 0 if result["passed"] else 1
    if not args.ckpt or not args.eval_pt:
        raise SystemExit("checkpoint and --eval-pt are required unless --cpu-structure-only")
    run_checkpoint_audit(args)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
