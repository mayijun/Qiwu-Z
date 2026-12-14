#!/usr/bin/env python
"""Linear token-id identity probes at four clean text-encoder depths.

Read-only diagnostic for a text encoder.  The probe compares::

  embed     input to ``text_online.frontend`` after its normal positioning
  frontend  output of ``text_online.frontend``
  head      output of ``text_online.head`` (before shared core)
  final     output of ``text_online.core`` / returned text Z

Only ``text_online`` is executed.  Images, target/anchor encoders, readers,
decoders, memory observation and optimizer state are not used by the forward
pass.  The checkpoint and data paths are all arguments.

For each target mask (``all_valid`` and C260 ``odd_content``), frequent token
classes are selected using only the first 75% of the requested training rows.
Multinomial ridge regression uses standardized hidden vectors and one-hot
token targets, but accumulates ``X^T X`` / ``X^T Y`` with ``index_add_``; it
never materializes ``[N, d, K]`` features or ``[N, K]`` one-hot matrices.
Lambda is selected by eligible top-1 on the last 25% training sequences.
There is no train+val refit after selection.

Boundary: this is a finite, fixed-class, linear token-identity readout.  It is
not mutual information, a semantic probe, a causal test, or an upper bound on
nonlinear/arbitrary token information.

Example (paths are deliberately not defaults)::

  python dev/probe_text_token_identity.py CKPT MANIFEST --eval-pt EVAL.pt \
    --output /tmp/token_identity.json --train-rows 1024 \
    --eval-rows 128 --eval-skips 0,128
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from contextlib import contextmanager
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from data_prepare.hf_datasets import mixture_iterator  # noqa: E402
from dev.common.ckpt import build_model, load_blob, text_content_mask  # noqa: E402
from dev.common.eval_set import load_fixed_eval  # noqa: E402

LAYERS = ("embed", "frontend", "head", "final")
MODES = ("all_valid", "odd_content")
BOUNDARY = (
    "Finite standardized linear ridge over train-fit frequent eligible token "
    "ids only. Top1/coverage and baselines use the identical eligible-target "
    "denominator. This measures linearly decodable current-token identity, not "
    "MI, semantics, causal use, or an upper bound on nonlinear/token information."
)


def sha256_file(path):
    if not path:
        return None
    try:
        digest = hashlib.sha256()
        with Path(path).open("rb") as handle:
            for block in iter(lambda: handle.read(1024 * 1024), b""):
                digest.update(block)
        return digest.hexdigest()
    except OSError:
        return None


def parse_int_list(text):
    values = []
    for part in str(text).split(","):
        part = part.strip()
        if not part:
            continue
        value = int(part)
        if value < 0:
            raise ValueError("integer list entries must be non-negative")
        if value not in values:
            values.append(value)
    if not values:
        raise ValueError("list must contain at least one integer")
    return values


def parse_float_list(text):
    values = []
    for part in str(text).split(","):
        part = part.strip()
        if not part:
            continue
        value = float(part)
        if value <= 0:
            raise ValueError("ridge lambdas must be positive")
        if value not in values:
            values.append(value)
    if not values:
        raise ValueError("--lambdas must be non-empty")
    return values


def target_layout(ids, tokenizer, pad_id):
    """Return masks and position keys for both reported target populations.

    ``all_valid`` is every non-pad id and uses physical sequence positions.
    ``odd_content`` follows C260 exactly: non-special content, zero-based
    content ordinal odd, and at least four content tokens in the sequence.
    Its position key is the content ordinal, not the physical index.
    """
    if ids.ndim != 2:
        raise ValueError(f"ids must be [B,L], got {tuple(ids.shape)}")
    n, length = ids.shape
    content = text_content_mask(ids, tokenizer, int(pad_id))
    content_pos = content.to(torch.long).cumsum(dim=1) - 1
    enough = content.sum(dim=1) >= 4
    odd = content & enough.unsqueeze(1) & content_pos.remainder(2).eq(1)
    safe_content_pos = torch.where(
        content, content_pos, torch.full_like(content_pos, -1))
    physical = torch.arange(length, device=ids.device, dtype=torch.long)
    physical = physical.unsqueeze(0).expand(n, -1)
    return {
        "all_valid": {"mask": ids.ne(int(pad_id)), "positions": physical},
        "odd_content": {"mask": odd, "positions": safe_content_pos},
    }


def select_class_ids(ids, mask, min_count, max_classes):
    """Select frequent classes on fit rows, capped by count then token id."""
    min_count = int(min_count)
    max_classes = int(max_classes)
    if min_count < 1 or max_classes < 1:
        raise ValueError("min-count and max-classes must be positive")
    observed_ids, counts = torch.unique(ids[mask], sorted=True, return_counts=True)
    frequent = [
        (int(token), int(count))
        for token, count in zip(observed_ids.tolist(), counts.tolist())
        if int(count) >= min_count
    ]
    n_before_cap = len(frequent)
    ranked = sorted(frequent, key=lambda item: (-item[1], item[0]))
    kept = ranked[:max_classes]
    kept.sort(key=lambda item: item[0])
    class_ids = torch.tensor([token for token, _ in kept], dtype=torch.long)
    class_counts = {token: count for token, count in kept}
    return class_ids, {
        "min_count": min_count,
        "max_classes": max_classes,
        "n_frequent_before_cap": n_before_cap,
        "n_classes": len(kept),
        "fit_target_positions": int(mask.sum()),
        "fit_eligible_positions": sum(class_counts.values()),
        "class_ids": [token for token, _ in kept],
        "class_fit_counts": [class_counts[token] for token, _ in kept],
    }


def encode_labels(ids, class_ids):
    """Map token ids to sorted class columns without a vocab-sized one-hot."""
    if class_ids.numel() == 0:
        return torch.full_like(ids, -1)
    class_ids = class_ids.to(device=ids.device)
    positions = torch.searchsorted(class_ids, ids)
    clipped = positions.clamp_max(class_ids.numel() - 1)
    matched = positions.lt(class_ids.numel()) & class_ids[clipped].eq(ids)
    return torch.where(matched, positions, torch.full_like(positions, -1))


def prepare_targets(ids, layout, class_ids):
    y = encode_labels(ids, class_ids)
    base_mask = layout["mask"]
    eligible = base_mask & y.ge(0)
    return {
        "base_mask": base_mask,
        "positions": layout["positions"],
        "y": y,
        "eligible": eligible,
        "total_by_seq": eligible.sum(dim=1),
        "all_by_seq": base_mask.sum(dim=1),
    }


def build_baseline_spec(fit_target, class_ids):
    """Fit global/per-position eligible-class majorities on train-fit only."""
    y = fit_target["y"]
    eligible = fit_target["eligible"]
    positions = fit_target["positions"]
    k = int(class_ids.numel())
    labels = y[eligible]
    if labels.numel() == 0:
        raise ValueError("cannot fit baselines without eligible training tokens")
    counts = torch.bincount(labels, minlength=k)
    global_col = int(counts.argmax())
    position_cols = {}
    position_values = positions[eligible]
    for position in torch.unique(position_values, sorted=True).tolist():
        use = eligible & positions.eq(int(position))
        position_labels = y[use]
        if position_labels.numel() == 0:
            continue
        local_counts = torch.bincount(position_labels, minlength=k)
        position_cols[int(position)] = int(local_counts.argmax())
    return {
        "global_col": global_col,
        "position_cols": position_cols,
        "global_token_id": int(class_ids[global_col]),
        "position_token_ids": {
            str(position): int(class_ids[col])
            for position, col in sorted(position_cols.items())
        },
    }


def make_fit_accumulator(dim, n_classes, device, dtype):
    return {
        "n": 0,
        "sum_x": torch.zeros(dim, device=device, dtype=dtype),
        "gram": torch.zeros(dim, dim, device=device, dtype=dtype),
        # [K,d] makes duplicate-class index_add_ cheap and avoids [N,K].
        "xty": torch.zeros(n_classes, dim, device=device, dtype=dtype),
        "xty_null": torch.zeros(n_classes, dim, device=device, dtype=dtype),
        "counts": torch.zeros(n_classes, device=device, dtype=dtype),
        "null_counts": torch.zeros(n_classes, device=device, dtype=dtype),
    }


def accumulate_fit(acc, x, y, null_y):
    """Accumulate raw X moments and real/null class cross-moments."""
    x = x.to(device=acc["sum_x"].device, dtype=acc["sum_x"].dtype)
    y = y.to(device=x.device, dtype=torch.long)
    null_y = null_y.to(device=x.device, dtype=torch.long)
    if x.ndim != 2 or y.shape != (x.size(0),) or null_y.shape != y.shape:
        raise ValueError("accumulate_fit expects x[N,d], y[N], null_y[N]")
    n = int(y.numel())
    if n == 0:
        return
    acc["n"] += n
    acc["sum_x"].add_(x.sum(dim=0))
    acc["gram"].addmm_(x.t(), x)
    acc["xty"].index_add_(0, y, x)
    acc["xty_null"].index_add_(0, null_y, x)
    acc["counts"].add_(torch.bincount(y, minlength=acc["counts"].numel()).to(x.dtype))
    acc["null_counts"].add_(
        torch.bincount(null_y, minlength=acc["null_counts"].numel()).to(x.dtype))


def solve_ridges(acc, lambdas, *, null=False):
    """Solve all lambdas from sufficient statistics, with train-only scaling.

    If m and S are the raw feature mean and Gram, the centered Gram is
    ``S - n m m^T``.  XTY needs only the correction ``m class_count^T``.
    The intercept is the training class prior; it is not penalized.
    """
    n = int(acc["n"])
    if n <= 0:
        raise ValueError("cannot solve ridge with zero training tokens")
    gram = acc["gram"]
    sum_x = acc["sum_x"]
    mean = sum_x / n
    raw_var = gram.diagonal() / n - mean.square()
    std = raw_var.clamp_min(0).sqrt().clamp_min(1e-6)
    centered = gram - n * torch.outer(mean, mean)
    scale = std[:, None] * std[None, :]
    scaled_gram = centered / scale
    scaled_gram = 0.5 * (scaled_gram + scaled_gram.t())
    eigenvalues, eigenvectors = torch.linalg.eigh(scaled_gram)
    eigenvalues = eigenvalues.clamp_min(0)
    counts = acc["null_counts"] if null else acc["counts"]
    xty = acc["xty_null"] if null else acc["xty"]
    prior = counts / counts.sum().clamp_min(1)
    # [K,d] -> [d,K], after X centering/scaling and Y centering.
    rhs = (xty - counts[:, None] * mean[None, :]).t() / std[:, None]
    projected = eigenvectors.t() @ rhs
    coefficients = []
    for lam in lambdas:
        coef = eigenvectors @ (
            projected / (eigenvalues[:, None] + float(lam)))
        coefficients.append(coef)
    return {
        "mean": mean,
        "std": std,
        "prior": prior,
        "lambdas": [float(lam) for lam in lambdas],
        "coefficients": coefficients,
    }


def ridge_logits(ridge, x, lambda_index=0):
    x = x.to(device=ridge["mean"].device, dtype=ridge["mean"].dtype)
    xs = (x - ridge["mean"]) / ridge["std"]
    return xs @ ridge["coefficients"][lambda_index] + ridge["prior"]


@contextmanager
def text_layer_hooks(encoder):
    captured = {}

    def pre_hook(_module, inputs):
        captured["embed"] = inputs[0].detach()

    def forward_hook(name):
        def hook(_module, _inputs, output):
            if isinstance(output, (tuple, list)):
                output = output[0]
            captured[name] = output.detach()
        return hook

    handles = [
        encoder.frontend.register_forward_pre_hook(pre_hook),
        encoder.frontend.register_forward_hook(forward_hook("frontend")),
        encoder.head.register_forward_hook(forward_hook("head")),
        encoder.core.register_forward_hook(forward_hook("final")),
    ]
    try:
        yield captured
    finally:
        for handle in handles:
            handle.remove()


def forward_text_layers(encoder, ids, pad_id, captured):
    captured.clear()
    with torch.no_grad():
        z, _valid = encoder(ids, pad_id=pad_id)
    # The core hook is authoritative for ``final``; z is a fallback for an
    # unusual wrapper whose core output hook did not fire.
    captured.setdefault("final", z.detach())
    outputs = {name: captured.get(name) for name in LAYERS}
    for name, value in outputs.items():
        if value is None:
            raise RuntimeError(f"failed to capture text layer {name!r}")
        if value.ndim != 3 or value.shape[:2] != ids.shape:
            raise RuntimeError(
                f"layer {name!r} output {tuple(value.shape)} does not match "
                f"ids {tuple(ids.shape)}")
    return outputs


def batches(ids, batch_size, device):
    n = int(ids.size(0))
    for start in range(0, n, int(batch_size)):
        stop = min(n, start + int(batch_size))
        yield start, stop, ids[start:stop].to(device)


def _batch_labels(target, start, stop, device):
    y_cpu = target["y"][start:stop]
    eligible_cpu = target["eligible"][start:stop]
    y = y_cpu.to(device)
    eligible = eligible_cpu.to(device)
    return y_cpu, y, eligible


def run_prediction_pass(encoder, ids, pad_id, targets, ridge_sets,
                        batch_size, device, *, calculate_sse=False):
    """Run selected/all-lambda ridge readouts and retain per-sequence counts.

    ``ridge_sets[mode][layer] = {"real": RidgeSet, "null": RidgeSet}``.
    Each RidgeSet may contain several lambda coefficients.
    """
    n_sequences = int(ids.size(0))
    results = {}
    for mode in MODES:
        results[mode] = {}
        for layer in LAYERS:
            results[mode][layer] = {}
            for tag in ("real", "null"):
                ridge = ridge_sets[mode][layer][tag]
                results[mode][layer][tag] = [
                    {
                        "correct_by_seq": torch.zeros(n_sequences, dtype=torch.long),
                        "sse": 0.0,
                    }
                    for _ in ridge["lambdas"]
                ]
    with text_layer_hooks(encoder) as captured:
        for start, stop, ids_batch in batches(ids, batch_size, device):
            outputs = forward_text_layers(encoder, ids_batch, pad_id, captured)
            local_b = stop - start
            seq_grid = torch.arange(local_b, device=device).unsqueeze(1).expand_as(ids_batch)
            for mode in MODES:
                target = targets[mode]
                _y_cpu, y, eligible = _batch_labels(target, start, stop, device)
                if not bool(eligible.any()):
                    continue
                selected_y = y[eligible]
                sequence_index = seq_grid[eligible]
                for layer in LAYERS:
                    x = outputs[layer][eligible]
                    for tag in ("real", "null"):
                        ridge = ridge_sets[mode][layer][tag]
                        for lambda_index in range(len(ridge["lambdas"])):
                            logits = ridge_logits(ridge, x, lambda_index)
                            correct = logits.argmax(dim=1).eq(selected_y)
                            correct_seq = torch.bincount(
                                sequence_index[correct], minlength=local_b)
                            entry = results[mode][layer][tag][lambda_index]
                            entry["correct_by_seq"][start:stop] += correct_seq.cpu()
                            if calculate_sse:
                                # Sum_k (p_k-onehot_k)^2 without an [N,K] Y.
                                sse = logits.square().sum()
                                sse = sse - 2 * logits.gather(
                                    1, selected_y[:, None]).sum() + selected_y.numel()
                                entry["sse"] += float(sse.detach().cpu())
    return results


def input_control_correct(ids, target, class_ids, baseline_spec, pad_id):
    """Current-copy, previous-physical-id and train-fit majority controls."""
    y = target["y"]
    eligible = target["eligible"]
    positions = target["positions"]
    n, length = ids.shape
    global_col = baseline_spec["global_col"]
    position_pred = torch.full_like(y, global_col)
    for position, col in baseline_spec["position_cols"].items():
        position_pred[positions.eq(int(position))] = col

    previous_ids = torch.full_like(ids, int(pad_id))
    if length > 1:
        previous_ids[:, 1:] = ids[:, :-1]
    previous_y = encode_labels(previous_ids, class_ids)

    seq_grid = torch.arange(n).unsqueeze(1).expand_as(ids)
    selected_seq = seq_grid[eligible]

    def per_sequence(correct_flat):
        return torch.bincount(
            selected_seq[correct_flat], minlength=n)

    return {
        "global_majority": per_sequence(y[eligible].eq(global_col)),
        "position_majority": per_sequence(
            position_pred[eligible].eq(y[eligible])),
        "input_current_token_copy": per_sequence(
            torch.ones_like(y[eligible], dtype=torch.bool)),
        "previous_physical_token": per_sequence(
            previous_y[eligible].eq(y[eligible])),
    }


def metric_from_counts(correct_by_seq, target, source_indices):
    correct_by_seq = correct_by_seq.to(torch.long).cpu()
    total_by_seq = target["total_by_seq"].to(torch.long).cpu()
    all_by_seq = target["all_by_seq"].to(torch.long).cpu()
    correct = int(correct_by_seq.sum())
    total = int(total_by_seq.sum())
    all_targets = int(all_by_seq.sum())
    per_sequence = []
    for index, source_index in enumerate(source_indices):
        per_sequence.append({
            "source_index": int(source_index),
            "correct": int(correct_by_seq[index]),
            "total": int(total_by_seq[index]),
            "all_target_positions": int(all_by_seq[index]),
        })
    return {
        "correct": correct,
        "eligible_targets": total,
        "top1": correct / total if total else None,
        "all_target_positions": all_targets,
        "eligible_coverage": total / all_targets if all_targets else None,
        "top1_all_positions_if_ineligible_wrong": (
            correct / all_targets if all_targets else None),
        "n_sequences_with_eligible": int((total_by_seq > 0).sum()),
        "per_sequence": per_sequence,
    }


def choose_lambda(val_entries, total):
    """Max val top1, then min val one-hot SSE, then smaller lambda."""
    best_index = None
    best_key = None
    rows = []
    for index, entry in enumerate(val_entries):
        lam = float(entry["lambda"])
        correct = int(entry["correct_by_seq"].sum())
        top1 = correct / total if total else None
        mse = entry["sse"] / total if total else None
        row = {
            "lambda": lam,
            "val_correct": correct,
            "val_targets": total,
            "val_top1": top1,
            "val_onehot_mse": mse,
        }
        rows.append(row)
        if top1 is None:
            continue
        key = (top1, -(mse if mse is not None else float("inf")), -lam)
        if best_key is None or key > best_key:
            best_key = key
            best_index = index
    if best_index is None:
        raise ValueError("validation split has no eligible targets")
    return best_index, rows


def collect_train_ids(stream, rows):
    collected = []
    for _ in range(int(rows)):
        try:
            item = next(stream)
            ids = item[1]
        except StopIteration as exc:
            raise RuntimeError(f"train stream ended before {rows} rows") from exc
        collected.append(torch.as_tensor(ids, dtype=torch.long).reshape(-1))
    if not collected:
        raise ValueError("--train-rows must be positive")
    lengths = {int(row.numel()) for row in collected}
    if len(lengths) != 1:
        raise ValueError(f"train rows have mixed text lengths: {sorted(lengths)}")
    return torch.stack(collected)


def build_arg_parser():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("ckpt")
    parser.add_argument("manifest")
    parser.add_argument("--eval-pt", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--train-rows", type=int, default=1024)
    parser.add_argument("--eval-rows", type=int, default=128)
    parser.add_argument("--eval-skips", default="0,128")
    parser.add_argument("--eligibility-min-count", type=int, default=10)
    parser.add_argument("--max-classes", type=int, default=512)
    parser.add_argument("--lambdas", default="1,10,100,1000")
    parser.add_argument("--val-fraction", type=float, default=0.25)
    parser.add_argument("--seed", type=int, default=123)
    parser.add_argument("--null-seed", type=int, default=20261213)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--device", default="auto",
                        help="auto|cpu|cuda or a torch device string")
    parser.add_argument("--solve-dtype", choices=("float32", "float64"),
                        default="float64")
    return parser


def main(argv=None):
    args = build_arg_parser().parse_args(argv)
    if args.train_rows < 2:
        raise SystemExit("--train-rows must be at least 2 for fit/val")
    if args.eval_rows < 1 or args.batch_size < 1:
        raise SystemExit("eval-rows and batch-size must be positive")
    if not 0.0 < args.val_fraction < 0.5:
        raise SystemExit("--val-fraction must be in (0,0.5)")
    lambdas = parse_float_list(args.lambdas)
    eval_skips = parse_int_list(args.eval_skips)
    if args.device == "auto":
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        device = torch.device(args.device)
    dtype = torch.float64 if args.solve_dtype == "float64" else torch.float32

    manifest_path = Path(args.manifest)
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if not manifest.get("train"):
        raise SystemExit("manifest has no non-empty train split")
    blob = load_blob(args.ckpt)
    cfg, tokenizer, model = build_model(blob, device, strict=False, eval_mode=True)
    if tokenizer is None:
        raise SystemExit("checkpoint has no restorable tokenizer metadata")
    encoder = getattr(model, "text_online", None)
    if encoder is None:
        raise SystemExit("checkpoint model has no text_online encoder")
    model.eval()
    pad_id = int(tokenizer.pad_id)

    stream = mixture_iterator(
        manifest["train"], tokenizer, pad_id, cfg.text_len, cfg.image_size,
        seed=args.seed, shuffle_buffer=0, include_source=False, augment=False)
    train_ids = collect_train_ids(stream, args.train_rows)
    n_fit = int(args.train_rows * (1.0 - args.val_fraction))
    n_fit = max(1, min(args.train_rows - 1, n_fit))
    fit_ids = train_ids[:n_fit]
    val_ids = train_ids[n_fit:]
    fit_indices = list(range(n_fit))
    val_indices = list(range(n_fit, args.train_rows))

    fit_layout = target_layout(fit_ids, tokenizer, pad_id)
    val_layout = target_layout(val_ids, tokenizer, pad_id)
    class_ids = {}
    eligibility = {}
    fit_targets = {}
    val_targets = {}
    baseline_specs = {}
    null_labels = {}

    for mode in MODES:
        ids_for_classes = fit_ids
        selected, info = select_class_ids(
            ids_for_classes, fit_layout[mode]["mask"],
            args.eligibility_min_count, args.max_classes)
        if selected.numel() == 0:
            raise SystemExit(
                f"no eligible classes for {mode}; lower --eligibility-min-count")
        class_ids[mode] = selected
        fit_targets[mode] = prepare_targets(fit_ids, fit_layout[mode], selected)
        val_targets[mode] = prepare_targets(val_ids, val_layout[mode], selected)
        if int(fit_targets[mode]["total_by_seq"].sum()) == 0:
            raise SystemExit(f"no eligible fit tokens for {mode}")
        if int(val_targets[mode]["total_by_seq"].sum()) == 0:
            raise SystemExit(f"no eligible validation tokens for {mode}")
        baseline_specs[mode] = build_baseline_spec(fit_targets[mode], selected)
        val_counts = torch.bincount(
            val_targets[mode]["y"][val_targets[mode]["eligible"]],
            minlength=selected.numel())
        info["val_eligible_positions"] = int(val_counts.sum())
        info["class_val_counts"] = [int(value) for value in val_counts.tolist()]
        info["position_baseline"] = {
            "kind": fit_layout[mode]["positions"] is not None and (
                "physical_sequence_index" if mode == "all_valid" else "content_ordinal_odd"),
            "fallback": "global_majority",
            "global_token_id": baseline_specs[mode]["global_token_id"],
            "position_token_ids": baseline_specs[mode]["position_token_ids"],
        }
        eligibility[mode] = info

        labels = fit_targets[mode]["y"][fit_targets[mode]["eligible"]]
        generator = torch.Generator(device="cpu").manual_seed(
            int(args.null_seed) + (0 if mode == "all_valid" else 1))
        permutation = torch.randperm(labels.numel(), generator=generator)
        null_labels[mode] = {
            "original": labels,
            "labels": labels[permutation],
            "permutation_sha256": hashlib.sha256(
                permutation.numpy().tobytes()).hexdigest(),
            "seed": int(args.null_seed) + (0 if mode == "all_valid" else 1),
        }

    # First encoder pass: fit-only sufficient statistics for real/null labels.
    # Layer widths can differ (e.g. 1024 at frontend and 256 at head), so
    # accumulators are initialized from the first non-empty batch per layer.
    accs = {mode: {layer: None for layer in LAYERS} for mode in MODES}
    cursors = {mode: 0 for mode in MODES}
    with text_layer_hooks(encoder) as captured:
        for start, stop, ids_batch in batches(fit_ids, args.batch_size, device):
            outputs = forward_text_layers(encoder, ids_batch, pad_id, captured)
            for mode in MODES:
                _y_cpu, y, eligible = _batch_labels(
                    fit_targets[mode], start, stop, device)
                if not bool(eligible.any()):
                    continue
                n_tokens = int(y[eligible].numel())
                cursor = cursors[mode]
                null_y = null_labels[mode]["labels"][cursor:cursor + n_tokens].to(device)
                original_y = null_labels[mode]["original"][cursor:cursor + n_tokens]
                if not torch.equal(y[eligible].cpu(), original_y):
                    raise RuntimeError(f"fit token order changed for {mode}")
                cursors[mode] += n_tokens
                for layer in LAYERS:
                    x = outputs[layer][eligible]
                    if accs[mode][layer] is None:
                        accs[mode][layer] = make_fit_accumulator(
                            int(x.size(1)), int(class_ids[mode].numel()), device, dtype)
                    accumulate_fit(accs[mode][layer], x, y[eligible], null_y)
    for mode in MODES:
        if cursors[mode] != null_labels[mode]["labels"].numel():
            raise RuntimeError(f"not all fit labels were consumed for {mode}")

    real_sets = {mode: {} for mode in MODES}
    null_sets = {mode: {} for mode in MODES}
    for mode in MODES:
        for layer in LAYERS:
            real_sets[mode][layer] = solve_ridges(
                accs[mode][layer], lambdas, null=False)
            null_sets[mode][layer] = solve_ridges(
                accs[mode][layer], lambdas, null=True)
    # Release raw [d,d] accumulators; coefficients and standardizers remain.
    del accs

    val_ridge_sets = {
        mode: {
            layer: {
                "real": real_sets[mode][layer],
                "null": null_sets[mode][layer],
            } for layer in LAYERS
        } for mode in MODES
    }
    val_results = run_prediction_pass(
        encoder, val_ids, pad_id, val_targets, val_ridge_sets,
        args.batch_size, device, calculate_sse=True)

    selection = {mode: {} for mode in MODES}
    selected_indices = {mode: {} for mode in MODES}
    for mode in MODES:
        total = int(val_targets[mode]["total_by_seq"].sum())
        for layer in LAYERS:
            entries = val_results[mode][layer]["real"]
            for index, entry in enumerate(entries):
                entry["lambda"] = real_sets[mode][layer]["lambdas"][index]
            best_index, grid = choose_lambda(entries, total)
            selected_indices[mode][layer] = best_index
            best = grid[best_index]
            selection[mode][layer] = {
                "selected_lambda": best["lambda"],
                "selected_val_top1": best["val_top1"],
                "selected_val_onehot_mse": best["val_onehot_mse"],
                "selection_rule": "max val top1; tie -> min onehot SSE; tie -> smaller lambda",
                "grid": grid,
            }
            # Keep only the selected coefficient for all subsequent passes.
            for ridge in (real_sets[mode][layer], null_sets[mode][layer]):
                ridge["lambdas"] = [ridge["lambdas"][best_index]]
                ridge["coefficients"] = [ridge["coefficients"][best_index]]

    selected_ridge_sets = val_ridge_sets  # same objects, now one coefficient
    fit_results = run_prediction_pass(
        encoder, fit_ids, pad_id, fit_targets, selected_ridge_sets,
        args.batch_size, device)

    images, eval_text_ids, _captions, eval_meta = load_fixed_eval(args.eval_pt)
    del images
    eval_text_ids = torch.as_tensor(eval_text_ids, dtype=torch.long)
    if eval_text_ids.ndim != 2:
        raise SystemExit("fixed eval text_ids must be [N,L]")

    def make_split_report(ids, source_indices, targets, predictions,
                          selected_index):
        split_modes = {}
        for mode in MODES:
            class_ids_mode = class_ids[mode]
            controls = input_control_correct(
                ids, targets[mode], class_ids_mode, baseline_specs[mode], pad_id)
            baselines = {
                name: metric_from_counts(values, targets[mode], source_indices)
                for name, values in controls.items()
            }
            layer_report = {}
            for layer in LAYERS:
                real_entries = predictions[mode][layer]["real"]
                null_entries = predictions[mode][layer]["null"]
                if len(real_entries) == 1:
                    index = 0
                else:
                    index = selected_index[mode][layer]
                real = real_entries[index]
                null = null_entries[index]
                layer_report[layer] = {
                    "lambda": selection[mode][layer]["selected_lambda"],
                    "ridge": metric_from_counts(
                        real["correct_by_seq"], targets[mode], source_indices),
                    "label_shuffled_null_same_lambda": metric_from_counts(
                        null["correct_by_seq"], targets[mode], source_indices),
                }
            split_modes[mode] = {
                "n_classes": int(class_ids_mode.numel()),
                "targets": {
                    "base_positions": int(targets[mode]["all_by_seq"].sum()),
                    "eligible_positions": int(targets[mode]["total_by_seq"].sum()),
                    "coverage": (
                        float(targets[mode]["total_by_seq"].sum())
                        / max(int(targets[mode]["all_by_seq"].sum()), 1)
                        if int(targets[mode]["all_by_seq"].sum()) else None),
                },
                "baselines": baselines,
                "layers": layer_report,
            }
        return {
            "n_sequences": int(ids.size(0)),
            "source_indices": [int(index) for index in source_indices],
            "modes": split_modes,
        }

    splits = {
        "train_fit": make_split_report(
            fit_ids, fit_indices, fit_targets, fit_results, selected_indices),
        "validation": make_split_report(
            val_ids, val_indices, val_targets, val_results, selected_indices),
    }

    for skip in eval_skips:
        start = int(skip)
        stop = start + int(args.eval_rows)
        if start >= eval_text_ids.size(0) or stop > eval_text_ids.size(0):
            raise SystemExit(
                f"eval window skip={skip}, rows={args.eval_rows} exceeds fixed "
                f"eval set with {eval_text_ids.size(0)} rows")
        window_ids = eval_text_ids[start:stop].contiguous()
        window_layout = target_layout(window_ids, tokenizer, pad_id)
        window_targets = {
            mode: prepare_targets(window_ids, window_layout[mode], class_ids[mode])
            for mode in MODES
        }
        window_results = run_prediction_pass(
            encoder, window_ids, pad_id, window_targets, selected_ridge_sets,
            args.batch_size, device)
        source_indices = list(range(start, stop))
        name = f"eval_skip_{skip}"
        splits[name] = {
            "skip": start,
            "eval_rows_requested": int(args.eval_rows),
            "eval_rows_used": int(window_ids.size(0)),
            "start_source_index": start,
            **make_split_report(
                window_ids, source_indices, window_targets, window_results,
                selected_indices),
        }
        print(f"[eval] skip={skip} rows={window_ids.size(0)}", flush=True)

    report = {
        "schema": "jepa_text_token_identity_probe/v1",
        "source": {
            "ckpt": str(Path(args.ckpt).resolve()),
            "ckpt_sha256": sha256_file(args.ckpt),
            "manifest": str(manifest_path.resolve()),
            "manifest_sha256": sha256_file(manifest_path),
            "eval_pt": str(Path(args.eval_pt).resolve()),
            "eval_pt_sha256": sha256_file(args.eval_pt),
            "probe_sha256": sha256_file(__file__),
            "step": blob.get("step") or blob.get("global_step"),
            "eval_meta": eval_meta,
            "cfg": {
                key: getattr(cfg, key, None)
                for key in ("text_len", "image_size", "dim", "hidden_dim",
                            "text_frontend", "backbone")
            },
        },
        "protocol": {
            "encoder": "text_online only; clean ids; model.eval(); torch.no_grad()",
            "layers": {
                "embed": "frontend forward-pre input after normal positioning",
                "frontend": "frontend module output before external head_norm/head",
                "head": "head module output before shared core",
                "final": "shared-core output / returned text Z",
            },
            "train_stream": {
                "rows": int(args.train_rows),
                "seed": int(args.seed),
                "shuffle_buffer": 0,
                "include_source": False,
                "augment": False,
                "fit_rows": len(fit_indices),
                "validation_rows": len(val_indices),
                "fit_val_order": "first 75% fit; last 25% validation; no val refit",
            },
            "eval_windows": eval_skips,
            "eval_rows": int(args.eval_rows),
            "targets": {
                "all_valid": "ids != pad_id; physical sequence position for position majority",
                "odd_content": (
                    "text_content_mask; zero-based content ordinal odd; "
                    "sequence has >=4 content tokens; content ordinal for position majority"),
            },
            "ridge": {
                "family": "standardized-X multinomial one-hot ridge regression",
                "solve_dtype": args.solve_dtype,
                "lambdas": lambdas,
                "intercept": "fit class prior, unpenalized",
                "standardization": "fit eligible-token mean/std only",
                "classes": "fit-only count >= eligibility-min-count, top max-classes by count/token id",
                "selection": "per mode and layer on validation eligible top1",
                "sufficient_statistics": "XTX/XTY and index_add_; no NxdxK or NxK one-hot",
            },
            "null": {
                "kind": "one fixed permutation of fit eligible labels per mode",
                "same_features_and_lambda": True,
                "seed_by_mode": {
                    mode: null_labels[mode]["seed"] for mode in MODES
                },
                "permutation_sha256": {
                    mode: null_labels[mode]["permutation_sha256"] for mode in MODES
                },
            },
            "previous_physical_token": (
                "ids[:,l-1], with l=0 filled by pad; ineligible predictions are wrong"),
            "current_token_copy": "oracle current-id sanity check; correct by construction",
            "paired_bootstrap": {
                "unit": "sequence/source_index",
                "counts_location": "each metric.per_sequence[{source_index,correct,total,all_target_positions}]",
                "total_field": "total is eligible-token denominator; all_target_positions is pre-eligibility",
                "pairing": "same window/mode/source_index across layers and methods",
            },
            "boundary": BOUNDARY,
        },
        "eligibility": eligibility,
        "selection": selection,
        "splits": splits,
    }
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    temporary = output.with_suffix(output.suffix + ".tmp")
    temporary.write_text(
        json.dumps(report, ensure_ascii=False, indent=2, default=str) + "\n",
        encoding="utf-8")
    temporary.replace(output)
    print(f"[done] {output}", flush=True)


if __name__ == "__main__":
    main()
