#!/usr/bin/env python3
"""Nonlinear token-identity readout over an exported frozen-feature archive.

Generic over the archive/checkpoint and deliberately has no default archive,
run name or checkpoint.  C293's protocol is pre-registered in its experiment
directory; callers pass that archive and an output JSON path.

The probe trains one small MLP per target mode and layer, selects epochs only
on validation eligible top1, and evaluates train-fit/validation/two eval windows.
It trains probe parameters only: no encoder, decoder, queue or model checkpoint
is modified.  This is a finite readout family, not MI or an information bound.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import sys
from pathlib import Path

import torch
from torch import nn

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from dev.probe_text_token_identity import (  # noqa: E402
    MODES,
    build_baseline_spec,
    encode_labels,
    metric_from_counts,
    prepare_targets,
    select_class_ids,
)

LAYERS = ("embed", "frontend", "head", "final")


def sha256_file(path: str | Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def load_archive(path: str | Path) -> dict:
    blob = torch.load(path, map_location="cpu", weights_only=False)
    if blob.get("schema") != "c293-text-token-features/v1":
        raise ValueError(f"unsupported feature archive schema: {blob.get('schema')!r}")
    if list(blob.get("layers", [])) != list(LAYERS):
        raise ValueError(f"archive layers {blob.get('layers')} do not match {LAYERS}")
    return blob


def split_records(records, split):
    rows = [r for r in records if r["split"] == split]
    if not rows:
        raise ValueError(f"split {split!r} is empty")
    rows.sort(key=lambda r: int(r["source_index"]))
    if split.startswith("eval"):
        # The exporter stores per-window local indices.  C285 reports the
        # original fixed-archive row = skip + local; preserve that global key
        # for paired comparisons without changing the archive file.
        skip = int(split[len("eval"):])
        rows = [dict(r, source_index=skip + int(r["source_index"])) for r in rows]
    return rows


def ids_tensor(rows):
    """Pad token ids to a common length; feature archives store valid ids only.

    The export removes pad positions, but preserves physical_position.  To reuse
    the exact C285 class selection and baselines we only need valid positions:
    construct a compact [N,Lmax] layout with all entries valid and use the
    original physical positions separately.
    """
    length = max(int(r["ids"].numel()) for r in rows)
    ids = torch.zeros((len(rows), length), dtype=torch.long)
    valid = torch.zeros_like(ids, dtype=torch.bool)
    positions = torch.zeros_like(ids)
    content_positions = torch.full_like(ids, -1)
    odd = torch.zeros_like(ids, dtype=torch.bool)
    for i, row in enumerate(rows):
        n = int(row["ids"].numel())
        ids[i, :n] = row["ids"]
        valid[i, :n] = True
        positions[i, :n] = row["physical_position"]
        content_positions[i, :n] = row["content_position"]
        odd[i, :n] = row["odd_content"]
    layouts = {
        "all_valid": {"mask": valid, "positions": positions},
        "odd_content": {"mask": odd, "positions": content_positions},
    }
    return ids, layouts


def build_targets(rows, class_info=None):
    ids, layouts = ids_tensor(rows)
    if class_info is None:
        raise ValueError("class_info is required for evaluation targets")
    targets = {}
    for mode in MODES:
        class_ids = class_info[mode]["class_ids_tensor"]
        # select_class_ids was run on fit rows with the original valid masks.
        # Here the compact all-valid layout preserves exactly the exported rows.
        target = prepare_targets(ids, layouts[mode], class_ids)
        targets[mode] = target
    return ids, targets


def standardizer(x):
    mean = x.mean(dim=0)
    std = x.std(dim=0, unbiased=False).clamp_min(1e-6)
    return mean, std


class TokenMLP(nn.Module):
    def __init__(self, dim, hidden, classes):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(dim, hidden),
            nn.GELU(),
            nn.Linear(hidden, classes),
        )

    def forward(self, x):
        return self.net(x)


def features_for(rows, layer, mean=None, std=None):
    xs = [r[layer].float() for r in rows]
    x = torch.cat(xs, dim=0)
    if mean is None:
        mean, std = standardizer(x)
    # Build per-row valid index maps after concatenation.  Each row's saved
    # tensors already contain only valid positions in their original order.
    return x, mean, std


def row_token_offsets(rows):
    offsets = []
    start = 0
    for row in rows:
        n = int(row["ids"].numel())
        offsets.append((start, start + n))
        start += n
    return offsets


def selected_flat_indices(rows, target, mode=None):
    """Map [N,L] eligible positions to concatenated exported-token rows."""
    eligible = target["eligible"]
    offsets = row_token_offsets(rows)
    indices = []
    seq_indices = []
    for i, (lo, hi) in enumerate(offsets):
        row = rows[i]
        n = hi - lo
        # ids_tensor places the first n valid entries in order; the target mask
        # is therefore the first n entries of this compact sequence row.
        mask = eligible[i, :n]
        local = mask.nonzero(as_tuple=False).flatten()
        indices.extend((lo + local).tolist())
        seq_indices.extend([i] * int(local.numel()))
    return torch.tensor(indices, dtype=torch.long), torch.tensor(seq_indices, dtype=torch.long)


def accuracy_from_logits(logits, y, seq_index, n_sequences):
    correct = logits.argmax(dim=1).eq(y)
    return torch.bincount(seq_index[correct], minlength=n_sequences).cpu()


def eligible_token_metadata(rows, target):
    """Map compact eligible class positions back to source token attributes.

    The returned ``flat_index`` refers to the concatenation of all valid rows
    produced by ``features_for`` and must agree with ``selected_flat_indices``.
    """
    eligible = target["eligible"]
    offsets = row_token_offsets(rows)
    output = {key: [] for key in (
        "flat_index", "sequence_index", "source_index", "token_id",
        "class_col", "physical_position", "content_position")}
    for i, (lo, hi) in enumerate(offsets):
        row = rows[i]
        n = hi - lo
        local = eligible[i, :n].nonzero(as_tuple=False).flatten()
        output["flat_index"].extend((lo + local).tolist())
        output["sequence_index"].extend([i] * int(local.numel()))
        output["source_index"].extend([int(row["source_index"])] * int(local.numel()))
        output["token_id"].extend(row["ids"][local].tolist())
        output["class_col"].extend(target["y"][i, :n][local].tolist())
        output["physical_position"].extend(row["physical_position"][local].tolist())
        output["content_position"].extend(row["content_position"][local].tolist())
    return {key: torch.tensor(values, dtype=torch.long)
            for key, values in output.items()}


def predict_class_columns(model, x, batch_size=1024):
    model.eval()
    predictions = []
    with torch.no_grad():
        for start in range(0, x.size(0), batch_size):
            stop = min(x.size(0), start + batch_size)
            predictions.append(model(x[start:stop]).argmax(dim=1).cpu())
    return torch.cat(predictions) if predictions else torch.empty(0, dtype=torch.long)


def evaluate(model, x, y, seq_index, n_sequences, batch_size=1024):
    model.eval()
    correct = torch.zeros(n_sequences, dtype=torch.long)
    loss_sum = 0.0
    with torch.no_grad():
        for start in range(0, x.size(0), batch_size):
            stop = min(x.size(0), start + batch_size)
            logits = model(x[start:stop])
            loss_sum += nn.functional.cross_entropy(logits, y[start:stop], reduction="sum").item()
            c = logits.argmax(dim=1).eq(y[start:stop])
            correct += torch.bincount(
                seq_index[start:stop][c], minlength=n_sequences).cpu()
    return correct, loss_sum / max(x.size(0), 1)


def paired_sequence_bootstrap(mlp_correct, linear_correct, target, source_indices,
                             samples, seed):
    """Whole-sequence paired accuracy delta; no token independence assumed."""
    total = target["total_by_seq"].to(torch.long)
    mlp = mlp_correct.to(torch.float64)
    linear = linear_correct.to(torch.float64)
    valid = total.gt(0)
    if not bool(valid.any()):
        return None
    # Accuracy over eligible tokens; sequences with zero eligible tokens do not
    # affect either numerator or denominator and are excluded from resampling.
    numerator_delta = mlp - linear
    idx = valid.nonzero(as_tuple=False).flatten()
    num = numerator_delta[idx]
    den = total[idx].to(torch.float64)
    observed = float(num.sum() / den.sum())
    rng = torch.Generator(device="cpu").manual_seed(seed)
    values = []
    n = idx.numel()
    for _ in range(int(samples)):
        pick = torch.randint(0, n, (n,), generator=rng)
        values.append(float(num[pick].sum() / den[pick].sum().clamp_min(1)))
    values.sort()
    ordered = torch.tensor(values, dtype=torch.float64)
    lo = float(torch.quantile(ordered, 0.025))
    hi = float(torch.quantile(ordered, 0.975))
    return {
        "metric": "mlp_minus_linear_eligible_top1",
        "observed": observed,
        "ci95": [lo, hi],
        "bootstrap": int(samples),
        "seed": int(seed),
        "unit": "whole sequence; only sequences with eligible tokens resampled",
        "n_sequences": n,
        "source_indices": [int(source_indices[i]) for i in idx.tolist()],
    }


def linear_per_sequence(reference, split_name, mode, layer):
    splits = reference["splits"]
    key = {
        "train_fit": "train_fit",
        "validation": "validation",
        "eval0": "eval_skip_0",
        "eval128": "eval_skip_128",
    }[split_name]
    rows = splits[key]["modes"][mode]["layers"][layer]["ridge"]["per_sequence"]
    return torch.tensor([int(r["correct"]) for r in rows], dtype=torch.long)


def run(args):
    archive_path = Path(args.archive)
    archive = load_archive(archive_path)
    records = archive["records"]
    fit_rows_all = split_records(records, "train")
    n_fit = int(round(len(fit_rows_all) * 0.75))
    fit_rows = fit_rows_all[:n_fit]
    val_rows = fit_rows_all[n_fit:]
    splits = {
        "train_fit": fit_rows,
        "validation": val_rows,
        "eval0": split_records(records, "eval0"),
        "eval128": split_records(records, "eval128"),
    }

    # C285 class selection needs the original fit token ids and masks.  Build
    # compact targets and select classes only on the first 768 rows.
    _, fit_layout = ids_tensor(fit_rows)
    class_info = {}
    fit_ids, _ = ids_tensor(fit_rows)
    reference = None
    if args.linear_reference:
        reference = json.loads(Path(args.linear_reference).read_text())

    for mode in MODES:
        selected, info = select_class_ids(
            fit_ids, fit_layout[mode]["mask"], args.min_count, args.max_classes)
        if reference is not None:
            old = reference["eligibility"][mode]
            checks = {
                "class_ids": old["class_ids"],
                "class_fit_counts": old["class_fit_counts"],
                "fit_eligible_positions": old["fit_eligible_positions"],
                "fit_target_positions": old["fit_target_positions"],
            }
            current = {
                "class_ids": info["class_ids"],
                "class_fit_counts": info["class_fit_counts"],
                "fit_eligible_positions": info["fit_eligible_positions"],
                "fit_target_positions": info["fit_target_positions"],
            }
            if current != checks:
                raise RuntimeError(
                    f"C285 eligibility mismatch for {mode}: current={current} reference={checks}")
        info["class_ids_tensor"] = selected
        class_info[mode] = info

    all_targets = {}
    for split, rows in splits.items():
        _, targets = build_targets(rows, class_info)
        all_targets[split] = targets

    torch.manual_seed(args.seed)
    if args.device == "auto":
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        device = torch.device(args.device)

    output = {
        "schema": "c293-text-token-mlp/v1",
        "archive": str(archive_path),
        "archive_sha256": sha256_file(archive_path),
        "ckpt_step": archive.get("ckpt_step"),
        "protocol": {
            "hidden": args.hidden,
            "layers": list(LAYERS),
            "optimization": f"AdamW lr={args.lr} weight_decay={args.weight_decay}",
            "batch_tokens": args.batch_tokens,
            "max_epochs": args.max_epochs,
            "patience": args.patience,
            "seed": args.seed,
            "precision": "float32 features/probe",
            "fit_rows": len(fit_rows),
            "validation_rows": len(val_rows),
            "eval_rows": {k: len(v) for k, v in splits.items() if k.startswith("eval")},
            "selection": "first epoch with highest validation eligible top1; strict improvement resets patience",
            "no_eval_model_selection": True,
        },
        "class_eligibility": {
            mode: {k: v for k, v in info.items() if k != "class_ids_tensor"}
            for mode, info in class_info.items()
        },
        "modes": {},
        "boundary": (
            "Finite MLP readout only; not MI, a nonlinear information upper bound, "
            "semantic equivalence, causal decoder use or cross-modal alignment. "
            "Only probe parameters trained; one p0h checkpoint and fixed Flickr rows."
        ),
    }

    predictions_by_mode_layer = {
        mode: {layer: {} for layer in LAYERS} for mode in MODES}
    for mode in MODES:
        output["modes"][mode] = {}
        for layer in LAYERS:
            x_fit_all, _, _ = features_for(fit_rows, layer)
            fit_idx, fit_seq = selected_flat_indices(fit_rows, all_targets["train_fit"][mode])
            y_fit = all_targets["train_fit"][mode]["y"][
                all_targets["train_fit"][mode]["eligible"]]
            if y_fit.numel() != fit_idx.numel():
                raise RuntimeError("fit label/index mismatch")
            # Fit-only standardizer on this mode's eligible training tokens,
            # matching the C285 ridge protocol rather than all valid tokens.
            x_fit_raw = x_fit_all[fit_idx]
            mean = x_fit_raw.mean(dim=0)
            std = x_fit_raw.std(dim=0, unbiased=False).clamp_min(1e-6)
            x_fit = ((x_fit_raw - mean) / std).to(device)
            y_fit = y_fit.to(device)
            fit_seq = fit_seq.to(device)

            x_val_all, _, _ = features_for(val_rows, layer, mean, std)
            x_val_all = ((x_val_all - mean) / std).to(device)
            val_idx, val_seq = selected_flat_indices(val_rows, all_targets["validation"][mode])
            y_val = all_targets["validation"][mode]["y"][
                all_targets["validation"][mode]["eligible"]].to(device)
            x_val = x_val_all[val_idx.to(device)]
            val_seq = val_seq.to(device)

            layer_out = {}
            for tag in ("real", "label_shuffled_null"):
                if tag == "label_shuffled_null":
                    null_gen = torch.Generator(device="cpu").manual_seed(
                        args.null_seed + (0 if mode == "all_valid" else 1))
                    null_perm = torch.randperm(y_fit.numel(), generator=null_gen)
                    y_train = y_fit[null_perm.to(device)]
                    permutation_sha256 = hashlib.sha256(
                        null_perm.numpy().tobytes()).hexdigest()
                else:
                    y_train = y_fit
                    permutation_sha256 = None

                model = TokenMLP(
                    x_fit.size(1), args.hidden,
                    len(class_info[mode]["class_ids_tensor"])).to(device)
                opt = torch.optim.AdamW(
                    model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
                best = {"top1": -1.0, "ce": float("inf"), "epoch": -1, "state": None}
                bad_epochs = 0
                history = []
                n = x_fit.size(0)
                generator = torch.Generator(device="cpu").manual_seed(args.seed)
                for epoch in range(1, args.max_epochs + 1):
                    model.train()
                    perm = torch.randperm(n, generator=generator)
                    train_loss = 0.0
                    for start in range(0, n, args.batch_tokens):
                        idx = perm[start:start + args.batch_tokens].to(device)
                        opt.zero_grad(set_to_none=True)
                        logits = model(x_fit[idx])
                        loss = nn.functional.cross_entropy(logits, y_train[idx])
                        loss.backward()
                        opt.step()
                        train_loss += loss.item() * idx.numel()
                    val_correct, val_ce = evaluate(
                        model, x_val, y_val, val_seq, len(val_rows))
                    val_top1 = float(val_correct.sum() / max(y_val.numel(), 1))
                    train_ce = train_loss / max(n, 1)
                    history.append({"epoch": epoch, "train_ce": train_ce,
                                    "val_ce": val_ce, "val_top1": val_top1})
                    improved = val_top1 > best["top1"] + 1e-12
                    if improved:
                        best = {
                            "top1": val_top1, "ce": val_ce, "epoch": epoch,
                            "state": {k: v.detach().cpu().clone()
                                      for k, v in model.state_dict().items()},
                        }
                        bad_epochs = 0
                    else:
                        bad_epochs += 1
                    if bad_epochs >= args.patience:
                        break
                if best["state"] is None:
                    raise RuntimeError("MLP did not produce a selected state")
                model.load_state_dict(best["state"])

                tag_out = {
                    "selected_epoch": best["epoch"],
                    "selected_val_top1": best["top1"],
                    "selected_val_ce": best["ce"],
                    "epochs_ran": len(history),
                    "history": history,
                    "fit_label_permutation_sha256": permutation_sha256,
                    "splits": {},
                }
                for split, rows in splits.items():
                    target = all_targets[split][mode]
                    x_all, _, _ = features_for(rows, layer, mean, std)
                    x_all = ((x_all - mean) / std).to(device)
                    idx, seq = selected_flat_indices(rows, target, mode)
                    y = target["y"][target["eligible"]].to(device)
                    correct, ce = evaluate(
                        model, x_all[idx.to(device)], y, seq.to(device), len(rows))
                    source_indices = [int(r["source_index"]) for r in rows]
                    metrics = metric_from_counts(correct, target, source_indices)
                    split_out = {"mlp": metrics, "ce": ce}
                    if tag == "real" and args.prediction_output and split.startswith("eval"):
                        metadata = eligible_token_metadata(rows, target)
                        if not torch.equal(metadata["flat_index"], idx.cpu()):
                            raise RuntimeError(f"token metadata/index mismatch {split}/{mode}/{layer}")
                        if not torch.equal(metadata["sequence_index"], seq.cpu()):
                            raise RuntimeError(f"token metadata/sequence mismatch {split}/{mode}/{layer}")
                        predictions = predict_class_columns(model, x_all[idx.to(device)])
                        if predictions.numel() != y.numel():
                            raise RuntimeError("prediction/target length mismatch")
                        prediction_records = []
                        for j in range(predictions.numel()):
                            prediction_records.append({
                                "sequence_index": int(metadata["sequence_index"][j]),
                                "source_index": int(metadata["source_index"][j]),
                                "token_id": int(metadata["token_id"][j]),
                                "target_col": int(metadata["class_col"][j]),
                                "pred_col": int(predictions[j]),
                                "physical_position": int(metadata["physical_position"][j]),
                                "content_position": int(metadata["content_position"][j]),
                            })
                        predictions_by_mode_layer[mode][layer][split] = {
                            "selected_epoch": best["epoch"],
                            "class_ids": class_info[mode]["class_ids"],
                            "tokens": prediction_records,
                        }
                    if (tag == "real" and reference is not None
                            and split in ("train_fit", "validation", "eval0", "eval128")):
                        ref_split = {
                            "train_fit": "train_fit",
                            "validation": "validation",
                            "eval0": "eval_skip_0",
                            "eval128": "eval_skip_128",
                        }[split]
                        ref_ridge = reference["splits"][ref_split]["modes"][mode]["layers"][layer]["ridge"]
                        if (ref_ridge["eligible_targets"] != metrics["eligible_targets"]
                                or ref_ridge["all_target_positions"] != metrics["all_target_positions"]):
                            raise RuntimeError(f"linear denominator/source mismatch {split}/{mode}/{layer}")
                        if [int(r["source_index"]) for r in rows] != [
                                int(r["source_index"]) for r in ref_ridge["per_sequence"]]:
                            raise RuntimeError(f"linear source-index mismatch {split}/{mode}/{layer}")
                        if [int(r["total"]) for r in ref_ridge["per_sequence"]] != [
                                int(x) for x in target["total_by_seq"].tolist()]:
                            raise RuntimeError(f"linear per-sequence denominator mismatch {split}/{mode}/{layer}")
                        linear_correct = linear_per_sequence(
                            reference, split, mode, layer)
                        if linear_correct.numel() != len(rows):
                            raise RuntimeError(
                                f"linear sequence mismatch {split}/{mode}/{layer}: "
                                f"{linear_correct.numel()} vs {len(rows)}")
                        split_out["linear_reference_top1"] = float(
                            linear_correct.sum() / max(target["total_by_seq"].sum(), 1))
                        if split.startswith("eval"):
                            seed = args.bootstrap_seed
                            split_out["paired_bootstrap"] = paired_sequence_bootstrap(
                                correct, linear_correct, target, source_indices,
                                args.bootstrap, seed)
                    tag_out["splits"][split] = split_out
                    if tag == "real":
                        print(f"{mode:11s} {layer:8s} {split:10s} "
                              f"epoch={best['epoch']:2d} top1={metrics['top1']:.6f} "
                              f"ce={ce:.4f}", flush=True)
                layer_out[tag] = tag_out
            output["modes"][mode][layer] = layer_out

    output["decision"] = {
        "rule": "nonlinear_rescue if odd_content head/final eval gain >=.05 both windows, same sign and one 95% CI excludes zero",
        "status": "computed_after_eval",
    }
    path = Path(args.output)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(output, ensure_ascii=False, indent=2), encoding="utf-8")
    tmp.replace(path)
    print(f"wrote {path}")
    if args.prediction_output:
        prediction_path = Path(args.prediction_output)
        prediction_path.parent.mkdir(parents=True, exist_ok=True)
        prediction_blob = {
            "schema": "c294-token-predictions/v1",
            "source_result_sha256": sha256_file(path),
            "archive_sha256": output["archive_sha256"],
            "seed": args.seed,
            "note": "Argmax class predictions for eval eligible tokens only; token_id is the true input ID.",
            "modes": predictions_by_mode_layer,
        }
        tmp_predictions = prediction_path.with_suffix(prediction_path.suffix + ".tmp")
        tmp_predictions.write_text(
            json.dumps(prediction_blob, ensure_ascii=False, separators=(",", ":")),
            encoding="utf-8")
        tmp_predictions.replace(prediction_path)
        print(f"wrote {prediction_path}")


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--archive", required=True, help="exported text feature .tensordata/.pt")
    p.add_argument("--output", required=True)
    p.add_argument("--prediction-output", default=None,
                   help="optional compact per-eval-token argmax archive for paired strata analysis")
    p.add_argument("--linear-reference", default=None,
                   help="C285 text_token_identity.json for paired per-sequence deltas")
    p.add_argument("--hidden", type=int, default=256)
    p.add_argument("--min-count", type=int, default=10)
    p.add_argument("--max-classes", type=int, default=512)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--weight-decay", type=float, default=1e-4)
    p.add_argument("--batch-tokens", type=int, default=256)
    p.add_argument("--max-epochs", type=int, default=60)
    p.add_argument("--patience", type=int, default=12)
    p.add_argument("--seed", type=int, default=293)
    p.add_argument("--null-seed", type=int, default=20261213)
    p.add_argument("--bootstrap", type=int, default=5000)
    p.add_argument("--bootstrap-seed", type=int, default=293)
    p.add_argument("--device", default="auto")
    args = p.parse_args(argv)
    if args.hidden < 1 or args.max_epochs < 1 or args.patience < 1:
        raise SystemExit("hidden/max-epochs/patience must be positive")
    run(args)


if __name__ == "__main__":
    main()
