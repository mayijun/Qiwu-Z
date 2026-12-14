#!/usr/bin/env python3
"""Read-only SADL supply/demand audit on real training optimizer windows.

The wrapper runs the unchanged training entry after installing observation-only
hooks.  For every optimizer step it accumulates the CLEAN online ``head ->
final`` rows from all ``grad_accum`` microbatches and reads Mbar's exact
``window_n/mu/C``.  It does not add a loss, perform a second forward, change RNG,
optimizer, backward, Mbar updates or checkpoint contents.

Example (training arguments after ``--`` are passed verbatim):

  PYTHONPATH=. python dev/probe_train_supply_window.py \
    --output /tmp/supply.json --steps 101-110 -- \
    --preset 0.3b ... --batch-size 1 --grad-accum 4 --steps 110

``--steps`` selects audit steps; training's own ``--steps`` remains the absolute
final step.  For a resume run, use the same ``--resume`` and absolute steps.

Only selected steps perform the expensive float64 SVD/eigendecompositions;
unselected steps retain the ordinary training path.  This wrapper is intended
for a short diagnostic run on an otherwise idle GPU, not for permanent every-step
production logging.  It installs process-local hooks and does not modify source
files, optimizer state, RNG, Mbar updates or saved checkpoints.

Demand (``qexc`` and ``qreg``) is read from Mbar's exact current optimizer
``window_n/mu/C``.  H excitation and head->final transmission use separately
accumulated float64 row moments because Mbar does not store cross-covariance.
If Mbar is disabled/empty, the script explicitly falls back to row moments and
marks ``demand_source=row_moments_fallback``.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

import torch

REPO = Path(__file__).resolve().parents[1]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from dev.common.supply import (  # noqa: E402
    RowMoments,
    combine_capacity,
    excitation_from_moments,
    regularizer_readouts,
    transmission_from_moments,
)


def jsonable(value):
    if isinstance(value, dict):
        return {str(k): jsonable(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [jsonable(v) for v in value]
    if isinstance(value, torch.Tensor):
        if value.numel() == 1:
            return jsonable(value.detach().cpu().item())
        return [jsonable(v) for v in value.detach().cpu().tolist()]
    if isinstance(value, float):
        return value if value == value and abs(value) != float("inf") else None
    return value


class SupplyWindowProbe:
    def __init__(self, output, steps, rho, gamma, emit_micro):
        self.output = Path(output)
        self.steps = steps
        self.rho, self.gamma = rho, gamma
        self.emit_micro = emit_micro
        self.raw = None
        self.current_step = None
        self.active = False
        self.in_main_forward = False
        self.clean_remaining = None
        self.head = {}
        self.moments = {}
        self.micro = None
        self.records = []
        self.micro_records = []
        self.seen_observe = set()
        self._installed = False

    # ---- installation -------------------------------------------------
    def install(self):
        if self._installed:
            return
        import training.train as tt
        from model import MultimodalJEPA

        original_forward = MultimodalJEPA.forward
        original_train = tt.train
        probe = self

        def model_forward(model, img, txt, *args, **kwargs):
            if not model.training:
                return original_forward(model, img, txt, *args, **kwargs)
            step = kwargs.get("step")
            if step is None and len(args) >= 3:
                # pad_id, mask_id, step
                step = args[2]
            step = int(step) if step is not None else None
            if step is not None and step != probe.current_step:
                probe.start_step(model, step)
            if not probe.active:
                return original_forward(model, img, txt, *args, **kwargs)
            probe.begin_micro()
            probe.in_main_forward = True
            try:
                return original_forward(model, img, txt, *args, **kwargs)
            finally:
                probe.in_main_forward = False

        def train_finish(model, batch_fn, *args, **kwargs):
            try:
                return original_train(model, batch_fn, *args, **kwargs)
            finally:
                probe.finish_step("train_end_window_retained")
                probe.write()

        MultimodalJEPA.forward = model_forward
        tt.train = train_finish

        import training.losses as losses
        original_observe = losses.observe_valid_rows

        def observed(model, modality, space, tokens, valid=None, *a, **kw):
            result = original_observe(model, modality, space, tokens, valid, *a, **kw)
            if (space == "token" and model.training and probe.active
                    and probe.in_main_forward):
                probe.note_token_observe(model, modality, tokens, valid)
            return result

        losses.observe_valid_rows = observed

        # commit_step_ema runs after optimizer.step but before the next step's
        # reset_window. Wrap the bank instance once the model exists.
        original_make_optimizer = tt.make_optimizer

        def make_optimizer(model, *args, **kwargs):
            probe.attach(model)
            return original_make_optimizer(model, *args, **kwargs)

        tt.make_optimizer = make_optimizer
        self._installed = True

    def attach(self, model):
        raw = model.module if hasattr(model, "module") else model
        if self.raw is raw:
            return
        self.raw = raw
        for modality, enc in (("image", raw.image_online), ("text", raw.text_online)):
            def head_hook(_module, _inputs, output, __modality=modality):
                # The first head execution after begin_micro is the clean input
                # encoding. Later masked/query heads are ignored.
                if (self.active and self.in_main_forward
                        and self.clean_remaining is not None
                        and not self.clean_remaining[__modality]):
                    self.head[__modality] = output.detach()
                    self.clean_remaining[__modality] = True
                return None

            enc.head.register_forward_hook(head_hook)

        bank = raw.memory_bank
        original_commit = bank.commit_step_ema

        def commit_with_audit(*args, **kwargs):
            # window has not been reset here; EMA commit does not modify it.
            self.finish_step("post_optimizer_pre_ema_commit")
            return original_commit(*args, **kwargs)

        bank.commit_step_ema = commit_with_audit

    # ---- row accumulation --------------------------------------------
    def start_step(self, model, step):
        if self.current_step is not None and self.current_step != step:
            self.finish_step("next_step_detected")
        self.attach(model)
        self.current_step = step
        self.active = self.steps is None or step in self.steps
        self.micro_index = -1
        self.moments = {}

    def begin_micro(self):
        self.micro_index += 1
        self.clean_remaining = {"image": False, "text": False}
        self.head = {}
        self.micro = {}

    def note_token_observe(self, model, modality, tokens, valid):
        if modality not in ("image", "text") or self.current_step is None:
            return
        key = (self.current_step, self.micro_index, modality)
        if key in self.seen_observe:
            return
        self.seen_observe.add(key)
        z = tokens.detach()
        valid_z = valid.detach().bool() if valid is not None else torch.ones(
            z.shape[:2], dtype=torch.bool, device=z.device)
        h = self.head.get(modality)
        if h is None:
            raise RuntimeError(f"missing clean head output for {modality}")
        if h.shape[:2] != z.shape[:2]:
            raise RuntimeError(f"head/final sequence mismatch for {modality}")
        mask = valid_z
        h_rows = h[mask].float().cpu()
        z_rows = z[mask].float().cpu()
        if h_rows.shape[0] != z_rows.shape[0]:
            raise RuntimeError("head/final valid row count mismatch")
        moments = self.moments.get(modality)
        if moments is None:
            moments = RowMoments(h_rows.shape[1], z_rows.shape[1])
            self.moments[modality] = moments
        before = moments.n
        moments.update(h_rows, z_rows)
        if moments.n - before != int(z_rows.shape[0]):
            raise RuntimeError("row accumulation count mismatch")

    # ---- scoring ------------------------------------------------------
    def mbar_window(self, modality):
        ent = self.raw.memory_bank._entries.get((modality, "token"))
        if ent is None:
            return None
        return {
            "n": float(ent["window_n"].detach().cpu()),
            "mu": ent["window_mu"].detach().cpu().double(),
            "C": ent["window_C"].detach().cpu().double(),
            "G": float(ent["window_G"].detach().cpu()),
            "within_valid": bool(ent["window_within_valid"].detach().cpu()),
            "higher_valid": bool(ent["window_higher_valid"].detach().cpu()),
            "calib_n": float(ent["calib_n"].detach().cpu()),
        }

    def score(self, modality, moments, mbar):
        if moments is None or moments.n <= 1:
            return {"modality": modality, "valid": False,
                    "microbatches_seen": self.micro_index + 1,
                    "reason": "NO_OR_INSUFFICIENT_ROWS",
                    "n": 0 if moments is None else moments.n}
        m = moments.moments()
        n = m["n"]
        he = excitation_from_moments(n, m["mu_h"], m["CH"], gamma=self.gamma)
        tr = transmission_from_moments(n, m["CH"], m["CZ"], m["CHZ"],
                                        rho=self.rho, gamma=self.gamma)
        # Demand comes from the exact Mbar window when available. Row moments
        # remain the source of H excitation and cross-covariance transmission.
        if mbar is not None and mbar["n"] > 1:
            zn = mbar["n"]
            ze = excitation_from_moments(zn, mbar["mu"], mbar["C"], gamma=self.gamma)
            reg = regularizer_readouts(zn, mbar["C"])
            demand_source = "mbar_window"
        else:
            zn = n
            ze = excitation_from_moments(zn, m["mu_z"], m["CZ"], gamma=self.gamma)
            reg = regularizer_readouts(zn, m["CZ"])
            demand_source = "row_moments_fallback"
        cap = None
        if he.get("valid") and ze.get("valid") and tr.get("valid"):
            cap = combine_capacity(ze["score"], he["score"], tr["score"], reg)
        rec = {"step": self.current_step, "modality": modality,
               "microbatches_seen": self.micro_index + 1,
               "rho": self.rho, "gamma": self.gamma, "demand_source": demand_source,
               "H_exc": he, "Z_exc": ze, "transmission": tr,
               "reference_regularizers": reg, "capacity": cap}
        if mbar is not None and mbar["n"] > 0:
            C = mbar["C"]
            rec["mbar_window"] = {
                "n": mbar["n"], "G": mbar["G"],
                "within_valid": mbar["within_valid"],
                "higher_valid": mbar["higher_valid"],
                "calib_n": mbar["calib_n"],
                "C_rel_fro_vs_row_moments": float(
                    (C - m["CZ"]).norm() / m["CZ"].norm().clamp_min(1e-12)),
                "C_abs_max_vs_row_moments": float((C - m["CZ"]).abs().max()),
                "n_diff": n - mbar["n"],
            }
        return rec

    def finish_step(self, phase):
        if self.current_step is None:
            return
        if self.active:
            for modality in ("image", "text"):
                rec = self.score(modality, self.moments.get(modality),
                                 self.mbar_window(modality))
                rec["phase"] = phase
                self.records.append(rec)
                c = rec.get("capacity") or {}
                print("SUPPLY_WINDOW " + json.dumps(jsonable({
                    "step": self.current_step, "modality": modality,
                    "n": rec.get("H_exc", {}).get("n"),
                    "micros": rec["microbatches_seen"],
                    "qexc_minus_k": c.get("qexc_minus_k"),
                    "qescape_minus_k": c.get("q_escape_minus_k"),
                    "qgauss_minus_k": c.get("q_gauss_minus_k"),
                    "mbar_relerr": rec.get("mbar_window", {}).get(
                        "C_rel_fro_vs_row_moments"),
                })), flush=True)
        self.current_step = None
        self.moments = {}
        self.head = {}
        self.micro = {}

    def write(self):
        self.output.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "schema": "train-supply-window/v1",
            "scope": "real training clean online head->final rows; exact optimizer "
                     "window; token rows are not independent sequences",
            "rho": self.rho, "gamma": self.gamma,
            "selected_steps": sorted(self.steps) if self.steps is not None else "all",
            "records": self.records,
        }
        tmp = self.output.with_suffix(self.output.suffix + ".tmp")
        tmp.write_text(json.dumps(jsonable(payload), ensure_ascii=False), encoding="utf-8")
        os.replace(tmp, self.output)


def main(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    if "--" not in argv:
        raise SystemExit("expected -- before unchanged training.train arguments")
    own, train_args = argv[:argv.index("--")], argv[argv.index("--") + 1:]
    ap = argparse.ArgumentParser()
    ap.add_argument("--output", required=True)
    ap.add_argument("--steps", default="", help="comma list and/or inclusive a-b")
    ap.add_argument("--rho", type=float, default=1e-3)
    ap.add_argument("--gamma", type=float, default=9.0)
    args = ap.parse_args(own)
    steps = None
    if args.steps.strip():
        steps = set()
        for part in args.steps.split(","):
            if "-" in part:
                a, b = part.split("-", 1)
                steps.update(range(int(a), int(b) + 1))
            else:
                steps.add(int(part))
    probe = SupplyWindowProbe(args.output, steps, args.rho, args.gamma, False)
    probe.install()
    sys.argv = [sys.argv[0]] + train_args
    import training.train as tt
    try:
        tt.main()
    finally:
        probe.finish_step("process_finally")
        probe.write()


if __name__ == "__main__":
    main()
