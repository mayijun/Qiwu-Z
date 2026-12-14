"""Closed-form ridge token identity probes with explicit priors.

This is a diagnostic readout, not a language model or a mutual-information
estimator.  Features are standardized using training rows only; one-hot token
targets are centered but not divided by class frequency.
"""
from __future__ import annotations

from dataclasses import dataclass

import torch


@dataclass
class RidgeClasses:
    token_ids: torch.Tensor
    class_of: dict[int, int]

    @classmethod
    def from_train(cls, ids: torch.Tensor, min_count: int, max_classes: int):
        values, counts = ids.unique(return_counts=True)
        keep = [(int(t), int(c)) for t, c in zip(values, counts)
                if int(c) >= int(min_count)]
        # Frequency order, with token id as a deterministic tie-breaker.
        keep.sort(key=lambda item: (-item[1], item[0]))
        keep = keep[:int(max_classes)]
        token_ids = torch.tensor([t for t, _ in keep], dtype=torch.long)
        return cls(token_ids, {t: i for i, (t, _) in enumerate(keep)})

    def labels(self, ids: torch.Tensor):
        target = torch.full(ids.shape, -1, dtype=torch.long)
        for token, index in self.class_of.items():
            target[ids == token] = index
        return target


class RidgeTokenPath:
    """Efficient lambda path using one eigendecomposition of X^T X."""

    def __init__(self, x: torch.Tensor, ids: torch.Tensor, *,
                 min_count=10, max_classes=512, lambdas=(1., 10., 100., 1000.),
                 classes: RidgeClasses | None = None):
        self.x = x.float()
        self.ids = ids.long()
        self.classes = classes or RidgeClasses.from_train(
            self.ids, min_count, max_classes)
        self.lambdas = tuple(float(v) for v in lambdas)
        self.mx = self.x.mean(0)
        self.sx = self.x.std(0, unbiased=False).clamp_min(1e-6)
        xs = (self.x - self.mx) / self.sx
        self.my_onehot = None
        y = self.classes.labels(self.ids)
        eligible = y >= 0
        # Ineligible training rows are not class targets; keeping their zero
        # one-hot would treat them as an extra "none" class.  Fit on eligible
        # rows only.  Metrics still report all targets separately.
        xs = xs[eligible]
        y = y[eligible]
        k = len(self.classes.token_ids)
        onehot = torch.nn.functional.one_hot(y, k).float()
        self.my = onehot.mean(0)
        yc = onehot - self.my
        self.xtx = xs.t() @ xs
        self.xty = xs.t() @ yc
        self.eigenvalues, self.eigenvectors = torch.linalg.eigh(
            self.xtx.double())
        self.eigenvalues = self.eigenvalues.float()
        self.eigenvectors = self.eigenvectors.float()
        self._models = {}

    def model(self, lam: float):
        lam = float(lam)
        if lam not in self._models:
            q = self.eigenvectors
            filtered = q @ ((q.t() @ self.xty) /
                            (self.eigenvalues[:, None] + lam).clamp_min(1e-12))
            w = filtered / self.sx[:, None]
            b = self.my - self.mx @ w
            self._models[lam] = (w, b)
        return self._models[lam]

    def select_lambda(self, x_val, ids_val, positions_val=None):
        best = None
        for lam in self.lambdas:
            metrics = evaluate_token_model(
                self.model(lam), self.classes, x_val, ids_val,
                positions=positions_val)
            key = (metrics["top1_eligible"], -lam)
            if best is None or key > best[0]:
                best = (key, lam, metrics)
        return best[1], best[2]


def evaluate_token_model(model, classes, x, ids, *, positions=None,
                         sequence=None, position_priors=None,
                         global_prior_token=None, input_ids=None,
                         previous_ids=None):
    w, b = model
    x = x.float()
    ids = ids.long()
    y = classes.labels(ids)
    eligible = y >= 0
    n = int(ids.numel())
    n_eligible = int(eligible.sum())
    scores = x @ w + b
    pred_class = scores.argmax(1)
    pred_token = classes.token_ids[pred_class]
    correct = (pred_token == ids) & eligible
    out = {
        "n_targets": n,
        "n_eligible": n_eligible,
        "coverage": n_eligible / n if n else None,
        "correct_eligible": int(correct.sum()),
        "top1_eligible": float(correct[eligible].float().mean()) if n_eligible else None,
        "correct_all_targets": int(correct.sum()),
        "top1_all_targets": float(correct.float().mean()) if n else None,
    }

    def baseline(name, predicted_tokens):
        predicted_tokens = torch.as_tensor(predicted_tokens, dtype=torch.long)
        # Input-copy and previous-token controls can be correct for ids that
        # are outside the fitted class set.  Global/position majority predicts
        # eligible ids only, so their all-target count is unaffected.
        hit = predicted_tokens == ids
        eligible_hit = hit & eligible
        out[f"{name}_top1_eligible"] = (
            float(eligible_hit[eligible].float().mean()) if n_eligible else None)
        out[f"{name}_top1_all_targets"] = float(hit.float().mean()) if n else None
        out[f"{name}_correct_all"] = int(hit.sum())

    if global_prior_token is not None:
        baseline("global_majority", torch.full_like(ids, int(global_prior_token)))
    if position_priors is not None and positions is not None:
        pos = positions.long()
        pred = torch.tensor([
            int(position_priors.get(int(p), global_prior_token or 0))
            for p in pos.tolist()], dtype=torch.long)
        baseline("position_majority", pred)
    if input_ids is not None:
        baseline("current_input_copy", input_ids.long())
    if previous_ids is not None:
        baseline("previous_input", previous_ids.long())
    if sequence is not None:
        sequence = sequence.long()
        rows = []
        for sid in sequence.unique(sorted=True).tolist():
            take = sequence == sid
            rows.append({"sequence": int(sid), "n": int(take.sum()),
                         "correct": int(correct[take].sum()),
                         "eligible": int((take & eligible).sum())})
        out["sequence_rows"] = rows
    return out


def majority_priors(ids, positions, eligible_tokens):
    eligible = torch.isin(ids, eligible_tokens)
    counts = {}
    for token in ids[eligible].tolist():
        counts[int(token)] = counts.get(int(token), 0) + 1
    global_token = max(counts, key=lambda t: (counts[t], -t)) if counts else None
    by_pos = {}
    for pos, token in zip(positions[eligible].tolist(), ids[eligible].tolist()):
        counts_at_pos = by_pos.setdefault(int(pos), {})
        counts_at_pos[int(token)] = counts_at_pos.get(int(token), 0) + 1
    position_token = {
        p: max(c, key=lambda t: (c[t], -t)) for p, c in by_pos.items()}
    return global_token, position_token
