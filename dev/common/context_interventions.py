"""Matched text-context interventions for read-only JEPA/decoder audits.

All transforms operate only on visible non-query content positions.  Query,
hidden, pad, native-mask and special positions stay exactly as constructed by
the caller.  Targets are the original IDs and are never modified here.
"""

from __future__ import annotations

from collections import Counter

import torch


MODES = (
    "clean",
    "masked",
    "train-all-mask",
    "identity-repeat",
    "within-row-permute",
    "unigram-replace",
    "matched-donor",
)


def content_valid(ids, pad_id, mask_id, special_ids=()):
    """Eligible content positions: non-pad, non-native-mask, non-special."""
    valid = ids != int(pad_id)
    valid = valid & (ids != int(mask_id))
    special = {int(pad_id), int(mask_id)}
    special.update(int(x) for x in special_ids)
    if special:
        values = torch.tensor(sorted(special), dtype=ids.dtype, device=ids.device)
        valid = valid & ~torch.isin(ids, values)
    return valid


def build_unigram_pool(rows, *, pad_id, mask_id, special_ids=()):
    """Count content IDs over a fixed eval archive, never model predictions."""
    counts = Counter()
    for ids in rows:
        mask = content_valid(
            ids.unsqueeze(0) if ids.ndim == 1 else ids,
            pad_id, mask_id, special_ids)[0 if ids.ndim == 1 else slice(None)]
        values = ids[mask].detach().cpu().tolist()
        counts.update(int(x) for x in values)
    if not counts:
        raise ValueError("empty unigram content pool")
    ids = sorted(counts)
    counts_t = torch.tensor([counts[x] for x in ids], dtype=torch.float64)
    return {
        "ids": torch.tensor(ids, dtype=torch.long),
        "counts": counts_t,
        "id_to_index": {int(x): i for i, x in enumerate(ids)},
        "n_tokens": int(sum(counts.values())),
        "n_types": len(ids),
    }


def without_current_ids_unigram(pool, original_ids, content_mask):
    """Zero the entire current-caption vocabulary in the sampling support.

    Merely subtracting current-row counts would still allow a common target ID
    to be drawn from another row.  Exclusion makes accidental direct copy of
    any current-caption ID impossible in the unigram arm.
    """
    counts = pool["counts"].clone()
    for value in original_ids[content_mask].detach().cpu().tolist():
        index = pool["id_to_index"].get(int(value))
        if index is not None:
            counts[index] = 0.0
    total = counts.sum()
    if float(total) <= 0:
        raise ValueError("empty unigram pool after excluding current-caption IDs")
    keep = counts > 0
    return {"ids": pool["ids"][keep], "weights": counts[keep] / total}


def image_byte_digest(image):
    """Exact uint8 image identity; not a perceptual near-duplicate hash."""
    import hashlib
    return hashlib.sha256(
        image.detach().cpu().to(torch.uint8).contiguous().numpy().tobytes()
    ).hexdigest()


def _donor_candidates(archive_ids, content, captions, digests, index, needed):
    """Return rows with enough visible slots and nonduplicate source content."""
    caption = " ".join(str(captions[index] if captions else "").lower().split())
    digest = digests[index] if digests is not None else None
    candidates = []
    for j in range(int(archive_ids.shape[0])):
        if j == index or int(content[j].sum()) < needed:
            continue
        if digests is not None and digest is not None and digests[j] == digest:
            continue
        other = " ".join(str(captions[j] if captions else "").lower().split())
        if captions and other == caption:
            continue
        candidates.append(j)
    return candidates


def apply_text_intervention(
    txt_ctx,
    original_ids,
    visible,
    *,
    mask_id,
    mode,
    row_index,
    archive_ids,
    archive_content,
    captions,
    unigram,
    generator,
    digests=None,
):
    """Return transformed context plus an auditable per-row intervention record.

    ``visible`` must identify only currently visible non-query content slots.
    Donor subsequences are drawn from content positions and assigned to the
    exact same visible slots, preserving length and position IDs.
    """
    if mode not in MODES:
        raise ValueError(f"unknown intervention mode={mode}")
    out = txt_ctx.clone()
    positions = torch.nonzero(visible[0], as_tuple=False).flatten()
    original = original_ids[0, positions]
    info = {
        "mode": mode,
        "row": int(row_index),
        "n_visible": int(positions.numel()),
        "donor_row": None,
        "changed_tokens": 0,
        "visible_positions": [int(x) for x in positions.detach().cpu().tolist()],
    }
    if mode in ("masked", "train-all-mask"):
        # ``masked`` removes visible content only.  The caller handles
        # ``train-all-mask`` separately because it also masks non-query special
        # positions that are protected in every other arm.
        out[0, positions] = int(mask_id)
        return out, info
    if positions.numel() == 0 or mode in ("clean", "identity-repeat"):
        return out, info

    if mode == "within-row-permute":
        if positions.numel() > 1:
            perm = torch.randperm(
                positions.numel(), generator=generator, device="cpu"
            ).to(positions.device)
            out[0, positions] = original[perm]
        info["changed_tokens"] = int((out[0, positions] != original).sum())
        return out, info

    if mode == "unigram-replace":
        pool_ids = unigram["ids"].to(device=positions.device)
        weights = unigram["weights"].to(device=positions.device)
        # Draw until every visible slot differs from its original ID.  A
        # fallback explicitly excludes the current ID; no silent identity fill.
        replacement = torch.multinomial(
            weights.cpu(), positions.numel(), replacement=True,
            generator=generator).to(positions.device)
        values = pool_ids[replacement]
        same = values == original
        for k in torch.nonzero(same, as_tuple=False).flatten().tolist():
            choices = pool_ids != original[k]
            eligible_ids = pool_ids[choices]
            eligible_weights = weights[choices]
            pick = torch.multinomial(
                eligible_weights.cpu() / eligible_weights.sum().cpu(), 1,
                generator=generator).to(positions.device)
            values[k] = eligible_ids[pick]
        out[0, positions] = values
        info["changed_tokens"] = int((values != original).sum())
        if info["changed_tokens"] != positions.numel():
            raise RuntimeError("unigram replacement left an unchanged visible token")
        return out, info

    candidates = _donor_candidates(
        archive_ids, archive_content, captions, digests,
        int(row_index), positions.numel())
    if not candidates:
        raise ValueError(
            f"no eligible donor for row {row_index}: need >= {positions.numel()} "
            "content tokens and a different caption")
    # Match full caption content length as closely as possible, then randomize
    # only among equally close donors.  This is not a causal length adjustment,
    # but avoids systematically pairing short queries with long donors.
    current_length = int(archive_content[row_index].sum())
    distances = {j: abs(int(archive_content[j].sum()) - current_length)
                 for j in candidates}
    best_distance = min(distances.values())
    candidates = [j for j in candidates if distances[j] == best_distance]
    pick = int(torch.randint(
        len(candidates), (1,), generator=generator, device=torch.device("cpu")))
    donor_row = candidates[pick]
    donor_positions = torch.nonzero(
        archive_content[donor_row], as_tuple=False).flatten()
    needed = positions.numel()
    if donor_positions.numel() < needed:
        raise RuntimeError("donor candidate contracted after selection")
    # Random contiguous span when possible; this preserves local donor phrase
    # structure instead of shuffling donor tokens across the whole caption.
    max_start = int(donor_positions.numel() - needed)
    start = int(torch.randint(
        max_start + 1, (1,), generator=generator, device=torch.device("cpu")))
    chosen = donor_positions[start:start + needed].cpu()
    values = archive_ids[donor_row, chosen].to(device=positions.device)
    out[0, positions] = values
    info.update({
        "donor_row": int(donor_row),
        "donor_start": start,
        "donor_n_content": int(donor_positions.numel()),
        "donor_candidates": len(candidates),
        "changed_tokens": int((values != original).sum()),
    })
    return out, info
