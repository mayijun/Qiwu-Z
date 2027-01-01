"""Batched + deduplicated JEPA endpoint evaluator (read-only).

Tooling for the four frozen endpoint protocols:

* gen-endpoints/v2            (gen_endpoints_v2.py)
* e041-grounded-endpoint/v1   (grounded_endpoint_e041.py)
* t2i-source-usage/v1         (t2i_source_probe.py)
* p015-image-comp-endpoint/v1 (image_comp_endpoint.py)

Preserves each protocol's output schema/keys/bootstrap seeds while:

* loading the model once and sharing rendered chat ids / images;
* caching clean image tokens, all-mask image query tokens and image MSE rows;
* deduplicating identical text_online queries across gen/grounded endpoints
  (q_own at ratio 0.5, q_np, semantic_mask base/cm when semantic_pool absent);
* running model forwards in batches (``--batch-size``; ``1`` reproduces the
  original per-sample loop semantics).

Read-only: no training, no optimizer, no default/config changes.
"""
from __future__ import annotations

import hashlib
import json
import math
import random
import sys
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

import torch
import torch.nn.functional as F

from dev.common.ckpt import build_model, load_blob, step_of
from dev.common.reconstruction_eval import make_cli_image_loader
from model.image_recon import normalize_image_target, patch_mask_to_pixel_mask
from training.losses import text_reconstruction_loss

SPEC = {
    "im_start_token": "<start_of_turn>",
    "im_end_token": "<end_of_turn>",
    "image_token": "<image>",
    "role_suffix": "\n",
    "turn_suffix": "\n",
    "align_roles": ["assistant"],
    "include_input_image": True,
    "user_prompt": "Describe this image.",
}

GEN_PROTOCOL = (
    "text v2: chat template caption, content=alignment_mask; prefix=first floor(n_c/2) content tokens visible; "
    "suffix masked; own/donor(cyclic)/no_prefix; semantic_mask=None baseline and content_mask primary; "
    "CE+top1 on suffix; prior_all=all content masked, all content CE; prefix_usage_gain=no_prefix-own; "
    "prefix_specificity=donor-own. training_style: concat 5 captions, content_mask. image: all-mask query MSE."
)
GEN_BOUNDARY = (
    "deterministic decoder endpoint baselines only; not free-running generation quality, "
    "semantic correctness, retrieval or MI proof"
)
GROUNDED_PROTOCOL = (
    "E041 grounded endpoint: text_online(q_S)->txt_from_img(z, clean image tokens)->text_decoder CE on suffix; "
    "q_own suffix masked, prefix visible; q_np all content masked with CE also on suffix positions; "
    "own/donor(cyclic)/zero(zeros_like source)/text-only; "
    "semantic_mask=content (cm primary) or None (base); ratios floor(n_c*ratio); "
    "prefix_gain_grounded=ce_np_own-ce_own"
)
T2I_PROTOCOL = (
    "all-mask image query; text source chat-rendered with E008 template; "
    "donor = next sampled different-image record (cyclic)"
)
T2I_BOUNDARY = (
    "deterministic image decoder source sensitivity only; not generation quality, "
    "semantics, retrieval or MI proof"
)
IMAGECOMP_PROTOCOL = (
    "P015 I2I masked-region completion: deterministic right-half block mask (ratio 0.5); "
    "image_online(mask) -> image_decoder -> masked-region pixel MSE (pixel_mean); "
    "conditions own/zero-visible/shuffle-visible/all-mask/mean-image; "
    "comparisons *_minus_own (positive = own better); paired bootstrap."
)
IMAGECOMP_BOUNDARY = (
    "deterministic image decoder masked-region pixel fidelity only; not generation quality or semantics; "
    "detail957 is not strictly held-out; single ckpt single seed; descriptive baseline for E042."
)


# ---------------------------------------------------------------------------
# pure helpers (no model state)
# ---------------------------------------------------------------------------

def stride_indices(n_total: int, samples: int) -> list[int]:
    if samples and n_total > samples:
        stride = n_total / float(samples)
        return [int(i * stride) for i in range(samples)]
    return list(range(n_total))


def right_half_mask(height: int, width: int, patch: int, ratio: float):
    hp, wp = height // patch, width // patch
    n = hp * wp
    cols = int(wp * float(ratio))
    mask = torch.zeros(hp, wp, dtype=torch.bool)
    mask[:, wp - cols:] = True
    if cols <= 0 or cols >= wp:
        raise ValueError(f"invalid block mask ratio={ratio} for wp={wp}")
    return mask.reshape(1, n), {"hp": hp, "wp": wp, "cols_masked": cols, "ratio": float(ratio)}


def paired_bootstrap_fb(rows, key_a, key_b, reps=2000, seed=42):
    """gen/t2i variant: frac_b_better = fraction(b - a < 0)."""
    vals = [r[key_b] - r[key_a] for r in rows]
    n = len(vals)
    mean = sum(vals) / n
    rng = torch.Generator().manual_seed(int(seed))
    idx = torch.randint(0, n, (int(reps), n), generator=rng)
    v = torch.tensor(vals, dtype=torch.float64)
    boot = v[idx].mean(dim=1)
    lo = torch.quantile(boot, 0.025).item()
    hi = torch.quantile(boot, 0.975).item()
    return {"n": n, "mean": mean, "ci95": [lo, hi], "frac_b_better": sum(1 for x in vals if x < 0) / n}


def paired_bootstrap_pos(rows, key_a, key_b, reps=2000, seed=42):
    """grounded/image_comp variant with empty guard and frac_positive/negative."""
    vals = [r[key_b] - r[key_a] for r in rows]
    n = len(vals)
    if n == 0:
        return {"n": 0, "mean": None, "ci95": [None, None], "frac_positive": None}
    mean = sum(vals) / n
    rng = torch.Generator().manual_seed(int(seed))
    idx = torch.randint(0, n, (int(reps), n), generator=rng)
    v = torch.tensor(vals, dtype=torch.float64)
    boot = v[idx].mean(dim=1)
    lo = torch.quantile(boot, 0.025).item()
    hi = torch.quantile(boot, 0.975).item()
    return {
        "n": n,
        "mean": mean,
        "ci95": [lo, hi],
        "frac_positive": sum(1 for x in vals if x > 0) / n,
        "frac_negative": sum(1 for x in vals if x < 0) / n,
    }


def _image_mse_rows_from_norm(cfg, pred: torch.Tensor, target_norm: torch.Tensor) -> torch.Tensor:
    reduction = getattr(cfg, "image_recon_reduction", "pixel_mean")
    if pred.ndim != 4 or pred.shape != target_norm.shape:
        raise ValueError("image_reconstruction_mse 需要匹配的 [B,C,H,W]")
    if reduction == "pixel_mean":
        return (pred - target_norm).square().mean(dim=(1, 2, 3))
    if reduction != "patch_sum_mean":
        raise ValueError(f"unsupported image_recon_reduction={reduction!r}")
    _, _, height, width = pred.shape
    patch = int(cfg.vision_patch)
    if height % patch or width % patch:
        raise ValueError(
            f"image size {(height, width)} is not divisible by vision_patch={patch}")
    hp, wp = height // patch, width // patch
    return (pred - target_norm).square().sum(dim=(1, 2, 3)) / max(hp * wp, 1)


def image_reconstruction_mse_rows(cfg, pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    """Per-row replica of ``image_reconstruction_mse`` for both reductions."""
    target_norm = normalize_image_target(cfg, target)
    return _image_mse_rows_from_norm(cfg, pred, target_norm)


def _masked_mse_from_norm(cfg, pred: torch.Tensor, target_norm: torch.Tensor,
                          pm: torch.Tensor, patch_mask: torch.Tensor) -> torch.Tensor:
    if pred.shape != target_norm.shape or pred.ndim != 4:
        raise ValueError("masked_image_reconstruction_mse 需要匹配的 [B,C,H,W]")
    batch, channels, _, _ = pred.shape
    if patch_mask.size(0) == 1 and batch > 1:
        patch_mask = patch_mask.expand(batch, -1)
    if pm.size(0) == 1 and batch > 1:
        pm = pm.expand(batch, -1, -1, -1)
    err = (pred - target_norm).square() * pm
    reduction = getattr(cfg, "image_recon_reduction", "pixel_mean")
    if reduction == "pixel_mean":
        denom = pm.sum(dim=(1, 2, 3)) * float(channels)
        return err.sum(dim=(1, 2, 3)) / denom.clamp_min(1.0)
    if reduction == "patch_sum_mean":
        denom = patch_mask.to(device=pred.device, dtype=pred.dtype).sum(dim=1)
        return err.sum(dim=(1, 2, 3)) / denom.clamp_min(1.0)
    raise ValueError(f"unsupported image_recon_reduction={reduction!r}")


def masked_image_reconstruction_mse_rows(cfg, pred: torch.Tensor, target: torch.Tensor,
                                         patch_mask: torch.Tensor) -> torch.Tensor:
    """Per-row replica of ``masked_image_reconstruction_mse`` for both reductions."""
    target_norm = normalize_image_target(cfg, target)
    if pred.shape != target_norm.shape or pred.ndim != 4:
        raise ValueError("masked_image_reconstruction_mse 需要匹配的 [B,C,H,W]")
    _, _, height, width = pred.shape
    patch = int(cfg.vision_patch)
    if patch_mask.ndim != 2:
        raise ValueError("patch_mask 必须是 [B, N]")
    if patch_mask.size(0) == 1 and pred.size(0) > 1:
        patch_mask = patch_mask.expand(pred.size(0), -1)
    pm = patch_mask_to_pixel_mask(patch_mask, patch, height, width).to(
        device=pred.device, dtype=pred.dtype)
    return _masked_mse_from_norm(cfg, pred, target_norm, pm, patch_mask)


def _render_with_tokenizer(tok, text, text_len, pad_id):
    from data_prepare.hf_datasets import render_chat_template, caption_chat_messages

    r = render_chat_template(
        tok, caption_chat_messages(str(text), SPEC), text_len, pad_id, chat_template=SPEC)
    ids = list(r["ids"])
    align = list(r["alignment_mask"])
    content = [i for i, (a, t) in enumerate(zip(align, ids)) if a and t != pad_id]
    return ids, content


class RenderCache:
    """Memoized chat-template rendering (same ids/content as each script's _render)."""

    def __init__(self, tok, text_len, pad_id, render_fn=None):
        self.tok = tok
        self.text_len = int(text_len)
        self.pad_id = int(pad_id)
        self.render_fn = render_fn or _render_with_tokenizer
        self._cache: dict[str, tuple[list[int], list[int]]] = {}

    def get(self, text):
        key = str(text)
        if key not in self._cache:
            ids, content = self.render_fn(self.tok, key, self.text_len, self.pad_id)
            self._cache[key] = (list(ids), list(content))
        ids, content = self._cache[key]
        return list(ids), list(content)


def _iter_chunks(seq, size):
    size = max(1, int(size))
    for start in range(0, len(seq), size):
        yield start, seq[start:start + size]


# ---------------------------------------------------------------------------
# shared image/token cache
# ---------------------------------------------------------------------------

class SharedEvalCache:
    """Images + clean/all-mask image tokens + per-row image MSE cache."""

    def __init__(self, *, keys, images, clean_tokens, clean_valid, q_all, valid_all,
                 mse_self, mse_prior, masked_mse_all, device):
        self.keys = list(keys)
        self.pos = {k: i for i, k in enumerate(self.keys)}
        self.images = images                  # [M,C,H,W] model dtype/device
        self.clean_tokens = clean_tokens      # [M,N,d] or None
        self.clean_valid = clean_valid        # [M,N] bool or None
        self.q_all = q_all                    # [M,N,d] or None
        self.valid_all = valid_all            # [M,N] bool or None
        self.mse_self = mse_self              # list[float] or None
        self.mse_prior = mse_prior            # list[float] or None
        self.masked_mse_all = masked_mse_all  # list[float] or None
        self.device = device

    @classmethod
    def build(cls, model, cfg, entries, device, dtype, batch_size, *,
              need_clean, need_qall, need_mse, image_comp_ratio=None):
        if need_mse:
            need_clean = True
            need_qall = True
        keys = []
        imgs = []
        for key, img in entries:
            if not torch.is_tensor(img):
                raise TypeError(f"image for key {key!r} is not a tensor")
            t = img.to(device=device, dtype=dtype)
            if t.ndim == 3:
                t = t.unsqueeze(0)
            if t.ndim != 4 or t.size(0) != 1:
                raise ValueError(f"image for key {key!r} must be [C,H,W] or [1,C,H,W]")
            keys.append(key)
            imgs.append(t)
        if not imgs:
            raise ValueError("empty image entries")
        images = torch.cat(imgs, dim=0)
        n_patches = int(cfg.n_patches)
        all_mask_1 = torch.ones(1, n_patches, dtype=torch.bool, device=device)
        comp_mask_1 = comp_pm_1 = None
        if image_comp_ratio is not None:
            height, width = int(images.shape[-2]), int(images.shape[-1])
            patch = int(cfg.vision_patch)
            comp_mask_1, _ = right_half_mask(height, width, patch, float(image_comp_ratio))
            comp_mask_1 = comp_mask_1.to(device)
            comp_pm_1 = patch_mask_to_pixel_mask(comp_mask_1, patch, height, width).to(
                device=device, dtype=dtype)

        clean_parts, clean_valid_parts = [], []
        qall_parts, valid_all_parts = [], []
        mse_self, mse_prior, masked_mse_all = [], [], []
        batch_size = max(1, int(batch_size))
        for s, img_b in _iter_chunks(list(range(images.size(0))), batch_size):
            img_chunk = images[s:s + len(img_b)]
            z_clean = v_clean = None
            z_qall = v_qall = None
            if need_clean:
                z_clean, v_clean = model.image_online(img_chunk)
                clean_parts.append(z_clean)
                clean_valid_parts.append(v_clean)
            if need_qall:
                b = img_chunk.size(0)
                mask = all_mask_1.expand(b, -1)
                z_qall, v_qall = model.image_online(img_chunk, mask=mask)
                qall_parts.append(z_qall)
                valid_all_parts.append(v_qall)
            if need_mse:
                target_norm = normalize_image_target(cfg, img_chunk)
                pred_self = model.image_decoder(z_clean, valid=v_clean)
                pred_prior = model.image_decoder(z_qall, valid=v_clean)
                mse_self.extend(
                    _image_mse_rows_from_norm(cfg, pred_self, target_norm).detach().cpu().tolist())
                mse_prior.extend(
                    _image_mse_rows_from_norm(cfg, pred_prior, target_norm).detach().cpu().tolist())
                if comp_mask_1 is not None:
                    b = img_chunk.size(0)
                    mask_b = comp_mask_1.expand(b, -1)
                    pm_b = comp_pm_1.expand(b, -1, -1, -1)
                    vals = _masked_mse_from_norm(cfg, pred_prior, target_norm, pm_b, mask_b)
                    masked_mse_all.extend(vals.detach().cpu().tolist())

        return cls(
            keys=keys,
            images=images,
            clean_tokens=torch.cat(clean_parts, dim=0) if clean_parts else None,
            clean_valid=torch.cat(clean_valid_parts, dim=0) if clean_valid_parts else None,
            q_all=torch.cat(qall_parts, dim=0) if qall_parts else None,
            valid_all=torch.cat(valid_all_parts, dim=0) if valid_all_parts else None,
            mse_self=mse_self if need_mse else None,
            mse_prior=mse_prior if need_mse else None,
            masked_mse_all=masked_mse_all if image_comp_ratio is not None else None,
            device=device,
        )

    def positions(self, keys):
        return torch.tensor([self.pos[k] for k in keys], dtype=torch.long, device=self.device)

    def gather_images(self, keys):
        return self.images.index_select(0, self.positions(keys))

    def gather_clean(self, keys):
        p = self.positions(keys)
        return self.clean_tokens.index_select(0, p), self.clean_valid.index_select(0, p)

    def gather_qall(self, keys):
        p = self.positions(keys)
        return self.q_all.index_select(0, p), self.valid_all.index_select(0, p)


# ---------------------------------------------------------------------------
# text query dedup pool + CE helpers
# ---------------------------------------------------------------------------

class _TextQueryPool:
    """Collect unique text_online queries in a chunk, then execute batched."""

    def __init__(self, model, pad_id, device, task_batch_size, canonical_no_sem):
        self.model = model
        self.pad_id = int(pad_id)
        self.device = device
        self.task_batch_size = max(1, int(task_batch_size))
        self.canonical_no_sem = bool(canonical_no_sem)
        self.tasks: list[dict] = []
        self.by_key: dict[tuple, dict] = {}
        self.results: dict[tuple, tuple[torch.Tensor, torch.Tensor]] = {}

    def _sem_key(self, sem_mode: str) -> str:
        if self.canonical_no_sem:
            return "none"
        return "cm" if sem_mode == "cm" else "base"

    def request(self, local_idx: int, sem_mode: str, q_ids, content_positions):
        sem_key = self._sem_key(sem_mode)
        key = (int(local_idx), sem_key, tuple(int(x) for x in q_ids))
        task = self.by_key.get(key)
        if task is None:
            task = {
                "key": key,
                "local_idx": int(local_idx),
                "sem_key": sem_key,
                "q_ids": [int(x) for x in q_ids],
                "content_positions": [int(x) for x in content_positions],
            }
            self.by_key[key] = task
            self.tasks.append(task)
        return key

    def run(self):
        groups: dict[str, list[dict]] = {}
        for task in self.tasks:
            groups.setdefault(task["sem_key"], []).append(task)
        for sem_key, tasks in groups.items():
            for start, chunk in _iter_chunks(tasks, self.task_batch_size):
                length = len(chunk[0]["q_ids"])
                for t in chunk:
                    if len(t["q_ids"]) != length:
                        raise ValueError("text_online query lengths differ inside a batch")
                ids_t = torch.tensor([t["q_ids"] for t in chunk], dtype=torch.long,
                                     device=self.device)
                sm = None
                if sem_key == "cm":
                    sm = torch.zeros((len(chunk), length), dtype=torch.bool,
                                     device=self.device)
                    for row, t in enumerate(chunk):
                        if t["content_positions"]:
                            sm[row, t["content_positions"]] = True
                z, valid = self.model.text_online(ids_t, pad_id=self.pad_id, semantic_mask=sm)
                for row, t in enumerate(chunk):
                    self.results[t["key"]] = (z[row:row + 1], valid[row:row + 1])
        return self.results

    def get(self, key):
        return self.results[key]


def _split_ce(logits, ce_valid, target_ids):
    counts = [int(x) for x in ce_valid.sum(dim=1).tolist()]
    if logits.numel() == 0 or not target_ids[ce_valid].numel():
        return counts, [(None, None)] * len(counts)
    targets = target_ids[ce_valid]
    per = F.cross_entropy(logits, targets, reduction="none")
    top = (logits.argmax(dim=-1) == targets).float()
    out = []
    off = 0
    for n in counts:
        out.append((per[off:off + n], top[off:off + n]))
        off += n
    return counts, out


def _score_gen_batch(model, pad_id, z_batch, target_ids, valid_batch,
                     loss_valid_batch, suffix_starts):
    loss, logits, ce_valid = text_reconstruction_loss(
        model.text_decoder, z_batch, target_ids, pad_id, source_is_text=True,
        valid=valid_batch, loss_valid=loss_valid_batch)
    counts, segs = _split_ce(logits, ce_valid, target_ids)
    out = []
    for i, (n, (per, top)) in enumerate(zip(counts, segs)):
        if n == 0 or per is None:
            out.append({"ce_all": float("nan"), "top1_all": float("nan"),
                        "ce_suffix": float("nan"), "top1_suffix": float("nan"),
                        "n_content": 0})
            continue
        ce_all = float(per.mean().item())
        top_all = float(top.mean().item())
        s = int(suffix_starts[i])
        suf = per[s:]
        top_suf = top[s:]
        if suf.numel() == 0:
            out.append({"ce_all": ce_all, "top1_all": top_all,
                        "ce_suffix": float("nan"), "top1_suffix": float("nan"),
                        "n_content": n})
        else:
            out.append({"ce_all": ce_all, "top1_all": top_all,
                        "ce_suffix": float(suf.mean().item()),
                        "top1_suffix": float(top_suf.mean().item()),
                        "n_content": n})
    return out


def _score_grounded_batch(model, pad_id, source_batch, target_ids, valid_batch,
                          loss_valid_batch, *, source_is_text: bool):
    loss, logits, ce_valid = text_reconstruction_loss(
        model.text_decoder, source_batch, target_ids, pad_id,
        source_is_text=source_is_text, valid=valid_batch, loss_valid=loss_valid_batch)
    counts, segs = _split_ce(logits, ce_valid, target_ids)
    out = []
    for n, (per, top) in zip(counts, segs):
        if n == 0 or per is None:
            out.append({"ce": float("nan"), "top1": float("nan"), "n": 0})
            continue
        out.append({"ce": float(per.mean().item()),
                    "top1": float(top.mean().item()), "n": n})
    return out


# ---------------------------------------------------------------------------
# context
# ---------------------------------------------------------------------------

class EvalContext:
    def __init__(self, *, cfg, tok, model, blob, ckpt_path, device, batch_size,
                 seed, bootstrap, render_cache, image_loader):
        self.cfg = cfg
        self.tok = tok
        self.model = model
        self.blob = blob
        self.ckpt_path = str(ckpt_path)
        self.device = device
        self.batch_size = max(1, int(batch_size))
        self.seed = int(seed)
        self.bootstrap = int(bootstrap)
        self.pad_id = int(tok.pad_id)
        self.mask_id = int(getattr(tok, "mask_id", 4))
        self.text_len = int(cfg.text_len)
        self.dtype = next(model.image_online.parameters()).dtype
        self.image_loader = image_loader
        self.render_cache = render_cache
        self._ckpt_sha = None
        self.no_semantic_pool = getattr(getattr(model, "text_online", None),
                                        "semantic_pool", None) is None

    def ckpt_sha256(self):
        if self._ckpt_sha is None:
            self._ckpt_sha = hashlib.sha256(Path(self.ckpt_path).read_bytes()).hexdigest()
        return self._ckpt_sha


def _build_cache(ctx, items, *, need_clean, need_qall, need_mse, image_comp_ratio=None):
    entries = []
    for it in items:
        img = ctx.image_loader(it["rec"])
        entries.append((it["cache_key"], img))
    return SharedEvalCache.build(
        ctx.model, ctx.cfg, entries, ctx.device, ctx.dtype, ctx.batch_size,
        need_clean=need_clean, need_qall=need_qall, need_mse=need_mse,
        image_comp_ratio=image_comp_ratio)


# ---------------------------------------------------------------------------
# grounded group evaluation + output builder
# ---------------------------------------------------------------------------

def _eval_grounded_group(ctx, cache, pool, entries):
    model = ctx.model
    device = ctx.device
    b = len(entries)
    if b == 0:
        return []
    length = len(entries[0]["ids"])
    target_ids = torch.tensor([e["ids"] for e in entries], dtype=torch.long, device=device)
    suffix_mask = torch.zeros((b, length), dtype=torch.bool, device=device)
    for i, e in enumerate(entries):
        if e["suffix_positions"]:
            suffix_mask[i, e["suffix_positions"]] = True

    z_own_rows, valid_rows, z_np_rows = [], [], []
    for e in entries:
        zo, vo = pool.get(e["own_key"])
        zn, _ = pool.get(e["np_key"])
        z_own_rows.append(zo)
        valid_rows.append(vo)
        z_np_rows.append(zn)
    z_own = torch.cat(z_own_rows, dim=0)
    z_np = torch.cat(z_np_rows, dim=0)
    valid_t = torch.cat(valid_rows, dim=0)

    own_keys = [e["cache_key"] for e in entries]
    donor_keys = [e["donor_key"] for e in entries]
    img_own, vi_own = cache.gather_clean(own_keys)
    img_don, vi_don = cache.gather_clean(donor_keys)
    img_zero = torch.zeros_like(img_own)

    # Stack same-z source branches into one reader call.
    z_own3 = torch.cat([z_own, z_own, z_own], dim=0)
    img3 = torch.cat([img_own, img_don, img_zero], dim=0)
    vi3 = torch.cat([vi_own, vi_don, vi_own], dim=0)
    valid3 = torch.cat([valid_t, valid_t, valid_t], dim=0)
    read3 = model.txt_from_img(z_own3, img3, q_valid=valid3, source_valid=vi3)
    read_own, read_don, read_zero = read3[:b], read3[b:2 * b], read3[2 * b:]

    z_np2 = torch.cat([z_np, z_np], dim=0)
    img2 = torch.cat([img_own, img_don], dim=0)
    vi2 = torch.cat([vi_own, vi_don], dim=0)
    valid2 = torch.cat([valid_t, valid_t], dim=0)
    read2 = model.txt_from_img(z_np2, img2, q_valid=valid2, source_valid=vi2)
    read_np_own, read_np_don = read2[:b], read2[b:]

    # text-only valid=valid_t takes the same decoder path as read branches, so
    # all six CE branches share one batched decoder call.
    all_sources = torch.cat(
        [read_own, read_don, read_zero, read_np_own, read_np_don, z_own], dim=0)
    target6 = torch.cat([target_ids] * 6, dim=0)
    valid6 = torch.cat([valid_t] * 6, dim=0)
    suffix6 = torch.cat([suffix_mask] * 6, dim=0)
    scores6 = _score_grounded_batch(
        model, ctx.pad_id, all_sources, target6, valid6, suffix6, source_is_text=False)
    own_scores = scores6[0:b]
    don_scores = scores6[b:2 * b]
    zero_scores = scores6[2 * b:3 * b]
    np_own_scores = scores6[3 * b:4 * b]
    np_don_scores = scores6[4 * b:5 * b]
    text_scores = scores6[5 * b:6 * b]

    d = int(read_own.size(-1))
    rows = []
    for i, e in enumerate(entries):
        sp = torch.tensor(e["suffix_positions"], dtype=torch.long, device=device)
        diff = read_own[i, sp] - read_don[i, sp]
        reader_delta = float(diff.norm(dim=-1).mean().item() / math.sqrt(d))
        reader_cos = float(F.cosine_similarity(
            read_own[i, sp], read_don[i, sp], dim=-1).mean().item())
        np_diff = read_np_own[i, sp] - read_np_don[i, sp]
        np_reader_delta = float(np_diff.norm(dim=-1).mean().item() / math.sqrt(d))
        np_reader_cos = float(F.cosine_similarity(
            read_np_own[i, sp], read_np_don[i, sp], dim=-1).mean().item())

        own, don, zero, text = own_scores[i], don_scores[i], zero_scores[i], text_scores[i]
        np_own, np_don = np_own_scores[i], np_don_scores[i]
        rows.append({
            "_ratio": e["ratio"], "_mode": e["mode"],
            "k": e["k"], "record_index": e["record_index"], "id": e["id"],
            "subtype": e["subtype"], "variant_id": e["variant_id"],
            "n_content": e["n_content"], "n_prefix": e["ksplit"],
            "n_suffix": e["n_content"] - e["ksplit"],
            "ce_own": own["ce"], "top1_own": own["top1"],
            "ce_donor": don["ce"], "top1_donor": don["top1"],
            "ce_zero": zero["ce"], "top1_zero": zero["top1"],
            "ce_text": text["ce"], "top1_text": text["top1"],
            "ce_np_own": np_own["ce"], "top1_np_own": np_own["top1"],
            "ce_np_donor": np_don["ce"], "top1_np_donor": np_don["top1"],
            "donor_minus_own": don["ce"] - own["ce"],
            "zero_minus_own": zero["ce"] - own["ce"],
            "text_minus_own": text["ce"] - own["ce"],
            "prefix_gain_grounded": np_own["ce"] - own["ce"],
            "np_donor_minus_np_own": np_don["ce"] - np_own["ce"],
            "reader_delta_suffix": reader_delta,
            "reader_cos_suffix": reader_cos,
            "np_reader_delta": np_reader_delta,
            "np_reader_cos": np_reader_cos,
        })
    return rows


def _eval_grounded_group_safe(ctx, cache, pool, entries, errors_by_key):
    try:
        return _eval_grounded_group(ctx, cache, pool, entries), 0
    except Exception as exc:  # keep per-record errors visible (script semantics)
        if len(entries) == 1:
            e = entries[0]
            state = errors_by_key[(e["ratio"], e["mode"])]
            if state["count"] < 5:
                print(f"[grounded] error k={e['k']}: {exc}", file=sys.stderr)
            state["count"] += 1
            return [], 1
        mid = len(entries) // 2
        rows1, err1 = _eval_grounded_group_safe(ctx, cache, pool, entries[:mid], errors_by_key)
        rows2, err2 = _eval_grounded_group_safe(ctx, cache, pool, entries[mid:], errors_by_key)
        return rows1 + rows2, err1 + err2


def _eval_grounded_entries(ctx, cache, pool, entries, errors_by_key):
    """Evaluate cross-ratio/mode entries in bounded sub-batches (branch stacking)."""
    rows = []
    for start, sub in _iter_chunks(entries, ctx.batch_size):
        sub_rows, _ = _eval_grounded_group_safe(
            ctx, cache, pool, sub, errors_by_key)
        rows.extend(sub_rows)
    return rows


def _register_grounded_entries(pool, chunk, items_main, ratios, modes, mask_id):
    entries = []
    for li, item in enumerate(chunk):
        ids, content = item["rendered"]
        n_c = len(content)
        if n_c < 2:
            continue
        rec = item["rec"]
        for ratio in ratios:
            ksplit = int(math.floor(n_c * ratio))
            if ksplit <= 0 or ksplit >= n_c:
                continue
            suffix = content[ksplit:]
            q_own = list(ids)
            for p in suffix:
                q_own[p] = mask_id
            q_np = list(ids)
            for p in content:
                q_np[p] = mask_id
            for mode in modes:
                if mode not in ("cm", "base"):
                    raise ValueError(f"unknown mode {mode}")
                sem_mode = "cm" if mode == "cm" else "base"
                own_key = pool.request(li, sem_mode, q_own, content)
                np_key = pool.request(li, sem_mode, q_np, content)
                entries.append({
                    "ratio": ratio, "mode": mode,
                    "k": item["k_abs"], "record_index": item["record_index"],
                    "id": item["id"], "subtype": item["subtype"],
                    "variant_id": item["variant_id"],
                    "cache_key": item["cache_key"], "donor_key": item["donor_key"],
                    "n_content": n_c, "ksplit": ksplit, "suffix_positions": suffix,
                    "ids": ids, "own_key": own_key, "np_key": np_key,
                })
    return entries


def _grounded_summary_and_comparisons(ctx, rows, errors):
    n = len(rows)

    def mean_of(key):
        vals = [r[key] for r in rows
                if isinstance(r.get(key), (int, float)) and math.isfinite(r[key])]
        return (sum(vals) / len(vals)) if vals else None

    summary = {
        "n_scored": n,
        "n_errors": errors,
        "n_content_mean": mean_of("n_content"),
        "n_prefix_mean": mean_of("n_prefix"),
        "n_suffix_mean": mean_of("n_suffix"),
        "ce_own": mean_of("ce_own"), "ce_donor": mean_of("ce_donor"),
        "ce_zero": mean_of("ce_zero"), "ce_text": mean_of("ce_text"),
        "ce_np_own": mean_of("ce_np_own"), "ce_np_donor": mean_of("ce_np_donor"),
        "top1_own": mean_of("top1_own"), "top1_donor": mean_of("top1_donor"),
        "top1_zero": mean_of("top1_zero"), "top1_text": mean_of("top1_text"),
        "top1_np_own": mean_of("top1_np_own"), "top1_np_donor": mean_of("top1_np_donor"),
        "reader_delta_suffix": mean_of("reader_delta_suffix"),
        "reader_cos_suffix": mean_of("reader_cos_suffix"),
        "np_reader_delta": mean_of("np_reader_delta"),
        "np_reader_cos": mean_of("np_reader_cos"),
    }
    comparisons = {
        "donor_minus_own": paired_bootstrap_pos(
            rows, "ce_own", "ce_donor", reps=ctx.bootstrap, seed=ctx.seed + 1),
        "zero_minus_own": paired_bootstrap_pos(
            rows, "ce_own", "ce_zero", reps=ctx.bootstrap, seed=ctx.seed + 2),
        "text_minus_own": paired_bootstrap_pos(
            rows, "ce_own", "ce_text", reps=ctx.bootstrap, seed=ctx.seed + 3),
        "prefix_gain_grounded": paired_bootstrap_pos(
            rows, "ce_own", "ce_np_own", reps=ctx.bootstrap, seed=ctx.seed + 4),
        "np_donor_minus_np_own": paired_bootstrap_pos(
            rows, "ce_np_own", "ce_np_donor", reps=ctx.bootstrap, seed=ctx.seed + 5),
    }
    return {"summary": summary, "comparisons": comparisons, "records_out": rows}


def _build_grounded_output(ctx, *, results_by_key, errors_by_key, ratios, modes,
                           source, records_path, n_total, n_selected):
    results = {}
    for ratio in ratios:
        rs = str(ratio)
        results[rs] = {}
        for mode in modes:
            rows = results_by_key[(ratio, mode)]
            errors = errors_by_key[(ratio, mode)]["count"]
            entry = _grounded_summary_and_comparisons(ctx, rows, errors)
            results[rs][mode] = entry
            s = entry["summary"]
            comp = entry["comparisons"]
            print(f"[grounded] ratio={rs} mode={mode} n={s['n_scored']} errors={errors} "
                  f"ce_own={s['ce_own']:.4f} ce_donor={s['ce_donor']:.4f} "
                  f"donor_minus_own={comp['donor_minus_own']['mean']:.4f} "
                  f"np_donor_minus_np_own={comp['np_donor_minus_np_own']['mean']:.4f}",
                  flush=True)
    return {
        "schema": "e041-grounded-endpoint/v1",
        "ckpt": ctx.ckpt_path,
        "ckpt_sha256": ctx.ckpt_sha256(),
        "step": step_of(ctx.blob),
        "source": source,
        "records_path": records_path,
        "n_total_records": n_total,
        "n_selected": n_selected,
        "ratios": ratios,
        "modes": modes,
        "seed": ctx.seed,
        "protocol": GROUNDED_PROTOCOL,
        "results": results,
    }


# ---------------------------------------------------------------------------
# gen text (shared pool with grounded detail)
# ---------------------------------------------------------------------------

def _run_gen_grounded_detail(ctx, items_main, cache, flags, args, render_cache):
    model = ctx.model
    device = ctx.device
    pad_id = ctx.pad_id
    mask_id = ctx.mask_id
    ratios = [float(x) for x in str(args.ratios).split(",") if x.strip()]
    modes = [x.strip() for x in str(args.modes).split(",") if x.strip()]
    for mode in modes:
        if mode not in ("cm", "base"):
            raise ValueError(f"unknown mode {mode}")
    gen_req = flags["gen_text"]
    grounded_req = flags["grounded"]
    n_main = len(items_main)
    gen_rows: list[dict] = []
    alias_cm_base = bool(ctx.no_semantic_pool and "cm" in modes and "base" in modes)
    modes_eff = ["cm"] if alias_cm_base else modes
    score_modes = ("cm",) if ctx.no_semantic_pool else ("base", "cm")
    grounded_rows = {(r, m): [] for r in ratios for m in modes}
    errors_by_key = {(r, m): {"count": 0} for r in ratios for m in modes}

    def process_chunk(chunk):
        pool = _TextQueryPool(model, pad_id, device, ctx.batch_size,
                              canonical_no_sem=ctx.no_semantic_pool)
        gen_entries = []
        if gen_req:
            for li, item in enumerate(chunk):
                ids, content = item["rendered"]
                n_c = len(content)
                if n_c < 2:
                    continue
                ksplit = n_c // 2
                suffix = content[ksplit:]
                prefix = content[:ksplit]
                q_own = list(ids)
                for p in suffix:
                    q_own[p] = mask_id
                q_don = list(ids)
                for p in suffix:
                    q_don[p] = mask_id
                donor_ids, donor_content = items_main[
                    (item["k_abs"] + 1) % n_main]["rendered"]
                don_tokens = [donor_ids[p] for p in donor_content]
                for j, p in enumerate(prefix):
                    q_don[p] = don_tokens[j] if j < len(don_tokens) else mask_id
                q_np = list(ids)
                for p in content:
                    q_np[p] = mask_id
                req = {}
                for mode in score_modes:
                    sem_mode = "base" if mode == "base" else "cm"
                    for kind, q in (("own", q_own), ("don", q_don), ("np", q_np)):
                        req[(mode, kind)] = pool.request(li, sem_mode, q, content)
                gen_entries.append({
                    "k": item["k_abs"], "record_index": item["record_index"],
                    "id": item["id"], "ids": ids, "content": content,
                    "n_c": n_c, "ksplit": ksplit, "n_suffix": len(suffix),
                    "req": req,
                })
        grounded_entries = []
        if grounded_req:
            grounded_entries = _register_grounded_entries(
                pool, chunk, items_main, ratios, modes_eff, mask_id)
        if not pool.tasks:
            return [], {k: [] for k in grounded_rows}
        pool.run()

        new_gen_rows = []
        if gen_req and gen_entries:
            score = {}
            b = len(gen_entries)
            length = len(gen_entries[0]["ids"])
            target_ids = torch.tensor([ge["ids"] for ge in gen_entries],
                                      dtype=torch.long, device=device)
            loss_mask = torch.zeros((b, length), dtype=torch.bool, device=device)
            for i, ge in enumerate(gen_entries):
                if ge["content"]:
                    loss_mask[i, ge["content"]] = True
            starts = [ge["ksplit"] for ge in gen_entries]
            target3 = torch.cat([target_ids] * 3, dim=0)
            loss_mask3 = torch.cat([loss_mask] * 3, dim=0)
            starts3 = starts * 3
            for mode in score_modes:
                zs, vs = [], []
                for kind in ("own", "don", "np"):
                    for ge in gen_entries:
                        z_row, v_row = pool.get(ge["req"][(mode, kind)])
                        zs.append(z_row)
                        vs.append(v_row)
                scores3 = _score_gen_batch(
                    model, pad_id, torch.cat(zs, dim=0), target3,
                    torch.cat(vs, dim=0), loss_mask3, starts3)
                for i, sc in enumerate(scores3):
                    kind = ("own", "don", "np")[i // b]
                    score[(i % b, mode, kind)] = sc
            for i, ge in enumerate(gen_entries):
                row = {"k": ge["k"], "record_index": ge["record_index"], "id": ge["id"],
                       "n_content": ge["n_c"], "n_prefix": ge["ksplit"],
                       "n_suffix": ge["n_suffix"]}
                for mode in ("base", "cm"):
                    sec_mode = "cm" if ctx.no_semantic_pool else mode
                    own = score[(i, sec_mode, "own")]
                    don = score[(i, sec_mode, "don")]
                    np_sc = score[(i, sec_mode, "np")]
                    row.update({
                        f"{mode}_ce_own": own["ce_suffix"],
                        f"{mode}_top1_own": own["top1_suffix"],
                        f"{mode}_ce_donor": don["ce_suffix"],
                        f"{mode}_top1_donor": don["top1_suffix"],
                        f"{mode}_ce_no_prefix": np_sc["ce_suffix"],
                        f"{mode}_top1_no_prefix": np_sc["top1_suffix"],
                        f"{mode}_ce_prior_all": np_sc["ce_all"],
                        f"{mode}_top1_prior_all": np_sc["top1_all"],
                        f"{mode}_no_prefix_minus_own": np_sc["ce_suffix"] - own["ce_suffix"],
                        f"{mode}_donor_minus_own": don["ce_suffix"] - own["ce_suffix"],
                    })
                for key in ("ce_own", "top1_own", "ce_donor", "top1_donor", "ce_no_prefix",
                            "top1_no_prefix", "ce_prior_all", "top1_prior_all",
                            "no_prefix_minus_own", "donor_minus_own"):
                    row[key] = row[f"cm_{key}"]
                new_gen_rows.append(row)

        new_grounded = {k: [] for k in grounded_rows}
        if grounded_req and grounded_entries:
            rows = _eval_grounded_entries(
                ctx, cache, pool, grounded_entries, errors_by_key)
            for r in rows:
                key = (r.pop("_ratio"), r.pop("_mode"))
                new_grounded[key].append(r)
        return new_gen_rows, new_grounded

    def process_range(start, end):
        chunk = items_main[start:end]
        try:
            return process_chunk(chunk)
        except Exception:
            if end - start <= 1:
                raise
            mid = (start + end) // 2
            g1, r1 = process_range(start, mid)
            g2, r2 = process_range(mid, end)
            return g1 + g2, {k: r1[k] + r2[k] for k in grounded_rows}

    for start, _ in _iter_chunks(list(range(n_main)), ctx.batch_size):
        rows_g, rows_r = process_range(start, min(start + ctx.batch_size, n_main))
        gen_rows.extend(rows_g)
        for key, rows in rows_r.items():
            grounded_rows[key].extend(rows)

    if alias_cm_base:
        for ratio in ratios:
            grounded_rows[(ratio, "base")] = [
                dict(r) for r in grounded_rows[(ratio, "cm")]]
            errors_by_key[(ratio, "base")]["count"] = (
                errors_by_key[(ratio, "cm")]["count"])

    return {
        "gen_rows": gen_rows,
        "grounded_rows": grounded_rows,
        "errors_by_key": errors_by_key,
        "ratios": ratios,
        "modes": modes,
    }


def _gen_text_block(rows, prefix, ctx):
    n = len(rows)

    def mean_key(key):
        return sum(r[f"{prefix}_{key}"] for r in rows) / n

    summary = {
        "ce_own": mean_key("ce_own"),
        "ce_donor": mean_key("ce_donor"),
        "ce_no_prefix": mean_key("ce_no_prefix"),
        "ce_prior_all": mean_key("ce_prior_all"),
        "top1_own": mean_key("top1_own"),
        "top1_donor": mean_key("top1_donor"),
        "top1_no_prefix": mean_key("top1_no_prefix"),
        "top1_prior_all": mean_key("top1_prior_all"),
        "prefix_usage_gain": mean_key("no_prefix_minus_own"),
        "prefix_specificity": mean_key("donor_minus_own"),
        "n_content_mean": sum(r["n_content"] for r in rows) / n,
        "n_suffix_mean": sum(r["n_suffix"] for r in rows) / n,
    }
    comparisons = {
        "donor_minus_own": paired_bootstrap_fb(
            rows, f"{prefix}_ce_own", f"{prefix}_ce_donor",
            reps=ctx.bootstrap, seed=ctx.seed + 1),
        "no_prefix_minus_own": paired_bootstrap_fb(
            rows, f"{prefix}_ce_own", f"{prefix}_ce_no_prefix",
            reps=ctx.bootstrap, seed=ctx.seed + 2),
        "prior_all_minus_own_suffix": paired_bootstrap_fb(
            rows, f"{prefix}_ce_own", f"{prefix}_ce_prior_all",
            reps=ctx.bootstrap, seed=ctx.seed + 3),
    }
    return {"n_scored": n, "summary": summary, "comparisons": comparisons}


# ---------------------------------------------------------------------------
# training-style block (gen, optional parquet)
# ---------------------------------------------------------------------------

def _run_training_style(ctx, parquet_path, parquet_samples, args):
    import pandas as pd

    df = pd.read_parquet(parquet_path)
    if len(df) > parquet_samples:
        df = df.iloc[:parquet_samples]
    model = ctx.model
    device = ctx.device
    items = []
    for i in range(len(df)):
        cap = df.iloc[i]["caption"]
        text = " ".join(str(x) for x in cap) if isinstance(cap, (list, tuple)) else str(cap)
        ids, content = ctx.render_cache.get(text)
        n_c = len(content)
        if n_c < 2:
            continue
        ksplit = n_c // 2
        suffix = content[ksplit:]
        q_own = list(ids)
        for p in suffix:
            q_own[p] = ctx.mask_id
        q_np = list(ids)
        for p in content:
            q_np[p] = ctx.mask_id
        items.append({"i": i, "ids": ids, "content": content, "n_c": n_c,
                      "ksplit": ksplit, "n_suffix": len(suffix),
                      "q_own": q_own, "q_np": q_np})
    trows = []
    for start, chunk in _iter_chunks(items, ctx.batch_size):
        pool = _TextQueryPool(model, ctx.pad_id, device, ctx.batch_size,
                              canonical_no_sem=ctx.no_semantic_pool)
        labels = [("own_cm", "req_own_cm"), ("np_cm", "req_np_cm")]
        if not ctx.no_semantic_pool:
            labels.append(("own_base", "req_own_base"))
        for li, it in enumerate(chunk):
            it["req_own_cm"] = pool.request(li, "cm", it["q_own"], it["content"])
            it["req_np_cm"] = pool.request(li, "cm", it["q_np"], it["content"])
            if not ctx.no_semantic_pool:
                it["req_own_base"] = pool.request(li, "base", it["q_own"], it["content"])
        pool.run()
        b = len(chunk)
        length = len(chunk[0]["ids"])
        target_ids = torch.tensor([it["ids"] for it in chunk], dtype=torch.long, device=device)
        loss_mask = torch.zeros((b, length), dtype=torch.bool, device=device)
        for i, it in enumerate(chunk):
            loss_mask[i, it["content"]] = True
        starts = [it["ksplit"] for it in chunk]
        n_labels = len(labels)
        zs, vs = [], []
        for _, req_key in labels:
            for it in chunk:
                z_row, v_row = pool.get(it[req_key])
                zs.append(z_row)
                vs.append(v_row)
        sc = _score_gen_batch(
            model, ctx.pad_id, torch.cat(zs, dim=0),
            torch.cat([target_ids] * n_labels, dim=0),
            torch.cat(vs, dim=0), torch.cat([loss_mask] * n_labels, dim=0),
            starts * n_labels)
        scores = {}
        for i, s in enumerate(sc):
            label = labels[i // b][0]
            scores[(i % b, label)] = s
        for i, it in enumerate(chunk):
            own_cm = scores[(i, "own_cm")]
            np_cm = scores[(i, "np_cm")]
            own_base = own_cm if ctx.no_semantic_pool else scores[(i, "own_base")]
            trows.append({
                "i": it["i"], "n_content": it["n_c"], "n_prefix": it["ksplit"],
                "n_suffix": it["n_suffix"],
                "cm_ce_own": own_cm["ce_suffix"],
                "cm_ce_no_prefix": np_cm["ce_suffix"],
                "cm_no_prefix_minus_own": np_cm["ce_suffix"] - own_cm["ce_suffix"],
                "cm_top1_own": own_cm["top1_suffix"],
                "cm_top1_no_prefix": np_cm["top1_suffix"],
                "base_ce_own": own_base["ce_suffix"],
            })
    if not trows:
        return None
    nt = len(trows)
    return {
        "n_scored": nt,
        "summary": {
            "ce_own": sum(r["cm_ce_own"] for r in trows) / nt,
            "ce_no_prefix": sum(r["cm_ce_no_prefix"] for r in trows) / nt,
            "prefix_usage_gain": sum(r["cm_no_prefix_minus_own"] for r in trows) / nt,
            "top1_own": sum(r["cm_top1_own"] for r in trows) / nt,
            "top1_no_prefix": sum(r["cm_top1_no_prefix"] for r in trows) / nt,
            "baseline_ce_own": sum(r["base_ce_own"] for r in trows) / nt,
        },
        "comparisons": {
            "no_prefix_minus_own": paired_bootstrap_fb(
                trows, "cm_ce_own", "cm_ce_no_prefix",
                reps=ctx.bootstrap, seed=ctx.seed + 4),
        },
        "records_out": trows,
    }


# ---------------------------------------------------------------------------
# gen image
# ---------------------------------------------------------------------------

def _run_gen_image(ctx, items_main, cache):
    model = ctx.model
    device = ctx.device
    dtype = ctx.dtype
    keys_all = [it["cache_key"] for it in items_main]
    imgs_sel = cache.gather_images(keys_all)  # [n,C,H,W] dtype
    mean_img = imgs_sel.mean(dim=0, keepdim=True)  # [1,C,H,W] dtype
    mean_pred = normalize_image_target(ctx.cfg, mean_img).to(device=device, dtype=dtype)
    rows = []
    for start, chunk in _iter_chunks(items_main, ctx.batch_size):
        b = len(chunk)
        keys = [it["cache_key"] for it in chunk]
        imgs_b = cache.gather_images(keys)
        pred_mean_b = mean_pred.expand(b, -1, -1, -1)
        mse_mean = image_reconstruction_mse_rows(ctx.cfg, pred_mean_b, imgs_b).detach().cpu().tolist()
        pos = cache.positions(keys)
        mse_self = cache.mse_self
        mse_prior = cache.mse_prior
        for j, it in enumerate(chunk):
            k = it["k_abs"]
            rec = it["rec"]
            ms = float(mse_self[int(pos[j].item())])
            mp = float(mse_prior[int(pos[j].item())])
            mm = float(mse_mean[j])
            rows.append({
                "k": k, "record_index": it["record_index"], "id": rec.get("id"),
                "mse_self": ms, "mse_prior": mp, "mse_mean_image": mm,
                "prior_minus_self": mp - ms,
                "mean_minus_self": mm - ms,
                "prior_minus_mean": mp - mm,
            })
    ni = len(rows)
    return {
        "n_scored": ni,
        "summary": {
            "mse_self": sum(r["mse_self"] for r in rows) / ni,
            "mse_prior": sum(r["mse_prior"] for r in rows) / ni,
            "mse_mean_image": sum(r["mse_mean_image"] for r in rows) / ni,
        },
        "comparisons": {
            "prior_minus_self": paired_bootstrap_fb(
                rows, "mse_self", "mse_prior", reps=ctx.bootstrap, seed=ctx.seed + 5),
            "mean_minus_self": paired_bootstrap_fb(
                rows, "mse_self", "mse_mean_image", reps=ctx.bootstrap, seed=ctx.seed + 6),
            "prior_minus_mean": paired_bootstrap_fb(
                rows, "mse_mean_image", "mse_prior", reps=ctx.bootstrap, seed=ctx.seed + 7),
        },
        "records_out": rows,
    }


# ---------------------------------------------------------------------------
# t2i source probe
# ---------------------------------------------------------------------------

def _run_t2i_detail(ctx, items_t2i, cache):
    model = ctx.model
    device = ctx.device
    n = len(items_t2i)
    rows = []
    for start, chunk in _iter_chunks(list(range(n)), ctx.batch_size):
        b = len(chunk)
        items_b = [items_t2i[k] for k in chunk]
        keys = [it["cache_key"] for it in items_b]
        imgs_b = cache.gather_images(keys)
        q_all, _ = cache.gather_qall(keys)
        _, valid_i = cache.gather_clean(keys)

        # donor source is the next record's clean caption -> reuse one text_online
        # over chunk own rows (+ one boundary row / wrap for full chunk).
        next_idx = (chunk[-1] + 1) % n
        extra_needed = next_idx not in chunk
        ids_own = [it["rendered"][0] for it in items_b]
        ids_ext = list(ids_own)
        if extra_needed:
            ids_ext.append(items_t2i[next_idx]["rendered"][0])
        t_ext = torch.tensor(ids_ext, dtype=torch.long, device=device)
        src_all, sv_all = model.text_online(t_ext, pad_id=ctx.pad_id)
        src_own, sv_own = src_all[:b], sv_all[:b]
        if extra_needed:
            src_don, sv_don = src_all[1:b + 1], sv_all[1:b + 1]
        else:
            donor_idx = torch.tensor([(j + 1) % b for j in range(b)],
                                     dtype=torch.long, device=device)
            src_don = src_all.index_select(0, donor_idx)
            sv_don = sv_all.index_select(0, donor_idx)

        # own/donor/query_only share q_all; stack them into one reader call.
        q3 = torch.cat([q_all, q_all, q_all], dim=0)
        src3 = torch.cat([src_own, src_don, torch.zeros_like(src_own)], dim=0)
        sv3 = torch.cat([sv_own, sv_don, torch.zeros_like(sv_own)], dim=0)
        vi3 = torch.cat([valid_i, valid_i, valid_i], dim=0)
        z3 = model.img_from_txt(q3, src3, q_valid=vi3, source_valid=sv3)
        z_own, z_don, z_qo = z3[:b], z3[b:2 * b], z3[2 * b:]
        with mock.patch.object(model.img_from_txt, "_attend",
                               return_value=q_all.new_zeros(q_all.shape)):
            z_zero = model.img_from_txt(q_all, src_own, q_valid=valid_i, source_valid=sv_own)

        z4 = torch.cat([z_own, z_don, z_zero, z_qo], dim=0)
        vi4 = torch.cat([valid_i, valid_i, valid_i, valid_i], dim=0)
        pred4 = model.image_decoder(z4, valid=vi4)
        target_norm = normalize_image_target(ctx.cfg, imgs_b)

        def mse_branch(pred):
            return _image_mse_rows_from_norm(
                ctx.cfg, pred, target_norm).detach().cpu().tolist()

        own = mse_branch(pred4[:b])
        donor = mse_branch(pred4[b:2 * b])
        zero = mse_branch(pred4[2 * b:3 * b])
        query_only = mse_branch(pred4[3 * b:4 * b])
        for j, it in enumerate(items_b):
            rec = it["rec"]
            rows.append({
                "k": chunk[j],
                "record_index": it["record_index"],
                "id": rec.get("id"),
                "image_path": rec.get("image_path"),
                "own": float(own[j]), "donor": float(donor[j]),
                "zero_attention": float(zero[j]), "query_only": float(query_only[j]),
                "donor_minus_own": float(donor[j]) - float(own[j]),
                "zero_minus_own": float(zero[j]) - float(own[j]),
                "query_only_minus_own": float(query_only[j]) - float(own[j]),
            })
    nr = len(rows)
    return {
        "summary": {
            "own_mse_mean": sum(r["own"] for r in rows) / nr,
            "donor_mse_mean": sum(r["donor"] for r in rows) / nr,
            "zero_attention_mse_mean": sum(r["zero_attention"] for r in rows) / nr,
            "query_only_mse_mean": sum(r["query_only"] for r in rows) / nr,
        },
        "comparisons": {
            "donor_minus_own": paired_bootstrap_fb(
                rows, "own", "donor", reps=ctx.bootstrap, seed=ctx.seed),
            "zero_minus_own": paired_bootstrap_fb(
                rows, "own", "zero_attention", reps=ctx.bootstrap, seed=ctx.seed + 1),
            "query_only_minus_own": paired_bootstrap_fb(
                rows, "own", "query_only", reps=ctx.bootstrap, seed=ctx.seed + 2),
        },
        "rows": rows,
    }


# ---------------------------------------------------------------------------
# image completion endpoint
# ---------------------------------------------------------------------------

def _run_image_comp_detail(ctx, items_main, cache, ratio):
    model = ctx.model
    device = ctx.device
    dtype = ctx.dtype
    n_sel = len(items_main)
    keys_all = [it["cache_key"] for it in items_main]
    imgs_all = cache.gather_images(keys_all)  # [n,C,H,W]
    height, width = int(imgs_all.shape[-2]), int(imgs_all.shape[-1])
    patch = int(ctx.cfg.vision_patch)
    mask_1, mask_meta = right_half_mask(height, width, patch, ratio)
    mask_1 = mask_1.to(device)
    pm_1 = patch_mask_to_pixel_mask(mask_1, patch, height, width).to(device=device, dtype=dtype)
    visible_1 = (1.0 - pm_1)
    mean_img = imgs_all.float().mean(dim=0, keepdim=True).to(device=device, dtype=dtype)

    rows = []
    for start, chunk in _iter_chunks(list(range(n_sel)), ctx.batch_size):
        b = len(chunk)
        items_b = [items_main[k] for k in chunk]
        keys = [it["cache_key"] for it in items_b]
        imgs_b = cache.gather_images(keys)
        donor_keys = [items_main[(k + 1) % n_sel]["cache_key"] for k in chunk]
        img_don = cache.gather_images(donor_keys)
        mask_b = mask_1.expand(b, -1)
        pm = pm_1.expand(b, -1, -1, -1)
        visible = visible_1.expand(b, -1, -1, -1)
        img_zero = imgs_b * pm
        img_shuffle = img_don * visible + imgs_b * pm

        # Stack own/zero/shuffle into one image_online + one image_decoder call.
        imgs3 = torch.cat([imgs_b, img_zero, img_shuffle], dim=0)
        masks3 = torch.cat([mask_b, mask_b, mask_b], dim=0)
        z3, v3 = model.image_online(imgs3, mask=masks3)
        pred3 = model.image_decoder(z3, valid=v3)
        target_norm = normalize_image_target(ctx.cfg, imgs_b)

        def masked_branch(pred):
            return _masked_mse_from_norm(
                ctx.cfg, pred, target_norm, pm, mask_b).detach().cpu().tolist()

        mse_own = masked_branch(pred3[:b])
        mse_zero = masked_branch(pred3[b:2 * b])
        mse_shuf = masked_branch(pred3[2 * b:3 * b])
        pred_mean = mean_img.expand(b, -1, -1, -1)
        mse_mean = masked_branch(pred_mean)
        pos = cache.positions(keys)
        mse_all = [float(cache.masked_mse_all[int(pos[j].item())]) for j in range(b)]
        for j, it in enumerate(items_b):
            rec = it["rec"]
            p = int(pos[j].item())
            k_abs = chunk[j]
            rows.append({
                "k": k_abs, "record_index": it["record_index"], "id": it["id"],
                "subtype": it["subtype"], "variant_id": it["variant_id"],
                "masked_mse_own": float(mse_own[j]),
                "masked_mse_zero": float(mse_zero[j]),
                "masked_mse_shuffle": float(mse_shuf[j]),
                "masked_mse_allmask": float(mse_all[j]),
                "masked_mse_mean_image": float(mse_mean[j]),
                "mse_self": float(cache.mse_self[p]),
                "mse_prior": float(cache.mse_prior[p]),
            })
    keys_order = ["masked_mse_own", "masked_mse_zero", "masked_mse_shuffle",
                  "masked_mse_allmask", "masked_mse_mean_image", "mse_self", "mse_prior"]
    summary = {}
    for key in keys_order:
        vals = [r[key] for r in rows]
        summary[key] = {"mean": sum(vals) / len(vals)} if vals else {"mean": None}
    summary["n_scored"] = len(rows)
    comparisons = {
        "zero_minus_own": paired_bootstrap_pos(
            rows, "masked_mse_own", "masked_mse_zero", ctx.bootstrap, ctx.seed),
        "shuffle_minus_own": paired_bootstrap_pos(
            rows, "masked_mse_own", "masked_mse_shuffle", ctx.bootstrap, ctx.seed),
        "allmask_minus_own": paired_bootstrap_pos(
            rows, "masked_mse_own", "masked_mse_allmask", ctx.bootstrap, ctx.seed),
        "mean_image_minus_own": paired_bootstrap_pos(
            rows, "masked_mse_own", "masked_mse_mean_image", ctx.bootstrap, ctx.seed),
    }
    return {"mask": mask_meta, "rows": rows, "summary": summary, "comparisons": comparisons}


# ---------------------------------------------------------------------------
# record/item loaders
# ---------------------------------------------------------------------------

def _load_detail_records(records_path):
    recs = [json.loads(line) for line in
            Path(records_path).read_text(encoding="utf-8").splitlines() if line.strip()]
    return recs


def _make_items_from_selection(recs, idx, ctx, *, render=False, keys_alias=None):
    items = []
    for k_abs, ri in enumerate(idx):
        rec = recs[ri]
        rendered = ctx.render_cache.get(rec["source_caption"]) if render else None
        items.append({
            "k_abs": k_abs,
            "record_index": ri,
            "id": rec.get("id"),
            "subtype": rec.get("subtype"),
            "variant_id": rec.get("variant_id"),
            "rec": rec,
            "cache_key": ri if keys_alias is None else keys_alias(rec, k_abs),
            "rendered": rendered,
        })
    return items


def load_train_records(parquet_path, parquet_samples, seed):
    """Exact train selection protocol from grounded_endpoint_e041.load_records."""
    import pyarrow.parquet as pq

    rows = pq.read_table(parquet_path).to_pylist()
    n_total = len(rows)
    n_sel = min(int(parquet_samples), n_total)
    idx = [int(i * n_total / float(n_sel)) for i in range(n_sel)]
    rng = random.Random(int(seed))
    sel = []
    for k, i in enumerate(idx):
        row = rows[i]
        caps = list(row["caption"])
        cap_idx = rng.randrange(len(caps))
        img = row["image"]
        path = img.get("path") if isinstance(img, dict) else img
        sel.append({
            "k": k, "record_index": i, "id": f"train{i:05d}",
            "image_path": path,
            "source_caption": str(caps[cap_idx]),
            "cap_idx": int(cap_idx),
        })
    return sel, str(parquet_path), n_total


def _make_train_items(sel, ctx):
    items = []
    for it in sel:
        rec = dict(it)
        rendered = ctx.render_cache.get(rec["source_caption"])
        items.append({
            "k_abs": int(it["k"]),
            "record_index": it.get("record_index"),
            "id": it.get("id"),
            "subtype": it.get("subtype"),
            "variant_id": it.get("variant_id"),
            "rec": rec,
            "cache_key": int(it["k"]),
            "rendered": rendered,
        })
    for k, it in enumerate(items):
        it["donor_key"] = items[(k + 1) % len(items)]["cache_key"]
    return items


# ---------------------------------------------------------------------------
# detail driver
# ---------------------------------------------------------------------------

def _write_json(path, out, trailing_newline=False):
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    text = json.dumps(out, ensure_ascii=False, indent=2)
    if trailing_newline:
        text += "\n"
    p.write_text(text, encoding="utf-8")


def _run_detail(ctx, args):
    records_path = str(args.records)
    recs = _load_detail_records(records_path)
    n_total = len(recs)
    idx_main = stride_indices(n_total, args.samples)
    gen_req = bool(args.text_output)
    gen_text_req = gen_req and not args.skip_text
    gen_img_req = gen_req and not args.skip_image
    ts_req = (gen_req and not args.skip_training_style and bool(args.parquet)
              and Path(args.parquet).is_file())
    grounded_req = bool(args.grounded_output)
    t2i_req = bool(args.t2i_output)
    imgcomp_req = bool(args.image_comp_output)
    t2i_samples = int(args.t2i_samples) if int(args.t2i_samples) > 0 else int(args.samples)
    idx_t2i = stride_indices(n_total, t2i_samples)

    need_main_items = gen_req or grounded_req or imgcomp_req
    need_render_main = gen_text_req or grounded_req
    items_main = (_make_items_from_selection(recs, idx_main, ctx, render=need_render_main)
                  if need_main_items else [])
    if grounded_req:
        for k, it in enumerate(items_main):
            it["donor_key"] = items_main[(k + 1) % len(items_main)]["cache_key"]
    items_t2i = (_make_items_from_selection(recs, idx_t2i, ctx, render=True)
                 if t2i_req else [])

    image_endpoints = gen_img_req or grounded_req or t2i_req or imgcomp_req
    cache = None
    if image_endpoints:
        cache_items = []
        seen = set()
        if gen_img_req or grounded_req or imgcomp_req:
            for it in items_main:
                if it["cache_key"] not in seen:
                    seen.add(it["cache_key"])
                    cache_items.append(it)
        if t2i_req:
            for it in items_t2i:
                if it["cache_key"] not in seen:
                    seen.add(it["cache_key"])
                    cache_items.append(it)
        need_clean = True
        need_qall = gen_img_req or t2i_req or imgcomp_req
        need_mse = gen_img_req or imgcomp_req
        cache = _build_cache(ctx, cache_items, need_clean=need_clean,
                             need_qall=need_qall, need_mse=need_mse,
                             image_comp_ratio=(float(args.ratio) if imgcomp_req else None))

    # ---- gen + grounded detail text (shared query pool) ----
    text_res = None
    if gen_text_req or grounded_req:
        text_res = _run_gen_grounded_detail(
            ctx, items_main, cache,
            {"gen_text": gen_text_req, "grounded": grounded_req},
            args, ctx.render_cache)

    # ---- gen output ----
    if gen_req:
        out = {
            "schema": "gen-endpoints/v2",
            "ckpt": str(args.ckpt),
            "step": step_of(ctx.blob),
            "records": records_path,
            "records_sha256": hashlib.sha256(Path(records_path).read_bytes()).hexdigest(),
            "n_total_records": n_total,
            "n_samples": len(idx_main),
            "seed": int(ctx.seed),
            "protocol": GEN_PROTOCOL,
            "boundary": GEN_BOUNDARY,
        }
        if gen_text_req:
            rows = text_res["gen_rows"]
            n = len(rows)
            out["n_scored"] = n
            out["text_baseline"] = _gen_text_block(rows, "base", ctx)
            out["text_content"] = _gen_text_block(rows, "cm", ctx)
            out["text_content"]["records_out"] = rows
            out["text_baseline"]["records_out"] = [
                {k: v for k, v in r.items()
                 if k.startswith("base_") or k in
                 ("k", "record_index", "id", "n_content", "n_prefix", "n_suffix")}
                for r in rows
            ]
            out["text"] = out["text_content"]
        if ts_req:
            ps = int(args.parquet_samples) if int(args.parquet_samples) > 0 else 128
            ts_block = _run_training_style(ctx, args.parquet, ps, args)
            if ts_block is not None:
                out["text_training_style"] = ts_block
        if gen_img_req:
            out["image"] = _run_gen_image(ctx, items_main, cache)
        _write_json(args.text_output, out, trailing_newline=False)
        summary = {k: out[k]["summary"] for k in
                   ("text_content", "text_baseline", "text_training_style", "image")
                   if k in out}
        print(json.dumps(summary, ensure_ascii=False, indent=2))

    # ---- grounded output ----
    if grounded_req:
        g_out = _build_grounded_output(
            ctx,
            results_by_key=text_res["grounded_rows"],
            errors_by_key=text_res["errors_by_key"],
            ratios=text_res["ratios"],
            modes=text_res["modes"],
            source=args.source,
            records_path=records_path,
            n_total=n_total,
            n_selected=len(items_main),
        )
        _write_json(args.grounded_output, g_out, trailing_newline=False)

    # ---- t2i output ----
    if t2i_req:
        t2i = _run_t2i_detail(ctx, items_t2i, cache)
        out = {
            "schema": "t2i-source-usage/v1",
            "ckpt": str(args.ckpt),
            "step": step_of(ctx.blob),
            "records": records_path,
            "records_sha256": hashlib.sha256(Path(records_path).read_bytes()).hexdigest(),
            "n_total_records": n_total,
            "n_samples": len(t2i["rows"]),
            "seed": int(ctx.seed),
            "protocol": T2I_PROTOCOL,
            "boundary": T2I_BOUNDARY,
            "summary": t2i["summary"],
            "comparisons": t2i["comparisons"],
            "records_out": t2i["rows"],
        }
        _write_json(args.t2i_output, out, trailing_newline=True)
        print(json.dumps({k: v for k, v in out.items() if k != "records_out"},
                         ensure_ascii=False, indent=2))

    # ---- image_comp output ----
    if imgcomp_req:
        comp = _run_image_comp_detail(ctx, items_main, cache, args.ratio)
        out = {
            "schema": "p015-image-comp-endpoint/v1",
            "ckpt": str(args.ckpt),
            "ckpt_sha256": ctx.ckpt_sha256(),
            "step": step_of(ctx.blob),
            "records_path": records_path,
            "n_total_records": n_total,
            "n_selected": len(items_main),
            "seed": int(ctx.seed),
            "mask": comp["mask"],
            "protocol": IMAGECOMP_PROTOCOL,
            "rows": comp["rows"],
            "summary": comp["summary"],
            "comparisons": comp["comparisons"],
            "boundary": IMAGECOMP_BOUNDARY,
        }
        _write_json(args.image_comp_output, out, trailing_newline=True)
        print(json.dumps({
            "schema": out["schema"],
            "n_scored": comp["summary"]["n_scored"],
            "summary": comp["summary"],
            "comparisons": out["comparisons"],
        }, ensure_ascii=False, indent=2))


def _run_train_grounded(ctx, args):
    parquet = str(args.parquet)
    ps = int(args.parquet_samples) if int(args.parquet_samples) > 0 else 256
    sel, records_path, n_total = load_train_records(parquet, ps, ctx.seed)
    if not sel:
        raise ValueError("empty record selection")
    items = _make_train_items(sel, ctx)
    cache = _build_cache(ctx, items, need_clean=True, need_qall=False, need_mse=False)
    ratios = [float(x) for x in str(args.ratios).split(",") if x.strip()]
    modes = [x.strip() for x in str(args.modes).split(",") if x.strip()]
    for mode in modes:
        if mode not in ("cm", "base"):
            raise ValueError(f"unknown mode {mode}")
    alias_cm_base = bool(ctx.no_semantic_pool and "cm" in modes and "base" in modes)
    modes_eff = ["cm"] if alias_cm_base else modes
    rows_by_key = {(r, m): [] for r in ratios for m in modes}
    errors_by_key = {(r, m): {"count": 0} for r in ratios for m in modes}

    def process_chunk(chunk):
        pool = _TextQueryPool(ctx.model, ctx.pad_id, ctx.device, ctx.batch_size,
                              canonical_no_sem=ctx.no_semantic_pool)
        entries = _register_grounded_entries(pool, chunk, items, ratios, modes_eff, ctx.mask_id)
        out = {k: [] for k in rows_by_key}
        if not pool.tasks:
            return out
        pool.run()
        rows = _eval_grounded_entries(ctx, cache, pool, entries, errors_by_key)
        for r in rows:
            key = (r.pop("_ratio"), r.pop("_mode"))
            out[key].append(r)
        return out

    def process_range(start, end):
        chunk = items[start:end]
        try:
            return process_chunk(chunk)
        except Exception:
            if end - start <= 1:
                raise
            mid = (start + end) // 2
            a = process_range(start, mid)
            b = process_range(mid, end)
            return {k: a[k] + b[k] for k in rows_by_key}

    for start, _ in _iter_chunks(list(range(len(items))), ctx.batch_size):
        part = process_range(start, min(start + ctx.batch_size, len(items)))
        for k in rows_by_key:
            rows_by_key[k].extend(part[k])

    if alias_cm_base:
        for ratio in ratios:
            rows_by_key[(ratio, "base")] = [dict(r) for r in rows_by_key[(ratio, "cm")]]
            errors_by_key[(ratio, "base")]["count"] = errors_by_key[(ratio, "cm")]["count"]

    out = _build_grounded_output(
        ctx, results_by_key=rows_by_key, errors_by_key=errors_by_key,
        ratios=ratios, modes=modes, source=args.source,
        records_path=records_path, n_total=n_total, n_selected=len(sel))
    _write_json(args.grounded_output, out, trailing_newline=False)


# ---------------------------------------------------------------------------
# CLI entry
# ---------------------------------------------------------------------------

def run_cli(args) -> int:
    outputs = [args.text_output, args.grounded_output, args.t2i_output,
               args.image_comp_output]
    if not any(outputs):
        raise SystemExit("至少指定一个输出路径：--text-output/--grounded-output/"
                         "--t2i-output/--image-comp-output")
    if args.source == "train":
        if not args.grounded_output or args.text_output or args.t2i_output or args.image_comp_output:
            raise SystemExit("--source train 仅支持 --grounded-output")
        if not args.parquet:
            raise SystemExit("--source train 需要 --parquet")
    elif not args.records:
        raise SystemExit("--records 必填")

    device = torch.device(args.device)
    blob = load_blob(args.ckpt)
    cfg, tok, model = build_model(blob, device, disable_gauge=True)
    train_style_parquet = (args.text_output and not args.skip_training_style
                           and bool(args.parquet) and Path(args.parquet).is_file())
    need_text = bool(args.grounded_output or args.t2i_output
                     or (args.text_output and not args.skip_text)
                     or train_style_parquet)
    if tok is None and need_text:
        from data_prepare.hf_datasets import SigLIPTokenizer
        tok = SigLIPTokenizer("google/siglip2-base-patch16-224")
    if tok is None:
        tok = SimpleNamespace(pad_id=0, mask_id=4)
    model.eval()
    image_loader = make_cli_image_loader(cfg)
    render_cache = RenderCache(tok, int(cfg.text_len), int(tok.pad_id))
    ctx = EvalContext(
        cfg=cfg, tok=tok, model=model, blob=blob, ckpt_path=str(args.ckpt),
        device=device, batch_size=args.batch_size, seed=args.seed,
        bootstrap=args.bootstrap, render_cache=render_cache,
        image_loader=image_loader)
    with torch.inference_mode():
        if args.source == "train":
            _run_train_grounded(ctx, args)
        else:
            _run_detail(ctx, args)
    return 0
