"""DEV §2.2.304 SBPT Stage 1 runtime: opt-in paired curriculum stream.

Default off (sbpt_step_period=0).  When enabled, selected optimizer steps use
paired members from a pre-mined manifest (same all-mask query length, same
supervised token position p, different token ids/sources) with B=1 and even
grad_accum so each paired optimizer step contains exact pairs (g microbatches
= g/2 pairs, each pair contributes two microbatches side 0/1).  Only the
existing cross-text CE is masked to the single paired position; no new model
parameters, loss terms, or extra forward passes are added.

Step schedule is deterministic and stateless in the step index:
paired step iff floor(step*p/q) > floor((step-1)*p/q) for period=q, paired=p.
Checkpoint stores cumulative counters so resume skips the exact number of
natural microbatches and resumes at the exact pair cursor.
"""
from __future__ import annotations

import io
import json

import torch
import pyarrow.parquet as pq
from PIL import Image

from data_prepare.hf_datasets import encode_text, image_transform


def sbpt_step_is_paired(step: int, period: int, paired: int) -> bool:
    step = int(step)
    period = int(period)
    paired = int(paired)
    if step < 1 or period <= 0 or paired <= 0:
        return False
    paired = min(paired, period)
    return (step * paired) // period > ((step - 1) * paired) // period


def validate_sbpt_config(cfg, batch_size: int, grad_accum: int) -> dict:
    period = int(getattr(cfg, "sbpt_step_period", 0) or 0)
    paired = int(getattr(cfg, "sbpt_step_paired", 0) or 0)
    if period == 0 and paired == 0:
        return {"enabled": False, "period": 0, "paired": 0}
    if period <= 0 or paired <= 0 or paired > period:
        raise ValueError(
            f"sbpt 需要 0 < sbpt_step_paired <= sbpt_step_period；"
            f"收到 paired={paired} period={period}")
    if not bool(getattr(cfg, "cross_text_all_mask_query", False)):
        raise ValueError("sbpt 需要 cross_text_all_mask_query=True")
    if int(batch_size) != 1:
        raise ValueError(f"sbpt Stage 1 只支持 batch_size=1（B=1），收到 {batch_size}")
    if int(grad_accum) <= 0 or int(grad_accum) % 2 != 0:
        raise ValueError(
            f"sbpt 要求偶数 grad_accum 使每个 paired optimizer step 精确含整对成员；"
            f"收到 grad_accum={grad_accum}")
    if not str(getattr(cfg, "sbpt_manifest", "") or "").strip():
        raise ValueError("sbpt 需要 --sbpt-manifest 配对 manifest 路径")
    if not str(getattr(cfg, "sbpt_parquet", "") or "").strip():
        raise ValueError("sbpt 需要 --sbpt-parquet 源图像/字幕 parquet 路径")
    if bool(getattr(cfg, "good_view_target", False)):
        raise ValueError("sbpt Stage 1 不支持 good_view_target=True")
    return {"enabled": True, "period": period, "paired": paired}


class SBPTRuntime:
    """Deterministic paired manifest sampler + cumulative resume state."""

    def __init__(self, cfg, tokenizer, pad_id: int, text_len: int,
                 image_size: int, manifest_path: str, parquet_path: str):
        self.text_len = int(text_len)
        self.image_size = int(image_size)
        self.pad_id = int(pad_id)
        self._tokenizer = tokenizer
        doc = json.load(open(manifest_path))
        pairs = doc.get("pairs", [])
        if not pairs:
            raise ValueError(f"sbpt manifest 为空: {manifest_path}")
        table = pq.read_table(parquet_path, columns=["image", "caption"])
        if table.num_rows <= max(max(int(p["a"]["row"]), int(p["b"]["row"])) for p in pairs):
            raise ValueError("sbpt manifest row 超出 sbpt_parquet 行数")
        self._table = table
        self._image_col = table["image"]
        self._caption_col = table["caption"]
        self.pairs = []
        self._row_ids: dict[int, list[int]] = {}
        self._row_valid_len: dict[int, int] = {}
        for idx, raw in enumerate(pairs):
            a, b = raw["a"], raw["b"]
            row_a, row_b = int(a["row"]), int(b["row"])
            pos = int(raw["pos"])
            valid_len = int(raw["valid_len"])
            tok_a, tok_b = int(a["token_id"]), int(b["token_id"])
            if row_a == row_b:
                raise ValueError(f"sbpt pair {raw.get('pair_id')} 两侧 row 相同: {row_a}")
            if tok_a == tok_b:
                raise ValueError(f"sbpt pair {raw.get('pair_id')} 两侧目标 token 相同: {tok_a}")
            if valid_len <= 0 or valid_len > self.text_len or not (0 <= pos < valid_len):
                raise ValueError(
                    f"sbpt pair {raw.get('pair_id')} valid_len/pos 非法: "
                    f"{valid_len}/{pos}/{self.text_len}")
            self._ensure_row_ids(row_a, pos, tok_a, valid_len)
            self._ensure_row_ids(row_b, pos, tok_b, valid_len)
            self.pairs.append({
                "pair_id": int(raw.get("pair_id", idx)),
                "row_a": row_a, "row_b": row_b, "pos": pos,
                "valid_len": valid_len, "tok_a": tok_a, "tok_b": tok_b,
                "category": str(raw.get("category", "")),
            })
        self.pairs_consumed = 0
        self.paired_micro_steps = 0
        self.natural_micro_steps = 0

    def _caption_first(self, row: int) -> str:
        cap = self._caption_col[row].as_py()
        if isinstance(cap, (list, tuple)):
            return str(cap[0]) if cap else ""
        return str(cap or "")

    def _decode_image(self, row: int) -> Image.Image:
        cell = self._image_col[row].as_py()
        if isinstance(cell, dict):
            raw = cell.get("bytes")
            if raw:
                return Image.open(io.BytesIO(raw)).convert("RGB")
            path = cell.get("path")
            if path:
                return Image.open(path).convert("RGB")
            raise ValueError(f"sbpt row {row} image 既无 bytes 也无 path")
        if isinstance(cell, (bytes, bytearray)):
            return Image.open(io.BytesIO(bytes(cell))).convert("RGB")
        if isinstance(cell, str):
            return Image.open(cell).convert("RGB")
        raise ValueError(f"sbpt row {row} 不支持 image 类型: {type(cell)}")

    def set_state(self, state: dict | None) -> None:
        if not state:
            return
        if int(state.get("manifest_pairs", len(self.pairs))) != len(self.pairs):
            raise ValueError(
                f"sbpt resume state manifest_pairs={state.get('manifest_pairs')} "
                f"!= 当前 manifest {len(self.pairs)}")
        self.pairs_consumed = int(state.get("pairs_consumed", 0))
        self.paired_micro_steps = int(state.get("paired_micro_steps", 0))
        self.natural_micro_steps = int(state.get("natural_micro_steps", 0))
        if self.pairs_consumed < 0 or self.paired_micro_steps < 0 \
                or self.natural_micro_steps < 0:
            raise ValueError(f"sbpt resume state 含负计数: {state}")

    def seed_natural_from_skip(self, natural_micro_steps: int) -> None:
        """Transition from a pre-SBPT natural checkpoint: seed cumulative count."""
        self.natural_micro_steps = max(
            self.natural_micro_steps, int(natural_micro_steps))

    def state_snapshot(self) -> dict:
        return {
            "pairs_consumed": int(self.pairs_consumed),
            "paired_micro_steps": int(self.paired_micro_steps),
            "natural_micro_steps": int(self.natural_micro_steps),
            "manifest_pairs": len(self.pairs),
        }

    def next_microbatch(self, *, base_pairs: int, micro_index: int,
                        grad_accum: int, device) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        if grad_accum <= 0 or grad_accum % 2 != 0:
            raise ValueError("sbpt 配对步要求偶数 grad_accum")
        side = int(micro_index) % 2
        pair_slot = int(base_pairs) + int(micro_index) // 2
        slot = pair_slot % len(self.pairs)
        pair = self.pairs[slot]
        row = pair["row_a"] if side == 0 else pair["row_b"]
        ids = self._row_ids[row]
        img_pil = self._decode_image(row)
        img = image_transform(img_pil, self.image_size).unsqueeze(0).to(
            device, non_blocking=(device.type == "cuda"))
        txt = torch.tensor([ids], dtype=torch.long, device=device)
        mask = torch.zeros((1, self.text_len), dtype=torch.bool, device=device)
        mask[0, int(pair["pos"])] = True
        return img, txt, mask

    def note_paired_step(self, grad_accum: int) -> None:
        self.pairs_consumed += int(grad_accum) // 2
        self.paired_micro_steps += int(grad_accum)

    def note_natural_step(self, grad_accum: int) -> None:
        self.natural_micro_steps += int(grad_accum)

    def _ensure_row_ids(self, row: int, pos: int, token_id: int,
                        valid_len: int) -> list[int]:
        if row in self._row_ids:
            ids = self._row_ids[row]
            if self._row_valid_len[row] != valid_len:
                raise ValueError(
                    f"sbpt row {row} 在不同 pair 中 valid_len 不一致: "
                    f"{self._row_valid_len[row]} vs {valid_len}")
        else:
            text = self._caption_first(row)
            ids = [int(x) for x in encode_text(
                self._tokenizer, text, self.text_len, self.pad_id)]
            if len(ids) != self.text_len:
                raise ValueError(
                    f"sbpt encode_text 长度 {len(ids)} != {self.text_len}")
            if any(x != self.pad_id for x in ids[valid_len:]) or any(
                    x == self.pad_id for x in ids[:valid_len]):
                raise ValueError(
                    f"sbpt row {row} valid_len={valid_len} 与 padding 不一致")
            self._row_ids[row] = ids
            self._row_valid_len[row] = valid_len
        if int(ids[pos]) != int(token_id):
            raise ValueError(
                f"sbpt row {row} pos {pos} token id {ids[pos]} != manifest {token_id}；"
                "manifest 必须使用训练相同的 SigLIPTokenizer/encode_text 口径构造")
        return ids
