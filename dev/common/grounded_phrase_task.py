"""lever-1 grounded phrase-token（GPT-P）任务构造原语（D013 协议，grounded-phrase-task/v1）。

背景：A828 显示既有 token 级任务（detail 编辑 / T2T rewrite / split-109 补全 /
multi-caption）的 target token 主要由 query 文本先验与全局图像均值决定，token 级
源残差没有可测的 held-out 条件可预测性；A826 指出 base reader 宽池化把 token 残差
抵消 ~30×。lever 1 需要**目标 token 与具体源 token 子集/区域绑定**的 task/data。

本原语从 Flickr30k Entities 官方 `Sentences/*.txt` + `Annotations/*.xml`
（以及 `<images_root>/<image_id>.jpg` 图像）构造去噪 mask 目标：
- 渲染训练同款 chat 模板（`DEFAULT_CHAT_TEMPLATE`），把句首合法短语（phrase，含
  `phrase_id` / `chain_id` / `phrase_type` / 字符 span）映射到 assistant content
  token 位置，作为 `target_positions` 与 `spans[role=source_decidable]`；
- `query_tokens` 只把这些目标 token mask 为 `tokenizer.mask_id`（其余内容可见）；
- 短语框 (`bndbox`) 经 `data_prepare.flickr_entities.box_patches` 映射到视觉 patch
  网格下标 `region_patch_indices`（与 `image_online` 的 row-major patch token 对齐），
  供 held-out 可预测性门（region-mean 臂）与后续机制/训练使用；
- 输出 manifest 记录与 `dev/common/source_path_decomp.py`、
  `dev/common/source_usage_gate.py` 及 A828 特征读出兼容（多出的 `region_*` 字段
  不参与旧探针分支）。

只读、确定性、无随机（image id 排序确定；官方 train split 之外不读 val/test；
不训练、不改默认、不依赖图像像素——图像尺寸取自 XML `<size>`，image_path 仅作
字符串透传）。
"""
from __future__ import annotations

import argparse
import hashlib
import json
import re
import sys
import tempfile
import xml.etree.ElementTree as ET
from pathlib import Path

import torch

_REPO_ROOT = str(Path(__file__).resolve().parents[2])
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

from data_prepare.flickr_entities import (  # noqa: E402
    box_patches, read_boxes, read_sentences)
from data_prepare.hf_datasets import (  # noqa: E402
    DEFAULT_CHAT_TEMPLATE, caption_chat_messages, render_chat_template)

TASK_SCHEMA = "grounded-phrase-task/v1"
TASK_NAME = "grounded_phrase_edit"
DEFAULT_IMAGE_SIZE = 256
DEFAULT_PATCH = 16
DEFAULT_TEXT_LEN = 64
WORD_RE = re.compile(r"\S+")


def sha256_file(p) -> str:
    h = hashlib.sha256()
    with Path(p).open("rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def read_xml_size(annotation_path) -> tuple[int, int]:
    """从 Flickr30k Entities XML 读取 (width, height)；缺失或非法则抛错。"""
    root = ET.parse(str(annotation_path)).getroot()
    size = root.find("size")
    if size is None:
        raise ValueError(f"annotation missing <size>: {annotation_path}")
    w = int(size.findtext("width"))
    h = int(size.findtext("height"))
    if w <= 0 or h <= 0:
        raise ValueError(f"invalid image size {(w, h)}: {annotation_path}")
    return w, h


def content_layout(tokenizer, text: str, text_len: int,
                   chat_template=DEFAULT_CHAT_TEMPLATE):
    """渲染 chat 模板并返回 (ids[text_len], content_positions, offsets[content])。

    断言渲染后的 assistant content token 序列与直接 tokenizer 编码（含其默认
    special tokens）前缀逐 token 一致；不一致 fail-closed（避免位置错位）。
    """
    res = render_chat_template(
        tokenizer, caption_chat_messages(str(text), chat_template),
        int(text_len), int(tokenizer.pad_id), chat_template=chat_template)
    ids = [int(x) for x in res["ids"]]
    align = list(res["alignment_mask"])
    content_positions = [i for i, a in enumerate(align) if a]
    content_ids = [ids[i] for i in content_positions]
    hf_tok = getattr(tokenizer, "tok", None)
    if hf_tok is None:
        raise ValueError("grounded_phrase_task requires tokenizer with .tok "
                         "(HF fast tokenizer offsets)")
    enc = hf_tok(str(text), add_special_tokens=True,
                 return_offsets_mapping=True)
    enc_ids = [int(x) for x in enc["input_ids"]]
    offsets = [(int(a), int(b)) for a, b in enc["offset_mapping"]]
    if content_ids != enc_ids[:len(content_ids)]:
        raise ValueError("rendered content tokens do not match tokenizer "
                         "encoding prefix; refusing to build misaligned record")
    return ids, content_positions, offsets[:len(content_positions)]


def phrase_char_span(sentence: str, phrase: dict):
    """把 (first_word_index, phrase text) 转成句内字符 span；非法返回 None。"""
    words = [(m.start(), m.end()) for m in WORD_RE.finditer(sentence)]
    first = int(phrase.get("first_word_index", -1))
    n = len(str(phrase.get("phrase", "")).split())
    if first < 0 or n <= 0 or first + n > len(words):
        return None
    return words[first][0], words[first + n - 1][1]


def positions_for_char_span(offsets, char_span):
    """返回与 char_span 有非空字面重叠的 content token 下标（升序去重）。"""
    cs, ce = int(char_span[0]), int(char_span[1])
    hit = []
    for j, (ts, te) in enumerate(offsets):
        if ts == te == 0:
            continue
        if max(cs, ts) < min(ce, te):
            hit.append(j)
    return sorted(set(hit))


def region_patches_for_phrase(boxes, phrase_id, width, height, image_size,
                              patch):
    """短语全部框映射到 row-major patch 下标（并集，升序）。"""
    cid = str(phrase_id)
    if cid not in boxes:
        return []
    out = set()
    for box in boxes[cid]:
        out.update(box_patches(box, int(width), int(height), int(image_size),
                               int(patch)))
    return sorted(out)


def build_records_for_image(image_id, sentence, phrases, boxes, width, height,
                            tokenizer, *, text_len=DEFAULT_TEXT_LEN,
                            image_size=DEFAULT_IMAGE_SIZE,
                            patch=DEFAULT_PATCH,
                            image_path_template="{images_root}/{image_id}.jpg",
                            images_root="", phrase_policy="first",
                            mask_id=None):
    """为一个 image/sentence 生成 GPT-P 记录列表与跳过计数。

    phrase_policy: "first"（每个 image 取首个合法短语，默认）或 "all"（逐 occurrence）。
    """
    try:
        ids, content_positions, offsets = content_layout(
            tokenizer, sentence, text_len)
    except ValueError as exc:
        return [], {"layout_error": 1, "layout_error_msg": str(exc)}
    mask = int(tokenizer.mask_id if mask_id is None else mask_id)
    grid = int(image_size) // int(patch)
    max_patch = grid * grid
    records, skipped = [], {}
    for occ, phrase in enumerate(phrases):
        cid = str(phrase.get("phrase_id"))
        if cid not in boxes:
            skipped["no_boxes"] = skipped.get("no_boxes", 0) + 1
            continue
        cspan = phrase_char_span(sentence, phrase)
        if cspan is None:
            skipped["invalid_span"] = skipped.get("invalid_span", 0) + 1
            continue
        local = positions_for_char_span(offsets, cspan)
        if not local:
            skipped["no_tokens"] = skipped.get("no_tokens", 0) + 1
            continue
        target_positions = sorted(content_positions[j] for j in local)
        region_patches = region_patches_for_phrase(
            boxes, cid, width, height, image_size, patch)
        if not region_patches:
            skipped["empty_region"] = skipped.get("empty_region", 0) + 1
            continue
        if any(p < 0 or p >= max_patch for p in region_patches):
            skipped["region_out_of_grid"] = skipped.get(
                "region_out_of_grid", 0) + 1
            continue
        query = list(ids)
        for p in target_positions:
            query[p] = mask
        tgt_set = set(target_positions)
        other = [p for p in content_positions if p not in tgt_set]
        rec = {
            "id": f"gpt::{image_id}::{occ}",
            "task": TASK_NAME,
            "task_schema": TASK_SCHEMA,
            "image_index": str(image_id),
            "image_id": str(image_id),
            "image_path": image_path_template.format(
                images_root=str(images_root), image_id=str(image_id)),
            "caption": sentence,
            "tokens": ids,
            "query_tokens": query,
            "target_positions": target_positions,
            "spans": [
                {"role": "source_decidable",
                 "positions": target_positions, "grounded": True,
                 "evidence": "flickr_entities_phrase",
                 "phrase": str(phrase.get("phrase", "")),
                 "chain_id": cid,
                 "phrase_type": list(phrase.get("phrase_type", [])),
                 "region_patch_indices": region_patches},
                {"role": "query_context", "positions": other,
                 "grounded": True, "evidence": "flickr_entities_sentence"},
            ],
            "region_patch_indices": region_patches,
            "phrase": str(phrase.get("phrase", "")),
            "chain_id": cid,
            "phrase_type": list(phrase.get("phrase_type", [])),
            "occurrence_index": int(occ),
            "n_target_tokens": len(target_positions),
            "n_region_patches": len(region_patches),
            "image_size_hw": [int(width), int(height)],
            "patch_grid": [int(grid), int(grid)],
            "patch_pixels": int(patch),
        }
        records.append(rec)
        if phrase_policy == "first":
            break
    return records, skipped


def list_entity_ids(entities_root, split="train"):
    """确定性 image id 列表：优先官方 split 列表（train.txt），排序后返回。"""
    root = Path(entities_root)
    sp = root / f"{split}.txt"
    if sp.exists():
        ids = [x.strip() for x in sp.read_text().splitlines() if x.strip()]
    else:
        ids = [p.stem for p in (root / "Sentences").glob("*.txt")]
    ann = {p.stem for p in (root / "Annotations").glob("*.xml")}
    sent = {p.stem for p in (root / "Sentences").glob("*.txt")}
    return sorted(i for i in set(ids) if i in ann and i in sent)


def build_manifest(entities_root, images_root, tokenizer, *, split="train",
                   max_records=256, text_len=DEFAULT_TEXT_LEN,
                   image_size=DEFAULT_IMAGE_SIZE, patch=DEFAULT_PATCH,
                   phrase_policy="first", image_ids=None, mask_id=None,
                   image_path_template="{images_root}/{image_id}.jpg"):
    """构造 GPT-P manifest 记录（确定性顺序；达到 max_records 即停止）。"""
    root = Path(entities_root)
    ids = list(image_ids) if image_ids is not None else list_entity_ids(
        root, split=split)
    records, skipped_total = [], {}
    n_scan = 0
    for image_id in ids:
        if max_records and len(records) >= int(max_records):
            break
        n_scan += 1
        try:
            sentences = read_sentences(root / "Sentences" / f"{image_id}.txt")
            if not sentences:
                skipped_total["no_sentence"] = skipped_total.get("no_sentence", 0) + 1
                continue
            boxes = read_boxes(root / "Annotations" / f"{image_id}.xml")
            width, height = read_xml_size(root / "Annotations" / f"{image_id}.xml")
        except (OSError, ValueError, ET.ParseError, IndexError):
            skipped_total["read_error"] = skipped_total.get("read_error", 0) + 1
            continue
        recs, sk = build_records_for_image(
            image_id, sentences[0]["sentence"], sentences[0]["phrases"], boxes,
            width, height, tokenizer, text_len=text_len, image_size=image_size,
            patch=patch, image_path_template=image_path_template,
            images_root=str(images_root), phrase_policy=phrase_policy,
            mask_id=mask_id)
        for k, v in sk.items():
            if k == "layout_error_msg":
                skipped_total.setdefault("layout_error", 0)
                continue
            skipped_total[k] = skipped_total.get(k, 0) + int(v)
        if not recs:
            skipped_total["no_valid_phrase"] = skipped_total.get("no_valid_phrase", 0) + 1
            continue
        room = (int(max_records) - len(records)) if max_records else len(recs)
        records.extend(recs[:room])
    stats = {"n_scanned_images": n_scan, "n_records": len(records),
             "skipped": skipped_total, "split": split,
             "phrase_policy": phrase_policy}
    return records, stats


def _stub_tokenizer():
    """用于 self_test 的离线最小 tokenizer（无 HF 依赖）。"""
    class _Tok:
        def __init__(self):
            self.pad_id = 0
            self.mask_id = 4
            self.vocab_size = 1000

        def encode_unpadded(self, text, add_special_tokens=None):
            return self.tok(text)["input_ids"]

        def encode(self, text, length):
            ids = self.encode_unpadded(text)[:length]
            return ids + [self.pad_id] * (length - len(ids))

        def tok(self, text, add_special_tokens=True,
                return_offsets_mapping=False):
            ids, offs = [], []
            for m in WORD_RE.finditer(str(text)):
                ids.append(sum(ord(c) for c in m.group(0)) % 900 + 5)
                offs.append((m.start(), m.end()))
            out = {"input_ids": ids}
            if return_offsets_mapping:
                out["offset_mapping"] = offs
            return out
    return _Tok()


def self_test():
    """离线自测：构造临时 Entities 文件并校验记录不变量。"""
    tok = _stub_tokenizer()
    with tempfile.TemporaryDirectory() as td:
        root = Path(td) / "entities"
        (root / "Sentences").mkdir(parents=True)
        (root / "Annotations").mkdir(parents=True)
        (root / "train.txt").write_text("100\n200\n", encoding="utf-8")
        (root / "Sentences" / "100.txt").write_text(
            "A [/EN#X/a red square] near a [/EN#Y/blue circle] .\n",
            encoding="utf-8")
        (root / "Sentences" / "200.txt").write_text(
            "No annotation phrase here .\n", encoding="utf-8")
        for iid in ("100", "200"):
            (root / "Annotations" / f"{iid}.xml").write_text(
                "<annotation><size><width>400</width><height>300</height></size>"
                "<object><name>X</name><bndbox><xmin>10</xmin><ymin>20</ymin>"
                "<xmax>110</xmax><ymax>120</ymax></bndbox></object>"
                "<object><name>Y</name><bndbox><xmin>200</xmin><ymin>150</ymin>"
                "<xmax>300</xmax><ymax>250</ymax></bndbox></object>"
                "</annotation>", encoding="utf-8")
        recs, stats = build_manifest(root, "/imgs", tok, max_records=8)
        assert len(recs) == 1, (len(recs), stats)
        r = recs[0]
        assert r["id"] == "gpt::100::0"
        assert len(r["tokens"]) == DEFAULT_TEXT_LEN == len(r["query_tokens"])
        assert r["target_positions"]
        assert all(r["query_tokens"][p] == tok.mask_id
                   for p in r["target_positions"])
        assert all(r["tokens"][p] != tok.mask_id
                   for p in r["target_positions"])
        masked_elsewhere = [
            i for i in range(DEFAULT_TEXT_LEN)
            if r["query_tokens"][i] == tok.mask_id
            and i not in set(r["target_positions"])]
        assert not masked_elsewhere, masked_elsewhere
        assert r["region_patch_indices"]
        assert all(0 <= p < 16 * 16 for p in r["region_patch_indices"])
        assert r["image_path"] == "/imgs/100.jpg"
        roles = {s["role"]: s for s in r["spans"]}
        assert roles["source_decidable"]["positions"] == r["target_positions"]
        assert roles["source_decidable"]["region_patch_indices"] == \
            r["region_patch_indices"]
        assert stats["skipped"].get("no_valid_phrase", 0) == 1
        # phrase_policy="all" 逐 occurrence 展开
        recs_all, _ = build_manifest(root, "/imgs", tok, max_records=8,
                                     phrase_policy="all")
        assert len(recs_all) == 2, [x["id"] for x in recs_all]
        assert recs_all[0]["phrase"] != recs_all[1]["phrase"]
    return {"ok": True, "schema": TASK_SCHEMA}


def _main():
    ap = argparse.ArgumentParser(description=__doc__)
    sub = ap.add_subparsers(dest="cmd", required=True)
    b = sub.add_parser("build", help="build GPT-P manifest jsonl")
    b.add_argument("--entities-root", required=True)
    b.add_argument("--images-root", required=True)
    b.add_argument("--out", required=True)
    b.add_argument("--max-records", type=int, default=256)
    b.add_argument("--text-len", type=int, default=DEFAULT_TEXT_LEN)
    b.add_argument("--image-size", type=int, default=DEFAULT_IMAGE_SIZE)
    b.add_argument("--patch", type=int, default=DEFAULT_PATCH)
    b.add_argument("--phrase-policy", choices=("first", "all"), default="first")
    b.add_argument("--tokenizer-model",
                   default="google/siglip2-base-patch16-224")
    sub.add_parser("self-test", help="offline invariant self-test")
    args = ap.parse_args()
    if args.cmd == "self-test":
        print(json.dumps(self_test(), ensure_ascii=False))
        return
    from data_prepare.hf_datasets import SigLIPTokenizer
    tok = SigLIPTokenizer(args.tokenizer_model, mask_id=4)
    recs, stats = build_manifest(
        args.entities_root, args.images_root, tok,
        max_records=args.max_records, text_len=args.text_len,
        image_size=args.image_size, patch=args.patch,
        phrase_policy=args.phrase_policy)
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", encoding="utf-8") as f:
        for r in recs:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    meta = {"schema": TASK_SCHEMA, "out": str(out),
            "out_sha256": sha256_file(out), "n_records": len(recs),
            "stats": stats,
            "tokenizer_model": args.tokenizer_model,
            "text_len": int(args.text_len),
            "image_size": int(args.image_size), "patch": int(args.patch)}
    meta_p = out.with_suffix(".meta.json")
    meta_p.write_text(json.dumps(meta, ensure_ascii=False, indent=2) + "\n",
                      encoding="utf-8")
    print(json.dumps(meta, ensure_ascii=False))


if __name__ == "__main__":
    _main()
