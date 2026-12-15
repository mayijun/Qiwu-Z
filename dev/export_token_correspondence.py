#!/usr/bin/env python
r"""逐 token 对应 blob 导出：学生 token Z + 教师 SigLIP token + 词序号（§2.2.116）。

``dev/probe_token_correspondence.py`` 只消费 blob，本文件负责把 blob 造出来。
两种模型、三种样本源，全部由参数给出，不写死任何 run：

- 学生侧：ckpt 的 ``image_online`` / ``text_online`` 输出 ``[N,P,d]`` / ``[N,L,d]``
  与 valid mask；文本 id 直接走训练用的 tokenizer 路径（``tok.encode``），
  词序号由同一句子的字符 offset 落到空白词轴。
- 教师侧：冻结 SigLIP（``AutoModel`` 的 ``vision_model`` / ``text_model``）
  的 ``last_hidden_state``，同一句子用教师自己的 tokenizer 生成偏移与词序号。

词轴口径（与 ``data_prepare/flickr_entities.py`` 的 ``first_word_index`` 一致）：
空白切分 ``sentence.split()``，第 k 个词即词序号 k；标点/特殊 token 记 ``-1``。
两侧各自从同一句子算词序号，**不做跨侧 token 下标对齐**（§2.2.116 禁止）。

三种样本源：

- ``--source manifest --data-config <manifest.json>``：``mixture_iterator`` 的
  eval/train 流（``--rows/--skip/--seed/--shuffle-buffer``），caption 由 tokenizer
  解码得到；词序号要求"解码→重编码"能逐 id 复原，否则该样本退化为无词序号。
- ``--source eval-pt --eval-pt <eval_fixed.pt>``：复用 ``dev/export_eval_set.py``
  的固定 eval 抽样（图像 uint8、文本 id、caption 全在同一文件），保证跨脚本看到
  完全相同的行。同样要求解码→重编码可复原，否则不给词序号。
- ``--source pairs --pairs-jsonl <pairs.jsonl> --images-root <dir>``：C192
  ``c192-opposite-pair/v1`` 校准集（每行 p/q 短语 + 像素框 + 原图尺寸）。此时
  样本顺序即 jsonl 顺序，并写出 L2 需要的 boxes JSON（词 span + 归一化框）。

只读：加载模型做前向、写 ``--student-out`` / ``--teacher-out`` / ``--boxes-out``，
不训练、不改 ckpt、不写训练状态。

用法::

  python dev/export_token_correspondence.py --source eval-pt \
    --ckpt /root/autodl-tmp/jepa_c365/s200.pt \
    --eval-pt /root/tf-logs/eval_fixed_1024.pt \
    --rows 128 --student-out /root/jepa_scratch/tok_student.pt \
    --teacher-out /root/jepa_scratch/tok_teacher.pt

  python dev/export_token_correspondence.py --source pairs \
    --ckpt /root/autodl-tmp/jepa_c365/s200.pt \
    --pairs-jsonl data/opposite_region_v1/dataset/train120/pairs.jsonl \
    --images-root /root/autodl-tmp/flickr30k-images --rows 120 \
    --student-out /root/jepa_scratch/cal_student.pt \
    --teacher-out /root/jepa_scratch/cal_teacher.pt \
    --boxes-out /root/jepa_scratch/cal_boxes.json
"""
from __future__ import annotations

import argparse
import bisect
import hashlib
import json
import re
import sys
from pathlib import Path

import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from data_prepare.hf_datasets import image_transform, mixture_iterator  # noqa: E402
from dev.common.ckpt import build_model, load_blob  # noqa: E402


def parse_args(argv=None):
    p = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--source", choices=["manifest", "eval-pt", "pairs"],
                   required=True)
    p.add_argument("--ckpt", required=True, help="学生 JEPA checkpoint")
    p.add_argument("--data-config", help="manifest JSON（--source manifest）")
    p.add_argument("--split", default="eval", help="manifest 里取哪个 split")
    p.add_argument("--eval-pt", help="dev/export_eval_set.py 产物（--source eval-pt）")
    p.add_argument("--pairs-jsonl", help="C192 pairs.jsonl（--source pairs）")
    p.add_argument("--images-root", help="原图目录：<root>/<image_id>.jpg（--source pairs）")

    p.add_argument("--rows", type=int, default=128, help="导出样本上限")
    p.add_argument("--skip", type=int, default=0)
    p.add_argument("--seed", type=int, default=123)
    p.add_argument("--shuffle-buffer", type=int, default=0,
                   help="manifest 流洗牌缓冲；0=固定顺序")
    p.add_argument("--device", default="cuda")
    p.add_argument("--student-batch", type=int, default=8)
    p.add_argument("--student-layers", default="final",
                   help="逗号分隔的学生读出层：final/head/prehead；prehead 是 head 的实际输入（含 head_norm）")
    p.add_argument("--teacher-batch", type=int, default=8)
    p.add_argument("--image-size", type=int, default=0,
                   help="0=用 ckpt cfg.image_size")
    p.add_argument("--text-max-len", type=int, default=0,
                   help="0=用 ckpt cfg.text_len")

    p.add_argument("--teacher-model", default="",
                   help="SigLIP 模型 id；空=用 cfg.siglip2_model（要求两侧同一模型）")
    p.add_argument("--teacher-image-size", type=int, default=224,
                   help="教师图像边长（224/patch16 → 14×14 网格）")
    p.add_argument("--teacher-text-len", type=int, default=0,
                   help="0=用教师 config.max_position_embeddings")
    p.add_argument("--skip-teacher", action="store_true",
                   help="只导出学生侧（L0 分布级不需要教师）")
    p.add_argument("--teacher-attention-out", default="",
                   help="可选：导出教师 pooler 的 probe→patch attention（选择先验，不是 caption 真值）")

    p.add_argument("--student-out", required=True)
    p.add_argument("--teacher-out", default="", help="空=学生输出名加 _teacher")
    p.add_argument("--boxes-out", default="",
                   help="L2 弱真值框；空=pairs 源时用学生输出名加 _boxes.json")
    p.add_argument("--no-sidecar", action="store_true",
                   help="不写同名 .json 摘要")
    return p.parse_args(argv)


# ---------------------------------------------------------------------------
# 词轴：空白词 + 字符偏移
# ---------------------------------------------------------------------------
_WORD_RE = re.compile(r"\S+")


def _word_spans(sentence):
    """空白切分词边界 ``[(start, end)]``，与 ``sentence.split()`` 同序。"""
    return [(m.start(), m.end()) for m in _WORD_RE.finditer(sentence)]


def word_ids_from_offsets(sentence, offsets):
    """把每个 token 的 ``(char_start, char_end)`` 落到空白词序号。

    token 首尾的空白先被剥掉（SentencePiece 的 ``▁`` 与 BPE 的前导空格都属于
    词边界而非词内容）；剥完为空（特殊 token / 纯空白）记 ``-1``。token 落在
    词内（起点在词区间内）才编号，跨词 token 只按起点归属——这一步不假设任何
    跨侧对应，只把**同一侧**的 token 归到同一句子的词轴。
    """
    spans = _word_spans(sentence)
    starts = [s for s, _ in spans]
    out = []
    for s, e in offsets:
        s, e = int(s), int(e)
        while s < e and sentence[s].isspace():
            s += 1
        while e > s and sentence[e - 1].isspace():
            e -= 1
        if e <= s:
            out.append(-1)
            continue
        k = bisect.bisect_right(starts, s) - 1
        if k < 0 or s >= spans[k][1]:
            out.append(-1)
            continue
        out.append(k)
    return out


def _fast(hf):
    return hf is not None and bool(getattr(hf, "is_fast", False))


def student_text_ids(tok, sentence, text_len, ids_ref=None):
    """训练路径的定长 id + 词序号；``ids_ref`` 给定时要求逐 id 复原。

    返回 ``(ids, word_ids|None, reason)``。``reason="ok"`` 才算词口径可用；
    ``ids-mismatch`` 表示"解码→重编码"没有复原训练输入，此时不能假装词序号
    有效（宁可退 marginal）。
    """
    pad = int(getattr(tok, "pad_id", 0))
    ids = [int(x) for x in tok.encode(sentence, text_len)]
    ids = (ids + [pad] * int(text_len))[: int(text_len)]
    if ids_ref is not None and [int(x) for x in ids_ref] != ids:
        return ids, None, "wrapper-encode-mismatch"
    hf = getattr(tok, "tok", None)
    if not _fast(hf):
        return ids, None, "no-fast-tokenizer"
    for add_special in (True, False):
        enc = hf(sentence, add_special_tokens=add_special,
                 return_offsets_mapping=True)
        got = list(enc["input_ids"])[: int(text_len)]
        padded = got + [pad] * (int(text_len) - len(got))
        if padded == ids:
            wid = word_ids_from_offsets(sentence, enc["offset_mapping"][: int(text_len)])
            return ids, wid + [-1] * (int(text_len) - len(wid)), "ok"
    return ids, None, "ids-mismatch"


def teacher_text(sentence, hf_tok, text_len):
    """教师侧定长 id + attention mask + 词序号（同一空白词轴）。"""
    pad = int(getattr(hf_tok, "pad_token_id", None) or 0)
    enc = hf_tok(sentence, add_special_tokens=True, truncation=True,
                 max_length=int(text_len), return_offsets_mapping=True)
    got = list(enc["input_ids"])[: int(text_len)]
    ids = got + [pad] * (int(text_len) - len(got))
    wid = word_ids_from_offsets(sentence, enc["offset_mapping"][: int(text_len)])
    wid = wid + [-1] * (int(text_len) - len(wid))
    mask = [i != pad for i in ids]
    return ids, mask, wid


# ---------------------------------------------------------------------------
# 样本源
# ---------------------------------------------------------------------------
def _decode_caption(tok, ids):
    try:
        return str(tok.decode([int(x) for x in ids], skip_special_tokens=True))
    except TypeError:
        return str(tok.decode([int(x) for x in ids]))


def samples_from_manifest(args, cfg, tok):
    manifest = json.loads(Path(args.data_config).read_text(encoding="utf-8"))
    specs = manifest.get(args.split)
    if not specs:
        raise SystemExit(f"manifest 缺少非空 split={args.split!r}")
    stream = mixture_iterator(
        specs, tok, int(tok.pad_id), int(args.text_max_len or cfg.text_len),
        int(args.image_size or cfg.image_size), seed=int(args.seed),
        shuffle_buffer=int(args.shuffle_buffer), augment=False)
    for _ in range(int(args.skip)):
        next(stream)
    out = []
    for _ in range(int(args.rows)):
        im, ids = next(stream)
        im = torch.as_tensor(im).float()
        out.append({
            "image": im,
            "sentence": _decode_caption(tok, ids),
            "text_ids": [int(x) for x in torch.as_tensor(ids).flatten().tolist()],
            "boxes": [],
            "tag": None,
        })
    return out


def samples_from_eval_pt(args, cfg):
    payload = torch.load(args.eval_pt, map_location="cpu", weights_only=False)
    images = payload["images"]
    ids = payload["text_ids"]
    captions = payload.get("captions") or [None] * int(images.size(0))
    lo = int(args.skip)
    hi = min(int(images.size(0)), lo + int(args.rows))
    if hi <= lo:
        raise SystemExit(f"--skip {lo} 超出 eval-pt 行数 {images.size(0)}")
    out = []
    for i in range(lo, hi):
        im = images[i].float()
        # eval-pt 存 uint8 [0,255]；数据集路径下是 [0,1] 浮点。
        if float(im.max()) > 1.5:
            im = im / 255.0
        out.append({
            "image": im,
            "sentence": captions[i] or "",
            "text_ids": [int(x) for x in ids[i].flatten().tolist()],
            "boxes": [],
            "tag": None,
        })
    return out


def _phrase_span(words, phrase, occurrence):
    """短语第 ``occurrence`` 次出现（0-based）的起始词序号；找不到返回 ``-1``。"""
    span = phrase.split()
    if not span:
        return -1
    matches = [i for i in range(len(words) - len(span) + 1)
               if words[i:i + len(span)] == span]
    if not matches:
        return -1
    k = int(occurrence)
    return matches[k] if 0 <= k < len(matches) else (matches[0] if k >= len(matches) else -1)


def samples_from_pairs(args, cfg):
    from PIL import Image

    root = Path(args.images_root)
    missing = 0
    bad_span = 0
    out = []
    with open(args.pairs_jsonl, encoding="utf-8") as handle:
        for line in handle:
            if not line.strip():
                continue
            if len(out) >= int(args.rows):
                break
            pair = json.loads(line)
            image_id = str(pair.get("image_id", ""))
            path = root / f"{image_id}.jpg"
            if not path.exists():
                path = root / image_id
            if not path.exists():
                missing += 1
                continue
            sentence = str(pair["sentence"])
            words = sentence.split()
            size = pair.get("source_image") or {}
            with Image.open(path) as img:
                width = float(size.get("width") or img.size[0])
                height = float(size.get("height") or img.size[1])
                im = image_transform(img.convert("RGB"),
                                     int(args.image_size or cfg.image_size), train=False)
            boxes = []
            for own, other in (("p", "q"), ("q", "p")):
                item = pair.get(own) or {}
                phrase = str(item.get("phrase", ""))
                first = _phrase_span(words, phrase, item.get("occurrence", 0))
                if first < 0:
                    bad_span += 1
                    continue
                box = [float(v) for v in item["box"]]
                box_q = [float(v) for v in (pair.get(other) or {}).get("box", [])] or None
                boxes.append({
                    "first_word": int(first),
                    "n_words": len(phrase.split()),
                    "box": [box[0] / width, box[1] / height,
                            box[2] / width, box[3] / height],
                    "box_q": None if box_q is None else [
                        box_q[0] / width, box_q[1] / height,
                        box_q[2] / width, box_q[3] / height],
                    "phrase": phrase,
                })
            out.append({
                "image": torch.as_tensor(im).float(),
                "sentence": sentence,
                "text_ids": None,
                "boxes": boxes,
                "tag": image_id,
            })
    if not out:
        raise SystemExit(
            f"--pairs-jsonl 没有可用样本（缺图 {missing}）；请检查 --images-root")
    print(json.dumps({"source": "pairs", "kept": len(out), "missing_images": missing,
                      "unmatched_phrases": bad_span}, ensure_ascii=False))
    return out


# ---------------------------------------------------------------------------
# 编码
# ---------------------------------------------------------------------------
def _no_kernel_kwargs():
    """transformers v5 默认走 hub kernel；诊断不需要它且不想依赖网络。"""
    try:
        import inspect

        from transformers import AutoModel  # noqa: F401

        sig = inspect.signature(AutoModel.from_pretrained)
        return {"use_kernels": False} if "use_kernels" in sig.parameters else {}
    except Exception:  # noqa: BLE001 - 探测失败就按无该参数处理
        return {}


def load_teacher(model_name, device):
    from transformers import AutoModel, AutoTokenizer

    kwargs = _no_kernel_kwargs()
    model = AutoModel.from_pretrained(model_name, **kwargs).to(device).eval()
    tok = AutoTokenizer.from_pretrained(model_name)
    for p in model.parameters():
        p.requires_grad_(False)
    return model, tok


def _teacher_vision_inputs(vision, images01, size, device):
    x = F.interpolate(images01.to(device, dtype=torch.float32),
                      size=(int(size), int(size)), mode="bilinear",
                      align_corners=False)
    x = (x - 0.5) / 0.5
    patch_embed = getattr(getattr(vision, "embeddings", None), "patch_embedding", None)
    if not isinstance(patch_embed, torch.nn.Linear):
        return {"pixel_values": x, "interpolate_pos_encoding": True}
    p = int(vision.config.patch_size)
    b, c, h, w = x.shape
    gh, gw = h // p, w // p
    patches = x.reshape(b, c, gh, p, gw, p).permute(0, 2, 4, 3, 5, 1)
    patches = patches.reshape(b, gh * gw, p * p * c)
    return {
        "pixel_values": patches,
        "pixel_attention_mask": torch.ones(b, gh * gw, dtype=torch.long, device=device),
        "spatial_shapes": torch.tensor([gh, gw], dtype=torch.long,
                                       device=device).expand(b, 2),
    }


def encode_student(args, cfg, tok, model, samples, device):
    text_len = int(args.text_max_len or cfg.text_len)
    pad = int(tok.pad_id)
    images = torch.stack([s["image"] for s in samples]).to(device)
    ids = torch.tensor([[int(x) for x in s["text_ids"]] for s in samples],
                       dtype=torch.long, device=device)
    layers = [x.strip() for x in str(getattr(args, "student_layers", "final")).split(",") if x.strip()]
    allowed = {"embed", "frontend_norm", "prehead", "head", "final"}
    unknown = sorted(set(layers) - allowed)
    if unknown or not layers:
        raise ValueError(f"unknown student layers {unknown}; allowed={sorted(allowed)}")
    outs = {"image_mask": [], "text_mask": []}
    for layer in layers:
        outs[f"image_{layer}"] = []
        outs[f"text_{layer}"] = []
    bs = max(1, int(args.student_batch))

    def _tensor(value):
        if isinstance(value, (tuple, list)):
            value = value[0]
        if not torch.is_tensor(value):
            raise TypeError(f"expected tensor activation, got {type(value)}")
        return value

    with torch.no_grad():
        for i in range(0, len(samples), bs):
            captures = {m: {} for m in ("image", "text")}
            handles = []
            for modality in ("image", "text"):
                enc = getattr(model, f"{modality}_online")

                def _save(name, key, pre=False):
                    def _hook(module, inp, out=None):
                        value = inp[0] if pre else out
                        captures[name][key] = _tensor(value).detach().float().cpu()
                    return _hook

                if "embed" in layers:
                    handles.append(enc.patch_embed.register_forward_hook(_save(modality, "embed")))
                if "frontend_norm" in layers:
                    handles.append(enc.frontend.norm.register_forward_hook(
                        _save(modality, "frontend_norm")))
                if "prehead" in layers:
                    handles.append(enc.head.register_forward_pre_hook(
                        _save(modality, "prehead", pre=True)))
                if "head" in layers:
                    handles.append(enc.head.register_forward_hook(_save(modality, "head")))
            try:
                iz, iv = model.image_online(images[i:i + bs])
                tz, tv = model.text_online(ids[i:i + bs], pad_id=pad)
            finally:
                for handle in handles:
                    handle.remove()
            finals = {"image": iz, "text": tz}
            outs["image_mask"].append(iv.detach().bool().cpu())
            outs["text_mask"].append(tv.detach().bool().cpu())
            for modality in ("image", "text"):
                for layer in layers:
                    value = finals[modality] if layer == "final" else captures[modality][layer]
                    outs[f"{modality}_{layer}"].append(value.detach().float().cpu())
    blob = {
        "image_mask": torch.cat(outs["image_mask"], dim=0),
        "text_mask": torch.cat(outs["text_mask"], dim=0),
        "student_layers": layers,
    }
    for layer in layers:
        image = torch.cat(outs[f"image_{layer}"], dim=0)
        text = torch.cat(outs[f"text_{layer}"], dim=0)
        blob[f"image_{layer}"] = image
        blob[f"text_{layer}"] = text
        if layer == "final":
            # Backward-compatible default keys consumed by L0/L1.
            blob["image_tokens"] = image
            blob["text_tokens"] = text
    wid = [s.get("student_word_ids") for s in samples]
    blob["student_word_ids"] = (
        torch.tensor(wid, dtype=torch.long)
        if wid and all(w is not None for w in wid)
        and all(len(w) == text_len for w in wid) else None)
    return blob


def encode_teacher(args, teacher, hf_tok, samples, cfg, device, want_attention=False):
    text_len = int(args.teacher_text_len) or int(
        getattr(teacher.text_model.config, "max_position_embeddings", 64) or 64)
    vision = teacher.vision_model
    ims, ims_mask, txts, txts_mask, wid = [], [], [], [], []
    attn_chunks = []
    attn_mod = getattr(getattr(vision, "head", None), "attention", None)
    orig_attn_forward = None
    if want_attention:
        if not isinstance(attn_mod, torch.nn.MultiheadAttention):
            raise SystemExit(
                "教师没有可捕获的 MultiheadAttention pooler；"
                "请去掉 --teacher-attention-out 或换教师")
        orig_attn_forward = attn_mod.forward

        def _forward_with_weights(query, key, value, *a, **kw):
            kw.pop("need_weights", None)
            kw.pop("average_attn_weights", None)
            out, w = orig_attn_forward(
                query, key, value, *a, need_weights=True,
                average_attn_weights=True, **kw)
            attn_chunks.append(w.detach().float().cpu()[:, 0, :])
            return out

        attn_mod.forward = _forward_with_weights
    bs = max(1, int(args.teacher_batch))
    try:
        for i in range(0, len(samples), bs):
            chunk = samples[i:i + bs]
            pixels = torch.stack([s["image"] for s in chunk])
            vin = _teacher_vision_inputs(vision, pixels, args.teacher_image_size, device)
            with torch.no_grad():
                vout = vision(**vin).last_hidden_state  # [b, P, dt]
            ids, masks, words = [], [], []
            for s in chunk:
                a, b, c = teacher_text(s["sentence"], hf_tok, text_len)
                ids.append(a)
                masks.append(b)
                words.append(c)
            ids_t = torch.tensor(ids, dtype=torch.long, device=device)
            mask_t = torch.tensor(masks, dtype=torch.bool, device=device)
            with torch.no_grad():
                tout = teacher.text_model(input_ids=ids_t, attention_mask=mask_t)
            ims.append(vout.detach().float().cpu())
            ims_mask.append(torch.ones(vout.shape[:2], dtype=torch.bool))
            txts.append(tout.last_hidden_state.detach().float().cpu())
            txts_mask.append(mask_t.cpu())
            wid.extend(words)
    finally:
        if orig_attn_forward is not None:
            attn_mod.forward = orig_attn_forward
    blob = {
        "teacher_image_tokens": torch.cat(ims, dim=0),
        "teacher_image_mask": torch.cat(ims_mask, dim=0),
        "teacher_text_tokens": torch.cat(txts, dim=0),
        "teacher_text_mask": torch.cat(txts_mask, dim=0),
        "teacher_word_ids": torch.tensor(wid, dtype=torch.long),
    }
    if want_attention:
        blob["teacher_image_pool_attention"] = torch.cat(attn_chunks, dim=0)
    return blob



# ---------------------------------------------------------------------------
# 输出
# ---------------------------------------------------------------------------
def _sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _save(payload, path):
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = str(out) + ".tmp"
    torch.save(payload, tmp)
    Path(tmp).replace(out)
    return out


def _word_width(word_ids):
    """两侧共用的词轴宽度：``max(id)+1``（``-1`` 不计）。"""
    top = -1
    for ids in word_ids:
        if ids is None:
            continue
        for v in ids:
            if int(v) > top:
                top = int(v)
    return top + 1 if top >= 0 else 0


def build_boxes(samples, teacher_word_ids, teacher_text_mask):
    """词 span → 归一化框，且只保留落在**教师词轴**内的条目。

    教师文本塔按自身长度截断，截断掉的词在该样本上不可观测，保留它们只会让
    L2 直接报越界错误；这里按"教师该样本实际出现的词序号上界"丢弃，并回报
    数量，属于纯截断过滤、不改语义。
    """
    entries = []
    dropped = 0
    for i, s in enumerate(samples):
        if teacher_word_ids is None:
            break
        ids = teacher_word_ids[i]
        keep = teacher_text_mask[i].bool() if teacher_text_mask is not None else None
        top = -1
        for k, v in enumerate(ids.tolist()):
            if keep is not None and not bool(keep[k]):
                continue
            if int(v) > top:
                top = int(v)
        for b in s.get("boxes") or []:
            ws = int(b["first_word"])
            we = ws + int(b["n_words"])
            if ws < 0 or we <= ws or we - 1 > top:
                dropped += 1
                continue
            entries.append({
                "sample": int(i), "word_start": ws, "word_end": we,
                "box": [float(v) for v in b["box"]],
                "box_q": None if b.get("box_q") is None
                else [float(v) for v in b["box_q"]],
                "phrase": b.get("phrase"),
                "tag": s.get("tag"),
            })
    for e in entries:
        if e["box_q"] is None:
            e.pop("box_q")
    return entries, dropped


def main(argv=None):
    args = parse_args(argv)
    if args.source == "manifest" and not args.data_config:
        raise SystemExit("--source manifest 需要 --data-config")
    if args.source == "eval-pt" and not args.eval_pt:
        raise SystemExit("--source eval-pt 需要 --eval-pt")
    if args.source == "pairs" and not (args.pairs_jsonl and args.images_root):
        raise SystemExit("--source pairs 需要 --pairs-jsonl 与 --images-root")
    if int(args.rows) < 1:
        raise SystemExit("--rows 必须 >= 1")
    if args.skip_teacher and args.teacher_attention_out:
        raise SystemExit("--teacher-attention-out 需要教师侧；不要同时 --skip-teacher")

    device = torch.device(args.device)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise SystemExit("--device cuda 但 CUDA 不可用")
    blob = load_blob(args.ckpt)
    cfg, tok, model = build_model(blob, torch.device("cpu"), eval_mode=True)
    if tok is None or not hasattr(tok, "pad_id"):
        raise SystemExit("ckpt 缺少可恢复 tokenizer_meta（需要 pad_id）")
    model.to(device).eval()
    text_len = int(args.text_max_len or cfg.text_len)

    if args.source == "manifest":
        samples = samples_from_manifest(args, cfg, tok)
        reason = "manifest"
    elif args.source == "eval-pt":
        samples = samples_from_eval_pt(args, cfg)
        reason = "eval-pt"
    else:
        samples = samples_from_pairs(args, cfg)
        reason = "pairs"

    # 学生文本 id / 词序号；manifest 与 eval-pt 已有训练路径 id，要求能复原。
    if args.source == "pairs":
        for s in samples:
            ids, wid, why = student_text_ids(tok, s["sentence"], text_len)
            s["text_ids"] = ids
            s["student_word_ids"] = wid
            s["word_status"] = why
    else:
        for s in samples:
            ids, wid, why = student_text_ids(
                tok, s["sentence"], text_len, ids_ref=s["text_ids"])
            s["text_ids"] = ids
            s["student_word_ids"] = wid
            s["word_status"] = why

    word_ok = sum(1 for s in samples if s["student_word_ids"] is not None)
    student_blob = encode_student(args, cfg, tok, model, samples, device)
    n_patch = int(student_blob["image_tokens"].size(1))
    grid = int(round(n_patch ** 0.5))
    student_blob["meta"] = {
        "role": "student_token_correspondence",
        "source": reason,
        "ckpt": str(args.ckpt),
        "ckpt_sha256": _sha256(args.ckpt),
        "rows": len(samples),
        "skip": int(args.skip),
        "seed": int(args.seed),
        "image_size": int(args.image_size or cfg.image_size),
        "text_len": text_len,
        "patch_grid": [grid, grid],
        "patch_grid_exact_square": grid * grid == n_patch,
        "image_dim": int(student_blob["image_tokens"].size(2)),
        "text_dim": int(student_blob["text_tokens"].size(2)),
        "frame_matches": int(student_blob["image_tokens"].size(2))
        == int(student_blob["text_tokens"].size(2)),
        "tokenizer": type(tok).__name__,
        "word_ids_available": int(word_ok),
        "word_ids_expected": len(samples),
        "word_status_histogram": {
            k: sum(1 for s in samples if s["word_status"] == k)
            for k in sorted({s["word_status"] for s in samples})},
        "captions": [s["sentence"] for s in samples],
        "tags": [s["tag"] for s in samples],
        "boundary": (
            "只读 token blob 导出；词序号只做同侧归属，不建立跨侧 token 对应；"
            "image_dim != text_dim 时 1-cos 代价无定义，L1/L2 不可解。"),
    }
    image_dim = int(student_blob["image_tokens"].size(2))
    text_dim = int(student_blob["text_tokens"].size(2))
    if image_dim != text_dim:
        print(json.dumps({
            "warning": "学生图像/文本 token 维度不同，L1/L2 的 1-cos 代价无定义",
            "image_dim": image_dim,
            "text_dim": text_dim,
        }, ensure_ascii=False))
    student_path = _save(student_blob, args.student_out)

    teacher_path = None
    boxes_path = None
    attention_path = None
    teacher_meta = None
    if not args.skip_teacher:
        teacher_name = args.teacher_model or str(
            getattr(cfg, "siglip2_model", "") or "")
        if not teacher_name:
            raise SystemExit("无法确定教师模型：请显式给 --teacher-model")
        teacher, hf_tok = load_teacher(teacher_name, device)
        teacher_blob = encode_teacher(
            args, teacher, hf_tok, samples, cfg, device,
            want_attention=bool(args.teacher_attention_out))
        tp = int(teacher_blob["teacher_image_tokens"].size(1))
        tg = int(round(tp ** 0.5))
        teacher_blob["meta"] = {
            "role": "teacher_token_correspondence",
            "model": teacher_name,
            "rows": len(samples),
            "teacher_grid": [tg, tg],
            "teacher_grid_exact_square": tg * tg == tp,
            "teacher_image_dim": int(teacher_blob["teacher_image_tokens"].size(2)),
            "teacher_text_dim": int(teacher_blob["teacher_text_tokens"].size(2)),
            "teacher_image_size": int(args.teacher_image_size),
            "teacher_text_len": int(teacher_blob["teacher_text_tokens"].size(1)),
            "captions": [s["sentence"] for s in samples],
            "tags": [s["tag"] for s in samples],
            "boundary": (
                "冻结教师 token 特征；绝对精度受教师自身 token 级跨模态对齐上限"
                "约束，只作为口径锚点，不是语义真值。"),
        }
        teacher_meta = teacher_blob["meta"]
        teacher_path = _save(
            teacher_blob,
            args.teacher_out or str(_student_stem(args.student_out)) + "_teacher.pt")

        if "teacher_image_pool_attention" in teacher_blob:
            attention_path = _save({
                "teacher_image_pool_attention":
                    teacher_blob["teacher_image_pool_attention"],
                "meta": {
                    "role": "teacher_image_pool_attention",
                    "model": teacher_name,
                    "rows": len(samples),
                    "grid": [tg, tg],
                    "source": (
                        "SiglipMultiheadAttentionPoolingHead.attention 的 "
                        "probe→patch 权重，按头平均；不是 caption 真值。"),
                    "captions": [s["sentence"] for s in samples],
                    "boundary": (
                        "只作 focus 选择先验；需重采样到学生网格，"
                        "不得当作语义对应或训练标签。"),
                },
            }, args.teacher_attention_out)

        if any(s.get("boxes") for s in samples):
            entries, dropped = build_boxes(
                samples, teacher_blob["teacher_word_ids"],
                teacher_blob["teacher_text_mask"])
            boxes_path = Path(args.boxes_out or
                              str(_student_stem(args.student_out)) + "_boxes.json")
            boxes_path.parent.mkdir(parents=True, exist_ok=True)
            boxes_path.write_text(json.dumps({
                "schema": "jepa.token-correspondence-boxes/v1",
                "entries": entries,
                "dropped_out_of_teacher_axis": int(dropped),
                "word_axis": "空白词（sentence.split()），半开区间 [word_start, word_end)",
                "box_space": "归一化 [x0,y0,x1,y1]（原图像素框 / 宽高）",
            }, ensure_ascii=False, indent=2), encoding="utf-8")
            print(json.dumps({"boxes": str(boxes_path), "entries": len(entries),
                              "dropped_out_of_teacher_axis": int(dropped)},
                             ensure_ascii=False))

    summary = {
        "student_out": str(student_path),
        "student_sha256": _sha256(student_path),
        "teacher_out": None if teacher_path is None else str(teacher_path),
        "teacher_attention_out": (
            None if attention_path is None else str(attention_path)),
        "boxes_out": None if boxes_path is None else str(boxes_path),
        "rows": len(samples),
        "word_ids_available": int(word_ok),
        "student_shapes": {
            "image_tokens": list(student_blob["image_tokens"].shape),
            "text_tokens": list(student_blob["text_tokens"].shape),
        },
    }
    if teacher_meta is not None:
        summary["teacher_shapes"] = {
            "teacher_image_tokens": list(teacher_blob["teacher_image_tokens"].shape),
            "teacher_text_tokens": list(teacher_blob["teacher_text_tokens"].shape),
        }
    if not args.no_sidecar:
        side = _student_stem(args.student_out).with_suffix(".json")
        side.write_text(json.dumps({
            **summary,
            "student_meta": {k: v for k, v in student_blob["meta"].items()
                             if k != "captions"},
            "teacher_meta": None if teacher_meta is None else {
                k: v for k, v in teacher_meta.items() if k != "captions"},
        }, ensure_ascii=False, indent=2), encoding="utf-8")
        summary["sidecar"] = str(side)
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return 0


def _student_stem(path):
    return Path(path).with_suffix("")


if __name__ == "__main__":
    raise SystemExit(main())
