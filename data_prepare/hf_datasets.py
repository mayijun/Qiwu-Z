"""真实图文数据（HuggingFace datasets 流式 + 本地 COCO/parquet + HF tokenizer + PIL）。

数据源 spec（由 data_prepare 生成 manifest）支持三种形式：
- 远程 HF 数据集：`{"name": "wikimedia/wit_base", "config": "", "split": "train", ...}`；
- 本地 parquet 分片：`{"data_files": ["/root/autodl-tmp/.../*.parquet"], ...}`；
- 本地 ImageFolder 目录：`{"type": "imagefolder", "root": ".../train",
  "classes_file": ".../LOC_synset_mapping.txt", "split": "train",
  "holdout": 20, "templates": ["a photo of a {}."]}`（ImageNet-1K 等分类数据集）。

依赖在函数内部惰性导入，故本模块可以安全地被包级 __init__ 引用而不强制安装 datasets。
"""

import queue
import random
import threading

import numpy as np
import torch


def load_hf_tokenizer(name):
    """惰性加载 HF tokenizer。"""
    from transformers import AutoTokenizer

    return AutoTokenizer.from_pretrained(name, trust_remote_code=True)


def ensure_special_tokens(tokenizer):
    """确保存在 pad / mask token，返回 (pad_id, mask_id, vocab_size)。

    不同 tokenizer 对特殊 token 的支持不同（如 gpt2 无 pad/mask），这里统一补齐，
    使 JEPA 掩码与文本 padding 对任意 HF tokenizer 都可用。
    """
    if tokenizer.pad_token is None:
        tokenizer.add_special_tokens({"pad_token": "[PAD]"})
    if tokenizer.mask_token is None:
        tokenizer.add_special_tokens({"mask_token": "[MASK]"})
    return tokenizer.pad_token_id, tokenizer.mask_token_id, len(tokenizer)


class SigLIPTokenizer:
    """SigLIP text tokenizer adapter for the existing training interface.

    Padding id 0 and a dedicated unused/mask slot are explicit configuration:
    SigLIP has no native mask token.  The default mask id is 4 (<mask>), which
    exists in its SentencePiece vocabulary but is not a special HF mask token.
    Changing it changes model inputs and must not be mixed with old checkpoints.
    """

    tokenizer_type = "siglip_text"

    def __init__(self, model="google/siglip2-base-patch16-224", mask_id=4):
        from transformers import AutoTokenizer
        self.model = model
        self.tok = AutoTokenizer.from_pretrained(model)
        self.pad_id = self.tok.pad_token_id
        if self.pad_id is None:
            self.pad_id = 0
        self.eos_id = getattr(self.tok, "eos_token_id", None)
        self.mask_id = int(mask_id)
        self.vocab_size = len(self.tok)

    def encode(self, text, length):
        ids = self.tok.encode(text, add_special_tokens=True)[:length]
        return ids + [self.pad_id] * (length - len(ids))

    def encode_unpadded(self, text):
        return self.tok.encode(text, add_special_tokens=True)

    def decode(self, ids, skip_special_tokens=True):
        keep = [i for i in ids if i not in (self.pad_id, self.mask_id)]
        return self.tok.decode(keep, skip_special_tokens=skip_special_tokens)


class LLaDATokenizer:
    """LLaDA 现成 tokenizer（Qwen2 扩展词表，内置专用 mask token `<|md|>`）。

    对接 CharTokenizer 接口（`pad_id/mask_id/vocab_size/encode/decode`），使 `train.py`
    的 tokenizer 消费路径无需改动即可替换字符级词表（math.md §2.2.7）。词表约 12.6 万，
    复用 LLaDA 的 masked diffusion 词表，避免自建 BPE。
    """

    tokenizer_type = "llada"

    def __init__(self, model="GSAI-ML/LLaDA-8B-Instruct"):
        from transformers import AutoTokenizer

        self.model = model
        self.tok = AutoTokenizer.from_pretrained(model, trust_remote_code=True)
        if self.tok.pad_token is None:            # Qwen2 系兜底：用 eos 作 pad
            self.tok.pad_token = self.tok.eos_token
        if self.tok.mask_token is None:
            # 实测 LLaDA-8B-Instruct 原始 tokenizer 没有 mask_token，词表中已有
            # <|mdm_mask|>=126336；这里沿用历史行为新增 <|md|>=126349，保证旧
            # checkpoint 的掩码协议不变。未来若切换原生 id，必须作为独立配置/迁移。
            self.tok.add_special_tokens({"mask_token": "<|md|>"})
        self.pad_id = self.tok.pad_token_id
        self.mask_id = self.tok.mask_token_id     # 当前 wrapper 实测 126349，不是 126336
        self.vocab_size = len(self.tok)

    def encode(self, text, length):
        ids = self.tok.encode(text, add_special_tokens=False)[:length]
        return ids + [self.pad_id] * (length - len(ids))

    def encode_unpadded(self, text):
        return self.tok.encode(text, add_special_tokens=False)

    def decode(self, ids, skip_special_tokens=True):
        # 兼容 CharTokenizer.decode(ids) 与 HF tokenizer.decode(ids, skip_special_tokens=...) 两种调用。
        keep = [i for i in ids if i not in (self.pad_id, self.mask_id)]
        return self.tok.decode(keep, skip_special_tokens=skip_special_tokens)


def encode_text(tokenizer, text, length, pad_id):
    """把一段文本 tokenize 成固定 length 的 id 序列（截断 + pad）。

    兼容两类接口：CharTokenizer / LLaDATokenizer（`encode(text, length)` 已含截断与 pad），
    以及 HF tokenizer（`encode(text, add_special_tokens=False)` 需手动 pad）。
    """
    if hasattr(tokenizer, "pad_id") and hasattr(tokenizer, "mask_id"):
        return tokenizer.encode(text, length)
    ids = tokenizer.encode(text, add_special_tokens=False)[:length]
    return ids + [pad_id] * (length - len(ids))


def _is_token_separator(separator):
    """caption_separator 是否为整型 token id（特殊 token 边界，非普通分隔字符串）。"""
    return isinstance(separator, int) and not isinstance(separator, bool) and separator >= 0


def encode_text_unpadded(tokenizer, text, max_len=None, pad_id=0):
    """返回单段文本的未 padding token ids（保留 tokenizer 自身的 special 约定）。"""
    if hasattr(tokenizer, "encode_unpadded"):
        ids = list(tokenizer.encode_unpadded(str(text)))
    elif hasattr(tokenizer, "tok") and hasattr(tokenizer.tok, "encode"):
        ids = list(tokenizer.tok.encode(str(text), add_special_tokens=False))
    elif hasattr(tokenizer, "encode"):
        try:
            ids = list(tokenizer.encode(str(text), add_special_tokens=False))
        except TypeError:
            limit = int(max_len or 2048)
            ids = list(tokenizer.encode(str(text), limit))
            while ids and int(ids[-1]) == int(pad_id):
                ids.pop()
    else:
        raise TypeError(f"tokenizer 不支持逐 caption 编码: {type(tokenizer)!r}")
    if max_len is not None:
        ids = ids[:int(max_len)]
    return [int(x) for x in ids]


def encode_caption_concat(tokenizer, raw_text, separator_token_id, text_len, pad_id):
    """逐 caption 编码并用指定 token_id 连接，截断/补齐到 text_len。

    separator_token_id 直接使用 tokenizer 词表中的整型 token id（如 BOS/EOS/自定义分隔 id），
    不依赖特殊 token 名称别名，因而可适配任意 tokenizer；每条 caption 独立 tokenize，
    不会跨 caption 合并 BPE；普通字符串分隔仍走原来的字符串拼接路径。
    """
    if not _is_token_separator(separator_token_id):
        raise ValueError(
            f"caption_separator={separator_token_id!r} 不是合法的非负整型 token_id")
    sep_id = int(separator_token_id)
    if isinstance(raw_text, (list, tuple)):
        captions = [str(x) for x in raw_text if x]
    elif raw_text:
        captions = [str(raw_text)]
    else:
        captions = []
    if not captions:
        return [int(pad_id)] * int(text_len)
    out = []
    for i, cap in enumerate(captions):
        if i > 0:
            if len(out) >= int(text_len):
                break
            out.append(sep_id)
        remain = int(text_len) - len(out)
        if remain <= 0:
            break
        out.extend(encode_text_unpadded(tokenizer, cap, max_len=remain, pad_id=pad_id))
    out = out[:int(text_len)]
    out.extend([int(pad_id)] * (int(text_len) - len(out)))
    return out


def random_resized_crop(pil_img, size, scale=(0.5, 1.0), ratio=(0.75, 1.333),
                        rng=None):
    """随机 resized crop（不依赖 torchvision）。

    good-view 的图像源视图用它制造“不同构图”；目标视图仍用完整 resize。
    ``rng`` 必须是独立 ``random.Random``，避免消费模型/掩码 RNG。裁剪框
    连续 10 次不合法时退回整图 resize，保证尺寸与数值范围不变。
    """
    import math

    img = pil_img.convert("RGB") if hasattr(pil_img, "convert") else pil_img
    rng = rng or random
    w, h = img.size
    area = float(w * h)
    for _ in range(10):
        target = area * rng.uniform(*scale)
        aspect = math.exp(rng.uniform(math.log(ratio[0]), math.log(ratio[1])))
        cw = int(round(math.sqrt(target * aspect)))
        ch = int(round(math.sqrt(target / aspect)))
        if 0 < cw <= w and 0 < ch <= h:
            x0 = rng.randint(0, w - cw)
            y0 = rng.randint(0, h - ch)
            return img.crop((x0, y0, x0 + cw, y0 + ch)).resize((size, size))
    return img.resize((size, size))


def image_transform(pil_img, size, train=True, crop=None):
    """PIL 图像 → [C,H,W] float32 ∈ [0,1]，统一 resize 到 size（不依赖 torchvision）。

    ``crop`` 传入 ``{"scale": (...), "ratio": (...), "rng": Random}`` 时先做
    random resized crop；默认 None 保持原 resize 行为。
    """
    img = pil_img.convert("RGB") if hasattr(pil_img, "convert") else pil_img
    if crop is not None:
        img = random_resized_crop(
            img, size, scale=crop.get("scale", (0.5, 1.0)),
            ratio=crop.get("ratio", (0.75, 1.333)),
            rng=crop.get("rng"))
    else:
        img = img.resize((size, size))
    arr = np.asarray(img, dtype=np.float32) / 255.0
    arr = arr.transpose(2, 0, 1)
    if train and random.random() < 0.5:  # 训练时随机水平翻转做增强。
        arr = arr[:, :, ::-1].copy()
    return torch.from_numpy(arr)


def _first_text(text):
    """兼容 caption 字段为单值 str 或 list[str]（flickr30k / coco 的 caption 是 list）。"""
    if isinstance(text, (list, tuple)):
        return text[0] if text else ""
    return text or ""


def real_batch_iterator(args, tokenizer, pad_id, text_len, image_size,
                        shuffle_buffer=10000, seed=42, require_image_path=False,
                        text_selection="first", caption_separator=" "):
    """返回无限重复的 (image_tensor, text_ids) 生成器，来源是 HF datasets 流式。

    支持两类来源：
    - 远程 HF 数据集：--dataset-name / --dataset-config / --split；
    - 本地 imagefolder：--data-dir（含 metadata.jsonl 的图片目录），供离线快速验证。

    shuffle_buffer>0 时对流做 buffer shuffle（HF `shuffle`），打乱连续同类样本，
    避免 VICReg 方差 / InfoNCE / BYOL 的 batch 统计偏差；buffer 越大越接近全局随机，越耗内存。
    text_selection="concat" 时把每行全部非空 caption 按 caption_separator 拼接。
    """
    from datasets import load_dataset

    if args.data_dir:
        ds = load_dataset("imagefolder", data_dir=args.data_dir, split="train", streaming=True)
    else:
        ds = load_dataset(
            args.dataset_name, args.dataset_config or None, split=args.split, streaming=True
        )
    if require_image_path:
        ds = _cast_raw_image_for_identity(ds, args.image_key)
    if shuffle_buffer > 0:
        ds = ds.shuffle(seed=seed, buffer_size=shuffle_buffer)
    text_rng = random.Random(int(seed) + 104)

    def gen():
        while True:
            for ex in ds:
                raw_img = ex.get(args.image_key)
                raw_text = ex.get(args.text_key)
                encoded = None
                if text_selection == "first":
                    # 保持旧 real_batch_iterator 的 first 语义（含首项为空时直接跳过）。
                    text = _first_text(raw_text)
                elif (text_selection == "concat"
                      and _is_token_separator(caption_separator)):
                    encoded = encode_caption_concat(
                        tokenizer, raw_text, caption_separator, text_len, pad_id)
                    text = "concat" if any(t != pad_id for t in encoded) else ""
                else:
                    text = _select_text(
                        raw_text, text_selection, text_rng,
                        caption_separator=caption_separator)
                if raw_img is None or not text:
                    continue
                _path = _image_identity(ex, raw_img)
                if require_image_path and not _path:
                    raise ValueError("require_image_path=True 但样本缺少可靠图像身份")
                img = _decode_stream_image(
                    raw_img, getattr(ds, "features", {}).get(args.image_key))
                _identity = {"image_path": _path} if _path else None
                yield (image_transform(img, image_size),
                       encoded if encoded is not None
                       else encode_text(tokenizer, text, text_len, pad_id),
                       *([_identity] if _identity else []))

    return gen()


def prefetch_iterator(gen, buffer_size=2):
    """后台线程预取逐样本 ``(image, ids)``，有界队列防止内存无限增长。

    仅用于训练与评估使用不同迭代器的场景；共享同一个 ``gen`` 时不要包装，
    否则后台预取会让评估集偷跑训练样本。生成器异常会在 ``next`` 时原样抛出。
    """
    if buffer_size <= 0:
        return gen
    q = queue.Queue(maxsize=buffer_size)
    sentinel = object()

    def worker():
        try:
            for item in gen:
                q.put((True, item))
        except BaseException as exc:  # 传回训练主线程，避免静默丢数据
            q.put((False, exc))
        finally:
            q.put((True, sentinel))

    thread = threading.Thread(target=worker, name="jepa-data-prefetch", daemon=True)
    thread.start()

    def iterator():
        while True:
            ok, item = q.get()
            if item is sentinel:
                return
            if not ok:
                raise item
            yield item

    return iterator()


def real_batch_fn(gen, batch_size, device, pin_memory=False, non_blocking=False):
    """真实数据：从流式生成器取一批，始终返回 ``(img, txt)``。

    生成器可选 yield 第三项 ``source``。出现来源时，批次的来源 tuple 保存在
    ``fn.last_sources``，供训练循环记录数据占比；不把第三项塞进 batch 返回值，
    从而保持评估、健康检查、flow 与探针的既有二元调用契约。
    """
    def fn():
        imgs, ids, sources, regions, image_paths = [], [], [], [], []
        good_imgs, good_ids, good_distinct = [], [], []
        good_use_img, good_use_txt = [], []
        has_source = None
        has_region = None
        has_good = None
        has_image_path = None
        for _ in range(batch_size):
            try:
                item = next(gen)
            except StopIteration:
                break
            im, tids = item[0], item[1]
            source = None
            region = None
            good = None
            image_path = None
            for extra in item[2:]:
                if isinstance(extra, dict) and "good_view" in extra:
                    good = extra["good_view"]
                elif isinstance(extra, dict) and "groups" in extra:
                    region = extra
                elif isinstance(extra, dict) and "image_path" in extra:
                    image_path = str(extra["image_path"])
                elif isinstance(extra, str):
                    source = extra
            item_has_source = source is not None
            item_has_region = region is not None
            item_has_good = good is not None
            item_has_image_path = image_path is not None
            if has_image_path is None:
                has_image_path = item_has_image_path
            elif item_has_image_path != has_image_path:
                raise ValueError("同一数据流不能混用带图像身份与不带图像身份的样本")
            if has_source is None:
                has_source = item_has_source
            elif item_has_source != has_source:
                raise ValueError("同一数据流不能混用带来源与不带来源的样本")
            if has_region is None:
                has_region = item_has_region
            elif item_has_region != has_region:
                raise ValueError("同一数据流不能混用带区域元数据与不带区域元数据的样本")
            if has_good is None:
                has_good = item_has_good
            elif item_has_good != has_good:
                raise ValueError("同一数据流不能混用带 good-view 与不带 good-view 的样本")
            imgs.append(im)
            ids.append(tids)
            regions.append(region)
            if has_source:
                sources.append(str(source))
            if has_image_path:
                image_paths.append(image_path)
            if has_good:
                good_imgs.append(good["image"])
                good_ids.append(good["text"])
                good_distinct.append(bool(good.get("distinct", False)))
                good_use_img.append(bool(good.get("use_image", True)))
                good_use_txt.append(bool(good.get("use_text", True)))
        if not imgs:
            raise StopIteration("真实数据生成器未产生任何样本")
        images = torch.stack(imgs)
        text = torch.tensor(ids, dtype=torch.long)
        if pin_memory and device.type == "cuda":
            images = images.pin_memory()
            text = text.pin_memory()
        fn.last_sources = tuple(sources) if has_source else None
        fn.last_regions = tuple(regions) if has_region else None
        fn.last_image_paths = tuple(image_paths) if image_paths else None
        if has_good:
            good_images = torch.stack(good_imgs)
            good_text = torch.tensor(good_ids, dtype=torch.long)
            if pin_memory and device.type == "cuda":
                good_images = good_images.pin_memory()
                good_text = good_text.pin_memory()
            fn.last_good_view = {
                "image": good_images.to(device, non_blocking=non_blocking),
                "text": good_text.to(device, non_blocking=non_blocking),
                "distinct": torch.tensor(
                    good_distinct, dtype=torch.bool, device=device),
                "use_image": torch.tensor(
                    good_use_img, dtype=torch.bool, device=device),
                "use_text": torch.tensor(
                    good_use_txt, dtype=torch.bool, device=device),
            }
        else:
            fn.last_good_view = None
        return (images.to(device, non_blocking=non_blocking),
                text.to(device, non_blocking=non_blocking))

    fn.last_sources = None
    fn.last_regions = None
    fn.last_image_paths = None
    fn.last_good_view = None
    return fn


def _ocr_dedup_key(token):
    """C462/C484 audit-compatible key: lowercase NFKD alphanumerics only."""
    import unicodedata
    value = unicodedata.normalize("NFKD", str(token)).lower()
    return "".join(ch for ch in value if ch.isalnum())


def _select_text(text, selection="first", rng=None, text_mode="caption",
                 ocr_separator=" ", ocr_max_tokens=0, ocr_dedup=False,
                 ocr_lowercase=False, caption_separator=" "):
    """Select caption text or join ordered OCR tokens for one sample.

    Caption mode preserves the legacy first/random behavior; ``concat`` joins
    all non-empty captions for the current image with ``caption_separator``,
    supporting an arbitrary number of captions per row.  OCR mode drops
    blank entries and joins them with ``ocr_separator``.  ``ocr_dedup=True``
    removes duplicate NFKD-alphanumeric keys at first occurrence, preserving
    the first spelling and source order.  ``ocr_max_tokens=0`` keeps all
    entries; a positive value truncates after optional dedup and before the
    model-tokenizer truncation.  This is transcription supervision, not OCR
    detection or region alignment.
    """
    if text_mode == "ocr_tokens":
        if isinstance(text, (str, bytes)) or not isinstance(text, (list, tuple)):
            raise ValueError("text_mode=ocr_tokens requires a list/tuple text field")
        tokens = [str(x).strip() for x in text
                  if x is not None and str(x).strip()]
        if ocr_lowercase:
            tokens = [token.lower() for token in tokens]
        if ocr_dedup:
            seen = set()
            unique = []
            for token in tokens:
                key = _ocr_dedup_key(token)
                if not key or key in seen:
                    continue
                seen.add(key)
                unique.append(token)
            tokens = unique
        max_tokens = int(ocr_max_tokens)
        if max_tokens < 0:
            raise ValueError("ocr_max_tokens 必须 >=0（0=不截断）")
        if max_tokens > 0:
            tokens = tokens[:max_tokens]
        return str(ocr_separator).join(tokens)
    if text_mode != "caption":
        raise ValueError(f"unsupported text_mode={text_mode!r}")
    if selection not in ("first", "random", "concat"):
        raise ValueError(f"unsupported text_selection={selection!r}")
    if isinstance(text, (list, tuple)):
        captions = [x for x in text if x]
        if not captions:
            return ""
        if selection == "concat":
            return str(caption_separator).join(str(x) for x in captions)
        if selection == "random":
            if rng is None:
                raise ValueError("random text selection requires a local RNG")
            return rng.choice(captions)
        return captions[0]
    return text or ""


def trim_ids_prefix(ids, target_len, pad_id, eos_id=None, keep_eos=False):
    """按 donor 有效长度确定性裁剪首 caption，其余补 pad。

    这是 ids 级前缀裁剪：不 decode/re-encode，不改写词表。``target_len``
    来自同图随机 caption；若首 caption 本身不更长，则保持原样。
    ``keep_eos=False`` 严格保留前 ``target_len`` 个 id，可能删掉原 EOS；
    ``keep_eos=True`` 仅在确实发生裁剪时保留前 ``target_len-1`` 个 id，
    并把第 ``target_len`` 位写成 EOS，使有效长度不变且句尾特殊 token 不缺失。
    """
    ids = list(ids)
    valid_len = sum(int(t) != int(pad_id) for t in ids)
    if target_len is None or int(target_len) <= 0 or int(target_len) >= valid_len:
        return ids
    keep = int(target_len)
    if keep_eos:
        if eos_id is None:
            raise ValueError("keep_eos trim requires tokenizer.eos_id")
        if keep < 1:
            return ids
        kept = ids[:max(0, keep - 1)] + [int(eos_id)]
    else:
        kept = ids[:keep]
    return kept + [int(pad_id)] * (len(ids) - len(kept))


def _select_two_texts(text, rng, source_first=False):
    """为 good-view 选源 caption A 与目标 caption B；不足两条时回退同一条。

    ``source_first=True`` 用于目标单独消融：A 固定为首 caption，只随机 B，
    从而保持 control 的源文本分布。返回 ``(caption_a, caption_b, distinct)``。
    """
    if isinstance(text, (list, tuple)):
        caps = [x for x in text if x]
        if not caps:
            return "", "", False
        if len(caps) == 1:
            return caps[0], caps[0], False
        if source_first:
            rest = list(range(1, len(caps)))
            rng.shuffle(rest)
            for j in rest:
                if caps[j] != caps[0]:
                    return caps[0], caps[j], True
            return caps[0], caps[rest[0]], False
        for _ in range(4):
            i, j = rng.sample(range(len(caps)), 2)
            if caps[i] != caps[j]:
                return caps[i], caps[j], True
        i, j = rng.sample(range(len(caps)), 2)
        return caps[i], caps[j], False
    value = text or ""
    return value, value, False


def _image_identity(ex, image):
    """Return the original image path/id before HF decoding discards it.

    ``datasets.Image(decode=True)`` returns PIL, and ``PIL.ImageOps.exif_transpose``
    may return a copy without ``filename``.  The raw struct must therefore be read
    before calling ``decode_example``.  Explicit path/id columns take precedence;
    callers requiring identity must reject ``None`` rather than silently colliding.
    """
    for field in ("image_path", "image_id"):
        path = ex.get(field)
        if path is not None and str(path) != "":
            return str(path)
    if isinstance(image, dict):
        for field in ("path", "filename"):
            path = image.get(field)
            if path is not None and str(path) != "":
                return str(path)
    else:
        # Backward compatibility for custom decoders/PIL images that retain
        # their source filename.  HF's EXIF copy may omit it; raw struct is the
        # reliable path when require_image_path=True.
        for field in ("path", "filename"):
            path = getattr(image, field, None)
            if path is not None and str(path) != "":
                return str(path)
    return None


def _decode_stream_image(image, image_feature):
    """Decode a raw HF image struct with the feature's original EXIF/mode rules."""
    if isinstance(image, dict):
        decode = getattr(image_feature, "decode_example", None)
        if decode is None:
            raise ValueError("图像身份流收到 dict，但数据集 Image feature 不支持 decode_example")
        if bool(getattr(image_feature, "decode", True)) is False:
            # Image(decode=False).decode_example deliberately raises; use the
            # same mode/id with decoding enabled for the explicit stream decode.
            from dataclasses import replace
            image_feature = replace(image_feature, decode=True)
        return image_feature.decode_example(image)
    return image


def _cast_raw_image_for_identity(ds, image_key):
    """Keep ``image.path`` available before decoding while preserving Image.mode.

    Even when an explicit identity column exists, retain the raw image struct so
    an empty per-row identity can still fall back to ``image.path``.  Non-HF
    image features are allowed only with an explicit identity column; each row
    is then checked by ``_make_stream`` / ``real_batch_iterator``.
    """
    from dataclasses import replace

    features = getattr(ds, "features", None)
    feature = (features.get(image_key)
               if features is not None and hasattr(features, "get") else None)
    if feature is not None and hasattr(feature, "decode_example"):
        if bool(getattr(feature, "decode", True)) is False:
            return ds
        return ds.cast_column(image_key, replace(feature, decode=False))
    if features is None or _has_explicit_image_identity(ds):
        return ds
    raise ValueError(
        f"require_image_path 需要 HF Image feature，实际 {image_key!r}={feature!r}；"
        "请提供解码前含 path 的 image 结构，或显式 image_path/image_id 列")


def _has_explicit_image_identity(ds):
    features = getattr(ds, "features", None)
    return bool(features is not None and (
        "image_path" in features or "image_id" in features))


def _make_stream(ds, image_key, text_key, tokenizer, pad_id, text_len, image_size,
                 augment=True, text_selection="first", seed=42,
                 good_view=False, good_view_data=True, good_view_target=False,
                 good_view_crop=None, good_view_random_caption=None,
                 crop_scale=(0.5, 1.0), crop_ratio=(0.75, 1.333),
                 text_mode="caption", ocr_separator=" ", ocr_max_tokens=0,
                 ocr_dedup=False, ocr_lowercase=False, caption_separator=" ",
                 require_image_path=False, repeat=True):
    """单个数据集的无限流式生成器：顺序遍历完一轮后自动重头再来。

    ``augment=False`` 关闭随机水平翻转，供只读 checkpoint 探针在不同模型间使用
    完全相同的图像；默认 True 保持训练数据增强行为不变。``text_selection`` 是
    数据 manifest 的显式协议；random 使用独立 RNG，不改变模型初始化/mask RNG。
    ``text_selection="concat"`` 把同一行 caption 字段中的全部非空 caption 按
    ``caption_separator`` 拼成一条文本（支持不定数量，每张图仍只产出一个样本）；
    最终 token 序列仍按既有 ``text_len`` 截断并 padding。

    ``good_view=True`` 时每个样本返回 ``(crop, ids_a, {"good_view": {...}})``：
    ``ids_a`` 是源 caption，extra 里是完整图像 target 与同一图像的另一条
    caption target。``good_view_target=False`` 仅用于数据视图消融：仍返回
    target 供审计，但显式 ``use_image/use_text=False``，训练不得替换目标。
    默认 False，保持既有二元样本契约。
    """
    use_crop = bool(good_view_data if good_view_crop is None else good_view_crop)
    use_random_caption = bool(
        good_view_data if good_view_random_caption is None
        else good_view_random_caption)
    if text_mode not in ("caption", "ocr_tokens"):
        raise ValueError(f"unsupported text_mode={text_mode!r}")
    if text_mode == "ocr_tokens":
        if good_view:
            raise ValueError("text_mode=ocr_tokens 不支持 good_view 双 caption 目标")
        if text_selection != "first":
            raise ValueError("text_mode=ocr_tokens 只支持 text_selection=first")
    if good_view:
        # 即使只做 target-only，也要走该分支生成 B/full；source_first 由
        # use_random_caption=False 保证 A 固定首 caption。
        text_selection = "good_view"
    if text_selection not in (
            "first", "random", "concat", "good_view", "trim_first",
            "trim_first_keep_eos"):
        raise ValueError(f"unsupported text_selection={text_selection!r}")
    text_rng = random.Random(int(seed) + 104)
    image_rng = random.Random(int(seed) + 211)
    _features = getattr(ds, "features", None)
    _image_feature = (_features.get(image_key)
                      if _features is not None and hasattr(_features, "get") else None)

    def gen():
        while True:
            for ex in ds:
                raw_img = ex.get(image_key)
                if raw_img is None:
                    continue
                _image_path = _image_identity(ex, raw_img)
                if require_image_path and not _image_path:
                    raise ValueError(
                        "require_image_path=True 但样本没有显式 image_path/image_id "
                        "或解码前 image.path；不能用 caption 或空字符串代替图像身份")
                img = _decode_stream_image(raw_img, _image_feature)
                _identity_extra = ({"image_path": _image_path}
                                   if _image_path else None)
                if text_selection == "good_view":
                    text_a, text_b, distinct = _select_two_texts(
                        ex.get(text_key), text_rng,
                        source_first=not use_random_caption)
                    if not text_a:
                        continue
                    crop = {"scale": crop_scale, "ratio": crop_ratio,
                            "rng": image_rng} if use_crop else None
                    yield (
                        image_transform(img, image_size, train=augment,
                                        crop=crop),
                        encode_text(tokenizer, text_a, text_len, pad_id),
                        {"good_view": {
                            "image": image_transform(
                                img, image_size, train=False),
                            "text": encode_text(
                                tokenizer, text_b, text_len, pad_id),
                            "distinct": bool(distinct),
                            "use_image": bool(good_view_target),
                            "use_text": bool(good_view_target),
                        }},
                        *([_identity_extra] if _identity_extra else []),
                    )
                elif text_selection in ("trim_first", "trim_first_keep_eos"):
                    caps = [x for x in (ex.get(text_key) or []) if x] \
                        if isinstance(ex.get(text_key), (list, tuple)) \
                        else [ex.get(text_key)]
                    if not caps or not caps[0]:
                        continue
                    first_ids = encode_text(
                        tokenizer, caps[0], text_len, pad_id)
                    # 与 _select_two_texts 相同的 rng.sample 路径，取随机 A
                    # 的有效长度作为目标；不使用 B，也不改变源图。
                    if len(caps) >= 2:
                        i, _j = text_rng.sample(range(len(caps)), 2)
                        donor_ids = encode_text(
                            tokenizer, caps[i], text_len, pad_id)
                        target_len = sum(t != pad_id for t in donor_ids)
                    else:
                        target_len = sum(t != pad_id for t in first_ids)
                    trimmed = trim_ids_prefix(
                        first_ids, target_len, pad_id,
                        eos_id=getattr(tokenizer, "eos_id", None),
                        keep_eos=text_selection == "trim_first_keep_eos")
                    yield (image_transform(img, image_size, train=augment),
                           trimmed, *([_identity_extra] if _identity_extra else []))
                else:
                    if (text_selection == "concat"
                            and _is_token_separator(caption_separator)):
                        encoded = encode_caption_concat(
                            tokenizer, ex.get(text_key), caption_separator,
                            text_len, pad_id)
                        if all(int(token) == int(pad_id) for token in encoded):
                            continue
                    else:
                        text = _select_text(
                            ex.get(text_key), text_selection, text_rng,
                            text_mode=text_mode, ocr_separator=ocr_separator,
                            ocr_max_tokens=ocr_max_tokens, ocr_dedup=ocr_dedup,
                            ocr_lowercase=ocr_lowercase,
                            caption_separator=caption_separator)
                        if not text:
                            continue
                        encoded = encode_text(tokenizer, text, text_len, pad_id)
                        if (text_mode == "ocr_tokens"
                                and all(int(token) == int(pad_id) for token in encoded)):
                            continue
                    yield (image_transform(img, image_size, train=augment),
                           encoded, *([_identity_extra] if _identity_extra else []))
            if not repeat:
                return

    return gen()


_IMG_EXTS = (".jpg", ".jpeg", ".png", ".webp", ".bmp")


def _imagefolder_classes(root):
    import os

    return sorted(
        d for d in os.listdir(root)
        if os.path.isdir(os.path.join(root, d)) and not d.startswith(".")
    )


def _imagefolder_class_names(classes, classes_file):
    """把类别目录名映射为自然语言类名。

    支持两种类别文件：
    - LOC_synset_mapping.txt：每行 `n01440764 tench, Tinca tinca`；
    - 纯类名列表（如 PyTorch imagenet_classes.txt）：行序与排序后的类别目录一一对应。
    找不到时退回目录名（wnid），仍可训练但语义较弱。
    """
    import os
    import re

    names = {}
    if classes_file and os.path.exists(classes_file):
        with open(classes_file, encoding="utf-8") as f:
            lines = [ln.strip() for ln in f if ln.strip()]
        wnid_re = re.compile(r"^(n\d{8})\s+(.+)$")
        matched = [wnid_re.match(ln) for ln in lines]
        if lines and sum(m is not None for m in matched) >= 0.9 * len(lines):
            for m in matched:
                if m:
                    names[m.group(1)] = m.group(2).split(",")[0].strip()
        elif len(lines) == len(classes):
            for cls, ln in zip(classes, lines):
                names[cls] = ln.split(",")[0].strip()
    return {c: names.get(c, c) for c in classes}


def _imagefolder_items(root, split, holdout, seed):
    """收集 (图片路径, 类别目录) 列表；holdout>0 时按类别稳定切出评测集。

    同一 seed + 类别名经 crc32 得到稳定随机序：train 取 [holdout:]，holdout 取 [:holdout]，
    两者严格不相交，且换进程/换机器结果一致。
    """
    import os
    import zlib

    classes = _imagefolder_classes(root)
    items = []
    for cls in classes:
        cls_dir = os.path.join(root, cls)
        files = sorted(
            os.path.join(cls_dir, f) for f in os.listdir(cls_dir)
            if f.lower().endswith(_IMG_EXTS)
        )
        if holdout > 0:
            rng = random.Random(seed + zlib.crc32(cls.encode("utf-8")))
            rng.shuffle(files)
            files = files[:holdout] if split == "holdout" else files[holdout:]
        elif split not in ("train", "all"):
            files = []
        items.extend((p, cls) for p in files)
    return items, classes


def _imagefolder_stream(spec, tokenizer, pad_id, text_len, image_size, seed, ledger=None,
                        augment=True):
    """ImageFolder 目录（ImageNet-1K）的无限流式生成器：类名模板生成文本。

    每个 epoch 打乱全量 (图, 类) 对；训练时随机选 caption 模板增加文本多样性，
    评测时固定第一个模板，保证检索对文本一致。
    """
    from PIL import Image

    split = spec.get("split", "train")
    holdout = int(spec.get("holdout") or 0)
    items, classes = _imagefolder_items(spec["root"], split, holdout, seed)
    if not items:
        raise ValueError(f"ImageFolder 数据为空: {spec['root']} (split={split}, holdout={holdout})")
    names = _imagefolder_class_names(classes, spec.get("classes_file"))
    templates = spec.get("templates") or ["a photo of a {}."]
    rng = random.Random(seed)

    # —— 数据台账（可选）：dataset_id 用于「一轮消费完」时标记 complete ——
    dataset_id = None
    if ledger is not None:
        dataset_id = ledger.dataset_id(
            spec.get("name") or f"imagefolder:{spec['root']}", spec.get("config", ""), split
        )

    def gen():
        while True:
            order = list(range(len(items)))
            rng.shuffle(order)
            for i in order:
                path, cls = items[i]
                tmpl = templates[rng.randrange(len(templates))] if split == "train" else templates[0]
                try:
                    with Image.open(path) as im:
                        tensor = image_transform(
                            im.convert("RGB"), image_size,
                            train=augment and split == "train")
                except (OSError, ValueError):
                    continue
                caption = tmpl.format(names.get(cls, cls))
                yield tensor, encode_text(tokenizer, caption, text_len, pad_id)
            if ledger is not None:
                ledger.mark_dataset_complete(dataset_id)  # 一轮消费完 → 标记该数据集训练完成

    return gen()


def _load_spec_dataset(spec, seed, shuffle_buffer, require_image_path=False):
    """按 spec 加载单个数据集的流式数据集（远程 HF / 本地 parquet）。

    ``spec.shuffle_buffer`` 可覆盖全局值；显式 0 关闭该源的 buffer，避免大图像
    数据源为了混流预读大量样本。未声明时保持全局默认，旧 manifest 不变。
    ``require_image_path`` 在无显式身份列时保留原始 image struct，供 SNG
    image_path 银行使用；默认关闭，不改变旧流的解码路径。
    """
    from datasets import load_dataset

    shuffle_buffer = int(spec.get("shuffle_buffer", shuffle_buffer))
    if shuffle_buffer < 0:
        raise ValueError(f"{spec.get('name', '<unnamed>')} shuffle_buffer 必须 >=0")
    if spec.get("data_files"):
        ds = load_dataset("parquet", data_files=spec["data_files"], split="train", streaming=True)
    else:
        ds = load_dataset(
            spec["name"], spec.get("config") or None,
            split=spec.get("split", "train"), streaming=True,
        )
    rows_file = str(spec.get("rows_file", "") or "")
    if rows_file:
        # JSON list[int] 或 {"rows": [int]}；行号是 parquet 原始 0-based 行号。
        # 过滤发生在 shuffle 之前；shuffle_buffer=0 时保留 allowlist 顺序。
        import json
        from pathlib import Path

        payload = json.loads(Path(rows_file).read_text(encoding="utf-8"))
        rows = payload.get("rows") if isinstance(payload, dict) else payload
        rows = sorted({int(r) for r in rows})
        if not rows or any(r < 0 for r in rows):
            raise ValueError(f"rows_file 必须包含非负行号: {rows_file}")
        wanted = set(rows)
        ds = ds.filter(lambda _row, index: index in wanted, with_indices=True)
    if require_image_path:
        ds = _cast_raw_image_for_identity(ds, spec.get("image_key", "image"))
    if shuffle_buffer > 0:
        ds = ds.shuffle(seed=seed, buffer_size=shuffle_buffer)
    limit = int(spec.get("limit") or 0)
    if limit > 0 and hasattr(ds, "take"):
        ds = ds.take(limit)
    return ds


def mixture_iterator(specs, tokenizer, pad_id, text_len, image_size, seed=42,
                     shuffle_buffer=10000, ledger=None, include_source=False,
                     augment=True, good_view=False, good_view_data=True,
                     good_view_target=False, good_view_crop=None,
                     good_view_random_caption=None, require_image_path=False,
                     repeat=True):
    """多个数据集的加权混合流：每步按 weight 抽样选数据集，再从该数据集取一个样本，无限循环。

    等价于「有放回地按比例混合多个无限数据集」，而非顺序遍历各数据集。每个数据集各自维护
    一个独立流式迭代器，权重决定其被采样的期望比例；同一数据集内部经 buffer shuffle 打乱
    （shuffle_buffer>0 时），跨数据集是随机的——两层随机共同保证 batch 内模态/领域多样性，
    避免对比损失（VICReg/InfoNCE/BYOL）的 batch 统计偏差。

    spec 三种来源：远程 HF（name/config/split）、本地 parquet（data_files）、
    本地 ImageFolder（type="imagefolder" + root，类名模板生成文本）。

    ``include_source=True`` 时 yield ``(image, ids, source_label)``，供训练记录实际
    数据源占比；默认 False，保持评估/探针的二元样本契约。
    """
    if not repeat and len(specs) != 1:
        raise ValueError("repeat=False 只允许单源完整遍历，避免多源耗尽语义歧义")
    rng = random.Random(seed)
    streams, weights, source_labels = [], [], []
    for source_index, spec in enumerate(specs):
        if good_view and spec.get("type") in ("imagefolder", "flickr_entities"):
            raise ValueError(
                "good_view 目前只支持 parquet/HF 图文对，不支持 imagefolder/flickr_entities")
        if require_image_path and spec.get("type") in ("imagefolder", "flickr_entities"):
            raise ValueError(
                "require_image_path 目前只支持通用 HF/parquet 图文流；"
                "imagefolder/flickr_entities 尚未传播解码前身份")
        if spec.get("type") == "imagefolder":
            stream = _imagefolder_stream(spec, tokenizer, pad_id, text_len, image_size, seed,
                                         ledger=ledger, augment=augment)
        elif spec.get("type") == "flickr_entities":
            from data_prepare.flickr_entities import flickr_entities_stream
            stream = flickr_entities_stream(
                spec, tokenizer, pad_id, text_len, image_size, seed=seed,
                shuffle_buffer=shuffle_buffer, augment=augment,
                include_source=include_source,
                include_region=bool(spec.get("include_region", False)))
        else:
            ds = _load_spec_dataset(
                spec, seed, shuffle_buffer,
                require_image_path=require_image_path)
            stream = _make_stream(
                ds, spec.get("image_key", "image"), spec.get("text_key", "text"),
                tokenizer, pad_id, text_len, image_size, augment=augment,
                text_selection=spec.get("text_selection", "first"), seed=seed,
                require_image_path=require_image_path,
                good_view=good_view, good_view_data=good_view_data,
                good_view_target=good_view_target,
                good_view_crop=good_view_crop,
                good_view_random_caption=good_view_random_caption,
                crop_scale=tuple(spec.get("good_view_crop_scale", (0.5, 1.0))),
                crop_ratio=tuple(spec.get("good_view_crop_ratio", (0.75, 1.333))),
                text_mode=spec.get("text_mode", "caption"),
                ocr_separator=spec.get("ocr_separator", " "),
                ocr_max_tokens=int(spec.get("ocr_max_tokens", 0) or 0),
                ocr_dedup=bool(spec.get("ocr_dedup", False)),
                ocr_lowercase=bool(spec.get("ocr_lowercase", False)),
                caption_separator=spec.get("caption_separator", " "),
                repeat=repeat,
            )
        streams.append(stream)
        weights.append(float(spec.get("weight", 1.0)))
        label = str(spec.get("label") or spec.get("name") or spec.get("root")
                     or f"source_{source_index}")
        if spec.get("config"):
            label += f":{spec['config']}"
        source_labels.append(label)

    def gen():
        while True:
            i = rng.choices(range(len(streams)), weights=weights, k=1)[0]
            try:
                item = next(streams[i])
            except StopIteration:
                if not repeat:
                    return
                raise
            image, text_ids = item[0], item[1]
            # flickr_entities may append its metadata after source.  Preserve
            # the legacy 2/3-item contract for all other stream types.
            extra = list(item[2:])
            if include_source:
                yield image, text_ids, source_labels[i], *extra
            elif extra:
                yield image, text_ids, *extra
            else:
                yield image, text_ids

    return gen()
