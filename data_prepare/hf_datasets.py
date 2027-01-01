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

# 默认图文 caption 协议：SigLIP2/Gemma 系特殊 token 的原生 chat template。
# 训练未显式声明 chat_template 时使用；显式传入 chat_template=None 可关闭。
SEGMENT_KIND_IDS = {
    "pad": 0,
    "control": 1,
    "semantic_prompt": 2,
    "format_instruction": 3,
    "tool_schema": 4,
    "content": 5,
    "tool_call": 6,
    "image": 7,
    "tool_result": 8,
    "other": 9,
}
CONDITION_SEGMENT_KINDS = (
    "semantic_prompt", "format_instruction", "tool_schema", "tool_result")

DEFAULT_CHAT_TEMPLATE = {
    "im_start_token": "<start_of_turn>",
    "im_end_token": "<end_of_turn>",
    "image_token": "<image>",
    "role_suffix": "\n",
    "turn_suffix": "\n",
    "align_roles": ["assistant"],
    "include_input_image": True,
    "user_prompt": "Describe this image.",
}


def normalize_caption_spec(spec, *, allow_chat_template=True):
    """补齐默认 caption 协议（concat + chat_template），显式字段优先。"""
    if not isinstance(spec, dict):
        return spec
    out = dict(spec)
    if out.get("text_selection") is None:
        out["text_selection"] = (
            "first" if out.get("text_mode", "caption") == "ocr_tokens" else "concat")
    if out.get("caption_separator") is None:
        out["caption_separator"] = " "
    if (allow_chat_template and "chat_template" not in out
            and out.get("type") not in ("imagefolder", "flickr_entities")
            and out.get("text_mode", "caption") == "caption"
            and out.get("text_selection") not in (
                "good_view", "trim_first", "trim_first_keep_eos")):
        out["chat_template"] = dict(DEFAULT_CHAT_TEMPLATE)
    return out


def normalize_caption_specs(specs, *, allow_chat_template=True):
    """批量应用默认 caption 协议，不修改调用方原始 manifest dict。"""
    return [normalize_caption_spec(s, allow_chat_template=allow_chat_template)
            for s in (specs or ())]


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

    def encode_unpadded(self, text, add_special_tokens=True):
        return self.tok.encode(text, add_special_tokens=add_special_tokens)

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

    def encode_unpadded(self, text, add_special_tokens=False):
        return self.tok.encode(text, add_special_tokens=add_special_tokens)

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
    """caption_separator / wrap token 是否为整型 token id（非普通分隔字符串）。"""
    return isinstance(separator, int) and not isinstance(separator, bool) and separator >= 0


def resolve_semantic_token_ids(tokenizer, manifest_specs=(), pad_id=None, mask_id=None,
                               explicit_special_ids=(), include_ids=()):
    """汇总不参与语义对齐目标的结构/特殊 token id（通用、与具体 tokenizer 解耦）。

    来源并集：
    1. tokenizer 的 all_special_ids 及 bos/eos/sep/cls/pad/mask 属性；
    2. pad_id / mask_id（始终排除，不能被 include_ids 恢复）；
    3. manifest spec 的 wrap/separator 整型 token_id（caption_prefix_token_id、
       caption_suffix_token_id、整型 caption_separator）；
    4. 配置显式传入的 explicit_special_ids。
    include_ids 可把其中某些特殊 id 显式重新视为语义内容（pad/mask 除外）。
    """
    hf_tok = getattr(tokenizer, "tok", None)
    ids = set()
    for value in (getattr(hf_tok, "all_special_ids", []) or []):
        if isinstance(value, int) and not isinstance(value, bool) and value >= 0:
            ids.add(int(value))
    for tok in (hf_tok, tokenizer):
        for attr in ("bos_token_id", "eos_token_id", "sep_token_id",
                     "cls_token_id", "pad_token_id", "mask_token_id"):
            value = getattr(tok, attr, None)
            if isinstance(value, int) and not isinstance(value, bool) and value >= 0:
                ids.add(int(value))
    protected = set()
    for value in (pad_id, mask_id):
        if isinstance(value, int) and not isinstance(value, bool) and value >= 0:
            protected.add(int(value))
    ids.update(protected)
    for spec in (manifest_specs or ()):
        if not isinstance(spec, dict):
            continue
        for key in ("caption_prefix_token_id", "caption_suffix_token_id",
                    "caption_separator"):
            value = spec.get(key)
            if isinstance(value, int) and not isinstance(value, bool) and value >= 0:
                ids.add(int(value))
        chat_spec = spec.get("chat_template")
        if chat_spec:
            if not isinstance(chat_spec, dict):
                chat_spec = {}
            for key in _CHAT_CONTROL_ID_KEYS:
                value = chat_spec.get(key)
                if _valid_token_id(value):
                    ids.add(int(value))
            value_list = chat_spec.get("image_token_ids")
            if isinstance(value_list, (list, tuple)):
                for value in value_list:
                    if _valid_token_id(value):
                        ids.add(int(value))
            # token 名未显式给 id 时也尝试从 tokenizer 解析对应 special id；
            # 解析失败不阻断，实际逐样本 alignment_mask 仍会排除控制 token。
            for token_key, id_key, ids_key, default_token in (
                    ("im_start_token", "im_start_token_id", None, "<|im_start|>"),
                    ("im_end_token", "im_end_token_id", None, "<|im_end|>"),
                    ("image_token", "image_token_id", "image_token_ids", "<image>")):
                token_value = chat_spec.get(token_key, default_token)
                id_value = chat_spec.get(id_key)
                ids_value = chat_spec.get(ids_key) if ids_key else None
                try:
                    _, sid = _chat_control_segment(
                        tokenizer, token_value, id_value, ids_value)
                except Exception:
                    sid = None
                if sid is not None:
                    ids.add(int(sid))
        for key in ("chat_special_token_ids",):
            values = spec.get(key)
            if isinstance(values, (list, tuple)):
                for value in values:
                    if _valid_token_id(value):
                        ids.add(int(value))
    for value in (explicit_special_ids or ()):
        if isinstance(value, int) and not isinstance(value, bool) and value >= 0:
            ids.add(int(value))
    include = set()
    for value in (include_ids or ()):
        if isinstance(value, int) and not isinstance(value, bool) and value >= 0:
            include.add(int(value))
    include -= protected
    ids -= include
    return tuple(sorted(ids))


def encode_text_unpadded(tokenizer, text, max_len=None, pad_id=0, add_special_tokens=None):
    """返回单段文本的未 padding token ids。

    ``add_special_tokens=None`` 保留 tokenizer 自身默认（SigLIP encode 默认带 EOS，
    LLaDA encode 默认不带）；显式 False 时返回裸 caption token（供手工 BOS/EOS 包裹）。
    """
    if hasattr(tokenizer, "encode_unpadded"):
        if add_special_tokens is None:
            ids = list(tokenizer.encode_unpadded(str(text)))
        else:
            try:
                ids = list(tokenizer.encode_unpadded(
                    str(text), add_special_tokens=bool(add_special_tokens)))
            except TypeError:
                ids = list(tokenizer.encode_unpadded(str(text)))
    elif hasattr(tokenizer, "tok") and hasattr(tokenizer.tok, "encode"):
        add = False if add_special_tokens is None else bool(add_special_tokens)
        ids = list(tokenizer.tok.encode(str(text), add_special_tokens=add))
    elif hasattr(tokenizer, "encode"):
        try:
            add = False if add_special_tokens is None else bool(add_special_tokens)
            ids = list(tokenizer.encode(str(text), add_special_tokens=add))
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
    """逐 caption 编码并用指定整型 token_id 连接，截断/补齐到 text_len。

    separator_token_id 直接使用 tokenizer 词表中的整型 token id，不依赖特殊 token 名称别名；
    每条 caption 独立 tokenize，不会跨 caption 合并 BPE；若前一个 token 已是该 id
    （例如 tokenizer 自带 EOS），不重复插入；普通字符串分隔仍走原字符串拼接路径。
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
            if not out or int(out[-1]) != sep_id:
                out.append(sep_id)
        remain = int(text_len) - len(out)
        if remain <= 0:
            break
        out.extend(encode_text_unpadded(tokenizer, cap, max_len=remain, pad_id=pad_id))
    out = out[:int(text_len)]
    out.extend([int(pad_id)] * (int(text_len) - len(out)))
    return out


def encode_caption_wrapped(tokenizer, raw_text, prefix_token_id, suffix_token_id,
                           text_selection, text_len, pad_id):
    """每条 caption 独立编码（裸 token）并包成 <prefix> caption <suffix>。

    prefix/suffix 可为 None（只包一侧）；text_selection 支持 first（只包第一条 caption）
    与 concat（包全部非空 caption）；每张图仍只产出一个样本。截断时优先保留当前 caption
    的包裹边界，若总预算耗尽则丢弃后续 caption；最终统一 pad 到 text_len。
    """
    if prefix_token_id is not None and not _is_token_separator(prefix_token_id):
        raise ValueError(
            f"caption_prefix_token_id={prefix_token_id!r} 不是合法的非负整型 token_id")
    if suffix_token_id is not None and not _is_token_separator(suffix_token_id):
        raise ValueError(
            f"caption_suffix_token_id={suffix_token_id!r} 不是合法的非负整型 token_id")
    wrap = [x for x in (prefix_token_id, suffix_token_id) if x is not None]
    if not wrap:
        raise ValueError("caption wrap 至少需要 prefix_token_id 或 suffix_token_id")
    if text_selection not in ("first", "concat"):
        raise ValueError(
            f"caption wrap 只支持 text_selection=first/concat，收到 {text_selection!r}")
    if text_selection == "first":
        first = _first_text(raw_text)
        captions = [first] if first else []
    elif isinstance(raw_text, (list, tuple)):
        captions = [str(x) for x in raw_text if x]
    elif raw_text:
        captions = [str(raw_text)]
    else:
        captions = []
    if not captions:
        return [int(pad_id)] * int(text_len)
    p_id = None if prefix_token_id is None else int(prefix_token_id)
    s_id = None if suffix_token_id is None else int(suffix_token_id)
    out = []
    for cap in captions:
        overhead = (1 if p_id is not None else 0) + (1 if s_id is not None else 0)
        content_budget = int(text_len) - len(out) - overhead
        if content_budget <= 0:
            break
        if p_id is not None:
            out.append(p_id)
        content = encode_text_unpadded(
            tokenizer, cap, max_len=content_budget, pad_id=pad_id,
            add_special_tokens=False)
        out.extend(content)
        if s_id is not None:
            out.append(s_id)
    out = out[:int(text_len)]
    out.extend([int(pad_id)] * (int(text_len) - len(out)))
    return out


# ---------------------------------------------------------------------------
# 标准 chat template 数据构建（复用 tokenizer 的 role / modality 特殊 token）
# ---------------------------------------------------------------------------
_CHAT_CONTROL_ID_KEYS = (
    "im_start_token_id", "im_end_token_id", "image_token_id",
    "vision_start_token_id", "vision_end_token_id",
)


def _valid_token_id(value):
    return isinstance(value, int) and not isinstance(value, bool) and value >= 0


def _chat_control_segment(tokenizer, token=None, token_id=None, token_ids=None):
    """把 chat 控制符/图像占位符解析成 token id 列表与可选的全局特殊 id。

    优先复用 tokenizer 已有 special token（如 Qwen ChatML 的
    ``<|im_start|>/<|im_end|>/<|image_pad|>``）；无法匹配单个 special token 时
    才退回普通文本编码，并仍由 per-token alignment mask 标为非对齐。
    """
    if token_ids is not None:
        if (not isinstance(token_ids, (list, tuple)) or not token_ids
                or not all(_valid_token_id(x) for x in token_ids)):
            raise ValueError(
                f"chat control token_ids 必须是非空整型 id 列表，收到 {token_ids!r}")
        return [int(x) for x in token_ids], None
    if _valid_token_id(token_id):
        return [int(token_id)], int(token_id)
    if not token:
        raise ValueError("chat control token 需要 token 字符串或整型 token_id")
    tok = getattr(tokenizer, "tok", None)
    conv = getattr(tok, "convert_tokens_to_ids", None)
    if conv is None:
        conv = getattr(tokenizer, "convert_tokens_to_ids", None)
    if conv is not None:
        try:
            val = conv(str(token))
        except (KeyError, TypeError, ValueError):
            val = None
        if _valid_token_id(val):
            unk = getattr(tok, "unk_token_id", getattr(tokenizer, "unk_token_id", None))
            if unk is None or int(val) != int(unk):
                special_ids = set()
                special_tokens = set()
                for obj in (tokenizer, tok):
                    special_ids.update(
                        int(x) for x in (getattr(obj, "all_special_ids", ()) or ())
                        if _valid_token_id(x))
                    special_tokens.update(
                        str(x) for x in (getattr(obj, "all_special_tokens", ()) or ()))
                sid = int(val) if (int(val) in special_ids or str(token) in special_tokens) else None
                return [int(val)], sid
    ids = encode_text_unpadded(tokenizer, str(token), add_special_tokens=False, pad_id=0)
    if not ids:
        raise ValueError(f"chat control token {token!r} 编码为空")
    return ids, None


def _normalize_chat_messages(messages):
    """把标准 messages / ShareGPT 风格对话规范化为 role/content dict 列表。"""
    if isinstance(messages, str):
        import json
        try:
            messages = json.loads(messages)
        except (TypeError, ValueError):
            messages = []
    if isinstance(messages, dict):
        messages = messages.get("messages") or messages.get("conversations") or []
    out = []
    for raw in messages or ():
        if not isinstance(raw, dict):
            continue
        role = raw.get("role", raw.get("from"))
        if role in ("human", "user"):
            role = "user"
        elif role in ("gpt", "assistant"):
            role = "assistant"
        elif role == "system":
            role = "system"
        elif role in ("tool", "function"):
            role = "tool"
        if not role:
            continue
        msg = {"role": str(role), "content": raw.get("content", raw.get("value"))}
        if "align" in raw:
            msg["align"] = bool(raw.get("align"))
        if "spt_active" in raw:
            msg["spt_active"] = bool(raw.get("spt_active"))
        elif "transport_active" in raw:
            msg["spt_active"] = bool(raw.get("transport_active"))
        if raw.get("tool_calls"):
            msg["tool_calls"] = raw.get("tool_calls")
        for key in ("condition", "segment", "tools", "align_tool_calls"):
            if key in raw:
                msg[key] = raw.get(key)
        out.append(msg)
    return out


def _chat_content_parts(content):
    if content is None:
        return []
    if isinstance(content, str):
        return [{"type": "text", "text": content}]
    if isinstance(content, (list, tuple)):
        parts = []
        for part in content:
            if isinstance(part, str):
                parts.append({"type": "text", "text": part})
            elif isinstance(part, dict):
                parts.append(dict(part))
            else:
                parts.append({"type": "text", "text": str(part)})
        return parts
    return [{"type": "text", "text": str(content)}]


def render_chat_template(tokenizer, messages, length, pad_id, chat_template=None,
                         align_roles=None, spt_active=None):
    """把标准聊天消息渲染为定长 token ids + per-token 语义/条件/模板掩码。

    协议：使用标准 role（system/user/assistant/tool）和 content parts
    （text/image/format_instruction/tool_schema/tool_result），不引入
    ``align``/``edit`` 任务专用 token。默认使用 ChatML 风格控制符
    ``<|im_start|>`` / ``<|im_end|>`` 与图像占位符 ``<image>``；可在
    ``chat_template`` 中覆盖 token 名或直接给 token_id。若 tokenizer 本身已有对应
    special token，会直接复用其 id。

    每个 token 槽分为三类语义（DEV §4.1.19）：
      - ``condition``：语义 prompt / format instruction / tool schema / tool result
        等条件段，进入 Z 的逐 token 槽位并由 decoder 读取，但不是 CE 目标；
      - ``content``：assistant 响应 token（含格式符号与 ``tool_call``，后者需
        ``align_tool_calls=True`` 才标为目标），是响应掩码 CE 的唯一目标；
      - ``control``：固定模板控制符（im_start/im_end/role/换行），只作传输封装，
        不进入语义/条件槽位。
    ``chat_template["tools"]`` 会作为一个 system 级 ``tool_schema`` 条件段插入。

    ``output_modality`` 与 ``spt_active`` 解耦：Z 是统一语义空间，任意 Z 点都可
    由文本/图像 decoder 读出；assistant 内容类型只决定最终 decoder，不决定是否
    需要状态输运。``spt_active`` 是**可选**字段，可由 ``spt_active`` 参数 /
    ``chat_template`` 的 ``spt_active``（或 ``transport_active``）/ assistant
    message 的同名字段指定；都未指定时返回 ``None``，表示交给目标区域/残差门控
    或模型自行判断是否输运，而不是硬编码为 False。

    截断采用条件优先口径：condition/control/image 槽位永不裁剪；只从 content
    槽位尾部按预算截断。若非 content 槽位本身超过 ``length`` 则显式报错。

    返回 dict：
      - ``ids``: [length] 截断/右 padding 的 token ids；
      - ``alignment_mask``: [length] bool，只有 assistant 响应内容 token 为 True；
      - ``condition_mask``: [length] bool，条件段 token 为 True；
      - ``control_mask``: [length] bool，固定模板控制 token 为 True；
      - ``segment_kind_ids``: [length] int，``SEGMENT_KIND_IDS`` 编码；
      - ``output_modality``: assistant 含图像槽位时为 ``"image"``，否则为 ``"text"``；
      - ``spt_active``: ``True/False/None``；None 表示数据侧未标注，交给目标/门控；
      - ``valid_length``: 非 pad token 数；
      - ``special_token_ids``: 已知控制/占位 special id 集合（供诊断/对账）。
    """
    length = int(length)
    pad_id = int(pad_id)
    if length <= 0:
        raise ValueError(f"chat template length 必须 >=1，收到 {length}")
    spec = dict(chat_template) if isinstance(chat_template, dict) else {}
    im_start_ids, im_start_sid = _chat_control_segment(
        tokenizer, spec.get("im_start_token", "<|im_start|>"),
        spec.get("im_start_token_id"))
    im_end_ids, im_end_sid = _chat_control_segment(
        tokenizer, spec.get("im_end_token", "<|im_end|>"),
        spec.get("im_end_token_id"))
    image_ids, image_sid = _chat_control_segment(
        tokenizer, spec.get("image_token", "<image>"),
        spec.get("image_token_id"), spec.get("image_token_ids"))
    role_suffix = str(spec.get("role_suffix", "\n"))
    turn_suffix = str(spec.get("turn_suffix", "\n"))
    if align_roles is None:
        align_roles = spec.get("align_roles", ("assistant",))
    align_roles = tuple(str(r) for r in align_roles)
    align_tool_calls = bool(spec.get("align_tool_calls", False))
    norm_messages = _normalize_chat_messages(messages)
    spec_tools = spec.get("tools")
    if spec_tools:
        norm_messages = ([{
            "role": "system",
            "content": [{"type": "tool_schema", "tools": spec_tools}],
        }] + norm_messages)
    if spt_active is None:
        spt_active = spec.get("spt_active", spec.get("transport_active", None))
    if spt_active is None:
        for raw_msg in reversed(norm_messages):
            if raw_msg.get("role") == "assistant" and "spt_active" in raw_msg:
                spt_active = raw_msg.get("spt_active")
                break

    def _condition_kind(value):
        name = str(value or "")
        if name in ("format", "format_instruction"):
            return "format_instruction"
        if name in ("schema", "tool_schema"):
            return "tool_schema"
        if name in ("tool_result", "tool_output"):
            return "tool_result"
        if name in ("prompt", "semantic_prompt", "condition"):
            return "semantic_prompt"
        return ""

    segments = []
    output_modality = "text"
    special_ids = {int(x) for x in (im_start_sid, im_end_sid, image_sid)
                   if x is not None}

    def _seg(ids, kind, align=False):
        segments.append({
            "ids": list(ids), "align": bool(align), "kind": str(kind)})

    for raw_msg in norm_messages:
        role = str(raw_msg.get("role", ""))
        msg_align = bool(raw_msg.get("align", True))
        msg_condition = _condition_kind(
            raw_msg.get("condition") or raw_msg.get("segment") or "")
        msg_align_calls = bool(raw_msg.get("align_tool_calls", align_tool_calls))
        _seg(im_start_ids, "control")
        role_ids = encode_text_unpadded(
            tokenizer, f"{role}{role_suffix}", add_special_tokens=False, pad_id=pad_id)
        _seg(role_ids, "control")
        for part in _chat_content_parts(raw_msg.get("content")):
            ptype = str(part.get("type", "text"))
            if ptype == "image":
                _seg(image_ids, "image")
                if role == "assistant":
                    output_modality = "image"
                continue
            if ptype in ("format_instruction", "format"):
                ids = encode_text_unpadded(
                    tokenizer, str(part.get("text", "")),
                    add_special_tokens=False, pad_id=pad_id)
                _seg(ids, "format_instruction")
                continue
            if ptype == "tool_schema":
                import json
                payload = part.get("tools", part.get("schema", part))
                text = part.get("text") or json.dumps(
                    payload, ensure_ascii=False, sort_keys=True)
                ids = encode_text_unpadded(
                    tokenizer, str(text), add_special_tokens=False, pad_id=pad_id)
                _seg(ids, "tool_schema")
                continue
            if ptype == "tool_result":
                import json
                text = part.get("text") or json.dumps(
                    part.get("result", part), ensure_ascii=False, sort_keys=True)
                ids = encode_text_unpadded(
                    tokenizer, str(text), add_special_tokens=False, pad_id=pad_id)
                _seg(ids, "tool_result")
                continue
            if ptype == "text":
                text = part.get("text", "")
            else:
                import json
                text = part.get("text") or json.dumps(
                    part, ensure_ascii=False, sort_keys=True)
            ids = encode_text_unpadded(
                tokenizer, str(text), add_special_tokens=False, pad_id=pad_id)
            part_align = part.get("align")
            explicit_condition = _condition_kind(
                part.get("condition") or part.get("segment") or "") or msg_condition
            if explicit_condition:
                _seg(ids, explicit_condition, False)
                continue
            if ptype != "text":
                _seg(ids, "tool_result" if role == "tool" else "semantic_prompt", False)
                continue
            if part_align is None:
                alignable = bool(role in align_roles and msg_align)
            else:
                alignable = bool(part_align) and msg_align
            if alignable:
                _seg(ids, "content", True)
            else:
                _seg(ids, "semantic_prompt", False)
        for call in raw_msg.get("tool_calls", ()) or ():
            import json
            call_text = json.dumps(call, ensure_ascii=False, sort_keys=True)
            ids = encode_text_unpadded(
                tokenizer, call_text, add_special_tokens=False, pad_id=pad_id)
            call_align = bool(msg_align_calls and role in align_roles and msg_align)
            _seg(ids, "tool_call", call_align)
        _seg(im_end_ids, "control")
        if turn_suffix:
            ids = encode_text_unpadded(
                tokenizer, turn_suffix, add_special_tokens=False, pad_id=pad_id)
            _seg(ids, "control")

    protected = sum(len(s["ids"]) for s in segments if s["kind"] != "content")
    if protected > length:
        raise ValueError(
            f"chat template 条件/控制/图像槽位 token 数 {protected} 超过 "
            f"text_len={length}；条件段不会被截断，请增大 text_len 或缩短条件段")
    content_segments = [s for s in segments if s["kind"] == "content"]
    total_content = sum(len(s["ids"]) for s in content_segments)
    overflow = max(0, total_content - (length - protected))
    if overflow:
        # 条件优先：只裁 content 槽位；先裁更早的 assistant 段，最后裁目标段尾部。
        for s in content_segments[:-1]:
            if overflow <= 0:
                break
            cut = min(overflow, len(s["ids"]))
            s["ids"] = s["ids"][:-cut]
            overflow -= cut
        if overflow > 0 and content_segments:
            s = content_segments[-1]
            cut = min(overflow, len(s["ids"]))
            s["ids"] = s["ids"][:-cut]
            overflow -= cut
    if overflow > 0:
        raise ValueError(f"chat template 内容超出 text_len={length} 且无法裁剪")

    ids_out, mask_out, cond_out, ctrl_out, kind_out = [], [], [], [], []
    for s in segments:
        kind = str(s["kind"])
        kind_id = int(SEGMENT_KIND_IDS.get(kind, SEGMENT_KIND_IDS["other"]))
        is_cond = kind in CONDITION_SEGMENT_KINDS
        is_ctrl = kind == "control"
        for tid in s["ids"]:
            ids_out.append(int(tid))
            mask_out.append(bool(s["align"]))
            cond_out.append(bool(is_cond))
            ctrl_out.append(bool(is_ctrl))
            kind_out.append(kind_id)
    # 额外防御：tokenizer 已注册的 special id / pad 永不作为语义对齐目标。
    tok = getattr(tokenizer, "tok", tokenizer)
    for obj in (tokenizer, tok):
        special_ids.update(
            int(x) for x in (getattr(obj, "all_special_ids", ()) or ())
            if _valid_token_id(x))
        for attr in ("bos_token_id", "eos_token_id", "sep_token_id",
                     "cls_token_id", "pad_token_id", "mask_token_id"):
            value = getattr(obj, attr, None)
            if _valid_token_id(value):
                special_ids.add(int(value))
    special_ids.add(pad_id)
    for i, tid in enumerate(ids_out):
        if tid in special_ids:
            mask_out[i] = False
    pad_count = length - len(ids_out)
    if pad_count < 0:
        raise ValueError(f"chat template 渲染长度 {len(ids_out)} 超过 text_len={length}")
    ids_out.extend([pad_id] * pad_count)
    mask_out.extend([False] * pad_count)
    cond_out.extend([False] * pad_count)
    ctrl_out.extend([False] * pad_count)
    kind_out.extend([SEGMENT_KIND_IDS["pad"]] * pad_count)
    valid_length = sum(1 for tid in ids_out if int(tid) != pad_id)
    return {
        "ids": ids_out,
        "alignment_mask": mask_out,
        "condition_mask": cond_out,
        "control_mask": ctrl_out,
        "segment_kind_ids": kind_out,
        "output_modality": output_modality,
        "spt_active": None if spt_active is None else bool(spt_active),
        "valid_length": int(valid_length),
        "special_token_ids": tuple(sorted(special_ids)),
    }


def caption_chat_messages(text, chat_template=None):
    """把普通 image-caption 对包装成标准 chat messages。

    user 消息包含图像占位符 + 标准请求；assistant 消息只含 caption 文本，因此
    对齐 mask 只覆盖 caption 内容 token，不覆盖 role/图像槽位/固定提示语。
    """
    spec = dict(chat_template) if isinstance(chat_template, dict) else {}
    messages = []
    system_prompt = spec.get("system_prompt")
    if system_prompt:
        messages.append({"role": "system", "content": str(system_prompt)})
    user_parts = []
    if bool(spec.get("include_input_image", True)):
        user_parts.append({"type": "image"})
    user_prompt = spec.get("user_prompt", "描述这张图片。")
    if user_prompt:
        user_parts.append({"type": "text", "text": str(user_prompt)})
    format_instruction = spec.get("format_instruction")
    if format_instruction:
        user_parts.append({
            "type": "format_instruction", "text": str(format_instruction)})
    tools = spec.get("tools")
    if tools:
        user_parts.append({"type": "tool_schema", "tools": tools})
    if user_parts:
        messages.append({"role": "user", "content": user_parts})
    messages.append({"role": "assistant", "content": [
        {"type": "text", "text": str(text)}]})
    return messages


def load_style_meta_pair_table(path):
    """加载 DEV §2.2.332 训练侧 style/meta 配对表（JSONL，按 image_path 索引）。

    每行最少包含 ``image_path``、``base``、``style``、``meta``；同图重复路径
    fail-closed。配对只用于构造训练辅助读出与（可选）caption 增强，不进入
    推理接口或模型结构。
    """
    import json
    from pathlib import Path

    table = {}
    source = Path(str(path))
    if not source.exists():
        raise FileNotFoundError(f"style_meta_pairs_file 不存在: {source}")
    with source.open("r", encoding="utf-8") as handle:
        for line_no, raw in enumerate(handle, 1):
            raw = raw.strip()
            if not raw:
                continue
            row = json.loads(raw)
            if not isinstance(row, dict):
                raise ValueError(f"{source}:{line_no} 配对行必须是 dict")
            image_path = str(row.get("image_path", "") or "")
            if not image_path:
                raise ValueError(f"{source}:{line_no} 缺少 image_path")
            if image_path in table:
                raise ValueError(f"{source}:{line_no} 重复 image_path: {image_path}")
            base = str(row.get("base", "") or "").strip()
            styles = [str(x).strip() for x in (row.get("style") or ())
                      if str(x).strip()]
            metas = [str(x).strip() for x in (row.get("meta") or ())
                     if str(x).strip()]
            if not base or (not styles and not metas):
                raise ValueError(
                    f"{source}:{line_no} 配对行缺 base/style/meta")
            table[image_path] = {
                "base": base, "style": tuple(styles), "meta": tuple(metas)}
    if not table:
        raise ValueError(f"style_meta_pairs_file 为空: {source}")
    return table


def _render_chat_text_pair(tokenizer, text, msg_template, chat_template,
                           render_len, text_len, pad_id):
    """按与主样本一致的 chat 协议渲染一条配对文本，返回 (ids, alignment_mask)。"""
    messages = caption_chat_messages(str(text), msg_template)
    rendered = render_chat_template(
        tokenizer, messages, int(render_len), pad_id,
        chat_template=chat_template)
    ids = list(rendered["ids"])
    mask = list(rendered["alignment_mask"])
    if int(render_len) < int(text_len):
        pad_n = int(text_len) - int(render_len)
        ids.extend([int(pad_id)] * pad_n)
        mask.extend([False] * pad_n)
    return ids, mask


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
                        text_selection="concat", caption_separator=" ",
                        caption_prefix_token_id=None, caption_suffix_token_id=None,
                        chat_template=DEFAULT_CHAT_TEMPLATE,
                        caption_k_choices=None, user_prompt_drop_prob=0.0,
                        length_choices=None):
    """返回无限重复的真实图文流，默认使用 chat_template + caption concat。

    支持两类来源：
    - 远程 HF 数据集：--dataset-name / --dataset-config / --split；
    - 本地 imagefolder：--data-dir（含 metadata.jsonl 的图片目录），供离线快速验证。

    shuffle_buffer>0 时对流做 buffer shuffle（HF `shuffle`），打乱连续同类样本，
    避免 VICReg 方差 / InfoNCE / BYOL 的 batch 统计偏差；buffer 越大越接近全局随机，越耗内存。
    默认 text_selection="concat" 把每行全部非空 caption 按 caption_separator 拼接；
    默认 chat_template 非空时改用标准 chat messages 渲染并附带
    ``{"text_alignment": ...}`` extras；显式传 chat_template=None 可退回旧裸文本协议。
    提供 caption_prefix_token_id / caption_suffix_token_id 时改为逐 caption 裸编码并
    BOS/EOS 式包裹（first/concat 均适用，仅在关闭 chat_template 时使用）。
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
    caption_k_choices = (tuple(int(x) for x in caption_k_choices)
                         if caption_k_choices else None)
    if caption_k_choices is not None and any(x <= 0 for x in caption_k_choices):
        raise ValueError("caption_k_choices 必须全为正整数")
    user_prompt_drop_prob = float(user_prompt_drop_prob or 0.0)
    if not 0.0 <= user_prompt_drop_prob <= 1.0:
        raise ValueError("user_prompt_drop_prob 必须在 [0,1]")
    user_prompt_choices = None
    if isinstance(chat_template, dict):
        _raw_choices = chat_template.get("user_prompt_choices")
        if _raw_choices is not None:
            if (not isinstance(_raw_choices, (list, tuple)) or not _raw_choices
                    or any(not isinstance(x, str) for x in _raw_choices)):
                raise ValueError("user_prompt_choices 必须是非空字符串列表")
            user_prompt_choices = tuple(_raw_choices)
    length_choices = (tuple(int(x) for x in length_choices)
                      if length_choices else None)
    if length_choices is not None and any(
            x <= 0 or x > int(text_len) for x in length_choices):
        raise ValueError(f"length_choices 必须落在 (0, text_len={text_len}]")
    text_rng = random.Random(int(seed) + 104)
    prompt_rng = random.Random(int(seed) + 401)
    length_rng = random.Random(int(seed) + 307)

    def gen():
        while True:
            for ex in ds:
                raw_img = ex.get(args.image_key)
                raw_text = ex.get(args.text_key)
                if chat_template:
                    text = _select_text(
                        raw_text, text_selection, text_rng,
                        caption_separator=caption_separator,
                        caption_k_choices=caption_k_choices)
                    if raw_img is None or not text:
                        continue
                    _path = _image_identity(ex, raw_img)
                    if require_image_path and not _path:
                        raise ValueError("require_image_path=True 但样本缺少可靠图像身份")
                    img = _decode_stream_image(
                        raw_img, getattr(ds, "features", {}).get(args.image_key))
                    _msg_template = chat_template
                    if user_prompt_choices:
                        _msg_template = (dict(chat_template)
                                         if isinstance(chat_template, dict) else {})
                        _msg_template["user_prompt"] = prompt_rng.choice(user_prompt_choices)
                    if (user_prompt_drop_prob > 0.0
                            and prompt_rng.random() < user_prompt_drop_prob):
                        _msg_template = (dict(_msg_template)
                                         if isinstance(_msg_template, dict) else {})
                        _msg_template["user_prompt"] = ""
                    _render_len = (int(length_rng.choice(length_choices))
                                   if length_choices else int(text_len))
                    rendered = render_chat_template(
                        tokenizer, caption_chat_messages(text, _msg_template),
                        _render_len, pad_id, chat_template=chat_template)
                    if rendered["valid_length"] <= 0:
                        continue
                    _ids = list(rendered["ids"])
                    _amask = list(rendered["alignment_mask"])
                    _cmask = list(rendered["condition_mask"])
                    _kinds = list(rendered["segment_kind_ids"])
                    if _render_len < int(text_len):
                        _pad_n = int(text_len) - _render_len
                        _ids.extend([int(pad_id)] * _pad_n)
                        _amask.extend([False] * _pad_n)
                        _cmask.extend([False] * _pad_n)
                        _kinds.extend([0] * _pad_n)
                    _identity = {"image_path": _path} if _path else None
                    _align = {"text_alignment": {
                        "mask": _amask,
                        "condition_mask": _cmask,
                        "segment_kind_ids": _kinds,
                        "spt_active": rendered["spt_active"],
                        "output_modality": rendered["output_modality"],
                    }}
                    yield (image_transform(img, image_size), _ids,
                           *[x for x in (_identity, _align) if x])
                    continue
                encoded = None
                has_wrap = (caption_prefix_token_id is not None
                            or caption_suffix_token_id is not None)
                if has_wrap and text_selection in ("first", "concat"):
                    encoded = encode_caption_wrapped(
                        tokenizer, raw_text, caption_prefix_token_id,
                        caption_suffix_token_id, text_selection, text_len, pad_id)
                    text = "wrapped" if any(t != pad_id for t in encoded) else ""
                elif text_selection == "first":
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
        alignment_masks, spt_actives, output_modalities = [], [], []
        condition_masks, segment_kind_ids = [], []
        style_meta_items = []
        has_style_meta = False
        has_condition = None
        has_source = None
        has_region = None
        has_good = None
        has_image_path = None
        has_alignment = None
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
            text_alignment = None
            style_meta = None
            for extra in item[2:]:
                if isinstance(extra, dict) and "good_view" in extra:
                    good = extra["good_view"]
                elif isinstance(extra, dict) and "groups" in extra:
                    region = extra
                elif isinstance(extra, dict) and "image_path" in extra:
                    image_path = str(extra["image_path"])
                elif isinstance(extra, dict) and "text_alignment" in extra:
                    text_alignment = extra["text_alignment"]
                elif isinstance(extra, dict) and "style_meta_pairs" in extra:
                    style_meta = extra["style_meta_pairs"]
                elif isinstance(extra, str):
                    source = extra
            item_has_source = source is not None
            item_has_region = region is not None
            item_has_good = good is not None
            item_has_image_path = image_path is not None
            item_has_alignment = text_alignment is not None
            item_has_condition = bool(
                text_alignment is not None and "condition_mask" in text_alignment)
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
            if has_alignment is None:
                has_alignment = item_has_alignment
            elif item_has_alignment != has_alignment:
                raise ValueError("同一数据流不能混用带 chat 对齐 mask 与不带 chat 对齐 mask 的样本")
            if has_condition is None:
                has_condition = item_has_condition
            elif item_has_condition != has_condition:
                raise ValueError("同一数据流不能混用带条件段 mask 与不带条件段 mask 的样本")
            imgs.append(im)
            ids.append(tids)
            regions.append(region)
            if style_meta is not None:
                has_style_meta = True
            style_meta_items.append(style_meta)
            if has_source:
                sources.append(str(source))
            if has_image_path:
                image_paths.append(image_path)
            if has_alignment:
                alignment_masks.append(text_alignment["mask"])
                if has_condition:
                    condition_masks.append(text_alignment["condition_mask"])
                    segment_kind_ids.append(
                        text_alignment.get("segment_kind_ids")
                        or [0] * len(text_alignment["mask"]))
                _spt_val = text_alignment.get("spt_active")
                spt_actives.append(None if _spt_val is None else bool(_spt_val))
                output_modalities.append(str(text_alignment.get("output_modality", "text")))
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
        if has_alignment:
            fn.last_alignment_mask = torch.tensor(
                alignment_masks, dtype=torch.bool, device=device)
            if all(v is not None for v in spt_actives):
                fn.last_spt_active = torch.tensor(
                    spt_actives, dtype=torch.bool, device=device)
            else:
                # 数据侧未全部提供 spt_active：不要伪造 False 标签，交给目标/门控。
                fn.last_spt_active = None
            fn.last_output_modalities = tuple(output_modalities)
            if has_condition:
                fn.last_condition_mask = torch.tensor(
                    condition_masks, dtype=torch.bool, device=device)
                fn.last_segment_kind_ids = torch.tensor(
                    segment_kind_ids, dtype=torch.long, device=device)
            else:
                fn.last_condition_mask = None
                fn.last_segment_kind_ids = None
        else:
            fn.last_alignment_mask = None
            fn.last_condition_mask = None
            fn.last_segment_kind_ids = None
            fn.last_spt_active = None
            fn.last_output_modalities = None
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
        if has_style_meta:
            _kinds_found = set()
            _pair_len = None
            for _item in style_meta_items:
                if not isinstance(_item, dict):
                    continue
                for _k, _v in _item.items():
                    _k = str(_k)
                    if not isinstance(_v, dict) or _v.get("txt") is None:
                        continue
                    _kinds_found.add(_k)
                    _n = len(_v["txt"])
                    _pair_len = _n if _pair_len is None else max(_pair_len, _n)
            if _pair_len is None:
                _pair_len = int(text.size(1))
            _pair_out = {}
            for _k in [k for k in ("base", "style", "meta", "detail")
                       if k in _kinds_found]:
                _txt_rows, _sem_rows, _act_rows = [], [], []
                for _item in style_meta_items:
                    _v = (_item.get(_k)
                          if isinstance(_item, dict) else None)
                    if isinstance(_v, dict) and _v.get("txt") is not None:
                        _ids_row = [int(x) for x in _v["txt"]]
                        _sem_row = [bool(x) for x in (
                            _v.get("semantic_mask")
                            or [False] * len(_ids_row))]
                        if len(_ids_row) < _pair_len:
                            _ids_row.extend([0] * (_pair_len - len(_ids_row)))
                        if len(_sem_row) < _pair_len:
                            _sem_row.extend(
                                [False] * (_pair_len - len(_sem_row)))
                        _txt_rows.append(_ids_row[:_pair_len])
                        _sem_rows.append(_sem_row[:_pair_len])
                        _act_rows.append(True)
                    else:
                        _txt_rows.append([0] * _pair_len)
                        _sem_rows.append([False] * _pair_len)
                        _act_rows.append(False)
                _pair_out[_k] = {
                    "txt": torch.tensor(
                        _txt_rows, dtype=torch.long).to(
                            device, non_blocking=non_blocking),
                    "semantic_mask": torch.tensor(
                        _sem_rows, dtype=torch.bool).to(
                            device, non_blocking=non_blocking),
                    "active": torch.tensor(
                        _act_rows, dtype=torch.bool, device=device),
                }
            fn.last_style_meta_pairs = _pair_out
        else:
            fn.last_style_meta_pairs = None
        return (images.to(device, non_blocking=non_blocking),
                text.to(device, non_blocking=non_blocking))

    fn.last_sources = None
    fn.last_regions = None
    fn.last_image_paths = None
    fn.last_good_view = None
    fn.last_alignment_mask = None
    fn.last_condition_mask = None
    fn.last_segment_kind_ids = None
    fn.last_spt_active = None
    fn.last_output_modalities = None
    fn.last_style_meta_pairs = None
    return fn


def _ocr_dedup_key(token):
    """C462/C484 audit-compatible key: lowercase NFKD alphanumerics only."""
    import unicodedata
    value = unicodedata.normalize("NFKD", str(token)).lower()
    return "".join(ch for ch in value if ch.isalnum())


def _select_text(text, selection="concat", rng=None, text_mode="caption",
                 ocr_separator=" ", ocr_max_tokens=0, ocr_dedup=False,
                 ocr_lowercase=False, caption_separator=" ",
                 caption_k_choices=None):
    """Select caption text or join ordered OCR tokens for one sample.

    Caption mode defaults to ``concat``: join all non-empty captions for the
    current image with ``caption_separator``, supporting an arbitrary number of
    captions per row.  Legacy ``first``/``random`` remain available explicitly
    (and ``first`` stays the default inside OCR-token mode).  OCR mode drops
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
            if caption_k_choices:
                # 条件泛化：从同一图的多条 caption 中随机取 k 条（可重复值表示权重），
                # 保持原始顺序；k=1 等价单 caption 条件，k=len 等价原 concat。
                if rng is None:
                    raise ValueError("caption_k_choices 需要局部 RNG")
                choices = [int(x) for x in caption_k_choices if int(x) > 0]
                if not choices:
                    raise ValueError("caption_k_choices 必须包含正整数")
                k = min(len(captions), int(rng.choice(choices)))
                picked = sorted(rng.sample(range(len(captions)), k))
                return str(caption_separator).join(str(captions[i]) for i in picked)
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
                 augment=True, text_selection=None, seed=42,
                 good_view=False, good_view_data=True, good_view_target=False,
                 good_view_crop=None, good_view_random_caption=None,
                 crop_scale=(0.5, 1.0), crop_ratio=(0.75, 1.333),
                 text_mode="caption", ocr_separator=" ", ocr_max_tokens=0,
                 ocr_dedup=False, ocr_lowercase=False, caption_separator=" ",
                 caption_prefix_token_id=None, caption_suffix_token_id=None,
                 require_image_path=False, repeat=True, chat_template=None,
                 caption_k_choices=None, user_prompt_drop_prob=0.0,
                 length_choices=None, style_meta_pairs=None,
                 style_meta_augment_prob=0.0):
    """单个数据集的无限流式生成器：顺序遍历完一轮后自动重头再来。

    ``augment=False`` 关闭随机水平翻转，供只读 checkpoint 探针在不同模型间使用
    完全相同的图像；默认 True 保持训练数据增强行为不变。``text_selection`` 是
    数据 manifest 的显式协议；random 使用独立 RNG，不改变模型初始化/mask RNG。
    ``text_selection="concat"`` 把同一行 caption 字段中的全部非空 caption 按
    ``caption_separator`` 拼成一条文本（支持不定数量，每张图仍只产出一个样本）；
    若提供 ``caption_prefix_token_id`` / ``caption_suffix_token_id``，则每条 caption
    独立裸编码后包成 ``<prefix> caption <suffix>``（first/concat 均适用），最终 token
    序列仍按既有 ``text_len`` 截断并 padding。

    默认 ``text_selection="concat"``：拼接全部非空 caption（``text_mode="ocr_tokens"``
    仍只支持 ``first``），旧 ``first``/``random`` 仍可显式指定。

    ``good_view=True`` 时每个样本返回 ``(crop, ids_a, {"good_view": {...}})``：
    ``ids_a`` 是源 caption，extra 里是完整图像 target 与同一图像的另一条
    caption target。``good_view_target=False`` 仅用于数据视图消融：仍返回
    target 供审计，但显式 ``use_image/use_text=False``，训练不得替换目标。
    默认 False，保持既有二元样本契约。

    ``chat_template`` 非空时改用标准 chat messages 渲染：普通 image-caption
    行自动包装成 user(图像+请求)+assistant(caption)，返回 extra
    ``{"text_alignment": {"mask", "spt_active", "output_modality"}}``；
    若行内提供 ``messages_key`` 指向的 messages/conversations，则直接使用其中
    role/content（content 支持 text/image parts）。
    """
    if text_selection is None:
        text_selection = "first" if text_mode == "ocr_tokens" else "concat"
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
    if chat_template and (good_view or text_selection in (
            "good_view", "trim_first", "trim_first_keep_eos")):
        raise ValueError("chat_template 目前只支持普通 caption/messages 流，不支持 good_view/trim 模式")
    caption_k_choices = (tuple(int(x) for x in caption_k_choices)
                         if caption_k_choices else None)
    if caption_k_choices is not None:
        if any(x <= 0 for x in caption_k_choices):
            raise ValueError("caption_k_choices 必须全为正整数")
        if text_mode != "caption" or text_selection != "concat":
            raise ValueError("caption_k_choices 仅支持 text_mode=caption 且 text_selection=concat")
        if not chat_template:
            raise ValueError("caption_k_choices 需要 chat_template 路径")
    user_prompt_drop_prob = float(user_prompt_drop_prob or 0.0)
    if not 0.0 <= user_prompt_drop_prob <= 1.0:
        raise ValueError("user_prompt_drop_prob 必须在 [0,1]")
    user_prompt_choices = None
    if isinstance(chat_template, dict):
        _raw_choices = chat_template.get("user_prompt_choices")
        if _raw_choices is not None:
            if (not isinstance(_raw_choices, (list, tuple)) or not _raw_choices
                    or any(not isinstance(x, str) for x in _raw_choices)):
                raise ValueError("user_prompt_choices 必须是非空字符串列表")
            user_prompt_choices = tuple(_raw_choices)
    length_choices = (tuple(int(x) for x in length_choices)
                      if length_choices else None)
    if length_choices is not None:
        if any(x <= 0 or x > int(text_len) for x in length_choices):
            raise ValueError(f"length_choices 必须落在 (0, text_len={text_len}]")
        if not chat_template:
            raise ValueError("length_choices 需要 chat_template 路径")
    style_meta_augment_prob = float(style_meta_augment_prob or 0.0)
    if not 0.0 <= style_meta_augment_prob <= 1.0:
        raise ValueError("style_meta_augment_prob 必须在 [0,1]")
    if style_meta_augment_prob > 0.0 and not style_meta_pairs:
        raise ValueError("style_meta_augment_prob>0 需要 style_meta_pairs_file")
    if style_meta_pairs and not chat_template:
        raise ValueError("style_meta_pairs_file 目前只支持 chat_template 流")
    text_rng = random.Random(int(seed) + 104)
    image_rng = random.Random(int(seed) + 211)
    prompt_rng = random.Random(int(seed) + 401)
    length_rng = random.Random(int(seed) + 307)
    pair_rng = random.Random(int(seed) + 503)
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
                if chat_template:
                    chat_spec = chat_template if isinstance(chat_template, dict) else {}
                    pair_payload = None
                    _msg_template = chat_template
                    raw_messages = None
                    msg_key = str(chat_spec.get("messages_key", "messages") or "")
                    if msg_key and hasattr(ex, "get"):
                        raw_messages = ex.get(msg_key)
                        if raw_messages is None:
                            raw_messages = ex.get("conversations")
                    if raw_messages:
                        messages = _normalize_chat_messages(raw_messages)
                        has_input_image = any(
                            str(m.get("role")) != "assistant"
                            and str(part.get("type")) == "image"
                            for m in messages
                            for part in _chat_content_parts(m.get("content")))
                        if (not has_input_image
                                and bool(chat_spec.get("include_input_image", True))):
                            for m in messages:
                                if m.get("role") == "user":
                                    m["content"] = [
                                        {"type": "image"}] + _chat_content_parts(
                                            m.get("content"))
                                    break
                    else:
                        sep = caption_separator if isinstance(caption_separator, str) else " "
                        text = _select_text(
                            ex.get(text_key), text_selection, text_rng,
                            text_mode=text_mode, ocr_separator=ocr_separator,
                            ocr_max_tokens=ocr_max_tokens, ocr_dedup=ocr_dedup,
                            ocr_lowercase=ocr_lowercase, caption_separator=sep,
                            caption_k_choices=caption_k_choices)
                        if not text:
                            continue
                        _msg_template = chat_template
                        if user_prompt_choices:
                            _msg_template = (dict(chat_template)
                                             if isinstance(chat_template, dict) else {})
                            _msg_template["user_prompt"] = prompt_rng.choice(user_prompt_choices)
                        if (user_prompt_drop_prob > 0.0
                                and prompt_rng.random() < user_prompt_drop_prob):
                            _msg_template = (dict(_msg_template)
                                             if isinstance(_msg_template, dict) else {})
                            _msg_template["user_prompt"] = ""
                        if style_meta_pairs is not None:
                            _ent = (style_meta_pairs.get(str(_image_path))
                                    if _image_path else None)
                            if (_ent is not None
                                    and str(_ent.get("base", "")).strip()
                                    == str(text).strip()):
                                _styles = tuple(_ent.get("style") or ())
                                _metas = tuple(_ent.get("meta") or ())
                                _chosen_style = (pair_rng.choice(_styles)
                                                 if _styles else None)
                                _chosen_meta = (pair_rng.choice(_metas)
                                                if _metas else None)
                                _cands = [x for x in (_chosen_style, _chosen_meta)
                                          if x]
                                if _cands and style_meta_augment_prob > 0.0:
                                    if pair_rng.random() < style_meta_augment_prob:
                                        text = pair_rng.choice(_cands)
                                pair_payload = {
                                    "base_text": str(_ent.get("base", "")).strip(),
                                    "style_text": _chosen_style,
                                    "meta_text": _chosen_meta,
                                }
                        messages = caption_chat_messages(text, _msg_template)
                    row_spt_active = None
                    for _spt_key in ("spt_active", "transport_active"):
                        if hasattr(ex, "get"):
                            _spt_val = ex.get(_spt_key)
                            if _spt_val is not None:
                                row_spt_active = bool(_spt_val)
                                break
                    _render_len = (int(length_rng.choice(length_choices))
                                   if length_choices else int(text_len))
                    rendered = render_chat_template(
                        tokenizer, messages, _render_len, pad_id,
                        chat_template=chat_template,
                        spt_active=row_spt_active)
                    if rendered["valid_length"] <= 0:
                        continue
                    _ids = list(rendered["ids"])
                    _amask = list(rendered["alignment_mask"])
                    _cmask = list(rendered["condition_mask"])
                    _kinds = list(rendered["segment_kind_ids"])
                    if _render_len < int(text_len):
                        _pad_n = int(text_len) - _render_len
                        _ids.extend([int(pad_id)] * _pad_n)
                        _amask.extend([False] * _pad_n)
                        _cmask.extend([False] * _pad_n)
                        _kinds.extend([0] * _pad_n)
                    _chat_extra = {"text_alignment": {
                        "mask": _amask,
                        "condition_mask": _cmask,
                        "segment_kind_ids": _kinds,
                        "spt_active": rendered["spt_active"],
                        "output_modality": rendered["output_modality"],
                    }}
                    _pair_extra = None
                    if style_meta_pairs is not None:
                        _pair_dict = {}
                        if pair_payload is not None:
                            for _pkind, _pkey in (
                                    ("base", "base_text"),
                                    ("style", "style_text"),
                                    ("meta", "meta_text")):
                                _ptext = pair_payload.get(_pkey)
                                if not _ptext:
                                    continue
                                _pids, _pmask = _render_chat_text_pair(
                                    tokenizer, _ptext, _msg_template, chat_template,
                                    _render_len, text_len, pad_id)
                                _pair_dict[_pkind] = {
                                    "txt": _pids, "semantic_mask": _pmask}
                        _pair_extra = {"style_meta_pairs": _pair_dict}
                    _extras = [x for x in (_identity_extra, _chat_extra, _pair_extra)
                               if x]
                    yield (image_transform(img, image_size, train=augment),
                           _ids, *_extras)
                    continue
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
                    has_wrap = (caption_prefix_token_id is not None
                                or caption_suffix_token_id is not None)
                    if has_wrap and text_selection in ("first", "concat"):
                        encoded = encode_caption_wrapped(
                            tokenizer, ex.get(text_key), caption_prefix_token_id,
                            caption_suffix_token_id, text_selection, text_len, pad_id)
                        if all(int(token) == int(pad_id) for token in encoded):
                            continue
                    elif (text_selection == "concat"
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
    specs = normalize_caption_specs(specs, allow_chat_template=not good_view)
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
        elif spec.get("type") == "grounded_phrase":
            from data_prepare.grounded_phrase import grounded_phrase_stream
            stream = grounded_phrase_stream(
                spec, tokenizer, pad_id, text_len, image_size, seed=seed,
                augment=augment, include_source=include_source,
                include_region=bool(spec.get("include_region", True)))
        else:
            ds = _load_spec_dataset(
                spec, seed, shuffle_buffer,
                require_image_path=require_image_path)
            _style_meta_file = str(spec.get("style_meta_pairs_file", "") or "")
            _style_meta_pairs = (load_style_meta_pair_table(_style_meta_file)
                                 if _style_meta_file else None)
            if _style_meta_pairs is not None and (
                    good_view or not spec.get("chat_template")):
                raise ValueError(
                    "style_meta_pairs_file 需要 chat_template 流且不支持 good_view")
            _style_meta_aug = float(
                spec.get("style_meta_augment_prob", 0.0) or 0.0)
            stream = _make_stream(
                ds, spec.get("image_key", "image"), spec.get("text_key", "text"),
                tokenizer, pad_id, text_len, image_size, augment=augment,
                text_selection=spec.get("text_selection", "concat"),
                seed=seed,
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
                caption_prefix_token_id=spec.get("caption_prefix_token_id"),
                caption_suffix_token_id=spec.get("caption_suffix_token_id"),
                repeat=repeat,
                chat_template=spec.get("chat_template"),
                caption_k_choices=spec.get("caption_k_choices"),
                user_prompt_drop_prob=spec.get("user_prompt_drop_prob", 0.0),
                length_choices=spec.get("length_choices"),
                style_meta_pairs=_style_meta_pairs,
                style_meta_augment_prob=_style_meta_aug,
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
