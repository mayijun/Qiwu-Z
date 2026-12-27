"""配对格式 / tool_use 数据构造（DEV §4.1.19）。

从普通 image-caption 行确定性生成同一图像、同一 caption 的多种格式条件与对应响应：
- ``plain``：无条件格式段，assistant 输出裸 caption；
- ``json``：user 侧 ``format_instruction`` 条件段要求 JSON 对象，assistant 输出
  ``{"caption": "..."}``；
- ``tool_use``：user 侧 ``tool_schema`` 条件段声明 ``describe_image`` 工具，
  assistant 通过 ``tool_calls`` 输出结构化调用。

同一 ``pair_id`` 的行共享图像与语义内容，只改变条件段（format instruction /
tool schema）与响应格式，用于条件反事实与格式跟随验证。模块只做数据构造，
不修改训练默认、不依赖具体实验编号或远程路径。
"""

import json

FORMAT_VARIANTS = ("plain", "json", "tool_use")


def tool_schema(tool_name="describe_image", arg_key="caption"):
    """返回声明单个字符串参数工具的 OpenAI 风格 schema 列表。"""
    return [{
        "type": "function",
        "function": {
            "name": str(tool_name),
            "description": "Record a short description of the image.",
            "parameters": {
                "type": "object",
                "properties": {str(arg_key): {"type": "string"}},
                "required": [str(arg_key)],
            },
        },
    }]


def build_format_messages(caption, variant, *, user_prompt="Describe this image.",
                          json_key="caption", tool_name="describe_image",
                          include_image=True):
    """构造单条格式条件消息：返回标准 role/content messages 列表。

    ``variant`` 必须是 ``plain`` / ``json`` / ``tool_use``。条件段分别使用
    ``format_instruction`` 与 ``tool_schema`` part 类型，由
    ``render_chat_template`` 映射为 condition 槽位；响应目标分别是 text content
    与 ``tool_calls``。
    """
    variant = str(variant)
    if variant not in FORMAT_VARIANTS:
        raise ValueError(f"未知格式变体 {variant!r}，只支持 {FORMAT_VARIANTS}")
    caption = str(caption)
    user_parts = []
    if include_image:
        user_parts.append({"type": "image"})
    if user_prompt:
        user_parts.append({"type": "text", "text": str(user_prompt)})
    if variant == "json":
        user_parts.append({
            "type": "format_instruction",
            "text": (
                "Respond with a JSON object of the form "
                f"{{\"{json_key}\": string}} and nothing else."),
        })
        assistant_text = json.dumps({str(json_key): caption}, ensure_ascii=False)
        assistant = {"role": "assistant", "content": [
            {"type": "text", "text": assistant_text}]}
    elif variant == "tool_use":
        user_parts.append({
            "type": "tool_schema",
            "tools": tool_schema(tool_name=tool_name, arg_key=json_key),
        })
        assistant = {
            "role": "assistant",
            "content": "",
            "tool_calls": [{
                "name": str(tool_name),
                "arguments": {str(json_key): caption},
            }],
        }
    else:
        assistant = {"role": "assistant", "content": [
            {"type": "text", "text": caption}]}
    messages = []
    if user_parts:
        messages.append({"role": "user", "content": user_parts})
    messages.append(assistant)
    return messages


def build_format_pair_rows(rows, *, variants=FORMAT_VARIANTS, image_key="image",
                           text_key="caption", user_prompt="Describe this image.",
                           json_key="caption", tool_name="describe_image"):
    """从行迭代器生成配对记录（同 pair_id 共享 image/caption，不同格式条件）。"""
    variants = tuple(str(v) for v in variants)
    for index, row in enumerate(rows):
        caption = row.get(text_key)
        if isinstance(caption, (list, tuple)):
            caption = " ".join(str(c) for c in caption if c)
        caption = str(caption or "").strip()
        if not caption:
            continue
        image = row.get(image_key)
        for variant in variants:
            yield {
                "image": image,
                "pair_id": str(index),
                "format_kind": variant,
                "caption": caption,
                "messages": build_format_messages(
                    caption, variant, user_prompt=user_prompt,
                    json_key=json_key, tool_name=tool_name),
            }


def write_format_pair_parquet(src_parquet, out_parquet, *, image_key="image",
                              text_key="caption", variants=FORMAT_VARIANTS,
                              limit=0, user_prompt="Describe this image.",
                              json_key="caption", tool_name="describe_image"):
    """把源 parquet 的 caption 行展开为配对格式 parquet（``messages_json`` 列）。"""
    from datasets import Dataset, Features, Image, Value, load_dataset

    ds = load_dataset("parquet", data_files=[str(src_parquet)], split="train")
    columns = {"image": [], "messages_json": [], "pair_id": [],
               "format_kind": [], "caption": []}
    count = 0
    for index, row in enumerate(ds):
        if limit and index >= int(limit):
            break
        caption = row.get(text_key)
        if isinstance(caption, (list, tuple)):
            caption = " ".join(str(c) for c in caption if c)
        caption = str(caption or "").strip()
        if not caption:
            continue
        image = row.get(image_key)
        for variant in variants:
            columns["image"].append(image)
            columns["messages_json"].append(json.dumps(
                build_format_messages(
                    caption, variant, user_prompt=user_prompt,
                    json_key=json_key, tool_name=tool_name),
                ensure_ascii=False))
            columns["pair_id"].append(str(index))
            columns["format_kind"].append(str(variant))
            columns["caption"].append(caption)
            count += 1
    features = Features({
        "image": Image(),
        "messages_json": Value("string"),
        "pair_id": Value("string"),
        "format_kind": Value("string"),
        "caption": Value("string"),
    })
    out = Dataset.from_dict(columns, features=features)
    out.to_parquet(str(out_parquet))
    return count


def format_pair_manifest_spec(out_parquet, *, label="format_pairs",
                              shuffle_buffer=0, weight=1.0):
    """返回可直接放进 manifest train specs 的格式配对源 spec。"""
    from data_prepare.hf_datasets import DEFAULT_CHAT_TEMPLATE

    chat_template = dict(DEFAULT_CHAT_TEMPLATE)
    chat_template.update({
        "align_roles": ["assistant"],
        "align_tool_calls": True,
        "include_input_image": False,
        "user_prompt": "",
        "messages_key": "messages_json",
    })
    return {
        "data_files": [str(out_parquet)],
        "label": str(label),
        "weight": float(weight),
        "shuffle_buffer": int(shuffle_buffer),
        "messages_key": "messages_json",
        "text_selection": "first",
        "chat_template": chat_template,
    }
