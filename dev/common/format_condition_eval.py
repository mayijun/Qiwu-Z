"""格式条件反事实评测（``dev/probe.py format_condition`` 的逻辑库，DEV §4.1.19）。

只读测量：给定配对的格式条件数据（同图同内容，不同 condition 段与对应响应），
对每个有序组合 ``(cond_i, target_j)`` 构造“条件来自 i、响应目标来自 j”的混合消息，
用条件保持 query（content 位置替换为 mask，condition 保留原 token）经 encoder →
共同 Z → decoder，在 target_j 的响应 token 上计算 CE/top1/首 token 命中，并汇总：

- 每个 target 格式的 own（i=j）与 swap（i≠j）CE/命中差（``ce_advantage``）；
- 条件识别准确率：给定 cond_i，在候选 target 中取 CE 最小者是否命中 i 的格式；
- 每对样例的原始记录，便于按图像 cluster bootstrap 或人工检查。

不训练、不改权重、不产生门禁结论；单窗口描述性证据不证明格式泛化或因果收益。
"""
from __future__ import annotations

import json
from collections import defaultdict
from typing import Any

import torch
import torch.nn.functional as F

SCHEMA = "format-condition-eval/v1"
CONDITION_PART_TYPES = ("format_instruction", "tool_schema", "tool_result")


# ---------------------------------------------------------------------------
# 消息与 query 构造（纯函数）
# ---------------------------------------------------------------------------

def _as_message_list(messages):
    if isinstance(messages, str):
        messages = json.loads(messages)
    return json.loads(json.dumps(messages)) if isinstance(messages, (list, dict)) else []


def _message_parts(message):
    content = message.get("content", "")
    if isinstance(content, list):
        return content
    if isinstance(content, dict):
        return [content]
    if content in (None, ""):
        return []
    return [{"type": "text", "text": str(content)}]


def condition_parts(messages):
    """提取消息中所有条件段 part（format_instruction/tool_schema/tool_result）。"""
    out = []
    for msg in _as_message_list(messages):
        if str(msg.get("role", "")) == "assistant":
            continue
        for part in _message_parts(msg):
            if str(part.get("type", "")) in CONDITION_PART_TYPES:
                out.append(json.loads(json.dumps(part)))
    return out


def swap_condition_parts(target_messages, source_messages):
    """返回目标消息的副本：其条件段替换为来源消息的条件段，其余（响应/图像/prompt）不变。"""
    target = _as_message_list(target_messages)
    source_conds = condition_parts(source_messages)
    out = []
    for msg in target:
        role = str(msg.get("role", ""))
        if role == "assistant":
            out.append(msg)
            continue
        parts = _message_parts(msg)
        kept = [p for p in parts if str(p.get("type", "")) not in CONDITION_PART_TYPES]
        # 条件段统一放在图像/语义 prompt 之后，保持顺序确定。
        new_msg = dict(msg)
        new_msg["content"] = kept + source_conds
        out.append(new_msg)
    return out


def mask_response_query(ids, alignment_mask, pad_id, mask_id):
    """条件保持 query：只把响应目标（alignment_mask）位置替换为 mask_id。"""
    ids = torch.as_tensor(ids).long()
    if torch.is_tensor(alignment_mask):
        resp = alignment_mask.to(device=ids.device, dtype=torch.bool)
    else:
        resp = torch.as_tensor(alignment_mask, dtype=torch.bool, device=ids.device)
    valid = ids != int(pad_id)
    return torch.where(resp & valid, torch.full_like(ids, int(mask_id)), ids)


def mask_condition_query(ids, condition_mask, pad_id, mask_id):
    """只读条件反事实 query：只保留 condition 槽位原 token，其余有效位（模板/
    响应/图像占位）替换为 mask_id；与训练 `cross_text_all_mask_query` +
    `cross_text_mask_preserve_condition=True` 的口径一致。"""
    ids = torch.as_tensor(ids).long()
    if torch.is_tensor(condition_mask):
        cond = condition_mask.to(device=ids.device, dtype=torch.bool)
    else:
        cond = torch.as_tensor(condition_mask, dtype=torch.bool, device=ids.device)
    valid = ids != int(pad_id)
    hide = valid & ~cond
    return torch.where(hide, torch.full_like(ids, int(mask_id)), ids)


# ---------------------------------------------------------------------------
# 打分（模型前向只读）
# ---------------------------------------------------------------------------

def _encode_text_z(model, ids, pad_id, semantic_mask=None):
    z, valid = model.text_online(
        ids, pad_id=int(pad_id), semantic_mask=semantic_mask)
    return z, valid


def _cross_text_z(model, cfg, query_ids, img_z, img_valid, pad_id, mask_id,
                  semantic_mask):
    valid_q = query_ids != int(pad_id)
    q_z, _ = _encode_text_z(
        model, query_ids, pad_id, semantic_mask=semantic_mask)
    z = model.txt_from_img(
        q_z, img_z, q_valid=valid_q, source_valid=img_valid)
    if bool(getattr(cfg, "spt_enabled", False)) and getattr(model, "spt", None) is not None:
        mode = str(getattr(cfg, "spt_input_mode", "auto") or "auto")
        z0 = z if mode == "reader" else q_z
        z0_alt = z if mode == "auto" else None
        steps = int(getattr(cfg, "spt_steps", 0) or 0)
        out = model.spt(
            z0, c=img_z, steps=(steps if steps > 0 else None),
            source_valid=img_valid, target_valid=valid_q, z0_alt=z0_alt)
        z = out["z_final"]
    return z, valid_q


def score_response(model, z, valid, target_ids, response_mask, pad_id,
                   token_chunk=2048):
    """在 response_mask 位置计算 CE/top1/首 token 命中；返回 (ce_mean, top1, first_hit, n)。"""
    target_ids = target_ids.long()
    resp = response_mask.to(dtype=torch.bool) & (target_ids != int(pad_id))
    n = int(resp.sum().item())
    if n == 0:
        return None
    dev = z.device
    with torch.no_grad():
        h = model.text_decoder(
            z.to(dtype=torch.float32), valid=valid, return_logits=False)
        h_resp = h[resp]
        tgt = target_ids.to(dev)[resp]
        ce_parts, hit_parts = [], []
        for t0 in range(0, int(tgt.numel()), max(1, int(token_chunk))):
            t1 = min(int(tgt.numel()), t0 + max(1, int(token_chunk)))
            logits = model.text_decoder.head(h_resp[t0:t1]).float()
            ce_parts.append(F.cross_entropy(logits, tgt[t0:t1], reduction="none"))
            hit_parts.append(logits.argmax(dim=-1) == tgt[t0:t1])
        ce = torch.cat(ce_parts, dim=0)
        hit = torch.cat(hit_parts, dim=0)
    first_pos = int(torch.nonzero(resp.flatten(), as_tuple=False)[0].item())
    first_hit = bool(hit[0].item())
    return {
        "ce": float(ce.mean().detach().float().item()),
        "top1": float(hit.float().mean().item()),
        "first_hit": first_hit,
        "first_pos": first_pos,
        "n_tokens": n,
    }


def aggregate(records):
    """汇总有序 (cond, target) 记录：own/swap CE、命中与条件识别准确率。"""
    by_target = defaultdict(list)
    by_pair = defaultdict(dict)
    for rec in records:
        by_target[rec["target_kind"]].append(rec)
        by_pair[(rec["pair_id"], rec["cond_kind"])][rec["target_kind"]] = rec
    per_target = {}
    for kind, recs in sorted(by_target.items()):
        own = [r for r in recs if r["own"]]
        swap = [r for r in recs if not r["own"]]
        def _mean(rows, key):
            vals = [r[key] for r in rows if r.get(key) is not None]
            return (sum(vals) / len(vals)) if vals else None
        per_target[kind] = {
            "n_own": len(own), "n_swap": len(swap),
            "own_ce": _mean(own, "ce"), "swap_ce": _mean(swap, "ce"),
            "own_top1": _mean(own, "top1"), "swap_top1": _mean(swap, "top1"),
            "own_first_hit": _mean(own, "first_hit"),
            "swap_first_hit": _mean(swap, "first_hit"),
        }
        if per_target[kind]["own_ce"] is not None and per_target[kind]["swap_ce"] is not None:
            per_target[kind]["ce_advantage"] = (
                per_target[kind]["swap_ce"] - per_target[kind]["own_ce"])
        else:
            per_target[kind]["ce_advantage"] = None
    # 条件识别：对每个 (pair_id, cond_kind)，选 CE 最小的 target_kind。
    ident_hits, ident_total = 0, 0
    for (_pid, cond_kind), targets in by_pair.items():
        scored = [(rec["ce"], tk) for tk, rec in targets.items() if rec.get("ce") is not None]
        if not scored:
            continue
        scored.sort(key=lambda x: (x[0], x[1]))
        ident_total += 1
        if scored[0][1] == cond_kind:
            ident_hits += 1
    own_all = [r for r in records if r["own"] and r.get("ce") is not None]
    swap_all = [r for r in records if (not r["own"]) and r.get("ce") is not None]
    overall = {
        "n_records": len(records),
        "own_ce": (sum(r["ce"] for r in own_all) / len(own_all)) if own_all else None,
        "swap_ce": (sum(r["ce"] for r in swap_all) / len(swap_all)) if swap_all else None,
        "condition_identification_acc": (
            ident_hits / ident_total) if ident_total else None,
        "n_ident": ident_total,
    }
    if overall["own_ce"] is not None and overall["swap_ce"] is not None:
        overall["ce_advantage"] = overall["swap_ce"] - overall["own_ce"]
    return {"overall": overall, "per_target_kind": per_target}


# ---------------------------------------------------------------------------
# 数据读取与运行入口
# ---------------------------------------------------------------------------

def _read_rows(path):
    path = str(path)
    if path.endswith(".jsonl"):
        rows = []
        with open(path, "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if line:
                    rows.append(json.loads(line))
        return rows
    from datasets import load_dataset
    ds = load_dataset("parquet", data_files=[path], split="train")
    return [dict(row) for row in ds]


def _image_tensor(image, image_size, device):
    from PIL import Image
    from data_prepare.hf_datasets import image_transform
    if isinstance(image, str):
        image = Image.open(image).convert("RGB")
    elif isinstance(image, dict) and image.get("path"):
        image = Image.open(image["path"]).convert("RGB")
    elif hasattr(image, "convert"):
        image = image.convert("RGB")
    else:
        raise ValueError(f"无法解码图像类型 {type(image).__name__}")
    x = image_transform(image, int(image_size), train=False)
    return x.unsqueeze(0).to(device)


def run_eval(ckpt_path, data_path, *, device="auto", max_pairs=0,
             chat_template=None, image_key="image", messages_key="messages_json",
             pair_key="pair_id", kind_key="format_kind", limit_rows=0,
             text_len=None, text_tower_segment=None, resize_text_pos_embed=True):
    from dev.common.ckpt import build_model, load_blob
    from data_prepare.hf_datasets import DEFAULT_CHAT_TEMPLATE, render_chat_template

    dev = torch.device(
        "cuda" if (str(device) == "auto" and torch.cuda.is_available())
        else ("cpu" if str(device) == "auto" else str(device)))
    blob = load_blob(ckpt_path)
    overrides = {}
    if text_len is not None:
        overrides["text_max_len"] = int(text_len)
    if text_tower_segment is not None:
        overrides["text_tower_segment"] = bool(text_tower_segment)
    cfg, tok, model = build_model(
        blob, dev, cfg_overrides=overrides,
        resize_text_pos_embed=bool(resize_text_pos_embed))
    pad_id = int(getattr(tok, "pad_id", 0))
    mask_id = int(getattr(tok, "mask_id", 4))
    text_len = int(getattr(cfg, "text_len", 64))
    spec = dict(DEFAULT_CHAT_TEMPLATE)
    spec.update({
        "align_roles": ["assistant"],
        "align_tool_calls": True,
        "include_input_image": False,
        "user_prompt": "",
        "messages_key": messages_key,
    })
    if chat_template:
        spec.update(chat_template)
    rows = _read_rows(data_path)
    if limit_rows:
        rows = rows[:int(limit_rows)]
    pairs = defaultdict(list)
    for row in rows:
        pairs[str(row.get(pair_key, "0"))].append(row)
    pair_ids = sorted(pairs.keys())
    if max_pairs:
        pair_ids = pair_ids[:int(max_pairs)]
    records, failures = [], []
    for pid in pair_ids:
        members = pairs[pid]
        rendered = []
        for row in members:
            msgs = _as_message_list(row.get(messages_key))
            out = render_chat_template(
                tok, msgs, text_len, pad_id, chat_template=spec)
            rendered.append({
                "kind": str(row.get(kind_key, "")),
                "messages": msgs,
                "ids": torch.tensor(out["ids"], dtype=torch.long),
                "response_mask": torch.tensor(out["alignment_mask"], dtype=torch.bool),
                "condition_mask": torch.tensor(out["condition_mask"], dtype=torch.bool),
            })
        image = members[0].get(image_key)
        img_x = _image_tensor(image, int(cfg.image_size), dev)
        with torch.no_grad():
            img_z, img_valid = model.image_online(img_x)
        for src in rendered:
            for tgt in rendered:
                msgs = swap_condition_parts(tgt["messages"], src["messages"])
                out = render_chat_template(
                    tok, msgs, text_len, pad_id, chat_template=spec)
                ids = torch.tensor(out["ids"], dtype=torch.long)
                resp = torch.tensor(out["alignment_mask"], dtype=torch.bool)
                if int(resp.sum().item()) == 0:
                    failures.append({"pair_id": pid, "cond": src["kind"],
                                     "target": tgt["kind"], "reason": "empty_response"})
                    continue
                cond_mask = torch.tensor(out["condition_mask"], dtype=torch.bool)
                query = mask_condition_query(
                    ids, cond_mask, pad_id, mask_id).unsqueeze(0).to(dev)
                sem = resp.unsqueeze(0).to(dev)
                z, valid = _cross_text_z(
                    model, cfg, query, img_z, img_valid, pad_id, mask_id, sem)
                scored = score_response(
                    model, z, valid, ids.unsqueeze(0).to(dev), resp.unsqueeze(0).to(dev),
                    pad_id)
                if scored is None:
                    failures.append({"pair_id": pid, "cond": src["kind"],
                                     "target": tgt["kind"], "reason": "no_tokens"})
                    continue
                records.append({
                    "pair_id": pid,
                    "cond_kind": src["kind"],
                    "target_kind": tgt["kind"],
                    "own": src["kind"] == tgt["kind"],
                    **scored,
                })
    summary = aggregate(records)
    return {
        "schema": SCHEMA,
        "ckpt": str(ckpt_path),
        "data": str(data_path),
        "device": str(dev),
        "text_len": text_len,
        "n_pairs": len(pair_ids),
        "summary": summary,
        "records": records,
        "failures": failures,
        "boundaries": (
            "只读单 ckpt 描述性评测；own/swap 差与识别率不证明格式泛化、训练收敛或因果收益。"
        ),
    }


def self_test():
    """纯函数 CPU 自检：条件交换、条件保持 query、聚合恒等。"""
    msgs_a = [
        {"role": "user", "content": [
            {"type": "text", "text": "Describe this image."},
            {"type": "format_instruction", "text": "Reply in JSON."},
        ]},
        {"role": "assistant", "content": [{"type": "text", "text": "{\"caption\": \"a\"}"}]},
    ]
    msgs_b = [
        {"role": "user", "content": [
            {"type": "text", "text": "Describe this image."},
            {"type": "tool_schema", "tools": [{"name": "describe_image"}]},
        ]},
        {"role": "assistant", "tool_calls": [{"name": "describe_image",
                                              "arguments": {"caption": "a"}}]},
    ]
    swapped = swap_condition_parts(msgs_a, msgs_b)
    cond_types = [p["type"] for p in condition_parts(swapped)]
    assert cond_types == ["tool_schema"], cond_types
    assert condition_parts(swapped)[0]["tools"][0]["name"] == "describe_image"
    ids = torch.tensor([1, 2, 3, 4, 5, 0])
    resp = torch.tensor([False, False, False, True, True, False])
    q = mask_response_query(ids, resp, pad_id=0, mask_id=99)
    assert q.tolist() == [1, 2, 3, 99, 99, 0], q.tolist()
    cond = torch.tensor([False, False, True, True, False, False])
    q2 = mask_condition_query(ids, cond, pad_id=0, mask_id=99)
    assert q2.tolist() == [99, 99, 3, 4, 99, 0], q2.tolist()
    recs = [
        {"pair_id": "0", "cond_kind": "plain", "target_kind": "plain", "own": True,
         "ce": 1.0, "top1": 0.5, "first_hit": True},
        {"pair_id": "0", "cond_kind": "plain", "target_kind": "json", "own": False,
         "ce": 2.0, "top1": 0.1, "first_hit": False},
        {"pair_id": "0", "cond_kind": "json", "target_kind": "plain", "own": False,
         "ce": 2.5, "top1": 0.1, "first_hit": False},
        {"pair_id": "0", "cond_kind": "json", "target_kind": "json", "own": True,
         "ce": 0.5, "top1": 0.7, "first_hit": True},
    ]
    agg = aggregate(recs)
    assert agg["overall"]["condition_identification_acc"] == 1.0
    assert agg["overall"]["ce_advantage"] > 0
    assert agg["per_target_kind"]["json"]["own_ce"] == 0.5
    return {"ok": True, "schema": SCHEMA, "summary": agg["overall"]}
