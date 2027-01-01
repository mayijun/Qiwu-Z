"""DEV §2.2.343 GPT-P grounded phrase-edit + GRA 训练辅助（opt-in）。

`grounded_phrase_batch` 从 batch_fn.last_regions（grounded_phrase 数据流提供的
region_meta）构造：
- ``query``: 只把 target 短语 token 位置替换为 mask_id 的 query token ids；
- ``target_mask``: 参与短语补全 CE 与 GRA 的 target token 位置；
- ``groups``: 每个样本的 grounding group 列表（token_positions / patch_indices），
  供 ``CrossModalReader.region_attention_loss`` 计算区域注意力质量 log-loss；
- 空 target/空区域时返回 None（该 batch 不产生监督项）。
区域标签只用于训练期 loss 构造；推理前向不含任何区域输入。
"""
from __future__ import annotations

import torch


def grounded_phrase_batch(txt, region_meta, pad_id, mask_id, valid_t, device):
    B, L = txt.shape
    mask = torch.zeros((B, L), dtype=torch.bool, device=device)
    groups_out = []
    total_targets = 0
    for b in range(B):
        meta = region_meta[b] if (region_meta is not None
                                  and b < len(region_meta)) else None
        groups_b = []
        if isinstance(meta, dict):
            for group in meta.get("groups") or []:
                pos = []
                for p in group.get("token_positions") or []:
                    p = int(p)
                    if (0 <= p < L and bool(valid_t[b, p])
                            and int(txt[b, p]) != int(pad_id)):
                        pos.append(p)
                reg = sorted({int(j) for j in group.get("patch_indices") or []
                              if int(j) >= 0})
                if pos and reg:
                    pos = sorted(set(pos))
                    groups_b.append({"token_positions": pos,
                                     "patch_indices": reg})
                    for p in pos:
                        mask[b, p] = True
                    total_targets += len(pos)
        groups_out.append(groups_b)
    if total_targets == 0:
        return None
    query = txt.masked_fill(mask, int(mask_id))
    return query, mask, groups_out, int(total_targets)
