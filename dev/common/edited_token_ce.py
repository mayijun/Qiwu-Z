"""编辑位置 token 级 decoder CE/top1 审计（``dev/probe.py edited_token_ce`` 的逻辑库）。

通用口径（不绑定具体 ckpt、run、数据集或实验编号）：

* 输入是 row-level 最小对特征包（C783 风格 ``.pt``）：至少含
  ``text_ids [N,L]``、``image_index [N]``、``subtype [N]``、
  ``variant_id [N]``（形如 ``pair_name|A`` / ``pair_name|B``），
  可选 ``category``、``text_length``。
* 行过滤与正式 same-modal bundle 的构造口径一致：``text_length >= text_len``
  的截断行剔除；可选传入 multicap 风格特征包，只保留 ``image_index`` 出现在
  ``caption_index == 0`` 的 base caption 图像集合内的行。
* 两种 donor 语义：

  - ``roll``：在过滤后的完整行序上做全局 ``roll-by-1``，
    ``donor_fpos[p] = (p - 1) % n_filtered``，复现 same-modal bundle 的
    ``decoder_ce_base`` 口径（同图对立句或相邻最小对句的 Z）；
  - ``pair``：同一 ``(image_index, pair_id)`` 下 A/B 互为 donor，
    是语义最干净的同对对照；对端被过滤时该行在 pair 臂计数排除。

* 对每个目标行，分别用 own Z 与 donor Z 对 **own token ids** 计算逐 token
  CE/top1（fp32），再分三类位置聚合：编辑位置（own/donor ids 不同且非
  pad）、共享位置（相同且非 pad）、全部有效位置。行均 CE 满足恒等分解::

      all_delta = (n_edit * edit_delta + n_common * common_delta) / n_valid

* 统计单位是行；CI 按 ``image_index`` 做 cluster bootstrap（复用
  ``semantic_alignment_probe._cluster_boot`` 的既有口径：先按图像聚合成行均值，
  再对图像簇有放回抽样）。

这是只读测量工具：不训练、不改权重、不产生门禁结论。单窗口、单 checkpoint
的结果只是描述性证据，不证明互信息、因果或跨 seed 稳定性。
"""
from __future__ import annotations

import os
from collections import Counter
from typing import Any

import torch
import torch.nn.functional as F

from dev.common.semantic_alignment_probe import _cluster_boot

SCHEMA = "edited-token-ce/v1"

DONOR_SEMANTICS = {
    "roll": "过滤后完整行序上的全局 roll-by-1：donor_fpos=(p-1)%n；"
            "与 same-modal bundle decoder_ce_base 同口径",
    "pair": "同一 (image_index, pair_id) 下对立 member（A<->B）的 Z；"
            "目标 token 仍是 own ids",
}


# ---------------------------------------------------------------------------
# 输入解析与行序
# ---------------------------------------------------------------------------

def parse_name_path(spec: str) -> tuple[str, str]:
    """解析 ``name=path`` / ``name:path``；无分隔符时 name 取文件主名。"""
    for sep in ("=", ":"):
        if sep in spec:
            name, path = spec.split(sep, 1)
            name, path = name.strip(), path.strip()
            if name and path:
                return name, path
    path = spec.strip()
    return os.path.splitext(os.path.basename(path))[0], path


def load_pair_blob(path: str) -> dict:
    blob = torch.load(path, map_location="cpu", weights_only=False)
    if not isinstance(blob, dict):
        raise SystemExit(f"{path} 不是特征字典（得到 {type(blob).__name__}）")
    missing = [k for k in ("text_ids", "image_index", "subtype", "variant_id") if k not in blob]
    if missing:
        raise SystemExit(f"{path} 缺少必需键 {missing}；需要 C783 风格 row-level 特征包")
    return blob


def base_image_set(multicap_blob: dict) -> set[int]:
    """multicap 风格包中 caption_index==0 对应的 image_index 集合。"""
    if "image_index" not in multicap_blob or "caption_index" not in multicap_blob:
        raise SystemExit("base-map 特征包需要 image_index 与 caption_index")
    img = multicap_blob["image_index"].long().flatten()
    cap = multicap_blob["caption_index"].long().flatten()
    return {int(img[r]) for r in range(img.numel()) if int(cap[r]) == 0}


def _as_str_list(value: Any, n: int) -> list[str]:
    if torch.is_tensor(value):
        value = value.detach().cpu().tolist()
    if isinstance(value, (list, tuple)):
        return [str(x) for x in value]
    return [str(value)] * n


def filter_rows(blob: dict, *, text_len: int = 64,
                base_images: set[int] | None = None) -> list[dict]:
    """按正式 bundle 口径过滤并保持源行序；每个元素是一行的轻量记录。

    ``fpos`` 是过滤后完整序列中的位置（roll donor 在该坐标系解析），
    ``src`` 是源特征包行号。
    """
    ids = blob["text_ids"].long()
    n = int(ids.shape[0])
    if int(blob["image_index"].shape[0]) != n:
        raise SystemExit("text_ids 与 image_index 行数不一致")
    images = blob["image_index"].long().flatten()
    subtypes = _as_str_list(blob["subtype"], n)
    vids = _as_str_list(blob["variant_id"], n)
    categories = _as_str_list(blob["category"], n) if "category" in blob else [""] * n
    lengths = blob.get("text_length")
    rows: list[dict] = []
    for r in range(n):
        if lengths is not None and text_len and int(lengths[r]) >= int(text_len):
            continue
        img = int(images[r])
        if base_images is not None and img not in base_images:
            continue
        vid = vids[r]
        if "|" not in vid:
            raise SystemExit(f"variant_id 需要 pair|A/B 形式，第 {r} 行得到 {vid!r}")
        pair_id, member = vid.rsplit("|", 1)
        rows.append({
            "fpos": len(rows), "src": r, "image": img,
            "subtype": subtypes[r], "category": categories[r],
            "pair_id": pair_id, "member": member.upper(),
            "ids": ids[r].clone(),
        })
    return rows


def resolution_excluded(blob: dict, rows: list[dict], text_len: int,
                        base_images: set[int] | None) -> dict[str, int]:
    """统计过滤原因（用于报告的可追溯性）。"""
    n = int(blob["text_ids"].shape[0])
    lengths = blob.get("text_length")
    images = blob["image_index"].long().flatten()
    excluded = Counter()
    kept_src = {row["src"] for row in rows}
    for r in range(n):
        if r in kept_src:
            continue
        if lengths is not None and text_len and int(lengths[r]) >= int(text_len):
            excluded["truncated_text_length_ge_limit"] += 1
        elif base_images is not None and int(images[r]) not in base_images:
            excluded["image_without_caption0_base"] += 1
        else:
            excluded["other"] += 1
    return dict(excluded)


def roll_donors(n_rows: int) -> list[int]:
    """与 ``torch.roll(arange(n), 1)`` 完全一致的 donor 位置映射。"""
    return [(p - 1) % n_rows for p in range(n_rows)]


def pair_donors(rows: list[dict]) -> list[int | None]:
    """同图同 pair_id 下对立 member 的 fpos；缺失/重复时为 None。"""
    index: dict[tuple[int, str, str], int] = {}
    collisions: set[tuple[int, str, str]] = set()
    for row in rows:
        key = (row["image"], row["pair_id"], row["member"])
        if key in index:
            collisions.add(key)
        index[key] = row["fpos"]
    donors: list[int | None] = []
    for row in rows:
        other = "B" if row["member"] == "A" else "A" if row["member"] == "B" else ""
        key = (row["image"], row["pair_id"], other)
        d = index.get(key)
        if key in collisions:
            donors.append(None)
        else:
            donors.append(d)
    return donors


def select_targets(rows: list[dict], subtypes: set[str] | None) -> list[dict]:
    if not subtypes:
        return list(rows)
    return [row for row in rows if row["subtype"] in subtypes]


# ---------------------------------------------------------------------------
# 模型计算（fp32 逐 token CE；分块避免 235k 词表 logits 爆内存）
# ---------------------------------------------------------------------------

def encode_rows(model, rows: list[dict], needed_fpos: set[int], pad_id: int,
                *, batch_texts: int = 64, device: str | torch.device = "cpu") -> dict[int, torch.Tensor]:
    """把所需行的 text_ids 编码为 Z；返回 fpos -> z [L,D]（CPU fp32）。"""
    needed = sorted(needed_fpos)
    zmap: dict[int, torch.Tensor] = {}
    dev = torch.device(device)
    with torch.no_grad():
        for s in range(0, len(needed), max(1, batch_texts)):
            chunk = needed[s:s + max(1, batch_texts)]
            x = torch.stack([rows[f]["ids"] for f in chunk], dim=0).long().to(dev)
            z, _valid = model.text_online(x, pad_id=int(pad_id))
            z = z.float().cpu()
            for j, fpos in enumerate(chunk):
                zmap[fpos] = z[j]
    return zmap


def token_ce_top1(model, z: torch.Tensor, ids: torch.Tensor, pad_id: int,
                  *, device: str | torch.device = "cpu",
                  row_batch: int = 8, token_chunk: int = 2048
                  ) -> tuple[torch.Tensor, torch.Tensor]:
    """z [N,L,D]、ids [N,L] -> 逐 token CE [N,L]（无效位为 0）与命中 bool [N,L]。

    decoder 在 valid 位置输出 h，head 的词表 logits 按 token_chunk 分块计算并
    立即归约，避免 ``N*L*vocab`` fp32 logits 一次性驻留（大词表下可达数 GB）。
    """
    n, length = ids.shape
    ce_out = torch.zeros(n, length, dtype=torch.float32)
    hit_out = torch.zeros(n, length, dtype=torch.bool)
    dev = torch.device(device)
    for s in range(0, n, max(1, row_batch)):
        e = min(n, s + max(1, row_batch))
        z_b = z[s:e].to(device=dev, dtype=torch.float32)
        ids_b = ids[s:e].long()
        valid_cpu = ids_b != int(pad_id)
        valid_dev = valid_cpu.to(dev)
        with torch.no_grad():
            h = model.text_decoder(z_b, valid=valid_dev, return_logits=False)
            h_valid = h[valid_dev]
            target = ids_b[valid_cpu].to(dev)
            ce_parts: list[torch.Tensor] = []
            hit_parts: list[torch.Tensor] = []
            for t0 in range(0, int(target.numel()), max(1, token_chunk)):
                t1 = min(int(target.numel()), t0 + max(1, token_chunk))
                logits = model.text_decoder.head(h_valid[t0:t1]).float()
                tgt = target[t0:t1]
                ce_parts.append(F.cross_entropy(logits, tgt, reduction="none"))
                hit_parts.append(logits.argmax(dim=-1) == tgt)
            ce_flat = torch.cat(ce_parts, dim=0).cpu()
            hit_flat = torch.cat(hit_parts, dim=0).cpu()
        ce_b = torch.zeros(e - s, length, dtype=torch.float32)
        hit_b = torch.zeros(e - s, length, dtype=torch.bool)
        ce_b[valid_cpu] = ce_flat
        hit_b[valid_cpu] = hit_flat
        ce_out[s:e] = ce_b
        hit_out[s:e] = hit_b
    return ce_out, hit_out


# ---------------------------------------------------------------------------
# 纯统计：位置掩码、行级聚合、cluster bootstrap
# ---------------------------------------------------------------------------

def position_masks(own_ids: torch.Tensor, donor_ids: torch.Tensor, pad_id: int
                   ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """返回 valid / edit / common 三个 [N,L] bool 掩码。"""
    valid = own_ids != int(pad_id)
    edit = valid & (own_ids != donor_ids)
    common = valid & (own_ids == donor_ids)
    return valid, edit, common


def _masked_row_mean(values: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    """每行 mask 位置上的均值；mask 计数为 0 的行返回 NaN。"""
    m = mask.to(values.dtype)
    total = (values * m).sum(dim=1)
    count = m.sum(dim=1)
    return torch.where(count > 0, total / count.clamp_min(1.0),
                       torch.full_like(total, float("nan")))


def compute_row_stats(ce_own: torch.Tensor, hit_own: torch.Tensor,
                      ce_donor: torch.Tensor, hit_donor: torch.Tensor,
                      own_ids: torch.Tensor, donor_ids: torch.Tensor,
                      pad_id: int) -> dict[str, torch.Tensor]:
    """把逐 token CE/hit 聚合为行级位置类均值。

    所有返回张量第一维为行；某行没有编辑位置时 ``edit_*`` 为 NaN。
    """
    valid, edit, common = position_masks(own_ids, donor_ids, pad_id)
    hit_own_f = hit_own.to(torch.float32)
    hit_donor_f = hit_donor.to(torch.float32)
    n_valid = valid.sum(dim=1).long()
    n_edit = edit.sum(dim=1).long()
    n_common = common.sum(dim=1).long()
    return {
        "n_valid": n_valid,
        "n_edit": n_edit,
        "n_common": n_common,
        "edit_ce_own": _masked_row_mean(ce_own, edit),
        "edit_ce_donor": _masked_row_mean(ce_donor, edit),
        "edit_hit_own": _masked_row_mean(hit_own_f, edit),
        "edit_hit_donor": _masked_row_mean(hit_donor_f, edit),
        "common_ce_own": _masked_row_mean(ce_own, common),
        "common_ce_donor": _masked_row_mean(ce_donor, common),
        "all_ce_own": _masked_row_mean(ce_own, valid),
        "all_ce_donor": _masked_row_mean(ce_donor, valid),
        "all_hit_own": _masked_row_mean(hit_own_f, valid),
        "all_hit_donor": _masked_row_mean(hit_donor_f, valid),
    }


def decomposition_residual(stats: dict[str, torch.Tensor]) -> float:
    """恒等分解的最大绝对残差（测试/自检用）。

    ``all_own*n_valid == edit_own*n_edit + common_own*n_common``（donor 同理，
    delta 同理）；NaN 行跳过。
    """
    nv = stats["n_valid"].double()
    ne = stats["n_edit"].double()
    nc = stats["n_common"].double()
    worst = 0.0
    lhs = stats["all_ce_own"].double() * nv
    rhs = stats["edit_ce_own"].double().nan_to_num() * ne + stats["common_ce_own"].double().nan_to_num() * nc
    worst = max(worst, float((lhs - rhs).abs().max()))
    lhs = stats["all_ce_donor"].double() * nv
    rhs = stats["edit_ce_donor"].double().nan_to_num() * ne + stats["common_ce_donor"].double().nan_to_num() * nc
    worst = max(worst, float((lhs - rhs).abs().max()))
    delta_all = stats["all_ce_own"] - stats["all_ce_donor"]
    delta_edit = stats["edit_ce_own"] - stats["edit_ce_donor"]
    delta_common = stats["common_ce_own"] - stats["common_ce_donor"]
    lhs = delta_all.double() * nv
    rhs = delta_edit.double().nan_to_num() * ne + delta_common.double().nan_to_num() * nc
    worst = max(worst, float((lhs - rhs).abs().max()))
    return worst


def _mean_finite(values: torch.Tensor, mask: torch.Tensor) -> float | None:
    selected = values[mask & torch.isfinite(values)]
    return float(selected.mean()) if selected.numel() else None


def _block(own: torch.Tensor, donor: torch.Tensor, cid: torch.Tensor,
           row_mask: torch.Tensor, n_clusters: int, reps: int, seed: int,
           *, own_hit: torch.Tensor | None = None,
           donor_hit: torch.Tensor | None = None) -> dict[str, Any]:
    """一个位置类的汇总：均值、delta cluster bootstrap CI、改善/恶化/平手计数。"""
    finite = row_mask & torch.isfinite(own) & torch.isfinite(donor)
    delta = own - donor
    boot = _cluster_boot(delta, cid, finite, n_clusters, int(reps), int(seed))
    out: dict[str, Any] = {
        "n_rows": int(finite.sum()),
        "ce_own_mean": _mean_finite(own, finite),
        "ce_donor_mean": _mean_finite(donor, finite),
        "ce_delta_own_minus_donor": boot,
    }
    d = delta[finite]
    out["ce_improved_lt0"] = int((d < 0).sum())
    out["ce_worsened_gt0"] = int((d > 0).sum())
    out["ce_tie_eq0"] = int((d == 0).sum())
    if own_hit is not None and donor_hit is not None:
        h_finite = finite & torch.isfinite(own_hit) & torch.isfinite(donor_hit)
        h_delta = own_hit - donor_hit
        out["top1_own_mean"] = _mean_finite(own_hit, h_finite)
        out["top1_donor_mean"] = _mean_finite(donor_hit, h_finite)
        out["top1_delta_own_minus_donor"] = _cluster_boot(
            h_delta, cid, h_finite, n_clusters, int(reps), int(seed) + 1)
    return out


def _group_record(group: str, subtype: str, member: str, idx: torch.Tensor,
                  stats: dict[str, torch.Tensor], cid: torch.Tensor,
                  n_clusters: int, reps: int, seed_offset: int) -> dict[str, Any]:
    group_mask = torch.zeros(stats["n_valid"].numel(), dtype=torch.bool)
    group_mask[idx] = True
    edit_present = group_mask & (stats["n_edit"] > 0)
    common_present = group_mask & (stats["n_common"] > 0)
    all_present = group_mask & (stats["n_valid"] > 0)
    group_cid = cid[group_mask]
    n_images = int(torch.unique(group_cid).numel()) if group_cid.numel() else 0
    n_group = int(group_mask.sum())
    off = seed_offset

    def next_seed() -> int:
        nonlocal off
        off += 17
        return seed_offset * 1009 + off

    return {
        "group": group,
        "subtype": subtype,
        "member": member,
        "n_rows": n_group,
        "n_images": n_images,
        "mean_valid_tokens": float(stats["n_valid"][group_mask].float().mean()) if n_group else None,
        "mean_edit_tokens": float(stats["n_edit"][group_mask].float().mean()) if n_group else None,
        "edit": _block(stats["edit_ce_own"], stats["edit_ce_donor"], cid, edit_present,
                       n_clusters, reps, next_seed(),
                       own_hit=stats["edit_hit_own"], donor_hit=stats["edit_hit_donor"]),
        "common": _block(stats["common_ce_own"], stats["common_ce_donor"], cid, common_present,
                         n_clusters, reps, next_seed()),
        "all_valid": _block(stats["all_ce_own"], stats["all_ce_donor"], cid, all_present,
                            n_clusters, reps, next_seed(),
                            own_hit=stats["all_hit_own"], donor_hit=stats["all_hit_donor"]),
    }


def aggregate(rows: list[dict], stats: dict[str, torch.Tensor],
              cid: torch.Tensor, n_clusters: int, *,
              bootstrap: int = 2000, seed: int = 0) -> dict[str, Any]:
    """按 (subtype, member) 与 subtype 合并组汇总，并给整体 overall。"""
    n = len(rows)
    subtypes = sorted({row["subtype"] for row in rows})
    groups: list[dict[str, Any]] = []
    gi = 0
    for subtype in subtypes:
        sub_idx = torch.tensor([i for i, row in enumerate(rows) if row["subtype"] == subtype],
                               dtype=torch.long)
        members = sorted({rows[int(i)]["member"] for i in sub_idx.tolist()})
        for member in members:
            idx = torch.tensor([i for i in sub_idx.tolist() if rows[i]["member"] == member],
                               dtype=torch.long)
            groups.append(_group_record(f"{subtype}|{member}", subtype, member, idx,
                                        stats, cid, n_clusters, bootstrap,
                                        seed + 10000 * (gi + 1)))
            gi += 1
        groups.append(_group_record(f"{subtype}|ALL", subtype, "ALL", sub_idx,
                                    stats, cid, n_clusters, bootstrap,
                                    seed + 10000 * (gi + 1)))
        gi += 1
    overall_idx = torch.arange(n, dtype=torch.long)
    overall = _group_record("ALL", "*", "ALL", overall_idx, stats, cid, n_clusters,
                            bootstrap, seed + 90000)
    return {"overall": overall, "by_group": groups}


# ---------------------------------------------------------------------------
# 单 donor 臂编排（模型计算 + 纯统计）
# ---------------------------------------------------------------------------

def evaluate_donor(donor_name: str, rows: list[dict], targets: list[dict],
                   donor_fpos_all: list[int | None], zmap: dict[int, torch.Tensor],
                   model, pad_id: int, *, device: str, batch_texts: int,
                   row_batch: int, token_chunk: int, bootstrap: int, seed: int,
                   cid_all: torch.Tensor, n_clusters: int) -> dict[str, Any]:
    target_index = {row["fpos"]: i for i, row in enumerate(rows)}
    aligned: list[tuple[int, int]] = []
    excluded_missing = 0
    for t in targets:
        d = donor_fpos_all[t["fpos"]]
        if d is None:
            excluded_missing += 1
            continue
        aligned.append((target_index[t["fpos"]], d))
    if not aligned:
        return {
            "donor": donor_name,
            "donor_semantics": DONOR_SEMANTICS[donor_name],
            "n_rows": 0,
            "excluded_missing_sibling": excluded_missing,
            "overall": None, "by_group": [],
        }
    t_positions = [p for p, _ in aligned]
    d_positions = [d for _, d in aligned]
    ids_t = torch.stack([rows[p]["ids"] for p in t_positions], dim=0).long()
    ids_d = torch.stack([rows[d]["ids"] for d in d_positions], dim=0).long()
    z_own = torch.stack([zmap[p] for p in t_positions], dim=0)
    z_donor = torch.stack([zmap[d] for d in d_positions], dim=0)

    ce_own, hit_own = token_ce_top1(
        model, z_own, ids_t, pad_id, device=device,
        row_batch=row_batch, token_chunk=token_chunk)
    ce_donor, hit_donor = token_ce_top1(
        model, z_donor, ids_t, pad_id, device=device,
        row_batch=row_batch, token_chunk=token_chunk)

    stats = compute_row_stats(ce_own, hit_own, ce_donor, hit_donor,
                              ids_t, ids_d, pad_id)
    cid_t = cid_all[torch.tensor(t_positions, dtype=torch.long)]
    target_rows = [rows[p] for p in t_positions]
    agg = aggregate(target_rows, stats, cid_t, n_clusters,
                    bootstrap=bootstrap, seed=seed + (1 if donor_name == "roll" else 2))
    return {
        "donor": donor_name,
        "donor_semantics": DONOR_SEMANTICS[donor_name],
        "n_rows": len(target_rows),
        "excluded_missing_sibling": excluded_missing,
        "decomposition_max_abs_residual": decomposition_residual(stats),
        **agg,
    }


def evaluate_arm(name: str, pair_path: str, blob: dict, model, pad_id: int, *,
                 base_images: set[int] | None, base_map_path: str | None,
                 subtypes: set[str] | None, donors: list[str],
                 text_len: int, device: str, batch_texts: int,
                 row_batch: int, token_chunk: int, bootstrap: int, seed: int,
                 max_target_rows: int = 0
                 ) -> dict[str, Any]:
    rows = filter_rows(blob, text_len=text_len, base_images=base_images)
    excluded = resolution_excluded(blob, rows, text_len, base_images)
    targets = select_targets(rows, subtypes)
    if max_target_rows and max_target_rows > 0:
        targets = targets[:int(max_target_rows)]
    if not targets:
        raise SystemExit(f"arm {name}: 过滤/子类型选择后没有目标行（subtypes={sorted(subtypes or [])}）")

    images_t = torch.tensor([row["image"] for row in rows], dtype=torch.long)
    unique_images, cid_all = torch.unique(images_t, return_inverse=True)
    n_clusters = int(unique_images.numel())

    donor_maps: dict[str, list[int | None]] = {}
    if "roll" in donors:
        donor_maps["roll"] = roll_donors(len(rows))
    if "pair" in donors:
        donor_maps["pair"] = pair_donors(rows)

    needed: set[int] = {row["fpos"] for row in targets}
    for dmap in donor_maps.values():
        for t in targets:
            d = dmap[t["fpos"]]
            if d is not None:
                needed.add(d)
    zmap = encode_rows(model, rows, needed, pad_id,
                       batch_texts=batch_texts, device=device)

    donor_results: dict[str, Any] = {}
    for dn in donors:
        donor_results[dn] = evaluate_donor(
            dn, rows, targets, donor_maps[dn], zmap, model, pad_id,
            device=device, batch_texts=batch_texts, row_batch=row_batch,
            token_chunk=token_chunk, bootstrap=bootstrap, seed=seed,
            cid_all=cid_all, n_clusters=n_clusters)

    return {
        "pairs_feats": os.path.abspath(pair_path),
        "pairs_feats_bytes": os.path.getsize(pair_path),
        "base_map_feats": os.path.abspath(base_map_path) if base_map_path else None,
        "n_source_rows": int(blob["text_ids"].shape[0]),
        "n_filtered_rows": len(rows),
        "excluded": excluded,
        "n_images_filtered": n_clusters,
        "selected_subtypes": sorted(subtypes) if subtypes else sorted({r["subtype"] for r in targets}),
        "n_target_rows": len(targets),
        "donors": donor_results,
    }


# ---------------------------------------------------------------------------
# CLI 编排
# ---------------------------------------------------------------------------

def run_cli(args) -> dict[str, Any]:
    if getattr(args, "self_test", False):
        return self_test(int(getattr(args, "seed", 0)))

    if not getattr(args, "ckpt", ""):
        raise SystemExit("需要 --ckpt（或使用 --self-test）")
    if not args.pairs_feats:
        raise SystemExit("至少需要一个 --pairs-feats name=path")

    torch.set_num_threads(max(1, int(args.threads)))
    from dev.common.ckpt import build_model, load_blob

    ckpt_path = args.ckpt
    blob = load_blob(ckpt_path)
    _cfg, tok, model = build_model(blob, torch.device("cpu"), eval_mode=True)
    device = torch.device(args.device)
    model.to(device)
    pad_id = int(args.pad_id) if int(args.pad_id) >= 0 else int(tok.pad_id)

    base_specs = {}
    for spec in args.base_map_feats:
        bn, bp = parse_name_path(spec)
        base_specs[bn] = bp
    default_base = base_specs.get("", None)

    subtypes = {s.strip() for s in str(args.subtypes).split(",") if s.strip()} or None
    donors = list(args.donor)

    arms: dict[str, Any] = {}
    for spec in args.pairs_feats:
        name, path = parse_name_path(spec)
        pair_blob = load_pair_blob(path)
        base_path = base_specs.get(name, default_base)
        base_images = base_image_set(torch.load(base_path, map_location="cpu", weights_only=False)) \
            if base_path else None
        arms[name] = evaluate_arm(
            name, path, pair_blob, model, pad_id,
            base_images=base_images, base_map_path=base_path,
            subtypes=subtypes, donors=donors, text_len=int(args.text_len),
            device=str(device), batch_texts=int(args.batch_texts),
            row_batch=int(args.row_batch), token_chunk=int(args.token_chunk),
            bootstrap=int(args.bootstrap), seed=int(args.seed),
            max_target_rows=int(getattr(args, "max_target_rows", 0) or 0))

    return {
        "schema": SCHEMA,
        "ckpt": os.path.abspath(ckpt_path),
        "ckpt_bytes": os.path.getsize(ckpt_path),
        "pad_id": pad_id,
        "args": {k: v for k, v in vars(args).items() if k != "self_test"},
        "sign_convention": "ce_delta = ce_own - ce_donor；负值表示正确 own Z 的 CE 更低（保留信号）；"
                           "top1_delta = top1_own - top1_donor，正值为好",
        "boundary": "只读描述性测量：单 ckpt、单 eval 窗口；cluster CI 只反映该窗口内按图像的"
                    "抽样不确定性，不证明跨 seed/跨 run 稳定性、互信息或因果；编辑位置通常只有"
                    "1-3 个 token，行均 CE 会被共享位置稀释，编辑位口径用于定位该效应。",
        "arms": arms,
    }


def summarize_report(report: dict[str, Any]) -> dict[str, Any]:
    """CLI 终端摘要：每 arm/donor 下每个 subtype 组的编辑位与全行 delta。"""
    summary: dict[str, Any] = {"schema": report.get("schema"), "arms": {}}
    for name, arm in (report.get("arms") or {}).items():
        arm_sum: dict[str, Any] = {
            "n_filtered_rows": arm.get("n_filtered_rows"),
            "n_target_rows": arm.get("n_target_rows"),
            "donors": {},
        }
        for dn, don in (arm.get("donors") or {}).items():
            groups = []
            for g in don.get("by_group", []):
                if g["member"] not in ("ALL",):
                    continue
                edit = g.get("edit") or {}
                allv = g.get("all_valid") or {}
                groups.append({
                    "subtype": g["subtype"],
                    "n_rows": g["n_rows"],
                    "mean_edit_tokens": g.get("mean_edit_tokens"),
                    "edit_ce_delta": (edit.get("ce_delta_own_minus_donor") or {}).get("delta"),
                    "edit_ci95": (edit.get("ce_delta_own_minus_donor") or {}).get("ci95"),
                    "edit_improved/worsened/tie": [
                        edit.get("ce_improved_lt0"), edit.get("ce_worsened_gt0"), edit.get("ce_tie_eq0")],
                    "all_ce_delta": (allv.get("ce_delta_own_minus_donor") or {}).get("delta"),
                    "all_ci95": (allv.get("ce_delta_own_minus_donor") or {}).get("ci95"),
                })
            arm_sum["donors"][dn] = {
                "n_rows": don.get("n_rows"),
                "decomposition_residual": don.get("decomposition_max_abs_residual"),
                "subtypes": groups,
            }
        summary["arms"][name] = arm_sum
    return summary


# ---------------------------------------------------------------------------
# 自检：合成数据验证纯函数恒等/配对/行序，并用 tiny 随机模型验证 decoder 协议
# ---------------------------------------------------------------------------

def _synthetic_blob() -> dict:
    # 7 个有效行 + 1 个截断行 + 2 个无 base 图像行；s2 的 A/B 构造为完全相同。
    specs = [
        (0, "s1", "A", [10, 11, 12, 13]),
        (0, "s1", "B", [10, 99, 12, 13]),
        (1, "s1", "A", [10, 11, 12, 14]),
        (1, "s1", "B", [10, 99, 12, 14]),   # text_length=64 -> 截断
        (2, "s1", "A", [10, 11, 12, 15]),   # image 2 无 caption0 base
        (2, "s1", "B", [10, 99, 12, 15]),
        (0, "s2", "A", [20, 21, 22, 23]),
        (0, "s2", "B", [20, 21, 22, 23]),   # 与 A 完全相同：0 编辑位
        (1, "s2", "A", [20, 21, 22, 24]),
        (1, "s2", "B", [20, 88, 22, 24]),
    ]
    length = 12
    ids = torch.zeros(len(specs), length, dtype=torch.long)
    images, subtypes, vids, lengths = [], [], [], []
    for i, (img, sub, mem, toks) in enumerate(specs):
        ids[i, :len(toks)] = torch.tensor(toks)
        images.append(img)
        subtypes.append(sub)
        vids.append(f"{sub}|{mem}")
        lengths.append(64 if i == 3 else len(toks))
    return {
        "text_ids": ids,
        "image_index": torch.tensor(images, dtype=torch.long),
        "subtype": subtypes,
        "variant_id": vids,
        "category": ["cat"] * len(specs),
        "text_length": torch.tensor(lengths, dtype=torch.long),
    }


def self_test(seed: int = 0) -> dict[str, Any]:
    checks: dict[str, bool] = {}
    blob = _synthetic_blob()
    base_images = {0, 1}
    rows = filter_rows(blob, text_len=64, base_images=base_images)
    # 行 3 截断、行 4/5 无 base -> 保留 0,1,2,6,7,8,9 共 7 行
    checks["filter_counts"] = len(rows) == 7
    excluded = resolution_excluded(blob, rows, 64, base_images)
    checks["excluded_reasons"] = (
        excluded.get("truncated_text_length_ge_limit") == 1
        and excluded.get("image_without_caption0_base") == 2)

    roll = roll_donors(len(rows))
    checks["roll_mapping"] = roll == [(p - 1) % len(rows) for p in range(len(rows))]

    pair = pair_donors(rows)
    fpos_by_src = {row["src"]: row["fpos"] for row in rows}
    # src0(A)->src1(B)；src2(A) 的兄弟 src3 被截断 -> None；
    # s2 A/B(src6/7) 互为 donor；src8/9 互为 donor。
    checks["pair_mapping"] = (
        pair[fpos_by_src[0]] == fpos_by_src[1]
        and pair[fpos_by_src[1]] == fpos_by_src[0]
        and pair[fpos_by_src[2]] is None
        and pair[fpos_by_src[6]] == fpos_by_src[7]
        and pair[fpos_by_src[7]] == fpos_by_src[6]
        and pair[fpos_by_src[8]] == fpos_by_src[9]
        and pair[fpos_by_src[9]] == fpos_by_src[8])

    # 构造确定性逐 token CE：编辑位 donor 更差（CE 更高），共享位两者相同。
    targets = rows
    n = len(targets)
    length = blob["text_ids"].shape[1]
    ids_t = torch.stack([r["ids"] for r in targets])
    ids_d = torch.stack([rows[pair[i]]["ids"] if pair[i] is not None else r["ids"]
                         for i, r in enumerate(targets)])
    valid, edit, common = position_masks(ids_t, ids_d, 0)
    g = torch.Generator().manual_seed(int(seed))
    base_ce = torch.rand(n, length, generator=g) * 2 + 1
    ce_own = base_ce.clone()
    ce_donor = base_ce.clone()
    ce_donor[edit] += 0.5  # donor 在编辑位更差 -> own-donor delta 为负
    hit_own = (torch.rand(n, length, generator=g) > 0.5) & valid
    hit_donor = hit_own.clone()
    hit_donor[edit] = False
    stats = compute_row_stats(ce_own, hit_own, ce_donor, hit_donor, ids_t, ids_d, 0)
    residual = decomposition_residual(stats)
    checks["decomposition_identity"] = residual < 1e-5
    # s2 中 image 0 的 A/B（src6/7）构造为完全相同，编辑数应为 0；
    # image 1 的 s2 A/B 仍有 1 个编辑位，不能混入。
    identical_idx = [i for i, r in enumerate(targets)
                     if r["subtype"] == "s2" and r["image"] == 0]
    checks["identical_pair_zero_edit"] = (
        len(identical_idx) == 2 and bool((stats["n_edit"][identical_idx] == 0).all()))

    images = torch.tensor([r["image"] for r in rows], dtype=torch.long)
    uniq, cid = torch.unique(images, return_inverse=True)
    agg = aggregate(targets, stats, cid, int(uniq.numel()), bootstrap=128, seed=seed)
    checks["aggregate_groups"] = len(agg["by_group"]) >= 4
    s1_all = next(g for g in agg["by_group"] if g["group"] == "s1|ALL")
    checks["edit_delta_sign"] = (
        s1_all["edit"]["ce_delta_own_minus_donor"]["delta"] is not None
        and s1_all["edit"]["ce_delta_own_minus_donor"]["delta"] < 0)
    checks["edit_counts_present"] = (
        s1_all["edit"]["ce_improved_lt0"] + s1_all["edit"]["ce_worsened_gt0"]
        + s1_all["edit"]["ce_tie_eq0"] == s1_all["edit"]["n_rows"])

    # tiny 随机模型：验证 text_online + decoder/head 分块协议可运行且输出形状正确。
    model_ok = False
    model_error = None
    try:
        from dev.common.ckpt import build_preset_model
        _cfg, model = build_preset_model("tiny", vocab_size=32, device="cpu", seed=seed)
        probe_ids = torch.randint(1, 32, (4, 10), generator=g)
        probe_ids[0, -3:] = 0
        probe_ids[1, -2:] = 0
        z, _valid = model.text_online(probe_ids, pad_id=0)
        ce, hit = token_ce_top1(model, z, probe_ids, 0, device="cpu",
                                row_batch=2, token_chunk=64)
        model_ok = (
            tuple(ce.shape) == (4, 10)
            and tuple(hit.shape) == (4, 10)
            and bool(torch.isfinite(ce[probe_ids != 0]).all())
            and hit.dtype == torch.bool)
    except Exception as exc:  # noqa: BLE001 - 自检需要把协议错误带回报告
        model_error = repr(exc)
    checks["tiny_model_decoder_protocol"] = model_ok

    ok = all(checks.values())
    return {
        "schema": SCHEMA,
        "self_test": "PASS" if ok else "FAIL",
        "ok": ok,
        "checks": checks,
        "decomposition_max_abs_residual": residual,
        "model_error": model_error,
        "note": "自检只覆盖纯统计恒等、行序/配对与 decoder 调用协议；不加载真实 ckpt。",
    }
