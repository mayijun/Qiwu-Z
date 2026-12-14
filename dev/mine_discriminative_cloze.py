"""挖掘判别性 cloze 样本：受限候选 + 上下文不可预测 + 图像可解性输入。

用途（DEV §2.2.79 Phase 0，CPU-only）：
给定 Flickr30k 风格的 parquet（image + caption list），为每张图挖一个
“只在图像里可判别、文本上下文猜不出”的内容 token，并构造 K 个平衡候选：

1. 文档频率过滤：token 出现在该图任一 caption 中，且 df ∈ [df_min, df_max]；
2. 字符串过滤：解码后是纯字母词、长度 ≥ min_chars，排除特殊/pad/mask 与停用词；
3. 干扰项：频率相近（|log df 比| ≤ log 4）、且不在该图 caption 集合中的 token；
4. 上下文不可预测：用插值 n-gram（3/2/1 阶）估计 p(y | context)，并对当前
   图像的全部 caption 做 leave-one-image-out 计数扣除，避免 n-gram 记住原句；
5. 输出：每行含 row/caption/position/target/candidates，以及 n-gram 诊断；
   summary.json 汇总候选准确率、df 分布、候选平衡与过滤前后样本量。

本脚本不做教师可解性评分（需要 GPU 前向），也不训练任何模型。图像可解性
由后续只读探针读取同一份样本表完成。按 dev/ 约束，本脚本只接受显式参数，
不绑定任何 run / ckpt / 固定数据路径。
"""

from __future__ import annotations

import argparse
import json
import math
import random
import re
from collections import Counter
from pathlib import Path
from typing import Iterable, Sequence

# 允许从 dev/ 直接运行：把仓库根加入 sys.path，复用 data_prepare 的 tokenizer。
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

WORD_RE = re.compile(r"^[A-Za-z]{3,}$")

# Phase 0 的视觉属性词表：同组词互为最小对干扰项（颜色/数量/材质/衣物/动物等）。
# 这是可审计的先验，不是“语义正确”的证明；用 --target-lexicon 可覆盖。
BUILTIN_VISUAL_GROUPS = {
    "color": ["red", "blue", "green", "black", "white", "yellow", "brown",
              "gray", "grey", "pink", "orange", "purple", "silver", "golden",
              "tan", "blonde"],
    "number": ["two", "three", "four", "five", "six", "seven", "eight", "nine",
               "ten"],
    "material": ["wooden", "metal", "plastic", "glass", "brick", "stone",
                 "concrete", "leather", "cotton", "paper"],
    "clothing": ["shirt", "jacket", "coat", "dress", "pants", "jeans", "shorts",
                 "skirt", "hat", "cap", "helmet", "scarf", "gloves", "boots",
                 "shoes", "sneakers", "sweater", "suit", "tie", "uniform"],
    "animal": ["dog", "cat", "horse", "bird", "cow", "sheep", "elephant", "bear",
               "zebra", "giraffe", "lion", "tiger", "monkey", "rabbit", "duck",
               "chicken", "fish", "whale", "dolphin", "penguin", "owl"],
    "vehicle": ["car", "truck", "bus", "train", "bike", "bicycle", "motorcycle",
                "boat", "ship", "airplane", "plane", "helicopter", "taxi", "van",
                "tractor"],
    "furniture": ["table", "chair", "sofa", "couch", "bed", "desk", "bench",
                  "shelf", "cabinet", "stool", "lamp"],
    "nature": ["tree", "grass", "flower", "rock", "mountain", "beach", "ocean",
               "river", "lake", "sky", "cloud", "snow", "sand", "forest",
               "field", "garden", "street", "road", "bridge", "building",
               "house"],
    "sport": ["ball", "soccer", "basketball", "tennis", "baseball", "football",
              "skateboard", "surfboard", "racket"],
    "body": ["hand", "face", "head", "hair", "eyes", "arm", "leg", "foot",
             "finger"],
    "food": ["pizza", "cake", "sandwich", "apple", "banana", "bread", "coffee",
             "wine", "beer", "bottle", "cup", "plate", "bowl"],
    "object": ["camera", "phone", "computer", "laptop", "guitar", "piano",
               "violin", "drum", "microphone", "book", "newspaper", "umbrella",
               "backpack", "bag", "box", "sign"],
}


DEFAULT_STOPWORDS = {
    "the", "and", "with", "while", "are", "was", "were", "has", "have", "had",
    "his", "her", "their", "they", "them", "this", "that", "these", "those",
    "from", "into", "over", "under", "near", "next", "some", "many", "very",
    "look", "looks", "looking", "standing", "sitting", "walking", "wearing",
    "wear", "wears", "wore", "holding", "holds", "stands", "sits", "runs",
    "running", "play", "playing", "poses", "posing", "there", "here", "where",
    "which", "who", "whom", "what", "when", "then", "for", "but", "not", "you",
    "your", "our", "out", "off", "onto", "upon", "two", "three", "four",
    "five", "one", "several", "other", "another", "each", "both", "about",
}


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--parquet", action="append", default=None,
                   help="训练 parquet 路径；可重复传入多个文件")
    p.add_argument("--captions-jsonl", action="append", default=None,
                   help="可替代 parquet 的逐行 caption 列表 JSONL（每行一个 list[str]）")
    p.add_argument("--image-key", default="image", help="保留字段，当前只读 caption")
    p.add_argument("--text-key", default="caption")
    p.add_argument("--tokenizer", default="llada",
                   choices=["llada", "siglip_text"])
    p.add_argument("--tokenizer-model", default=None,
                   help="覆盖默认 HF tokenizer 名；llada 默认 GSAI-ML/LLaDA-8B-Instruct")
    p.add_argument("--text-len", type=int, default=64)
    p.add_argument("--df-min", type=int, default=50)
    p.add_argument("--df-max", type=int, default=2000)
    p.add_argument("--target-mode", default="df",
                   choices=["df", "visual", "template", "fixed"],
                   help="df：任意高 df 内容词；visual：同组最小对；template：局部模板同上下文最小对；"
                        "fixed：固定全局候选集 + 常数 query（source 为唯一变量）")
    p.add_argument("--fixed-group", default="animal",
                   help="fixed 模式：从内置/自定义词表中选一组作为固定候选集；all 表示全部组")
    p.add_argument("--fixed-groups", default=None,
                   help="fixed 模式：逗号分隔的多个词表组（如 object,animal,vehicle），"
                        "合并为一个固定词典；优先于 --fixed-group")
    p.add_argument("--fixed-words", default=None,
                   help="fixed 模式：逗号分隔的显式候选词（覆盖 --fixed-group/--fixed-groups）")
    p.add_argument("--fixed-k", type=int, default=0,
                   help="fixed 模式：>0 时每样本从固定词典中抽 K 个候选（目标 + K-1 个随机词），"
                        "而不是使用整个词典；source-independent 准确率仍为 1/K")
    p.add_argument("--fixed-query-len", type=int, default=8,
                   help="fixed 模式的常数 query 长度：[mask, pad, ...]")
    p.add_argument("--fixed-exclusive", action="store_true",
                   help="fixed 模式：只保留图像 caption 仅含一个候选词的样本，降低多词共现标签噪声")
    p.add_argument("--target-lexicon", default=None,
                   help="可选 JSON：{group: [word, ...]}，覆盖内置视觉词表")
    p.add_argument("--min-chars", type=int, default=3)
    p.add_argument("--k", type=int, default=16, help="候选集大小（含金标）")
    p.add_argument("--df-ratio", type=float, default=4.0,
                   help="干扰项与金标的文档频率比上限（双向）")
    p.add_argument("--ngram-max-prob", type=float, default=0.6,
                   help="保留上下文后验最大值不超过该阈值的样本")
    p.add_argument("--max-targets-per-image", type=int, default=1)
    p.add_argument("--balance-cap", type=int, default=0,
                   help="visual：每个 (group, word) 上限；template：>0 为每 (cluster, word) 上限，"
                        "0 为每簇按各词最小出现数完全平衡（推荐，构造上消除上下文先验）")
    p.add_argument("--template-min-values", type=int, default=4,
                   help="template 模式：一个局部模板至少需要的不同词数")
    p.add_argument("--template-min-images", type=int, default=16,
                   help="template 模式：一个局部模板至少需要的图像数")
    p.add_argument("--template-mask-far", action="store_true",
                   help="template 模式：只保留 ±2 窗口与目标位，其余内容 token 用 mask 替换；"
                        "同簇所有候选的文本 query 因此完全相同（上下文构造上不可用）")
    p.add_argument("--template-query-len", type=int, default=0,
                   help="template+mask-far 的固定 query 长度；>0 时 query=[mask, w-2,w-1,w+1,w+2, pad...]，"
                        "同簇 query 逐位相同（位置/长度也不泄漏）")
    p.add_argument("--max-samples", type=int, default=0, help="0 表示不限制")
    p.add_argument("--max-images", type=int, default=0, help="0 表示全部")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--out-dir", required=True)
    p.add_argument("--no-stopword-filter", action="store_true")
    return p.parse_args(argv)


def load_tokenizer(kind: str, model: str | None):
    from data_prepare.hf_datasets import LLaDATokenizer, SigLIPTokenizer
    if kind == "llada":
        return LLaDATokenizer(model or "GSAI-ML/LLaDA-8B-Instruct")
    return SigLIPTokenizer(model or "google/siglip2-base-patch16-224")


def iter_caption_rows(paths: Sequence[str], text_key: str,
                      max_images: int = 0) -> Iterable[dict]:
    """按行读取 parquet 的 caption 列；不解码图像。"""
    import pyarrow.parquet as pq
    seen = 0
    for path in paths:
        pf = pq.ParquetFile(path)
        for batch in pf.iter_batches(columns=[text_key], batch_size=256):
            for row in batch.to_pylist():
                text = row.get(text_key)
                if isinstance(text, str):
                    captions = [text]
                else:
                    captions = [str(t) for t in (text or []) if t]
                if not captions:
                    continue
                yield {"captions": captions}
                seen += 1
                if max_images and seen >= max_images:
                    return


def iter_caption_jsonl(paths: Sequence[str], max_images: int = 0) -> Iterable[dict]:
    """读取逐行 caption list 的 JSONL；行号与导出顺序一致（用于回指图像行）。"""
    seen = 0
    for path in paths:
        with open(path, "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                obj = json.loads(line)
                captions = [obj] if isinstance(obj, str) else [str(t) for t in obj if t]
                if not captions:
                    continue
                yield {"captions": captions}
                seen += 1
                if max_images and seen >= max_images:
                    return


def encode_caption(tok, text: str, text_len: int, pad_id: int) -> list[int]:
    ids = tok.encode(text, text_len)
    while ids and ids[-1] == pad_id:
        ids.pop()
    return ids


def token_is_word(tok, token_id: int, min_chars: int) -> str | None:
    s = tok.decode([int(token_id)]).strip()
    if not s or not WORD_RE.match(s):
        return None
    if len(s) < min_chars:
        return None
    return s.lower()


def ngram_counts(captions: list[list[int]]):
    """返回 1/2/3 阶计数；边界用 -1 表示句首/句尾。"""
    uni = Counter()
    bi = Counter()
    tri = Counter()
    for ids in captions:
        padded = [-1] + list(ids) + [-1]
        for i, t in enumerate(ids):
            uni[t] += 1
            bi[(padded[i], t)] += 1
            tri[(padded[i], padded[i + 1], t)] += 1
    return uni, bi, tri


def image_ngram_counts(ids_list: list[list[int]]):
    """单张图全部 caption 的 n-gram 计数（用于 leave-one-image-out 扣除）。"""
    return ngram_counts(ids_list)


def posterior_from_counts(uni, bi, tri, prev2: int, prev1: int,
                          candidates: Sequence[int], eps: float = 1e-6,
                          sub_uni=None, sub_bi=None, sub_tri=None,
                          totals: tuple[int, int, int] | None = None,
                          sub_totals: tuple[int, int, int] | None = None) -> dict[int, float]:
    """插值 3/2/1 阶后验，支持按 key 扣除一张图的计数（不复制全表）。

    `totals`/`sub_totals` 可显式传入 (unigram, bigram, trigram) 总数，避免每个
    样本重新遍历整张计数表；不传时退回现场求和（仅适合测试/小数据）。
    """
    if sub_uni is None:
        sub_uni, sub_bi, sub_tri = Counter(), Counter(), Counter()
    if sub_totals is None:
        sub_totals = (sum(sub_uni.values()), sum(sub_bi.values()), sum(sub_tri.values()))
    if totals is None:
        totals = (sum(uni.values()), sum(bi.values()), sum(tri.values()))
    tot_u = max(1, totals[0] - sub_totals[0])
    tot_b = max(1, totals[1] - sub_totals[1])
    tot_t = max(1, totals[2] - sub_totals[2])
    raw = {}
    for c in candidates:
        p3 = max(0, tri.get((prev2, prev1, c), 0) - sub_tri.get((prev2, prev1, c), 0)) / tot_t
        p2 = max(0, bi.get((prev1, c), 0) - sub_bi.get((prev1, c), 0)) / tot_b
        p1 = max(0, uni.get(c, 0) - sub_uni.get(c, 0)) / tot_u
        raw[c] = 0.5 * p3 + 0.3 * p2 + 0.2 * p1 + eps
    z = sum(raw.values())
    return {c: v / z for c, v in raw.items()}


def interpolated_prob(uni, bi, tri, prev2: int, prev1: int,
                      candidates: Sequence[int], eps: float = 1e-6) -> dict[int, float]:
    return posterior_from_counts(uni, bi, tri, prev2, prev1, candidates, eps)


def mine(args: argparse.Namespace) -> dict:
    tok = load_tokenizer(args.tokenizer, args.tokenizer_model)
    rows = []
    if args.captions_jsonl:
        source = iter_caption_jsonl(args.captions_jsonl, args.max_images)
    elif args.parquet:
        source = iter_caption_rows(args.parquet, args.text_key, args.max_images)
    else:
        raise SystemExit("必须提供 --parquet 或 --captions-jsonl")
    for i, row in enumerate(source):
        rows.append({"row": i, "captions": row["captions"]})
    if not rows:
        raise SystemExit("没有读到任何 caption 行")
    return mine_rows(args, tok, rows)


def load_lexicon(path: str | None) -> dict[str, list[str]]:
    if not path:
        return BUILTIN_VISUAL_GROUPS
    obj = json.loads(Path(path).read_text(encoding="utf-8"))
    if not isinstance(obj, dict) or not obj:
        raise SystemExit("--target-lexicon 必须是 {group: [word, ...]} 的非空 JSON")
    out = {}
    for k, v in obj.items():
        if not isinstance(v, list) or not v:
            raise SystemExit(f"词表组 {k!r} 必须是非空 list[str]")
        out[str(k)] = [str(w).lower() for w in v]
    return out


def resolve_lexicon_ids(tok, df: Counter, lexicon: dict[str, list[str]],
                        df_min: int) -> dict[str, list[tuple[str, int]]]:
    """把词表解析成单 token id；同一词保留 df 最高的 id，避免重复候选泄漏。"""
    best: dict[str, tuple[int, int]] = {}
    for tid, count in df.items():
        if count < df_min:
            continue
        s = tok.decode([int(tid)]).strip().lower()
        if not WORD_RE.match(s):
            continue
        keep = best.get(s)
        if keep is None or count > keep[1]:
            best[s] = (int(tid), int(count))
    groups: dict[str, list[tuple[str, int]]] = {}
    for gname, words in lexicon.items():
        items = [(w, best[w][0]) for w in words if w in best]
        if len(items) >= 2:
            groups[gname] = items
    return groups


def mine_template_rows(args: argparse.Namespace, tok, rows: list[dict],
                       groups: dict[str, list[tuple[str, int]]],
                       group_of: dict[int, str], tok_str: dict[int, str],
                       df: Counter) -> dict:
    """局部模板最小对：同一 cluster 内候选的上下文 token 完全相同。

    对每个词表词出现位置构造 key=(前2 token, 后2 token)，把 slot 本身排除。
    同一 key 下的不同词共享完全相同的可见上下文，因此任何只看上下文的
    预测器在候选集上的输出都相同（平衡 gold 后准确率恰为 1/K）。这是把
    §2.2.79 的 D1 从“统计上近似”变成“构造上成立”的数据设计。
    """
    rng = random.Random(args.seed)
    row_map = {r["row"]: r for r in rows}
    clusters: dict[tuple[int, int, int, int], dict[int, list[tuple[int, int, int]]]] = {}
    for r in rows:
        for c_idx, ids in enumerate(r["ids"]):
            for pos, tid in enumerate(ids):
                if tid not in group_of:
                    continue
                key = (
                    ids[pos - 2] if pos >= 2 else -1,
                    ids[pos - 1] if pos >= 1 else -1,
                    ids[pos + 1] if pos + 1 < len(ids) else -1,
                    ids[pos + 2] if pos + 2 < len(ids) else -1,
                )
                clusters.setdefault(key, {}).setdefault(int(tid), []).append(
                    (r["row"], c_idx, pos))

    stats = {
        "rows": len(rows),
        "candidate_vocab": sum(len(v) for v in groups.values()),
        "template_clusters": len(clusters),
        "target_mode": "template",
        "df_min": args.df_min,
        "tokenizer": getattr(args, "tokenizer", "unknown"),
    }
    cap = int(getattr(args, "balance_cap", 0) or 0)
    min_values = int(getattr(args, "template_min_values", 4) or 4)
    min_images = int(getattr(args, "template_min_images", 16) or 16)
    keys = []
    for key, vals in clusters.items():
        images = set()
        for locs in vals.values():
            images.update(r for r, _, _ in locs)
        if len(vals) >= min_values and len(images) >= min_images:
            keys.append(key)
    rng.shuffle(keys)
    stats["usable_clusters"] = len(keys)
    stats["template_min_values"] = min_values
    stats["template_min_images"] = min_images
    stats["balance_cap"] = cap

    # 构造上同一 cluster 的可见上下文完全相同；仍计算 n-gram 后验作为经验检查，
    # 它此时主要反映候选词自身的全局先验，而不是上下文。
    uni, bi, tri = ngram_counts([ids for r in rows for ids in r["ids"]])
    totals = (sum(uni.values()), sum(bi.values()), sum(tri.values()))
    img_cache: dict[int, tuple] = {}

    def img_counts(row: int):
        if row not in img_cache:
            uc, bc, tc = image_ngram_counts(row_map[row]["ids"])
            img_cache[row] = (uc, bc, tc,
                              (sum(uc.values()), sum(bc.values()), sum(tc.values())))
        return img_cache[row]

    ctx_correct = 0
    ctx_pmax = []
    samples = []
    for key in keys:
        vals = clusters[key]
        chosen = {}
        for tid, locs in vals.items():
            uniq = list({(r, c, p) for r, c, p in locs})
            chosen[tid] = uniq
        if cap > 0:
            chosen = {tid: rng.sample(locs, min(cap, len(locs)))
                      for tid, locs in chosen.items()}
        else:
            # 完全平衡：每簇每个词取相同数量（受最稀有词限制）。
            m = min(len(locs) for locs in chosen.values())
            if m <= 0:
                continue
            chosen = {tid: rng.sample(locs, m) for tid, locs in chosen.items()}
        cand_pool = [tid for tid in vals if chosen.get(tid)]
        if len(cand_pool) < min_values:
            continue
        template_str = tok.decode([x for x in key if x != -1]).strip()
        for tid, locs in chosen.items():
            for (row, c_idx, pos) in locs:
                if len(cand_pool) <= args.k:
                    cands = list(cand_pool)
                else:
                    others = [t for t in cand_pool if t != tid]
                    cands = [tid] + rng.sample(others, args.k - 1)
                rng.shuffle(cands)
                ids = row_map[row]["ids"][c_idx]
                prev1 = ids[pos - 1] if pos > 0 else -1
                prev2 = ids[pos - 2] if pos > 1 else -1
                uc, bc, tc, sub_totals = img_counts(row)
                probs = posterior_from_counts(
                    uni, bi, tri, prev2, prev1, cands,
                    sub_uni=uc, sub_bi=bc, sub_tri=tc,
                    totals=totals, sub_totals=sub_totals)
                p_max = max(probs.values())
                argmax = max(probs, key=probs.get)
                ctx_correct += int(argmax == tid)
                ctx_pmax.append(p_max)
                query_ids = None
                query_pos = int(pos)
                window_tokens = None
                window_slot_index = None
                if getattr(args, "template_mask_far", False):
                    mask_id = int(getattr(tok, "mask_id", 0) or 0)
                    pad_id = int(tok.pad_id)
                    if mask_id <= 0:
                        raise SystemExit("--template-mask-far 需要 tokenizer 提供正 mask_id")
                    qlen = int(getattr(args, "template_query_len", 0) or 0)
                    if qlen > 0:
                        # 固定 query：目标在 position 0，随后是 ±2 窗口，其余 pad。
                        window = [x for x in (prev2, prev1,
                                              ids[pos + 1] if pos + 1 < len(ids) else -1,
                                              ids[pos + 2] if pos + 2 < len(ids) else -1)
                                  if x != -1]
                        q = [pad_id] * qlen
                        q[0] = mask_id
                        for i, x in enumerate(window[:qlen - 1]):
                            q[1 + i] = x
                        query_ids = q
                        query_pos = 0
                        window_tokens = [tok.decode([x]).strip() for x in window]
                        window_slot_index = int(prev2 != -1) + int(prev1 != -1)
                    else:
                        q = [mask_id] * len(ids)
                        for j in range(max(0, pos - 2), min(len(ids), pos + 3)):
                            if j != pos:
                                q[j] = ids[j]
                        query_ids = q
                samples.append({
                    "row": int(row),
                    "caption_index": int(c_idx),
                    "token_position": query_pos if query_ids is not None else int(pos),
                    "orig_token_position": int(pos),
                    "target_id": int(tid),
                    "target_str": tok_str.get(tid, tok.decode([tid]).strip()),
                    "candidate_ids": cands,
                    "candidate_strs": [tok_str.get(c, tok.decode([c]).strip())
                                       for c in cands],
                    "df": int(df[tid]),
                    "group": group_of.get(tid),
                    "template": template_str,
                    "cluster_values": int(len(cand_pool)),
                    "query_ids": query_ids,
                    "window_tokens": window_tokens,
                    "window_slot_index": window_slot_index,
                    "context_p_gold": float(probs[tid]),
                    "context_p_max": float(p_max),
                    "context_argmax_correct": bool(argmax == tid),
                    "caption": row_map[row]["captions"][c_idx],
                })
                if args.max_samples and len(samples) >= args.max_samples:
                    break
            if args.max_samples and len(samples) >= args.max_samples:
                break
        if args.max_samples and len(samples) >= args.max_samples:
            break

    if not samples:
        raise SystemExit("模板模式没有保留任何样本：请放宽 --template-min-values/--template-min-images")
    counts = Counter(s["target_id"] for s in samples)
    stats.update({
        "samples": len(samples),
        "cluster_values_mean": sum(s["cluster_values"] for s in samples) / len(samples),
        "gold_entropy_bits": _entropy(list(counts.values())),
        "gold_top10_share": sum(c for _, c in counts.most_common(10)) / len(samples),
        "context_accuracy_kept": ctx_correct / max(1, len(samples)),
        "context_p_max_mean_kept": sum(ctx_pmax) / max(1, len(ctx_pmax)),
        "boundary": "同 cluster 候选共享可见上下文；n-gram 后验差只来自候选自身先验，"
                    "不是上下文差异。gold 未按 cluster 内频次完全重采样时仍有先验捷径。",
    })
    return {"samples": samples, "summary": stats}


def mine_fixed_rows(args: argparse.Namespace, tok, rows: list[dict],
                    groups: dict[str, list[tuple[str, int]]],
                    group_of: dict[int, str], tok_str: dict[int, str],
                    df: Counter) -> dict:
    """固定全局候选集 + 常数 query：图像 source 是样本间唯一变量。

    所有样本共享同一候选集与同一 query `[mask, pad, ...]`，gold 再按词精确平衡。
    因此任何不读图像的预测器（常数 logits / 只看 query）在候选集上的期望准确率
    恰为 1/K。这是 §2.2.79 D1 的最强构造形式，把 query/候选先验捷径从数据层面
    完全移除；C326 的“同簇共享局部窗口”仍保留了“簇身份”这一文本线索。

    多词共现图（caption 同时提到两个候选词）按“当前计数最少的词”贪心分配，
    以便在有限数据下最大化可平衡样本量；该分配不改变“目标词确实出现在该图
    caption 中”的事实，但图像里可能同时存在另一候选词，故逐样本记录 n_present，
    供教师探针分别报告独占/共现子集的可解性。
    """
    rng = random.Random(args.seed)
    pad_id = int(tok.pad_id)
    mask_id = int(getattr(tok, "mask_id", 0) or 0)
    if mask_id <= 0:
        raise SystemExit("fixed 模式需要 tokenizer 提供正 mask_id")
    qlen = max(1, int(getattr(args, "fixed_query_len", 8) or 8))
    words_arg = getattr(args, "fixed_words", None)
    by_word = {w: int(tid) for items in groups.values() for w, tid in items}
    if words_arg:
        wanted = [w.strip().lower() for w in str(words_arg).split(",") if w.strip()]
        missing = [w for w in wanted if w not in by_word]
        if missing:
            raise SystemExit(f"--fixed-words 含未知或低于 df_min 的词: {missing}")
        items = [(w, by_word[w]) for w in wanted]
        gname = None
    else:
        groups_arg = getattr(args, "fixed_groups", None)
        if groups_arg:
            names = [g.strip() for g in str(groups_arg).split(",") if g.strip()]
            items = [(w, tid) for g in names for w, tid in (groups.get(g) or [])]
            gname = "+".join(names)
        else:
            gname = str(getattr(args, "fixed_group", "animal"))
            if gname == "all":
                items = [(w, tid) for g in groups.values() for w, tid in g]
            else:
                items = list(groups.get(gname) or [])
        if not items:
            raise SystemExit(f"fixed 组 {gname!r} 在 df_min={args.df_min} 下没有可用词")
    seen_ids: set[int] = set()
    uniq = []
    for word, tid in items:
        if int(tid) in seen_ids:
            continue
        seen_ids.add(int(tid))
        uniq.append((word, int(tid)))
    items = uniq
    if len(items) < 2:
        raise SystemExit("fixed 模式至少需要 2 个候选词")
    cand_ids = [tid for _, tid in items]
    cand_strs = [word for word, _ in items]
    cand_set = set(cand_ids)
    fixed_k = int(getattr(args, "fixed_k", 0) or 0)
    if fixed_k and fixed_k >= len(items):
        fixed_k = 0
    if fixed_k and fixed_k < 2:
        raise SystemExit("--fixed-k 至少为 2")
    exclusive = bool(getattr(args, "fixed_exclusive", False))

    row_map = {r["row"]: r for r in rows}
    present_of: dict[int, list[int]] = {}
    n_multi = 0
    for r in rows:
        present = sorted({int(t) for ids in r["ids"] for t in ids if int(t) in cand_set})
        if not present:
            continue
        if len(present) > 1:
            n_multi += 1
            if exclusive:
                continue
        present_of[r["row"]] = present
    if not present_of:
        raise SystemExit("fixed 模式没有任何图像包含候选词：请降低 df_min 或换词表")

    order = list(present_of)
    rng.shuffle(order)
    counts: Counter = Counter()
    assigned: dict[int, int] = {}
    for row in order:
        present = present_of[row]
        low = min(counts[t] for t in present)
        tied = [t for t in present if counts[t] == low]
        tid = tied[rng.randrange(len(tied))]
        assigned[row] = tid
        counts[tid] += 1

    cap = int(getattr(args, "balance_cap", 0) or 0)
    if cap <= 0:
        cap = min(counts.values())
    cap = max(1, cap)
    by_target: dict[int, list[int]] = {}
    for row, tid in assigned.items():
        by_target.setdefault(tid, []).append(row)

    query = [mask_id] + [pad_id] * (qlen - 1)
    samples = []
    for tid, row_list in by_target.items():
        for row in rng.sample(row_list, min(cap, len(row_list))):
            r = row_map[row]
            cap_idx = next((i for i, ids in enumerate(r["ids"]) if tid in ids), 0)
            if fixed_k:
                others = [t for t in cand_ids if t != tid]
                sample_cands = [int(tid)] + rng.sample(others, fixed_k - 1)
                rng.shuffle(sample_cands)
            else:
                sample_cands = list(cand_ids)
            sample_strs = [tok_str.get(t, tok.decode([t]).strip())
                           for t in sample_cands]
            samples.append({
                "row": int(row),
                "caption_index": int(cap_idx),
                "token_position": 0,
                "target_id": int(tid),
                "target_str": tok_str.get(tid, tok.decode([tid]).strip()),
                "candidate_ids": sample_cands,
                "candidate_strs": sample_strs,
                "df": int(df[tid]),
                "group": group_of.get(tid),
                "query_ids": list(query),
                "query_mode": "constant",
                "n_present": len(present_of[row]),
                "caption": r["captions"][cap_idx],
            })
    if not samples:
        raise SystemExit("fixed 模式没有保留任何样本：请放宽 df_min 或关闭 --fixed-exclusive")
    rng.shuffle(samples)

    final_counts = Counter(s["target_id"] for s in samples)
    stats = {
        "rows": len(rows),
        "target_mode": "fixed",
        "candidate_vocab": len(cand_ids),
        "candidate_strs": list(cand_strs),
        "fixed_group": gname,
        "fixed_query_len": qlen,
        "query_constant": True,
        "images_with_any_candidate": len(present_of),
        "images_with_multiple_candidates": n_multi,
        "samples": len(samples),
        "samples_before_balance": sum(len(v) for v in by_target.values()),
        "balance_cap": cap,
        "per_word_counts": {tok_str.get(t, tok.decode([t]).strip()): int(final_counts.get(t, 0))
                            for t in cand_ids},
        "gold_entropy_bits": _entropy(list(final_counts.values())),
        "gold_top10_share": (sum(c for _, c in final_counts.most_common(10))
                             / max(1, len(samples))),
        "source_independent_accuracy": 1.0 / (fixed_k or len(cand_ids)),
        "k": fixed_k or len(cand_ids),
        "fixed_k": fixed_k,
        "fixed_exclusive": exclusive,
        "df_min": args.df_min,
        "tokenizer": getattr(args, "tokenizer", "unknown"),
        "boundary": "常数 query + 按词精确平衡：任何不读图像的预测器期望 top1 恰为 1/K"
                    "（K 为每样本候选数；fixed_k>0 时候选集逐样本随机抽取）。"
                    "多词共现图按最少计数词分配，图中可能同时存在另一候选词；n_present 记录该噪声。",
    }
    return {"samples": samples, "summary": stats}


def mine_rows(args: argparse.Namespace, tok, rows: list[dict]) -> dict:
    """纯挖掘主体；`tok` 只需提供 pad_id/encode/decode，便于用假 tokenizer 测试。"""
    rng = random.Random(args.seed)
    pad_id = int(tok.pad_id)
    stopwords = set() if args.no_stopword_filter else set(DEFAULT_STOPWORDS)

    for r in rows:
        r["ids"] = [encode_caption(tok, c, args.text_len, pad_id) for c in r["captions"]]
    rows = [r for r in rows if any(r["ids"])]
    if not rows:
        raise SystemExit("所有 caption 都编码为空")

    image_sets = [set(t for ids in r["ids"] for t in ids) for r in rows]
    df = Counter()
    for s in image_sets:
        df.update(s)

    groups: dict[str, list[tuple[str, int]]] = {}
    if getattr(args, "target_mode", "df") in ("visual", "template", "fixed"):
        lexicon = load_lexicon(args.target_lexicon)
        groups = resolve_lexicon_ids(tok, df, lexicon, args.df_min)
        if not groups:
            raise SystemExit("视觉词表在 df_min 下没有可用单 token 词：请降低 df_min 或换词表")
        candidate_ids = [tid for items in groups.values() for _, tid in items]
        group_of = {tid: g for g, items in groups.items() for _, tid in items}
        tok_str = {tid: w for items in groups.values() for w, tid in items}
    else:
        candidate_ids = []
        tok_str = {}
        for tid, count in df.items():
            if not (args.df_min <= count <= args.df_max):
                continue
            s = token_is_word(tok, tid, args.min_chars)
            if s is None or s in stopwords:
                continue
            candidate_ids.append(int(tid))
            tok_str[int(tid)] = s
    candidate_set = set(candidate_ids)
    if not candidate_ids:
        raise SystemExit("候选词表为空：请放宽 df/字符串过滤")

    if getattr(args, "target_mode", "df") == "template":
        if not groups:
            raise SystemExit("template 模式需要 visual 词表：请检查 --target-lexicon/--df-min")
        return mine_template_rows(args, tok, rows, groups, group_of, tok_str, df)

    if getattr(args, "target_mode", "df") == "fixed":
        if not groups:
            raise SystemExit("fixed 模式需要 visual 词表：请检查 --target-lexicon/--df-min")
        return mine_fixed_rows(args, tok, rows, groups, group_of, tok_str, df)

    # 按 log-df 分桶，避免对每个目标线性扫描全部候选（df 模式）。
    buckets: dict[int, list[int]] = {}
    for tid in candidate_ids:
        b = int(round(math.log(max(1, df[tid]))))
        buckets.setdefault(b, []).append(tid)
    ratio = max(1.0001, float(args.df_ratio))
    span = int(math.ceil(math.log(ratio)))

    uni, bi, tri = ngram_counts([ids for r in rows for ids in r["ids"]])
    totals = (sum(uni.values()), sum(bi.values()), sum(tri.values()))

    samples = []
    stats = {
        "rows": len(rows),
        "candidate_vocab": len(candidate_ids),
        "df_p05": _percentile([df[t] for t in candidate_ids], 0.05),
        "df_p50": _percentile([df[t] for t in candidate_ids], 0.50),
        "df_p95": _percentile([df[t] for t in candidate_ids], 0.95),
        "targets_seen": 0,
        "targets_kept": 0,
        "targets_rejected_context": 0,
        "targets_rejected_no_distractor": 0,
    }
    ctx_correct = 0
    ctx_total = 0
    gold_counts = Counter()

    for r in rows:
        if args.max_samples and len(samples) >= args.max_samples:
            break
        image_token_set = image_sets[r["row"]]
        img_uni, img_bi, img_tri = image_ngram_counts(r["ids"])
        img_totals = (sum(img_uni.values()), sum(img_bi.values()), sum(img_tri.values()))
        per_image = 0
        positions = []
        for c_idx, ids in enumerate(r["ids"]):
            for pos, tid in enumerate(ids):
                if tid in candidate_set and (groups or tid not in stopwords):
                    positions.append((c_idx, pos, int(tid)))
        rng.shuffle(positions)
        for c_idx, pos, gold in positions:
            if per_image >= args.max_targets_per_image:
                break
            stats["targets_seen"] += 1
            if groups:
                others = [tid for _w, tid in groups[group_of[gold]] if tid != gold]
                if not others:
                    stats["targets_rejected_no_distractor"] += 1
                    continue
                cands = [gold] + rng.sample(others, min(args.k - 1, len(others)))
                rng.shuffle(cands)
            else:
                b = int(round(math.log(max(1, df[gold]))))
                pool = []
                for bb in range(b - span, b + span + 1):
                    for other in buckets.get(bb, ()):
                        if other == gold or other in image_token_set:
                            continue
                        if abs(math.log(df[other] / df[gold])) > math.log(ratio):
                            continue
                        pool.append(other)
                if len(pool) < args.k - 1:
                    stats["targets_rejected_no_distractor"] += 1
                    continue
                distractors = rng.sample(pool, args.k - 1)
                cands = [gold] + distractors
                rng.shuffle(cands)

            ids = r["ids"][c_idx]
            prev1 = ids[pos - 1] if pos > 0 else -1
            prev2 = ids[pos - 2] if pos > 1 else -1
            probs = posterior_from_counts(
                uni, bi, tri, prev2, prev1, cands,
                sub_uni=img_uni, sub_bi=img_bi, sub_tri=img_tri,
                totals=totals, sub_totals=img_totals)
            p_max = max(probs.values())
            argmax = max(probs, key=probs.get)
            ctx_total += 1
            if argmax == gold:
                ctx_correct += 1
            if p_max > args.ngram_max_prob:
                stats["targets_rejected_context"] += 1
                continue
            samples.append({
                "row": r["row"],
                "caption_index": c_idx,
                "token_position": pos,
                "target_id": gold,
                "target_str": tok_str.get(gold, tok.decode([gold]).strip()),
                "candidate_ids": cands,
                "candidate_strs": [tok_str.get(c, tok.decode([c]).strip()) for c in cands],
                "df": int(df[gold]),
                "context_p_gold": float(probs[gold]),
                "context_p_max": float(p_max),
                "context_argmax_correct": bool(argmax == gold),
                "group": group_of.get(gold) if groups else None,
                "caption": r["captions"][c_idx],
            })
            gold_counts[gold] += 1
            per_image += 1
            stats["targets_kept"] += 1

    if not samples:
        raise SystemExit("没有保留任何样本：请检查 ngram-max-prob / df / k")

    # 平衡金标：visual 模式按 (group, word) 上限，保证同组候选近似均匀；
    # df 模式退回全局 p95 上限。
    if groups and getattr(args, "balance_cap", 0) > 0:
        cap = int(args.balance_cap)
        balanced = []
        seen = Counter()
        for s in samples:
            key = (s.get("group"), s["target_id"])
            if seen[key] >= cap:
                continue
            seen[key] += 1
            balanced.append(s)
        gold_counts = Counter()
        for s in balanced:
            gold_counts[s["target_id"]] += 1
    else:
        cap = max(1, int(_percentile(list(gold_counts.values()), 0.95)))
        balanced = []
        seen = Counter()
        for s in samples:
            if seen[s["target_id"]] >= cap:
                continue
            seen[s["target_id"]] += 1
            balanced.append(s)
    stats["balance_cap"] = cap
    stats["samples_before_balance"] = len(samples)
    stats["samples"] = len(balanced)
    stats["context_accuracy_all"] = ctx_correct / max(1, ctx_total)
    stats["context_accuracy_kept"] = (
        sum(1 for s in balanced if s["context_argmax_correct"]) / max(1, len(balanced)))
    stats["context_p_max_mean_kept"] = (
        sum(s["context_p_max"] for s in balanced) / max(1, len(balanced)))
    stats["gold_entropy_bits"] = _entropy(list(seen.values()))
    stats["gold_top10_share"] = (
        sum(c for _, c in seen.most_common(10)) / max(1, len(balanced)))
    stats["k"] = args.k
    stats["df_min"] = args.df_min
    stats["df_max"] = args.df_max
    stats["target_mode"] = getattr(args, "target_mode", "df")
    if groups:
        stats["lexicon_groups"] = {g: [w for w, _ in items] for g, items in groups.items()}
        stats["lexicon_words_used"] = sum(len(v) for v in groups.values())
    stats["tokenizer"] = getattr(args, "tokenizer", "unknown")
    return {"samples": balanced, "summary": stats}


def _percentile(values: Sequence[float], q: float) -> float:
    if not values:
        return 0.0
    vs = sorted(values)
    i = min(len(vs) - 1, max(0, int(round(q * (len(vs) - 1)))))
    return float(vs[i])


def _entropy(counts: Sequence[int]) -> float:
    total = sum(counts)
    if total <= 0:
        return 0.0
    out = 0.0
    for c in counts:
        if c > 0:
            p = c / total
            out -= p * math.log2(p)
    return out


def main(argv: Sequence[str] | None = None) -> None:
    args = parse_args(argv)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    result = mine(args)
    with (out_dir / "cloze_samples.jsonl").open("w", encoding="utf-8") as f:
        for s in result["samples"]:
            f.write(json.dumps(s, ensure_ascii=False) + "\n")
    (out_dir / "summary.json").write_text(
        json.dumps(result["summary"], ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(result["summary"], ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
