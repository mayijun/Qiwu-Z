"""构建视觉概念词表的 token id 清单（DEV §2.2.80 数据前置）。

与 `dev/mine_discriminative_cloze.py` 的 visual 模式一致：词表 id 不是把
裸词单独 encode 得到的 id，而是**训练 caption 中实际出现的**、decode 后
（strip/lower）等于该词的最高频单 token id。否则会漏掉 Qwen/LLaDA 的
leading-space token（`Ġword`），导致上下文匹配率极低。

输出 JSON：

    {"schema": ..., "tokenizer": ..., "model": ...,
     "words": [...], "groups": {...}, "ids": [...], "df": [...],
     "skipped": [...]}

该文件只是训练标签的 id 映射，不包含图像/文本样本，也不进入模型 Z 或
decoder 路径。若 tokenizer、词表或 caption 分布变化，必须重新生成。
"""
from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from dev.mine_discriminative_cloze import (  # noqa: E402
    BUILTIN_VISUAL_GROUPS,
    iter_caption_jsonl,
    load_tokenizer,
    resolve_lexicon_ids,
)


def build(kind: str, model: str | None, captions_paths, text_len: int,
          df_min: int, max_images: int):
    tok = load_tokenizer(kind, model)
    df: Counter = Counter()
    n_caps = 0
    for row in iter_caption_jsonl(captions_paths, max_images=max_images):
        for cap in row["captions"]:
            ids = tok.encode(str(cap), text_len)
            df.update(int(x) for x in ids)
            n_caps += 1
    resolved = resolve_lexicon_ids(tok, df, BUILTIN_VISUAL_GROUPS, df_min)
    words: list[str] = []
    ids: list[int] = []
    counts: list[int] = []
    groups: dict[str, list[int]] = {}
    skipped: list[dict] = []
    for group, items in resolved.items():
        group_idx = []
        for word, token_id in items:
            group_idx.append(len(words))
            words.append(word)
            ids.append(int(token_id))
            counts.append(int(df[int(token_id)]))
        if group_idx:
            groups[group] = group_idx
    resolved_words = set(words)
    for group, group_words in BUILTIN_VISUAL_GROUPS.items():
        for word in group_words:
            if word not in resolved_words:
                skipped.append({"word": word, "group": group,
                                "reason": f"unresolved_df<{df_min}"})
    payload = {
        "schema": "jepa-visual-lexicon/v1",
        "tokenizer": kind,
        "model": model or (getattr(tok, "model", None) or "unknown"),
        "text_len": int(text_len),
        "df_min": int(df_min),
        "n_captions": int(n_caps),
        "words": words,
        "groups": groups,
        "ids": ids,
        "df": counts,
        "skipped": skipped,
    }
    return payload


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output", required=True)
    p.add_argument("--captions-jsonl", action="append", required=True,
                   help="逐行 caption list 的 JSONL；可重复")
    p.add_argument("--tokenizer", default="llada", choices=["llada", "siglip_text"])
    p.add_argument("--tokenizer-model", default=None)
    p.add_argument("--text-len", type=int, default=64)
    p.add_argument("--df-min", type=int, default=10)
    p.add_argument("--max-images", type=int, default=0)
    args = p.parse_args(argv)
    payload = build(args.tokenizer, args.tokenizer_model, args.captions_jsonl,
                    args.text_len, args.df_min, args.max_images)
    out = Path(args.output)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n",
                   encoding="utf-8")
    print(f"lexicon: {len(payload['words'])} words from "
          f"{payload['n_captions']} captions, {len(payload['skipped'])} skipped "
          f"-> {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
