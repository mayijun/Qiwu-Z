"""教师可解性只读探针：原生 no-mask SigLIP2 是否偏好“金标 caption”而非替换干扰项的同句。

对应 DEV §2.2.79 Phase 0 的 G0c：给定一份 cloze 样本表（row/caption/target_str/
candidate_strs），对每条样本构造 K 条候选句（原句 + 把金标词替换为每个干扰项），
用冻结 SigLIP2 图像/文本 pooler 计算余弦，统计：

- own_top1：原句是否排在 K 条候选句第一；
- margin：cos(原句) − mean(cos(干扰句))；
- 按组/按样本的 bootstrap 置信区间。

这是“数据里存在图像可解信号”的操作性代理，不是 I(z;y|c)>0 的证明，也不是
学生 Z 已对齐的证据。脚本只读 parquet 图像与冻结教师，不加载/不写任何 JEPA
checkpoint，不写训练状态。支持 CPU（远程 GPU 被其他实验占用时）与 CUDA。

用法示例：
  python dev/probe_cloze_teacher_solvability.py \
    --samples-jsonl /path/cloze_samples.jsonl \
    --parquet /path/flickr30k_train.parquet \
    --output /path/teacher_solvability.json \
    --samples 256 --k 16 --device cpu

按 dev/ 约束，所有路径/规模均由参数显式给出，不绑定任何 run 或固定数据集。
"""

from __future__ import annotations

import argparse
import hashlib
import io
import json
import random
import re
import sys
from pathlib import Path
from typing import Iterable, Sequence

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--samples-jsonl", required=True)
    p.add_argument("--parquet", required=True)
    p.add_argument("--output", required=True)
    p.add_argument("--model", default="google/siglip2-base-patch16-224")
    p.add_argument("--samples", type=int, default=256)
    p.add_argument("--skip", type=int, default=0)
    p.add_argument("--k", type=int, default=16, help="最多使用多少个候选（含金标）")
    p.add_argument("--text-length", type=int, default=64)
    p.add_argument("--image-size", type=int, default=256)
    p.add_argument("--batch-images", type=int, default=8)
    p.add_argument("--batch-texts", type=int, default=64)
    p.add_argument("--device", default="cpu")
    p.add_argument("--query-mode", default="caption",
                   choices=["caption", "local", "word"],
                   help="caption：原句替换；local：只用 ±2 窗口 + 候选词构造局部句"
                        "（对应 local-context cloze）；word：只用固定模板 + 候选词做零样本 K 路"
                        "（对应 fixed 模式的常数 query）")
    p.add_argument("--word-template", default="a photo of a {}",
                   help="word 模式的固定文本模板；所有候选共享，只有词本身不同")
    p.add_argument("--bootstrap", type=int, default=2000)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--max-rows", type=int, default=0, help="0 表示扫描到所需行")
    return p.parse_args(argv)


def load_samples(path: str, skip: int, n: int) -> list[dict]:
    rows = []
    with open(path, "r", encoding="utf-8") as f:
        for i, line in enumerate(f):
            if i < skip:
                continue
            rows.append(json.loads(line))
            if len(rows) >= n:
                break
    if not rows:
        raise SystemExit("没有读到样本")
    return rows


def iter_parquet_images(path: str, wanted: set[int],
                        max_rows: int = 0) -> Iterable[tuple[int, object]]:
    """按行号流式读取 parquet 图像，只 decoder 需要的行。

    兼容两种存储：image.bytes（内嵌字节）或 image.path（HF datasets 的 lazy
    引用）。path 不存在时尝试把 `/root/autodl-tmp/autodl-pub` 换成
    `/root/autodl-pub`（AutoDL 数据盘常见布局），仍失败则跳过该行。
    """
    import os
    import pyarrow.parquet as pq
    from PIL import Image

    pf = pq.ParquetFile(path)
    seen = 0
    for batch in pf.iter_batches(columns=["image"], batch_size=128):
        for row in batch.to_pylist():
            if seen in wanted:
                payload = row.get("image") or {}
                raw = payload.get("bytes")
                img = None
                if raw:
                    img = Image.open(io.BytesIO(raw)).convert("RGB")
                else:
                    p = payload.get("path")
                    if p and os.path.exists(p):
                        img = Image.open(p).convert("RGB")
                    elif p:
                        alt = str(p).replace("/root/autodl-tmp/autodl-pub", "/root/autodl-pub")
                        if os.path.exists(alt):
                            img = Image.open(alt).convert("RGB")
                if img is not None:
                    yield seen, img
            seen += 1
            if max_rows and seen >= max_rows:
                return
            if len(wanted) == 0:
                return


def substitute_word(caption: str, target: str, repl: str) -> str | None:
    pat = re.compile(r"\b" + re.escape(target) + r"\b", re.IGNORECASE)
    out, count = pat.subn(repl, caption, count=1)
    if count != 1:
        return None
    return out


def normalize(x):
    import torch
    return torch.nn.functional.normalize(x.float(), dim=-1)


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)
    import torch
    from transformers import AutoModel, AutoTokenizer

    samples = load_samples(args.samples_jsonl, args.skip, args.samples)
    # 每条样本最多 K 个候选（含金标）；候选不足时保留实际数量。
    for s in samples:
        s["candidate_strs"] = s["candidate_strs"][:args.k]
        if s["target_str"] not in s["candidate_strs"]:
            s["candidate_strs"] = [s["target_str"]] + s["candidate_strs"][:args.k - 1]
    wanted = {int(s["row"]) for s in samples}
    images = {}
    for row, img in iter_parquet_images(args.parquet, set(wanted), args.max_rows):
        images[row] = img
        if len(images) == len(wanted):
            break
    missing = wanted - set(images)
    samples = [s for s in samples if int(s["row"]) in images]
    if not samples:
        raise SystemExit(f"没有找到任何图像；缺失 {len(missing)} 行")

    device = torch.device(args.device)
    model = AutoModel.from_pretrained(args.model).to(device).eval()
    tok = AutoTokenizer.from_pretrained(args.model)

    def text_ids(texts: list[str]):
        enc = tok(texts, padding="max_length", max_length=args.text_length,
                  truncation=True, return_tensors="pt")
        return enc["input_ids"].to(device)

    def encode_images(batch: list) -> torch.Tensor:
        import torch.nn.functional as F
        tensors = []
        for img in batch:
            t = torch.frombuffer(bytearray(img.tobytes()), dtype=torch.uint8)
            t = t.view(img.size[1], img.size[0], 3).permute(2, 0, 1).float() / 255.0
            # 每张图先单独 resize：parquet 行之间的原始尺寸可能不同。
            t = F.interpolate(t.unsqueeze(0),
                              size=(args.image_size, args.image_size),
                              mode="bilinear", align_corners=False)[0]
            tensors.append(t)
        pixels = torch.stack(tensors)
        pixels = ((pixels - 0.5) / 0.5).to(device)
        with torch.no_grad():
            vision = model.vision_model(
                pixel_values=pixels,
                interpolate_pos_encoding=args.image_size != 224)
        return normalize(vision.pooler_output)

    def encode_texts(texts: list[str]) -> torch.Tensor:
        with torch.no_grad():
            out = model.text_model(input_ids=text_ids(texts), attention_mask=None)
        return normalize(out.pooler_output)

    records = []
    # 先把“可替换”的候选句准备好；替换失败（复数/子词/多义）直接丢弃该候选，
    # 避免把原句当干扰项稀释 margin。少于 2 条候选的样本不参与统计。
    prepared = []
    query_mode = getattr(args, "query_mode", "caption")
    for s in samples:
        if query_mode == "word":
            words = [s["target_str"]] + [c for c in s["candidate_strs"]
                                         if c != s["target_str"]]
            texts = [args.word_template.format(w) for w in words]
        elif query_mode == "local" and s.get("window_tokens") is not None:
            vis = list(s["window_tokens"])
            slot = int(s.get("window_slot_index", 0))

            def build(word: str) -> str:
                return " ".join(vis[:slot] + [word] + vis[slot:])

            texts = [build(s["target_str"])]
            for cand in s["candidate_strs"]:
                if cand == s["target_str"]:
                    continue
                texts.append(build(cand))
        else:
            texts = [s["caption"]]
            for cand in s["candidate_strs"]:
                if cand == s["target_str"]:
                    continue
                sub = substitute_word(s["caption"], s["target_str"], cand)
                if sub is not None:
                    texts.append(sub)
        if len(texts) >= 2:
            s["_texts"] = texts
            prepared.append(s)
    samples = prepared
    if not samples:
        raise SystemExit("所有样本的候选句都无法替换出至少两个不同句子")
    # 按行号排序，利于 parquet 流式缓存与复现。
    samples.sort(key=lambda s: int(s["row"]))
    for start in range(0, len(samples), args.batch_images):
        chunk = samples[start:start + args.batch_images]
        imgs = [images[int(s["row"])] for s in chunk]
        img_feat = encode_images(imgs)
        flat_texts = []
        spans = []
        for s in chunk:
            texts = s["_texts"]
            spans.append((len(flat_texts), len(flat_texts) + len(texts)))
            flat_texts.extend(texts)
        text_feat = []
        for i in range(0, len(flat_texts), args.batch_texts):
            text_feat.append(encode_texts(flat_texts[i:i + args.batch_texts]))
        text_feat = torch.cat(text_feat, dim=0)
        for bi, s in enumerate(chunk):
            lo, hi = spans[bi]
            sims = (text_feat[lo:hi] @ img_feat[bi]).tolist()
            gold_idx = 0  # 构造时原句固定在第一位
            own = sims[gold_idx]
            others = [v for j, v in enumerate(sims) if j != gold_idx]
            margin = own - (sum(others) / max(1, len(others)))
            rank = 1 + sum(1 for v in others if v > own)
            records.append({
                "row": int(s["row"]),
                "group": s.get("group"),
                "n_present": s.get("n_present"),
                "target_str": s["target_str"],
                "k": len(sims),
                "own_score": float(own),
                "margin": float(margin),
                "own_top1": bool(rank == 1),
                "own_rank": int(rank),
            })
        print(f"scored {min(start + args.batch_images, len(samples))}/{len(samples)}",
              flush=True)

    n = len(records)
    top1 = sum(r["own_top1"] for r in records) / n
    margins = [r["margin"] for r in records]
    mean_margin = sum(margins) / n
    rng = random.Random(args.seed)
    boots = []
    for _ in range(args.bootstrap):
        idx = [rng.randrange(n) for _ in range(n)]
        boots.append(sum(margins[i] for i in idx) / n)
    boots.sort()
    lo = boots[int(0.025 * len(boots))]
    hi = boots[int(0.975 * len(boots)) - 1]
    by_group = {}
    for r in records:
        g = r.get("group") or "unknown"
        d = by_group.setdefault(g, {"n": 0, "top1": 0, "margin": 0.0})
        d["n"] += 1
        d["top1"] += int(r["own_top1"])
        d["margin"] += r["margin"]
    for g, d in by_group.items():
        d["top1_rate"] = d["top1"] / max(1, d["n"])
        d["mean_margin"] = d["margin"] / max(1, d["n"])
    by_n_present = {}
    for r in records:
        key = str(r.get("n_present"))
        d = by_n_present.setdefault(key, {"n": 0, "top1": 0, "margin": 0.0})
        d["n"] += 1
        d["top1"] += int(r["own_top1"])
        d["margin"] += r["margin"]
    for k, d in by_n_present.items():
        d["top1_rate"] = d["top1"] / max(1, d["n"])
        d["mean_margin"] = d["margin"] / max(1, d["n"])

    summary = {
        "samples_jsonl": args.samples_jsonl,
        "samples_sha256": hashlib.sha256(Path(args.samples_jsonl).read_bytes()).hexdigest(),
        "parquet": args.parquet,
        "model": args.model,
        "device": args.device,
        "query_mode": args.query_mode,
        "word_template": args.word_template if args.query_mode == "word" else None,
        "n": n,
        "k_mean": sum(r["k"] for r in records) / n,
        "own_top1": top1,
        "mean_margin": mean_margin,
        "margin_ci95": [lo, hi],
        "own_rank_mean": sum(r["own_rank"] for r in records) / n,
        "by_group": by_group,
        "by_n_present": by_n_present,
        "boundary": "Frozen teacher preference on substituted captions; not a proof of I(z;y|c)>0, "
                    "student Z alignment, or decoder use. Substitution is first whole-word occurrence; "
                    "missing target strings fall back to the original caption. word 模式用固定模板"
                    "拼接候选词，衡量图像与候选词的零样本可判别性，不代表学生可学性。",
    }
    out = Path(args.output)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps({"summary": summary, "records": records},
                              ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
