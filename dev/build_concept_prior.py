#!/usr/bin/env python3
r"""DEV §2.2.81：从训练 manifest 估计 gold 类先验 π_c（C317 数据前置）。

只读训练流 caption 的文本列，不读取图像、不加载模型、不写训练状态。对每个
parquet spec 取与训练一致的 caption（默认 ``text_selection=first``，即列表
首条），用与训练相同的 tokenizer 与 §2.2.80 的 gold 规则（同句第一个词表词），
统计有词表金标的行的类频数，得到

    π_c = (count_c + α) / (Σ_obs count + α K_obs)，未观测类 π_c = 0，

其中 α 只在**观测类**上做 Laplace 平滑。未观测类不能平滑成正先验，否则
\(\omega_c=\pi_c^{-1}/Z\) 会被大量虚拟类主导，权重整体塌到 0。

输出 JSON：``{"schema", "prior", "ids", "counts", "meta"}``；prior 已归一化到
和 1，可直接传给 ``--shared-concept-class-prior``。脚本不提供任何默认 run /
manifest / 词表路径，必须显式传参。
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from dev.eval_concept_anchor_features import _load_lexicon, _tokenize  # noqa: E402
from dev.mine_discriminative_cloze import iter_caption_rows  # noqa: E402
from model.shared_concept import concept_labels  # noqa: E402


def _sha(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def _train_specs(manifest: str) -> list[dict]:
    blob = json.loads(Path(manifest).read_text(encoding="utf-8"))
    specs = blob.get("train") if isinstance(blob, dict) else None
    if not specs:
        raise SystemExit(f"manifest 缺少 train specs：{manifest}")
    return list(specs)


def _lexicon_words(path: str) -> list[str] | None:
    blob = json.loads(Path(path).read_text(encoding="utf-8"))
    if isinstance(blob, dict) and isinstance(blob.get("words"), list):
        return [str(w) for w in blob["words"]]
    return None


def _caption_stream(specs, text_key_default: str, limit: int):
    """按 manifest spec 顺序产出与训练一致的 caption（只读文本列）。"""
    produced = 0
    for spec in specs:
        if spec.get("type") == "imagefolder":
            raise SystemExit(
                "imagefolder spec 需要类名模板生成文本，本脚本只支持 parquet 图文对；"
                "请给当前训练 manifest 或先单独构造对应先验")
        files = spec.get("data_files")
        if not files:
            raise SystemExit(f"train spec 缺少 data_files：{spec.get('name')}")
        selection = str(spec.get("text_selection", "first"))
        if selection != "first":
            raise SystemExit(
                f"不支持的 text_selection={selection}：先验必须与训练取 caption 的"
                "规则一致，当前只实现 first")
        text_key = str(spec.get("text_key", text_key_default))
        spec_limit = int(spec.get("limit") or 0)
        for row in iter_caption_rows(
                files, text_key, max_images=spec_limit):
            caps = row.get("captions") or []
            if not caps:
                continue
            yield str(caps[0])
            produced += 1
            if limit and produced >= limit:
                return


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--manifest", required=True,
                   help="训练 manifest JSON（只读其 train specs）")
    p.add_argument("--lexicon", required=True,
                   help="概念词表 JSON（ids 顺序必须与训练一致）")
    p.add_argument("--output", required=True)
    p.add_argument("--text-key", default="caption",
                   help="manifest spec 未给 text_key 时的列名（默认 caption）")
    p.add_argument("--tokenizer", default="siglip_text",
                   choices=["llada", "siglip_text"])
    p.add_argument("--tokenizer-model", default=None)
    p.add_argument("--text-len", type=int, default=64)
    p.add_argument("--laplace", type=float, default=1.0,
                   help="只在观测类上平滑的加数 α（默认 1）")
    p.add_argument("--limit", type=int, default=0,
                   help="最多读取多少行 caption；0=全部（调试用）")
    p.add_argument("--chunk", type=int, default=4096)
    p.add_argument("--top-k", type=int, default=10)
    p.add_argument("--device", default="cpu")
    args = p.parse_args(argv)
    if float(args.laplace) < 0.0:
        raise SystemExit("--laplace 必须 >=0")
    if int(args.chunk) < 1:
        raise SystemExit("--chunk 必须 >=1")

    lex_ids = _load_lexicon(args.lexicon)
    if len(lex_ids) < 2:
        raise SystemExit("lexicon 至少需要两个 id")
    lex = torch.tensor(lex_ids, dtype=torch.long, device=args.device)
    m = len(lex_ids)
    counts = torch.zeros(m, dtype=torch.float64)

    specs = _train_specs(args.manifest)
    captions: list[str] = []
    n_captions = 0
    n_rows = 0
    for cap in _caption_stream(specs, args.text_key, int(args.limit)):
        captions.append(cap)
        if len(captions) >= int(args.chunk):
            ids, pad = _tokenize(args.tokenizer, args.tokenizer_model,
                                 captions, args.text_len)
            ids = ids.to(args.device)
            present, gold, active = concept_labels(ids, ids != pad, lex)
            counts += torch.bincount(
                gold[active].cpu(), minlength=m).to(torch.float64)
            n_captions += len(captions)
            n_rows += int(ids.size(0))
            captions = []
    if captions:
        ids, pad = _tokenize(args.tokenizer, args.tokenizer_model,
                             captions, args.text_len)
        ids = ids.to(args.device)
        present, gold, active = concept_labels(ids, ids != pad, lex)
        counts += torch.bincount(
            gold[active].cpu(), minlength=m).to(torch.float64)
        n_captions += len(captions)
        n_rows += int(ids.size(0))
    if n_rows == 0:
        raise SystemExit("没有读到任何 caption 行")

    active_rows = int(counts.sum().item())
    if active_rows == 0:
        raise SystemExit("没有任何行命中词表金标；检查 lexicon/文本列/tokenizer")
    obs = counts > 0
    k_obs = int(obs.sum().item())
    prior = torch.zeros(m, dtype=torch.float64)
    prior[obs] = (counts[obs] + float(args.laplace)) / (
        counts[obs].sum() + float(args.laplace) * k_obs)
    mass = float(prior.sum().item())
    if abs(mass - 1.0) > 1e-9:
        raise SystemExit(f"内部错误：prior 和 {mass} != 1")

    p_obs = prior[obs]
    entropy = float(-(p_obs * p_obs.log()).sum().item())
    order = torch.argsort(prior, descending=True)
    words = _lexicon_words(args.lexicon)
    top = []
    for idx in order[:max(1, int(args.top_k))].tolist():
        if counts[idx] <= 0:
            continue
        top.append({
            "index": int(idx),
            "id": int(lex_ids[idx]),
            "word": words[idx] if words is not None and idx < len(words) else None,
            "count": int(counts[idx]),
            "prior": float(prior[idx]),
        })

    payload = {
        "schema": "jepa-concept-class-prior/v1",
        "prior": [float(x) for x in prior.tolist()],
        "ids": [int(x) for x in lex_ids],
        "counts": [int(x) for x in counts.tolist()],
        "meta": {
            "manifest": str(args.manifest),
            "manifest_sha256": _sha(args.manifest),
            "lexicon": str(args.lexicon),
            "lexicon_sha256": _sha(args.lexicon),
            "tokenizer": args.tokenizer,
            "tokenizer_model": args.tokenizer_model,
            "text_len": int(args.text_len),
            "laplace": float(args.laplace),
            "rows": int(n_rows),
            "captions": int(n_captions),
            "active_rows": int(active_rows),
            "coverage": float(active_rows) / float(max(1, n_rows)),
            "classes": int(k_obs),
            "entropy": entropy,
            "entropy_normalized": entropy / math.log(max(2, k_obs)),
            "max_prior": float(prior.max().item()),
            "top": top,
            "boundary": (
                "先验只由训练流 caption 的 gold 词频估计，不读图像、不证明测试分布；"
                "200 步窗口只见到训练流的一小段，窗口内类频数可能偏离数据集先验。"),
        },
    }
    out = Path(args.output)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n",
                   encoding="utf-8")
    print(json.dumps({
        "rows": n_rows, "active_rows": active_rows, "classes": k_obs,
        "coverage": payload["meta"]["coverage"],
        "entropy_normalized": payload["meta"]["entropy_normalized"],
        "max_prior": payload["meta"]["max_prior"],
        "top": top[:3], "output": str(out),
    }, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
