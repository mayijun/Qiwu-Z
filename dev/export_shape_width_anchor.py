#!/usr/bin/env python
r"""导出自锚 $\bar R^0_c$：DEV §2.2.113 逐词宽度证书的参考宽度（通用，只读）。

**分析对象与分析口径。**

- 分析对象：任意 checkpoint（`--ckpt`）+ 任意数据配置（`--data-config`）的**图像
  pooled Z** 与词表隶属；`--rows/--skip/--seed/--shuffle-buffer` 决定取哪些行，
  与 `dev/export_eval_pooled_features.py` 同一流口径。
- 分析口径：`--origin {mean,none}` 决定中心化原点（`mean`=所导行的均值，近似
  p0h 训练流均值）；`--min-samples` 决定哪些词可入锚（不足者写 `null`）；
  `--device/--dtype/--image-size/--text-max-len` 决定前向配置。
- 输出：`{"ids", "rbar0", "origin", "counts", ...}`，行序**逐位等于**
  `--shared-concept-lexicon` 的 `ids`，供逐词宽度审计 / 复现使用。
  `rbar0` 是 §2.2.113 的 $\bar R^0$（该参考 ckpt 上逐词的平均投影）。

**现状（C379 之后）。** 消费这个文件的训练侧损失（逐词 κ 上限，
`model/shape_width_memory.py`）已在 C379 三臂阴性后被删除：100 步 w=.1 的语义 CE
并不压窄逐词宽度（自质心原点下 \(\bar R\) .501→.510–.516），所以该干预没有对象可约束。
本工具保留为**测量入口**：它同时给出每词计数，用来判断任何逐词统计在给定预算下是否
可估（C379 的 `min_count` 修正就是靠它算出来的）。

**为什么不能只给现有入口加参数。** `dev/export_eval_pooled_features.py` 只导出
pooled 特征，不带词表隶属；`dev/eval_concept_anchor_features.py` 拟合的是文本锚
$W$（cosine head），不是逐词角宽度；`dev/common/stats.py` 的
`representation_geometry` 只有全局谱 / PR，没有逐词 $\bar R$。三者都无法在不
复制一份"逐词隶属 + 余弦均值"实现的前提下产出本文件，因此新增本入口，并把
可复用的 `word_rbar/load_lexicon` 下沉到 `dev/common/concept_geometry.py`。

用法::

  PYTHONPATH=. python dev/export_shape_width_anchor.py \
    --ckpt /path/to/p0h.pt --data-config /path/to/manifest.json \
    --lexicon /path/to/visual_lexicon_siglip.json \
    --rows 4096 --min-samples 20 --out anchor_p0h.json
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from dev.common.ckpt import build_model, load_blob, text_content_mask  # noqa: E402
from dev.common.concept_geometry import (  # noqa: E402
    finite_or_none, load_lexicon, word_rbar,
)
from model.shared_concept import concept_labels, masked_mean  # noqa: E402


def _sha256(path: str) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def parse_args(argv=None):
    p = argparse.ArgumentParser(
        description="导出 DEV §2.2.113 的逐词自锚 R̄⁰（只读）")
    p.add_argument("--ckpt", required=True, help="参考 checkpoint（如 p0h）")
    p.add_argument("--lexicon", required=True,
                   help="训练用词表 JSON（含 words/ids；行序 = shared_concept 词表）")
    p.add_argument("--data-config", default="",
                   help="数据 manifest；缺省时用合成流（仅 CPU 正确性冒烟）")
    p.add_argument("--rows", type=int, default=4096,
                   help="导出行数；默认 4096")
    p.add_argument("--skip", type=int, default=0)
    p.add_argument("--seed", type=int, default=123)
    p.add_argument("--shuffle-buffer", type=int, default=0,
                   help="0=严格顺序（与 pooled 特征导出同口径）")
    p.add_argument("--device", default="cpu")
    p.add_argument("--dtype", default="param",
                   choices=["param", "float32", "bfloat16"])
    p.add_argument("--image-size", type=int, default=0)
    p.add_argument("--text-max-len", type=int, default=0)
    p.add_argument("--origin", default="mean", choices=["mean", "none"],
                   help="中心化原点：mean=所导行的均值（默认）；none=零向量")
    p.add_argument("--min-samples", type=int, default=20,
                   help="进入自锚的最少行数；不足写 null（默认 20）")
    p.add_argument("--dump-rows", default="",
                   help="可选：把 z/present/origin 落盘（.pt），供**配对**逐词审计"
                        "复用同一批行；不传时行为与旧版逐位一致")
    p.add_argument("--out", required=True)
    return p.parse_args(argv)


def _rows_real(args, tok, text_len, image_size):
    from data_prepare.hf_datasets import mixture_iterator
    manifest = json.loads(Path(args.data_config).read_text(encoding="utf-8"))
    specs = manifest.get("eval") or manifest.get("train")
    if not specs:
        raise SystemExit("--data-config 缺少 eval/train specs")
    gen = mixture_iterator(
        specs, tok, int(tok.pad_id), text_len, image_size,
        seed=int(args.seed), shuffle_buffer=int(args.shuffle_buffer),
        augment=False)
    for _ in range(int(args.skip)):
        next(gen)
    for _ in range(int(args.rows)):
        im, tids = next(gen)
        yield im, tids


def _rows_synthetic(args, text_len, image_size):
    from data_prepare.synthetic import build_dataset
    images, captions, _, _ = build_dataset(
        int(args.rows), image_size, text_len, seed=int(args.seed))
    for i in range(int(args.rows)):
        yield images[i], captions[i].tolist()


def main(argv=None):
    args = parse_args(argv)
    if int(args.rows) < 2:
        raise SystemExit("--rows 必须 >=2")
    if int(args.skip) < 0:
        raise SystemExit("--skip 必须 >=0")
    if int(args.min_samples) < 2:
        raise SystemExit("--min-samples 必须 >=2")
    words, ids = load_lexicon(args.lexicon)
    blob = load_blob(args.ckpt)
    cfg, tok, model = build_model(blob, torch.device("cpu"), eval_mode=True)
    device = torch.device(args.device)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise SystemExit("--device cuda 但 CUDA 不可用")
    model.to(device)
    model.eval()
    if args.dtype == "float32":
        model.float()
    elif args.dtype == "bfloat16":
        model.bfloat16()
    dtype = next(model.parameters()).dtype
    image_size = int(args.image_size or cfg.image_size)
    text_len = int(args.text_max_len or cfg.text_len)
    if args.data_config and (tok is None or not hasattr(tok, "pad_id")):
        raise SystemExit("真实数据流需要 ckpt 里可恢复的 tokenizer_meta")
    pad_id = int(tok.pad_id) if tok is not None else 0

    feats, presents = [], []
    row_iter = (_rows_real(args, tok, text_len, image_size) if args.data_config
                else _rows_synthetic(args, text_len, image_size))
    with torch.no_grad():
        for im, tids in row_iter:
            img = (im.unsqueeze(0) if im.ndim == 3 else im).to(
                device=device, dtype=dtype)
            txt = torch.tensor([tids], dtype=torch.long, device=device)
            img_z, valid_i = model.image_online(img)
            valid_t = text_content_mask(txt, tok, pad_id) if tok is not None \
                else (txt != pad_id)
            present, _, _ = concept_labels(
                txt, valid_t, torch.tensor(ids, dtype=torch.long,
                                           device=txt.device))
            feats.append(masked_mean(img_z.float(), valid_i).cpu())
            presents.append(present.cpu())
    z = torch.cat(feats, dim=0)
    present = torch.cat(presents, dim=0)
    origin = z.double().mean(dim=0) if args.origin == "mean" else None
    rbar, counts = word_rbar(z, present, origin=origin)

    keep = counts >= int(args.min_samples)
    rbar0 = [finite_or_none(rbar[i]) if bool(keep[i]) else None
             for i in range(len(ids))]
    covered = int(sum(v is not None for v in rbar0))
    if covered == 0:
        raise SystemExit("没有任何词达到 --min-samples，自锚为空")
    out = {
        "schema": "jepa-shape-width-anchor/v1",
        "ids": ids,
        "words": words or None,
        "rbar0": rbar0,
        "counts": [int(c) for c in counts],
        "origin": [float(x) for x in origin] if origin is not None else None,
        "meta": {
            "ckpt": str(args.ckpt),
            "ckpt_sha256": _sha256(args.ckpt),
            "ckpt_step": blob.get("step") or blob.get("global_step"),
            "data_config": str(args.data_config) or None,
            "rows": int(args.rows),
            "skip": int(args.skip),
            "seed": int(args.seed),
            "shuffle_buffer": int(args.shuffle_buffer),
            "image_size": image_size,
            "text_len": text_len,
            "origin_mode": args.origin,
            "min_samples": int(args.min_samples),
            "dim": int(z.size(1)),
            "covered": covered,
            "coverage": covered / float(len(ids)),
            "lexicon": str(args.lexicon),
            "boundary": ("只读自锚导出：R̄ 依赖固定原点与度量（T1/T3），"
                         "未覆盖词写 null、不惩罚；不等于语义宽度或收益证据。"),
        },
    }
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    tmp = str(args.out) + ".tmp"
    with open(tmp, "w", encoding="utf-8") as handle:
        json.dump(out, handle, ensure_ascii=False, indent=2)
    Path(tmp).replace(args.out)
    if args.dump_rows:
        # 配对审计要在**同一批行**上重算两臂的 R̄ 并做行级 bootstrap，因此必须
        # 留下 z/present 与原点；只存聚合值会让配对结构丢失、方差被高估。
        torch.save({
            "schema": "jepa-shape-width-rows/v1",
            "z": z.float(),
            "present": present.bool(),
            "origin": origin.float() if origin is not None else None,
            "ids": list(ids),
            "words": words or None,
            "meta": out["meta"],
        }, args.dump_rows)
    print(json.dumps(out["meta"], ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
