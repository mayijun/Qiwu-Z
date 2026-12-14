"""语义标签的教师上限与逐层信息剖面审计（只读、CPU、参数化）。

回答两个问题，且都用**宏平均（按类平衡）**口径，因为微平均会被类先验抬高（DEV §2.2.91）：

1. **教师跨模态上限**：在同一标签协议下，用文本侧拟合的类锚去读图像侧特征，
   宏准确率是否高于机会？若教师自己在机会水平，则该协议不可跨模态求解，
   任何学生超过机会的部分只能来自类先验。
2. **逐层信息剖面**：对缓存的分层特征（embed/frontend/head/final 等），
   各自拟合同一个类锚并测宏/微准确率、有效秩，定位信息在哪一级被压缩。

无默认 run、无硬编码 ckpt：特征 pt、captions jsonl、词表 json 全部由参数给出；
tokenizer 从词表元数据读取，缺失时才要求显式 ``--tokenizer``。

用法::

    python dev/audit_semantic_label_ceiling.py \
        --features .trae/teacher-interface-audit/p0h_train4096_features.pt \
        --captions .trae/phase0/captions_train.jsonl \
        --lexicon .trae/c329-anchor/visual_lexicon_siglip.json \
        --layers teacher_text,teacher_image,text_head_mean,text_final_mean \
        --cross text:teacher_text,image:teacher_image \
        --holdout 512 --seed 123 --output out.json
"""
from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

import torch


def _load_tokenizer(lexicon: dict, override: str | None):
    """词表元数据给出 tokenizer；走 `dev/common/siglip_tokenizer` 的轻量路径。"""
    from dev.common.siglip_tokenizer import load_siglip_tokenizer

    path = override or lexicon.get("tokenizer") or ""
    if not path or not Path(path).is_file():
        model = lexicon.get("model") or path
        if not model:
            raise SystemExit("词表未记录 tokenizer/model，请显式传 --tokenizer")
        path = model
    tok, _pad = load_siglip_tokenizer(path)
    return tok


def make_labels(captions: list[str], tok, lexicon_ids: list[int]) -> torch.Tensor:
    """每句取**第一个**出现的词表词；缺失返回 -1（由调用方排除）。"""
    id2cls = {int(v): k for k, v in enumerate(lexicon_ids)}
    gold = torch.full((len(captions),), -1, dtype=torch.long)
    for i, cap in enumerate(captions):
        for tid in tok.encode(cap, add_special_tokens=True).ids:
            if tid in id2cls:
                gold[i] = id2cls[tid]
                break
    return gold


def fit_cosine_anchor(x: torch.Tensor, y: torch.Tensor, n_classes: int) -> torch.Tensor:
    """逐类均值行；缺失类用全局均值（余弦读出对全局公共分量不敏感）。"""
    g = x.mean(0)
    w = g.unsqueeze(0).repeat(n_classes, 1)
    for c in range(n_classes):
        m = y == c
        if int(m.sum()) > 0:
            w[c] = x[m].mean(0)
    return w


def cosine_logits(x: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
    return (torch.nn.functional.normalize(x, dim=1)
            @ torch.nn.functional.normalize(w, dim=1).t())


def macro_micro(pred: torch.Tensor, gold: torch.Tensor, cols: torch.Tensor) -> dict:
    """宏 = 每个类内准确率的等权平均（只在评测出现的类上）；微 = 全局。"""
    micro = float((pred == gold).float().mean())
    per = []
    for c in cols.tolist():
        m = gold == c
        if int(m.sum()) > 0:
            per.append(float((pred[m] == c).float().mean()))
    return {"micro": micro, "macro": float(sum(per) / max(len(per), 1)),
            "classes": len(per)}


def class_prior(gold: torch.Tensor, cols: torch.Tensor) -> dict:
    counts = torch.bincount(gold, minlength=int(cols.max()) + 1).float()
    p = counts / counts.sum()
    top = float(p[cols].max())
    return {"max_share": top, "max_share_class": int(torch.argmax(
        torch.where(torch.isin(torch.arange(p.numel()), cols), p, torch.zeros_like(p))))}


def effrank(x: torch.Tensor) -> float:
    xc = x - x.mean(0, keepdim=True)
    s = torch.linalg.svdvals(xc)
    q = s ** 2
    q = q / q.clamp_min(1e-30).sum()
    return float(torch.exp(-(q * torch.log(q.clamp_min(1e-12))).sum()))


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--features", required=True, help="含分层 pooled 特征的 .pt")
    ap.add_argument("--captions", required=True, help="每行一个 caption 列表的 jsonl")
    ap.add_argument("--lexicon", required=True, help="视觉词表 json（含 words/model/tokenizer）")
    ap.add_argument("--tokenizer", default=None, help="覆盖词表记录的 tokenizer 路径或 HF id")
    ap.add_argument("--layers", default="", help="逗号分隔的特征键；空=全部 *_mean 键")
    ap.add_argument("--cross", default="",
                    help="跨模态教师上限，形如 name:xkey>ykey,...；只读 xkey 拟合、ykey 评测")
    ap.add_argument("--holdout", type=int, default=512)
    ap.add_argument("--seed", type=int, default=123)
    ap.add_argument("--caption-index", type=int, default=0, help="取 caption 列表的第几条")
    ap.add_argument("--output", default=None)
    args = ap.parse_args(argv)

    blob = torch.load(args.features, map_location="cpu", weights_only=False)
    lexicon = json.loads(Path(args.lexicon).read_text())
    words = lexicon["words"]
    n_classes = len(words)
    tok = _load_tokenizer(lexicon, args.tokenizer)

    caps = [json.loads(line)[args.caption_index]
            for line in Path(args.captions).read_text().splitlines()]
    n = min(len(caps), int(blob[args.layers.split(",")[0] if args.layers
                               else "text_final_mean"].size(0)))
    gold = make_labels(caps[:n], tok, lexicon["ids"])

    layers = [s for s in args.layers.split(",") if s] or sorted(
        k for k in blob if k.endswith("_mean"))
    missing = [k for k in layers if k not in blob]
    if missing:
        raise SystemExit(f"特征缺少键: {missing}")

    act = torch.where(gold >= 0)[0]
    perm = act[torch.randperm(len(act), generator=torch.Generator().manual_seed(args.seed))]
    hold, pool = perm[:args.holdout], perm[args.holdout:]
    cols = torch.unique(gold[pool])
    prior = class_prior(gold[pool], cols)
    # 忽略 source 的最优常数解：全部预测训练流最高频类。
    best_const = prior["max_share"]
    chance = 1.0 / float(len(cols))

    out = {
        "protocol": {
            "features": args.features, "captions": args.captions,
            "lexicon": args.lexicon, "caption_index": args.caption_index,
            "holdout": int(len(hold)), "train": int(len(pool)),
            "seed": args.seed, "n_classes": n_classes,
            "train_classes": int(len(cols)), "chance_macro": chance,
            "best_constant_micro": best_const,
            "statistic": "macro = mean of per-class accuracy (prior-free); "
                         "micro is inflated by class prior",
        },
        "layers": {},
        "cross": {},
    }

    for key in layers:
        x = blob[key].float()
        w = fit_cosine_anchor(x[pool], gold[pool], n_classes)
        u = cosine_logits(x[hold], w)
        mask = torch.full((n_classes,), -1e4)
        mask[cols] = 0.0
        pred = (u + mask).argmax(1)
        res = macro_micro(pred, gold[hold], cols)
        res["effrank"] = effrank(x[act])
        res["dim"] = int(x.size(1))
        res["pred_max_share"] = float(torch.bincount(
            pred, minlength=n_classes).float().max() / pred.numel())
        out["layers"][key] = res

    for spec in [s for s in args.cross.split(",") if s]:
        name, pair = spec.split(":", 1)
        xkey, ykey = pair.split(">")
        w = fit_cosine_anchor(blob[xkey].float()[pool], gold[pool], n_classes)
        u = cosine_logits(blob[ykey].float()[hold], w)
        mask = torch.full((n_classes,), -1e4)
        mask[cols] = 0.0
        pred = (u + mask).argmax(1)
        res = macro_micro(pred, gold[hold], cols)
        res.update({"fit": xkey, "eval": ykey, "ratio_to_chance": res["macro"] / chance})
        out["cross"][name] = res

    text = json.dumps(out, ensure_ascii=False, indent=1)
    print(text)
    if args.output:
        Path(args.output).write_text(text)
    return 0


if __name__ == "__main__":
    sys.exit(main())
