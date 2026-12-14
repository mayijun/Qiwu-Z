#!/usr/bin/env python3
"""C313 / DEV §2.2.80 Gate 0（本地 CPU 版）：固定 pooled 特征上的概念锚迁移。

输入一个已导出的 pooled 特征 ``.pt``（含 ``image_final_mean`` /
``text_final_mean`` 以及可选 ``teacher_image`` / ``teacher_text``）和同一 512
行的 caption 列表；用文本侧拟合余弦概念分类器 W，再测图像侧迁移、图像侧
自身上界、教师侧可解性与置换 null。全部是固定特征上的线性/余弦读出，
不加载模型、不训练编码器、不写任何训练状态。

它回答的是“文本定义的概念轴是否已部分存在于学生图像 Z / 教师图像特征中”，
不是语义接地、instance 对齐或 decoder 使用证明。
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from model.shared_concept import concept_labels  # noqa: E402


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--features-pt", required=True)
    p.add_argument("--anchor-features-pt", default=None,
                   help="可选：用该特征文件的文本侧拟合 W（默认与 features-pt 相同）；"
                        "用于把 p0h 的固定锚 W 应用到 step-N 的目标特征")
    p.add_argument("--captions-json", required=True,
                   help="{'rows': [{'row': int, 'captions': [str, ...]}, ...]}")
    p.add_argument("--lexicon", required=True)
    p.add_argument("--output", required=True)
    p.add_argument("--save-anchor-w", default=None,
                   help="可选：把文本锚 W 保存为 {weight,ids,tau,meta} .pt（C315 冻结锚）")
    p.add_argument("--save-reference-bias", default=None,
                   help="§2.2.82：把 anchor 图像 train split 的逐类平均 logit 保存为 {bias,ids,tau}")
    p.add_argument("--anchor-w", default=None,
                   help="§2.2.82：用该冻结锚 .pt 计算 reference bias，而不是重新拟合 W")
    p.add_argument("--caption-index", type=int, default=0)
    p.add_argument("--tokenizer", default="llada", choices=["llada", "siglip_text"])
    p.add_argument("--tokenizer-model", default=None)
    p.add_argument("--text-len", type=int, default=64)
    p.add_argument("--train-rows", type=int, default=307)
    p.add_argument("--val-rows", type=int, default=102)
    p.add_argument("--split-seed", type=int, default=123)
    p.add_argument("--steps", type=int, default=300)
    p.add_argument("--lr", type=float, default=0.05)
    p.add_argument("--tau", type=float, default=0.07)
    p.add_argument("--null-reps", type=int, default=200)
    p.add_argument("--seed", type=int, default=313)
    p.add_argument("--device", default="cpu")
    return p.parse_args(argv)


def _sha(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def _load_lexicon(path: str):
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    ids = data["ids"] if isinstance(data, dict) else data
    return [int(x) for x in ids]


def _tokenize(kind: str, model: str | None, captions, text_len: int):
    if kind == "siglip_text":
        # 轻量路径：只依赖 `tokenizers`（本机 `transformers` 导入极慢）。
        from dev.common.siglip_tokenizer import encode_fixed, load_siglip_tokenizer
        tok, pad = load_siglip_tokenizer(model or "google/siglip2-base-patch16-224")
        ids = encode_fixed(tok, pad, captions, int(text_len))
        return torch.tensor(ids, dtype=torch.long), pad
    from dev.mine_discriminative_cloze import load_tokenizer
    tok = load_tokenizer(kind, model)
    pad = int(tok.pad_id)
    out = []
    for cap in captions:
        ids = tok.encode(str(cap), text_len)[:text_len]
        out.append(ids + [pad] * (text_len - len(ids)))
    return torch.tensor(out, dtype=torch.long), pad


def _fit_head(pool, present, gold, active, steps, lr, tau):
    m = int(present.size(1))
    w = torch.nn.Parameter(torch.randn(m, pool.size(1), device=pool.device) * 0.02)
    opt = torch.optim.Adam([w], lr=float(lr))
    gold_onehot = F.one_hot(gold, num_classes=m).bool()
    neg = present & ~gold_onehot
    z = F.normalize(pool.float(), dim=-1)
    for _ in range(int(steps)):
        logits = (z @ F.normalize(w, dim=-1).t()) / float(tau)
        logits = logits.masked_fill(neg, -1e4)
        loss = F.cross_entropy(logits[active], gold[active])
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
    return w.detach()


def _predict(w, pool, present, gold, active, tau):
    m = int(present.size(1))
    gold_onehot = F.one_hot(gold, num_classes=m).bool()
    neg = present & ~gold_onehot
    logits = (F.normalize(pool.float(), dim=-1)
              @ F.normalize(w.float(), dim=-1).t()) / float(tau)
    logits = logits.masked_fill(neg, -1e4)
    pred = logits.argmax(dim=1)
    if not bool(active.any()):
        return 0.0, pred
    return float((pred[active] == gold[active]).float().mean()), pred


def main(argv=None) -> int:
    args = parse_args(argv)
    torch.manual_seed(args.seed)
    device = torch.device(args.device)
    caps_blob = json.loads(Path(args.captions_json).read_text(encoding="utf-8"))
    rows = caps_blob["rows"] if isinstance(caps_blob, dict) else caps_blob
    captions = [r["captions"][int(args.caption_index)] for r in rows]
    n = len(captions)
    if n < 20:
        raise SystemExit("caption 行数过少")
    ids, pad = _tokenize(args.tokenizer, args.tokenizer_model, captions, args.text_len)
    ids = ids.to(device)
    valid = ids != pad
    lex_ids = _load_lexicon(args.lexicon)
    lex = torch.tensor(lex_ids, dtype=torch.long, device=device)
    present, gold, active = concept_labels(ids, valid, lex)

    feats = torch.load(args.features_pt, map_location="cpu", weights_only=False)
    anchor_feats = feats if not args.anchor_features_pt else torch.load(
        args.anchor_features_pt, map_location="cpu", weights_only=False)

    def take(blob, key, dtype=torch.float32):
        if key not in blob:
            return None
        v = blob[key]
        if v.size(0) != n:
            raise SystemExit(f"{key} 行数 {v.size(0)} != captions {n}")
        return v.to(device=device, dtype=dtype)

    pools = {
        "image": take(feats, "image_final_mean"),
        "text": take(feats, "text_final_mean"),
        "teacher_image": take(feats, "teacher_image"),
        "teacher_text": take(feats, "teacher_text"),
    }
    if args.anchor_features_pt:
        anchor_pools = {
            "image": take(anchor_feats, "image_final_mean"),
            "text": take(anchor_feats, "text_final_mean"),
        }
    else:
        anchor_pools = pools
    g = torch.Generator().manual_seed(int(args.split_seed))
    perm = torch.randperm(n, generator=g)
    n_train = min(int(args.train_rows), n - 2)
    n_val = min(int(args.val_rows), n - n_train - 1)
    train_idx = perm[:n_train]
    val_idx = perm[n_train:n_train + n_val]
    test_idx = perm[n_train + n_val:]

    if args.save_anchor_w:
        _w = _fit_head(anchor_pools["text"][train_idx], present[train_idx],
                       gold[train_idx], active[train_idx],
                       args.steps, args.lr, args.tau)
        Path(args.save_anchor_w).parent.mkdir(parents=True, exist_ok=True)
        torch.save({
            "weight": _w.detach().cpu(),
            "ids": [int(x) for x in lex_ids],
            "tau": float(args.tau),
            "meta": {
                "anchor_features_pt": str(args.anchor_features_pt or args.features_pt),
                "captions_json": str(args.captions_json),
                "train_rows": int(train_idx.numel()),
                "split_seed": int(args.split_seed),
                "steps": int(args.steps),
                "lr": float(args.lr),
                "boundary": "固定文本锚 W；只由 anchor 文本 train split 拟合。",
            },
        }, args.save_anchor_w)

    if args.save_reference_bias:
        if anchor_pools["image"] is None:
            raise SystemExit("--save-reference-bias 需要 anchor 图像特征")
        if args.anchor_w:
            _ablob = torch.load(args.anchor_w, map_location="cpu", weights_only=False)
            _w = _ablob["weight"].to(device=device, dtype=torch.float32)
            if tuple(int(x) for x in _ablob.get("ids", ())) != tuple(lex_ids):
                raise SystemExit("--anchor-w ids 与 lexicon 不一致")
            if abs(float(_ablob.get("tau", args.tau)) - float(args.tau)) > 1e-8:
                raise SystemExit("--anchor-w tau 与 --tau 不一致")
        else:
            _w = _fit_head(anchor_pools["text"][train_idx], present[train_idx],
                           gold[train_idx], active[train_idx],
                           args.steps, args.lr, args.tau)
        _ref = (torch.nn.functional.normalize(anchor_pools["image"], dim=-1)
                @ torch.nn.functional.normalize(_w, dim=-1).t()) / float(args.tau)
        Path(args.save_reference_bias).parent.mkdir(parents=True, exist_ok=True)
        _bias = _ref[train_idx].mean(dim=0).detach().cpu()
        Path(args.save_reference_bias).write_text(json.dumps({
            "schema": "jepa-reference-logit-bias/v1",
            "bias": [float(x) for x in _bias.tolist()],
            "ids": [int(x) for x in lex_ids],
            "tau": float(args.tau),
            "meta": {
                "anchor_features_pt": str(args.anchor_features_pt or args.features_pt),
                "captions_json": str(args.captions_json),
                "train_rows": int(train_idx.numel()),
                "split_seed": int(args.split_seed),
                "steps": int(args.steps),
                "lr": float(args.lr),
                "boundary": ("固定 p0h 图像 train split 的逐类平均 logit；"
                             "只用于 §2.2.82 的 u-b 校准，不使用 val/test 标签。"),
            },
        }, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    def _fit_eval(fit_side, eval_side):
        src = anchor_pools[fit_side]
        dst = pools[eval_side]
        if src is None or dst is None:
            return None
        w = _fit_head(src[train_idx], present[train_idx], gold[train_idx],
                      active[train_idx], args.steps, args.lr, args.tau)
        out = {}
        for name, idx in (("train", train_idx), ("val", val_idx), ("test", test_idx)):
            acc, _ = _predict(w, dst[idx], present[idx], gold[idx],
                              active[idx], args.tau)
            out[name] = acc
        return out

    def _fit_eval_direct(src, dst):
        if src is None or dst is None:
            return None
        w = _fit_head(src[train_idx], present[train_idx], gold[train_idx],
                      active[train_idx], args.steps, args.lr, args.tau)
        out = {}
        for name, idx in (("train", train_idx), ("val", val_idx), ("test", test_idx)):
            acc, _ = _predict(w, dst[idx], present[idx], gold[idx],
                              active[idx], args.tau)
            out[name] = acc
        return out

    # 主判据：文本锚 -> 图像；上界：图像 -> 图像；反向：图像 -> 文本。
    text_anchor = _fit_eval("text", "text")
    text_to_image = _fit_eval("text", "image")
    image_self = _fit_eval("image", "image")
    image_to_text = _fit_eval("image", "text")
    teacher_text_to_image = _fit_eval_direct(
        pools["teacher_text"], pools["teacher_image"])
    teacher_image_self = _fit_eval_direct(
        pools["teacher_image"], pools["teacher_image"])

    # 图像行置换 null（test split）：保留特征，打乱与文本/gold 的配对。
    null = []
    if pools["image"] is not None:
        w = _fit_head(anchor_pools["text"][train_idx], present[train_idx],
                      gold[train_idx], active[train_idx], args.steps,
                      args.lr, args.tau)
        gg = torch.Generator().manual_seed(int(args.seed) + 1)
        for _ in range(int(args.null_reps)):
            p = torch.randperm(test_idx.numel(), generator=gg)
            acc, _ = _predict(w, pools["image"][test_idx][p],
                              present[test_idx], gold[test_idx],
                              active[test_idx], args.tau)
            null.append(acc)
    null_t = torch.tensor(null)
    n_present = present[test_idx].sum(dim=1).float()
    eff = (lex.numel() - (n_present - 1)).clamp_min(2.0)
    chance = float((1.0 / eff)[active[test_idx]].mean()) if bool(
        active[test_idx].any()) else 0.0

    result = {
        "schema": "jepa-concept-anchor-local-gate/v1",
        "features_pt": str(args.features_pt),
        "features_sha256": _sha(args.features_pt),
        "captions_json": str(args.captions_json),
        "captions_sha256": _sha(args.captions_json),
        "lexicon": str(args.lexicon),
        "lexicon_sha256": _sha(args.lexicon),
        "lexicon_size": len(lex_ids),
        "n_rows": n,
        "split": {"train": int(train_idx.numel()), "val": int(val_idx.numel()),
                  "test": int(test_idx.numel()), "seed": int(args.split_seed)},
        "active_rows": int(active.sum()),
        "test_active": int(active[test_idx].sum()),
        "test_gold_classes": int(torch.unique(gold[test_idx][active[test_idx]]).numel())
        if bool(active[test_idx].any()) else 0,
        "chance_top1_test": chance,
        "text_anchor": text_anchor,
        "text_to_image": text_to_image,
        "image_self": image_self,
        "image_to_text": image_to_text,
        "teacher_text_to_image": teacher_text_to_image,
        "teacher_image_self": teacher_image_self,
        "image_perm_null_mean": float(null_t.mean()) if null else 0.0,
        "image_perm_null_p95": float(null_t.quantile(0.95)) if null else 0.0,
        "steps": int(args.steps),
        "lr": float(args.lr),
        "tau": float(args.tau),
        "boundary": ("固定特征上的线性/余弦读出；不训练编码器，"
                     "不证明语义接地、instance 对齐、decoder 使用或训练收益。"),
    }
    Path(args.output).parent.mkdir(parents=True, exist_ok=True)
    Path(args.output).write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n",
                                 encoding="utf-8")
    print(json.dumps({k: result[k] for k in (
        "n_rows", "active_rows", "chance_top1_test", "text_anchor",
        "text_to_image", "image_self", "image_to_text",
        "teacher_text_to_image", "teacher_image_self",
        "image_perm_null_mean", "image_perm_null_p95")},
        ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
