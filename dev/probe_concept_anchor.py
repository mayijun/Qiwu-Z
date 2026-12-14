#!/usr/bin/env python3
"""C313 / DEV §2.2.80 Gate 0：文本锚到图像的概念迁移（只读）。

在给定 checkpoint 上提取冻结的 clean pooled 图文 Z，用**文本侧**拟合一个
余弦概念分类器 W，再在固定 eval 集上测：

1. 文本 held-out top-1（锚质量）；
2. 同一 W 零样本作用于图像 pooled Z 的 top-1（跨模态迁移，主判据）；
3. 只在图像侧拟合 W 的图像 top-1（图像上界，诊断）；
4. 只在图像侧拟合 W 再作用于文本 top-1（反向迁移，诊断）；
5. 机会、频率先验与图像行置换 null。

全部 no_grad、B 逐样本、无 optimizer/EMA/M̄/queue/checkpoint 写入。它不训练
模型、不证明语义接地或 instance 对齐；只判断“文本定义的概念轴是否已经
部分存在于学生图像 Z 中”，以及训练前的可迁移性上界。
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

from dev.common.ckpt import build_model, make_batch_fn  # noqa: E402
from dev.common.eval_set import fixed_eval_iter  # noqa: E402
from model.shared_concept import concept_labels, masked_mean  # noqa: E402


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("ckpt")
    p.add_argument("--manifest", default=None, help="训练 manifest；缺省用合成数据")
    p.add_argument("--eval-pt", required=True, help="dev/export_eval_set.py 导出的固定 eval")
    p.add_argument("--lexicon", required=True, help="dev/build_visual_lexicon.py 输出")
    p.add_argument("--output", required=True)
    p.add_argument("--fit-rows", type=int, default=2048)
    p.add_argument("--eval-rows", type=int, default=0, help="0=eval 全部")
    p.add_argument("--batch-size", type=int, default=8)
    p.add_argument("--steps", type=int, default=300)
    p.add_argument("--lr", type=float, default=0.05)
    p.add_argument("--tau", type=float, default=0.07)
    p.add_argument("--null-reps", type=int, default=200)
    p.add_argument("--seed", type=int, default=313)
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--skip", type=int, default=0)
    return p.parse_args(argv)


def _sha256(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def _load_lexicon(path: str):
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    ids = data["ids"] if isinstance(data, dict) else data
    if isinstance(data, dict) and data.get("words"):
        words = list(data["words"])
    else:
        words = [str(i) for i in ids]
    return [int(x) for x in ids], words


def _collect(model, batches, pad_id, limit: int):
    img_pool, txt_pool, txt_ids = [], [], []
    for img, ids in batches:
        with torch.no_grad():
            img_z, iv = model.image_online(img)
            txt_z, tv = model.text_online(ids, pad_id=pad_id)
            img_pool.append(masked_mean(img_z.float(), iv).detach().cpu())
            txt_pool.append(masked_mean(txt_z.float(), tv).detach().cpu())
        txt_ids.append(ids.detach().cpu())
        if limit and sum(x.size(0) for x in txt_ids) >= limit:
            break
    if not txt_ids:
        raise SystemExit("没有收集到样本")
    img_pool = torch.cat(img_pool, 0)
    txt_pool = torch.cat(txt_pool, 0)
    txt_ids = torch.cat(txt_ids, 0)
    if limit:
        img_pool = img_pool[:limit]
        txt_pool = txt_pool[:limit]
        txt_ids = txt_ids[:limit]
    return img_pool, txt_pool, txt_ids


def _eval_batches(path, device, skip, batch_size, limit):
    buf = []
    seen = 0
    for img, ids in fixed_eval_iter(path, device=device):
        if seen < int(skip):
            seen += 1
            continue
        buf.append((img.unsqueeze(0), ids.unsqueeze(0)))
        seen += 1
        if len(buf) >= batch_size:
            yield torch.cat([b[0] for b in buf], 0), torch.cat([b[1] for b in buf], 0)
            buf = []
            if limit and seen - skip >= limit:
                return
    if buf:
        yield torch.cat([b[0] for b in buf], 0), torch.cat([b[1] for b in buf], 0)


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
    blob = torch.load(args.ckpt, map_location="cpu", weights_only=False)
    cfg, tok, model = build_model(blob, device)
    pad_id = int(getattr(tok, "pad_id", 0))
    lexicon_ids, words = _load_lexicon(args.lexicon)
    if max(lexicon_ids) >= int(blob.get("vocab_size", 1 << 30)):
        raise SystemExit("lexicon id 超出 ckpt vocab_size")
    lex = torch.tensor(lexicon_ids, dtype=torch.long)
    model.eval()

    train_batch_fn = make_batch_fn(cfg, tok, args.manifest, args.batch_size, device,
                                   seed=args.seed)
    n_fit_batches = args.fit_rows // max(1, args.batch_size) + 2
    fit_img, fit_txt, fit_ids = _collect(
        model, (train_batch_fn() for _ in range(n_fit_batches)), pad_id,
        args.fit_rows)
    ev_img, ev_txt, ev_ids = _collect(
        model, _eval_batches(args.eval_pt, device, args.skip, args.batch_size,
                             args.eval_rows), pad_id, args.eval_rows)

    fit_valid = fit_ids != pad_id
    fit_present, fit_gold, fit_active = concept_labels(fit_ids, fit_valid, lex)
    ev_valid = ev_ids != pad_id
    ev_present, ev_gold, ev_active = concept_labels(ev_ids, ev_valid, lex)

    w_text = _fit_head(fit_txt.to(device), fit_present.to(device),
                       fit_gold.to(device), fit_active.to(device),
                       args.steps, args.lr, args.tau).cpu()
    w_image = _fit_head(fit_img.to(device), fit_present.to(device),
                        fit_gold.to(device), fit_active.to(device),
                        args.steps, args.lr, args.tau).cpu()

    ev_img_p = ev_img.to(device)
    ev_txt_p = ev_txt.to(device)
    ev_present_d = ev_present.to(device)
    ev_gold_d = ev_gold.to(device)
    ev_active_d = ev_active.to(device)

    text_top1, text_pred = _predict(w_text, ev_txt_p, ev_present_d,
                                    ev_gold_d, ev_active_d, args.tau)
    image_top1, image_pred = _predict(w_text, ev_img_p, ev_present_d,
                                      ev_gold_d, ev_active_d, args.tau)
    image_upper, _ = _predict(w_image, ev_img_p, ev_present_d,
                              ev_gold_d, ev_active_d, args.tau)
    reverse_text, _ = _predict(w_image, ev_txt_p, ev_present_d,
                               ev_gold_d, ev_active_d, args.tau)

    # 图像行置换 null：保留图像特征、打乱与文本/gold 的配对。
    g = torch.Generator().manual_seed(int(args.seed) + 1)
    null = []
    for _ in range(int(args.null_reps)):
        perm = torch.randperm(ev_img_p.size(0), generator=g)
        acc, _ = _predict(w_text, ev_img_p[perm], ev_present_d,
                          ev_gold_d, ev_active_d, args.tau)
        null.append(acc)
    null_t = torch.tensor(null)
    n_present = ev_present.sum(dim=1).float()
    eff = (lex.numel() - (n_present - 1)).clamp_min(2.0)
    chance = float((1.0 / eff)[ev_active_d].mean()) if bool(ev_active_d.any()) else 0.0
    # 训练集最频繁 gold 的常量预测（eval 上评估）；不构成独立语义基线。
    if bool(fit_active.any()):
        counts = torch.bincount(fit_gold[fit_active], minlength=lex.numel()).float()
        prior_cls = int(counts.argmax())
        prior_acc = float((ev_gold_d[ev_active_d] == prior_cls).float().mean())
    else:
        prior_acc = 0.0

    result = {
        "schema": "jepa-concept-anchor-gate/v1",
        "ckpt": str(args.ckpt),
        "ckpt_sha256": _sha256(args.ckpt),
        "eval_pt": str(args.eval_pt),
        "eval_sha256": _sha256(args.eval_pt),
        "lexicon": str(args.lexicon),
        "lexicon_sha256": _sha256(args.lexicon),
        "lexicon_size": len(lexicon_ids),
        "lexicon_words": words,
        "n_fit": int(fit_ids.size(0)),
        "n_eval": int(ev_ids.size(0)),
        "fit_active": int(fit_active.sum()),
        "eval_active": int(ev_active.sum()),
        "fit_gold_classes": int(torch.unique(fit_gold[fit_active]).numel())
        if bool(fit_active.any()) else 0,
        "eval_gold_classes": int(torch.unique(ev_gold[ev_active]).numel())
        if bool(ev_active.any()) else 0,
        "text_anchor_top1": text_top1,
        "text_fit_image_top1": image_top1,
        "image_fit_image_top1": image_upper,
        "image_fit_text_top1": reverse_text,
        "chance_top1": chance,
        "prior_top1": prior_acc,
        "image_perm_null_mean": float(null_t.mean()) if null else 0.0,
        "image_perm_null_p95": float(null_t.quantile(0.95)) if null else 0.0,
        "tau": float(args.tau),
        "steps": int(args.steps),
        "lr": float(args.lr),
        "seed": int(args.seed),
        "boundary": ("只读固定特征上的线性/余弦分类器；不训练编码器，"
                     "不证明语义接地、instance 对齐、decoder 使用或训练收益。"),
    }
    Path(args.output).parent.mkdir(parents=True, exist_ok=True)
    Path(args.output).write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n",
                                 encoding="utf-8")
    print(json.dumps({k: result[k] for k in (
        "n_fit", "n_eval", "text_anchor_top1", "text_fit_image_top1",
        "image_fit_image_top1", "image_fit_text_top1", "chance_top1",
        "prior_top1", "image_perm_null_mean", "image_perm_null_p95")},
        ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
