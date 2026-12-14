#!/usr/bin/env python
"""C342: 138-word token readout scaling probe.

C326 的 138 词/8,498 条本地上下文数据（K 按组 5–16），按 ``row % 5`` 切 val
（与 C326 G1 一致）；冻结 p0h 图像 token，只拟合 ``TokenClozeHead`` 的投影 P，
评测 own / zero / shuffled 的候选 top1（micro 与按 target 的 macro）。

只读默认：不训练模型、不改默认配置、不写 ckpt。
"""
from __future__ import annotations

import argparse
import json
import random
import sys
from collections import Counter
from pathlib import Path

import torch
import torch.nn.functional as F

_HERE = Path(__file__).resolve()
ROOT = None
for _p in [_HERE.parent, *_HERE.parents]:
    if (_p / "model" / "__init__.py").exists():
        ROOT = _p
        break
if ROOT is None:
    raise SystemExit("找不到 repo 根")
sys.path.insert(0, str(ROOT))

from data_prepare.hf_datasets import image_transform  # noqa: E402
from dev.common.ckpt import build_model, load_blob  # noqa: E402
from dev.probe_cloze_teacher_solvability import iter_parquet_images  # noqa: E402
from model.token_cloze import TokenClozeHead, token_cloze_loss  # noqa: E402


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--ckpt", required=True)
    p.add_argument("--samples-jsonl", required=True)
    p.add_argument("--parquet", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--device", default="cuda")
    p.add_argument("--epochs", type=int, default=40)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--weight-decay", type=float, default=1e-4)
    p.add_argument("--batch-size", type=int, default=32)
    p.add_argument("--eval-batch", type=int, default=128)
    p.add_argument("--image-batch", type=int, default=16)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--refit-steps", type=int, default=0,
                   help=">0 时在 P 拟合后训练图像路径，并每 refit_every 步重拟合 P")
    p.add_argument("--image-lr", type=float, default=2e-5)
    p.add_argument("--refit-every", type=int, default=25)
    p.add_argument("--grad-accum", type=int, default=4)
    return p.parse_args(argv)


def load_samples(path: str):
    rows = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            r = json.loads(line)
            r["gold_index"] = r["candidate_ids"].index(r["target_id"])
            rows.append(r)
    if not rows:
        raise SystemExit("没有可用样本")
    return rows


def split_rows(rows):
    tr = [r for r in rows if r["row"] % 5 != 0]
    va = [r for r in rows if r["row"] % 5 == 0]
    return tr, va


def preload_images(parquet: str, rows: set[int]) -> dict[int, object]:
    out = {}
    for row, img in iter_parquet_images(parquet, set(rows)):
        out[row] = img
        if len(out) == len(rows):
            break
    missing = rows - set(out)
    if missing:
        print(f"WARN missing images {len(missing)}", flush=True)
    return out


def cache_tokens(model, samples, images, image_size, device, model_dtype, batch_size):
    """按 row 缓存 image_online 的 (src, valid)。"""
    by_row: dict[int, tuple[torch.Tensor, torch.Tensor]] = {}
    uniq = sorted({s["row"] for s in samples})
    with torch.no_grad():
        for start in range(0, len(uniq), batch_size):
            rows = uniq[start:start + batch_size]
            imgs = torch.stack([image_transform(images[r], image_size, train=False)
                                for r in rows]).to(device=device, dtype=model_dtype)
            src, valid = model.image_online(imgs)
            for j, r in enumerate(rows):
                by_row[r] = (src[j].float().cpu(), valid[j].cpu())
    srcs = torch.stack([by_row[s["row"]][0] for s in samples])
    valids = torch.stack([by_row[s["row"]][1] for s in samples])
    return srcs, valids


def stack_candidates(samples, head_weight, k_max, device):
    n, k = len(samples), k_max
    dim = head_weight.shape[1]
    rows = torch.zeros(n, k, dim, device=device)
    mask = torch.zeros(n, k, dtype=torch.bool, device=device)
    gold = torch.zeros(n, dtype=torch.long, device=device)
    for i, s in enumerate(samples):
        ids = s["candidate_ids"]
        kk = len(ids)
        rows[i, :kk] = head_weight[torch.tensor(ids, dtype=torch.long, device=device)]
        mask[i, :kk] = True
        gold[i] = s["gold_index"]
    return rows, mask, gold


def eval_top1(head, src, valid, cand_rows, cand_mask, gold, mode: str):
    if mode == "zero":
        src = torch.zeros_like(src)
        valid = torch.zeros_like(valid, dtype=torch.bool)
    elif mode == "shuffled":
        src = torch.roll(src, 1, dims=0)
    logits = head(src, valid, cand_rows)
    logits = logits.masked_fill(~cand_mask, float("-inf"))
    pred = logits.argmax(dim=-1)
    return (pred == gold).float(), pred


def micro_macro(eq, samples):
    eq = eq.tolist()
    by_t = {}
    for v, s in zip(eq, samples):
        by_t.setdefault(s["target_id"], []).append(v)
    micro = sum(eq) / max(len(eq), 1)
    macro = sum(sum(v) / len(v) for v in by_t.values()) / max(len(by_t), 1)
    return micro, macro, len(by_t)


def fit_head(head, s_tr, v_tr, r_tr, m_tr, g_tr, s_va, v_va, r_va, m_va, g_va,
             va_samples, args):
    """在当前（冻结或已更新的）token 缓存上拟合 P，val micro 选 epoch。"""
    opt = torch.optim.AdamW(head.parameters(), lr=args.lr,
                            weight_decay=args.weight_decay)
    best = {"val_micro": -1.0, "epoch": -1, "state": None}
    curve = []
    for epoch in range(1, args.epochs + 1):
        head.train()
        order = list(range(len(s_tr)))
        random.shuffle(order)
        tot = 0.0
        for start in range(0, len(order), args.batch_size):
            sel = order[start:start + args.batch_size]
            loss = token_cloze_loss(head, s_tr[sel], v_tr[sel], r_tr[sel],
                                    g_tr[sel], cand_mask=m_tr[sel])
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            tot += float(loss.detach()) * len(sel)
        head.eval()
        eq, _ = eval_top1(head, s_va, v_va, r_va, m_va, g_va, "own")
        micro, macro, n_cls = micro_macro(eq, va_samples)
        curve.append({"epoch": epoch, "train_loss": tot / len(order),
                      "val_micro": micro, "val_macro": macro})
        if micro > best["val_micro"]:
            best = {"val_micro": micro, "epoch": epoch,
                    "state": {k: v.detach().cpu().clone()
                              for k, v in head.state_dict().items()}}
        print(f"epoch {epoch:3d} loss {tot/len(order):.4f} "
              f"val_micro {micro:.4f} val_macro {macro:.4f}", flush=True)
    head.load_state_dict(best["state"])
    return best, curve


def train_refit(model, head, head_weight, samples, images, cfg, device,
                model_dtype, r_tr, m_tr, g_tr, va, r_va, m_va, g_va,
                tr_idx, va_idx, args):
    """C338 协议：图像路径 100 步 B=1/g=4，每 refit_every 步用 fresh P 重拟合。"""
    img_params = [p for p in model.image_online.parameters() if p.requires_grad]
    if not img_params:
        raise SystemExit("image_online 没有可训练参数")
    for p in model.parameters():
        p.requires_grad_(False)
    for p in img_params:
        p.requires_grad_(True)

    def make_opt(h):
        return torch.optim.AdamW([
            {"params": img_params, "lr": args.image_lr},
            {"params": list(h.parameters()), "lr": args.lr},
        ], weight_decay=args.weight_decay)

    opt = make_opt(head)
    curve = []
    for step in range(1, args.refit_steps + 1):
        model.train()
        opt.zero_grad(set_to_none=True)
        for _ in range(args.grad_accum):
            j = random.randrange(len(tr_idx))
            s = samples[tr_idx[j]]
            img = image_transform(images[s["row"]], cfg.image_size, train=True)
            img = img.unsqueeze(0).to(device=device, dtype=model_dtype)
            src, valid = model.image_online(img)
            loss = token_cloze_loss(head, src, valid, r_tr[j:j + 1],
                                    g_tr[j:j + 1], cand_mask=m_tr[j:j + 1])
            (loss / args.grad_accum).backward()
        opt.step()
        if step % args.refit_every == 0 or step == args.refit_steps:
            model.eval()
            srcs, valids = cache_tokens(model, samples, images, cfg.image_size,
                                        device, model_dtype, args.image_batch)
            s_tr2, v_tr2 = srcs[tr_idx].to(device), valids[tr_idx].to(device)
            s_va2, v_va2 = srcs[va_idx].to(device), valids[va_idx].to(device)
            fresh = TokenClozeHead(head_weight.shape[1]).to(device)
            best, _ = fit_head(fresh, s_tr2, v_tr2, r_tr, m_tr, g_tr,
                               s_va2, v_va2, r_va, m_va, g_va, va, args)
            head = fresh
            opt = make_opt(head)
            eq, _ = eval_top1(head, s_va2, v_va2, r_va, m_va, g_va, "own")
            micro, macro, _ = micro_macro(eq, va)
            curve.append({"step": step, "refit_epoch": best["epoch"],
                          "refit_val_micro": best["val_micro"],
                          "own_micro": micro, "own_macro": macro})
            print(json.dumps({"refit_step": step, **curve[-1]}), flush=True)
    model.eval()
    srcs, valids = cache_tokens(model, samples, images, cfg.image_size,
                                device, model_dtype, args.image_batch)
    s_va2, v_va2 = srcs[va_idx].to(device), valids[va_idx].to(device)
    modes = {}
    for mode in ("own", "zero", "shuffled"):
        eq, _ = eval_top1(head, s_va2, v_va2, r_va, m_va, g_va, mode)
        micro, macro, n_cls = micro_macro(eq, va)
        modes[mode] = {"micro": micro, "macro": macro, "n_classes": n_cls}
    return {"curve": curve, "modes": modes}


def main(argv=None):
    args = parse_args(argv)
    torch.manual_seed(args.seed)
    random.seed(args.seed)
    device = torch.device(args.device)
    samples = load_samples(args.samples_jsonl)
    tr, va = split_rows(samples)
    rows = {s["row"] for s in samples}
    images = preload_images(args.parquet, rows)
    blob = load_blob(args.ckpt)
    cfg, tok, model = build_model(blob, device)
    model.eval()
    model_dtype = next(model.parameters()).dtype
    head_weight = model.text_decoder.head.weight.detach().float()
    srcs, valids = cache_tokens(model, samples, images, cfg.image_size, device,
                                model_dtype, args.image_batch)
    k_max = max(len(s["candidate_ids"]) for s in samples)
    tr_idx = [i for i, s in enumerate(samples) if s["row"] % 5 != 0]
    va_idx = [i for i, s in enumerate(samples) if s["row"] % 5 == 0]
    dim = head_weight.shape[1]
    head = TokenClozeHead(dim).to(device)
    s_tr, v_tr = srcs[tr_idx].to(device), valids[tr_idx].to(device)
    r_tr, m_tr, g_tr = stack_candidates(tr, head_weight, k_max, device)
    s_va, v_va = srcs[va_idx].to(device), valids[va_idx].to(device)
    r_va, m_va, g_va = stack_candidates(va, head_weight, k_max, device)
    best, curve = fit_head(head, s_tr, v_tr, r_tr, m_tr, g_tr,
                           s_va, v_va, r_va, m_va, g_va, va, args)
    head.eval()
    out = {"ckpt": args.ckpt, "n": len(samples), "n_train": len(tr), "n_val": len(va),
           "words": len({s["target_id"] for s in samples}), "k_max": k_max,
           "best_epoch": best["epoch"], "best_val_micro": best["val_micro"],
           "curve": curve, "modes": {}}
    for mode in ("own", "zero", "shuffled"):
        eq, pred = eval_top1(head, s_va, v_va, r_va, m_va, g_va, mode)
        micro, macro, n_cls = micro_macro(eq, va)
        out["modes"][mode] = {"micro": micro, "macro": macro, "n_classes": n_cls}
    # 候选先验：按 train 词频取候选集中最常见的词
    freq = Counter()
    for s in tr:
        freq[s["target_id"]] += 1
    prior_eq = []
    for s in va:
        cand = max(s["candidate_ids"], key=lambda c: (freq.get(c, 0), -c))
        prior_eq.append(float(cand == s["target_id"]))
    out["prior"] = {"micro": sum(prior_eq) / max(len(prior_eq), 1)}
    out["chance_mean_inv_k"] = sum(1.0 / len(s["candidate_ids"]) for s in va) / max(len(va), 1)
    if args.refit_steps > 0:
        out["refit"] = train_refit(model, head, head_weight, samples, images, cfg,
                                   device, model_dtype, r_tr, m_tr, g_tr, va,
                                   r_va, m_va, g_va, tr_idx, va_idx, args)
    out["args"] = vars(args)
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(out, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps({k: out[k] for k in ("n", "n_train", "n_val", "words", "k_max",
                                          "best_epoch", "best_val_micro", "modes",
                                          "prior", "chance_mean_inv_k")},
                     indent=2, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
