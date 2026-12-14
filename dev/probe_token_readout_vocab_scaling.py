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
    p.add_argument("--refit-check-every", type=int, default=0,
                   help=">0 时按此间隔计算特征漂移；0=沿用 refit_every（仅漂移模式用）")
    p.add_argument("--refit-drift", type=float, default=0.0,
                   help=">0 时改为漂移触发重拟合：drift = max(相对均值变化, 相对协方差变化)，"
                        "≥ 阈值才重拟合；0=固定间隔（旧行为，逐位不变）")
    p.add_argument("--drift-rows", type=int, default=512,
                   help="漂移统计用的训练子集行数（只影响 drift 计算，不影响重拟合数据）")
    p.add_argument("--refit-max", type=int, default=8,
                   help="漂移模式下的最大重拟合次数")
    p.add_argument("--refit-flip", type=float, default=0.0,
                   help=">0 时用 **val 预测翻转率** 触发重拟合（推荐 0.2）；与 --refit-drift 同时给出时优先 flip")
    p.add_argument("--sem-weight", type=float, default=0.0,
                   help=">0 时在图像路径上加入 C359 式语义项（冻结锚余弦 CE，中心化用 EMA 均值）")
    p.add_argument("--sem-tau", type=float, default=0.07)
    p.add_argument("--anchor", default=None, help="语义项用的冻结锚 {weight,ids,tau}")
    p.add_argument("--lexicon", default=None, help="语义项用的词表（words 与锚行一一对应）")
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


def _token_stats(srcs: torch.Tensor, valids: torch.Tensor, rows) -> tuple[torch.Tensor, torch.Tensor]:
    r"""有效 token 行的均值与协方差（fp32），用于"特征是否真的移动"的漂移度量。"""
    d = srcs.size(-1)
    x = srcs[rows].float().reshape(-1, d)
    m = valids[rows].float().reshape(-1, 1)
    n = m.sum().clamp_min(1.0)
    mu = (x * m).sum(0) / n
    xc = (x - mu) * m
    cov = xc.t() @ xc / n
    return mu, cov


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

    sem_W = None
    sem_mu = None
    sem_row = None
    if float(getattr(args, "sem_weight", 0.0)) > 0.0:
        if not (args.anchor and args.lexicon):
            raise SystemExit("--sem-weight>0 需要 --anchor 与 --lexicon")
        lex = json.loads(open(args.lexicon).read())
        W = torch.load(args.anchor, map_location="cpu", weights_only=False)["weight"].float()
        if W.size(0) != len(lex["words"]):
            raise SystemExit("锚行数与词表 words 数不一致")
        sem_W = W.to(device=device, dtype=torch.float32)
        sem_row = {w: i for i, w in enumerate(lex["words"])}
        sem_mu = torch.zeros(W.size(1), device=device, dtype=torch.float32)

    def make_opt(h):
        return torch.optim.AdamW([
            {"params": img_params, "lr": args.image_lr},
            {"params": list(h.parameters()), "lr": args.lr},
        ], weight_decay=args.weight_decay)

    opt = make_opt(head)
    curve = []
    check_every = int(args.refit_check_every or args.refit_every)
    drift_mode = float(args.refit_drift) > 0.0
    flip_mode = float(args.refit_flip) > 0.0
    mu_last = cov_last = None
    preds_last = None
    refits = 0
    sem_acc = 0.0
    sem_n = 0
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
            if sem_W is not None and s.get("target_str") in sem_row:
                from model.shared_concept import masked_mean
                pooled = masked_mean(src, valid).float().mean(0)  # [d]
                u = (pooled - sem_mu).clamp(-1e6, 1e6)
                u = u / u.norm().clamp_min(1e-6)
                w = sem_W / sem_W.norm(dim=-1, keepdim=True).clamp_min(1e-6)
                logits = (w @ u) / float(args.sem_tau)          # [K]
                gold = torch.tensor([sem_row[s["target_str"]]], device=device)
                sem_loss = torch.nn.functional.cross_entropy(logits.unsqueeze(0), gold)
                with torch.no_grad():
                    sem_mu.mul_(0.9).add_(0.1 * pooled.detach())
                loss = loss + float(args.sem_weight) * sem_loss
                sem_acc += float(sem_loss.detach()) * len(gold)
                sem_n += len(gold)
            (loss / args.grad_accum).backward()
        opt.step()
        if step % check_every == 0 or step == args.refit_steps:
            model.eval()
            srcs, valids = cache_tokens(model, samples, images, cfg.image_size,
                                        device, model_dtype, args.image_batch)
            drift = 0.0
            flip = None
            do_refit = True
            mu = cov = None
            s_va2 = srcs[va_idx].to(device)
            v_va2 = valids[va_idx].to(device)
            if flip_mode:
                _, pred_now = eval_top1(head, s_va2, v_va2, r_va, m_va, g_va, "own")
                if preds_last is not None:
                    flip = float((pred_now != preds_last).float().mean())
                do_refit = (flip is None or flip >= float(args.refit_flip)) \
                    and refits < int(args.refit_max)
            elif drift_mode:
                mu, cov = _token_stats(srcs, valids, tr_idx[: int(args.drift_rows)])
                if mu_last is not None:
                    mu_rel = float((mu - mu_last).norm() / mu_last.norm().clamp_min(1e-8))
                    cov_rel = float((cov - cov_last).norm() / cov_last.norm().clamp_min(1e-8))
                    drift = max(mu_rel, cov_rel)
                do_refit = (mu_last is None or drift >= float(args.refit_drift)) \
                    and refits < int(args.refit_max)
            sem_mean = sem_acc / max(sem_n, 1)
            if not do_refit:
                curve.append({"step": step, "drift": drift, "flip": flip,
                              "sem_loss": sem_mean, "refit": False})
                print(json.dumps({"check_step": step, "drift": round(drift, 5),
                                  "flip": None if flip is None else round(flip, 4),
                                  "sem_loss": round(sem_mean, 4),
                                  "refit": False}), flush=True)
                continue
            s_tr2, v_tr2 = srcs[tr_idx].to(device), valids[tr_idx].to(device)
            fresh = TokenClozeHead(head_weight.shape[1]).to(device)
            best, _ = fit_head(fresh, s_tr2, v_tr2, r_tr, m_tr, g_tr,
                               s_va2, v_va2, r_va, m_va, g_va, va, args)
            head = fresh
            opt = make_opt(head)
            eq, pred_now = eval_top1(head, s_va2, v_va2, r_va, m_va, g_va, "own")
            micro, macro, _ = micro_macro(eq, va)
            if drift_mode:
                mu_last, cov_last = mu, cov
            if flip_mode:
                preds_last = pred_now
            refits += 1
            curve.append({"step": step, "refit_epoch": best["epoch"],
                          "refit_val_micro": best["val_micro"],
                          "own_micro": micro, "own_macro": macro,
                          "drift": drift, "flip": flip,
                          "sem_loss": sem_mean, "refit": True})
            print(json.dumps({"refit_step": step, "drift": round(drift, 5),
                              "flip": None if flip is None else round(flip, 4),
                              **{k: v for k, v in curve[-1].items()
                                 if k not in ("step", "drift", "flip", "refit")}}), flush=True)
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
