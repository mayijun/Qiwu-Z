#!/usr/bin/env python3
"""冻结图像 token + 文本锚行的词级读出闸门（只读，GPU/CPU 均可）。

同一个 held-out 协议（`dev/eval_anchor_gate.py` 的 pooled 版）在 **token 级**重做：

- 候选行 = 冻结锚 `{weight, ids, tau}` 的 166 行（文本侧定义，图像侧不参与）；
- 读出 `u_k = logsumexp_j cos(P s_j, w_k)/tau`，只训练共享投影 P（256x256，
  恒等初始化），图像/文本编码器全部冻结；
- 标签与划分同 pooled 闸门：`concept_labels`、active 行按 seed 置换、前
  `--holdout` 行 held-out；P 只在 train 行上拟合，epoch 由 train 内部 val 选；
- 报告 own / shuffled / zero 三路的 micro、macro、maxshare、x_chance 与
  token PR/d，用于判断“词身份是否在 token 空间、而 pooled 接口把它丢掉”。

它不改模型、不写 checkpoint；P 是读出接口，不是编码器对齐的证明。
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

from dev.common.ckpt import build_model  # noqa: E402
from dev.common.eval_set import fixed_eval_iter  # noqa: E402
from model.shared_concept import concept_labels  # noqa: E402
from model.token_cloze import TokenClozeHead, token_cloze_loss  # noqa: E402


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--ckpt", required=True)
    p.add_argument("--eval-pt", required=True, help="固定 eval 集（含图像与文本 ids）")
    p.add_argument("--lexicon", help="词表；普通读出模式必需，geometry-only 可省略")
    p.add_argument("--anchor", help="冻结锚 {weight,ids,tau}；普通读出模式必需")
    p.add_argument("--output", required=True)
    p.add_argument("--holdout", type=int, default=432)
    p.add_argument("--seed", type=int, default=123)
    p.add_argument("--epochs", type=int, default=60)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--weight-decay", type=float, default=1e-4)
    p.add_argument("--batch-size", type=int, default=32)
    p.add_argument("--val-frac", type=float, default=0.2)
    p.add_argument("--prd-rows", type=int, default=256,
                   help="计算 token PR/d 时抽取的 active 行数（SVD 成本控制）")
    p.add_argument("--limit-rows", type=int, default=0, help=">0 时只取前 N 行（冒烟）")
    p.add_argument("--geometry-only", action="store_true",
                   help="只导出并计算固定 eval 的有效图像 token 几何，不训练词读出头；"
                        "用于 ckpt 清理前补齐 token PR/rms")
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    return p.parse_args(argv)


def _sha(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def macro_micro(pred: torch.Tensor, gold: torch.Tensor, cols: torch.Tensor) -> dict:
    micro = float((pred == gold).float().mean())
    per = [float((pred[gold == c] == c).float().mean())
           for c in cols.tolist() if int((gold == c).sum()) > 0]
    return {"micro": micro, "macro": float(sum(per) / max(len(per), 1)),
            "classes": len(per)}


def pr_over_d(x: torch.Tensor) -> float:
    xc = x.float() - x.float().mean(0, keepdim=True)
    lam = torch.linalg.svdvals(xc).pow(2)
    if float(lam.sum()) <= 0:
        return 0.0
    return float(lam.sum().pow(2) / lam.pow(2).sum() / x.size(1))


def pr_over_d_via_gram(x: torch.Tensor) -> float:
    """All-row PR without an n x d SVD truncation; eigenvalues of Xc^T Xc."""
    xc = x.float() - x.float().mean(0, keepdim=True)
    gram = xc.T @ xc
    lam = torch.linalg.eigvalsh(gram.double()).clamp_min(0)
    if float(lam.sum()) <= 0:
        return 0.0
    return float(lam.sum().pow(2) / lam.pow(2).sum() / x.size(1))


@torch.no_grad()
def cache_tokens(model, eval_pt: str, device, limit: int = 0):
    srcs, valids, ids_all = [], [], []
    for i, (img, ids) in enumerate(fixed_eval_iter(eval_pt, device="cpu")):
        if limit and i >= limit:
            break
        z, v = model.image_online(img.unsqueeze(0).to(device))
        srcs.append(z[0].to("cpu", dtype=torch.float32))
        valids.append(v[0].to("cpu"))
        ids_all.append(ids.unsqueeze(0))
    return torch.stack(srcs), torch.stack(valids), torch.cat(ids_all, 0)


@torch.no_grad()
def predict(head, src, valid, rows, tau, mode: str, gen: torch.Generator):
    cand = rows.unsqueeze(0).expand(src.size(0), -1, -1)
    logits = head(src * 0, valid, cand, tau=tau) if mode == "zero" \
        else head(src, valid, cand, tau=tau)
    if mode == "shuffled":
        logits = logits[torch.randperm(logits.size(0), generator=gen)]
    return logits


def main(argv=None) -> int:
    args = parse_args(argv)
    device = torch.device(args.device)
    blob = torch.load(args.ckpt, map_location="cpu", weights_only=False)
    cfg, tok, model = build_model(blob, device)
    model.eval()

    if not args.geometry_only and not (args.lexicon and args.anchor):
        raise SystemExit("普通读出模式需要 --lexicon 与 --anchor；仅 --geometry-only 可省略")
    lex_ids = []
    rows_all = None
    tau = 0.07
    if args.lexicon:
        lexicon = json.loads(Path(args.lexicon).read_text())
        lex_ids = [int(v) for v in lexicon["ids"]]
    if args.anchor:
        ab = torch.load(args.anchor, map_location="cpu", weights_only=False)
        rows_all = ab["weight"].float().to(device)
        tau = float(ab.get("tau", 0.07))
        if lex_ids and [int(v) for v in ab.get("ids", ())] and \
                [int(v) for v in ab["ids"]] != lex_ids:
            raise SystemExit("锚 ids 与词表不一致")

    src, valid, ids = cache_tokens(model, args.eval_pt, device, int(args.limit_rows))
    n = min(src.size(0), ids.size(0))
    src, valid, ids = src[:n], valid[:n], ids[:n]
    if args.geometry_only:
        # 与训练诊断同口径：把有效 token 行拼起来，先减整个 token 云的均值。
        # 同时报告按行去均值，避免把跨图像均值差异误读成 token 秩。
        valid_flat = valid.bool()
        token_flat = src[valid_flat].float()
        row_centered = torch.cat([
            x[v] - x[v].mean(dim=0, keepdim=True)
            for x, v in zip(src.float(), valid_flat) if bool(v.any())
        ], dim=0)
        out = {
            "schema": "jepa_token_geometry/v1",
            "mode": "geometry_only",
            "ckpt": str(args.ckpt), "ckpt_sha256": _sha(args.ckpt),
            "eval_pt": str(args.eval_pt), "rows": int(n),
            "valid_tokens": int(token_flat.size(0)),
            "token_pr_over_d": pr_over_d_via_gram(token_flat),
            "row_centered_token_pr_over_d": pr_over_d_via_gram(row_centered),
            "token_rms": float(token_flat.pow(2).mean().sqrt()),
            "row_centered_rms": float(row_centered.pow(2).mean().sqrt()),
            "boundary": "fixed-eval valid-token pooled over rows; PR is a "
                        "finite-sample spectral diagnostic, not semantic alignment",
        }
        Path(args.output).parent.mkdir(parents=True, exist_ok=True)
        Path(args.output).write_text(
            json.dumps(out, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
        print(json.dumps(out, indent=1))
        return 0
    pad = int(getattr(tok, "pad_id", 0))
    _, gold, active = concept_labels(ids.to(device), ids.to(device) != pad,
                                     torch.tensor(lex_ids, device=device))
    gold = gold.cpu()
    active = active.cpu()

    act = torch.where(active)[0]
    perm = act[torch.randperm(len(act), generator=torch.Generator().manual_seed(args.seed))]
    hold, pool = perm[:int(args.holdout)], perm[int(args.holdout):]
    g = torch.Generator().manual_seed(int(args.seed))
    pool_p = pool[torch.randperm(len(pool), generator=g)]
    n_val = max(1, int(round(len(pool_p) * float(args.val_frac))))
    fit_idx, val_idx = pool_p[n_val:], pool_p[:n_val]
    cols = torch.unique(gold[pool])
    chance = 1.0 / float(len(cols))

    head = TokenClozeHead(src.size(-1)).to(device)
    opt = torch.optim.AdamW(head.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    fit_src = src[fit_idx].to(device)
    fit_val = valid[fit_idx].to(device)
    fit_gold = gold[fit_idx].to(device)
    val_src = src[val_idx].to(device)
    val_val = valid[val_idx].to(device)
    val_gold = gold[val_idx].to(device)

    def evaluate(idx_src, idx_val, mode="own", seed=0):
        logits = predict(head, idx_src, idx_val, rows_all, tau, mode,
                         torch.Generator().manual_seed(seed))
        mask = torch.full((rows_all.size(0),), -1e4, device=logits.device)
        mask[cols.to(device)] = 0.0
        return (logits + mask).argmax(1).cpu()

    curve, best = [], None
    for epoch in range(1, int(args.epochs) + 1):
        head.train()
        order = torch.randperm(fit_src.size(0), generator=torch.Generator().manual_seed(1000 + epoch))
        tot, nb = 0.0, 0
        for s in range(0, fit_src.size(0), args.batch_size):
            sel = order[s:s + args.batch_size]
            loss = token_cloze_loss(head, fit_src[sel], fit_val[sel],
                                    rows_all.unsqueeze(0).expand(sel.numel(), -1, -1),
                                    fit_gold[sel], tau=tau)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            tot += float(loss.detach())
            nb += 1
        head.eval()
        with torch.no_grad():
            pred = evaluate(val_src, val_val)
            vm = macro_micro(pred, val_gold.cpu(), cols)
        curve.append({"epoch": epoch, "train_loss": tot / max(nb, 1),
                      "val_micro": vm["micro"], "val_macro": vm["macro"]})
        if best is None or vm["macro"] > best["val_macro"]:
            best = {"epoch": epoch, "val_macro": vm["macro"], "state": head.state_dict()}

    head.load_state_dict(best["state"])
    head.eval()
    hold_src = src[hold].to(device)
    hold_val = valid[hold].to(device)
    hold_gold = gold[hold]
    modes = {}
    with torch.no_grad():
        for mode in ("own", "shuffled", "zero"):
            pred = evaluate(hold_src, hold_val, mode=mode, seed=int(args.seed) + 1)
            res = macro_micro(pred, hold_gold, cols)
            res["x_chance"] = res["macro"] / chance
            res["max_share"] = float(torch.bincount(pred, minlength=rows_all.size(0))
                                     .float().max() / pred.numel())
            modes[mode] = res

    out = {
        "ckpt": str(args.ckpt), "ckpt_sha256": _sha(args.ckpt),
        "eval_pt": str(args.eval_pt), "anchor": str(args.anchor),
        "anchor_sha256": _sha(args.anchor), "tau": tau,
        "rows": int(n), "active_rows": int(len(act)),
        "holdout": int(len(hold)), "train_rows": int(len(pool)),
        "train_classes": int(len(cols)), "holdout_classes": int(torch.unique(gold[hold]).numel()),
        "chance_macro": chance, "seed": args.seed,
        "best_epoch": best["epoch"], "best_val_macro": best["val_macro"],
        "curve": curve, "modes": modes,
        "token_pr_over_d": pr_over_d(
            src[act[:int(args.prd_rows)]].reshape(-1, src.size(-1))),
        "statistic": "macro = mean per-class accuracy over held-out classes; "
                     "P fitted on train rows only; encoder frozen",
    }
    text = json.dumps(out, ensure_ascii=False, indent=1)
    Path(args.output).parent.mkdir(parents=True, exist_ok=True)
    Path(args.output).write_text(text + "\n")
    print(json.dumps({k: out[k] for k in ("rows", "active_rows", "holdout", "train_classes",
                                          "chance_macro", "best_epoch", "best_val_macro",
                                          "token_pr_over_d")}, indent=1))
    print(json.dumps(modes, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
