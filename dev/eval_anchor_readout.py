#!/usr/bin/env python3
"""冻结锚读出：逐 split 的 top1、预测类分布、max share 与 PR/d（只读）。

输入一份导出特征（`image_final_mean` 等）、冻结锚 `{weight,ids,tau}`、caption
列表与词表；可选 `--bias-json` 做 `u-b` 类均值偏置校准（§2.2.82/§2.2.89）。
不训练、不写模型状态；用于 C315/C319/C331 一类"锚 + 读出"实验的统一评估。
"""
from __future__ import annotations

import argparse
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
    p.add_argument("--anchor", required=True)
    p.add_argument("--captions-json", required=True)
    p.add_argument("--lexicon", required=True)
    p.add_argument("--output", required=True)
    p.add_argument("--bias-json", default=None)
    p.add_argument("--caption-index", type=int, default=0)
    p.add_argument("--tokenizer", default="siglip_text",
                   choices=["llada", "siglip_text"])
    p.add_argument("--tokenizer-model", default=None)
    p.add_argument("--text-len", type=int, default=64)
    p.add_argument("--train-rows", type=int, default=307)
    p.add_argument("--val-rows", type=int, default=102)
    p.add_argument("--split-seed", type=int, default=123)
    p.add_argument("--tau", type=float, default=0.07)
    p.add_argument("--device", default="cpu")
    return p.parse_args(argv)


def _tokenize(kind, model, captions, text_len):
    from dev.mine_discriminative_cloze import load_tokenizer
    tok = load_tokenizer(kind, model)
    pad = int(tok.pad_id)
    out = []
    for cap in captions:
        ids = tok.encode(str(cap), text_len)[:text_len]
        out.append(ids + [pad] * (text_len - len(ids)))
    return torch.tensor(out, dtype=torch.long), pad


def pr_over_d(x: torch.Tensor) -> float:
    x = x.float()
    x = x - x.mean(dim=0, keepdim=True)
    lam = torch.linalg.svdvals(x).pow(2)
    if float(lam.sum()) <= 0:
        return 0.0
    return float((lam.sum().pow(2) / lam.pow(2).sum()).item() / x.shape[1])


def main(argv=None):
    args = parse_args(argv)
    device = torch.device(args.device)
    blob = torch.load(args.anchor, map_location="cpu", weights_only=False)
    weight = blob["weight"].float() if isinstance(blob, dict) else blob.float()
    tau = float(blob.get("tau", args.tau)) if isinstance(blob, dict) else float(args.tau)
    ids = [int(x) for x in blob.get("ids", ())]
    lex = [int(x) for x in json.loads(Path(args.lexicon).read_text())["ids"]]
    if ids and ids != lex:
        raise SystemExit("anchor ids 与 lexicon ids 不一致")
    bias = None
    if args.bias_json:
        bblob = json.loads(Path(args.bias_json).read_text())
        bias = torch.tensor(bblob.get("bias", bblob), dtype=torch.float32, device=device)
        if bias.numel() != weight.size(0):
            raise SystemExit("bias 长度与锚类数不一致")
    caps_blob = json.loads(Path(args.captions_json).read_text())
    rows = caps_blob["rows"] if isinstance(caps_blob, dict) else caps_blob
    captions = [r["captions"][int(args.caption_index)] for r in rows]
    text_ids, pad = _tokenize(args.tokenizer, args.tokenizer_model, captions,
                              args.text_len)
    text_ids = text_ids.to(device)
    valid = text_ids != pad
    lex_t = torch.tensor(lex, dtype=torch.long, device=device)
    present, gold, active = concept_labels(text_ids, valid, lex_t)
    feats = torch.load(args.features_pt, map_location="cpu", weights_only=False)
    z = feats["image_final_mean"].to(device=device, dtype=torch.float32)
    n = z.size(0)
    g = torch.Generator().manual_seed(int(args.split_seed))
    perm = torch.randperm(n, generator=g)
    n_train = min(int(args.train_rows), n - 2)
    n_val = min(int(args.val_rows), n - n_train - 1)
    splits = {
        "train": perm[:n_train],
        "val": perm[n_train:n_train + n_val],
        "test": perm[n_train + n_val:],
    }
    logits = (F.normalize(z, dim=-1) @ F.normalize(weight.to(device), dim=-1).t()) / tau
    if bias is not None:
        logits = logits - bias.view(1, -1)
    out = {
        "schema": "anchor-readout/v1",
        "features_pt": str(args.features_pt),
        "anchor": str(args.anchor),
        "bias_json": str(args.bias_json) if args.bias_json else None,
        "tau": tau,
        "pr_over_d": pr_over_d(z),
        "active_rows": int(active.sum()),
        "splits": {},
    }
    for name, idx in splits.items():
        gold_onehot = F.one_hot(gold[idx], num_classes=lex_t.numel()).bool()
        masked = logits[idx].masked_fill(present[idx] & ~gold_onehot, -1e4)
        pred = masked.argmax(dim=1)
        act = active[idx]
        n_act = int(act.sum())
        acc = float((pred[act] == gold[idx][act]).float().mean()) if n_act else 0.0
        # per-sample 有效候选数 → chance
        n_present = present[idx].sum(dim=1).float()
        eff = (lex_t.numel() - (n_present - 1)).clamp_min(2.0)
        chance = float((1.0 / eff)[act].mean()) if n_act else 0.0
        pc = torch.bincount(pred[act], minlength=lex_t.numel()).float()
        share = pc / max(1.0, float(n_act))
        top = torch.topk(share, k=5)
        rec = {}
        for c in torch.topk(torch.bincount(gold[idx][act], minlength=lex_t.numel()).float(), k=5).indices.tolist():
            sel = act & (gold[idx] == c)
            if int(sel.sum()) > 0:
                rec[str(c)] = {
                    "gold": int(sel.sum()),
                    "correct": int((pred[sel] == c).sum()),
                }
        mean_logit = (masked[act] - masked[act].max(dim=1, keepdim=True).values).mean(0) if n_act else masked[act].mean(0)
        top_bias = torch.topk(mean_logit, k=5)
        out["splits"][name] = {
            "n": int(idx.numel()),
            "active": n_act,
            "top1": acc,
            "chance": chance,
            "max_share": float(share.max()),
            "pred_top5": [[int(c), float(share[c])] for c in top.indices],
            "per_class_recall": rec,
            "mean_logit_top5": [[int(c), float(mean_logit[c])] for c in top_bias.indices],
        }
    Path(args.output).parent.mkdir(parents=True, exist_ok=True)
    Path(args.output).write_text(json.dumps(out, ensure_ascii=False, indent=2) + "\n")
    print(json.dumps(out["splits"], ensure_ascii=False, indent=1)[:1200])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
