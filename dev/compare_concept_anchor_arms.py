#!/usr/bin/env python3
"""C313 G1：固定 p0h 文本锚 W 下比较 control/exp 两臂的图像概念 top-1。

- 用 `--anchor-features-pt`（p0h）的文本侧 train split 拟合 W；
- 两臂只提供图像 pooled 特征；同一 W、同一 captions、同一 split；
- 主统计：val+test 有效行上的 per-row 正确率差 exp−control，paired bootstrap CI。

不训练模型、不写 checkpoint；只读固定特征。
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from dev.eval_concept_anchor_features import (  # noqa: E402
    _fit_head, _load_lexicon, _tokenize,
)
from model.shared_concept import concept_labels  # noqa: E402


def _rows_pred(w, pool, present, gold, tau, bias=None, support=None):
    m = int(present.size(1))
    gold_onehot = torch.nn.functional.one_hot(gold, num_classes=m).bool()
    neg = present & ~gold_onehot
    logits = (torch.nn.functional.normalize(pool.float(), dim=-1)
              @ torch.nn.functional.normalize(w.float(), dim=-1).t()) / float(tau)
    if bias is not None:
        logits = logits - bias.view(1, -1)
    if support is not None:
        logits = logits.masked_fill(~support.view(1, -1), -1e4)
    logits = logits.masked_fill(neg, -1e4)
    return logits.argmax(dim=1)


def _rows_correct(w, pool, present, gold, active, tau, bias=None, support=None):
    pred = _rows_pred(w, pool, present, gold, tau, bias=bias, support=support)
    return (pred == gold) & active


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--anchor-features-pt", required=True)
    p.add_argument("--control-features-pt", required=True)
    p.add_argument("--exp-features-pt", required=True)
    p.add_argument("--captions-json", required=True)
    p.add_argument("--lexicon", required=True)
    p.add_argument("--output", required=True)
    p.add_argument("--caption-index", type=int, default=0)
    p.add_argument("--tokenizer", default="siglip_text",
                   choices=["llada", "siglip_text"])
    p.add_argument("--tokenizer-model", default=None)
    p.add_argument("--text-len", type=int, default=64)
    p.add_argument("--train-rows", type=int, default=307)
    p.add_argument("--val-rows", type=int, default=102)
    p.add_argument("--split-seed", type=int, default=123)
    p.add_argument("--steps", type=int, default=300)
    p.add_argument("--lr", type=float, default=0.05)
    p.add_argument("--tau", type=float, default=0.07)
    p.add_argument("--bootstrap", type=int, default=2000)
    p.add_argument("--prior-json", default=None,
                   help="可选：§2.2.81 训练流类先验；报告 prior-adjusted 次要读出")
    p.add_argument("--reference-bias", choices=["none", "image"], default="none",
                   help="§2.2.82 可选诊断：减去 p0h 图像 train split 的逐类平均 logit")
    p.add_argument("--reference-bias-json", default=None,
                   help="§2.2.82：直接加载训练用的 reference_bias.json（优先于 --reference-bias）")
    p.add_argument("--anchor-ckpt", default=None,
                   help="可选：加载冻结锚 W 的 .pt，而不是重新拟合（C319 校准比较用）")
    p.add_argument("--max-classes", type=int, default=0,
                   help="逐 gold 类明细最多输出多少个类；0=全部")
    p.add_argument("--seed", type=int, default=313)
    p.add_argument("--device", default="cpu")
    args = p.parse_args(argv)
    torch.manual_seed(args.seed)
    device = torch.device(args.device)

    caps_blob = json.loads(Path(args.captions_json).read_text(encoding="utf-8"))
    rows = caps_blob["rows"] if isinstance(caps_blob, dict) else caps_blob
    captions = [r["captions"][int(args.caption_index)] for r in rows]
    n = len(captions)
    ids, pad = _tokenize(args.tokenizer, args.tokenizer_model, captions, args.text_len)
    ids = ids.to(device)
    valid = ids != pad
    lex = torch.tensor(_load_lexicon(args.lexicon), dtype=torch.long, device=device)
    present, gold, active = concept_labels(ids, valid, lex)

    anchor = torch.load(args.anchor_features_pt, map_location="cpu", weights_only=False)
    ctrl = torch.load(args.control_features_pt, map_location="cpu", weights_only=False)
    exp = torch.load(args.exp_features_pt, map_location="cpu", weights_only=False)
    for name, blob in (("control", ctrl), ("exp", exp), ("anchor", anchor)):
        if blob["image_final_mean"].size(0) != n:
            raise SystemExit(f"{name} image 行数 != captions {n}")

    g = torch.Generator().manual_seed(int(args.split_seed))
    perm = torch.randperm(n, generator=g)
    n_train = min(int(args.train_rows), n - 2)
    n_val = min(int(args.val_rows), n - n_train - 1)
    train_idx = perm[:n_train]
    val_idx = perm[n_train:n_train + n_val]
    test_idx = perm[n_train + n_val:]
    eval_idx = torch.cat([val_idx, test_idx])

    anchor_text = anchor["text_final_mean"].to(device=device, dtype=torch.float32)
    if args.anchor_ckpt:
        _ablob = torch.load(args.anchor_ckpt, map_location="cpu", weights_only=False)
        w = _ablob["weight"].to(device=device, dtype=torch.float32)
        if tuple(int(x) for x in _ablob.get("ids", ())) != tuple(lex.tolist()):
            raise SystemExit("--anchor-ckpt ids 与 lexicon 不一致")
        if abs(float(_ablob.get("tau", args.tau)) - float(args.tau)) > 1e-8:
            raise SystemExit("--anchor-ckpt tau 与 --tau 不一致")
    else:
        w = _fit_head(anchor_text[train_idx], present[train_idx], gold[train_idx],
                      active[train_idx], args.steps, args.lr, args.tau)

    def correct(blob):
        pool = blob["image_final_mean"].to(device=device, dtype=torch.float32)
        return _rows_correct(w, pool, present, gold, active, args.tau)

    c_all, e_all = correct(ctrl), correct(exp)
    a_eval = active[eval_idx]
    c_eval = c_all[eval_idx][a_eval]
    e_eval = e_all[eval_idx][a_eval]
    diff = (e_eval.float() - c_eval.float())
    n_eval = int(diff.numel())
    bg = torch.Generator().manual_seed(int(args.seed) + 1)
    boots = []
    for _ in range(int(args.bootstrap)):
        idx = torch.randint(0, n_eval, (n_eval,), generator=bg)
        boots.append(float(diff[idx].mean()))
    boots = torch.tensor(boots)

    def acc(mask):
        m = mask[eval_idx]
        m = m & active[eval_idx]
        if int(m.sum()) == 0:
            return 0.0, 0
        local = m.nonzero(as_tuple=False).flatten()
        return (float(c_all[eval_idx][local].float().mean()),
                float(e_all[eval_idx][local].float().mean()),
                int(local.numel()))

    acc_val = acc(torch.zeros(n, dtype=torch.bool).index_fill_(0, val_idx, True))
    acc_test = acc(torch.zeros(n, dtype=torch.bool).index_fill_(0, test_idx, True))

    val_mask = torch.zeros(n, dtype=torch.bool).index_fill_(0, val_idx, True)
    test_mask = torch.zeros(n, dtype=torch.bool).index_fill_(0, test_idx, True)
    lex_blob = json.loads(Path(args.lexicon).read_text(encoding="utf-8"))
    lex_words = lex_blob.get("words") if isinstance(lex_blob, dict) else None

    def per_class(c_mask, e_mask, split_mask):
        m = split_mask & active
        rows = []
        for g in torch.unique(gold[m]).tolist():
            mm = m & (gold == g)
            rows.append({
                "class": int(g),
                "word": lex_words[g] if lex_words is not None and g < len(lex_words) else None,
                "n": int(mm.sum()),
                "control": int(c_mask[mm].sum()),
                "exp": int(e_mask[mm].sum()),
            })
        rows.sort(key=lambda r: (-r["n"], r["class"]))
        if int(args.max_classes) > 0:
            rows = rows[:int(args.max_classes)]
        return rows

    adjusted = None
    if args.prior_json:
        prior_blob = json.loads(Path(args.prior_json).read_text(encoding="utf-8"))
        if isinstance(prior_blob, dict):
            p_ids = prior_blob.get("ids")
            if p_ids is not None and [int(x) for x in p_ids] != lex.tolist():
                raise SystemExit("--prior-json ids 与 lexicon 不一致")
            prior = torch.tensor(prior_blob.get("prior", []), dtype=torch.float32)
        else:
            prior = torch.tensor(prior_blob, dtype=torch.float32)
        if prior.numel() != lex.numel():
            raise SystemExit("--prior-json 长度 != lexicon")
        support = prior > 0
        bias = torch.where(support, prior.clamp_min(1e-12).log(),
                           torch.zeros_like(prior))
        adj_ok = support[gold]
        c_adj = _rows_correct(
            w, ctrl["image_final_mean"].to(device=device, dtype=torch.float32),
            present, gold, active & adj_ok, args.tau, bias=bias, support=support)
        e_adj = _rows_correct(
            w, exp["image_final_mean"].to(device=device, dtype=torch.float32),
            present, gold, active & adj_ok, args.tau, bias=bias, support=support)

        def acc_adj(split_mask):
            m = split_mask & active & adj_ok
            if int(m.sum()) == 0:
                return {"control": 0.0, "exp": 0.0, "n": 0}
            return {"control": float(c_adj[m].float().mean()),
                    "exp": float(e_adj[m].float().mean()),
                    "n": int(m.sum())}

        all_m = active & adj_ok & (val_mask | test_mask)
        adjusted = {
            "prior_json": str(args.prior_json),
            "support_rows": int(adj_ok.sum()),
            "val": acc_adj(val_mask),
            "test": acc_adj(test_mask),
            "val_test": {
                "control": float(c_adj[all_m].float().mean()) if int(all_m.sum()) else 0.0,
                "exp": float(e_adj[all_m].float().mean()) if int(all_m.sum()) else 0.0,
                "n": int(all_m.sum()),
            },
        }

    reference = None
    if args.reference_bias == "image" or args.reference_bias_json:
        if args.reference_bias_json:
            _bblob = json.loads(Path(args.reference_bias_json).read_text(encoding="utf-8"))
            if isinstance(_bblob, dict):
                if [int(x) for x in _bblob.get("ids", [])] != lex.tolist():
                    raise SystemExit("--reference-bias-json ids 与 lexicon 不一致")
                bias = torch.tensor(_bblob.get("bias", []), dtype=torch.float32,
                                    device=device)
                _src = str(args.reference_bias_json)
            else:
                bias = torch.tensor(_bblob, dtype=torch.float32, device=device)
                _src = str(args.reference_bias_json)
        else:
            if "image_final_mean" not in anchor:
                raise SystemExit("--reference-bias image 需要 anchor 文件含 image_final_mean")
            ref_pool = anchor["image_final_mean"].to(device=device, dtype=torch.float32)
            ref_logits = (torch.nn.functional.normalize(ref_pool, dim=-1)
                          @ torch.nn.functional.normalize(w.float(), dim=-1).t()
                          ) / float(args.tau)
            bias = ref_logits[train_idx].mean(dim=0).detach()
            _src = "p0h image_final_mean, train split mean logit"
        if bias.numel() != lex.numel():
            raise SystemExit("reference bias 长度 != lexicon")
        c_b = _rows_correct(
            w, ctrl["image_final_mean"].to(device=device, dtype=torch.float32),
            present, gold, active, args.tau, bias=bias)
        e_b = _rows_correct(
            w, exp["image_final_mean"].to(device=device, dtype=torch.float32),
            present, gold, active, args.tau, bias=bias)

        def acc_b(split_mask):
            m = split_mask & active
            if int(m.sum()) == 0:
                return {"control": 0.0, "exp": 0.0, "n": 0}
            return {"control": float(c_b[m].float().mean()),
                    "exp": float(e_b[m].float().mean()),
                    "n": int(m.sum())}

        all_b = active & (val_mask | test_mask)
        reference = {
            "reference": _src,
            "train_rows": int(train_idx.numel()),
            "bias_norm": float(bias.norm()),
            "val": acc_b(val_mask),
            "test": acc_b(test_mask),
            "val_test": {
                "control": float(c_b[all_b].float().mean()) if int(all_b.sum()) else 0.0,
                "exp": float(e_b[all_b].float().mean()) if int(all_b.sum()) else 0.0,
                "n": int(all_b.sum()),
            },
        }

    result = {
        "schema": "jepa-concept-anchor-arm-compare/v2",
        "n_rows": n,
        "eval_active": n_eval,
        "val": {"control": acc_val[0], "exp": acc_val[1], "n": acc_val[2]},
        "test": {"control": acc_test[0], "exp": acc_test[1], "n": acc_test[2]},
        "val_test": {
            "control": float(c_eval.float().mean()) if n_eval else 0.0,
            "exp": float(e_eval.float().mean()) if n_eval else 0.0,
            "delta": float(diff.mean()) if n_eval else 0.0,
            "delta_ci95": [float(boots.quantile(0.025)),
                           float(boots.quantile(0.975))] if n_eval else [0.0, 0.0],
            "n": n_eval,
        },
        "per_gold_class": {
            "val": per_class(c_all, e_all, val_mask),
            "test": per_class(c_all, e_all, test_mask),
        },
        "prior_adjusted": adjusted,
        "reference_bias": reference,
        "steps": int(args.steps), "lr": float(args.lr), "tau": float(args.tau),
        "split_seed": int(args.split_seed), "bootstrap": int(args.bootstrap),
        "boundary": ("固定 p0h 文本锚 W；只比较两臂图像 pooled 特征的 per-row 正确率；"
                     "prior-adjust 只是次要读出诊断，不证明语义接地、instance 对齐或 "
                     "decoder 使用。"),
    }
    Path(args.output).parent.mkdir(parents=True, exist_ok=True)
    Path(args.output).write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n",
                                 encoding="utf-8")
    print(json.dumps(result, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
