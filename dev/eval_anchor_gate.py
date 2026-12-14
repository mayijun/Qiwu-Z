#!/usr/bin/env python3
"""冻结锚跨模态恒等读出闸门（只读、CPU）：macro / maxshare / 配对 bootstrap。

固定特征导出（`image_final_mean`）上，把**文本侧拟合好的冻结锚** W 直接作用于
图像 pooled Z，测 `CONCEPT` 词表标签的恒等读出。协议固定如下，所有输入由参数给出：

- 标签：`model.shared_concept.concept_labels`（caption 内首个出现的词表词；
  含全部词表词的行与空文本行被 `active` 排除），与 C315/C340 系列同一定义；
- 划分：active 行按 `--seed` 置换，前 `--holdout` 行作 held-out，其余拟合/训练类；
- 读数：macro = held-out 类内准确率等权（DEV §2.2.92），micro 仅作对照；
  `x_chance = macro * 类数`；`maxshare` = 预测最大类占比（先验逃逸诊断）；
- 区间：held-out 行级 bootstrap，多个锚共用同一重采样索引（配对差值）。

它不训练、不改模型、不证明语义接地；只回答“给定冻结锚，图像侧 Z 的读出是否
高于机会、两个锚之间是否有可分辨差异”。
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

from dev.common.siglip_tokenizer import load_siglip_tokenizer  # noqa: E402
from model.shared_concept import concept_labels  # noqa: E402


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--features-pt", required=True, help="含 image_final_mean 的 .pt")
    p.add_argument("--captions-json", required=True,
                   help="jsonl（每行一条 caption 列表）或 {\"rows\":[{\"captions\":[...]}]}")
    p.add_argument("--lexicon", required=True, help="视觉词表 json（words/ids/model）")
    p.add_argument("--anchors", required=True, help="name=path,...；锚 {weight,ids,tau}")
    p.add_argument("--features-key", default="image_final_mean")
    p.add_argument("--holdout", type=int, default=432)
    p.add_argument("--seed", type=int, default=123)
    p.add_argument("--caption-index", type=int, default=0)
    p.add_argument("--text-len", type=int, default=0, help="0=用词表 text_len")
    p.add_argument("--tokenizer", default=None, help="覆盖词表 model 的 HF id/路径")
    p.add_argument("--bootstrap-reps", type=int, default=400)
    p.add_argument("--bootstrap-seed", type=int, default=123)
    p.add_argument("--center-anchors", action="store_true",
                   help="额外报告'减 pool 行均值'后的同一锚读数（DEV §2.2.103 R2："
                        "readout 缺截距；中心化 = 减类偏置）。默认关闭、输出逐位不变。")
    p.add_argument("--fit-readout", action="store_true",
                   help="额外拟合线性 pooled 读出（train 行 CE，train 内部 val 选 epoch），"
                        "作为 zero-shot 锚的对照")
    p.add_argument("--fit-epochs", type=int, default=60)
    p.add_argument("--fit-lr", type=float, default=1e-3)
    p.add_argument("--fit-wd", type=float, default=1e-4)
    p.add_argument("--eval-features-pt", default=None,
                   help="可选：用同一拟合线性读出在此特征文件的另一条流上做迁移评估")
    p.add_argument("--eval-captions-json", default=None,
                   help="迁移评估的 caption 文件（缺省与主特征同一文件）")
    p.add_argument("--eval-caption-indices", default="0",
                   help="迁移评估用第几条 caption（逗号分隔，用于 held-out caption 检验）")
    p.add_argument("--output", required=True)
    return p.parse_args(argv)


def _sha(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def load_captions(path: str, index: int) -> list[str]:
    raw = Path(path).read_text()
    if raw.lstrip().startswith("{"):
        return [r["captions"][int(index)] for r in json.loads(raw)["rows"]]
    return [json.loads(line)[int(index)]
            for line in raw.splitlines() if line.strip()]


def tokenize(caps: list[str], tok, pad: int, text_len: int) -> tuple[torch.Tensor, torch.Tensor]:
    rows = []
    for cap in caps:
        ids = tok.encode(str(cap), add_special_tokens=True).ids[:text_len]
        rows.append(ids + [pad] * (text_len - len(ids)))
    ids = torch.tensor(rows, dtype=torch.long)
    return ids, ids != pad


def load_anchor(path: str, lexicon_ids: list[int]) -> tuple[torch.Tensor, float]:
    blob = torch.load(path, map_location="cpu", weights_only=False)
    w = blob["weight"].float() if isinstance(blob, dict) else blob.float()
    tau = float(blob.get("tau", 0.07)) if isinstance(blob, dict) else 0.07
    ids = [int(v) for v in blob.get("ids", ())] if isinstance(blob, dict) else []
    if ids and ids != [int(v) for v in lexicon_ids]:
        raise SystemExit(f"锚 {path} 的 ids 与词表不一致")
    if w.size(0) != len(lexicon_ids):
        raise SystemExit(f"锚 {path} 行数 {w.size(0)} != 词表类数 {len(lexicon_ids)}")
    return w, tau


def readout(z: torch.Tensor, w: torch.Tensor, tau: float,
            cols: torch.Tensor, n_classes: int) -> torch.Tensor:
    u = (F.normalize(z.float(), dim=1) @ F.normalize(w, dim=1).t()) / float(tau)
    mask = torch.full((n_classes,), -1e4)
    mask[cols] = 0.0
    return (u + mask).argmax(dim=1)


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


def main(argv=None) -> int:
    args = parse_args(argv)
    feats = torch.load(args.features_pt, map_location="cpu", weights_only=False)
    if args.features_key not in feats:
        raise SystemExit(f"特征缺少键 {args.features_key}")
    lexicon = json.loads(Path(args.lexicon).read_text())
    lex_ids = [int(v) for v in lexicon["ids"]]
    n_classes = len(lex_ids)

    tok, pad = load_siglip_tokenizer(args.tokenizer or lexicon["model"])
    text_len = int(args.text_len or lexicon.get("text_len") or 64)
    caps = load_captions(args.captions_json, args.caption_index)
    ids, valid = tokenize(caps, tok, int(pad), text_len)
    present, gold, active = concept_labels(ids, valid, torch.tensor(lex_ids))
    z = feats[args.features_key].float()
    n = min(z.size(0), len(caps))
    gold, active, z = gold[:n], active[:n], z[:n]

    act = torch.where(active)[0]
    perm = act[torch.randperm(len(act), generator=torch.Generator().manual_seed(args.seed))]
    hold, pool = perm[:int(args.holdout)], perm[int(args.holdout):]
    cols = torch.unique(gold[pool])
    chance = 1.0 / float(len(cols))

    preds, out = {}, {
        "protocol": {
            "features_pt": str(args.features_pt),
            "features_sha256": _sha(args.features_pt),
            "captions_json": str(args.captions_json),
            "lexicon": str(args.lexicon), "lexicon_size": n_classes,
            "features_key": args.features_key, "caption_index": args.caption_index,
            "text_len": text_len, "rows": int(n),
            "active_rows": int(len(act)), "holdout": int(len(hold)),
            "train_rows": int(len(pool)), "train_classes": int(len(cols)),
            "holdout_classes": int(torch.unique(gold[hold]).numel()),
            "chance_macro": chance, "seed": args.seed,
            "statistic": "macro = mean of per-class accuracy over held-out classes "
                         "(prior-free); micro only as reference",
            "pr_over_d_image_active": pr_over_d(z[act]),
        },
        "anchors": {},
    }

    for spec in [s for s in args.anchors.split(",") if s]:
        name, path = spec.split("=", 1)
        w, tau = load_anchor(path, lex_ids)
        pred = readout(z[hold], w, tau, cols, n_classes)
        res = macro_micro(pred, gold[hold], cols)
        res.update({
            "anchor": path, "anchor_sha256": _sha(path), "tau": tau,
            "x_chance": res["macro"] / chance,
            "max_share": float(torch.bincount(pred, minlength=n_classes)
                               .float().max() / pred.numel()),
        })
        out["anchors"][name] = res
        preds[name] = pred
        if args.center_anchors:
            # R1–R3：ℓ_c(x)=b_c+s_c(r)；减 pool 均值等价于减掉类偏置 b_c。
            mu_pool = z[pool].float().mean(0, keepdim=True)
            pred_c = readout(z[hold] - mu_pool, w, tau, cols, n_classes)
            res_c = macro_micro(pred_c, gold[hold], cols)
            res_c.update({
                "anchor": path, "anchor_sha256": _sha(path), "tau": tau,
                "x_chance": res_c["macro"] / chance,
                "max_share": float(torch.bincount(pred_c, minlength=n_classes)
                                   .float().max() / pred_c.numel()),
                "centered_by": "pool_rows_mean",
            })
            out["anchors"][f"{name}__centered"] = res_c
            preds[f"{name}__centered"] = pred_c

    if args.fit_readout:
        # 对照：在同一 train 行上拟合线性 pooled 读出（有监督），held-out 只评一次。
        torch.manual_seed(int(args.seed))
        lin = torch.nn.Linear(z.size(1), n_classes)
        opt = torch.optim.AdamW(lin.parameters(), lr=args.fit_lr,
                                weight_decay=args.fit_wd)
        g = torch.Generator().manual_seed(int(args.seed) + 7)
        pool_p = pool[torch.randperm(len(pool), generator=g)]
        n_val = max(1, int(round(len(pool_p) * 0.15)))
        f_idx, v_idx = pool_p[n_val:], pool_p[:n_val]
        mu = z[f_idx].float().mean(0, keepdim=True)
        sd = z[f_idx].float().std(0, keepdim=True).clamp_min(1e-6)
        xf, yf = (z[f_idx].float() - mu) / sd, gold[f_idx]
        xv, yv = (z[v_idx].float() - mu) / sd, gold[v_idx]
        best = None
        for epoch in range(int(args.fit_epochs)):
            lin.train()
            order = torch.randperm(len(f_idx), generator=torch.Generator().manual_seed(100 + epoch))
            for s in range(0, len(order), 64):
                sel = order[s:s + 64]
                loss = F.cross_entropy(lin(xf[sel]), yf[sel], label_smoothing=0.0)
                opt.zero_grad(set_to_none=True)
                loss.backward()
                opt.step()
            lin.eval()
            with torch.no_grad():
                vp = lin(xv).argmax(1)
                vm = macro_micro(vp, yv, cols)["macro"]
            if best is None or vm > best[0]:
                best = (vm, {k: v.clone() for k, v in lin.state_dict().items()},
                        epoch + 1)
        lin.load_state_dict(best[1])
        lin.eval()
        with torch.no_grad():
            pred = lin((z[hold].float() - mu) / sd).argmax(1)
        res = macro_micro(pred, gold[hold], cols)
        res.update({"fit": "linear pooled CE", "best_epoch": best[2],
                    "val_macro": best[0], "x_chance": res["macro"] / chance,
                    "max_share": float(torch.bincount(pred, minlength=n_classes)
                                       .float().max() / pred.numel())})
        out["anchors"]["fitted_pooled"] = res
        preds["fitted_pooled"] = pred

        if args.eval_features_pt:
            # 跨流迁移：用同一拟合读出（同一 μ/σ、同一类掩码）读另一条流的特征。
            e_feats = torch.load(args.eval_features_pt, map_location="cpu",
                                 weights_only=False)
            if args.features_key not in e_feats:
                raise SystemExit(f"迁移特征缺少键 {args.features_key}")
            e_caps_path = args.eval_captions_json or args.captions_json
            e_z = e_feats[args.features_key].float()
            out["transfer"] = {
                "features_pt": str(args.eval_features_pt),
                "captions_json": str(e_caps_path),
                "rows": int(e_z.size(0)),
                "caption_indices": {},
            }
            for idx in [int(s) for s in args.eval_caption_indices.split(",") if s]:
                e_caps = load_captions(e_caps_path, idx)
                e_ids, e_valid = tokenize(e_caps, tok, int(pad), text_len)
                _, e_gold, e_active = concept_labels(e_ids, e_valid, torch.tensor(lex_ids))
                keep = e_active & torch.isin(e_gold, cols)
                with torch.no_grad():
                    e_pred = lin((e_z - mu) / sd).argmax(1)
                e_classes = torch.unique(e_gold[keep])
                rec = macro_micro(e_pred[keep], e_gold[keep], e_classes)
                rec.update({"active_rows": int(keep.sum()),
                            "x_chance": rec["macro"] / chance,
                            "max_share": float(torch.bincount(
                                e_pred[keep], minlength=n_classes).float().max()
                                / max(int(keep.sum()), 1))})
                out["transfer"]["caption_indices"][str(idx)] = rec

    names = list(preds)
    if args.bootstrap_reps > 0 and names:
        g = torch.Generator().manual_seed(int(args.bootstrap_seed))
        n_hold = int(len(hold))
        boot = {k: [] for k in names}
        for _ in range(int(args.bootstrap_reps)):
            idx = torch.randint(0, n_hold, (n_hold,), generator=g)
            for k in names:
                boot[k].append(macro_micro(preds[k][idx], gold[hold][idx], cols)["macro"])
        vec = {k: torch.tensor(v) for k, v in boot.items()}
        for k in names:
            out["anchors"][k]["ci95"] = [float(vec[k].quantile(0.025)),
                                         float(vec[k].quantile(0.975))]
        for a in range(len(names)):
            for b in range(a + 1, len(names)):
                d = vec[names[a]] - vec[names[b]]
                out["anchors"][f"diff:{names[a]}-{names[b]}"] = {
                    "macro": out["anchors"][names[a]]["macro"]
                             - out["anchors"][names[b]]["macro"],
                    "ci95": [float(d.quantile(0.025)), float(d.quantile(0.975))],
                    "paired": True}
        out["protocol"]["bootstrap"] = {"reps": int(args.bootstrap_reps),
                                        "seed": int(args.bootstrap_seed),
                                        "unit": "held-out rows, shared across anchors"}

    text = json.dumps(out, ensure_ascii=False, indent=1)
    Path(args.output).parent.mkdir(parents=True, exist_ok=True)
    Path(args.output).write_text(text + "\n")
    print(text[:1600])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
