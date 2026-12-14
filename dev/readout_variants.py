#!/usr/bin/env python
r"""固定锚词读出的三种变体：中心化 / 5 折 OOF / kNN（只读，不训练）。

主判据常用未中心化 cosine，而 C354/C361 已证它有强类偏置
\(b_c=\langle\mu,w_c\rangle\)。本脚本对任意 ``features-dir``（每臂一个
``<arm>.npz|pt``，含 ``image_final_mean``）给出三套对照读数：

- ``centered``：图像侧减 train-pool 全局均值、锚侧减锚均值，无逐类参数、无标签；
- ``oof``：5 折 out-of-fold，每折 μ 只用其余折 active 行估计，预测限制在该折
  训练行出现过的词上；
- ``knn``：不拟合参数，用 train 行 gold 首词做 cos 加权投票；
- ``knn_ap``（``--ap-knn-ks`` 非空时）：**邻域非线性的逐词跨图像 AP**——每行的
  逐词分数是 OOF 近邻上 cos 加权计的“邻域里有多少行含该词”，再按
  ``dev/eval_anchor_ap.py`` 同一 AP 口径取 macro。它回答的是「不经过固定锚的
  线性接口时，Z 的近邻结构本身能把词级 AP 推到多高」，与线性锚 AP 直接可比；
  null 用行置换（打散特征↔标签对应）估计。
- ``ridge_ap``（``--ap-ridge-lambdas`` 非空时）：**监督线性探针**——OOF 折内用
  其余行的多热词标签拟合岭回归 \(W=(X^\top X+\lambda I)^{-1}X^\top Y\)，在留出折
  上打分后按同一 AP 口径取 macro。它把「Z 的语义是否线性可读」与「冻结文本锚
  这个特定接口好不好」分开：ridge_ap 高而 anchor AP 低说明瓶颈在跨模态接口，
  两者都低才说明 Z 本身缺语义。

行集：seed123 置换 active 行、前 ``--holdout`` 行作 holdout、train 类取自 pool。
所有分析对象（features、anchor、lexicon、captions、holdout/seed/folds/k）都由
参数给出，不写死某个 run；缺特征时报错退出。
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from dev.eval_anchor_gate import (  # noqa: E402
    load_anchor, load_captions, load_siglip_tokenizer, macro_micro, tokenize,
)
from model.shared_concept import concept_labels  # noqa: E402


def parse_args(argv=None):
    p = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--features-dir", required=True)
    p.add_argument("--reference-features", required=True,
                   help="init 特征（.pt 或 .npz），用于 init 行对照")
    p.add_argument("--anchor", required=True)
    p.add_argument("--lexicon", required=True)
    p.add_argument("--captions", required=True)
    p.add_argument("--arms", default="control,pooled,raw_mil,centered_mil")
    p.add_argument("--holdout", type=int, default=205)
    p.add_argument("--seed", type=int, default=123)
    p.add_argument("--folds", type=int, default=5)
    p.add_argument("--bootstrap", type=int, default=2000)
    p.add_argument("--knn-ks", default="5,10,20,50")
    p.add_argument("--ap-knn-ks", default="",
                   help="非空时额外给邻域非线性逐词 AP（如 20,50；空=不算）")
    p.add_argument("--ap-min-positives", type=int, default=5)
    p.add_argument("--ap-null-reps", type=int, default=20)
    p.add_argument("--ap-ridge-lambdas", default="",
                   help="非空时额外给监督线性探针 AP（逗号分隔 λ，如 1,0.01）")
    p.add_argument("--ap-refit-anchor-lambdas", default="",
                   help="非空时给「折内重拟合锚」AP（用参考臂文本特征拟合 166 词方向）")
    p.add_argument("--pairs", default="pooled:control,pooled:init")
    p.add_argument("--out", required=True)
    return p.parse_args(argv)


def _load_features(path: Path) -> torch.Tensor:
    if path.suffix == ".npz":
        return torch.from_numpy(np.load(path)["image_final_mean"]).float()
    return torch.load(path, map_location="cpu", weights_only=False)[
        "image_final_mean"].float()


def _load_pair(path: Path) -> tuple[torch.Tensor, torch.Tensor]:
    if path.suffix == ".npz":
        b = np.load(path)
        return (torch.from_numpy(b["image_final_mean"]).float(),
                torch.from_numpy(b["text_final_mean"]).float())
    b = torch.load(path, map_location="cpu", weights_only=False)
    return b["image_final_mean"].float(), b["text_final_mean"].float()


def _metrics(pred, gold, cols, n_classes):
    res = macro_micro(pred, gold, cols)
    cov = float((torch.bincount(pred[pred == gold], minlength=n_classes)[
        torch.unique(gold)] > 0).float().mean())
    share = float(torch.bincount(pred, minlength=n_classes).float().max()
                  / pred.numel())
    return {"micro": res["micro"], "macro": res["macro"],
            "max_share": share, "coverage": cov, "classes": res["classes"]}


def main(argv=None):
    args = parse_args(argv)
    lex = json.loads(Path(args.lexicon).read_text(encoding="utf-8"))
    lex_ids = [int(v) for v in lex["ids"]]
    tok, pad = load_siglip_tokenizer(lex.get("model"))
    caps = load_captions(args.captions, 0)
    ids, valid = tokenize(caps, tok, int(pad), int(lex.get("text_len") or 64))
    present, gold, active = concept_labels(ids, valid, torch.tensor(lex_ids))
    w, tau = load_anchor(args.anchor, lex_ids)
    nc = len(lex_ids)
    wn = F.normalize(w - w.mean(0, keepdim=True), dim=1)

    arms = [a.strip() for a in args.arms.split(",") if a.strip()]
    feats = {"init": _load_features(Path(args.reference_features))}
    for arm in arms:
        for ext in (".npz", ".pt"):
            path = Path(args.features_dir) / f"{arm}{ext}"
            if path.exists():
                feats[arm] = _load_features(path)
                break
        else:
            raise SystemExit(f"缺少 {arm} 特征")
    n = min(v.size(0) for v in feats.values())
    if n < 2:
        raise SystemExit("特征行数不足，无法划分 holdout/pool")
    gold = gold[:n]
    active = active[:n]
    act = torch.where(active)[0]
    if act.numel() < 2:
        raise SystemExit("active 行不足，无法划分 holdout/pool")
    perm = act[torch.randperm(
        len(act), generator=torch.Generator().manual_seed(args.seed))]
    n_hold = min(max(1, int(args.holdout)), len(perm) - 1)
    hold, pool = perm[:n_hold], perm[n_hold:]
    cols = torch.unique(gold[pool])
    if cols.numel() == 0:
        raise SystemExit("pool 中没有可评估的 gold 类")
    mask = torch.full((nc,), -1e4)
    mask[cols] = 0.0
    g_hold = gold[hold]

    pred_centered = {}
    for arm, z in feats.items():
        zc = z - z[pool].mean(0, keepdim=True)
        u = (F.normalize(zc[hold].float(), dim=1) @ wn.t()) / tau
        pred_centered[arm] = (u + mask).argmax(dim=1)

    rng = torch.Generator().manual_seed(args.seed + 1)
    folds = torch.zeros(len(act), dtype=torch.long)
    for c in torch.unique(gold[act]).tolist():
        idx = torch.where(gold[act] == c)[0]
        idx = idx[torch.randperm(len(idx), generator=rng)]
        folds[idx] = torch.arange(len(idx)) % int(args.folds)

    pred_oof = {}
    for arm, z in feats.items():
        pred = torch.full((n,), -1, dtype=torch.long)
        for f in range(int(args.folds)):
            tr = act[folds != f]
            te = act[folds == f]
            mu = z[tr].mean(0, keepdim=True)
            u = (F.normalize(z[te] - mu, dim=1) @ wn.t()) / tau
            fcols = torch.unique(gold[tr])
            fmask = torch.full((nc,), -1e4)
            fmask[fcols] = 0.0
            pred[te] = (u + fmask).argmax(dim=1)
        pred_oof[arm] = pred

    ks = [int(v) for v in args.knn_ks.split(",") if v.strip()]
    pred_knn = {}
    zn_pool = {a: F.normalize(feats[a][pool].float(), dim=1) for a in feats}
    g_pool = gold[pool]
    for arm in feats:
        zq = F.normalize(feats[arm][hold].float(), dim=1)
        sim = zq @ zn_pool[arm].t()
        pred_knn[arm] = {}
        for k in ks:
            top = sim.topk(k, dim=1)
            votes = torch.zeros(hold.numel(), nc)
            for i in range(hold.numel()):
                idx = top.indices[i]
                votes[i].index_add_(0, g_pool[idx], top.values[i].clamp_min(0))
            pred_knn[arm][k] = (votes + mask).argmax(dim=1)

    ap_ks = [int(v) for v in args.ap_knn_ks.split(",") if v.strip()]
    knn_ap = {}
    if ap_ks:
        from dev.eval_anchor_ap import ap_per_word  # 同一 AP 口径
        P_all = present[:n].float()
        keep_ap = [c for c in range(nc)
                   if int(P_all[act][:, c].sum()) >= int(args.ap_min_positives)]
        Pk = P_all[:, keep_ap]                      # [n, K] 只保留被评估词
        rng_ap = torch.Generator().manual_seed(args.seed + 3)
        perm_null = torch.randperm(act.numel(), generator=rng_ap)

        def _neighbours(arm, k):
            """每折的 OOF 近邻（与标签无关，可复用给 null）：(te, tr, idx, w)。"""
            parts = []
            for f in range(int(args.folds)):
                tr = act[folds != f]
                te = act[folds == f]
                mu = feats[arm][tr].mean(0, keepdim=True)
                zq = F.normalize(feats[arm][te] - mu, dim=1)
                zp = F.normalize(feats[arm][tr] - mu, dim=1)
                sim = zq @ zp.t()
                kk = min(int(k), sim.size(1))
                top = sim.topk(kk, dim=1)
                parts.append((te, tr, top.indices, top.values.clamp_min(0.0)))
            return parts

        def _scores(parts, labels):
            s = torch.zeros(n, len(keep_ap))
            for te, tr, idx, w in parts:
                s[te] = (w.unsqueeze(-1) * labels[tr][idx]).sum(dim=1)
            return s

        def _macro_ap(s, labels):
            return float(np.mean([
                ap_per_word(s[act][:, j], labels[act][:, j] > 0.5)
                for j in range(len(keep_ap))]))

        null_labels = Pk.clone()
        null_labels[act] = Pk[act][perm_null]
        for arm in feats:
            knn_ap[arm] = {}
            for k in ap_ks:
                parts = _neighbours(arm, k)
                macro = _macro_ap(_scores(parts, Pk), Pk)
                null_vals = [_macro_ap(_scores(parts, null_labels), null_labels)
                             for _ in range(int(args.ap_null_reps))]
                null = float(np.mean(null_vals)) if null_vals else float("nan")
                s = _scores(parts, Pk)
                knn_ap[arm][str(k)] = {
                    "ap_macro": macro, "null": null,
                    "lift_vs_null": macro / max(null, 1e-9),
                    "words": len(keep_ap),
                    "per_word": {keep_ap[j]: ap_per_word(
                        s[act][:, j], Pk[act][:, j] > 0.5)
                        for j in range(len(keep_ap))},
                }
                print(f"{arm:13s} knn_ap k={k:<3d} macro {macro:.4f} "
                      f"null {null:.4f} lift {macro / max(null, 1e-9):.2f}x")

    ridge_lams = [float(v) for v in args.ap_ridge_lambdas.split(",") if v.strip()]
    ridge_ap = {}
    if ridge_lams:
        from dev.eval_anchor_ap import ap_per_word
        P_all = present[:n].float()
        keep_ap = [c for c in range(nc)
                   if int(P_all[act][:, c].sum()) >= int(args.ap_min_positives)]
        for arm in feats:
            ridge_ap[arm] = {}
            z = feats[arm].float()
            for lam in ridge_lams:
                s = torch.zeros(n, nc)
                for f in range(int(args.folds)):
                    tr = act[folds != f]
                    te = act[folds == f]
                    mu = z[tr].mean(0, keepdim=True)
                    x = z - mu
                    xtx = x[tr].t() @ x[tr]
                    reg = torch.eye(xtx.size(0), dtype=xtx.dtype) * float(lam)
                    w = torch.linalg.solve(xtx + reg, x[tr].t() @ P_all[tr])
                    s[te] = x[te] @ w
                macro = float(np.mean([
                    ap_per_word(s[act][:, c], P_all[act][:, c] > 0.5)
                    for c in keep_ap]))
                ridge_ap[arm][f"{lam:g}"] = {
                    "ap_macro": macro, "words": len(keep_ap),
                    "per_word": {c: ap_per_word(s[act][:, c], P_all[act][:, c] > 0.5)
                                 for c in keep_ap},
                }
                print(f"{arm:13s} ridge_ap λ={lam:<6g} macro {macro:.4f}")

    refit_lams = [float(v) for v in args.ap_refit_anchor_lambdas.split(",") if v.strip()]
    refit_ap = {}
    if refit_lams:
        from dev.eval_anchor_ap import ap_per_word
        P_all = present[:n].float()
        keep_ap = [c for c in range(nc)
                   if int(P_all[act][:, c].sum()) >= int(args.ap_min_positives)]
        txt_ref = _load_pair(Path(args.reference_features))[1].float()
        for arm in feats:
            refit_ap[arm] = {}
            z = feats[arm].float()
            for lam in refit_lams:
                s = torch.zeros(n, nc)
                for f in range(int(args.folds)):
                    tr = act[folds != f]
                    te = act[folds == f]
                    # 折内用**参考臂文本特征**拟合 166 词锚（中心化岭回归 → 方向）
                    xt = txt_ref[tr] - txt_ref[tr].mean(0, keepdim=True)
                    wf = torch.linalg.solve(
                        xt.t() @ xt + float(lam) * torch.eye(xt.size(1)),
                        xt.t() @ P_all[tr])
                    wc = F.normalize(wf - wf.mean(0, keepdim=True), dim=0)
                    mu = z[tr].mean(0, keepdim=True)
                    s[te] = F.normalize(z[te] - mu, dim=1) @ wc
                macro = float(np.mean([
                    ap_per_word(s[act][:, c], P_all[act][:, c] > 0.5)
                    for c in keep_ap]))
                refit_ap[arm][f"{lam:g}"] = {
                    "ap_macro": macro, "words": len(keep_ap),
                    "per_word": {c: ap_per_word(s[act][:, c], P_all[act][:, c] > 0.5)
                                 for c in keep_ap},
                }
                print(f"{arm:13s} refit_anchor λ={lam:<6g} macro {macro:.4f}")

    out = {"protocol": {
        "features_dir": str(args.features_dir), "holdout": int(hold.numel()),
        "requested_holdout": int(args.holdout),
        "train_rows": int(pool.numel()), "train_classes": int(cols.numel()),
        "seed": int(args.seed), "folds": int(args.folds),
        "bootstrap": int(args.bootstrap),
        "note": ("读数变体；centered 只用无标签全局均值，不含逐类参数；"
                 "oof 为 5 折 out-of-fold；kNN 不拟合。"),
    }, "arms": {}, "pairs": {}, "knn": {}, "knn_ap": knn_ap,
       "ridge_ap": ridge_ap, "refit_anchor_ap": refit_ap}
    for arm in feats:
        out["arms"][arm] = {
            "centered": _metrics(pred_centered[arm], g_hold, cols, nc),
            "oof": _metrics(pred_oof[arm][act], gold[act],
                           torch.unique(gold[act]), nc),
        }
        out["knn"][arm] = {str(k): _metrics(pred_knn[arm][k], g_hold, cols, nc)
                           for k in ks}

    rng2 = torch.Generator().manual_seed(args.seed + 2)
    for pair in [p for p in args.pairs.split(",") if ":" in p]:
        a, b = [x.strip() for x in pair.split(":")]
        if a not in feats or b not in feats:
            continue
        gg = gold[act]
        dm, du = [], []
        for _ in range(int(args.bootstrap)):
            idx = torch.randint(0, gg.numel(), (gg.numel(),), generator=rng2)
            dm.append(macro_micro(pred_oof[a][act][idx], gg[idx],
                                  torch.unique(gg))["macro"]
                      - macro_micro(pred_oof[b][act][idx], gg[idx],
                                    torch.unique(gg))["macro"])
            du.append(float((pred_oof[a][act][idx] == gg[idx]).float().mean()
                            - (pred_oof[b][act][idx] == gg[idx]).float().mean()))
        dmt, dut = torch.tensor(dm), torch.tensor(du)
        out["pairs"][f"{a}_minus_{b}_oof"] = {
            "delta_macro": float(dmt.mean()),
            "delta_macro_ci95": [float(dmt.quantile(.025)),
                                 float(dmt.quantile(.975))],
            "delta_micro": float(dut.mean()),
            "delta_micro_ci95": [float(dut.quantile(.025)),
                                 float(dut.quantile(.975))],
        }
        dmh, duh = [], []
        for _ in range(int(args.bootstrap)):
            idx = torch.randint(0, g_hold.numel(), (g_hold.numel(),),
                                generator=rng2)
            dmh.append(macro_micro(pred_centered[a][idx], g_hold[idx], cols)[
                "macro"] - macro_micro(pred_centered[b][idx], g_hold[idx],
                                       cols)["macro"])
            duh.append(float((pred_centered[a][idx] == g_hold[idx]).float().mean()
                             - (pred_centered[b][idx] == g_hold[idx]).float().mean()))
        dmht, duht = torch.tensor(dmh), torch.tensor(duh)
        out["pairs"][f"{a}_minus_{b}_centered"] = {
            "delta_macro": float(dmht.mean()),
            "delta_macro_ci95": [float(dmht.quantile(.025)),
                                 float(dmht.quantile(.975))],
            "delta_micro": float(duht.mean()),
            "delta_micro_ci95": [float(duht.quantile(.025)),
                                 float(duht.quantile(.975))],
        }
    Path(args.out).write_text(json.dumps(out, ensure_ascii=False, indent=2) + "\n",
                              encoding="utf-8")
    print(json.dumps(out, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
