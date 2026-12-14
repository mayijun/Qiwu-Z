#!/usr/bin/env python
r"""把词级 AP 拆成「图像信息容量 / 文本信息容量 / 线性跨模态接口」三项（只读）。

动机（C378 §5.11）：同一批特征上，冻结文本锚的 centered-cosine AP 只有
~.04–.09，而监督线性探针（Z→词标签）能到 ~.20，说明 Z 里已有词级语义、瓶颈
可能在「Z 到锚/文本坐标」的接口。本脚本用**与 eval 行不重叠的拟合行**分别估计：

- ``image_probe``：岭回归 \(X_{\rm img}\to Y\)，\(Y\) 为拟合行 caption 的多热词标签；
- ``text_probe``：同一划分下用文本特征拟合同一目标（文本侧的词信息量）；
- ``cross_map``：岭回归 \(X_{\rm img}\to X_{\rm txt}\)（配对行），再把 eval 行的
  图像向量映射到文本坐标后用冻结锚读出；
- ``direct``：eval 行图像特征直接对冻结锚的 centered cosine（与
  ``dev/eval_anchor_ap.py`` 同口径）。

所有对象（拟合/评估特征、captions、锚、词表、λ 网格、null 次数）由参数给出，
不写死 ckpt/run；拟合行与 eval 行必须由调用方保证不重叠（README/预注册记录）。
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
    load_anchor, load_captions, load_siglip_tokenizer, tokenize,
)
from dev.eval_anchor_ap import ap_per_word  # noqa: E402
from model.shared_concept import concept_labels  # noqa: E402


def parse_args(argv=None):
    p = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--fit-features", required=True, help="拟合行特征（.pt/.npz，含 image/text_final_mean）")
    p.add_argument("--eval-features", required=True, help="评估行特征（必须与拟合行不重叠）")
    p.add_argument("--fit-captions", default="", help="拟合行 captions；给了就算 image/text probe")
    p.add_argument("--eval-captions", required=True, help="评估行 captions（与 eval-features 同序）")
    p.add_argument("--anchor", required=True)
    p.add_argument("--lexicon", required=True)
    p.add_argument("--lambdas", default="1,10,100")
    p.add_argument("--min-positives", type=int, default=5)
    p.add_argument("--null-reps", type=int, default=5)
    p.add_argument("--seed", type=int, default=2026)
    p.add_argument("--score-text-probe", action="store_true",
                   help="额外用同 λ 的文本监督探针 W_T 给 image→text 映射评分；"
                        "避免弱冻结锚自身的低文本 AP 给跨模态映射设置循环上限")
    p.add_argument("--out", required=True)
    return p.parse_args(argv)


def load_pair(path: str):
    p = Path(path)
    if p.suffix == ".npz":
        b = np.load(p)
        return (torch.from_numpy(b["image_final_mean"]).float(),
                torch.from_numpy(b["text_final_mean"]).float())
    b = torch.load(p, map_location="cpu", weights_only=False)
    return b["image_final_mean"].float(), b["text_final_mean"].float()


def macro_ap(s: torch.Tensor, P: torch.Tensor, keep) -> tuple[float, dict]:
    per = {c: ap_per_word(s[:, c], P[:, c] > 0.5) for c in keep}
    return float(np.mean([per[c] for c in keep])), per


def ridge(X: torch.Tensor, Y: torch.Tensor, lam: float) -> torch.Tensor:
    """中心化岭回归闭式解；X [n,d]、Y [n,k]。返回 (W, mu_x, mu_y)。"""
    mu_x, mu_y = X.mean(0, keepdim=True), Y.mean(0, keepdim=True)
    Xc, Yc = X - mu_x, Y - mu_y
    eye = torch.eye(Xc.size(1), dtype=Xc.dtype)
    W = torch.linalg.solve(Xc.t() @ Xc + float(lam) * eye, Xc.t() @ Yc)
    return W, mu_x, mu_y


def labels_for(captions_path: str, rows: int, lex_ids, tok, pad, text_len):
    caps = load_captions(captions_path, 0)
    ids, valid = tokenize(caps, tok, int(pad), int(text_len))
    present, gold, active = concept_labels(ids, valid, torch.tensor(lex_ids))
    if present.size(0) < rows:
        raise SystemExit(f"{captions_path} 只有 {present.size(0)} 行 < 需要的 {rows}")
    return present[:rows].float(), active[:rows]


def main(argv=None):
    args = parse_args(argv)
    xi, xt = load_pair(args.fit_features)
    ei, et = load_pair(args.eval_features)
    if ei.size(1) != xi.size(1) or xt.size(1) != xi.size(1):
        raise SystemExit("图像/文本特征维度不一致")
    lex = json.loads(Path(args.lexicon).read_text(encoding="utf-8"))
    lex_ids = [int(v) for v in lex["ids"]]
    tok, pad = load_siglip_tokenizer(lex.get("model"))
    tlen = int(lex.get("text_len") or 64)
    P_e, act_e = labels_for(args.eval_captions, ei.size(0), lex_ids, tok, pad, tlen)
    act = torch.where(act_e)[0]
    keep = [c for c in range(len(lex_ids))
            if int(P_e[act][:, c].sum()) >= int(args.min_positives)]
    w, tau = load_anchor(args.anchor, lex_ids)
    wn = F.normalize(w - w.mean(0, keepdim=True), dim=1)
    mu_e = ei[act].mean(0, keepdim=True)

    s_direct = F.normalize(ei[act] - mu_e, dim=1) @ wn.t()
    ap_direct, per_direct = macro_ap(s_direct, P_e[act], keep)
    s_text = F.normalize(et[act] - et[act].mean(0, keepdim=True), dim=1) @ wn.t()
    ap_text, _ = macro_ap(s_text, P_e[act], keep)

    out = {
        "protocol": {
            "fit_features": str(args.fit_features),
            "eval_features": str(args.eval_features),
            "fit_rows": int(xi.size(0)), "eval_rows": int(ei.size(0)),
            "active_rows": int(act.numel()), "words": len(keep),
            "tau": float(tau), "min_positives": int(args.min_positives),
            "null_reps": int(args.null_reps),
        },
        "direct": {"ap_macro": ap_direct, "per_word": per_direct},
        "text_anchor": {"ap_macro": ap_text},
        "image_probe": {}, "text_probe": {}, "direct_image_to_text_probe": {},
        "cross_map": {}, "null_cross_map": {},
    }
    lams = [float(v) for v in args.lambdas.split(",") if v.strip()]
    text_heads = {}
    if args.fit_captions:
        P_f, _ = labels_for(args.fit_captions, xi.size(0), lex_ids, tok, pad, tlen)
        for lam in lams:
            for tag, Xf, Xe in (("image_probe", xi, ei), ("text_probe", xt, et)):
                W, mu_f, _ = ridge(Xf, P_f, lam)
                if tag == "text_probe":
                    text_heads[lam] = (W, mu_f)
                # 主口径：与拟合相同的 train 中心；eval 中心只作敏感性。
                s = (Xe[act] - mu_f) @ W
                ap, per = macro_ap(s, P_e[act], keep)
                s_eval_center = (Xe[act] - Xe[act].mean(0, keepdim=True)) @ W
                ap_ec, _ = macro_ap(s_eval_center, P_e[act], keep)
                out[tag][f"{lam:g}"] = {
                    "ap_macro": ap, "ap_eval_center": ap_ec, "per_word": per}
                print(f"{tag:11s} λ={lam:<6g} AP {ap:.4f} "
                      f"eval-center {ap_ec:.4f}")

    g = torch.Generator().manual_seed(args.seed)
    perm = torch.randperm(xi.size(0), generator=g)
    for lam in lams:
        W, mu_x, _mu_y = ridge(xi, xt, lam)
        # 锚读的是中心化文本坐标：z_hat - mu_y = (x - mu_x)W，故不把
        # ridge 截距 mu_y 加回评分；加回只会改变共模，不属于相对接口。
        mapped = (ei[act] - mu_x) @ W
        ap, per = macro_ap(F.normalize(mapped, dim=1) @ wn.t(), P_e[act], keep)
        mapped_ec = (ei[act] - mu_e) @ W
        ap_ec, _ = macro_ap(F.normalize(mapped_ec, dim=1) @ wn.t(), P_e[act], keep)
        out["cross_map"][f"{lam:g}"] = {
            "ap_macro": ap, "ap_eval_center": ap_ec, "per_word": per}
        if args.score_text_probe:
            if lam not in text_heads:
                raise SystemExit("--score-text-probe 需要 --fit-captions 且 λ 与文本探针一致")
            wt, _mu_t = text_heads[lam]
            # A3 直接基线：不经过 image->text M，直接把图像坐标交给同一 WT。
            direct_wt = (ei[act] - mu_x) @ wt
            ap_direct_wt, _ = macro_ap(direct_wt, P_e[act], keep)
            out["direct_image_to_text_probe"][f"{lam:g}"] = {"ap_macro": ap_direct_wt}
            print(f"direct img->WT λ={lam:<6g} AP {ap_direct_wt:.4f}")
            ap_wt, per_wt = macro_ap(mapped @ wt, P_e[act], keep)
            ap_wt_ec, _ = macro_ap(mapped_ec @ wt, P_e[act], keep)
            null_wt = []
            for _ in range(int(args.null_reps)):
                p = torch.randperm(xi.size(0), generator=g)
                Wn_null, mxn, _ = ridge(xi[p], xt, lam)
                zn = (ei[act] - mxn) @ Wn_null
                null_wt.append(macro_ap(zn @ wt, P_e[act], keep)[0])
            out["cross_map"][f"{lam:g}"].update({
                "ap_text_probe": ap_wt,
                "ap_text_probe_eval_center": ap_wt_ec,
                "per_word_text_probe": per_wt,
                "null_text_probe_mean": float(np.mean(null_wt)) if null_wt else None,
                "null_text_probe_values": null_wt,
            })
            print(f"cross_map   λ={lam:<6g} text-probe AP {ap_wt:.4f} "
                  f"null {np.mean(null_wt) if null_wt else float('nan'):.4f}")
        # null：打乱拟合行的图文对应后重拟合；仍用各自 fit 中心。
        vals = []
        for _ in range(int(args.null_reps)):
            Wn, mu_nx, _mu_ny = ridge(xi[perm], xt, lam)
            mn = (ei[act] - mu_nx) @ Wn
            vals.append(macro_ap(F.normalize(mn, dim=1) @ wn.t(), P_e[act], keep)[0])
        out["null_cross_map"][f"{lam:g}"] = float(np.mean(vals)) if vals else float("nan")
        print(f"cross_map   λ={lam:<6g} AP {ap:.4f} eval-center {ap_ec:.4f} "
              f"null {out['null_cross_map'][f'{lam:g}']:.4f}")
    print(f"direct AP {ap_direct:.4f} | text-anchor AP {ap_text:.4f} | words {len(keep)}")
    Path(args.out).write_text(json.dumps(out, ensure_ascii=False, indent=2) + "\n",
                              encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
