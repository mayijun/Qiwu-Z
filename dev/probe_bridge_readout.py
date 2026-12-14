#!/usr/bin/env python3
r"""无标签正交跨模态桥的零样本读出探针（只读、CPU、全参数化）。
**回答的问题。** 冻结的文本类锚 \(A\) 直接读图像 pooled Z 时，读数是否只是机会？
把图像侧用一个**只用配对样本、不用任何词标签**估计的正交映射 \(R\) 映射到文本
的中心化坐标后，同一个锚的读数是多少？打乱配对的零假设是多少？

协议（DEV §2.2.101）：

- **拟合流**：`--fit-features-pt` 的配对 `image/text` 行，只用二阶统计，标签不参与；
- **评测流**：`--eval-features-pt` + `--eval-captions-json` + `--lexicon`；
- **锚**：`--anchor`（`{weight,ids,tau}`，由训练流 CE 流程离线拟合），冻结；
- **判据**：macro（逐类等权，§2.2.92 的读数纪律）、×机会、预测最大类占比；
  配对 bootstrap 只覆盖评测行重采样；
- **零假设**：把拟合流的配对打乱后重估 \(R\)，其余流程不变。

不训练、不改模型；不证明语义接地、因果使用或跨数据集泛化。

用法::

    python dev/probe_bridge_readout.py \
        --fit-features-pt experiments/<run>/raw/feats_train.pt \
        --eval-features-pt experiments/<run>/raw/feats_eval.pt \
        --eval-captions-json experiments/<run>/raw/eval_captions.json \
        --lexicon experiments/<run>/visual_lexicon.json \
        --anchor experiments/<run>/anchor_w.pt --output out.json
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

from dev.common.cca import orthogonal_procrustes  # noqa: E402
from dev.common.siglip_tokenizer import load_siglip_tokenizer  # noqa: E402
from model.shared_concept import concept_labels  # noqa: E402


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--fit-features-pt", required=True,
                   help="拟合流特征（含 image/text key）；只用配对统计，不用标签")
    p.add_argument("--eval-features-pt", required=True, help="评测流特征")
    p.add_argument("--eval-captions-json", required=True,
                   help='{"captions": [...]}（每行一条）或 jsonl')
    p.add_argument("--lexicon", required=True, help="视觉词表 json（words/ids/model/text_len）")
    p.add_argument("--anchor", default=None,
                   help="冻结文本锚 {weight,ids,tau}；--fit-anchor=none 时必填")
    p.add_argument("--fit-anchor", choices=["none", "classmean", "ridge"], default="none",
                   help="评测流内重拟合锚（§2.2.103 的等预算对照）；none=用 --anchor")
    p.add_argument("--anchor-fit-frac", type=float, default=0.5,
                   help="重拟合时用于拟合的 active 行占比（其余为 held-out）")
    p.add_argument("--anchor-seeds", default="123,7,2026",
                   help="重拟合的划分种子（逗号分隔）")
    p.add_argument("--fit-anchor-lam", type=float, default=1.0,
                   help="ridge 重拟合的相对岭系数（按 tr(XᵀX)/d 缩放）")
    p.add_argument("--image-key", default="image_final_mean")
    p.add_argument("--text-key", default="text_final_mean")
    p.add_argument("--fit-rows", type=int, default=0, help="0=用拟合流全部行")
    p.add_argument("--mix-fit-features-pt", default=None,
                   help="第二个拟合流（同一批行、同一顺序的**另一次编码器快照**）；"
                        "用于估计矩混合的陈旧代价")
    p.add_argument("--mix-curve", default="",
                   help="混合权重 κ（作用在 --mix-fit-features-pt 上，逗号分隔；空=关闭）")
    p.add_argument("--curve-rows", default="256,512,1024,2048",
                   help="拟合行数-读数曲线（逗号分隔；0 表关闭）")
    p.add_argument("--ckpt-bridge-buffers", default=None,
                   help="checkpoint 里的在线桥 buffer {rotation,mu_x,...}；用于与新鲜重估对比")
    p.add_argument("--bridge-split", type=float, default=0.0,
                   help=">0 时做 split-half：fit 半边重估 R/μ，评 hold 半边（多 seed 取均值）")
    p.add_argument("--bridge-split-seeds", default="123,7,2026",
                   help="split-half 的划分种子（逗号分隔）")
    p.add_argument("--null-reps", type=int, default=3, help="打乱配对的零假设重复次数")
    p.add_argument("--bootstrap-reps", type=int, default=400)
    p.add_argument("--bootstrap-seed", type=int, default=123)
    p.add_argument("--seed", type=int, default=123, help="拟合行子采样/置换种子")
    p.add_argument("--tokenizer", default=None, help="覆盖词表的 HF id/路径")
    p.add_argument("--output", required=True)
    p.add_argument("--save-bridge", default=None,
                   help="可选：保存 {weight,mu,tau,fit_rows}；下游用 (x-mu)@weight 应用")
    return p.parse_args(argv)


def load_captions(path: str) -> list[str]:
    raw = Path(path).read_text()
    if raw.lstrip().startswith("{"):
        blob = json.loads(raw)
        caps = blob.get("captions", blob.get("rows"))
        if caps is None:
            raise SystemExit(f"{path} 缺少 captions/rows")
        return [c if isinstance(c, str) else (c[0] if isinstance(c, list) else c["captions"][0])
                for c in caps]
    return [json.loads(line)[0] if isinstance(json.loads(line), list)
            else json.loads(line)["captions"][0]
            for line in raw.splitlines() if line.strip()]


def class_mean_anchor(x: torch.Tensor, gold: torch.Tensor, n_classes: int) -> torch.Tensor:
    """逐类均值行；空类用全局均值（与 §2.2.101 的 readout bank 同口径）。"""
    g = x.mean(0)
    w = g.unsqueeze(0).repeat(n_classes, 1)
    for c in range(n_classes):
        m = gold == c
        if int(m.sum()) > 0:
            w[c] = x[m].mean(0)
    return w


def ridge_anchor(x: torch.Tensor, gold: torch.Tensor, n_classes: int,
                 lam: float) -> tuple[torch.Tensor, torch.Tensor]:
    """one-hot 岭回归（确定性估计器）；返回 ``(W[K,d], mu[1,d])``。"""
    y = torch.nn.functional.one_hot(gold, num_classes=n_classes).float()
    mu = x.mean(0, keepdim=True)
    a = x - mu
    g = a.t() @ a
    reg = float(lam) * float(torch.diagonal(g).mean().clamp_min(1e-12))
    w = torch.linalg.solve(g + reg * torch.eye(g.size(0), dtype=g.dtype), a.t() @ y)
    return w.t(), mu


def encode_ids(tok, pad: int, caps, text_len: int) -> torch.Tensor:
    rows = []
    for cap in caps:
        ids = tok.encode(str(cap), add_special_tokens=True).ids[:text_len]
        rows.append(ids + [int(pad)] * (int(text_len) - len(ids)))
    return torch.tensor(rows, dtype=torch.long)


def core_logits(x: torch.Tensor, w: torch.Tensor, tau: float) -> torch.Tensor:
    return (F.normalize(x.float(), dim=-1) @ F.normalize(w.float(), dim=-1).t()) / float(tau)


def macro_stats(logits: torch.Tensor, gold: torch.Tensor, cols: torch.Tensor) -> dict:
    pred = logits.argmax(1)
    acc = [(pred[gold == c] == c).float().mean()
           for c in cols.tolist() if int((gold == c).sum()) > 0]
    macro = float(torch.stack(acc).mean()) if acc else 0.0
    chance = 1.0 / float(max(len(cols), 1))
    return {"macro": macro, "x_chance": macro / chance, "chance_macro": chance,
            "micro": float((pred == gold).float().mean()),
            "maxshare": float(torch.bincount(pred, minlength=logits.size(1)).float().max()
                              / max(pred.numel(), 1)),
            "classes": int(len(cols))}


def paired_bootstrap(pred_a, pred_b, gold, reps: int, seed: int) -> dict:
    g = torch.Generator().manual_seed(int(seed))
    n = int(gold.numel())
    diffs = []
    for _ in range(int(reps)):
        idx = torch.randint(0, n, (n,), generator=g)
        ga, gb, gg = pred_a[idx], pred_b[idx], gold[idx]
        cols = torch.unique(gg)
        va = torch.stack([(ga[gg == c] == c).float().mean() for c in cols
                          if int((gg == c).sum()) > 0])
        vb = torch.stack([(gb[gg == c] == c).float().mean() for c in cols
                          if int((gg == c).sum()) > 0])
        diffs.append(float(va.mean() - vb.mean()))
    d = torch.tensor(diffs)
    return {"mean": float(d.mean()), "lo": float(d.quantile(0.025)),
            "hi": float(d.quantile(0.975)), "p_gt0": float((d > 0).float().mean()),
            "reps": int(reps)}


def retrieval(q: torch.Tensor, k: torch.Tensor) -> dict:
    q = F.normalize(q.float(), dim=-1)
    k = F.normalize(k.float(), dim=-1)
    sim = q @ k.t()
    n = sim.size(0)
    ranks = (sim > sim.diag().unsqueeze(1)).sum(1) + 1
    return {"top1": float((ranks == 1).float().mean()),
            "mrr": float((1.0 / ranks.float()).mean()),
            "r@5": float((ranks <= 5).float().mean()),
            "rows": int(n), "chance_top1": 1.0 / max(n, 1)}


def fit_rotation(x: torch.Tensor, y: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, dict]:
    n = float(x.size(0))
    mx, my = x.mean(0, keepdim=True), y.mean(0, keepdim=True)
    cxy = (x - mx).t() @ (y - my)
    w, rank, sv = orthogonal_procrustes(cxy, cxy.size(0))
    w = w.to(dtype=x.dtype)
    # 证书 rho = Σσ(Σxy) / sqrt(trΣxx·trΣyy)，Σ 是**期望**二阶量（除以 n），
    # Cauchy–Schwarz 给出 rho ≤ 1；等于 1 要求两侧同谱且被正交映射联系。
    cxx = ((x - mx).t() @ (x - mx)) / n
    cyy = ((y - my).t() @ (y - my)) / n
    tr_x = float(torch.diagonal(cxx).clamp_min(0.0).sum())
    tr_y = float(torch.diagonal(cyy).clamp_min(0.0).sum())
    denom = (max(tr_x, 1e-12) * max(tr_y, 1e-12)) ** 0.5
    info = {"rank": int(rank), "sv_sum": float(sv.sum()) / n,
            "rho": float(sv.sum()) / n / denom,
            "sv_head": [float(v) / n for v in sv[:8]],
            "ortho_defect": float((w.t() @ w - torch.eye(w.size(0), dtype=w.dtype)).norm()),
            "fit_rows": int(x.size(0))}
    return w, mx, info


def mixed_rotation(x1: torch.Tensor, y1: torch.Tensor,
                   x2: torch.Tensor, y2: torch.Tensor,
                   kappa: float) -> tuple[torch.Tensor, torch.Tensor, dict]:
    r"""两次编码器快照的矩按 \(\kappa\) 混合后的正交桥。

    模拟在线矩记忆的累积平均：\(\Sigma=(1-\kappa)\Sigma_1+\kappa\Sigma_2\)、
    \(\mu=(1-\kappa)\mu_1+\kappa\mu_2\)，\(\kappa=0\) 是新鲜端、\(\kappa=1\) 是陈旧端。
    两次快照必须评在**同一批行**上（同顺序），否则混合没有意义。
    """
    n1, n2 = float(x1.size(0)), float(y1.size(0))
    m1x, m1y = x1.mean(0, keepdim=True), y1.mean(0, keepdim=True)
    m2x, m2y = x2.mean(0, keepdim=True), y2.mean(0, keepdim=True)
    k = float(kappa)
    cxy = (1.0 - k) * (((x1 - m1x).t() @ (y1 - m1y)) / n1) \
        + k * (((x2 - m2x).t() @ (y2 - m2y)) / n2)
    mu = (1.0 - k) * m1x + k * m2x
    w, rank, sv = orthogonal_procrustes(cxy, cxy.size(0))
    w = w.to(dtype=x1.dtype)
    tr_x = (1.0 - k) * float((x1 - m1x).pow(2).sum(1).mean()) \
        + k * float((x2 - m2x).pow(2).sum(1).mean())
    tr_y = (1.0 - k) * float((y1 - m1y).pow(2).sum(1).mean()) \
        + k * float((y2 - m2y).pow(2).sum(1).mean())
    info = {"kappa": k, "sv_sum": float(sv.sum()),
            "rho": float(sv.sum()) / max((tr_x * tr_y) ** 0.5, 1e-12),
            "ortho_defect": float((w.t() @ w - torch.eye(w.size(0), dtype=w.dtype)).norm())}
    return w, mu, info


def main(argv=None) -> int:
    args = parse_args(argv)
    lex = json.loads(Path(args.lexicon).read_text())
    tok, pad = load_siglip_tokenizer(args.tokenizer or lex["model"])
    text_len = int(lex["text_len"])
    caps = load_captions(args.eval_captions_json)
    enc = encode_ids(tok, pad, caps, text_len)
    lex_ids = torch.tensor(lex["ids"], dtype=torch.long)
    valid = enc != pad
    present, gold, active = concept_labels(enc, valid, lex_ids)
    idx = torch.where(active)[0]
    cols = torch.unique(gold[idx])

    fit = torch.load(args.fit_features_pt, map_location="cpu", weights_only=False)
    ev = torch.load(args.eval_features_pt, map_location="cpu", weights_only=False)
    xf, yf = fit[args.image_key].float(), fit[args.text_key].float()
    xe, ye = ev[args.image_key].float(), ev[args.text_key].float()
    if args.fit_rows and args.fit_rows < xf.size(0):
        g = torch.Generator().manual_seed(int(args.seed))
        sel = torch.randperm(xf.size(0), generator=g)[: int(args.fit_rows)]
        xf, yf = xf[sel], yf[sel]
    else:
        sel = None

    tau = 0.07
    w_anchor = None
    if args.anchor:
        anchor = torch.load(args.anchor, map_location="cpu", weights_only=False)
        w_anchor = anchor["weight"].float()
        tau = float(anchor.get("tau", 0.07))
        if "ids" in anchor and list(map(int, anchor["ids"])) != list(map(int, lex["ids"])):
            raise SystemExit("anchor ids 与词表 ids 顺序不一致")
    elif args.fit_anchor == "none":
        raise SystemExit("--fit-anchor=none 时必须给 --anchor")

    x_mean = xf.mean(0, keepdim=True)
    y_mean = yf.mean(0, keepdim=True)
    rot, rot_mu, rot_info = fit_rotation(xf, yf)
    x_rot = (xe - x_mean) @ rot

    col_mask = torch.full((lex_ids.numel(),), -1e4)
    col_mask[cols] = 0.0
    out = {"protocol": {
        "fit_features": args.fit_features_pt, "eval_features": args.eval_features_pt,
        "captions": args.eval_captions_json, "lexicon": args.lexicon, "anchor": args.anchor,
        "image_key": args.image_key, "text_key": args.text_key,
        "eval_rows": int(enc.size(0)), "active_rows": int(idx.numel()),
        "classes": int(cols.numel()), "fit_rows": int(xf.size(0)),
        "tau": tau, "statistic": "macro = mean per-class accuracy（§2.2.92）"},
        "rotation": rot_info}

    def score(x: torch.Tensor, tag: str) -> dict:
        lg = (core_logits(x, w_anchor, tau) + col_mask)[idx]
        st = macro_stats(lg, gold[idx], cols)
        st["tag"] = tag
        return st

    if w_anchor is not None:
        out["readouts"] = {
            "image_identity": score(xe, "image_identity"),
            "image_centered": score(xe - x_mean, "image_centered"),
            "image_bridge": score(x_rot, "image_bridge"),
            "text_identity": score(ye, "text_identity"),
            "text_centered": score(ye - y_mean, "text_centered"),
        }
    # 等预算重拟合对照（§2.2.103）：同一评测流 fit/hold 划分，锚按接口重拟合。
    # 它把"接口效应"与"锚质量/预算"分开；不改变上面的冻结锚读数。
    if args.fit_anchor != "none":
        seeds = [int(x) for x in str(args.anchor_seeds).split(",") if x.strip()]
        rows = {"text_raw": [], "text_centered": [], "image_raw": [],
                "image_centered": [], "image_bridge": []}
        for sd in seeds:
            g = torch.Generator().manual_seed(int(sd))
            perm = idx[torch.randperm(int(idx.numel()), generator=g)]
            n_fit = max(1, int(round(float(args.anchor_fit_frac) * int(perm.numel()))))
            a_fit, a_hold = perm[:n_fit], perm[n_fit:]
            c_hold = torch.unique(gold[a_hold])
            m = torch.full((lex_ids.numel(),), -1e4)
            m[c_hold] = 0.0
            mu_t = ye[a_fit].mean(0, keepdim=True)
            mu_i = xe[a_fit].mean(0, keepdim=True)

            def _fit(x_fit):
                if args.fit_anchor == "classmean":
                    return class_mean_anchor(x_fit, gold[a_fit], lex_ids.numel())
                return ridge_anchor(x_fit, gold[a_fit], lex_ids.numel(),
                                    args.fit_anchor_lam)[0]

            def _logits(x, w, mu):
                """raw = 保留类偏置；centered = 减掉同一模态的均值（R2）。"""
                if mu is None:
                    if args.fit_anchor == "classmean":
                        return core_logits(x, w, tau)
                    return (x @ w.t()) / tau
                if args.fit_anchor == "classmean":
                    return core_logits(x - mu, w, tau)
                return ((x - mu) @ w.t()) / tau

            def _score(x_hold, w, mu, key):
                st = macro_stats(_logits(x_hold, w, mu) + m, gold[a_hold], c_hold)
                st["seed"] = int(sd)
                rows[key].append(st)

            w_raw = _fit(ye[a_fit])            # 未中心化拟合（保留偏置）
            w_ctr = _fit(ye[a_fit] - mu_t)     # 中心化拟合
            _score(ye[a_hold], w_raw, None, "text_raw")
            _score(ye[a_hold], w_ctr, mu_t, "text_centered")
            _score(xe[a_hold], w_raw, None, "image_raw")
            _score(xe[a_hold], w_ctr, mu_i, "image_centered")
            # 桥输出已在中心化文本坐标里，不能再减一次图像均值。
            _score((xe[a_hold] - x_mean) @ rot, w_ctr, None, "image_bridge")
        summary = {}
        for k, v in rows.items():
            if not v:
                continue
            summary[k] = {
                "x_chance_mean": float(sum(s["x_chance"] for s in v) / len(v)),
                "macro_mean": float(sum(s["macro"] for s in v) / len(v)),
                "x_chance_per_seed": [round(s["x_chance"], 3) for s in v],
                "maxshare_mean": float(sum(s["maxshare"] for s in v) / len(v)),
            }
        out["refit_control"] = {"estimator": args.fit_anchor,
                                "lam": args.fit_anchor_lam,
                                "fit_frac": args.anchor_fit_frac,
                                "seeds": seeds, "readouts": summary}

    # 零假设：打乱配对后重估旋转
    nulls = []
    for r in range(max(1, int(args.null_reps))):
        g = torch.Generator().manual_seed(1000 + r)
        perm = torch.randperm(yf.size(0), generator=g)
        rot_n, _, info_n = fit_rotation(xf, yf[perm])
        st = score((xe - x_mean) @ rot_n, f"null{r}")
        st["rho"] = info_n["rho"]
        nulls.append(st)
    out["null"] = nulls
    # 拟合行数-读数曲线
    curve = []
    if args.curve_rows.strip():
        g = torch.Generator().manual_seed(int(args.seed))
        perm = torch.randperm(xf.size(0), generator=g)
        for n in [int(s) for s in args.curve_rows.split(",") if s.strip()]:
            if n <= 0 or n > xf.size(0):
                continue
            sel = perm[:n]
            rot_n, mx_n, info_n = fit_rotation(xf[sel], yf[sel])
            st = score((xe - mx_n) @ rot_n, f"n{n}")
            st["n"] = n
            st["rho"] = info_n["rho"]
            curve.append(st)
    out["sample_curve"] = curve
    # 快照矩混合曲线：κ 作用在第二个快照上（模拟在线累积平均的陈旧代价）
    mixes = []
    if args.mix_fit_features_pt and args.mix_curve.strip():
        mix = torch.load(args.mix_fit_features_pt, map_location="cpu", weights_only=False)
        x2, y2 = mix[args.image_key].float(), mix[args.text_key].float()
        if x2.size(0) != fit[args.image_key].size(0):
            raise SystemExit("--mix-fit-features-pt 必须与 --fit-features-pt 同批行")
        if sel is not None:
            x2, y2 = x2[sel], y2[sel]
        for kap in [float(v) for v in str(args.mix_curve).split(",") if v.strip()]:
            rot_k, mu_k, info_k = mixed_rotation(xf, yf, x2, y2, kap)
            st = score((xe - mu_k) @ rot_k, f"mix{kap:g}")
            st["kappa"] = kap
            st["rho"] = info_k["rho"]
            st["ortho_defect"] = info_k["ortho_defect"]
            # 与"只换 μ 不换 R"的截距对照分开：中心化本身也受混合影响
            st_center = score(xe - mu_k, f"center{kap:g}")
            st["centered_only_x_chance"] = st_center["x_chance"]
            st["centered_only_maxshare"] = st_center["maxshare"]
            mixes.append(st)
        out["mix_curve"] = mixes
        print("mix:", [(round(m["kappa"], 3), round(m["x_chance"], 2),
                        round(m["maxshare"], 3), round(m["rho"], 3)) for m in mixes])
    # 在线桥 buffer vs 同一 ckpt 的新鲜重估（split-half；只读）
    if args.bridge_split > 0.0 and w_anchor is not None:
        buf = None
        if args.ckpt_bridge_buffers:
            buf = torch.load(args.ckpt_bridge_buffers, map_location="cpu", weights_only=False)
        seeds = [int(v) for v in str(args.bridge_split_seeds).split(",") if v.strip()]
        split_rows = {}
        for sd in seeds:
            g = torch.Generator().manual_seed(int(sd))
            perm = idx[torch.randperm(int(idx.numel()), generator=g)]
            n_fit = max(1, int(round(float(args.bridge_split) * int(perm.numel()))))
            a_fit, a_hold = perm[:n_fit], perm[n_fit:]
            cols_h = torch.unique(gold[a_hold])
            m_h = torch.full((lex_ids.numel(),), -1e4)
            m_h[cols_h] = 0.0
            mx, my = xe[a_fit].mean(0, keepdim=True), ye[a_fit].mean(0, keepdim=True)
            cxy = (xe[a_fit] - mx).t() @ (ye[a_fit] - my)
            rot_f, _, _ = orthogonal_procrustes(cxy, cxy.size(0))
            rot_f = rot_f.to(dtype=xe.dtype)

            def _eval(x: torch.Tensor, tag: str) -> None:
                st = macro_stats((core_logits(x, w_anchor, tau) + m_h)[a_hold],
                                 gold[a_hold], cols_h)
                st["seed"] = int(sd)
                split_rows.setdefault(tag, []).append(st)

            _eval((xe - mx) @ rot_f, "fresh_bridge")
            _eval(xe - mx, "fresh_centered")
            if buf is not None:
                rb = buf["rotation"].to(dtype=xe.dtype)
                mb = buf["mu_x"].to(dtype=xe.dtype)
                _eval((xe - mb) @ rb, "ckpt_bridge")
                _eval(xe - mb, "ckpt_centered")
                out.setdefault("ckpt_bridge_health", {
                    "rows": int(buf["rows"]) if "rows" in buf else None,
                    "solves": int(buf["solves"]) if "solves" in buf else None,
                    "certificate_rho": float(buf["certificate"]) if "certificate" in buf else None,
                    "ortho_defect": float((rb.t() @ rb - torch.eye(rb.size(0),
                                                                dtype=rb.dtype)).norm()),
                })
        out["bridge_split"] = {
            "fit_frac": float(args.bridge_split), "seeds": seeds,
            "readouts": {k: {
                "x_chance_mean": float(sum(s["x_chance"] for s in v) / len(v)),
                "per_seed": [round(s["x_chance"], 3) for s in v],
                "macro_mean": float(sum(s["macro"] for s in v) / len(v)),
                "maxshare_mean": float(sum(s["maxshare"] for s in v) / len(v)),
            } for k, v in split_rows.items()}}
        print("bridge_split:", {k: round(v["x_chance_mean"], 2)
                                for k, v in out["bridge_split"]["readouts"].items()})
    # 无标签配对检索（身份 vs 桥）
    out["retrieval"] = {
        "identity": retrieval(xe - xe.mean(0, keepdim=True), ye - ye.mean(0, keepdim=True)),
        "bridge": retrieval(x_rot - x_rot.mean(0, keepdim=True), ye - ye.mean(0, keepdim=True)),
    }
    # 谱守恒
    s_id = torch.linalg.svdvals(xe - xe.mean(0, keepdim=True))
    s_rot = torch.linalg.svdvals(x_rot - x_rot.mean(0, keepdim=True))
    out["spectrum"] = {"max_abs_diff": float((s_id - s_rot).abs().max()),
                       "sum_identity": float(s_id.sum()), "sum_bridge": float(s_rot.sum())}
    # 配对 bootstrap：桥 − 恒等（同一 held-out 行）
    pred_br = (core_logits(x_rot, w_anchor, tau) + col_mask)[idx].argmax(1)
    pred_id = (core_logits(xe, w_anchor, tau) + col_mask)[idx].argmax(1)
    out["bootstrap_bridge_minus_identity"] = paired_bootstrap(
        pred_br, pred_id, gold[idx], args.bootstrap_reps, args.bootstrap_seed)

    Path(args.output).write_text(json.dumps(out, indent=2, ensure_ascii=False))
    if args.save_bridge:
        # 供下游直接使用：apply(x) = (x - mu) @ R
        torch.save({"weight": rot.detach().cpu(), "mu": rot_mu.detach().cpu(),
                    "tau": float(tau), "fit_rows": int(xf.size(0)),
                    "anchor": str(args.anchor) if args.anchor else None},
                   args.save_bridge)
        print(f"saved bridge {args.save_bridge}")
        print(f"saved bridge {args.save_bridge}")
    print(json.dumps({k: (v if not isinstance(v, dict) else
                          {kk: (round(vv, 4) if isinstance(vv, float) else vv)
                           for kk, vv in v.items() if kk != "tag"})
                      for k, v in out["readouts"].items()}, indent=1, ensure_ascii=False))
    print("null:", [round(n["x_chance"], 2) for n in nulls],
          "bridge_minus_identity:", {k: round(v, 4) if isinstance(v, float) else v
                                     for k, v in out["bootstrap_bridge_minus_identity"].items()})
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
