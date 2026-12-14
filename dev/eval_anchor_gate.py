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
    p.add_argument("--bridge", default=None,
                   help="probe_bridge_readout --save-bridge 保存的 {weight,mu,tau}；"
                        "额外报告 (x−mu)@weight 后的同一锚读数（中心化 + 正交桥接口）")
    p.add_argument("--reference-features-pt", default=None,
                   help="可选：同流参考 ckpt 的特征（如 init/p0h）。对每个读出一并报告"
                        "参考读数与倍数 x_chance_ratio_vs_reference——跨流绝对读数不可比，"
                        "臂间比较应只用同流相对倍数（C362 §9）")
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
    p.add_argument("--class-rsa", action="store_true",
                   help="额外报告跨模态二阶语义结构（图像类均值几何 vs 锚行几何的 "
                        "Spearman + 置换零假设）；默认关闭、输出逐位不变")
    p.add_argument("--rsa-min-rows", type=int, default=2,
                   help="RSA 只用出现次数 ≥ 该值的类")
    p.add_argument("--rsa-permutations", type=int, default=400)
    p.add_argument("--rsa-split-half", action="store_true",
                   help="RSA 额外报类内两半行的 split-half 可靠性（噪声上限）")
    p.add_argument("--rsa-jackknife", action="store_true",
                   help="RSA 额外报留一类刀切 SE 与 CI95（两臂比较时拼保守区间）")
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
        blob = json.loads(raw)
        rows = blob.get("rows")
        if not isinstance(rows, list):
            # 某些导出用 rows 记录行数（整数），实际文本在 captions。
            caps = blob.get("captions")
            if caps is None:
                raise SystemExit(f"{path} 缺少 rows 列表/captions")
            return [c if isinstance(c, str) else c[int(index)] for c in caps]
        return [r["captions"][int(index)] for r in rows]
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


def centered_energy(x: torch.Tensor) -> float:
    """中心化后的平均平方范数 E‖x−μ‖²（§2.2.103 G2c 的能量地板读数）。"""
    xc = x.float() - x.float().mean(0, keepdim=True)
    return float(xc.pow(2).sum(dim=1).mean())


def pr_over_d(x: torch.Tensor) -> float:
    xc = x.float() - x.float().mean(0, keepdim=True)
    lam = torch.linalg.svdvals(xc).pow(2)
    if float(lam.sum()) <= 0:
        return 0.0
    return float(lam.sum().pow(2) / lam.pow(2).sum() / x.size(1))


def spectral_shares(x: torch.Tensor, ks=(1, 3, 10, 50)) -> dict:
    r"""中心化协方差的头部特征值占比 \(s_k=\sum_{i\le k}\lambda_i/\sum_i\lambda_i\)。

    PR/d 是一个标量，无法区分"头部集中"与"整体只剩少数方向"；\(s_1,s_3,s_{10}\)
    定位能量往哪一段走（C362 / DEV §2.2.107 的 G2d/e 判据就基于它们）。
    """
    xc = x.float() - x.float().mean(0, keepdim=True)
    lam = torch.linalg.svdvals(xc).pow(2)
    tot = float(lam.sum())
    if tot <= 0:
        return {f"s{k}": 0.0 for k in ks}
    return {f"s{k}": float(lam[: min(int(k), lam.numel())].sum()) / tot for k in ks}


def _spearman(a: torch.Tensor, b: torch.Tensor) -> float:
    ra = torch.argsort(torch.argsort(a)).double()
    rb = torch.argsort(torch.argsort(b)).double()
    ra = ra - ra.mean()
    rb = rb - rb.mean()
    den = float((ra * ra).sum() * (rb * rb).sum()) ** 0.5
    return float((ra * rb).sum()) / den if den > 0 else 0.0


def class_rsa(z: torch.Tensor, gold: torch.Tensor, active: torch.Tensor,
              w: torch.Tensor, min_rows: int = 2,
              permutations: int = 400, seed: int = 123,
              split_half: bool = False, jackknife: bool = False) -> dict:
    r"""跨模态**二阶**语义结构对照（RSA）：图像类均值几何 vs 锚行几何。

    一阶读数（macro top-1）只问"对不对的类赢"；这里问"词与词的相似结构是否
    在 Z 里同构"。在 centered（减 active 行全局均值）图像特征上取每个类的均值
    \(m_c\)，与锚行 \(w_c\) 各自算类间余弦矩阵，再对**非对角项**做 Spearman
    相关。零假设：把锚行与图像类均值的对应关系整体置换（结构存在但不对应）。

    **正交不变性（本节读数存在的理由）**：RSA 只由内积结构决定，
    \(\langle m_i R, m_j R\rangle=\langle m_i,m_j\rangle\) 对正交 \(R\) 成立，
    因此任何旋转 / 中心化 / 正交桥都**不能**改变它；它是一阶读出（对方向、
    尺度、截距敏感）的互补通道：一阶差距可由接口修复，二阶差距只能由训练信号
    改变。低 RSA 不等于"没有语义"，只表示类均值两两相似度与教师词结构的秩一致
    性弱。

    `split_half=True` 时额外用类内两半行各算一份类均值，报告两者之间的 RSA
    作为**可靠性上限**（噪声衰减：观测值不超过 \(\sqrt{\text{rel}}\)）。

    边界：锚由文本侧拟合，因此这是"图像 Z 是否复现教师词结构"，不是人评语义；
    单流单 ckpt；只覆盖出现 ≥`min_rows` 次的类（split-half 需 ≥2·min_rows）；
    不证明因果或生成收益。
    """
    zc = z.float() - z.float().mean(0, keepdim=True)
    rows = torch.where(active)[0]
    cls, counts = torch.unique(gold[rows], return_counts=True)
    need = 2 * int(min_rows) if split_half else int(min_rows)
    keep = cls[counts >= need] if split_half else cls[counts >= int(min_rows)]
    if int(keep.numel()) < 4:
        return {"valid": False, "reason": "classes_lt_4"}
    means = torch.stack([zc[rows[gold[rows] == c]].mean(0) for c in keep])
    wa = w[keep.long()].float()
    sim_z = _cosine_matrix(means)
    sim_w = _cosine_matrix(wa)
    n = int(keep.numel())
    iu = torch.triu_indices(n, n, offset=1)
    observed = _spearman(sim_z[iu[0], iu[1]], sim_w[iu[0], iu[1]])
    gen = torch.Generator().manual_seed(int(seed))
    null = []
    for _ in range(int(permutations)):
        p = torch.randperm(n, generator=gen)
        null.append(_spearman(sim_z[iu[0], iu[1]], sim_w[p][:, p][iu[0], iu[1]]))
    null_t = torch.tensor(null)
    out = {
        "valid": True, "classes": n, "pairs": int(iu.size(1)),
        "spearman": observed,
        "null_mean": float(null_t.mean()),
        "null_p95": float(null_t.quantile(0.95)),
        "p_one_sided": float((null_t >= observed).float().mean()),
        "permutations": int(permutations),
        "rsa_orthogonal_invariant": True,
    }
    if split_half:
        g2 = torch.Generator().manual_seed(int(seed) + 11)
        halves = [[], []]
        for c in keep.tolist():
            idx = rows[gold[rows] == c]
            perm = idx[torch.randperm(len(idx), generator=g2)]
            halves[0].append(perm[: len(idx) // 2])
            halves[1].append(perm[len(idx) // 2:])
        half_sim = []
        for h in halves:
            m_h = torch.stack([zc[i].mean(0) for i in h])
            half_sim.append(_cosine_matrix(m_h))
        rel = _spearman(half_sim[0][iu[0], iu[1]], half_sim[1][iu[0], iu[1]])
        out["split_half_reliability"] = rel
        out["attenuation_corrected"] = (observed / rel ** 0.5) if rel > 0 else None
    if jackknife:
        # 留一类刀切：RSA 是整体秩相关，不能对"对"做 iid bootstrap（对之间共享类）；
        # 留一类重算给出确定性的 SE，用于两臂比较时拼保守区间（忽略配对相关）。
        vals = []
        for drop in range(n):
            sel = [i for i in range(n) if i != drop]
            sz = sim_z[sel][:, sel]
            sw = sim_w[sel][:, sel]
            m = len(sel)
            ii = torch.triu_indices(m, m, offset=1)
            vals.append(_spearman(sz[ii[0], ii[1]], sw[ii[0], ii[1]]))
        v = torch.tensor(vals)
        se = float((((n - 1) / n) * ((v - v.mean()) ** 2).sum()).sqrt())
        out["jackknife_se"] = se
        out["jackknife_ci95"] = [observed - 1.96 * se, observed + 1.96 * se]
        out["jackknife_reps"] = n
    return out


def _cosine_matrix(x: torch.Tensor) -> torch.Tensor:
    xn = F.normalize(x.float(), dim=1)
    return xn @ xn.t()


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
            "spectral_shares_image_active": spectral_shares(z[act]),
            "centered_energy_image_active": centered_energy(z[act]),
        },
        "anchors": {},
    }

    zr = None
    if args.reference_features_pt:
        rf = torch.load(args.reference_features_pt, map_location="cpu", weights_only=False)
        if args.features_key not in rf:
            raise SystemExit(f"参考特征缺少键 {args.features_key}")
        zr = rf[args.features_key].float()[:n]
        if zr.size(0) != z.size(0):
            raise SystemExit("参考特征行数与特征文件不一致")
        out["protocol"]["reference_features_pt"] = str(args.reference_features_pt)
        out["protocol"]["reference_features_sha256"] = _sha(args.reference_features_pt)

    z_bridge = None
    if args.bridge:
        blob = torch.load(args.bridge, map_location="cpu", weights_only=False)
        rb = blob["weight"].float()
        mb = blob.get("mu")
        mb = mb.float() if mb is not None else torch.zeros(1, z.size(1))
        if rb.size(0) != z.size(1):
            raise SystemExit(f"桥维度 {rb.size(0)} != 特征维度 {z.size(1)}")
        z_bridge = (z - mb) @ rb
        out["bridge"] = {
            "path": str(args.bridge), "sha256": _sha(args.bridge),
            "fit_rows": int(blob.get("fit_rows", 0) or 0),
            "ortho_defect": float((rb.t() @ rb - torch.eye(rb.size(0))).norm()),
            "apply": "(x - mu) @ weight；不再减 pool 均值",
        }

    for spec in [s for s in args.anchors.split(",") if s]:
        name, path = spec.split("=", 1)
        w, tau = load_anchor(path, lex_ids)

        def _ref_readout(x: torch.Tensor) -> float:
            return macro_micro(readout(x, w, tau, cols, n_classes),
                               gold[hold], cols)["macro"] / chance

        pred = readout(z[hold], w, tau, cols, n_classes)
        res = macro_micro(pred, gold[hold], cols)
        _hold_gold = gold[hold]
        _present = torch.unique(_hold_gold)
        _hit = torch.bincount(pred[pred == _hold_gold], minlength=n_classes)
        res.update({
            "anchor": path, "anchor_sha256": _sha(path), "tau": tau,
            "x_chance": res["macro"] / chance,
            "max_share": float(torch.bincount(pred, minlength=n_classes)
                               .float().max() / pred.numel()),
            # C378/DEV §2.2.114 G2：至少命中一次的 hold-out gold 类占比。
            "coverage": float((_hit[_present] > 0).float().mean())
            if int(_present.numel()) else 0.0,
        })
        if zr is not None:
            res["x_chance_reference"] = _ref_readout(zr[hold])
            res["x_chance_ratio_vs_reference"] = res["x_chance"] / max(
                float(res["x_chance_reference"]), 1e-12)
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
            if zr is not None:
                mu_ref = zr[pool].float().mean(0, keepdim=True)
                res_c["x_chance_reference"] = _ref_readout(zr[hold] - mu_ref)
                res_c["x_chance_ratio_vs_reference"] = res_c["x_chance"] / max(
                    float(res_c["x_chance_reference"]), 1e-12)
            out["anchors"][f"{name}__centered"] = res_c
            preds[f"{name}__centered"] = pred_c
        if z_bridge is not None:
            pred_b = readout(z_bridge[hold], w, tau, cols, n_classes)
            res_b = macro_micro(pred_b, gold[hold], cols)
            res_b.update({
                "anchor": path, "anchor_sha256": _sha(path), "tau": tau,
                "x_chance": res_b["macro"] / chance,
                "max_share": float(torch.bincount(pred_b, minlength=n_classes)
                                   .float().max() / pred_b.numel()),
                "bridged_by": str(args.bridge),
            })
            if zr is not None:
                res_b["x_chance_reference"] = _ref_readout(((zr - mb) @ rb)[hold])
                res_b["x_chance_ratio_vs_reference"] = res_b["x_chance"] / max(
                    float(res_b["x_chance_reference"]), 1e-12)
            out["anchors"][f"{name}__bridge"] = res_b
            preds[f"{name}__bridge"] = pred_b
        if args.class_rsa:
            out["anchors"][f"{name}__rsa"] = class_rsa(
                z, gold, active, w, min_rows=args.rsa_min_rows,
                permutations=args.rsa_permutations, seed=args.seed,
                split_half=args.rsa_split_half, jackknife=args.rsa_jackknife)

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
