"""跨模态语义迁移证书：恒等坐标 vs 无标签配对线性映射（只读、CPU、参数化）。

**为什么需要这个证书。** 词级 CE 的微平均准确率会被类先验抬高（DEV §2.2.91 L1–L3），
不能作为语义对齐证据。本工具测的是更强的量：

1. **恒等坐标迁移**：文本侧拟合的类锚直接读图像侧特征，宏准确率相对机会的倍数；
2. **无标签映射后迁移**：只用配对样本（不用任何词标签）在 train 行上拟合
   ``image -> text`` 的岭回归映射，再用同一个文本类锚读映射后的图像特征。

第 2 项是"Z 已在同一语义坐标、只差一个可估线性变换"的证书；恒等坐标接近机会
而映射后显著高于机会，说明跨模态语义信息在 Z 中存在，缺的是线性坐标而不是信息。

词标签只用于**拟合类锚和评测**，绝不参与映射拟合。无默认 run：特征 pt、标签 json
全部由参数给出。

用法::

    python dev/certify_crossmodal_transfer.py \
        --features experiments/<run>/raw/features/arm_s100.pt \
        --labels experiments/<...>/raw/probe/labels512.json \
        --image-key image_final_mean --text-key text_final_mean --output out.json
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import sys
from pathlib import Path

import torch

_CEILING = importlib.util.spec_from_file_location(
    "audit_semantic_label_ceiling",
    Path(__file__).resolve().parent / "audit_semantic_label_ceiling.py")
_CEILING_MOD = importlib.util.module_from_spec(_CEILING)
_CEILING.loader.exec_module(_CEILING_MOD)
ceiling_load_tokenizer = _CEILING_MOD._load_tokenizer
ceiling_make_labels = _CEILING_MOD.make_labels


def class_mean_anchor(x: torch.Tensor, y: torch.Tensor, n_classes: int) -> torch.Tensor:
    """逐类均值行；无该类训练行时用全局均值（余弦读出对公共分量不敏感）。"""
    g = x.mean(0)
    w = g.unsqueeze(0).repeat(n_classes, 1)
    for c in range(n_classes):
        m = y == c
        if int(m.sum()) > 0:
            w[c] = x[m].mean(0)
    return w


def _cos_logits(x: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
    x = torch.nn.functional.normalize(x, dim=1)
    w = torch.nn.functional.normalize(w, dim=1)
    return x @ w.t()


def _macro(pred: torch.Tensor, gold: torch.Tensor, cols: torch.Tensor) -> float:
    vals = []
    for c in cols.tolist():
        m = gold == c
        if int(m.sum()) > 0:
            vals.append(float((pred[m] == c).float().mean()))
    return float(sum(vals) / max(len(vals), 1))


def ridge_fit(src: torch.Tensor, dst: torch.Tensor, lam: float) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """``dst ≈ (src - mu_s) M + mu_d`` 的岭回归解（只做一阶统计，不用标签）。"""
    mu_s = src.mean(0, keepdim=True)
    mu_d = dst.mean(0, keepdim=True)
    a = src - mu_s
    b = dst - mu_d
    g = a.t() @ a
    lam_abs = float(lam) * float(torch.diagonal(g).mean())
    m = torch.linalg.solve(g + lam_abs * torch.eye(g.size(0), dtype=g.dtype), a.t() @ b)
    return m, mu_s, mu_d


def evaluate(
    image: torch.Tensor,
    text: torch.Tensor,
    gold: torch.Tensor,
    train_idx: torch.Tensor,
    eval_idx: torch.Tensor,
    n_classes: int,
    lams: list[float],
    fixed_lam: float = 0.01,
) -> dict:
    anchor = class_mean_anchor(text[train_idx], gold[train_idx], n_classes)
    cols = torch.unique(gold[eval_idx])
    mask = torch.full((n_classes,), -1e4)
    mask[cols] = 0.0
    chance = 1.0 / float(len(cols))

    def _score(feat: torch.Tensor) -> dict:
        u = _cos_logits(feat[eval_idx], anchor) + mask
        pred = u.argmax(1)
        g = gold[eval_idx]
        return {
            "macro": _macro(pred, g, cols),
            "micro": float((pred == g).float().mean()),
            "pred_max_share": float(torch.bincount(
                pred, minlength=n_classes).float().max() / pred.numel()),
        }

    out = {"identity": _score(image), "mapped": {}, "chance_macro": chance,
           "eval_rows": int(eval_idx.numel()), "eval_classes": int(len(cols))}
    out["identity"]["x_chance"] = out["identity"]["macro"] / chance
    # 主判据：固定 λ，不看评测集；扫描仅作敏感性参考。
    m, mu_s, mu_d = ridge_fit(image[train_idx], text[train_idx], fixed_lam)
    mapped = (image - mu_s) @ m + mu_d
    primary = _score(mapped)
    primary["x_chance"] = primary["macro"] / chance
    primary["lambda"] = fixed_lam
    out["mapped_primary"] = primary
    best = None
    for lam in lams:
        m, mu_s, mu_d = ridge_fit(image[train_idx], text[train_idx], lam)
        mapped = (image - mu_s) @ m + mu_d
        s = _score(mapped)
        s["x_chance"] = s["macro"] / chance
        out["mapped"][f"{lam:g}"] = s
        if best is None or s["macro"] > best[1]["macro"]:
            best = (lam, s)
    out["mapped_sweep_best"] = {"lambda": best[0], **best[1],
                                "note": "λ 在评测集上选取，有乐观偏差，只作敏感性参考"}
    out["mapped_vs_identity"] = {
        "macro_gain": primary["macro"] - out["identity"]["macro"],
        "ratio": (primary["macro"] / out["identity"]["macro"]
                  if out["identity"]["macro"] > 0 else float("inf")),
    }
    return out


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--features", nargs="+", required=True,
                    help="一个或多个特征 pt（每个文件一条记录）")
    ap.add_argument("--labels", default=None,
                    help="含 gold/active/train_idx/eval_idx 的标签 json；无 eval_idx 时用 val+test")
    ap.add_argument("--eval-pt", default=None,
                    help="替代 --labels：含 captions 的 eval blob（dev/export_eval_set.py 产物）")
    ap.add_argument("--lexicon", default=None,
                    help="与 --eval-pt 配套：视觉词表 json（含 words/ids/model/tokenizer）")
    ap.add_argument("--holdout-frac", type=float, default=0.25,
                    help="--eval-pt 模式下 held-out 行占比（其余行拟合映射与类锚）")
    ap.add_argument("--seed", type=int, default=123, help="--eval-pt 模式下的行置换种子")
    ap.add_argument("--tokenizer", default=None,
                    help="覆盖词表记录的 tokenizer 路径或 HF id")
    ap.add_argument("--image-key", default="image_final_mean")
    ap.add_argument("--text-key", default="text_final_mean")
    ap.add_argument("--lam", type=float, default=0.01,
                    help="主判据使用的固定岭系数（不在评测集上选，避免乐观偏差）")
    ap.add_argument("--lams", default="0.001,0.003,0.01,0.03,0.1,0.3,1.0",
                    help="诊断用扫描；其 best 只在 λ 固定结果旁作敏感性参考")
    ap.add_argument("--eval-split", default="val+test",
                    help="val+test|val|test|all-active（评测行来源）")
    ap.add_argument("--output", default=None)
    args = ap.parse_args(argv)

    if args.labels:
        lab = json.loads(Path(args.labels).read_text())
        gold = torch.tensor(lab["gold"], dtype=torch.long)
        active = torch.tensor(lab["active"], dtype=torch.bool)
        if "train_idx" not in lab:
            raise SystemExit("标签 json 缺少 train_idx")
        train_idx = torch.tensor(lab["train_idx"], dtype=torch.long)
        n_classes = len(lab["ids"])
    elif args.eval_pt and args.lexicon:
        blob = torch.load(args.eval_pt, map_location="cpu", weights_only=False)
        caps = list(blob.get("captions") or [])
        if not caps:
            raise SystemExit("--eval-pt 内没有 captions，无法生成词标签")
        lexicon = json.loads(Path(args.lexicon).read_text())
        tok = ceiling_load_tokenizer(lexicon, args.tokenizer)
        n_rows = int(blob["images"].size(0)) if "images" in blob else len(caps)
        gold = ceiling_make_labels(caps[:n_rows], tok, lexicon["ids"])
        active = gold >= 0
        n_classes = len(lexicon["ids"])
        ids = torch.where(active)[0]
        perm = ids[torch.randperm(len(ids),
                                 generator=torch.Generator().manual_seed(args.seed))]
        n_hold = max(1, int(round(float(args.holdout_frac) * len(perm))))
        train_idx = perm[n_hold:]
        lab = {"train_idx": train_idx.tolist(),
               "val_idx": perm[:n_hold].tolist(), "test_idx": []}
        args.eval_split = "val"
    else:
        raise SystemExit("需要 --labels，或 --eval-pt 与 --lexicon 同时给出")
    if args.eval_split == "val":
        eval_idx = torch.tensor(lab["val_idx"], dtype=torch.long)
    elif args.eval_split == "test":
        eval_idx = torch.tensor(lab["test_idx"], dtype=torch.long)
    elif args.eval_split == "all-active":
        eval_idx = torch.where(active)[0]
    else:
        if "val_idx" not in lab or "test_idx" not in lab:
            raise SystemExit("标签 json 缺少 val_idx/test_idx")
        eval_idx = torch.cat([torch.tensor(lab["val_idx"], dtype=torch.long),
                              torch.tensor(lab["test_idx"], dtype=torch.long)])
    # 只在有 gold 的行上评测，且 train 行不得进入 eval 行。
    eval_idx = eval_idx[active[eval_idx]]
    train_idx = train_idx[active[train_idx]]
    lams = [float(s) for s in args.lams.split(",") if s]

    out = {"protocol": {"labels": args.labels, "eval_split": args.eval_split,
                        "image_key": args.image_key, "text_key": args.text_key,
                        "train_rows": int(train_idx.numel()),
                        "eval_rows": int(eval_idx.numel()),
                        "statistic": "macro = mean per-class accuracy (prior-free)"},
           "arms": {}}
    for path in args.features:
        blob = torch.load(path, map_location="cpu", weights_only=False)
        if args.image_key not in blob or args.text_key not in blob:
            raise SystemExit(f"{path} 缺少 {args.image_key}/{args.text_key}")
        n = min(blob[args.image_key].size(0), gold.numel())
        res = evaluate(blob[args.image_key].float()[:n], blob[args.text_key].float()[:n],
                       gold[:n], train_idx[train_idx < n],
                       eval_idx[eval_idx < n], n_classes, lams, args.lam)
        out["arms"][Path(path).parent.parent.parent.name + "/" + Path(path).stem] = res

    text = json.dumps(out, ensure_ascii=False, indent=1)
    print(text)
    if args.output:
        Path(args.output).write_text(text)
    return 0


if __name__ == "__main__":
    sys.exit(main())
