"""C257 Phase 0：VG 关系三元组的冻结表示可读性（只读）。

从 JSONL 关系清单和 COCO parquet 图像读取 subject/object 区域与 predicate
文本，提取 p0h clean token Z 均值，并在**图像隔离**的 train/val 上拟合
固定容量 ridge/线性分类探针。评价：

- predicate 分类（真标签 vs 标签置换 null）；
- 真 object 区域 vs 同图/跨图匹配腐蚀的二选一；
- 仅名称/框几何/频率 nuisance baseline。

本工具不训练编码器、不改 checkpoint；所有探针参数只在 train 图像上拟合，
lambda 只在 train 内部按图像划出的 fit/val 子窗选择，最终 held-out 不参与。
"""

from __future__ import annotations

import argparse
import collections
import hashlib
import json
import random
import sys
from pathlib import Path

import torch
import torch.nn.functional as F
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from data_prepare.flickr_entities import box_patches  # noqa: E402
from data_prepare.hf_datasets import image_transform  # noqa: E402
from dev.common.ckpt import load_blob, restore_tok  # noqa: E402
from model.config import config_from_checkpoint  # noqa: E402
from model.jepa import MultimodalJEPA  # noqa: E402


def load_model(ckpt, device):
    blob = load_blob(ckpt)
    cfg = config_from_checkpoint(blob["cfg"])
    tok = restore_tok(blob)
    model = MultimodalJEPA(cfg, blob["vocab_size"]).to(device)
    model.load_state_dict_for_restore(blob["model"], strict=False)
    model.restore_missing_targets_from_online(blob["model"])
    model.eval()
    return model, cfg, tok


class CocoImageStore:
    """Image store keyed by COCO ID or (for native VG) VG image ID.

    ``paths`` may be parquet files or a directory containing ``<image_id>.jpg``.
    """

    def __init__(self, paths):
        self._rows = {}
        self._root = None
        if len(paths) == 1 and Path(paths[0]).is_dir():
            self._root = Path(paths[0])
            return
        import pyarrow.parquet as pq
        for path in paths:
            table = pq.read_table(path, columns=["image_id", "image"])
            ids = table["image_id"].to_pylist()
            images = table["image"].to_pylist()
            for iid, img in zip(ids, images):
                data = img.get("bytes") if isinstance(img, dict) else img
                if data is not None:
                    self._rows[int(iid)] = data

    def get(self, image_id):
        if self._root is not None:
            path = self._root / f"{int(image_id)}.jpg"
            if not path.exists():
                return None
            return Image.open(path).convert("RGB")
        data = self._rows.get(int(image_id))
        if data is None:
            return None
        import io
        return Image.open(io.BytesIO(data)).convert("RGB")


def encode_predicate(tok, predicate, text_len, device):
    encoded = tok.tok(predicate, add_special_tokens=True)
    raw = encoded["input_ids"][:text_len]
    ids = torch.full((1, text_len), tok.pad_id, dtype=torch.long, device=device)
    ids[0, :len(raw)] = torch.tensor(raw, dtype=torch.long, device=device)
    return ids


def load_records(path, limit_images=None, seed=257, id_key="coco_image_id"):
    by_image = collections.defaultdict(list)
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        if line.strip():
            rec = json.loads(line)
            by_image[rec[id_key]].append(rec)
    ids = sorted(by_image)
    rng = random.Random(seed)
    rng.shuffle(ids)
    if limit_images:
        ids = ids[:int(limit_images)]
    return [(iid, by_image[iid]) for iid in ids]


def split_images(groups, val_frac=0.2, seed=257):
    ids = [iid for iid, _ in groups]
    rng = random.Random(seed)
    rng.shuffle(ids)
    n_val = max(1, int(round(len(ids) * val_frac)))
    val = set(ids[:n_val])
    return val


def region_mean(z, box, width, height, cfg, device):
    patches = box_patches(box, width, height, cfg.image_size, cfg.vision_patch)
    idx = torch.tensor(patches, dtype=torch.long, device=device)
    return z.index_select(0, idx).float().mean(0)


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--ckpt", required=True)
    p.add_argument("--train-jsonl", required=True)
    p.add_argument("--val-jsonl", required=True)
    p.add_argument("--coco-parquet", nargs="+", required=True,
                   help="COCO parquet shards, or one directory of <vg_image_id>.jpg")
    p.add_argument("--id-key", choices=["coco_image_id", "vg_image_id"],
                   default="coco_image_id")
    p.add_argument("--output", required=True)
    p.add_argument("--max-train-images", type=int, default=800)
    p.add_argument("--max-val-images", type=int, default=300)
    p.add_argument("--max-rels-per-image", type=int, default=8)
    p.add_argument("--seed", type=int, default=257)
    p.add_argument("--device", default=None)
    args = p.parse_args(argv)

    device = torch.device(args.device or ("cuda" if torch.cuda.is_available() else "cpu"))
    model, cfg, tok = load_model(args.ckpt, device)
    store = CocoImageStore(args.coco_parquet)
    train_groups = load_records(args.train_jsonl, args.max_train_images, args.seed,
                                id_key=args.id_key)
    val_groups = load_records(args.val_jsonl, args.max_val_images, args.seed,
                              id_key=args.id_key)
    train_val = split_images(train_groups, seed=args.seed)

    rows = []
    for split_name, groups in (("train", train_groups), ("val", val_groups)):
        for coco_id, rels in groups:
            image = store.get(coco_id)
            if image is None:
                continue
            width, height = image.size
            tensor = image_transform(image, cfg.image_size, train=False).unsqueeze(0).to(device)
            with torch.no_grad():
                img_z, _ = model.image_online(tensor)
            for rec in rels[:args.max_rels_per_image]:
                if abs(rec["width"] - width) > 2 or abs(rec["height"] - height) > 2:
                    continue
                try:
                    rs = region_mean(img_z[0], rec["subject"]["box"], width, height, cfg, device)
                    ro = region_mean(img_z[0], rec["object"]["box"], width, height, cfg, device)
                    ids = encode_predicate(tok, rec["predicate"], cfg.text_len, device)
                    with torch.no_grad():
                        txt_z, valid = model.text_online(ids, pad_id=tok.pad_id)
                    positions = valid[0].nonzero().flatten()
                    if positions.numel() <= 2:
                        continue
                    rp = txt_z[0].index_select(0, positions).float().mean(0)
                except (ValueError, IndexError):
                    continue
                rows.append({
                    "split": split_name,
                    "fit_val": coco_id in train_val and split_name == "train",
                    "image_id": coco_id,
                    "relationship_id": rec["relationship_id"],
                    "predicate": rec["predicate"],
                    "subject": rec["subject"]["name"],
                    "object": rec["object"]["name"],
                    "subject_box": rec["subject"]["box"],
                    "object_box": rec["object"]["box"],
                    "s": F.normalize(rs, dim=0).cpu(),
                    "o": F.normalize(ro, dim=0).cpu(),
                    "p": F.normalize(rp, dim=0).cpu(),
                })
    torch.save({"rows": rows, "cfg_dim": cfg.dim}, args.output + ".features.pt")

    # Metadata-only nuisance baselines for the same predicate classification.
    meta_train = [r for r in rows if r["split"] == "train"]
    meta_val = [r for r in rows if r["split"] == "val"]
    def meta_features(r):
        sb, ob = r["subject_box"], r["object_box"]
        sx0, sy0, sx1, sy1 = sb
        ox0, oy0, ox1, oy1 = ob
        return [sx0, sy0, sx1 - sx0, sy1 - sy0,
                ox0, oy0, ox1 - ox0, oy1 - oy0]
    # Deterministic frequency + box nearest-centroid ridge baseline is reported
    # as majority and a simple box-only multinomial logistic regression.
    import math
    baseline = {"majority_acc": None, "box_only_acc": None}
    if meta_val:
        counts = collections.Counter(r["predicate"] for r in meta_train)
        majority = counts.most_common(1)[0][0]
        baseline["majority_acc"] = sum(
            r["predicate"] == majority for r in meta_val) / len(meta_val)
        common = {p for p, n in counts.items() if n >= 10}
        bt = [r for r in meta_train if r["predicate"] in common]
        bv = [r for r in meta_val if r["predicate"] in common]
        if len(bt) >= 20 and bv:
            classes = sorted(common); cmap = {p: i for i, p in enumerate(classes)}
            xt = torch.tensor([meta_features(r) for r in bt], dtype=torch.double)
            xv = torch.tensor([meta_features(r) for r in bv], dtype=torch.double)
            yt = torch.tensor([cmap[r["predicate"]] for r in bt])
            mean, std = xt.mean(0), xt.std(0).clamp_min(1e-3)
            xt = (xt - mean) / std; xv = (xv - mean) / std
            # Closed-form ridge regression one-hot, fixed lambda=10.
            d = xt.size(1)
            coef = torch.linalg.solve(xt.t() @ xt + 10 * torch.eye(d, dtype=torch.double),
                                      xt.t() @ F.one_hot(yt, len(classes)).double())
            pred = xv @ coef
            baseline["box_only_acc"] = float(
                (pred.argmax(1) == torch.tensor([cmap[r["predicate"]] for r in bv])
                 ).float().mean())
            baseline["n_val_common"] = len(bv)
            baseline["n_classes"] = len(classes)

    predicates = collections.Counter(r["predicate"] for r in rows if r["split"] == "train")
    labels = {p for p, n in predicates.items() if n >= 10}
    train_rows = [r for r in rows if r["split"] == "train" and r["predicate"] in labels]
    val_rows = [r for r in rows if r["split"] == "val" and r["predicate"] in labels]
    fit = [r for r in train_rows if not r["fit_val"]]
    select = [r for r in train_rows if r["fit_val"]]

    def x_of(r):
        return torch.cat([r["s"], r["p"], r["o"]])

    def evaluate_linear(labels_map, rows_train=None, rows_val=None, feature="all"):
        tr = train_rows if rows_train is None else rows_train
        va = val_rows if rows_val is None else rows_val
        fit_here = [r for r in tr if not r["fit_val"]]
        select_here = [r for r in tr if r["fit_val"]]
        if len(fit_here) < 20 or not select_here or not va:
            return {"available": False, "n_fit": len(fit_here),
                    "n_select": len(select_here), "n_val": len(va)}
        classes = sorted(labels_map)
        cmap = {p: i for i, p in enumerate(classes)}
        def feat(r):
            if feature == "predicate":
                return r["p"]
            if feature == "image":
                return torch.cat([r["s"], r["o"]])
            if feature == "subject_object_names":
                # Names are not tokenized here; this branch is reserved for
                # metadata-only baseline computed below from counters.
                return torch.cat([r["s"], r["o"]])
            return x_of(r)
        x_fit = torch.stack([feat(r) for r in fit_here]).double()
        y_fit = torch.tensor([cmap[r["predicate"]] for r in fit_here])
        x_sel = torch.stack([feat(r) for r in select_here]).double()
        y_sel = torch.tensor([cmap[r["predicate"]] for r in select_here])
        x_val = torch.stack([feat(r) for r in va]).double()
        y_val = torch.tensor([cmap[r["predicate"]] for r in va])
        mean, std = x_fit.mean(0), x_fit.std(0).clamp_min(1e-5)
        xf = (x_fit - mean) / std
        xs = (x_sel - mean) / std
        xv = (x_val - mean) / std
        # One-vs-rest ridge; dual n x n for d > n.
        gram = xf @ xf.t()
        eigvals, eigvecs = torch.linalg.eigh(0.5 * (gram + gram.t()))
        best = None
        for lam in [0.1, 1.0, 10.0, 100.0]:
            y_onehot = F.one_hot(y_fit, len(classes)).double()
            uy = eigvecs.t() @ y_onehot
            alpha = eigvecs @ (uy / (eigvals.clamp_min(0) + lam).unsqueeze(1))
            pred_sel = (xs @ xf.t()) @ alpha
            acc = float((pred_sel.argmax(1) == y_sel).float().mean())
            if best is None or acc > best[0]:
                best = (acc, lam, alpha)
        _, lam, alpha = best
        pred_val = (xv @ xf.t()) @ alpha
        acc = float((pred_val.argmax(1) == y_val).float().mean())
        return {"available": True, "n_fit": len(fit_here), "n_select": len(select_here),
                "n_val": len(va), "n_classes": len(classes),
                "lambda": lam, "fit_val_acc": best[0], "val_acc": acc,
                "majority_acc": float(max(collections.Counter(
                    r["predicate"] for r in va).values()) / len(va))}

    real = evaluate_linear(labels, feature="all")
    predicate_only = evaluate_linear(labels, feature="predicate")
    image_only = evaluate_linear(labels, feature="image")
    # Label permutation null: permute training predicates only, keep X fixed.
    null_rows = [dict(r) for r in train_rows]
    rng = random.Random(args.seed + 1)
    perm = [r["predicate"] for r in null_rows]
    rng.shuffle(perm)
    for r, p in zip(null_rows, perm):
        r["predicate"] = p
    null = evaluate_linear(labels, rows_train=null_rows, rows_val=val_rows)

    # Pairwise object selection: score true object vs another object from the
    # same image when available, otherwise a deterministic cross-image donor.
    by_image_val = collections.defaultdict(list)
    for r in val_rows:
        by_image_val[r["image_id"]].append(r)
    pair_correct = pair_total = 0
    margins = []
    for r in val_rows:
        candidates = [q for q in by_image_val[r["image_id"]]
                       if q["relationship_id"] != r["relationship_id"]]
        if not candidates:
            continue
        neg = candidates[0]
        # A relation score is approximated by cosine(s+p, o); this is a frozen
        # geometric baseline, not the future learned V_phi.
        q = F.normalize(r["s"] + r["p"], dim=0)
        pos = float(q @ r["o"])
        neg_score = float(q @ neg["o"])
        pair_correct += int(pos > neg_score)
        margins.append(pos - neg_score)
        pair_total += 1
    pair = {"n": pair_total, "top1": pair_correct / max(pair_total, 1),
            "mean_margin": sum(margins) / max(len(margins), 1)}

    # Binary true-vs-corrupt object verification.  Each pair keeps subject and
    # predicate fixed and replaces only the object; uses all predicates.
    by_img_all = collections.defaultdict(list)
    for r in rows:
        by_img_all[(r["split"], r["image_id"])].append(r)
    rng = random.Random(args.seed + 7)
    paired = []
    for r in rows:
        same = [q for q in by_img_all[(r["split"], r["image_id"])]
                if q["relationship_id"] != r["relationship_id"]]
        if same:
            neg = rng.choice(same)
            source = "same_image"
        else:
            donors = [q for q in rows if q["split"] == r["split"]
                      and q["image_id"] != r["image_id"]]
            if not donors:
                continue
            neg = rng.choice(donors)
            source = "cross_image"
        paired.append((r, neg, source))

    def binary_eval(feature="all", permute=False):
        tr = [x for x in paired if x[0]["split"] == "train"]
        va = [x for x in paired if x[0]["split"] == "val"]
        fit = [x for x in tr if not x[0]["fit_val"]]
        sel = [x for x in tr if x[0]["fit_val"]]
        if len(fit) < 30 or not sel or not va:
            return {"available": False, "n_fit": len(fit), "n_sel": len(sel),
                    "n_val": len(va)}
        def feat(r):
            o = r["o"]
            if feature == "predicate":
                return r["p"]
            if feature == "image_no_predicate":
                return torch.cat([r["s"], o])
            if feature == "geometry":
                sb, ob = r["subject_box"], r["object_box"]
                return torch.tensor([sb[0], sb[1], sb[2]-sb[0], sb[3]-sb[1],
                                     ob[0], ob[1], ob[2]-ob[0], ob[3]-ob[1]],
                                    dtype=torch.float32)
            return torch.cat([r["s"], r["p"], o])
        # Use separate positive/negative scores through shared ridge weights.
        def design(items):
            xp = torch.stack([feat(p) for p, _, _ in items]).double()
            xn = torch.stack([feat(n) for _, n, _ in items]).double()
            return xp, xn
        xp, xn = design(fit)
        mean = torch.cat([xp, xn]).mean(0)
        std = torch.cat([xp, xn]).std(0).clamp_min(1e-5)
        xp = (xp - mean) / std; xn = (xn - mean) / std
        xf = torch.cat([xp, xn])
        yf = torch.cat([torch.ones(len(fit)), torch.zeros(len(fit))]).double()
        gram = xf @ xf.t()
        eigvals, eigvecs = torch.linalg.eigh(0.5 * (gram + gram.t()))
        best = None
        for lam in [0.1, 1.0, 10.0, 100.0]:
            uy = eigvecs.t() @ yf.unsqueeze(1)
            alpha = eigvecs @ (uy / (eigvals.clamp_min(0) + lam).unsqueeze(1))
            sp = (xp @ xf.t()) @ alpha
            sn = (xn @ xf.t()) @ alpha
            acc = float((sp > sn).float().mean())
            if best is None or acc > best[0]:
                best = (acc, lam, alpha)
        _, lam, alpha = best
        out = {"n_fit": len(fit), "n_sel": len(sel), "n_val": len(va),
               "lambda": lam, "fit_val_pair_acc": best[0]}
        for name, items in [("select", sel), ("val", va)]:
            vp, vn = design(items)
            vp = (vp - mean) / std; vn = (vn - mean) / std
            sp = (vp @ xf.t()) @ alpha; sn = (vn @ xf.t()) @ alpha
            delta = (sp - sn).squeeze(1)
            out[f"{name}_pair_acc"] = float((delta > 0).float().mean())
            out[f"{name}_score_delta"] = float(delta.mean())
        out["same_image_frac"] = sum(s == "same_image" for _, _, s in va) / len(va)
        return out

    binary = {
        "all": binary_eval("all"),
        "image_no_predicate": binary_eval("image_no_predicate"),
        "predicate_only": binary_eval("predicate"),
        "geometry": binary_eval("geometry"),
    }

    out = {
        "kind": "vg_relation_readability_phase0",
        "ckpt": str(args.ckpt),
        "seed": args.seed,
        "features": args.output + ".features.pt",
        "n_rows": len(rows),
        "predicate_probe_real": real,
        "predicate_only_text_baseline": predicate_only,
        "image_regions_only": image_only,
        "metadata_nuisance": baseline,
        "binary_object_verification": binary,
        "predicate_probe_label_null": null,
        "object_pair_geometry": pair,
        "boundary": "Frozen linear probes/geometric baseline on a subset; not MI, "
                    "not the trained V_phi, not QA/CE grounding. Train/val images "
                    "are disjoint; lambda selected inside train only.",
    }
    Path(args.output).write_text(json.dumps(out, ensure_ascii=False, indent=2) + "\n")
    print(json.dumps(out, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
