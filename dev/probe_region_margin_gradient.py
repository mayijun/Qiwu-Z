"""C253 只读梯度/剂量诊断：region–phrase margin 相对基础损失是否可推动 core。

不训练、不改权重、不保存 optimizer/ckpt。对固定 B=1 样本：

1. 在 core 参数（`shared_online.*` / `image_online.core.*` / `text_online.core.*`）
   上分别求 `jepa`、`recon`、`cross` 与 `region_phrase_margin` 的梯度；
2. 报告范数、余弦、实际权重 0.1 下的有效剂量比；
3. 报告每图有效组的 positive/negative/gap 分布与 margin<0 比例。

用途：解释 C253 100 步 hinge 未下降是“剂量太小”“方向冲突”还是“目标本身
不可分”；不证明更高权重会有效，也不授权扫参或训练。所有输入由参数指定。
"""

import argparse
import json
import math
import sys
from pathlib import Path
from types import SimpleNamespace

import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from data_prepare.flickr_entities import build_sample_metadata, read_boxes, read_sentences  # noqa: E402
from dev.probe_region_margin import (_encode_ids, _encode_image, _load_model,  # noqa: E402
                                     _means, _valid_pairs)
from training.losses import region_phrase_margin_loss  # noqa: E402


def _core_params(model):
    rows, seen = [], set()
    for name, param in model.named_parameters():
        if id(param) in seen or not param.requires_grad:
            continue
        if not (name.startswith("shared_online.")
                or name.startswith("text_online.core.")
                or name.startswith("image_online.core.")):
            continue
        seen.add(id(param))
        rows.append((name, param))
    return rows


def _grads(loss, params, retain_graph=False):
    grads = torch.autograd.grad(
        loss, [p for _, p in params], retain_graph=retain_graph, allow_unused=True)
    return [torch.zeros_like(p) if g is None else g.detach()
            for (_, p), g in zip(params, grads)]


def _dot(a, b):
    return sum(float((x * y).sum()) for x, y in zip(a, b))


def _norm(a):
    return math.sqrt(max(_dot(a, a), 0.0))


def _sum(a, b):
    return [x + y for x, y in zip(a, b)]


def _sample(root, images_root, split, index, cfg, tok, model, device, max_groups):
    ids = [x.strip() for x in (Path(root) / f"{split}.txt").read_text().splitlines()
           if x.strip()]
    for image_id in ids[int(index):]:
        image_path = Path(images_root) / f"{image_id}.jpg"
        if not image_path.exists():
            image_path = Path(images_root) / image_id
        if not image_path.exists():
            continue
        try:
            sentences = read_sentences(Path(root) / "Sentences" / f"{image_id}.txt")
            boxes = read_boxes(Path(root) / "Annotations" / f"{image_id}.xml")
            image_t, width, height = _encode_image(model, image_path, cfg, device)
        except (OSError, ValueError):
            continue
        for row in sentences:
            ids_t, offsets = _encode_ids(tok, row["sentence"], cfg.text_len,
                                         tok.pad_id, device)
            meta = build_sample_metadata(
                image_id, row["sentence"], row["phrases"], boxes, width, height,
                offsets, cfg.text_len, cfg.image_size, cfg.vision_patch, False,
                max_groups=int(max_groups))
            groups = [g for g in meta["groups"]
                      if g["patch_indices"] and g["token_positions"]]
            if len(groups) >= 2:
                return image_id, image_t, ids_t, {"groups": groups}, groups
    return None


def _pair_gap_stats(groups, phrase_means, region_means):
    pairs = _valid_pairs(groups)
    if not pairs:
        return None
    scores = phrase_means @ region_means.t()
    gaps = [float(scores[k, k] - scores[k, l]) for k, l in pairs]
    return {
        "n_pairs": len(gaps),
        "mean_gap": sum(gaps) / len(gaps),
        "median_gap": sorted(gaps)[len(gaps) // 2],
        "min_gap": min(gaps),
        "max_gap": max(gaps),
        "frac_negative": sum(1 for g in gaps if g < 0.0) / len(gaps),
        "pos_cos": sum(float(scores[k, k]) for k, _ in pairs) / len(pairs),
        "neg_cos": sum(float(scores[k, l]) for k, l in pairs) / len(pairs),
    }


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ckpt", required=True)
    parser.add_argument("--entities-root", required=True)
    parser.add_argument("--images-root", required=True)
    parser.add_argument("--split", default="val")
    parser.add_argument("--skip", type=int, default=0)
    parser.add_argument("--samples", type=int, default=8)
    parser.add_argument("--max-groups", type=int, default=8)
    parser.add_argument("--margin", type=float, default=0.1)
    parser.add_argument("--weight", type=float, default=0.1,
                        help="实际训练权重，仅用于有效剂量比；不改变损失")
    parser.add_argument("--device", default=None)
    parser.add_argument("--output", required=True)
    args = parser.parse_args(argv)

    device = torch.device(args.device or ("cuda" if torch.cuda.is_available() else "cpu"))
    model, cfg, tok = _load_model(args.ckpt, device)
    model.float()
    model.eval()
    params = _core_params(model)
    if not params:
        raise SystemExit("没有找到 core 可训练参数")
    rows = []
    for i in range(int(args.samples)):
        sample = _sample(args.entities_root, args.images_root, args.split,
                         args.skip + i, cfg, tok, model, device, args.max_groups)
        if sample is None:
            continue
        image_id, image_t, ids_t, meta, groups = sample
        with torch.enable_grad():
            total, parts, _stats, _contrib = model(
                image_t, ids_t, pad_id=tok.pad_id, mask_id=tok.mask_id,
                diagnostics=False, return_contrib=True)
            loss_jepa = parts["jepa"]
            loss_recon = parts["recon_img"] + parts["recon_txt"]
            loss_cross = parts["cross_img"] + parts["cross_txt"]
            g_jepa = _grads(loss_jepa, params, retain_graph=True)
            g_recon = _grads(loss_recon, params, retain_graph=True)
            g_cross = _grads(loss_cross, params, retain_graph=False)

            img_z, img_valid = model.image_online(image_t)
            txt_z, txt_valid = model.text_online(ids_t, pad_id=tok.pad_id)
            cfg_m = SimpleNamespace(
                region_phrase_margin_weight=1.0,
                region_phrase_margin=float(args.margin))
            margin_loss, margin_info = region_phrase_margin_loss(
                img_z, txt_z, img_valid, txt_valid, [meta], cfg_m)
            if not margin_info["valid"]:
                continue
            g_margin = _grads(margin_loss, params, retain_graph=False)

            region_means = torch.stack([
                _means(img_z[0], g["patch_indices"], device) for g in groups])
            phrase_means = torch.stack([
                _means(txt_z[0], g["token_positions"], device) for g in groups])
            gap_stats = _pair_gap_stats(groups, phrase_means.detach(),
                                        region_means.detach())

        base = _sum(_sum(g_jepa, g_recon), g_cross)
        norm_base, norm_margin = _norm(base), _norm(g_margin)
        row = {
            "image_id": image_id,
            "margin_loss": float(margin_loss.detach()),
            "margin_pairs": margin_info["pairs"],
            "margin_groups": margin_info["groups"],
            "grad_norm_jepa": _norm(g_jepa),
            "grad_norm_recon": _norm(g_recon),
            "grad_norm_cross": _norm(g_cross),
            "grad_norm_base": norm_base,
            "grad_norm_margin": norm_margin,
            "cos_margin_base": _dot(g_margin, base) / max(norm_margin * norm_base, 1e-12),
            "cos_margin_jepa": _dot(g_margin, g_jepa) / max(norm_margin * _norm(g_jepa), 1e-12),
            "cos_margin_recon": _dot(g_margin, g_recon) / max(norm_margin * _norm(g_recon), 1e-12),
            "cos_margin_cross": _dot(g_margin, g_cross) / max(norm_margin * _norm(g_cross), 1e-12),
            "raw_ratio_margin_base": norm_margin / max(norm_base, 1e-12),
            "effective_ratio_w": float(args.weight) * norm_margin / max(norm_base, 1e-12),
            "gap": gap_stats,
        }
        rows.append(row)
        del g_jepa, g_recon, g_cross, g_margin, base, total, parts
        if device.type == "cuda":
            torch.cuda.empty_cache()

    if not rows:
        raise SystemExit("没有有效样本")

    def mean(key):
        return sum(r[key] for r in rows) / len(rows)

    gaps = [r["gap"] for r in rows if r["gap"]]
    out = {
        "kind": "region_margin_gradient_dose",
        "ckpt": str(args.ckpt),
        "split": args.split,
        "skip": int(args.skip),
        "samples_used": len(rows),
        "core_parameter_tensors": len(params),
        "core_parameter_numel": sum(p.numel() for _, p in params),
        "weight_used_for_effective_ratio": float(args.weight),
        "mean": {
            "margin_loss": mean("margin_loss"),
            "grad_norm_jepa": mean("grad_norm_jepa"),
            "grad_norm_recon": mean("grad_norm_recon"),
            "grad_norm_cross": mean("grad_norm_cross"),
            "grad_norm_base": mean("grad_norm_base"),
            "grad_norm_margin": mean("grad_norm_margin"),
            "cos_margin_base": mean("cos_margin_base"),
            "cos_margin_jepa": mean("cos_margin_jepa"),
            "cos_margin_recon": mean("cos_margin_recon"),
            "cos_margin_cross": mean("cos_margin_cross"),
            "raw_ratio_margin_base": mean("raw_ratio_margin_base"),
            "effective_ratio_w": mean("effective_ratio_w"),
        },
        "gap": {
            "mean_gap": sum(g["mean_gap"] for g in gaps) / max(len(gaps), 1),
            "frac_negative": sum(g["frac_negative"] for g in gaps) / max(len(gaps), 1),
            "n_pairs": sum(g["n_pairs"] for g in gaps),
            "pos_cos": sum(g["pos_cos"] for g in gaps) / max(len(gaps), 1),
            "neg_cos": sum(g["neg_cos"] for g in gaps) / max(len(gaps), 1),
        },
        "records": rows,
        "boundary": (
            "Read-only gradient/dose at one checkpoint and a few B=1 samples; "
            "not a training result, convergence proof, or evidence that a higher "
            "weight would work. Core parameter set is shared_online.* plus the "
            "two online core.* submodules."),
    }
    Path(args.output).write_text(
        json.dumps(out, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(out, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
