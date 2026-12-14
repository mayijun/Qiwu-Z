#!/usr/bin/env python
"""C288 通用只读审计：JEPA 查询/可见/隐藏角色与文本上下文置换。

必须显式提供 ckpt 与 eval-pt/manifest。仅运行 online encoder + predictor
和 no-grad EMA target；不调用完整训练损失、不写 M̄/FIFO/ckpt。

示例：
  PYTHONPATH=. .venv/bin/python dev/audit_query_context_roles.py CKPT \
    --eval-pt /path/eval_fixed_512.pt --skip-samples 0 --max-samples 32 \
    --gradient --output /tmp/query_roles.json
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from dev.common.ckpt import build_model, load_blob  # noqa: E402
from dev.common.eval_set import load_fixed_eval  # noqa: E402
from dev.common.query_roles import (  # noqa: E402
    aggregate_rows, length_bucket, paired_bootstrap_delta, role_masks,
    role_values,
)
from dev.diag_residual_surprise import ContextBuilder, make_query_masks  # noqa: E402


def batches(args, device):
    if args.eval_pt:
        images, ids, _captions, _meta = load_fixed_eval(args.eval_pt)
        total = int(images.shape[0])
        if not 0 <= args.skip_samples < total:
            raise ValueError("skip out of range")
        n = min(total - args.skip_samples,
                args.max_samples or total - args.skip_samples)
        for offset in range(0, n, args.batch_size):
            start = args.skip_samples + offset
            end = min(args.skip_samples + n, start + args.batch_size)
            yield (images[start:end].float().to(device) / 255.0,
                   ids[start:end].long().to(device),
                   {"index_start": start, "window": offset // args.batch_size})
        return
    if not args.manifest:
        raise ValueError("eval-pt or manifest required")
    from dev.common.ckpt import make_batch_fn
    # cfg/tok 在 main 中通过 partial 传入更简单；此处不支持隐式默认 run。
    raise NotImplementedError("manifest 入口请使用 eval-pt；如需流式可在通用 _batches 上扩展")


def grad_summary(pred, target, masks, model, modality):
    """Local predictor output/parameter grads for shared-denominator roles."""
    predictor = model.predictor
    params = [p for p in predictor.parameters() if p.requires_grad]
    energy = 1.0 - torch.nn.functional.cosine_similarity(
        pred.float(), target.detach().float(), dim=-1)
    n_all = int(masks["all"].sum())
    if n_all == 0:
        return {"valid": False, "reason": "EMPTY_ALL"}
    out = {}
    for role in ("Q", "V", "H", "all"):
        mask = masks[role]
        n = int(mask.sum())
        if n == 0:
            out[role] = {"valid": False, "reason": "EMPTY_ROLE", "n": 0}
            continue
        contribution = (energy * mask.to(energy.dtype)).sum() / n_all
        grad_z = torch.autograd.grad(
            contribution, pred, retain_graph=True, create_graph=False,
            allow_unused=True)[0]
        grad_params = torch.autograd.grad(
            contribution, params, retain_graph=True, create_graph=False,
            allow_unused=True)
        sq_z = float(grad_z.detach().double().square().sum()) if grad_z is not None else 0.0
        sq_p = sum(float(g.detach().double().square().sum())
                   for g in grad_params if g is not None)
        out[role] = {
            "valid": True,
            "n": n,
            "contribution": float(contribution.detach()),
            "pred_grad_l2": sq_z ** 0.5,
            "pred_grad_rms_over_all_valid_positions": (
                sq_z / max(int(pred.numel()), 1)) ** 0.5,
            "predictor_param_grad_l2": sq_p ** 0.5,
            "scope": "local predictor output/params only; no encoder/Adam/update claim",
        }
    return out


def _jsonable(x):
    if isinstance(x, dict):
        return {str(k): _jsonable(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [_jsonable(v) for v in x]
    if isinstance(x, Path):
        return str(x)
    if isinstance(x, float) and not (x == x and abs(x) != float("inf")):
        return None
    return x


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("ckpt")
    p.add_argument("--eval-pt", required=True)
    p.add_argument("--skip-samples", type=int, default=0)
    p.add_argument("--max-samples", type=int, default=32)
    p.add_argument("--batch-size", type=int, default=1)
    p.add_argument("--query-ratio", type=float, default=0.5)
    p.add_argument("--seed", type=int, default=277)
    p.add_argument("--permutation-seed", type=int, default=284)
    p.add_argument("--levels", default="0,1")
    p.add_argument("--gradient", action="store_true",
                   help="仅对 level 1 做 predictor 局部梯度；显著增加耗时")
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--output", required=True)
    args = p.parse_args(argv)
    levels = [float(x) for x in args.levels.split(",") if x.strip()]
    if levels != [0.0, 1.0]:
        p.error("本对照预注册使用 --levels 0,1")
    if args.batch_size != 1:
        p.error("当前逐序列置换/长度配对预注册要求 B=1")
    device = torch.device(args.device)
    blob = load_blob(args.ckpt)
    cfg, tok, model = build_model(blob, device, strict=False, eval_mode=True)
    if tok is None:
        raise RuntimeError("tokenizer_meta required")
    pad_id, mask_id = int(tok.pad_id), int(tok.mask_id)
    model.eval()
    for param in model.parameters():
        param.requires_grad_(False)
    if args.gradient:
        # 仅为局部 autograd 求导开放 predictor；不改变 eval 模式或参数值。
        for param in model.predictor.parameters():
            param.requires_grad_(True)

    records = []
    with torch.no_grad():
        # target 与 query 对 clean/permute 完全一致，先缓存每个 batch 的 target。
        pass

    for img, txt, meta in batches(args, device):
        target_i, valid_i = model.image_target(img)
        target_t, valid_t = model.text_target(txt, pad_id=pad_id)
        valid_i = valid_i.bool()
        valid_t = valid_t.bool()
        generator = torch.Generator(device=device).manual_seed(
            args.seed + int(meta["window"]))
        query_i, query_t = make_query_masks(
            valid_i, valid_t, txt, mask_id, args.query_ratio, generator)
        length_t = int(valid_t[0].sum())
        for mode in ("clean", "within-row-permute"):
            builder = ContextBuilder(
                txt, valid_i, valid_t, query_i, query_t, mask_id, pad_id,
                generator, "visible-fraction",
                context_mode=("text_within_row_permute" if mode != "clean" else "clean"),
                permutation_seed=args.permutation_seed + int(meta["window"]))
            for level in levels:
                image_mask, txt_ctx, _oracle, visible_masks = builder.build(level)
                with torch.no_grad():
                    z_i, _ = model.image_online(img, mask=image_mask)
                    z_t, _ = model.text_online(txt_ctx, pad_id=pad_id)
                do_grad = bool(args.gradient and level == 1.0)
                if do_grad:
                    z_i = z_i.detach().requires_grad_(True)
                    z_t = z_t.detach().requires_grad_(True)
                pred_i = model.predictor(z_i.float())
                pred_t = model.predictor(z_t.float())
                for modality, pred, target, valid, query in (
                        ("image", pred_i, target_i, valid_i, query_i),
                        ("text", pred_t, target_t, valid_t, query_t)):
                    eligible = valid
                    # 原生 mask 文本不是内容预测目标；与 C280 查询选择保持一致。
                    if modality == "text":
                        eligible = valid & (txt != mask_id)
                    visible = visible_masks[0 if modality == "image" else 1]
                    masks = role_masks(query, visible, eligible)
                    with torch.no_grad():
                        energy = 1.0 - torch.nn.functional.cosine_similarity(
                            pred.float(), target.float(), dim=-1)
                        rows = role_values(energy, masks)
                    for row in rows:
                        row.update({
                            "sample_id": int(meta["index_start"]),
                            "length": length_t if modality == "text" else int(valid_i.sum(1)[0]),
                            "length_bucket": (length_bucket(length_t)
                                             if modality == "text" else "all"),
                        })
                    records.append({
                        "modality": modality, "mode": mode, "level": level,
                        "window": int(meta["window"]), "rows": rows,
                    })
                    if do_grad:
                        grads = grad_summary(pred, target, masks, model, modality)
                        records[-1]["gradient"] = grads
                if do_grad:
                    model.zero_grad(set_to_none=True)

    report = {
        "schema": "jepa-query-context-role-audit/v1",
        "ckpt": str(args.ckpt),
        "step": blob.get("step"),
        "protocol": {
            "levels": levels, "query_ratio": args.query_ratio, "seed": args.seed,
            "permutation_seed": args.permutation_seed, "batch_size": 1,
            "shared_denominator": "all eligible valid positions per sequence",
            "text_eligible": "valid non-pad and non-native-mask IDs",
        },
        "n_records": len(records),
        "groups": {},
    }
    keys = sorted({(r["modality"], r["mode"], r["level"]) for r in records},
                  key=lambda x: (x[0], x[1], x[2]))
    for modality, mode, level in keys:
        selected = [r for r in records
                    if r["modality"] == modality and r["mode"] == mode
                    and r["level"] == level]
        rows = [row for r in selected for row in r["rows"]]
        group = aggregate_rows(rows)
        group["n_windows"] = len(selected)
        group["length_strata"] = {}
        if modality == "text":
            for bucket in ("short", "middle", "long"):
                subset = [row for row in rows if row["length_bucket"] == bucket]
                group["length_strata"][bucket] = aggregate_rows(subset)
        report["groups"][f"{modality}:{mode}:{level:g}"] = group

    # Paired clean/permutation at each level and modality.
    report["paired"] = {}
    for modality in ("image", "text"):
        for level in levels:
            if modality == "image":
                report["paired"][f"{modality}:{level:g}"] = {
                    "valid": False, "reason": "IMAGE_PERMUTATION_NOT_IMPLEMENTED",
                    "note": "图像空间置换需单独保持二维位置与 query 对应，不能复用文本行内置换"}
                continue
            clean = {(r["window"]): r for r in records
                     if r["modality"] == modality and r["mode"] == "clean"
                     and r["level"] == level}
            perm = {(r["window"]): r for r in records
                    if r["modality"] == modality and r["mode"] == "within-row-permute"
                    and r["level"] == level}
            cq, pq = [], []
            for wid in sorted(set(clean) & set(perm)):
                cr, pr = clean[wid]["rows"][0], perm[wid]["rows"][0]
                cq.append(cr["mean_Q"])
                pq.append(pr["mean_Q"])
            report["paired"][f"{modality}:{level:g}"] = paired_bootstrap_delta(cq, pq)

    if args.gradient:
        report["gradient_scope"] = (
            "level1 predictor output/parameter local gradients only; "
            "shared N_all denominator; no encoder/Adam/update inference")
        report["gradients"] = [
            {"modality": r["modality"], "mode": r["mode"], "level": r["level"],
             "window": r["window"], **r.get("gradient", {})}
            for r in records if "gradient" in r
        ]

    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(_jsonable(report), ensure_ascii=False, indent=2) + "\n",
                      encoding="utf-8")
    print(json.dumps(_jsonable({
        "step": report["step"], "n_records": report["n_records"],
        "groups": {k: {kk: vv for kk, vv in v.items()
                       if kk in ("L_all", "mean_Q", "mean_V", "mean_H",
                                 "contribution_Q", "contribution_V", "contribution_H",
                                 "reconciliation_abs", "n_Q", "n_V", "n_H")}
                   for k, v in report["groups"].items()},
        "paired": report["paired"],
    }), ensure_ascii=False, indent=2))
    print(f"JSON: {output}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
