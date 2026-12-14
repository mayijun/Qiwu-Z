#!/usr/bin/env python3
"""Two-window read-only eval for an arbitrary list of checkpoints.

Usage:
  python dev/eval_two_windows.py \
    --eval-pt /root/tf-logs/eval_fixed_1024.pt \
    --ckpt dense.pt --ckpt lowrank.pt \
    --windows 0,512 --samples 512 --output-dir /tmp/c304_eval

For each checkpoint and each window it reports, per layer
(``embed``/``frontend_norm``/``head``/``core``): sequence-row geometry
(PR/rank99/energy), cross-modal linear transmission, and pooled top-1
retrieval in both directions (raw and centered cosine).  No training, no
optimizer step, no checkpoint write; rows are fixed eval draws.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from dev.common.ckpt import load_blob  # noqa: E402
from dev.common.eval_set import fixed_eval_iter  # noqa: E402
from dev.common.stats import crossfit_transmission, representation_geometry  # noqa: E402
from inference.run import load_checkpoint  # noqa: E402

LAYERS = ("embed", "frontend_norm", "head", "core")


def _tensor(x):
    value = x
    if hasattr(value, "last_hidden_state"):
        value = value.last_hidden_state
    if hasattr(value, "hidden_states") and not torch.is_tensor(value):
        value = value.hidden_states[-1]
    if isinstance(value, (tuple, list)):
        value = value[0]
    if not torch.is_tensor(value):
        raise RuntimeError(f"cannot capture {type(x)}")
    return value.detach()


def _capture(model):
    store, handles = {}, []

    def hook(key):
        def fn(_module, _inputs, output):
            store[key] = _tensor(output)
        return fn

    for modality, enc in (("image", model.image_online), ("text", model.text_online)):
        handles.append(enc.patch_embed.register_forward_hook(hook((modality, "embed"))))
        handles.append(enc.frontend.norm.register_forward_hook(hook((modality, "frontend_norm"))))
        handles.append(enc.head.register_forward_hook(hook((modality, "head"))))
    return store, handles


def _top1(query, gallery, *, centered):
    q, g = query.double(), gallery.double()
    if centered:
        q, g = q - q.mean(0), g - g.mean(0)
    q = q / q.norm(dim=1, keepdim=True).clamp_min(1e-12)
    g = g / g.norm(dim=1, keepdim=True).clamp_min(1e-12)
    hit = (q @ g.t()).argmax(1) == torch.arange(q.shape[0])
    return float(hit.double().mean())


def _retrieval(text_rows, image_rows):
    return {
        "t2i_raw": _top1(text_rows, image_rows, centered=False),
        "i2t_raw": _top1(image_rows, text_rows, centered=False),
        "t2i_centered": _top1(text_rows, image_rows, centered=True),
        "i2t_centered": _top1(image_rows, text_rows, centered=True),
    }


def run_window(model, tokenizer, eval_pt, start, samples, device, seed, folds, ridge):
    rows = {m: {layer: [] for layer in LAYERS} for m in ("image", "text")}
    store, handles = _capture(model)
    it = fixed_eval_iter(eval_pt)
    for _ in range(int(start)):
        next(it)
    dtype = next(model.image_online.parameters()).dtype
    pad_id = int(tokenizer.pad_id)
    used = 0
    try:
        with torch.no_grad(), torch.autocast(
                "cuda", dtype=torch.bfloat16, enabled=device.type == "cuda"):
            for _ in range(int(samples)):
                image, ids = next(it)
                image = image.unsqueeze(0).to(device=device, dtype=dtype)
                ids = torch.as_tensor(ids, dtype=torch.long).unsqueeze(0).to(device)
                valid = ids != pad_id
                if int(valid.sum()) < 2:
                    continue
                z_image, valid_image = model.image_online(image)
                z_text, valid_text = model.text_online(ids, pad_id=pad_id)
                for modality, z, valid_mask in (("image", z_image, valid_image),
                                                ("text", z_text, valid_text)):
                    m = valid_mask[0]
                    rows[modality]["core"].append(
                        z[0].float()[m].mean(0).cpu())
                    for layer in ("embed", "frontend_norm", "head"):
                        token = store.get((modality, layer))
                        if token is None or token.shape[1] != valid_mask.shape[1]:
                            continue
                        rows[modality][layer].append(token[0].float()[m].mean(0).cpu())
                used += 1
    finally:
        for handle in handles:
            handle.remove()
    out = {"window_start": int(start), "samples_used": used, "layers": {}, "transmission": {},
           "retrieval": {}}
    tensors = {}
    for modality in ("image", "text"):
        for layer in LAYERS:
            data = rows[modality][layer]
            if not data:
                continue
            matrix = torch.stack(data, dim=0).double()
            tensors[(modality, layer)] = matrix
            out["layers"][f"{modality}:{layer}"] = representation_geometry(matrix)
    for layer in LAYERS:
        key = ("image", layer), ("text", layer)
        if key[0] in tensors and key[1] in tensors:
            if tensors[key[0]].shape[0] != tensors[key[1]].shape[0]:
                continue
            out["transmission"][f"image<->text:{layer}"] = crossfit_transmission(
                tensors[key[0]], tensors[key[1]], folds=folds, ridge=ridge,
                modes=8, permutations=2)
            out["retrieval"][layer] = _retrieval(tensors[key[1]], tensors[key[0]])
    return out


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--eval-pt", required=True)
    p.add_argument("--ckpt", action="append", required=True,
                   help="可重复；每个 checkpoint 单独跑两窗")
    p.add_argument("--windows", default="0,512")
    p.add_argument("--samples", type=int, default=512)
    p.add_argument("--seed", type=int, default=123)
    p.add_argument("--folds", type=int, default=4)
    p.add_argument("--ridge", type=float, default=0.01)
    p.add_argument("--output-dir", required=True)
    args = p.parse_args(argv)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type != "cuda":
        raise SystemExit("this probe requires CUDA for a 0.3B checkpoint")
    starts = [int(x) for x in args.windows.split(",") if x.strip()]
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    summary = []
    for ckpt in args.ckpt:
        model, cfg, tokenizer = load_checkpoint(ckpt, device)
        model.eval()
        blob = load_blob(ckpt)
        for start in starts:
            result = run_window(model, tokenizer, args.eval_pt, start,
                                args.samples, device, args.seed, args.folds, args.ridge)
            result.update(ckpt=str(ckpt), window_start=start,
                          head_cfg={k: getattr(cfg, k, None) for k in (
                              "dim", "hidden_dim", "text_head_lowrank_rank",
                              "text_head_dense_residual", "text_head_jl_seed")},
                          ckpt_step=blob.get("step"))
            name = f"{Path(ckpt).stem}_w{start}.json"
            (out_dir / name).write_text(
                json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
            summary.append((Path(ckpt).stem, start, result))
    print(f"{'ckpt':22s} {'win':>4s} {'pooled_t2i':>10s} {'pooled_i2t':>10s} "
          f"{'Ftr_head':>9s} {'PR_head_t':>9s}")
    for stem, start, result in summary:
        ret = result["retrieval"].get("core", {})
        ftr = result["transmission"].get("image<->text:head", {}).get("score")
        pr = result["layers"].get("text:head", {}).get("participation_ratio")
        print(f"{stem:22s} {start:4d} {ret.get('t2i_raw', float('nan')):10.4f} "
              f"{ret.get('i2t_raw', float('nan')):10.4f} "
              f"{(ftr if ftr is not None else float('nan')):9.4f} "
              f"{(pr if pr is not None else float('nan')):9.3f}")
    (out_dir / "summary.json").write_text(
        json.dumps([{ "ckpt": s, "window_start": w,
                      "retrieval_core": r["retrieval"].get("core"),
                      "ftr_head": r["transmission"].get("image<->text:head", {}).get("score"),
                      "layers": r["layers"]} for s, w, r in summary],
                   ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"wrote {out_dir}")


if __name__ == "__main__":
    main()
