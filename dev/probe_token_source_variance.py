#!/usr/bin/env python3
"""只读诊断：token 级 Z 的"跨图像同位置共模"与"图像内跨位置变化"。

对固定 eval 集逐图编码，取在线 image/text token Z（不 mask、无梯度），计算：

- ``pos_cross_image_cos``：同一 token 位置、不同图像之间的平均余弦（共模）；
- ``within_image_cos``：同一图像、不同 token 位置之间的平均余弦；
- ``across_image_var``：固定 (位置, 维度)、跨图像的方差，按全部位置/维度平均；
- ``across_pos_var``：固定 (图像, 维度)、跨位置的方差；
- ``token_norm_mean``：token Z 的平均范数。

用途：判断 cross reader 的 K/V 是否被"位置/共同结构"主导。若同位置跨图像余弦
接近 1、跨图像方差远小于跨位置方差，则任何 source-attention 都难以区分源图像，
源不变性不是 reader 或损失的问题，而是 token 表征本身。
只读 ckpt；不训练、不写 checkpoint、不改模型状态。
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

from dev.common.ckpt import build_model  # noqa: E402
from dev.common.eval_set import fixed_eval_iter  # noqa: E402


def _pairwise_cos(rows: torch.Tensor) -> float:
    """rows [M,d] 的平均两两余弦（不含对角）。"""
    if rows.size(0) < 2:
        return float("nan")
    z = F.normalize(rows.float(), dim=-1)
    sim = z @ z.t()
    m = z.size(0)
    return float((sim.sum() - sim.diagonal().sum()) / (m * (m - 1)))


def _agg(values) -> tuple[float, float, float]:
    """忽略 NaN 的 (mean, min, max)。"""
    arr = torch.as_tensor(values, dtype=torch.float64)
    arr = arr[~torch.isnan(arr)]
    if arr.numel() == 0:
        return float("nan"), float("nan"), float("nan")
    return float(arr.mean()), float(arr.min()), float(arr.max())


def _stats(tokens: torch.Tensor, valid: torch.Tensor, name: str) -> dict:
    """tokens [B,L,d]、valid [B,L]；只统计有效 token。"""
    out = {"modality": name, "rows": int(tokens.size(0))}
    lengths = valid.sum(dim=1)
    if int(lengths.min()) < 2:
        out["valid"] = False
        return out
    # 只保留所有行都有有效 token 的位置，保证同位置跨图像可比。
    common = valid.all(dim=0)
    if int(common.sum()) < 2:
        out["valid"] = False
        return out
    t = tokens[:, common, :].float()          # [B,Lc,d]
    b, lc, d = t.shape
    per_pos = []
    for j in range(lc):
        per_pos.append(_pairwise_cos(t[:, j, :]))
    within = [_pairwise_cos(t[i]) for i in range(b)]
    out["valid"] = True
    out["n_positions"] = int(lc)
    pos_mean, pos_min, pos_max = _agg(per_pos)
    out["pos_cross_image_cos"] = pos_mean
    out["position_cos_min"] = pos_min
    out["position_cos_max"] = pos_max
    out["within_image_cos"] = _agg(within)[0]
    out["across_image_var"] = float(t.var(dim=0, unbiased=False).mean())
    out["across_pos_var"] = float(t.var(dim=1, unbiased=False).mean())
    out["token_norm_mean"] = float(t.norm(dim=-1).mean())
    return out


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("ckpt")
    p.add_argument("--eval-pt", required=True)
    p.add_argument("--samples", type=int, default=64)
    p.add_argument("--skip", type=int, default=0)
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--output", required=True)
    args = p.parse_args(argv)
    device = torch.device(args.device)
    blob = torch.load(args.ckpt, map_location="cpu", weights_only=False)
    cfg, tok, model = build_model(blob, device)
    model.eval()
    pad_id = int(getattr(tok, "pad_id", 0))
    img_rows, txt_rows = [], []
    img_val, txt_val = [], []
    with torch.no_grad():
        for i, (img, ids) in enumerate(fixed_eval_iter(args.eval_pt, device="cpu")):
            if i < int(args.skip):
                continue
            if len(img_rows) >= int(args.samples):
                break
            image = img.unsqueeze(0).to(device)
            ids_b = ids.unsqueeze(0).to(device)
            img_z, iv = model.image_online(image)
            txt_z, tv = model.text_online(ids_b, pad_id=pad_id)
            img_rows.append(img_z.detach().cpu())
            img_val.append(iv.detach().cpu())
            txt_rows.append(txt_z.detach().cpu())
            txt_val.append(tv.detach().cpu())
    if not img_rows:
        raise SystemExit("没有读到任何 eval 行")
    # 行内 token 数一致（固定 eval，图像 patch 数恒定；文本长度恒定）。
    img_t = torch.cat(img_rows, 0)
    txt_t = torch.cat(txt_rows, 0)
    out = {
        "schema": "token-source-variance/v1",
        "ckpt": str(args.ckpt),
        "eval_pt": str(args.eval_pt),
        "samples": int(img_t.size(0)),
        "skip": int(args.skip),
        "image": _stats(img_t, torch.cat(img_val, 0), "image"),
        "text": _stats(txt_t, torch.cat(txt_val, 0), "text"),
        "boundary": ("只读 token 几何；同位置跨图像余弦接近 1 表示位置/共同结构主导，"
                     "不证明 reader 或损失无效；单 ckpt、固定 eval、有限样本。"),
    }
    Path(args.output).parent.mkdir(parents=True, exist_ok=True)
    Path(args.output).write_text(
        json.dumps(out, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"image": out["image"], "text": out["text"]},
                     ensure_ascii=False, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
