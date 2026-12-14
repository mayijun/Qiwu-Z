#!/usr/bin/env python3
"""只读诊断：source 去共模 / attention 温度对 own−donor 重建 CE 的影响。

用途（C325 G0 后续）：p0h 的 reader 对换源几乎不敏感（own−donor≈0）。本探针在
**不改权重**的前提下比较四种推理期结构：

- ``raw``：原 reader；
- ``center``：source 先减去按 valid 的 token 均值（去共模）再进 attention；
- ``temp``：把 reader 的 q 投影（权重与 bias）乘以 β，等价于 attention logits
  乘 β，锐化 softmax；
- ``center_temp``：两者同时。

对每行比较 own 图像源与 donor 图像源的文本重建 CE，报告 Δ=CE_donor−CE_own
（正值表示正确源更好）。全部 B=1、无梯度；不训练、不写 checkpoint。

边界：donor 是固定偏移的另一行（或后续行），不是语义负例；只覆盖给定 ckpt、
eval 集与样本数；温度通过缩放 q_proj 模拟，不等价于训练期结构改动；不证明
选择性可学、语义或检索收益。
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from dev.common.ckpt import build_model  # noqa: E402
from dev.common.eval_set import load_fixed_eval  # noqa: E402
from training.losses import text_reconstruction_loss  # noqa: E402


def masked_mean(tokens: torch.Tensor, valid: torch.Tensor) -> torch.Tensor:
    w = valid.to(dtype=tokens.dtype).unsqueeze(-1)
    return (tokens * w).sum(dim=1, keepdim=True) / w.sum(dim=1, keepdim=True).clamp_min(1.0)


@torch.no_grad()
def attention_neff(reader, q, source, source_valid, beta: float = 1.0) -> float:
    """复算 softmax 权重，返回平均有效源数 1/Σw²（诊断，不参与前向）。"""
    import torch.nn.functional as F
    dim = reader.dim
    q_proj = F.linear(q, reader.qkv.weight[:dim] * beta,
                      reader.qkv.bias[:dim] * beta)
    k_proj = F.linear(source, reader.qkv.weight[dim:2 * dim],
                      reader.qkv.bias[dim:2 * dim])
    b, lq, _ = q_proj.shape
    ls = k_proj.size(1)
    qv = q_proj.view(b, lq, reader.heads, reader.head_dim).transpose(1, 2)
    kv = k_proj.view(b, ls, reader.heads, reader.head_dim).transpose(1, 2)
    scores = torch.einsum("bhqd,bhkd->bhqk", qv, kv) / (reader.head_dim ** 0.5)
    if source_valid is not None:
        mask = source_valid.to(torch.bool).view(b, 1, 1, ls)
        scores = scores.masked_fill(~mask, float("-inf"))
    w = torch.softmax(scores.float(), dim=-1)
    neff = 1.0 / w.pow(2).sum(dim=-1).clamp_min(1e-12)
    return float(neff.mean())


@torch.no_grad()
def attention_scores(reader, q, source):
    """每个 source 位置的平均 attention score（heads/query 维取均值）。"""
    import torch.nn.functional as F
    dim = reader.dim
    q_proj = F.linear(q, reader.qkv.weight[:dim], reader.qkv.bias[:dim])
    k_proj = F.linear(source, reader.qkv.weight[dim:2 * dim],
                      reader.qkv.bias[dim:2 * dim])
    b, lq, _ = q_proj.shape
    ls = k_proj.size(1)
    qv = q_proj.view(b, lq, reader.heads, reader.head_dim)
    kv = k_proj.view(b, ls, reader.heads, reader.head_dim)
    scores = torch.einsum("bqhd,bkhd->bhqk", qv, kv) / (reader.head_dim ** 0.5)
    return scores.mean(dim=(0, 1, 2))  # [Ls]


@torch.no_grad()
def cross_ce(model, image, ids, pad_id, mask_id, *, center: bool, beta: float,
             query=None, source=None, sv=None, select=None):
    valid = ids != int(pad_id)
    if query is None:
        masked = ids.clone()
        masked[valid] = int(mask_id)
        query, _ = model.text_online(masked, pad_id=pad_id)
    if source is None:
        source, sv = model.image_online(image)
    if center:
        source = source - masked_mean(source, sv)
    if select is not None:
        sv = sv & select.view(1, -1)
    reader = model.txt_from_img
    saved = None
    if beta != 1.0:
        # 只缩放 q 投影，等价于 attention logits ×β；输出 V 与 query 残差不变。
        dim = reader.dim
        saved = (reader.qkv.weight.data[:dim].clone(),
                 reader.qkv.bias.data[:dim].clone())
        reader.qkv.weight.data[:dim].mul_(float(beta))
        reader.qkv.bias.data[:dim].mul_(float(beta))
    try:
        z = reader(query, source, q_valid=valid, source_valid=sv)
        loss, _, _ = text_reconstruction_loss(
            model.text_decoder, z, ids, int(pad_id), source_is_text=False,
            valid=None, loss_valid=valid, decoder_input_float=True)
        q_attn = reader.q_adapter(query) if reader.q_adapter is not None else query
        # 权重已在上面按 beta 缩放过；这里 beta=1 避免二次缩放。
        neff = attention_neff(reader, q_attn, source, sv, beta=1.0)
        return float(loss.detach().float().cpu()), neff
    finally:
        if saved is not None:
            reader.qkv.weight.data[:reader.dim].copy_(saved[0])
            reader.qkv.bias.data[:reader.dim].copy_(saved[1])


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("ckpt")
    p.add_argument("--eval-pt", required=True)
    p.add_argument("--rows", type=int, default=32)
    p.add_argument("--skip", type=int, default=0)
    p.add_argument("--donor-offset", type=int, default=1,
                   help="donor 行 = 当前行 + offset（取模）")
    p.add_argument("--temperature", type=float, default=4.0)
    p.add_argument("--topk", type=int, nargs="*", default=[],
                   help="额外测试 top-k source 选择（用 own 源分数选位置，own/donor 共用）")
    p.add_argument("--device", default="cuda")
    p.add_argument("--output", required=True)
    args = p.parse_args(argv)
    device = torch.device(args.device)
    blob = torch.load(args.ckpt, map_location="cpu", weights_only=False)
    _cfg, tok, model = build_model(blob, device)
    del blob
    model.eval()
    dtype = next(model.parameters()).dtype
    pad_id, mask_id = int(tok.pad_id), int(tok.mask_id)
    images, text_ids, _caps, _meta = load_fixed_eval(args.eval_pt)
    n = int(images.size(0))
    rows = []
    modes = (("raw", False, 1.0), ("center", True, 1.0),
             ("temp", False, float(args.temperature)),
             ("center_temp", True, float(args.temperature)))
    with torch.no_grad():
        for i in range(int(args.skip), int(args.skip) + int(args.rows)):
            q = i % n
            d = (i + int(args.donor_offset)) % n
            if d == q:
                continue
            ids = text_ids[q:q + 1].long().to(device)
            img_own = images[q:q + 1].float().div(255.0).to(device=device, dtype=dtype)
            img_don = images[d:d + 1].float().div(255.0).to(device=device, dtype=dtype)
            rec = {"query": q, "donor": d}
            for name, center, beta in modes:
                own, neff = cross_ce(model, img_own, ids, pad_id, mask_id,
                                     center=center, beta=beta)
                don, _ = cross_ce(model, img_don, ids, pad_id, mask_id,
                                  center=center, beta=beta)
                rec[name] = {"own": own, "donor": don, "delta": don - own,
                             "neff": neff}
            if args.topk:
                valid = ids != pad_id
                masked = ids.clone()
                masked[valid] = mask_id
                query, _ = model.text_online(masked, pad_id=pad_id)
                src_own, sv_own = model.image_online(img_own)
                reader = model.txt_from_img
                q_attn = (reader.q_adapter(query)
                          if reader.q_adapter is not None else query)
                scores = attention_scores(reader, q_attn, src_own)
                for k in args.topk:
                    kk = min(int(k), int(scores.numel()))
                    sel = torch.zeros_like(scores, dtype=torch.bool)
                    sel[scores.topk(kk).indices] = True
                    own, neff = cross_ce(
                        model, img_own, ids, pad_id, mask_id, center=False,
                        beta=1.0, query=query, source=src_own, sv=sv_own,
                        select=sel)
                    don, _ = cross_ce(
                        model, img_don, ids, pad_id, mask_id, center=False,
                        beta=1.0, query=query, select=sel)
                    rec[f"top{kk}"] = {"own": own, "donor": don,
                                       "delta": don - own, "neff": neff}
            rows.append(rec)
    out = {"schema": "source-center-margin-probe/v1",
           "ckpt": str(args.ckpt), "eval_pt": str(args.eval_pt),
           "rows": rows, "n": len(rows), "temperature": float(args.temperature)}
    summary = {}
    names = [m[0] for m in modes] + [f"top{min(int(k), 256)}" for k in args.topk]
    for name in names:
        if name not in rows[0]:
            continue
        deltas = torch.tensor([r[name]["delta"] for r in rows], dtype=torch.float64)
        own = torch.tensor([r[name]["own"] for r in rows], dtype=torch.float64)
        neff = torch.tensor([r[name]["neff"] for r in rows], dtype=torch.float64)
        summary[name] = {
            "mean_own": float(own.mean()),
            "mean_delta": float(deltas.mean()),
            "median_delta": float(deltas.median()),
            "donor_worse_count": int((deltas > 0).sum()),
            "neff_mean": float(neff.mean()),
            "neff_min": float(neff.min()),
            "n": len(rows),
        }
    out["summary"] = summary
    out["boundary"] = ("只读推理期干预；donor 非语义负例；温度用 q 投影缩放模拟；"
                       "不证明选择性可学或训练收益。")
    Path(args.output).parent.mkdir(parents=True, exist_ok=True)
    Path(args.output).write_text(
        json.dumps(out, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
