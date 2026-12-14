#!/usr/bin/env python3
"""C313 后续：导出固定 eval 的 pooled 图文特征（只读）。

输出键与 `dev/eval_concept_anchor_features.py` 对齐：

    image_final_mean [N,d], text_final_mean [N,d], text_length [N]

用于把 p0h 的固定文本锚 W 应用到 step-N 的另一 checkpoint 图像特征上，
比较 control/exp 两臂。不训练、不写 checkpoint/optimizer/EMA/M̄。
"""
from __future__ import annotations

import argparse
import hashlib
import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from dev.common.ckpt import build_model  # noqa: E402
from dev.common.eval_set import fixed_eval_iter  # noqa: E402
from model.shared_concept import masked_mean  # noqa: E402


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("ckpt")
    p.add_argument("--eval-pt", required=True)
    p.add_argument("--output", required=True)
    p.add_argument("--rows", type=int, default=0, help="0=全部")
    p.add_argument("--skip", type=int, default=0)
    p.add_argument("--batch-size", type=int, default=8)
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    return p.parse_args(argv)


def _sha(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def main(argv=None) -> int:
    args = parse_args(argv)
    device = torch.device(args.device)
    blob = torch.load(args.ckpt, map_location="cpu", weights_only=False)
    cfg, tok, model = build_model(blob, device)
    pad_id = int(getattr(tok, "pad_id", 0))
    model.eval()
    img_rows, txt_rows, lengths = [], [], []
    buf_img, buf_ids = [], []

    def flush():
        if not buf_img:
            return
        img = torch.cat(buf_img, 0).to(device)
        ids = torch.cat(buf_ids, 0).to(device)
        with torch.no_grad():
            img_z, iv = model.image_online(img)
            txt_z, tv = model.text_online(ids, pad_id=pad_id)
            img_rows.append(masked_mean(img_z.float(), iv).detach().cpu())
            txt_rows.append(masked_mean(txt_z.float(), tv).detach().cpu())
            lengths.append(tv.sum(dim=1).detach().cpu())
        buf_img.clear()
        buf_ids.clear()

    for i, (img, ids) in enumerate(fixed_eval_iter(args.eval_pt, device="cpu")):
        if i < int(args.skip):
            continue
        buf_img.append(img.unsqueeze(0))
        buf_ids.append(ids.unsqueeze(0))
        if len(buf_img) >= int(args.batch_size):
            flush()
        if args.rows and i - args.skip + 1 >= int(args.rows):
            break
    flush()
    if not img_rows:
        raise SystemExit("没有导出任何行")
    out = {
        "image_final_mean": torch.cat(img_rows, 0),
        "text_final_mean": torch.cat(txt_rows, 0),
        "text_length": torch.cat(lengths, 0),
        "meta": {
            "ckpt": str(args.ckpt),
            "ckpt_sha256": _sha(args.ckpt),
            "eval_pt": str(args.eval_pt),
            "eval_sha256": _sha(args.eval_pt),
            "rows": int(torch.cat(img_rows, 0).size(0)),
            "skip": int(args.skip),
            "boundary": "只读 pooled 特征导出；不训练、不证明对齐。",
        },
    }
    Path(args.output).parent.mkdir(parents=True, exist_ok=True)
    torch.save(out, args.output)
    print(f"exported {out['meta']['rows']} rows -> {args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
