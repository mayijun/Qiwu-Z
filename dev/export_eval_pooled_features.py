#!/usr/bin/env python
"""从 checkpoint 导出固定 eval 流的 pooled 特征（通用只读导出工具）。

只读：加载 ckpt、按 manifest 的 eval 流取 ``rows`` 条样本（``skip`` 可跳过前
若干行；``shuffle_buffer=0`` + 固定 seed 使顺序确定），前向 ``image_online`` /
``text_online``，保存 masked-mean pooled 特征：

    image_final_mean [N,d], text_final_mean [N,d], text_length [N], meta

所有分析对象由参数给出（ckpt、manifest、rows/skip/seed、out），不写死某个
run；不训练、不改 ckpt、不写训练状态。与 ``dev/eval_anchor_gate.py`` /
``dev/compare_concept_anchor_arms.py`` 的输入契约一致。

用法::

  PYTHONPATH=. python dev/export_eval_pooled_features.py \
    --ckpt /path/to/arm.pt --data-config /path/to/manifest.json \
    --rows 1024 --skip 0 --seed 123 --out feats_arm.pt
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from dev.common.ckpt import build_model, load_blob  # noqa: E402
from data_prepare.hf_datasets import mixture_iterator  # noqa: E402
from model.shared_concept import masked_mean  # noqa: E402


def _sha256(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def parse_args(argv=None):
    p = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--ckpt", required=True)
    p.add_argument("--data-config", required=True,
                   help="manifest JSON，至少含 eval specs")
    p.add_argument("--rows", type=int, default=512)
    p.add_argument("--skip", type=int, default=0)
    p.add_argument("--seed", type=int, default=123)
    p.add_argument("--shuffle-buffer", type=int, default=0,
                   help="0=固定顺序（推荐）；>0 仅用于独立窗口对照")
    p.add_argument("--device", default="cuda")
    p.add_argument("--out", required=True)
    p.add_argument("--image-size", type=int, default=0,
                   help="0=用 ckpt cfg.image_size")
    p.add_argument("--text-max-len", type=int, default=0,
                   help="0=用 ckpt cfg.text_len")
    p.add_argument("--dtype", default="param",
                   choices=["param", "float32", "bfloat16"])
    p.add_argument("--with-teacher-pool", action="store_true",
                   help="额外导出同序冻结 SigLIP image/text pooler（CPD 可达性分析）")
    p.add_argument("--teacher-pool-nomask", action="store_true",
                   help="教师文本 pooler 用 attention_mask=None 的末位读出"
                        "（适用于 no-mask pooled 检索更强的教师模型）")
    p.add_argument("--save-text-tokens", action="store_true",
                   help="额外保存 text_online 输出的逐 token Z 与 valid（G2 全量 "
                        "valid-only 谱；只应在 eval 行使用，体积约 N*L*d*2 字节）")
    return p.parse_args(argv)


def main(argv=None):
    args = parse_args(argv)
    if int(args.rows) < 1:
        raise SystemExit("--rows 必须 >=1")
    if int(args.skip) < 0:
        raise SystemExit("--skip 必须 >=0")
    blob = load_blob(args.ckpt)
    cfg, tok, model = build_model(blob, torch.device("cpu"), eval_mode=True)
    if tok is None or not hasattr(tok, "pad_id"):
        raise SystemExit("ckpt 缺少可恢复的 tokenizer_meta（需要 pad_id）")
    device = torch.device(args.device)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise SystemExit("--device cuda 但 CUDA 不可用")
    model.to(device)
    model.eval()
    if args.dtype == "float32":
        model.float()
    elif args.dtype == "bfloat16":
        model.bfloat16()
    dtype = next(model.parameters()).dtype
    image_size = int(args.image_size or cfg.image_size)
    text_len = int(args.text_max_len or cfg.text_len)
    manifest = json.loads(Path(args.data_config).read_text(encoding="utf-8"))
    specs = manifest.get("eval") or manifest.get("train")
    if not specs:
        raise SystemExit("--data-config 缺少 eval/train specs")
    gen = mixture_iterator(
        specs, tok, int(tok.pad_id), text_len, image_size,
        seed=int(args.seed), shuffle_buffer=int(args.shuffle_buffer),
        augment=False)
    for _ in range(int(args.skip)):
        next(gen)

    img_feats, txt_feats, lengths = [], [], []
    teacher_i_feats, teacher_t_feats = [], []
    text_tokens, text_valids = [], []
    with torch.no_grad():
        for _ in range(int(args.rows)):
            im, tids = next(gen)
            img = (im.unsqueeze(0) if im.ndim == 3 else im).to(
                device=device, dtype=dtype)
            txt = torch.tensor([tids], dtype=torch.long, device=device)
            if args.with_teacher_pool:
                front_i = model.image_online.patch_embed
                front_t = model.text_online.patch_embed
                out_i = front_i.vision(**front_i._prepare_inputs(img.float()))
                am = None if (getattr(front_t, "native_no_mask", False)
                              or args.teacher_pool_nomask) else (
                    txt != int(tok.pad_id)).long()
                out_t = front_t.text(input_ids=txt, attention_mask=am)
                teacher_i_feats.append(out_i.pooler_output.float().cpu())
                teacher_t_feats.append(out_t.pooler_output.float().cpu())
            img_z, valid_i = model.image_online(img)
            txt_z, valid_t = model.text_online(txt, pad_id=int(tok.pad_id))
            img_feats.append(masked_mean(img_z.float(), valid_i).cpu())
            txt_feats.append(masked_mean(txt_z.float(), valid_t).cpu())
            lengths.append(int(valid_t.sum().item()))
            if args.save_text_tokens:
                text_tokens.append(txt_z.float().cpu())
                text_valids.append(valid_t.cpu())

    out = {
        "image_final_mean": torch.cat(img_feats, dim=0),
        "text_final_mean": torch.cat(txt_feats, dim=0),
        "text_length": torch.tensor(lengths, dtype=torch.long),
        **({"text_z": torch.cat(text_tokens, dim=0).to(torch.float16),
            "text_valid": torch.cat(text_valids, dim=0).bool()}
           if args.save_text_tokens else {}),
        **({"image_pool": torch.cat(teacher_i_feats, dim=0),
            "text_pool": torch.cat(teacher_t_feats, dim=0)}
           if args.with_teacher_pool else {}),
        "meta": {
            "ckpt": str(args.ckpt),
            "ckpt_sha256": _sha256(args.ckpt),
            "ckpt_step": blob.get("step") or blob.get("global_step"),
            "data_config": str(args.data_config),
            "rows": int(args.rows),
            "skip": int(args.skip),
            "seed": int(args.seed),
            "shuffle_buffer": int(args.shuffle_buffer),
            "image_size": image_size,
            "text_len": text_len,
            "tokenizer": type(tok).__name__,
            "boundary": ("只读 pooled 特征导出；masked-mean 仅作评测接口，"
                         "不训练、不证明对齐。"),
        },
    }
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    tmp = str(args.out) + ".tmp"
    torch.save(out, tmp)
    Path(tmp).replace(args.out)
    print(json.dumps(out["meta"], ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
