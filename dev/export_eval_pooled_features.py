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

import numpy as np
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
                   help="manifest JSON，默认取 eval，缺失时回退 train")
    p.add_argument("--data-split", choices=("auto", "eval", "train"), default="auto",
                   help="auto=eval or train（旧行为）；构建训练银行时显式选 train")
    p.add_argument("--rows", type=int, default=512)
    p.add_argument("--all-rows", action="store_true",
                   help="遍历单个 HF/parquet 源的完整一轮后停止；要求 shuffle=0、"
                        "skip=0，用于全量离线实例银行。默认仍取 --rows 条")
    p.add_argument("--skip", type=int, default=0)
    p.add_argument("--seed", type=int, default=123)
    p.add_argument("--shuffle-buffer", type=int, default=0,
                   help="0=关闭 buffer；>0 需与目标训练流一致，不能把 eval 常用 0 "
                        "默认用于训练窗口覆盖验证")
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
    p.add_argument("--save-text-stage-means", action="store_true",
                   help="额外保存 text 表示的分层 masked-mean：前端（head 输入）、"
                        "head 输出（pre-core）、final（core 输出）；用 forward hook "
                        "捕获，供定位共享内容在 core 还是 head/pooling 丢失")
    p.add_argument("--save-image-stage-means", action="store_true",
                   help="同上，对 image_online 保存 image_frontend_mean / "
                        "image_precore_mean，用于与文本侧做对称的分层对照")
    p.add_argument("--save-tower-means", action="store_true",
                   help="随 --with-teacher-pool 一并保存冻结塔原始 last_hidden_state 的 "
                        "masked-mean（text_tower_mean/image_tower_mean，含 last/max），"
                        "用于区分「塔内容不足」与「冻结连接器 proj 损失」")
    p.add_argument("--save-text-ids", action="store_true",
                   help="额外保存每行输入 caption token ids/valid，供冻结实例银行"
                        "重建 caption_key；默认关闭以保持旧输出契约")
    p.add_argument("--require-image-path", action="store_true",
                   help="保留并保存解码前 image.path/image_id；构建 image_path "
                        "实例银行时必须开启。缺失身份直接报错，不写空字符串")
    p.add_argument("--disable-gauge", action="store_true",
                   help="DEV (10p)：忽略 ckpt 里的 image_gauge_frame，导出编码器原始坐标"
                        "（用于分离「内容对齐」与「外部正交帧」的贡献）")
    return p.parse_args(argv)


def main(argv=None):
    args = parse_args(argv)
    if int(args.rows) < 1 and not args.all_rows:
        raise SystemExit("--rows 必须 >=1（或使用 --all-rows）")
    if int(args.skip) < 0:
        raise SystemExit("--skip 必须 >=0")
    blob = load_blob(args.ckpt)
    cfg, tok, model = build_model(blob, torch.device("cpu"), eval_mode=True,
                                  disable_gauge=bool(args.disable_gauge))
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
    manifest_path = Path(args.data_config)
    manifest_bytes = manifest_path.read_bytes()
    manifest = json.loads(manifest_bytes.decode("utf-8"))
    if args.data_split == "train":
        specs = manifest.get("train")
    elif args.data_split == "eval":
        specs = manifest.get("eval")
    else:
        specs = manifest.get("eval") or manifest.get("train")
    if not specs:
        raise SystemExit(f"--data-config 缺少 {args.data_split} specs")
    if args.all_rows:
        if len(specs) != 1:
            raise SystemExit("--all-rows 只允许单个数据源")
        if specs[0].get("type") in ("imagefolder", "flickr_entities"):
            raise SystemExit("--all-rows 目前只支持通用 HF/parquet 图文流")
        if int(specs[0].get("limit") or 0) > 0:
            raise SystemExit("--all-rows 不允许 spec.limit>0；请移除 limit 或改用有限窗口导出")
        if str(specs[0].get("text_selection", "first")) != "first":
            raise SystemExit("--all-rows 银行导出要求 text_selection=first，"
                             "保证图像码与文本商空间使用同一 caption 口径")
        if int(args.shuffle_buffer) != 0 or int(args.skip) != 0:
            raise SystemExit("--all-rows 要求 --shuffle-buffer 0 且 --skip 0；"
                             "需要随机训练窗口时请使用 --rows 有限导出")
    specs_sha256 = hashlib.sha256(
        json.dumps(specs, ensure_ascii=False, sort_keys=True).encode("utf-8")
    ).hexdigest()
    gen = mixture_iterator(
        specs, tok, int(tok.pad_id), text_len, image_size,
        seed=int(args.seed), shuffle_buffer=int(args.shuffle_buffer),
        augment=False, require_image_path=bool(args.require_image_path),
        repeat=not bool(args.all_rows))
    for _ in range(int(args.skip)):
        next(gen)

    img_feats, txt_feats, lengths = [], [], []
    front_feats, precore_feats = [], []
    front_last_feats, front_max_feats = [], []
    tower_t_feats, tower_t_last, tower_t_max = [], [], []
    tower_i_feats = []
    img_front_feats, img_precore_feats = [], []
    teacher_i_feats, teacher_t_feats = [], []
    text_tokens, text_valids = [], []
    text_ids_rows, text_id_valids = [], []
    image_paths = []
    stage, img_stage = {}, {}
    handles, img_handles = [], []
    if args.save_text_stage_means:
        def _mk_stage_hook(name):
            def _hook(_module, inputs, output):
                stage[name] = (inputs[0].detach(), output.detach())
            return _hook
        handles = [
            model.text_online.head.register_forward_hook(_mk_stage_hook("head")),
            model.text_online.core.register_forward_hook(_mk_stage_hook("core")),
        ]
    if args.save_image_stage_means:
        def _mk_img_stage_hook(name):
            def _hook(_module, inputs, output):
                img_stage[name] = (inputs[0].detach(), output.detach())
            return _hook
        img_handles = [
            model.image_online.head.register_forward_hook(_mk_img_stage_hook("head")),
            model.image_online.core.register_forward_hook(_mk_img_stage_hook("core")),
        ]
    rows_done = 0
    with torch.no_grad():
        while args.all_rows or rows_done < int(args.rows):
            try:
                item = next(gen)
            except StopIteration:
                if not args.all_rows:
                    raise
                break
            im, tids = item[:2]
            if len(item) > 2 and isinstance(item[2], dict) and "image_path" in item[2]:
                image_paths.append(str(item[2]["image_path"]))
            elif args.require_image_path:
                raise ValueError(
                    "--require-image-path 生效但当前样本未携带 image_path；"
                    "请检查 manifest 的图像字段与解码前 path")
            elif args.save_text_ids:
                image_paths.append("")
            img = (im.unsqueeze(0) if im.ndim == 3 else im).to(
                device=device, dtype=dtype)
            txt = torch.tensor([tids], dtype=torch.long, device=device)
            if args.save_text_ids:
                text_ids_rows.append(txt.detach().cpu())
                text_id_valids.append((txt != int(tok.pad_id)).detach().cpu())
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
                if args.save_tower_means:
                    th = out_t.last_hidden_state.float()
                    _tv = (txt != int(tok.pad_id))
                    tower_t_feats.append(masked_mean(th, _tv).cpu())
                    last_idx = (_tv.sum(dim=1) - 1).clamp_min(0)
                    tower_t_last.append(
                        th[torch.arange(th.shape[0]), last_idx].cpu())
                    masked = th.masked_fill(~_tv.unsqueeze(-1), float("-inf"))
                    tower_t_max.append(masked.amax(dim=1).cpu())
                    tower_i_feats.append(
                        out_i.last_hidden_state.float().mean(dim=1).cpu())
            img_z, valid_i = model.image_online(img)
            txt_z, valid_t = model.text_online(txt, pad_id=int(tok.pad_id))
            img_feats.append(masked_mean(img_z.float(), valid_i).cpu())
            txt_feats.append(masked_mean(txt_z.float(), valid_t).cpu())
            if args.save_text_stage_means:
                if "head" not in stage or "core" not in stage:
                    raise RuntimeError(
                        "text stage hooks 未触发；检查 text_online 是否经过 head/core")
                h_in, h_out = stage["head"]
                front_feats.append(masked_mean(h_in.float(), valid_t).cpu())
                precore_feats.append(masked_mean(h_out.float(), valid_t).cpu())
                # 教师目标用末位 pooler；同层 hidden 的末位/max 池化作为对照。
                last_idx = (valid_t.sum(dim=1) - 1).clamp_min(0)
                front_last_feats.append(
                    h_in[torch.arange(h_in.shape[0]), last_idx].float().cpu())
                masked = h_in.masked_fill(~valid_t.unsqueeze(-1), float("-inf"))
                front_max_feats.append(masked.amax(dim=1).float().cpu())
                stage.clear()
            if args.save_image_stage_means:
                if "head" not in img_stage or "core" not in img_stage:
                    raise RuntimeError(
                        "image stage hooks 未触发；检查 image_online 是否经过 head/core")
                h_in, h_out = img_stage["head"]
                img_front_feats.append(masked_mean(h_in.float(), valid_i).cpu())
                img_precore_feats.append(masked_mean(h_out.float(), valid_i).cpu())
                img_stage.clear()
            lengths.append(int(valid_t.sum().item()))
            if args.save_text_tokens:
                text_tokens.append(txt_z.float().cpu())
                text_valids.append(valid_t.cpu())
            rows_done += 1
            if rows_done % 500 == 0:
                print(f"[export] rows={rows_done}"
                      + (f"/{args.rows}" if not args.all_rows else "/all"),
                      flush=True)
    if rows_done < 2:
        raise SystemExit(f"特征导出仅得到 {rows_done} 行；至少需要 2 行")
    for _handle in handles:
        _handle.remove()
    for _handle in img_handles:
        _handle.remove()

    _gauge_frame = getattr(model, "_gauge_R", None)
    out = {
        "image_final_mean": torch.cat(img_feats, dim=0),
        "text_final_mean": torch.cat(txt_feats, dim=0),
        # DEV (10p)：导出实际生效的 gauge 帧，供离线反事实（raw@R0 vs raw@R_t）与
        # 帧角核验；ckpt 已删时仍可复核，避免把「帧是否被维护」绑在 ckpt 留存的运气上。
        **({"image_gauge_frame": _gauge_frame.detach().cpu().to(torch.float32)}
           if _gauge_frame is not None else {}),
        "text_length": torch.tensor(lengths, dtype=torch.long),
        **({"text_frontend_mean": torch.cat(front_feats, dim=0).to(torch.float16),
            "text_precore_mean": torch.cat(precore_feats, dim=0).to(torch.float16),
            "text_frontend_last": torch.cat(front_last_feats, dim=0).to(torch.float16),
            "text_frontend_max": torch.cat(front_max_feats, dim=0).to(torch.float16)}
           if args.save_text_stage_means else {}),
        **({"image_frontend_mean": torch.cat(img_front_feats, dim=0).to(torch.float16),
            "image_precore_mean": torch.cat(img_precore_feats, dim=0).to(torch.float16)}
           if args.save_image_stage_means else {}),
        **({"text_z": torch.cat(text_tokens, dim=0).to(torch.float16),
            "text_valid": torch.cat(text_valids, dim=0).bool()}
           if args.save_text_tokens else {}),
        **({"text_ids": torch.cat(text_ids_rows, dim=0),
            "text_ids_valid": torch.cat(text_id_valids, dim=0).bool()}
           if args.save_text_ids else {}),
        **({"image_paths": np.asarray(image_paths, dtype=np.str_)}
           if image_paths else {}),
        **({"image_pool": torch.cat(teacher_i_feats, dim=0),
            "text_pool": torch.cat(teacher_t_feats, dim=0)}
           if args.with_teacher_pool else {}),
        **({"text_tower_mean": torch.cat(tower_t_feats, dim=0).to(torch.float16),
            "text_tower_last": torch.cat(tower_t_last, dim=0).to(torch.float16),
            "text_tower_max": torch.cat(tower_t_max, dim=0).to(torch.float16),
            "image_tower_mean": torch.cat(tower_i_feats, dim=0).to(torch.float16)}
           if (args.save_tower_means and args.with_teacher_pool) else {}),
        "meta": {
            "ckpt": str(args.ckpt),
            "ckpt_sha256": _sha256(args.ckpt),
            "ckpt_step": blob.get("step") or blob.get("global_step"),
            "data_config": str(args.data_config),
            "data_config_sha256": hashlib.sha256(manifest_bytes).hexdigest(),
            "data_split": args.data_split,
            "data_specs_sha256": specs_sha256,
            "data_text_selection": (str(specs[0].get("text_selection", "first"))
                                    if len(specs) == 1 else None),
            "data_spec_limit": (int(specs[0].get("limit") or 0)
                                 if len(specs) == 1 else None),
            "save_text_ids": bool(args.save_text_ids),
            "save_text_stage_means": bool(args.save_text_stage_means),
            "save_image_stage_means": bool(args.save_image_stage_means),
            "save_tower_means": bool(args.save_tower_means),
            "require_image_path": bool(args.require_image_path),
            "rows": int(rows_done),
            "requested_rows": (None if args.all_rows else int(args.rows)),
            "all_rows": bool(args.all_rows),
            "skip": int(args.skip),
            "seed": int(args.seed),
            "shuffle_buffer": int(args.shuffle_buffer),
            "image_size": image_size,
            "text_len": text_len,
            "tokenizer": type(tok).__name__,
            "boundary": ("只读 pooled 特征导出；masked-mean 仅作评测接口，"
                         "不训练、不证明对齐。"),
            "gauge_frame_exported": _gauge_frame is not None,
            "gauge_disabled": bool(args.disable_gauge),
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
