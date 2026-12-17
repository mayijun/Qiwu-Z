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
from model.encoder import _pooled_protect_matrix, _pooled_protect_split  # noqa: E402
from model.shared_concept import masked_mean  # noqa: E402


def _sha256(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def postpool_protect_means(pre_i, final_i, pre_t, final_t, *, basis: str,
                           rank: int, mode: str = "head"):
    """对两侧已池化的 precore/final 行向量做只读坐标分配（§3.46）。

    输入均为 ``[N,d]``；不修改输入。与逐 token 分配后 masked mean 的等价性由
    Lean ``split_weighted_sum_commute`` 保证。这里不构造/修改任何模型 token 通路。
    """
    rows = (pre_i, final_i, pre_t, final_t)
    if any(x.ndim != 2 for x in rows):
        raise ValueError("post-pool protect 只接受 [N,d] 池化向量")
    if not (pre_i.shape == final_i.shape and pre_t.shape == final_t.shape):
        raise ValueError("同一侧 precore/final 的形状必须一致")
    rank = int(rank)
    if rank <= 0:
        raise ValueError("post-pool protect rank 必须 >0")
    a_i = _pooled_protect_matrix(
        basis, "image", rank, int(pre_i.size(1)), mode=mode).to(pre_i.device)
    a_t = _pooled_protect_matrix(
        basis, "text", rank, int(pre_t.size(1)), mode=mode).to(pre_t.device)
    z_i = _pooled_protect_split(pre_i.float(), final_i.float(), a_i)
    z_t = _pooled_protect_split(pre_t.float(), final_t.float(), a_t)
    return z_i, z_t


def anchor_block_proj(dim_in: int, dim_out: int, seed: int) -> torch.Tensor:
    """§2.2.171 固定 JL：返回 `[dim_out, dim_in]`，行正交（`P P^T = I`）。

    CPU + float64 生成，与 GPU RNG、ckpt 内容都无关 ⇒ 同一 `(D,k,seed)` 永远给同一 `P`。
    """
    if dim_out <= 0 or dim_out > dim_in:
        raise ValueError(f"anchor_block_dim 必须在 (0,{dim_in}] 内，得到 {dim_out}")
    gen = torch.Generator(device="cpu").manual_seed(int(seed))
    q, _ = torch.linalg.qr(torch.randn(dim_in, dim_out, generator=gen, dtype=torch.float64))
    return q.t().float()


def _anchor_block(args, teacher_i, teacher_t, model=None) -> dict:
    """§2.2.171：把两侧教师 pooler 用**同一个**固定 P 投到 k 维（不归一化）。

    优先用 ckpt 自带的 `semantic_anchor_proj`（模型侧唯一真源）；未启用时按
    `--anchor-block-dim/--anchor-block-seed` 现场构造，两者对同一 (D,k,seed) 必须逐位相同。
    """
    ti = torch.cat(teacher_i, dim=0).float()
    tt = torch.cat(teacher_t, dim=0).float()
    if ti.size(1) != tt.size(1):
        raise ValueError(f"教师两侧维度必须一致：{tuple(ti.shape)} vs {tuple(tt.shape)}")
    proj = getattr(model, "semantic_anchor_proj", None) if model is not None else None
    if proj is not None:
        if int(args.anchor_block_dim) > 0 and int(args.anchor_block_dim) != proj.size(0):
            raise SystemExit(
                f"--anchor-block-dim={args.anchor_block_dim} 与 ckpt 的 "
                f"semantic_anchor_block_dim={proj.size(0)} 不一致；不要混用两种定义")
        if ti.size(1) != proj.size(1):
            raise SystemExit(
                f"教师维 {ti.size(1)} 与 ckpt semantic_anchor_teacher_dim "
                f"{proj.size(1)} 不一致")
        return {"image_anchor_block": ti @ proj.float().t(),
                "text_anchor_block": tt @ proj.float().t()}
    if int(args.anchor_block_dim) <= 0:
        raise SystemExit("锚定块未在 ckpt 启用；需要 --anchor-block-dim > 0 现场构造")
    proj = anchor_block_proj(ti.size(1), int(args.anchor_block_dim),
                             int(args.anchor_block_seed))
    return {"image_anchor_block": ti @ proj.t(),
            "text_anchor_block": tt @ proj.t()}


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
    p.add_argument("--teacher-pool-from-target", action="store_true",
                   help="教师 pooler 改从 **target** 前端取（与训练里 "
                        "`model._native_pool_teachers` 的捕获路径同一模块）。"
                        "online 前端在 native_text_no_mask=1 时强制无 mask，而 target "
                        "前端由 native_text_no_mask_target 决定 ⇒ 两者约定可能不同，"
                        "凡是要与训练期教师目标对齐的离线标定都必须用本开关。")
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
    p.add_argument("--save-embed-means", action="store_true",
                   help="保存 patch_embed 输出（冻结塔 + 随机 MLP 连接器）的 masked-mean："
                        "image_embed_mean / text_embed_mean。该层比 frontend 少 pos_embed + "
                        "frontend 块，在 p0h 上读出高 +2.0pp（图像方向）/+5.8pp（文本方向），"
                        "且与训练无关（§6y.22）")
    p.add_argument("--save-tower-means", action="store_true",
                   help="随 --with-teacher-pool 一并保存冻结塔原始 last_hidden_state 的 "
                        "masked-mean（text_tower_mean/image_tower_mean，含 last/max），"
                        "用于区分「塔内容不足」与「冻结连接器 proj 损失」")
    p.add_argument("--save-bypass-tower-mean", action="store_true",
                   help="额外保存学生 text_online.z_bypass(source=tower) 实际使用的塔 "
                        "hidden masked-mean 为 text_bypass_tower_mean；尊重该前端的 "
                        "native_no_mask，不受 --teacher-pool-nomask 影响")
    p.add_argument("--save-text-ids", action="store_true",
                   help="额外保存每行输入 caption token ids/valid，供冻结实例银行"
                        "重建 caption_key；默认关闭以保持旧输出契约")
    p.add_argument("--require-image-path", action="store_true",
                   help="保留并保存解码前 image.path/image_id；构建 image_path "
                        "实例银行时必须开启。缺失身份直接报错，不写空字符串")
    p.add_argument("--disable-gauge", action="store_true",
                   help="DEV (10p)：忽略 ckpt 里的 image_gauge_frame，导出编码器原始坐标"
                        "（用于分离「内容对齐」与「外部正交帧」的贡献）")
    p.add_argument("--model-frame", action="store_true",
                   help="用模型自带的 pooled_frame（§2.2.154）导出 "
                        "text_final_mean_model_framed；要求 ckpt 启用该模块")
    p.add_argument("--teacher-anchor", action="store_true",
                   help="用 ckpt 里的教师锚定流式帧（§2.2.156）导出 image_anchor/"
                        "text_anchor（教师空间 768 维）；要求启用 teacher_anchor_frame")
    p.add_argument("--anchor-block-dim", type=int, default=0,
                   help="§2.2.171 语义锚定块：把冻结教师 pooler 用**同一个**固定 JL "
                        "投影投到 k 维（0=关闭；建议 512）。两侧共享同一 P，对齐由构造给出；"
                        "不归一化（实测 LN/逐维标准化都更差）。导出 image_anchor_block/"
                        "text_anchor_block，不改训练路径与损失")
    p.add_argument("--anchor-block-seed", type=int, default=20261211,
                   help="§2.2.171 固定 JL 的种子（CPU 生成、与 GPU RNG 无关）")
    p.add_argument("--native-pool-readout", action="store_true",
                   help="用 ckpt 自带的 native_pool 适配器（native_pool_image/text，"
                        "native_pool_distill 直接训练的那个 256→教师维线性读出）导出 "
                        "image_np_readout/text_np_readout（教师维空间）。"
                        "这是**零拟合**读出：适配器权重来自 ckpt，不再用 eval 行估计任何映射")
    p.add_argument("--sample-pool-tap", action="store_true",
                   help="导出被 pooled 侧损失直接监督的那个 tap：`model.sample_pool`"
                        "（sample_pool_kind=crossattn/attn 时的学习式池化）输出，"
                        "键为 image_sample_pool/text_sample_pool。此前该 tap 从未被导出，"
                        "所有读出只看 masked-mean，导致 pooled 侧机制无法被审计。"
                        "sample_pool_kind=mean 时该模块不存在，会打印 WARN 且不写键")
    p.add_argument("--postpool-protect-basis", default="",
                   help="DEV §2.2.163/§3.46：只对**已池化**的 precore/final 做斜投影"
                        "分配，新增 image/text_postpool_protect_mean；不改变编码器 token、"
                        "训练损失、reader/decoder 或旧 final/precore 键。需同时开 "
                        "--save-image-stage-means 与 --save-text-stage-means")
    p.add_argument("--postpool-protect-rank", type=int, default=64,
                   help="post-pool 保护秩 k（默认 64；须 <= npz 列数与模型 dim）")
    p.add_argument("--postpool-protect-mode", choices=("head", "core"), default="head",
                   help="head=保护标准化 head 读出泛函（推荐/已测）；core=历史口径")
    p.add_argument("--frame", default="",
                   help="跨模态定帧 npz（dev/probe.py cross_modal_frame --save-frame）；"
                        "额外导出 *_final_mean_framed 键，默认不写旧键")
    p.add_argument("--text-protocol", choices=("auto", "nomask", "masked"),
                   default="auto",
                   help="覆盖在线学生文本塔的 attention_mask 协议（只影响本次导出，"
                        "不改 ckpt/权重）；auto=沿用 ckpt cfg。用于把「读出协议」"
                        "与「训练改变权重」分离")
    p.add_argument("--anchor-block-selftest", action="store_true",
                   help="只跑 §2.2.171 固定 JL 的 CPU 自检（不读 ckpt/数据）："
                        "行正交、k=D 时余弦精确保持、k<D 时畸变量级")
    return p.parse_args(argv)


def _anchor_block_selftest() -> int:
    torch.manual_seed(0)
    D = 768
    g = torch.Generator().manual_seed(1)
    u = torch.randn(64, D, generator=g)
    v = torch.randn(64, D, generator=g)
    cos = torch.nn.functional.cosine_similarity(u, v, dim=1)
    for k in (D, 512, 256):
        P = anchor_block_proj(D, k, 20261211)
        eye_err = float((P @ P.t() - torch.eye(k)).abs().max())
        cos_k = torch.nn.functional.cosine_similarity(u @ P.t(), v @ P.t(), dim=1)
        d = (cos_k - cos).abs()
        print(f"k={k:4d}  ‖PPᵀ−I‖max={eye_err:.2e}  "
              f"cos 偏差 mean={float(d.mean()):.4f} max={float(d.max()):.4f}")
        if k == D and eye_err > 1e-5:
            raise SystemExit("SELFTEST_FAIL: k=D 时 P 不是正交方阵")
        if k == D and float(d.max()) > 1e-5:
            raise SystemExit("SELFTEST_FAIL: k=D 时余弦未被精确保持（A1 的代码前提）")
    print("SELFTEST_OK")
    return 0


def main(argv=None):
    args = parse_args(argv)
    if args.anchor_block_selftest:
        return _anchor_block_selftest()
    if int(args.rows) < 1 and not args.all_rows:
        raise SystemExit("--rows 必须 >=1（或使用 --all-rows）")
    if int(args.skip) < 0:
        raise SystemExit("--skip 必须 >=0")
    if args.postpool_protect_basis:
        if not (args.save_image_stage_means and args.save_text_stage_means):
            raise SystemExit("--postpool-protect-basis 需要同时开启 "
                              "--save-image-stage-means 与 --save-text-stage-means")
        if int(args.postpool_protect_rank) <= 0:
            raise SystemExit("--postpool-protect-rank 必须 >0")
    blob = load_blob(args.ckpt)
    cfg, tok, model = build_model(blob, torch.device("cpu"), eval_mode=True,
                                  disable_gauge=bool(args.disable_gauge))
    if tok is None or not hasattr(tok, "pad_id"):
        raise SystemExit("ckpt 缺少可恢复的 tokenizer_meta（需要 pad_id）")
    device = torch.device(args.device)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise SystemExit("--device cuda 但 CUDA 不可用")
    if (args.postpool_protect_basis and not args.disable_gauge
            and getattr(model, "_gauge_R", None) is not None):
        raise SystemExit("post-pool 保护基绑定原始坐标；该 ckpt 启用了 image_gauge。"
                          "请用 --disable-gauge 导出同一原始坐标口径，或先在该 gauge "
                          "下重新标定基；不会静默混用 pre-gauge precore 与 post-gauge final")
    model.to(device)
    model.eval()
    if args.dtype == "float32":
        model.float()
    elif args.dtype == "bfloat16":
        model.bfloat16()
    dtype = next(model.parameters()).dtype
    _front = getattr(getattr(model, "text_online", None), "patch_embed", None)
    if args.text_protocol != "auto":
        if _front is None or not hasattr(_front, "native_no_mask"):
            raise SystemExit("--text-protocol 只支持带 native_no_mask 的 SigLIP 文本前端")
        _front.native_no_mask = (args.text_protocol == "nomask")
    # v136：`auto` 也要记录**实际生效**的协议（能从模型读出就不该留 None）；读不出时
    # 声明为 unrecorded——它与任何已声明绑定都不相等，读取侧因此 fail-closed。
    text_protocol_effective = (bool(_front.native_no_mask)
                               if _front is not None and hasattr(_front, "native_no_mask")
                               else None)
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
    img_embed_feats, txt_embed_feats = [], []
    front_last_feats, front_max_feats = [], []
    tower_t_feats, tower_t_last, tower_t_max = [], [], []
    bypass_tower_t_feats = []
    tower_i_feats = []
    img_front_feats, img_precore_feats = [], []
    teacher_i_feats, teacher_t_feats = [], []
    text_tokens, text_valids = [], []
    text_ids_rows, text_id_valids = [], []
    image_paths = []
    sp_i, sp_t = [], []
    stage, img_stage = {}, {}
    embed_stage = {}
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
    if args.save_embed_means:
        def _mk_embed_hook(name):
            def _hook(_module, _inputs, output):
                embed_stage[name] = output.detach()
            return _hook
        handles.append(model.text_online.patch_embed.register_forward_hook(
            _mk_embed_hook("text")))
        img_handles.append(model.image_online.patch_embed.register_forward_hook(
            _mk_embed_hook("image")))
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
                if args.teacher_pool_from_target:
                    # 与训练期 `_native_pool_teachers` 完全同源：target 前端的 pooler。
                    front_i = model.image_target.patch_embed
                    front_t = model.text_target.patch_embed
                else:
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
            if args.save_bypass_tower_mean:
                _zbf = getattr(getattr(model, "text_online", None), "z_bypass", None)
                if _zbf is not None and getattr(
                        model.text_online, "z_bypass_source", "") != "tower":
                    raise SystemExit(
                        "--save-bypass-tower-mean 要求已有 text z_bypass 的 source=tower；"
                        "p0h 初始化 ckpt 尚无 z_bypass 时允许导出其前端协议")
                _bt_front = model.text_online.patch_embed
                if getattr(_bt_front, "text", None) is None:
                    raise SystemExit("--save-bypass-tower-mean 需要 SigLIP 文本塔")
                _bt_valid = txt != int(tok.pad_id)
                _bt_out = _bt_front.text(
                    input_ids=txt,
                    attention_mask=(None if getattr(_bt_front, "native_no_mask", False)
                                    else _bt_valid.long()))
                bypass_tower_t_feats.append(
                    masked_mean(_bt_out.last_hidden_state.float(), _bt_valid).cpu())
            img_z, valid_i = model.image_online(img)
            txt_z, valid_t = model.text_online(txt, pad_id=int(tok.pad_id))
            img_feats.append(masked_mean(img_z.float(), valid_i).cpu())
            txt_feats.append(masked_mean(txt_z.float(), valid_t).cpu())
            if args.sample_pool_tap:
                _sp = getattr(model, "sample_pool", None)
                if _sp is not None:
                    # 与 training/losses.sample_pooled 同一口径：query dtype 对齐后
                    # 由池化模块自身做 device/dtype 归一。
                    _sp_dt = _sp.query.dtype
                    with torch.no_grad():
                        sp_i.append(_sp(img_z.to(dtype=_sp_dt), valid_i).float().cpu())
                        sp_t.append(_sp(txt_z.to(dtype=_sp_dt), valid_t).float().cpu())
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
            if args.save_embed_means:
                if "image" not in embed_stage or "text" not in embed_stage:
                    raise RuntimeError(
                        "embed hooks 未触发；检查 patch_embed 是否被调用")
                img_embed_feats.append(
                    masked_mean(embed_stage["image"].float(), valid_i).cpu())
                txt_embed_feats.append(
                    masked_mean(embed_stage["text"].float(), valid_t).cpu())
                embed_stage.clear()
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
    if getattr(args, "sample_pool_tap", False) and not (sp_i and sp_t):
        print("WARN --sample-pool-tap 生效但 ckpt 没有 sample_pool 模块"
              f"（sample_pool_kind={getattr(cfg, 'sample_pool_kind', '?')!r}）；"
              "未写 image_sample_pool/text_sample_pool", flush=True)
    for _handle in handles:
        _handle.remove()
    for _handle in img_handles:
        _handle.remove()

    _gauge_frame = getattr(model, "_gauge_R", None)
    _frame_meta = {}
    _model_framed_t = None
    if getattr(args, "model_frame", False):
        _pf = getattr(model, "pooled_frame", None)
        if _pf is None:
            raise SystemExit("--model-frame 要求模型启用 pooled_frame（§2.2.154）")
        _refresh = getattr(_pf, "refresh_if_dirty", None)
        if _refresh is not None:
            # §2.2.155 流式帧：矩已更新但未重算时先闭式 refresh，保证导出用当前帧。
            _refresh()
        _w = _pf.weight.detach().float().cpu()
        _model_framed_t = torch.cat(txt_feats, dim=0).float() @ _w.t()
        _frame_meta = {"model_frame": True}
    _anchor_i = _anchor_t = None
    if getattr(args, "teacher_anchor", False):
        _ta = getattr(model, "teacher_anchor", None)
        if _ta is None:
            raise SystemExit(
                "--teacher-anchor 要求 ckpt 启用 teacher_anchor_frame（§2.2.156）")
        _ta.refresh_if_dirty()
        _res = _ta.apply(torch.cat(img_feats, dim=0).float(),
                         torch.cat(txt_feats, dim=0).float())
        if _res is None:
            print("[warn] teacher_anchor 未拟合（rows<min_rows），不写 anchor 键",
                  flush=True)
        else:
            _anchor_i, _anchor_t = (x.cpu() for x in _res)
            _frame_meta.update({"teacher_anchor": True,
                                "teacher_anchor_rows": int(_ta.rows.item())})
    _np_i = _np_t = None
    _np_sp_i = _np_sp_t = None
    if getattr(args, "native_pool_readout", False):
        # 零拟合读出：直接用 ckpt 里的 native_pool 适配器（被 native_pool_distill
        # 训练的那个线性映射），不在 eval 行上估计任何东西。
        _npi = getattr(model, "native_pool_image", None)
        _npt = getattr(model, "native_pool_text", None)
        if _npi is None or _npt is None:
            raise SystemExit(
                "--native-pool-readout 要求 ckpt 含 native_pool_image/text 适配器"
                "（训练时 native_pool_distill_weight>0）")
        # 特征累积在 CPU 上，而模型可能在 cuda/bf16；按适配器自身的 device/dtype 对齐，
        # 再搬回 CPU。否则会 "Expected all tensors to be on the same device"。
        # ClosedFormAdapter（§2.2.119 9k）没有可训练参数、W 在 buffer 里，故参数取不到时
        # 退回 weight buffer / 首个 buffer，否则会误判成 cpu+fp32 而与前向权重设备不匹配。
        _np_p = next(_npi.parameters(), None)
        if _np_p is None:
            _np_p = getattr(_npi, "weight", None)
            if not isinstance(_np_p, torch.Tensor):
                _np_p = next(_npi.buffers(), None)
        _np_dev = _np_p.device if _np_p is not None else torch.device("cpu")
        _np_dt = _np_p.dtype if _np_p is not None else torch.float32
        with torch.no_grad():
            _np_i = _npi(torch.cat(img_feats, dim=0).float().to(
                device=_np_dev, dtype=_np_dt)).float().cpu()
            _np_t = _npt(torch.cat(txt_feats, dim=0).float().to(
                device=_np_dev, dtype=_np_dt)).float().cpu()
        _frame_meta.update({"native_pool_readout": True,
                            "native_pool_readout_dim": int(_np_i.size(1))})
        # 适配器被训练在哪个 tap 上，就在哪个 tap 上评（§C560）：sample_pool tap
        # 存在时额外导出适配器作用在它上面的读出，避免"训练在 A、测量在 B"。
        if sp_i and sp_t:
            with torch.no_grad():
                _np_sp_i = _npi(torch.cat(sp_i, dim=0).float().to(
                    device=_np_dev, dtype=_np_dt)).float().cpu()
                _np_sp_t = _npt(torch.cat(sp_t, dim=0).float().to(
                    device=_np_dev, dtype=_np_dt)).float().cpu()
            _frame_meta.update({"native_pool_readout_on_sample_pool": True})
        if hasattr(_npi, "fitted") and not bool(_npi.fitted):
            # 闭式适配器在 warmup 前 weight 恒为 0；此时读出=全零，检索必然落在 chance，
            # 不能让这种"未拟合"被误读成"Z 里没有身份"。
            print("WARN native_pool adapter fitted=False（读出为全零，读数不可解释）",
                  flush=True)
    if args.frame:
        import numpy as _np
        with _np.load(args.frame) as _fr:
            _method = str(_fr["method"])
            _mx = torch.from_numpy(_fr["mx"]).float()
            _sx = torch.from_numpy(_fr["sx"]).float()
            _my = torch.from_numpy(_fr["my"]).float()
            _sy = torch.from_numpy(_fr["sy"]).float()
            _xt = (torch.cat(txt_feats, dim=0).float() - _mx) / _sx
            _yi = (torch.cat(img_feats, dim=0).float() - _my) / _sy
            if _method == "cca":
                _a = torch.from_numpy(_fr["a"]).float()
                _b = torch.from_numpy(_fr["b"]).float()
                _framed_t = _xt @ _a
                _framed_i = _yi @ _b
            else:
                _w = torch.from_numpy(_fr["w"]).float()
                _framed_t = _xt @ _w
                _framed_i = None
            _frame_meta.update({"frame": str(args.frame), "frame_method": _method})
    postpool_i = postpool_t = None
    postpool_meta = {}
    if args.postpool_protect_basis:
        # 只变换已池化的两个向量；编码器 token 与旧 final/precore 键保持原样。
        # S5 `split_weighted_sum_commute`：这与逐 token 分配后的 masked mean 代数相同。
        _rank = int(args.postpool_protect_rank)
        _mode = str(args.postpool_protect_mode)
        _basis = str(args.postpool_protect_basis)
        _pre_i = torch.cat(img_precore_feats, dim=0).float()
        _pre_t = torch.cat(precore_feats, dim=0).float()
        _final_i = torch.cat(img_feats, dim=0).float()
        _final_t = torch.cat(txt_feats, dim=0).float()
        postpool_i, postpool_t = postpool_protect_means(
            _pre_i, _final_i, _pre_t, _final_t,
            basis=_basis, rank=_rank, mode=_mode)
        postpool_meta.update({
            "enabled": True,
            "basis": _basis,
            "basis_sha256": _sha256(_basis),
            "rank": _rank,
            "mode": _mode,
            "inputs": ["image_precore_mean", "image_final_mean",
                       "text_precore_mean", "text_final_mean"],
            "scope": "post-pool readout only; no token/loss/reader/decoder intervention",
            "lean": "PooledSubspaceSplit.split_weighted_sum_commute",
        })
    out = {
        "image_final_mean": torch.cat(img_feats, dim=0),
        "text_final_mean": torch.cat(txt_feats, dim=0),
        # 可选：按已标定的跨模态帧导出对齐后的 pooled 特征（只增加值，不改旧键）。
        **({"text_final_mean_framed": _framed_t} if args.frame else {}),
        **({"text_final_mean_model_framed": _model_framed_t}
           if _model_framed_t is not None else {}),
        **({"image_final_mean_framed": _framed_i}
           if (args.frame and _framed_i is not None) else {}),
        **({"image_anchor": _anchor_i, "text_anchor": _anchor_t}
           if (_anchor_i is not None and _anchor_t is not None) else {}),
        **({"image_np_readout": _np_i, "text_np_readout": _np_t}
           if (_np_i is not None and _np_t is not None) else {}),
        **({"image_np_readout_on_sample_pool": _np_sp_i,
            "text_np_readout_on_sample_pool": _np_sp_t}
           if (_np_sp_i is not None and _np_sp_t is not None) else {}),
        # pooled 侧损失真正监督的 tap（默认不导出；sample_pool_kind=mean 时不存在）。
        **({"image_sample_pool": torch.cat(sp_i, dim=0),
            "text_sample_pool": torch.cat(sp_t, dim=0)}
           if (sp_i and sp_t) else {}),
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
        **({"image_postpool_protect_mean": postpool_i,
            "text_postpool_protect_mean": postpool_t}
           if postpool_i is not None else {}),
        **({"image_embed_mean": torch.cat(img_embed_feats, dim=0).to(torch.float16),
            "text_embed_mean": torch.cat(txt_embed_feats, dim=0).to(torch.float16)}
           if args.save_embed_means else {}),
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
        **(_anchor_block(args, teacher_i_feats, teacher_t_feats, model)
           if (args.with_teacher_pool
               and (args.anchor_block_dim > 0
                    or getattr(model, "semantic_anchor_proj", None) is not None)) else {}),
        **({"text_tower_mean": torch.cat(tower_t_feats, dim=0).to(torch.float16),
            "text_tower_last": torch.cat(tower_t_last, dim=0).to(torch.float16),
            "text_tower_max": torch.cat(tower_t_max, dim=0).to(torch.float16),
            "image_tower_mean": torch.cat(tower_i_feats, dim=0).to(torch.float16)}
           if (args.save_tower_means and args.with_teacher_pool) else {}),
        **({"text_bypass_tower_mean": torch.cat(bypass_tower_t_feats, dim=0)
            .to(torch.float16)} if args.save_bypass_tower_mean else {}),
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
            "save_embed_means": bool(args.save_embed_means),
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
            "native_pool_readout": bool(getattr(args, "native_pool_readout", False)),
            "sample_pool_tap": bool(getattr(args, "sample_pool_tap", False)),
            "sample_pool_kind_effective": str(getattr(cfg, "sample_pool_kind", "")),
            "sample_pool_tap_written": bool(sp_i and sp_t),
            "text_protocol": str(args.text_protocol),
            "text_protocol_effective": text_protocol_effective,
            **({"postpool_protect": postpool_meta}
               if args.postpool_protect_basis else {}),
            **_frame_meta,
        },
    }
    # v134/v135 声明式身份：帧 + 预处理协议 + tap。帧身份用 ckpt 内容哈希（不是路径，
    # 路径会变）；preprocessing_id 是规范化字符串，供 readout_routing.route_with_claim
    # 做字符串相等比较（v133：协议不同时 top1 掉到 5%，必须可声明、可拒绝）。
    _meta = out["meta"]
    _meta["frame_id"] = _meta["ckpt_sha256"]
    if args.postpool_protect_basis:
        # 同一 ckpt 可按 npz/rank/mode 产生不同 post-pool 读出，身份不能只绑 ckpt。
        _pp = _meta["postpool_protect"]
        _meta["frame_id"] = hashlib.sha256(
            f"{_meta['ckpt_sha256']}|postpool:{_pp['basis_sha256']}|"
            f"k={_pp['rank']}|mode={_pp['mode']}".encode("utf-8")).hexdigest()
    _meta["preprocessing"] = {
        "text_protocol": str(args.text_protocol),
        "text_protocol_effective": text_protocol_effective,
        "image_size": int(image_size),
        "text_len": int(text_len),
        "augment": False,          # 导出是确定性视图（v120：增强与否不可混读）
        "tokenizer": type(tok).__name__,
    }
    _eff = ("unrecorded" if text_protocol_effective is None
            else str(bool(text_protocol_effective)))
    _meta["preprocessing"]["text_protocol_effective"] = (
        None if text_protocol_effective is None else bool(text_protocol_effective))
    _meta["preprocessing"]["declared"] = text_protocol_effective is not None
    _meta["preprocessing_id"] = (
        f"text={_meta['preprocessing']['text_protocol']}"
        f";eff={_eff};img={int(image_size)}"
        f";len={int(text_len)};aug=0;tok={type(tok).__name__}")
    _meta["taps"] = sorted(k for k in out if k != "meta")
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    tmp = str(args.out) + ".tmp"
    torch.save(out, tmp)
    Path(tmp).replace(args.out)
    print(json.dumps(out["meta"], ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
