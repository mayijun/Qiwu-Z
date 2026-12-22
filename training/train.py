"""训练入口：数据源装配 + 训练循环 + 可选 checkpoint 落盘。

用法（CPU 冒烟）：
    .venv/bin/python -m training.train --preset tiny --steps 150 --tokenizer char --encoder transformer --decoder transformer
用法（中型，默认）：
    .venv/bin/python -m training.train --preset 0.3b --tokenizer llada --encoder transformer --trunk-backbone transformer --decoder transformer
用法（缩放）：
    .venv/bin/python -m training.train --preset base --dim 512 --depth 12 --steps 2000
"""

import argparse
import dataclasses
import hashlib
import json
import math
import os
import random
import sys
import time
from collections import deque
from pathlib import Path

import numpy as np
import torch
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel as DDP

from data_prepare.hf_datasets import (
    LLaDATokenizer,
    SigLIPTokenizer,
    ensure_special_tokens,
    load_hf_tokenizer,
    mixture_iterator,
    prefetch_iterator,
    real_batch_fn,
    real_batch_iterator,
)
from data_prepare.synthetic import (
    CharTokenizer, build_count_dataset, build_dataset, synthetic_batch_fn)
from evaluation.health import assert_health, collect_health_stats
from evaluation.metrics import evaluate, evaluate_real
from model import PRESETS, MultimodalJEPA, build_config
from model.encoder import SSMBranchReadout
from model.config import (
    config_from_checkpoint, content_word_ids_from_spec, snc_answer_ids_from_spec,
    text_mask_ratio_of, validate_cross_modal_config, validate_tokenizer_frontend)
from model.representation import update_target
from training.update_scope import (
    activate_update_scope, resolve_update_scope, scope_stats,
    validate_distributed_scope, validate_param_partition)
from training.losses import (
    block_mask_patches,
    co_train_guard_enabled,
    cosine_loss,
    covariance_rank_evidence,
    curriculum_stage,
    mask_patches,
    mask_text,
    maybe_autocast,
    pac_anchor_prob,
    valid_token_rows,
)
from training.train_config import DEFAULTS


class StationarityTracker:
    """§3.4.2 指标动态门控的跨步平稳性追踪器（math.md / Lean CurriculumDynamicGating）。

    维护目标编码器输出质心 Z_tgt 的滑窗，每步计算 drift_t = ‖EMA_now − EMA_{t−w}‖
    的有限窗近似（窗口后段均值 vs 前段均值的 ℓ2 距离）。性质：
      - O(d) 内存（只存质心向量，不存 batch/token 全量），每步标量更新；
      - 全部 detach、不建反传图、不做集合通信 → batch=1/2/4 小 batch 可用；
      - dynamic_gating=False 时不实例化（零开销，逐字等价旧行为）；
      - 前 2 步 drift 为 None（无历史可比），门控按「未平稳」处理（不误推进）。
    drift 以 one-step-lag 喂给 curriculum_gates：第 t 步的门控用 <t 的历史 drift，
    避免自指（不能用本步刚算出的质心给本步门控）。
    """

    def __init__(self, window: int):
        self.window = max(2, int(window))
        self._buf: "deque[np.ndarray]" = deque(maxlen=self.window)

    def update(self, centroid) -> None:
        if isinstance(centroid, torch.Tensor):
            # 保留在原 device 上，避免每个 microbatch 在 backward 前强制 GPU→CPU
            # 同步；drift() 每个 optimizer step 只取回一个标量。
            centroid = centroid.detach().float()
        else:
            centroid = np.asarray(centroid, dtype=np.float32)
        self._buf.append(centroid)

    def drift(self):
        if len(self._buf) < 2:
            return None
        half = max(1, len(self._buf) // 2)
        if isinstance(self._buf[0], torch.Tensor):
            arr = torch.stack(list(self._buf))  # [n, d]，与目标编码器同 device
            recent = arr[-half:].mean(0)
            past = arr[:half].mean(0)
            return float(torch.linalg.vector_norm(recent - past).item())
        arr = np.stack(self._buf)
        recent = arr[-half:].mean(0)
        past = arr[:half].mean(0)
        return float(np.linalg.norm(recent - past))


def setup_distributed():
    """按 torchrun 环境变量初始化分布式；未提供时退回单进程（rank=0, world_size=1）。

    返回 (rank, world_size, device)。多卡时按 LOCAL_RANK 绑定 CUDA 设备，
    `torchrun --nproc_per_node=N -m training.train ...` 即可启动。
    """
    if "RANK" not in os.environ:
        return 0, 1, torch.device("cuda" if torch.cuda.is_available() else "cpu")
    rank = int(os.environ["RANK"])
    world_size = int(os.environ["WORLD_SIZE"])
    local_rank = int(os.environ["LOCAL_RANK"])
    if torch.cuda.is_available():
        torch.cuda.set_device(local_rank)
        device = torch.device(f"cuda:{local_rank}")
    else:
        device = torch.device("cpu")
    dist.init_process_group(backend="nccl" if torch.cuda.is_available() else "gloo")
    return rank, world_size, device


def _unwrap(model):
    """DDP 包装下取回裸模型。访问 cfg / 子模块 / state_dict / update_target 时用，
    只有前向（model(...)）必须走 DDP 包装以同步梯度。"""
    return model.module if isinstance(model, DDP) else model


def build_param_groups(model, lr):
    """PAC 分层 lr（§3.4「分层 lr（软锚定）」）。

    锚编码器低 lr、新编码器/新解码器高 lr（~3×）、Z/共享层基准 lr；
    解码器是模态专属解释器（§4.2(a)），
    新模态接入时其解码器应与新编码器同档高 lr；锚解码器仍归 shared（S2 起 ×0.1 防漂移）。
    """
    cfg = model.cfg
    anchor_enc = model.image_online if cfg.anchor_modality == "image" else model.text_online
    new_enc = model.text_online if cfg.anchor_modality == "image" else model.image_online
    new_dec = model.text_decoder if cfg.anchor_modality == "image" else model.image_decoder
    shared_ids = set()
    if model.shared_online is not None:
        shared_ids = {id(p) for p in model.shared_online.parameters()}
    # 仅排除 C18 明确冻结的在线前端；既有冻结塔保留原参数组顺序，避免旧
    # optimizer state_dict 恢复时发生位置漂移。
    c18_frozen_ids = getattr(model, "_c18_frozen_param_ids", set())
    anchor_params = [p for p in anchor_enc.parameters()
                     if id(p) not in shared_ids and id(p) not in c18_frozen_ids]
    new_params = [p for p in new_enc.parameters()
                  if id(p) not in shared_ids and id(p) not in c18_frozen_ids]
    new_dec_params = list(new_dec.parameters())
    anchor_ids = {id(p) for p in anchor_params}
    new_ids = {id(p) for p in new_params}
    new_dec_ids = {id(p) for p in new_dec_params}
    if str(getattr(cfg, "adaptive_frame", "off") or "off") == "learnable":
        # 共享 Uθ 同时被两个编码器引用；固定归入 anchor 组并从 new 组剔除，
        # 避免同一参数出现在多个 optimizer param group。
        _af_u = model.image_online.adaptive_frame.U
        _af_uid = id(_af_u)
        if not any(id(p) == _af_uid for p in anchor_params):
            anchor_params.append(_af_u)
        new_params = [p for p in new_params if id(p) != _af_uid]
        anchor_ids.add(_af_uid)
        new_ids.discard(_af_uid)
    rest = [
        p for p in model.parameters()
        if id(p) not in c18_frozen_ids
        and id(p) not in anchor_ids and id(p) not in new_ids
        and id(p) not in new_dec_ids
    ]
    # §2.2.28：attention query 的梯度在近似均匀 softmax 下远小于 head/core，
    # 用独立参数组放大 lr；mean 池化时 sample_pool 为 None，不产生新组。
    pool_params = []
    if getattr(model, "sample_pool", None) is not None:
        pool_params = list(model.sample_pool.parameters())
    pool_ids = {id(p) for p in pool_params}
    if pool_ids:
        rest = [p for p in rest if id(p) not in pool_ids]
    readout_scale = float(getattr(cfg, "ssm_readout_lr_scale", 1.0))
    readout_params = []
    if readout_scale != 1.0:
        # 只选 SSM 分支读出，不能按名称误伤 PsiLayer.readout 等其他模块。
        readout_param_ids = {
            id(p)
            for module in model.modules()
            if isinstance(module, SSMBranchReadout)
            for p in module.parameters() if p.requires_grad
        }
        readout_params = [p for p in model.parameters()
                          if id(p) in readout_param_ids]
    readout_ids = {id(p) for p in readout_params}
    readout_by_source = {name: [] for name in
                         ("anchor", "new", "new_decoder", "shared")}
    if readout_ids:
        groups_before_readout = [anchor_params, new_params, new_dec_params, rest]
        source_ids = [anchor_ids, new_ids, new_dec_ids]
        for params in groups_before_readout:
            params[:] = [p for p in params if id(p) not in readout_ids]
        for p in readout_params:
            pid = id(p)
            source = "shared"
            for name, ids in zip(("anchor", "new", "new_decoder"), source_ids):
                if pid in ids:
                    source = name
                    break
            readout_by_source[source].append(p)
    groups = [
        {"name": "anchor", "params": anchor_params, "lr": lr, "base_lr": lr},
        {"name": "new", "params": new_params, "lr": lr * cfg.pac_new_lr_scale,
         "base_lr": lr * cfg.pac_new_lr_scale},
        {"name": "new_decoder", "params": new_dec_params, "lr": lr * cfg.pac_new_lr_scale,
         "base_lr": lr * cfg.pac_new_lr_scale},
        {"name": "shared", "params": rest, "lr": lr, "base_lr": lr},
    ]
    if pool_params:
        _pool_scale = float(getattr(cfg, "sample_pool_lr_scale", 10.0))
        groups.append({"name": "sample_pool", "params": pool_params,
                       "lr": lr * _pool_scale, "base_lr": lr * _pool_scale})
    # DEV §2.2.119.2：CPD 线性适配器是冻结教师目标的线性探针；它的收敛时标必须
    # 显著短于帧移动时标，否则「适配器还没拟合」会伪装成「机制无定帧力」。
    _cpd_mult = float(getattr(cfg, "cross_pool_distill_lr_mult", 1.0) or 1.0)
    if _cpd_mult != 1.0 and getattr(model, "cross_pool_distill", None) is not None:
        cpd_ids = {id(p) for p in model.cross_pool_distill.parameters()}
        cpd_params = [p for p in model.parameters() if id(p) in cpd_ids and p.requires_grad]
        if cpd_params:
            groups = [dict(g, params=[p for p in g["params"] if id(p) not in cpd_ids])
                      for g in groups]
            groups.append({"name": "cross_pool_distill", "params": cpd_params,
                           "lr": lr * _cpd_mult, "base_lr": lr * _cpd_mult})
    if str(getattr(cfg, "adaptive_frame", "off") or "off") == "learnable":
        # Uθ 是独立的坐标帧参数，不随 PAC new/anchor 组的学习率缩放。
        _af_u = model.image_online.adaptive_frame.U
        _af_params = [_af_u] if _af_u.requires_grad else []
        if _af_params:
            for g in groups:
                g["params"] = [p for p in g["params"] if id(p) != id(_af_u)]
            groups.append({"name": "adaptive_frame_U", "params": _af_params,
                           "lr": lr, "base_lr": lr})
    for source, params in readout_by_source.items():
        if not params:
            continue
        base_lr = lr * readout_scale
        if source in ("new", "new_decoder"):
            base_lr *= float(cfg.pac_new_lr_scale)
        groups.append({"name": f"readout_{source}", "params": params,
                       "lr": base_lr, "base_lr": base_lr})
    return groups


def lr_schedule_factor(step, total_steps, cfg):
    """C645：可选 warmup + cosine 的全局 lr 系数（默认关闭时恒为 1.0）。

    只缩放 param_group 的 ``base_lr``，不改 PAC 的 z 缩放；关闭时调用方直接返回，
    因此旧路径逐字等价。
    """
    warm = int(getattr(cfg, "lr_warmup_steps", 0) or 0)
    cosine = bool(getattr(cfg, "lr_cosine", False))
    if warm <= 0 and not cosine:
        return 1.0
    t = float(step)
    total = max(1, int(total_steps))
    if warm > 0 and t < warm:
        return (t + 1.0) / float(warm)
    if not cosine:
        return 1.0
    span = max(1.0, float(total - warm))
    prog = min(1.0, max(0.0, (t - warm) / span))
    lo = float(getattr(cfg, "lr_min_ratio", 0.1))
    return lo + (1.0 - lo) * 0.5 * (1.0 + math.cos(math.pi * prog))


def apply_pac_schedule(optimizer, step, total_steps, cfg):
    """PAC 阶段 lr 缩放（§3.4 表）：S2（50–90%）起 Z/共享层 lr ×pac_z_lr_scale。

    C645 起叠加可选的 warmup/cosine 全局系数（默认关 = 逐字旧行为）。
    """
    factor = lr_schedule_factor(step, total_steps, cfg)
    if not cfg.pac_enabled and factor == 1.0:
        return
    t = step / max(1, total_steps)
    z_scale = cfg.pac_z_lr_scale if (cfg.pac_enabled and 0.5 <= t < 0.9) else 1.0
    for g in optimizer.param_groups:
        name = g.get("name", "")
        g.setdefault("base_lr", g["lr"])
        g["lr"] = g["base_lr"] * (
            z_scale if name in ("shared", "readout_shared") else 1.0) * factor


def freeze_teacher_key_query_head(model):
    """§2.2.49：冻结共享线性 query 读出，并排除出优化器参数组。

    只适用于 `teacher_key_contrast_kind=linear` 且 `shared=True`。冻结后任何
    teacher-key 损失的下降只能来自内容 Z，不能来自读出头；bias 不参与该损失
    （query 由队列中心化吸收常数偏置）。
    """
    head = getattr(model, "teacher_key_head", None)
    if head is None:
        raise RuntimeError("teacher_key_query_frozen 需要已创建的 teacher_key_head")
    frozen = set(getattr(model, "_c18_frozen_param_ids", set()))
    for p in head.parameters():
        p.requires_grad_(False)
        frozen.add(id(p))
    model._c18_frozen_param_ids = frozen
    return head


def ema_decay_at(step, total_steps, cfg):
    """§2.2.31 目标编码器 EMA 的常量/cosine 调度。

    cosine: μ_t = μ0 + (μ1−μ0)(1−cos(π t/T))/2，μ(0)=μ0、μ(T)=μ1；
    默认 constant 时逐字返回旧 `ema_decay`。t 超出 [0,1] 时截断。
    """
    if str(getattr(cfg, "ema_decay_schedule", "constant")) != "cosine":
        return float(cfg.ema_decay)
    mu0 = getattr(cfg, "ema_decay_start", None)
    mu0 = float(cfg.ema_decay if mu0 is None else mu0)
    mu1 = float(getattr(cfg, "ema_decay_end", 1.0))
    t = min(max(float(step) / float(max(1, total_steps)), 0.0), 1.0)
    w = 0.5 * (1.0 - math.cos(math.pi * t))
    return mu0 + (mu1 - mu0) * w


def build_optimizer(params, lr, optim, weight_decay=0.01):
    """按 §3.4 选优化器（省显存开关）：

    adamw8bit（默认，bitsandbytes，省 ~50%，CUDA-only，未装时自动降级 adamw）
    / adafactor（torch 内置，省 ~50%，T5/PaLM 验证）/ adamw（基线）。
    """
    if optim == "adafactor":
        return torch.optim.Adafactor(params, lr=lr, weight_decay=0.0)
    if optim == "adamw8bit":
        try:
            import bitsandbytes as bnb
            return bnb.optim.AdamW8bit(params, lr=lr, weight_decay=weight_decay)
        except ImportError:
            print("[warn] bitsandbytes 未安装（CUDA-only），回退到 AdamW。装：uv sync --extra train-gpu")
        except RuntimeError as e:
            print(f"[warn] AdamW8bit 初始化失败（{e}），回退到 AdamW。")
    return torch.optim.AdamW(params, lr=lr, weight_decay=weight_decay)


def make_optimizer(model, lr, optim, weight_decay=0.01):
    """重建优化器（含 PAC 参数分组与 cross-attn 专属 lr），供 resume/train 复用。"""
    raw = _unwrap(model)
    params = build_param_groups(raw, lr) if raw.cfg.pac_enabled else raw.parameters()
    ca_mod = getattr(getattr(raw, "text_decoder", None), "source_cross_attn", None)
    ca_scale = float(getattr(raw.cfg, "decoder_cross_attn_lr_scale", 1.0) or 1.0)
    if ca_mod is not None and ca_scale != 1.0:
        ca_params = [p for p in ca_mod.parameters() if p.requires_grad]
        ca_ids = {id(p) for p in ca_params}
        if raw.cfg.pac_enabled:
            new_groups = []
            for g in params:
                kept = [p for p in g["params"] if id(p) not in ca_ids]
                if kept:
                    ng = dict(g)
                    ng["params"] = kept
                    new_groups.append(ng)
            new_groups.append({
                "name": "decoder_cross_attn", "params": ca_params,
                "lr": lr * ca_scale, "base_lr": lr * ca_scale})
            params = new_groups
        else:
            kept = [p for p in params if id(p) not in ca_ids]
            params = [
                {"name": "base", "params": kept, "lr": lr, "base_lr": lr},
                {"name": "decoder_cross_attn", "params": ca_params,
                 "lr": lr * ca_scale, "base_lr": lr * ca_scale},
            ]
    sp_mods = []
    for _enc_name in ("image_online", "text_online"):
        _enc = getattr(raw, _enc_name, None)
        _sp = getattr(_enc, "semantic_pool", None) if _enc is not None else None
        if _sp is not None:
            sp_mods.append(_sp)
    sp_params = [p for _m in sp_mods for p in _m.parameters() if p.requires_grad]
    sp_scale = float(getattr(raw.cfg, "semantic_pool_lr_scale", 1.0) or 1.0)
    if sp_params and sp_scale != 1.0:
        sp_ids = {id(p) for p in sp_params}
        if isinstance(params, list) and all(isinstance(g, dict) for g in params):
            new_groups = []
            for g in params:
                kept = [p for p in g["params"] if id(p) not in sp_ids]
                if kept:
                    ng = dict(g)
                    ng["params"] = kept
                    new_groups.append(ng)
            new_groups.append({
                "name": "semantic_pool", "params": sp_params,
                "lr": lr * sp_scale, "base_lr": lr * sp_scale})
            params = new_groups
        else:
            ordered = list(raw.parameters())
            base = [p for p in ordered if p.requires_grad and id(p) not in sp_ids]
            params = [
                {"name": "base", "params": base, "lr": lr, "base_lr": lr},
                {"name": "semantic_pool", "params": sp_params,
                 "lr": lr * sp_scale, "base_lr": lr * sp_scale},
            ]
    return build_optimizer(params, lr, optim, weight_decay=weight_decay)


def _capture_rng():
    """捕获 python/torch/numpy 三套随机状态，供 resume 精确续训。

    注意：HF datasets 的流式 shuffle buffer 内部状态无法序列化，故数据游标不能靠 rng 恢复，
    只能做到「同一 seed 下从头 shuffle」；真正的「不重复」由数据台账去重保证（见 data_prepare/ledger.py）。
    """
    return {
        "torch": torch.get_rng_state(),
        "numpy": np.random.get_state(),
        "random": random.getstate(),
    }


def _restore_rng(state):
    """恢复 _capture_rng 捕获的三套随机状态（缺 key 时跳过，兼容旧 checkpoint）。"""
    if "torch" in state:
        torch.set_rng_state(state["torch"])
    if "numpy" in state:
        np.random.set_state(state["numpy"])
    if "random" in state:
        random.setstate(state["random"])


def _restore_tokenizer(blob):
    """从 checkpoint 的 tokenizer_meta 重建词表（resume 用，兼容 llada / char 两种）。"""
    meta = blob.get("tokenizer_meta") or {}
    if meta.get("type") == "llada":
        return LLaDATokenizer(meta["model"])
    if meta.get("type") == "siglip_text":
        return SigLIPTokenizer(meta["model"], mask_id=meta.get("mask_id", 4))
    if meta.get("type") == "char":
        return CharTokenizer.from_itos(meta["itos"])
    return None


def _encode_word_ids(tokenizer, word):
    """把一个词编码为 id 列表（不含 special/pad）；单 token 判定只用该结果。

    训练包装器的 ``encode(text, length)`` 会 padding，因此优先读其 ``.tok``。
    HF PreTrainedTokenizer 与底层 tokenizers.Tokenizer 都接受
    ``add_special_tokens=False``；裸 tokenizer 的兼容回退仅用于旧测试替身。
    """
    text = str(word)
    tok = getattr(tokenizer, "tok", None)
    if tok is not None:
        encoded = tok.encode(text, add_special_tokens=False)
        ids = getattr(encoded, "ids", encoded)
        return [int(i) for i in ids]
    stoi = getattr(tokenizer, "stoi", None)
    if isinstance(stoi, dict):
        return [int(stoi[c]) for c in text if c in stoi]
    try:
        encoded = tokenizer.encode(text, add_special_tokens=False)
    except TypeError:
        encoded = tokenizer.encode(text, max(len(text) + 2, 2))
    ids = getattr(encoded, "ids", encoded)
    pad = int(getattr(tokenizer, "pad_id", -1))
    out = []
    for i in ids:
        if int(i) == pad:
            break
        out.append(int(i))
    return out


def _parse_minimal_pair_lexicon(tokenizer, spec, pad_id, mask_id):
    """解析 C407 词对串（``"cat:dog,red:blue"``）为 ``LongTensor[K,2]`` 与保留说明。

    只保留两侧编码长度恰为 1、id 互不相同（含 pad/mask 排除、全部 id 全局唯一）
    的词对；返回 ``(pairs, kept_desc, dropped_desc)``，pairs 为空时损失必须关闭。
    """
    kept, kept_desc, dropped_desc, seen, seen_pairs = [], [], [], set(), set()
    for item in str(spec or "").split(","):
        item = item.strip()
        if not item:
            continue
        left, sep, right = item.partition(":")
        left, right = left.strip(), right.strip()
        if not sep or not left or not right:
            dropped_desc.append(f"{item}(格式非 a:b)")
            continue
        # SentencePiece 对句首 "red" 与句中 " red" 使用不同 id（SigLIP 实测
        # 854 vs 3118）。两种边界形式都要登记，否则会替换到错误 token。
        for prefix in ("", " "):
            a_ids = _encode_word_ids(tokenizer, prefix + left)
            b_ids = _encode_word_ids(tokenizer, prefix + right)
            variant = "句首" if not prefix else "句中"
            if len(a_ids) != 1 or len(b_ids) != 1:
                dropped_desc.append(
                    f"{item}/{variant}(非单 token {len(a_ids)}/{len(b_ids)})")
                continue
            a, b = int(a_ids[0]), int(b_ids[0])
            if (a, b) in seen_pairs:
                continue
            if a == b or a in (pad_id, mask_id) or b in (pad_id, mask_id):
                dropped_desc.append(f"{item}/{variant}(同 id 或特殊 token)")
                continue
            if a in seen or b in seen:
                dropped_desc.append(f"{item}/{variant}(id 重复)")
                continue
            seen_pairs.add((a, b))
            seen.update((a, b))
            kept.append((a, b))
            kept_desc.append(f"{prefix}{left}={a}:{prefix}{right}={b}")
    pairs = (torch.tensor(kept, dtype=torch.long) if kept
             else torch.zeros((0, 2), dtype=torch.long))
    return pairs, kept_desc, dropped_desc


def _spec_source(spec):
    """从 manifest spec 推断 source_type 与 source_uri（台账溯源用）。"""
    if spec.get("type") == "imagefolder":
        return "imagefolder", spec.get("root")
    if spec.get("data_files"):
        return "parquet", str(spec.get("data_files"))
    return "hf", spec.get("name")


def register_datasets(ledger, args, data_cfg):
    """训练前把本次要用的公开数据集登记进台账，返回 {dataset_id: spec} 供训练后更新进度。

    来源优先 manifest（--data-config），其次单数据集（--dataset-name / --data-dir）；
    synthetic 数据无公开来源，返回空。
    """
    if data_cfg and data_cfg.get("train"):
        specs = data_cfg["train"]
    elif args.data == "real":
        if args.data_dir:
            specs = [{"name": f"imagefolder:{args.data_dir}", "type": "imagefolder",
                      "root": args.data_dir, "config": "", "split": args.split}]
        else:
            specs = [{"name": args.dataset_name, "config": args.dataset_config or "",
                      "split": args.split, "type": "hf"}]
    else:
        return {}
    out = {}
    for spec in specs:
        source_type, source_uri = _spec_source(spec)
        dsid = ledger.mark_dataset(
            name=spec.get("name") or "", config=spec.get("config", ""),
            split=spec.get("split", "train"),
            source_type=source_type, source_uri=source_uri,
        )
        out[dsid] = spec
    return out


def make_writer(logdir, rank=0):
    """rank0 且 logdir 非空时创建 TensorBoard SummaryWriter；未安装 tensorboard 时返回 None。

    训练默认开启事件记录（`--logdir` 指定目录，空字符串关闭）；AutoDL 默认写入
    `/root/tf-logs`，AutoPanel 内置的 TensorBoard 会直接读取该目录。
    """
    if rank != 0 or not logdir:
        return None
    try:
        from torch.utils.tensorboard import SummaryWriter
    except ImportError:
        print("[warn] 未安装 tensorboard，跳过事件记录。装：uv sync --extra train")
        return None
    writer = SummaryWriter(log_dir=logdir)
    print(f"TensorBoard: {logdir}（tensorboard --logdir {logdir}）")
    return writer


@torch.no_grad()
def _ema_l2(model):
    """在线 vs 目标编码器参数差的 RMS 范数，监控 EMA 漂移/发散。

    若突然放大说明 ema_decay 不合理或训练发散；此前完全黑盒。share_trunk 下
    共享主干只计一次，避免因图文都引用同一 trunk 而重复统计。无可比参数对时返回 None。
    """
    pairs = []
    if model.shared_online is not None:
        pairs.append((model.shared_online, model.shared_target))
    pairs += [(model.image_online, model.image_target),
              (model.text_online, model.text_target)]
    sq_sum = 0.0
    n = 0
    for online, target in pairs:
        for o, t in zip(online.parameters(), target.parameters()):
            if not o.requires_grad:
                continue  # 共享冻结视觉塔不是 EMA 学生，不计入在线—目标距离。
            sq_sum += (o.detach() - t.detach()).pow(2).sum().item()
            n += o.numel()
    return (sq_sum / n) ** 0.5 if n else None


def _grad_norms_by_param_group(optimizer):
    """裁剪前各参数组的 L2 梯度范数；无梯度组记 0，便于定位消失/爆炸分支。"""
    norms = {}
    for index, group in enumerate(optimizer.param_groups):
        name = str(group.get("name") or f"group{index}")
        grads = [p.grad for p in group["params"] if p.grad is not None]
        if grads:
            norms[name] = torch.nn.utils.get_total_norm(grads, norm_type=2.0)
        else:
            # 冻结整个参数组时 get_total_norm([]) 返回 CPU 零；与其他 CUDA 组
            # 在 _as_float_values 中 stack 会设备混用。放到模型参数所在设备。
            device = next((p.device for p in group["params"]), None)
            norms[name] = torch.zeros((), device=device) if device is not None else 0.0
    return norms


def _update_response_probe(raw, batch, pad_id, mask_id, device):
    """固定输入/mask/target 的真实 optimizer-step 前后响应（仅诊断）。

    在 step 前调用一次返回 ``(before, after)``。mask 在 fork RNG 中生成且只生成
    一次，target 固定；不修改 M̄、EMA、训练 RNG、梯度或优化器状态。
    """
    img, txt = batch
    cfg = raw.cfg
    cuda_devices = [device.index] if device.type == "cuda" and device.index is not None else []
    with torch.random.fork_rng(devices=cuda_devices, enabled=True):
        with torch.no_grad(), maybe_autocast(device):
            img_tgt, img_valid = raw.image_target(img)
            txt_tgt, txt_valid = raw.text_target(txt, pad_id=pad_id)
    with torch.random.fork_rng(devices=cuda_devices, enabled=True):
        img_mask = (block_mask_patches(img.size(0), cfg.n_patches, cfg.mask_ratio, device,
                                       cfg.block_mask_num)
                    if cfg.block_mask else mask_patches(
                        img.size(0), cfg.n_patches, cfg.mask_ratio, device))
        txt_masked = mask_text(txt, mask_id, text_mask_ratio_of(cfg), device, pad_id=pad_id)

    def evaluate():
        record = {}
        with torch.random.fork_rng(devices=cuda_devices, enabled=True):
            with torch.no_grad(), maybe_autocast(device):
                img_ctx, _ = raw.image_online(img, mask=img_mask)
                txt_ctx, _ = raw.text_online(txt_masked, pad_id=pad_id)
                img_pred = raw.predictor(img_ctx)
                txt_pred = raw.predictor(txt_ctx)
                for mod, pred, target, valid in (
                        ("img", img_pred, img_tgt, img_valid),
                        ("txt", txt_pred, txt_tgt, txt_valid)):
                    record[f"jepa_{mod}"] = float(cosine_loss(pred, target, valid).detach())
                    pr = valid_token_rows(pred, valid).float()
                    tr = valid_token_rows(target, valid).float()
                    record[f"pred_rms_{mod}"] = float(pr.square().mean().sqrt())
                    record[f"target_rms_{mod}"] = float(tr.square().mean().sqrt())
                    record[f"cos_{mod}"] = float((torch.nn.functional.normalize(pr, dim=-1)
                                                   * torch.nn.functional.normalize(tr, dim=-1)
                                                   ).sum(-1).mean())
        return record

    predictor = raw.predictor
    before_params = {k: v.detach().float().cpu().clone()
                     for k, v in predictor.state_dict().items()}
    representative = []
    modules = [("text_frontend_last", getattr(raw.text_online.frontend, "blocks", [None])[-1])]
    if getattr(raw, "shared_online", None) is not None:
        modules.append(("shared_last", raw.shared_online.blocks[-1]))
    for name, block in modules:
        if block is not None:
            representative.append((name, block.mlp[-1].weight))
    before_rep = {name: p.detach().float().cpu().clone() for name, p in representative}
    before = evaluate()

    def after():
        record = evaluate()
        sq = sum((v.detach().float().cpu() - before_params[k]).square().sum()
                 for k, v in predictor.state_dict().items())
        count = sum(v.numel() for v in before_params.values())
        record["predictor_update_rms"] = float((sq / max(1, count)).sqrt())
        for name, p in representative:
            delta = p.detach().float().cpu() - before_rep[name]
            record[f"{name}_update_rms"] = float(delta.square().mean().sqrt())
        return record

    return before, after


def _source_tag(source):
    """把数据集名称转为稳定 TensorBoard tag；长路径截断，冲突由调用方消歧。"""
    text = str(source)
    clean = "".join(c if c.isalnum() or c in "._-" else "_" for c in text)
    clean = clean.strip("._") or "unknown"
    return clean[:80]


def _grad_norm_without_redundant_scaling(params, max_grad_norm):
    """记录与 clip_grad_norm_(..., max_norm=inf) 相同的 L2 范数，但不做乘 1。

    max_grad_norm<=0 的语义是“只记录、不裁剪”。PyTorch 的 clip_grad_norm_ 即使
    裁剪系数钳到 1，也会 foreach 遍历并缩放全部梯度；大模型上这是额外的显存带宽
    与 kernel launch。这里仅跳过该次恒等缩放，范数算法保持默认 2-norm。
    """
    if max_grad_norm > 0:
        return torch.nn.utils.clip_grad_norm_(params, max_grad_norm)
    grads = [p.grad for p in params if p.grad is not None]
    return torch.nn.utils.get_total_norm(grads, norm_type=2.0)


def train(model, batch_fn, pad_id, mask_id, device, steps, lr, optim="adamw", rank=0,
          writer=None, optimizer=None, start_step=0,
          save_path=None, save_every=0, save_dtype="fp32", vocab_size=0, tokenizer_meta=None,
          max_grad_norm=1.0, grad_accum=4, diag_every=25, schedule_steps=None,
          start_micro_step=None):
    """通用训练循环：从 batch_fn 拉 (img, txt)，跑「编码→对齐/推理→解码」。

    resume 时传入已恢复状态的 optimizer 与 start_step，从 start_step+1 继续；
    steps 为「绝对目标总步数」，resume 后应 > start_step，否则本函数跳过主训练。
    ``schedule_steps`` 只提供课程/PAC/交叉掩码的归一化分母，默认等于 steps；
    用于“按长训练课程进度跑短程诊断”，不会延长实际循环或改变任何调度公式。

    save_every>0 时每 save_every 步原子落盘（写 .tmp 再 os.replace），防止长跑中断
    （OOM/重启/手动停止）丢失全部进度；同一路径覆盖，磁盘只占一份 checkpoint。
    """
    schedule_total = int(steps if schedule_steps is None else schedule_steps)
    if schedule_total <= 0:
        raise ValueError("schedule_steps 必须为正整数")
    update_response_steps = {
        int(s) for s in os.environ.get("JEPA_UPDATE_RESPONSE_STEPS", "").split(",")
        if s.strip()
    }
    update_response_path = os.environ.get("JEPA_UPDATE_RESPONSE", "")
    model.train()
    raw = _unwrap(model)
    cfg = raw.cfg
    if getattr(raw, "sequence_mean_memory", None) is not None \
            and raw.sequence_mean_memory.enabled \
            and dist.is_available() and dist.is_initialized():
        raise ValueError("C127 sequence-mean FIFO 首版仅支持 world_size=1；"
                         "DDP 的跨 rank 行合并尚未定义")
    # §3.4.2 指标动态门控：仅 dynamic_gating=True 时构建（False 时零开销旁路，逐字等价旧行为）。
    tracker = (
        StationarityTracker(cfg.curriculum_stationary_window)
        if getattr(cfg, "curriculum_dynamic_gating", False) else None
    )
    if bool(getattr(cfg, "freeze_text_decoder", False)):
        for p in model.text_decoder.parameters():
            p.requires_grad_(False)
    if optimizer is None:
        optimizer = make_optimizer(model, lr, optim)
    next_micro_step = int(start_step * grad_accum if start_micro_step is None
                          else start_micro_step)
    if next_micro_step < 0:
        raise ValueError("start_micro_step 必须为非负整数")
    raw.global_micro_step = next_micro_step
    # DEV §2.2.101 / C351：训练侧配对记忆读出头（默认关闭；不进入损失）
    word_bank = None
    if bool(getattr(cfg, "word_readout_bank", False)):
        from model.optin.word_readout_bank import WordReadoutBank
        _wb_ids = tuple(getattr(cfg, "shared_concept_lexicon_ids", ()) or ())
        word_bank = WordReadoutBank(
            int(cfg.dim), len(_wb_ids),
            capacity=int(getattr(cfg, "word_readout_bank_capacity", 1024)),
        ).to(device)

    def _as_float_values(mapping):
        """把 CUDA 标量合并取回；Evidence 仅输出有效数值，不把 None 送进 stack。"""
        from evaluation.evidence import Evidence

        expanded = {}
        for k, v in mapping.items():
            if isinstance(v, Evidence):
                expanded[f"{k}_valid"] = 1.0 if v.value is not None else 0.0
                if v.value is None:
                    continue
                expanded[k] = v.value
                if v.n is not None:
                    expanded[f"{k}_n"] = float(v.n)
            elif isinstance(v, str):
                # 原因字符串只保留在结构化 stats/健康报告中，不写 TensorBoard。
                continue
            else:
                expanded[k] = v
        mapping = expanded
        all_keys = list(mapping)
        tensor_keys = [k for k in all_keys if torch.is_tensor(mapping[k])]
        if not tensor_keys:
            return {k: mapping[k] for k in all_keys}
        # 同一设备的标量先在设备侧 stack，再一次性传回主机，避免逐字段
        # CPU 复制造成大量小同步。CPU/CUDA 标量分组处理；数值与顺序不变。
        values_by_key = {}
        device_groups = {}
        for k in tensor_keys:
            t = mapping[k].detach().float().reshape(())
            device_groups.setdefault(t.device, []).append(k)
        for device, group_keys in device_groups.items():
            flat = torch.stack([mapping[k].detach().float().reshape(()) for k in group_keys])
            for k, value in zip(group_keys, flat.cpu().tolist()):
                values_by_key[k] = value
        values = [values_by_key[k] for k in tensor_keys]
        out = {k: mapping[k] for k in all_keys if k not in set(tensor_keys)}
        out.update({k: v for k, v in zip(tensor_keys, values)})
        return out

    trainable_params = [p for p in model.parameters() if p.requires_grad]
    if str(getattr(cfg, "modality_update_mode", "all")) != "all":
        validate_param_partition(raw, trainable_params)
    layer_trace = None
    if rank == 0 and os.environ.get("JEPA_LAYER_TRACE"):
        from dev.layer_trace import install_layer_trace
        trace_steps = os.environ.get("JEPA_LAYER_TRACE_STEPS", "15,18")
        layer_trace = install_layer_trace(
            model, os.environ["JEPA_LAYER_TRACE"],
            [s for s in trace_steps.split(",") if s.strip()])
    source_tags = {}
    for step in range(start_step + 1, steps + 1):
        t_step_wall = time.time()
        t0 = time.time()
        if layer_trace is not None:
            layer_trace.begin_step(step)
        response_before = response_after = None
        optimizer.zero_grad()
        agg_loss = torch.zeros((), device=device)
        samples_this_step = 0
        micro_count = 0
        micro_sources = []
        grad_trace_records = []
        parts, stats = {}, {}
        stats_window = {}
        contrib_sum = {}
        source_counts = {}
        # 文本长度统计按本 optimizer step 的全部 microbatch 汇总；不能只报最后一个 B=1。
        text_nonpad = None
        text_len_min = None
        text_len_max = None
        text_positions = 0
        text_samples = 0
        good_target_nonpad = None
        good_target_samples = 0
        good_target_distinct = 0
        # Cross-CE target counts cover all microbatches; the stats dict alone
        # retains only the last value. Empty replaced sets have a connected
        # zero loss but still receive zero gradient in fixed-g accumulation.
        cross_ce_tokens_step = 0
        cross_ce_active_microbatches = 0
        cross_ce_counted_microbatches = 0
        # SNC direction exposure over all microbatches: id pair -> [count, CE sum].
        snc_pair_step = {}
        ir_hit_step = 0
        ir_rows_step = 0
        ir_ce_hit_sum = 0.0
        ir_own_sim_hit_sum = 0.0
        parts_sum = {}
        c8_energy_obs = {}
        c9_obs = {}
        c17_obs = {}
        micro_max = {}
        micro_max_arg = {}
        batch_fn_time = 0.0
        # 每个 optimizer step 重建 M̄ window，并清空仅用于只读诊断的 token 缓冲。
        raw._reset_ac_buffer()
        # §3.4.2 指标门控用 one-step-lag drift（本步门控看 <t 的历史，避免自指）。
        drift_val = tracker.drift() if tracker is not None else None
        # 合成门控（math.md §3.4.2）：M̄ 尺度差 Δ 的启发式阈值，同理 one-step-lag（读 <t 的 EMA 历史）。
        # use_mbar_delta=False 时始终 None。取两模态 token 空间 |Δ| 的最大值；
        # Lean 只证明“更严⇒只会延迟”，不证明 Δ 能可靠
        # 检测真实漂移或平稳。矩阵 Chan-EMA 的均值差项、C/n 与 sqrt 不在标量 DS 定理范围内。
        mbar_delta_val = None
        if getattr(cfg, "curriculum_use_mbar_delta", False) and hasattr(raw, "memory_bank"):
            _deltas = []
            for _m in ("image", "text"):
                _diag = raw.memory_bank.health_diagnostics(_m, "token")
                if _diag is not None:
                    _deltas.append(abs(_diag[1]))
            if _deltas:
                mbar_delta_val = max(_deltas)
        # 重诊断与进度日志同频；首尾步始终完整，健康检查/评估另行强制 full。
        full_diagnostics = (step == start_step + 1 or step % max(1, diag_every) == 0
                            or step == steps)
        # 梯度累积：grad_accum 个 micro-batch 累加梯度后再 step，等效增大有效 batch。
        joint_recorder = None
        if bool(getattr(raw.cfg, "joint_window_spectral_correction", False)):
            from training.joint_window import JointWindowCorrection
            _joint_world = (dist.get_world_size()
                            if dist.is_available() and dist.is_initialized() else 1)
            joint_recorder = JointWindowCorrection(
                raw, pad_id, grad_accum, world_size=_joint_world)
            joint_recorder.stats_sink = stats_window
        for micro_index in range(grad_accum):
            # 只测主机侧取数/入队耗时；不做 CUDA 同步，避免扰动异步训练流水。
            t_batch = time.perf_counter()
            img, txt = batch_fn()
            batch_fn_time += time.perf_counter() - t_batch
            if (micro_index == 0 and rank == 0 and update_response_path
                    and step in update_response_steps):
                # 复用本 step 第一个真实 batch，不额外消费数据；固定 mask/target
                # 的前向不参与 M̄，并在 fork RNG 中隔离随机性。
                response_before, response_after = _update_response_probe(
                    raw, (img, txt), pad_id, mask_id, device)
            # real_batch_fn 将可选来源放在副作用属性中，batch 本身始终保持二元，
            # 因此训练后的健康检查/评估可安全复用同一个 batch_fn。
            sources = getattr(batch_fn, "last_sources", None)
            region_meta = getattr(batch_fn, "last_regions", None)
            image_paths = getattr(batch_fn, "last_image_paths", None)
            good_view = getattr(batch_fn, "last_good_view", None)
            use_good_target = bool(getattr(raw.cfg, "good_view_target", False))
            if use_good_target and good_view is None:
                raise RuntimeError(
                    "good_view_target=True 但 batch 没有 good-view target；"
                    "请检查 manifest/数据流是否支持多 caption")
            use_good_img = use_good_target and bool(
                good_view is not None and good_view["use_image"].all().item())
            use_good_txt = use_good_target and bool(
                good_view is not None and good_view["use_text"].all().item())
            good_view_img = good_view["image"] if use_good_img else None
            good_view_txt = good_view["text"] if use_good_txt else None
            if good_view is not None and writer is not None and step == 1:
                with torch.no_grad():
                    target_nonpad = (good_view["text"] != pad_id).sum()
                    good_target_nonpad = (target_nonpad if good_target_nonpad is None
                                          else good_target_nonpad + target_nonpad)
                    good_target_samples += int(good_view["text"].size(0))
                    good_target_distinct = int(good_view["distinct"].sum())
            micro_sources.append(tuple(str(x) for x in sources) if sources else ())
            if sources:
                for source in sources:
                    source_counts[source] = source_counts.get(source, 0) + 1
            samples_this_step += int(img.size(0))
            text_positions += int(txt.numel())
            text_samples += int(txt.size(0))
            if writer is not None:
                # 累加设备端张量，整个 optimizer step 只在写 TensorBoard 时取回一次，
                # 避免每个 microbatch 为文本长度触发 GPU→CPU 同步。
                with torch.no_grad():
                    valid_txt = txt != pad_id
                    nonpad = valid_txt.sum()
                    lengths = valid_txt.sum(dim=1)
                    if text_nonpad is None:
                        text_nonpad = nonpad
                        text_len_min = lengths.min()
                        text_len_max = lengths.max()
                    else:
                        text_nonpad = text_nonpad + nonpad
                        text_len_min = torch.minimum(text_len_min, lengths.min())
                        text_len_max = torch.maximum(text_len_max, lengths.max())
            with maybe_autocast(device):
                # 走 model(...)（而非直接调 forward_losses），使 DDP 能同步梯度。
                micro_outputs = model(
                    img, txt, pad_id, mask_id, step=step, total_steps=schedule_total,
                    drift=drift_val, mbar_delta=mbar_delta_val,
                    diagnostics=full_diagnostics, return_contrib=writer is not None,
                    global_micro_step=next_micro_step + micro_index,
                    region_meta=region_meta,
                    joint_window_recorder=joint_recorder,
                    good_view_img=good_view_img,
                    good_view_txt=good_view_txt,
                    image_keys=image_paths,
                )
            if writer is not None:
                micro_loss, parts, stats, micro_contrib = micro_outputs
                for k, v in micro_contrib.items():
                    contrib_sum[k] = contrib_sum.get(k, 0.0) + v
            else:
                micro_loss, parts, stats = micro_outputs
            if "grad_trace" in stats:
                grad_trace_records.append({"micro": micro_count, "losses": stats["grad_trace"]})
            if "instance_retention_hit" in stats:
                _ir_hits = int(stats["instance_retention_hit"])
                _ir_rows = int(stats["instance_retention_rows"])
                ir_hit_step += _ir_hits
                ir_rows_step += _ir_rows
                if _ir_hits > 0:
                    ir_ce_hit_sum += float(stats["instance_retention_ce"]) * _ir_hits
                    ir_own_sim_hit_sum += float(stats["instance_retention_own_sim"]) * _ir_hits
            micro_count += 1
            # 用本步目标质心更新平稳性追踪器（detach，不影响反传），供下一步门控。
            if tracker is not None:
                _c = getattr(raw, "_last_z_tgt_centroid", None)
                if _c is not None:
                    tracker.update(_c)
            (micro_loss / grad_accum).backward()
            agg_loss = agg_loss + micro_loss.detach()
            # parts 是诊断观测：既有未加权核/模态和，也有已部分组合或门控的项，
            # 不能统一当作“未加权损失”。实际计入 total 的权重/PAC/课程/world 因子
            # 见 loss_contrib_*；两者都对 grad_accum 个 microbatch 取均值。
            for k, v in parts.items():
                if torch.is_tensor(v):
                    v = v.detach()
                parts_sum[k] = parts_sum.get(k, 0.0) + v
                if k.startswith(("token_center_anchor_anchor_energy_",
                                 "token_center_anchor_online_energy_",
                                 "token_frontend_center_anchor_anchor_energy_",
                                 "token_frontend_center_anchor_online_energy_")):
                    c8_energy_obs[k] = c8_energy_obs.get(k, 0) + 1
                if k.startswith("token_c9_") and k.endswith((
                        "_img", "_txt")) and any(
                        token in k for token in (
                            "_r_mean_", "_r99_mean_", "_anchor_energy_mean_",
                            "_online_energy_mean_", "_alpha_top_mean_",
                            "_online_trace_min_", "_online_topr_trace_min_",
                            "_raw_loss_d_", "_gate_", "_energy_",
                            "_r99_lt_2_top1_fraction_")):
                    c9_obs[k] = c9_obs.get(k, 0) + 1
                if k.startswith("token_c17_") and any(token in k for token in (
                        "_r_mean_", "_r_min_", "_r_max_", "_lambda_top_mean_",
                        "_lambda_last_mean_", "_online_projection_energy_mean_",
                        "_anchor_projection_energy_mean_", "_raw_loss_")):
                    c17_obs[k] = c17_obs.get(k, 0) + 1
                if (k.startswith("token_local_center_energy_")
                        or k.startswith("token_local_absmax_")
                        or k.startswith("token_spectral_window_")):
                    if v.numel() == 1:
                        # 设备端比较；step 末写 TensorBoard 时才统一取回标量。
                        micro_max.setdefault(k, []).append(v.reshape(()))
            stats_window.update(stats)
            for _key, _value in stats.items():
                if not _key.startswith("snc_pair_") or not _key.endswith("_n"):
                    continue
                _prefix = _key[:-2]
                _n = float(_value)
                if _n <= 0:
                    continue
                _ce = float(stats.get(_prefix + "_donor_ce", 0.0))
                _acc = snc_pair_step.setdefault(_prefix, [0.0, 0.0])
                _acc[0] += _n
                _acc[1] += _n * _ce
            if full_diagnostics and "cross_txt_ce_tokens_last_microbatch" in stats:
                # The count is emitted on diagnostic steps only, avoiding an
                # extra per-microbatch device sync on ordinary steps.
                ce_tokens = int(stats["cross_txt_ce_tokens_last_microbatch"])
                cross_ce_tokens_step += ce_tokens
                cross_ce_active_microbatches += int(ce_tokens > 0)
                cross_ce_counted_microbatches += 1
        stats = stats_window
        for _prefix, (_n, _ce_sum) in snc_pair_step.items():
            stats[_prefix + "_n"] = _n
            stats[_prefix + "_donor_ce"] = _ce_sum / max(_n, 1.0)
        if ir_rows_step:
            # stats_window otherwise keeps only the last microbatch; B=1/g=4
            # coverage must be counted over all four rows, not inferred from 1.
            if "instance_retention_hit" in stats:
                stats["instance_retention_hit_last_microbatch"] = stats[
                    "instance_retention_hit"]
                stats["instance_retention_rows_last_microbatch"] = stats[
                    "instance_retention_rows"]
            stats["instance_retention_hit"] = ir_hit_step
            stats["instance_retention_rows"] = ir_rows_step
            stats["instance_retention_coverage"] = ir_hit_step / ir_rows_step
            if ir_hit_step:
                stats["instance_retention_ce_hit_weighted"] = (
                    ir_ce_hit_sum / ir_hit_step)
                stats["instance_retention_own_sim_hit_weighted"] = (
                    ir_own_sim_hit_sum / ir_hit_step)
        if cross_ce_counted_microbatches:
            cross_ce_empty = (cross_ce_counted_microbatches
                              - cross_ce_active_microbatches)
            stats["cross_txt_ce_tokens_step"] = cross_ce_tokens_step
            stats["cross_txt_ce_active_microbatches"] = cross_ce_active_microbatches
            stats["cross_txt_ce_empty_microbatches"] = cross_ce_empty
            stats["cross_txt_ce_empty_fraction"] = (
                cross_ce_empty / cross_ce_counted_microbatches)
        # Final exact window statistics after the last observe. Existing
        # token_std_*/rank_r tags intentionally remain last-microbatch values.
        if writer is not None and full_diagnostics and hasattr(raw, "memory_bank"):
            for mod in ("image", "text"):
                decomp = raw.memory_bank.query_sequence_decomposition(mod, "token", "window")
                if decomp is None:
                    continue
                prefix = f"mbar_final_window_{mod}"
                n_tensor = decomp["n"]
                c_matrix = decomp["C"]
                n_value = float(n_tensor.detach().cpu())
                d_value = int(c_matrix.size(0))
                stats[f"{prefix}_n"] = n_value
                stats[f"{prefix}_mu_l2"] = float(
                    decomp["mu"].detach().norm().cpu())
                sigma = (c_matrix.diagonal() / n_tensor.clamp_min(1.0)).clamp_min(0.0).sqrt()
                stats[f"{prefix}_std_mean"] = float(sigma.mean().cpu())
                stats[f"{prefix}_trace_over_d"] = float(
                    c_matrix.diagonal().sum().detach().cpu()
                    / max(n_value, 1.0) / d_value)

                def _record_spectrum(name, matrix, count, cap):
                    rank = covariance_rank_evidence(count, matrix, rank_cap=cap)
                    if rank["pr_over_d"].value is not None:
                        stats[f"{prefix}_{name}_pr_over_d"] = rank["pr_over_d"].value
                        stats[f"{prefix}_{name}_top1_energy"] = rank["top1"].value
                    if rank["rank99"] is not None:
                        stats[f"{prefix}_{name}_rank99"] = rank["rank99"]
                    stats[f"{prefix}_{name}_rank_cap"] = rank["r"]

                _record_spectrum("total", c_matrix, n_tensor,
                                 min(max(int(n_value) - 1, 0), d_value))
                if not decomp.get("within_valid", False):
                    stats[f"{prefix}_within_valid"] = 0.0
                    continue
                g_value = float(decomp["g"].detach().cpu())
                nu_value = n_value - g_value
                stats[f"{prefix}_g"] = g_value
                stats[f"{prefix}_nu"] = nu_value
                stats[f"{prefix}_within_valid"] = 1.0
                within_cap = min(max(int(nu_value), 0), d_value)
                between_cap = min(max(int(g_value) - 1, 0), d_value)
                stats[f"{prefix}_within_rank_cap"] = within_cap
                stats[f"{prefix}_between_rank_cap"] = between_cap
                _record_spectrum("within", decomp["W"], n_tensor, within_cap)
                _record_spectrum("between", decomp["B"], decomp["g"], between_cap)
                tr_c = c_matrix.diagonal().sum().clamp_min(1e-12)
                stats[f"{prefix}_within_trace_frac"] = float(
                    decomp["W"].diagonal().sum() / tr_c)
                stats[f"{prefix}_between_trace_frac"] = float(
                    decomp["B"].diagonal().sum() / tr_c)
        loss = agg_loss / micro_count
        parts = {k: v / micro_count for k, v in parts_sum.items()}
        # C7-N 能量只在 N_Q>0 的 microbatch 有定义；缺失不能按 0 参与均值。
        # 覆盖率/序列数/token 数仍按全部 microbatch 平均，保留“未覆盖”的事实。
        for prefix in ("token_center_anchor", "token_frontend_center_anchor"):
            for mod in ("img", "txt"):
                for key in ("anchor_energy", "online_energy"):
                    name = f"{prefix}_{key}_{mod}"
                    if name not in parts_sum:
                        continue
                    # parts_sum 只保存累加值；用该 step 的有效 token 数无法逐块恢复
                    # 观测次数，因此在累加阶段另存计数（见 c8_energy_obs）。
                    observations = c8_energy_obs.get(name, 0)
                    if observations:
                        parts[name] = parts_sum[name] / observations
                    else:
                        parts.pop(name, None)
        # C9 的均值/能量/谱尺度只在有选中序列或有效在线迹的 microbatch 出现；
        # 未定义不能按 0 参与平均。计数/原因码沿用 parts 的 microbatch 平均口径。
        for name, observations in c9_obs.items():
            if observations:
                parts[name] = parts_sum[name] / observations
        # 合格率按本 step 全部 microbatch 的选中/观测 token 总数计算，
        # 而不是对各 microbatch 的比例做不加权平均。
        for mod in ("img", "txt"):
            name = f"token_c9_eligible_fraction_{mod}"
            if name not in parts_sum:
                continue
            observed = parts_sum.get(f"token_c9_observed_tokens_{mod}", 0.0)
            selected = parts_sum.get(f"token_c9_tokens_{mod}", 0.0)
            eligible = selected / observed if float(observed) > 0.0 else 0.0
            parts[name] = eligible
            excluded_name = f"token_c9_excluded_fraction_{mod}"
            parts[excluded_name] = 1.0 - eligible
        for name, observations in c17_obs.items():
            if observations:
                parts[name] = parts_sum[name] / observations
        contrib = {k: v / micro_count for k, v in contrib_sum.items()}
        # 梯度范数 + 可选裁剪：max_grad_norm<=0 时不裁剪；有 writer 时仍记录范数，
        # 用于诊断 bf16 下梯度爆炸/消失或某分支梯度为 0（多分支加权损失下 loss 曲线看不出）。
        # max_grad_norm>0 时必须裁剪并取得范数；只记录不裁剪且无 writer 时，
        # total_norm 没有消费者，跳过全参数范数归约，避免纯观测开销。
        update_scope = resolve_update_scope(cfg, step)
        # C192 replay is also backward: apply C193's scope mask only after both
        # the main loss and correction have populated gradients.  Group norms
        # must likewise observe the final, post-correction gradients.
        joint_stats = joint_recorder.backward() if joint_recorder is not None else None
        active_params = activate_update_scope(raw, update_scope, trainable_params)
        if writer is not None:
            stats.update(scope_stats(update_scope, active_params, trainable_params))
        # DEV §2.2.207：全部 microbatch 的累积梯度完成后、分组/全局范数统计与
        # 裁剪前，删除保护子空间方向；否则不可用梯度仍会推高 norm 并压缩其他更新。
        if hasattr(raw, "project_protected_head_grads"):
            raw.project_protected_head_grads()
        if hasattr(raw, "project_adaptive_readout_grads"):
            raw.project_adaptive_readout_grads()
        group_norms = (
            _grad_norms_by_param_group(optimizer)
            if writer is not None and full_diagnostics else {}
        )
        total_norm = (
            _grad_norm_without_redundant_scaling(active_params, max_grad_norm)
            if max_grad_norm > 0 or writer is not None else None
        )
        optimizer.step()
        # DEV §2.2.200 / C623：恢复 online 保护 head 前 k 行/bias（保护坐标不漂移）。
        if hasattr(raw, "enforce_protected_head_freeze"):
            raw.enforce_protected_head_freeze()
        # DEV §2.2.207：Adam 逐维归一化/weight decay 可重新引入保护分量，
        # 必须在 optimizer.step 后做仿射回缩。
        if hasattr(raw, "enforce_protected_head_subspace"):
            raw.enforce_protected_head_subspace()
            if bool(getattr(cfg, "subspace_protected_head", False)):
                stats["protected_head_coord_err"] = float(
                    getattr(raw, "_protected_subspace_last_coord_err", 0.0))
        if hasattr(raw, "enforce_adaptive_readout_sync"):
            _af_coord_err = raw.enforce_adaptive_readout_sync()
            if bool(getattr(cfg, "adaptive_frame_sync_readout", False)):
                stats["adaptive_readout_coord_err"] = float(_af_coord_err)
        _af_mode = str(getattr(cfg, "adaptive_frame", "off") or "off")
        if _af_mode != "off":
            _af_i = raw.image_online.adaptive_frame
            _af_t = raw.text_online.adaptive_frame
            if _af_mode == "learnable":
                # 共享同一 U：先把 text 参数同步为 image，再做一次 QR 回拉。
                with torch.no_grad():
                    _af_t.U.copy_(_af_i.U)
                    _af_i.retract_QR()
                    _af_t.U.copy_(_af_i.U)
                    # 共享 Parameter 只让 image 做一次 QR；text 的 C/c/readout_U
                    # 仍须按同一 R 推进，否则优化后回缩会使用旧坐标。
                    _af_t._rebuild_left_inv()
                    _af_t._advance_readout_reference()
            elif _af_mode == "dual":
                from model.optin.adaptive_frame import dual_project
                for _af in (_af_i, _af_t):
                    if _af.last_dual_drift is None:
                        continue
                    _new_lam = dual_project(
                        float(_af.dual_lambda), float(_af.last_dual_drift),
                        eps=float(getattr(cfg, "adaptive_frame_dual_eps", 0.01)),
                        eta=float(getattr(cfg, "adaptive_frame_dual_eta", 0.01)),
                        cap=float(getattr(cfg, "adaptive_frame_dual_lambda_max", 100.0)))
                    _af.dual_lambda.fill_(_new_lam)
            elif _af_mode in ("ridge", "cca") and step % int(
                    getattr(cfg, "adaptive_frame_refresh", 25)) == 0:
                _info = raw.adaptive_frame_estimator.refresh(_af_i, _af_t)
                if rank == 0 and _info.get("updated"):
                    print(f"[adaptive-frame] step={step} {_af_mode} "
                          f"fits={_info['fits']} rows={_info['rows']}", flush=True)
        if _af_mode != "off" and bool(getattr(cfg, "adaptive_frame_sync_readout", False)):
            # QR/ridge/CCA 可能在首次 optimizer 回缩之后才改变 U；必须按最终 U
            # 再建 M/L 并恢复同一 C/c，否则下一步的保护坐标会静默漂移。
            _af_coord_err = raw.enforce_adaptive_readout_sync()
            # 副本（EMA target / 冻结 anchor）与 online 共享 U 但各自持有 head，
            # 必须用显式映射取 online 源：anchor 侧没有 `*_online` 命名。
            _af_src = {"image_target": "image_online", "text_target": "text_online",
                       "anchor_image": "image_online", "anchor_text": "text_online"}
            for _name, _enc in raw._adaptive_sync_encoders(include_targets=True):
                _src_name = _af_src.get(_name)
                if _src_name is None:
                    continue
                _src = getattr(raw, _src_name, None)
                if _src is None:
                    continue
                _enc.adaptive_frame.copy_runtime_from(_src.adaptive_frame, _enc.head)
            stats["adaptive_readout_coord_err"] = max(
                float(stats.get("adaptive_readout_coord_err", 0.0)),
                float(_af_coord_err))
            stats["adaptive_subspace_shift_i"] = float(_af_i.last_subspace_shift)
            stats["adaptive_subspace_shift_t"] = float(_af_t.last_subspace_shift)
        # DEV (10p) gauge fix：step 末用 FIFO 配对 pooled 行闭式重估图像侧帧。
        if getattr(raw, "_gauge_rows", None) is not None:
            if raw.maybe_update_gauge(step):
                stats["gauge_frame_updated"] = 1.0
                if rank == 0:
                    # 帧更新是稀疏事件；必须直接进日志，否则无法从 train log 复核跟踪是否真的发生。
                    print(f"[gauge] step={step} frame updated", flush=True)
        # DEV §2.2.101 / C351：optimizer step 之后把本 step 的配对样本写入 FIFO，
        # 并按 cadence 闭式重拟合。读出头不进入损失 ⇒ 无梯度、Z 不变。
        if word_bank is not None:
            _wb_pending = getattr(raw, "_word_bank_pending", None)
            if _wb_pending:
                for _wb_z, _wb_y, _wb_a in _wb_pending:
                    if bool(_wb_a.any()):
                        word_bank.add(_wb_z[_wb_a], _wb_y[_wb_a])
                raw._word_bank_pending = None
                if int(word_bank.size) > 0 and step % int(
                        getattr(cfg, "word_readout_bank_refit_every", 25)) == 0:
                    _wb_info = word_bank.fit()
                    stats["word_bank_rows"] = int(word_bank.size)
                    stats["word_bank_lambda"] = float(_wb_info["lambda"])
                    stats["word_bank_val_macro"] = float(_wb_info["val_macro"])
                    if rank == 0:
                        print(f"word_bank step={step} rows={_wb_info['rows']} "
                              f"classes={_wb_info['classes']} "
                              f"lambda={_wb_info['lambda']:g} "
                              f"val_macro={_wb_info['val_macro']:.4f}", flush=True)
        polar_stats = raw.retract_text_head_polar()
        if polar_stats and full_diagnostics:
            stats.update({f"text_head_polar_{k}": v for k, v in polar_stats.items()})
        raw.commit_sample_queue()
        raw.commit_sample_slot_queue()
        raw.commit_teacher_key_queue()
        raw.commit_cross_pred_pool_queue()
        raw.commit_frozen_bank_queue()
        raw.commit_teacher_memory()
        raw.commit_residual_queue()
        raw.commit_cross_spectrum()
        _band_info = raw.commit_pooled_spectral_band(step)
        if _band_info and full_diagnostics:
            for _k, _v in _band_info.items():
                if isinstance(_v, bool):
                    stats[f"pooled_spectral_band_{_k}"] = int(_v)
                elif isinstance(_v, (int, float)):
                    stats[f"pooled_spectral_band_{_k}"] = float(_v)
        _cmb_info = raw.commit_cross_modal_bridge(step)
        if _cmb_info and full_diagnostics:
            for _k, _v in _cmb_info.items():
                if isinstance(_v, bool):
                    stats[f"cross_modal_bridge_{_k}"] = int(_v)
                elif isinstance(_v, (int, float)):
                    stats[f"cross_modal_bridge_{_k}"] = float(_v)
        raw.commit_source_donor()
        raw.commit_snc_donor()
        raw.commit_sequence_mean_memory(step)
        if writer is not None and getattr(raw, "sequence_mean_memory", None) is not None \
                and raw.sequence_mean_memory.enabled and full_diagnostics:
            for _mod in ("image", "text"):
                stats[f"pooled_mean_pr_capacity_evicted_{_mod}"] = int(
                    raw.sequence_mean_memory.last_capacity_evicted[_mod])
                stats[f"pooled_mean_pr_invalid_committed_{_mod}"] = int(
                    raw.sequence_mean_memory.last_invalid_rows[_mod])
        raw.commit_native_pool_means()
        raw.commit_semantic_cone_means()
        if response_after is not None and rank == 0:
            import json
            response_record = {"step": step, "before": response_before,
                               "after": response_after()}
            with open(update_response_path, "a", encoding="utf-8") as f:
                f.write(json.dumps(response_record, ensure_ascii=False) + "\n")
        raw.memory_bank.commit_step_ema()
        if joint_stats:
            stats.update(joint_stats)
        apply_pac_schedule(optimizer, step, schedule_total, cfg)
        update_target(raw, ema_decay_at(step, schedule_total, cfg),
                      scope=update_scope)
        next_micro_step += grad_accum
        raw.global_micro_step = next_micro_step
        step_time = time.time() - t0
        if layer_trace is not None:
            layer_trace.end_step(step)
        t_log = time.time()

        if writer is not None:
            loss_value = float(loss.detach())
            parts_cpu = _as_float_values(parts)
            stats_cpu = _as_float_values(stats)
            total_norm_value = float(total_norm)
            writer.add_scalar("train/loss", loss_value, step)
            for k, v in parts_cpu.items():
                writer.add_scalar(f"train/{k}", v, step)
            # 诊断统计：z_std / cross_cos_sim / txt_acc / M̄ 等（重项按 diag_every 采集）。
            for k, v in stats_cpu.items():
                if isinstance(v, dict):
                    continue  # grad_trace 等结构化诊断只写 JSONL
                writer.add_scalar(f"train/{k}", v, step)
            micro_max_cpu = {}
            for k, values in micro_max.items():
                stacked = torch.stack(values)
                argmax = int(stacked.argmax().item())
                max_value = float(stacked.max())
                writer.add_scalar(f"train/{k}_max", max_value, step)
                writer.add_scalar(f"train/{k}_argmax_micro", argmax, step)
                micro_max_arg[k] = argmax
                micro_max_cpu[k] = max_value
            trace_path = os.environ.get("JEPA_MICRO_TRACE", "")
            if trace_path and rank == 0:
                import json
                record = {"step": step, "sources": micro_sources, "max": micro_max_cpu,
                          "argmax": micro_max_arg}
                with open(trace_path, "a", encoding="utf-8") as f:
                    f.write(json.dumps(record, ensure_ascii=False) + "\n")
            if grad_trace_records and rank == 0:
                import json
                grad_path = os.environ.get("JEPA_GRAD_TRACE")
                if grad_path:
                    with open(grad_path, "a", encoding="utf-8") as f:
                        for record in grad_trace_records:
                            f.write(json.dumps({"step": step, **record},
                                               ensure_ascii=False) + "\n")
            # 文本长度是整个 optimizer window 的汇总/极值，覆盖最后一个 microbatch 的
            # 同名字段；nonpad_frac 用总 nonpad / 总位置重新计算，而非各批比例的均值。
            if text_nonpad is not None:
                text_nonpad_value = float(text_nonpad.detach())
                writer.add_scalar("train/txt_nonpad_tokens", text_nonpad_value, step)
                writer.add_scalar("train/txt_nonpad_frac",
                                   text_nonpad_value / max(1, text_positions), step)
                writer.add_scalar("train/txt_pad_frac",
                                   1.0 - text_nonpad_value / max(1, text_positions), step)
                writer.add_scalar("train/txt_len_mean",
                                   text_nonpad_value / max(1, text_samples), step)
                writer.add_scalar("train/txt_len_min", float(text_len_min), step)
                writer.add_scalar("train/txt_len_max", float(text_len_max), step)
            if good_target_nonpad is not None:
                writer.add_scalar("train/good_target_txt_len_mean",
                                   float(good_target_nonpad.detach()) / max(1, good_target_samples), step)
                writer.add_scalar("train/good_target_distinct_frac",
                                   good_target_distinct / max(1, good_target_samples), step)
            for source, count in source_counts.items():
                if source not in source_tags:
                    base = _source_tag(source)
                    tag = base
                    suffix = 2
                    while tag in source_tags.values():
                        tag = f"{base}_{suffix}"
                        suffix += 1
                    source_tags[source] = tag
            if source_counts:
                for source, tag in source_tags.items():
                    writer.add_scalar(
                        f"data/source_frac/{tag}",
                        source_counts.get(source, 0) / max(1, samples_this_step), step,
                    )
            contrib_cpu = _as_float_values(contrib)
            contrib_sum_value = 0.0
            for k, v in contrib_cpu.items():
                writer.add_scalar(f"train/{k}", v, step)
                contrib_sum_value += v
            writer.add_scalar("train/loss_contrib_sum", contrib_sum_value, step)
            writer.add_scalar("train/loss_recon_residual", loss_value - contrib_sum_value, step)
            for name, norm in _as_float_values(group_norms).items():
                writer.add_scalar(f"train/grad_norm_{name}", norm, step)
            for index, group in enumerate(optimizer.param_groups):
                name = group.get("name") or f"group{index}"
                if group.get("lr") is not None:
                    writer.add_scalar(f"train/lr_{name}", group["lr"], step)
            cur_lr = optimizer.param_groups[0].get("lr")
            if cur_lr is not None:
                writer.add_scalar("train/lr", cur_lr, step)
            writer.add_scalar("train/grad_norm", total_norm_value, step)
            # 与 clip_grad_norm_ 的系数同口径；不在 optimizer.step 前额外读取 CUDA 标量。
            clip_coef = (
                min(1.0, max_grad_norm / (total_norm_value + 1e-6))
                if max_grad_norm > 0 else 1.0
            )
            writer.add_scalar("train/grad_clipped", float(clip_coef < 1.0), step)
            writer.add_scalar("train/grad_clip_coef", clip_coef, step)
            writer.add_scalar("train/step_time_ms", step_time * 1000.0, step)
            writer.add_scalar("train/batch_fn_time_ms", batch_fn_time * 1000.0, step)
            writer.add_scalar("train/images_per_sec", samples_this_step / max(step_time, 1e-9), step)
            if device.type == "cuda":
                writer.add_scalar("train/gpu_mem_gb", torch.cuda.max_memory_allocated() / 1e9, step)
            if full_diagnostics:
                ema_l2 = _ema_l2(raw)
                if ema_l2 is not None:
                    writer.add_scalar("train/ema_l2", ema_l2, step)
            if cfg.pac_enabled:
                writer.add_scalar("train/p_anchor", pac_anchor_prob(step, schedule_total, cfg), step)
            if getattr(cfg, "curriculum_dynamic_gating", False):
                if drift_val is not None:
                    writer.add_scalar("train/z_drift", drift_val, step)
                _stat = 1.0 if (drift_val is not None and drift_val < cfg.curriculum_eps) else 0.0
                writer.add_scalar("train/stationary", _stat, step)
            if getattr(cfg, "curriculum_use_mbar_delta", False):
                if mbar_delta_val is not None:
                    writer.add_scalar("train/mbar_delta", mbar_delta_val, step)
                _dstat = 1.0 if (mbar_delta_val is not None and abs(mbar_delta_val) < cfg.curriculum_mbar_delta_eps) else 0.0
                writer.add_scalar("train/mbar_stationary", _dstat, step)
            if cfg.curriculum_enabled:
                writer.add_scalar(
                    "train/stage",
                    {"S1": 1, "S2": 2, "S3": 3}.get(
                        curriculum_stage(step, schedule_total, cfg, drift=drift_val, mbar_delta=mbar_delta_val), 0
                    ),
                    step,
                )

        log_time = time.time() - t_log
        if writer is not None:
            writer.add_scalar("train/log_time_ms", log_time * 1000.0, step)
        t_ckpt = time.time()
        # 周期落盘（小磁盘友好）：先删旧文件与残留 .tmp 再写，把峰值占用从 2×（旧+新）降到 1×，
        # 使单文件滚动存盘能在仅剩约一个 ckpt 空间的磁盘上持续运行。代价：写盘中途崩溃会丢失上一个
        # checkpoint（最多倒退 save_every 步）；写完成后 os.replace 保证新文件原子可见。
        if rank == 0 and save_path and save_every > 0 and step % save_every == 0 and step < steps:
            tmp = save_path + ".tmp"
            for _p in (tmp, save_path):
                if os.path.exists(_p):
                    os.remove(_p)
            save_checkpoint(tmp, raw, cfg, vocab_size, tokenizer_meta=tokenizer_meta,
                            save_dtype=save_dtype, optimizer=optimizer, step=step,
                            rng_state=_capture_rng(),
                            global_micro_step=next_micro_step)
            os.replace(tmp, save_path)
            print(f"[ckpt] 周期保存 step {step} → {save_path}", flush=True)

        if rank == 0 and (step == 1 or step % 25 == 0 or step == steps):
            if writer is None:
                parts_cpu = _as_float_values(parts)
                loss_value = float(loss.detach())
            detail = " ".join(
                f"{k}={v:.3f}" for k, v in parts_cpu.items()
                if isinstance(v, (int, float))
                and not k.startswith(("token_window_", "token_local_")))
            if not isinstance(loss_value, float):
                loss_value = float(loss_value)
            extra = f" | p_anchor={pac_anchor_prob(step, schedule_total, cfg):.3f}" if cfg.pac_enabled else ""
            stage_str = f" stage={curriculum_stage(step, schedule_total, cfg, drift=drift_val, mbar_delta=mbar_delta_val)}" if cfg.curriculum_enabled else ""
            drift_str = (
                (f" drift={drift_val:.4f}" if drift_val is not None else " drift=none")
                if getattr(cfg, "curriculum_dynamic_gating", False) else ""
            )
            print(f"step {step:4d} | loss {loss_value:.4f} | {detail}{extra}{stage_str}{drift_str}", flush=True)
        if writer is not None:
            writer.add_scalar("train/ckpt_time_ms", (time.time() - t_ckpt) * 1000.0, step)
            writer.add_scalar("train/step_wall_ms", (time.time() - t_step_wall) * 1000.0, step)
    if word_bank is not None and rank == 0:
        _wb_out = os.environ.get("JEPA_WORD_BANK_OUT", "")
        if _wb_out:
            torch.save({"weight": word_bank.weight.detach().cpu(),
                        "mu": word_bank.mu.detach().cpu(),
                        "sd": word_bank.sd.detach().cpu(),
                        "size": int(word_bank.size),
                        "fit_count": int(word_bank.fit_count)}, _wb_out)
            print(f"[word_bank] saved {_wb_out} rows={int(word_bank.size)}",
                  flush=True)
    return model


def train_flow_stage(model, batch_fn, device, steps, lr, optim="adamw", rank=0, writer=None,
                     max_grad_norm=1.0, start_step=0, optimizer=None, save_callback=None,
                     save_every=0):
    """Flow 阶段（§4.2(e)）：冻结 E_ξ/E_θ 与解码器，只训速度场 v_ψ，不 update_target。

    p_1（冻结目标 latent 分布）静止是 Flow Matching 运输映射 well-posed 的前提；
    与 V-JEPA 2「冻结世界模型、单独训视觉解码器」同构。主训练完成后调用。
    多卡下走 model(..., mode="flow")：encoder/decoder 参数不参与本前向，靠 DDP 的
    find_unused_parameters=True 跳过，只同步 velocity 梯度（该参数会强制 use_orig_params）。
    """
    raw = _unwrap(model)
    if raw.velocity is None:
        raise ValueError("Flow 阶段需要 flow_enabled=True（模型未启用速度场 v_ψ）。")
    model.train()
    if optimizer is None:
        optimizer = build_optimizer(
            [p for p in raw.velocity.parameters() if p.requires_grad], lr, optim
        )
    def _as_float_values(mapping):
        tensor_keys = [k for k, v in mapping.items() if torch.is_tensor(v)]
        if not tensor_keys:
            return dict(mapping)
        values = torch.stack([mapping[k].detach().float().reshape(()) for k in tensor_keys]).tolist()
        out = {k: v for k, v in mapping.items() if k not in tensor_keys}
        out.update(zip(tensor_keys, values))
        return out

    flow_params = [p for p in raw.velocity.parameters() if p.requires_grad]
    for step in range(start_step + 1, steps + 1):
        t_step_wall = time.time()
        t0 = time.time()
        img, txt = batch_fn()
        with maybe_autocast(device):
            loss, parts, _ = model(img, txt, mode="flow")
        optimizer.zero_grad()
        loss.backward()
        if hasattr(raw, "project_protected_head_grads"):
            raw.project_protected_head_grads()
        if hasattr(raw, "project_adaptive_readout_grads"):
            raw.project_adaptive_readout_grads()
        total_norm = (
            _grad_norm_without_redundant_scaling(flow_params, max_grad_norm)
            if max_grad_norm > 0 or writer is not None else None
        )
        optimizer.step()
        if hasattr(raw, "enforce_protected_head_freeze"):
            raw.enforce_protected_head_freeze()
        if hasattr(raw, "enforce_protected_head_subspace"):
            raw.enforce_protected_head_subspace()
        if hasattr(raw, "enforce_adaptive_readout_sync"):
            raw.enforce_adaptive_readout_sync()
        step_time = time.time() - t0
        t_log = time.time()
        should_print = rank == 0 and (step == 1 or step % 25 == 0 or step == steps)
        # 无 TensorBoard 且本步不打印时，不把 CUDA 标量拉回主机；否则每个 micro-step
        # 都会为日志额外同步一次，破坏异步流水。需要日志或打印时才统一批量转换。
        if writer is not None or should_print:
            parts_cpu = _as_float_values(parts)
            loss_value = float(loss.detach())
        if writer is not None:
            writer.add_scalar("flow/loss", loss_value, step)
            for k, v in parts_cpu.items():
                writer.add_scalar(f"flow/{k}", v, step)
            writer.add_scalar("flow/grad_norm", float(total_norm), step)
            writer.add_scalar("flow/step_time_ms", step_time * 1000.0, step)
            writer.add_scalar("flow/images_per_sec", img.size(0) / max(step_time, 1e-9), step)
        if should_print:
            print(f"flow-stage {step:4d} | flow {parts_cpu['flow']:.4f} "
                  f"| flow_cond {parts_cpu['flow_cond']:.4f}", flush=True)
        log_time = time.time() - t_log
        if writer is not None:
            writer.add_scalar("flow/log_time_ms", log_time * 1000.0, step)
        # 与主训练共用 save_every：中间步仅按间隔保存，最终步由调用方统一保存。
        # save_every=0 时不再每步写完整模型/优化器；需要逐 step 断点时显式设为 1。
        if (rank == 0 and step < steps and save_callback is not None
                and save_every > 0 and step % save_every == 0):
            save_callback(step, optimizer)
        if writer is not None:
            writer.add_scalar("flow/step_wall_ms", (time.time() - t_step_wall) * 1000.0, step)
    return model, optimizer


def _cast_floating(obj, dtype):
    """递归把 state_dict 中的浮点张量转成 dtype 并移回 CPU（非浮点张量与 python 标量原样保留）。"""
    if torch.is_tensor(obj):
        return obj.detach().to("cpu", dtype) if torch.is_floating_point(obj) else obj.detach().cpu()
    if isinstance(obj, dict):
        out = {}
        for k, v in obj.items():
            # §2.2.217 B1：因果 running-mean μ 是统计量，像 M̄ 一样保留 fp32 精度，
            # 不被 save_dtype=bf16 降精度（否则 ~0.03 的 μ 误差会盖过 .05 的残差）。
            if (isinstance(k, str) and k.endswith("z_out_mean")
                    and torch.is_tensor(v) and torch.is_floating_point(v)):
                out[k] = v.detach().to("cpu", torch.float32)
            else:
                out[k] = _cast_floating(v, dtype)
        return out
    if isinstance(obj, (list, tuple)):
        return type(obj)(_cast_floating(v, dtype) for v in obj)
    return obj


def cast_optimizer_state_for_save(optimizer_state, dtype):
    """Cast optimizer floating tensors while keeping integer step exact.

    qmap/absmax are also cast for compact bf16 archives; resume must restore the
    complete optimizer state to fp32 before bitsandbytes loads it.  This helper
    does not change quantization indices (uint8) or param-group metadata.
    """
    if optimizer_state is None or dtype != torch.bfloat16:
        return _cast_floating(optimizer_state, dtype) if optimizer_state is not None else None
    return {
        "state": {
            pid: {
                name: (val if name == "step" else _cast_floating(val, dtype))
                for name, val in pstate.items()
            }
            for pid, pstate in optimizer_state["state"].items()
        },
        "param_groups": optimizer_state["param_groups"],
    }


def apply_init_config_overrides(base_cfg, init_blob, explicit_dests):
    """Init-from 新实验可选继承 init ckpt 的模型 cfg。

    只有命令行显式出现的模型字段覆盖继承值；preset/当前新建配置的其他新
    默认值不得混入严格单变量对照。训练编排参数不属于 MJEPAConfig，仍由
    本次 args 控制。旧 ckpt 字段迁移统一走 config_from_checkpoint。
    """
    if init_blob is None:
        raise ValueError("--init-config-from=init 需要 --init-from")
    explicit = set(explicit_dests)
    # 兼容旧 CLI 字段：--core-backbone 只覆盖 trunk；--backbone 作为三处总开关。
    if "core_backbone" in explicit:
        explicit.add("trunk_backbone")
    if "backbone" in explicit:
        explicit.update(("encoder", "decoder"))
        if "core_backbone" not in explicit_dests and "trunk_backbone" not in explicit_dests:
            explicit.add("trunk_backbone")
    inherited = config_from_checkpoint(init_blob["cfg"])
    for field in dataclasses.fields(base_cfg):
        if field.name in explicit:
            setattr(inherited, field.name, getattr(base_cfg, field.name))
    return inherited


def explicit_cli_dests(argv, parser):
    """Return argparse destinations explicitly present in long options.

    不能用 parse 后的非 None 值判断：store_true/store_false 等默认值也可能
    非 None。仅扫描原始 argv 的长选项；短选项没有对应的模型 cfg 覆盖项。
    """
    # 该函数只做解析，不给调用方的同名局部变量赋值。
    option_actions = {}
    for action in parser._actions:
        for option in action.option_strings:
            option_actions[option] = action.dest
    found = set()
    for token in argv:
        if not token.startswith("--"):
            continue
        option = token.split("=", 1)[0]
        dest = option_actions.get(option)
        if dest is not None:
            found.add(dest)
    return found


def apply_ssm_readout_resume_guard(cfg, requested):
    """C282：SSM 读出是结构开关，resume 只能沿用；切换用 init-from。"""
    current = str(getattr(cfg, "ssm_readout", "state"))
    if requested is not None and requested != current:
        raise ValueError(
            f"resume 不允许切换 ssm_readout（{current!r} → {requested!r}）；"
            "请用 --init-from 开始新实验")
    return current


def apply_relation_norm_resume_guard(cfg, requested):
    """结构开关在 resume 时只能沿用；换结构必须使用 init-from 新实验。"""
    current = str(getattr(cfg, "relation_norm_position", "pre"))
    if requested is not None and requested != current:
        raise ValueError(
            "resume 不允许切换 relation_norm_position；请用 --init-from 开始新实验")
    return current


def apply_modality_update_resume_guard(cfg, args):
    """课程调度按全局 step 恢复；改变模式/阶段表必须开 init-from 新实验。"""
    fields = ("modality_update_mode", "modality_update_pattern",
              "modality_update_schedule")
    for field in fields:
        requested = getattr(args, field, None)
        current = str(getattr(cfg, field, ""))
        if requested is not None and str(requested) != current:
            raise ValueError(
                f"resume 不允许切换 {field}（{current!r} → {requested!r}）；"
                "请用 --init-from 开始新课程")
    return cfg


def apply_joint_window_resume_guard(cfg, requested):
    """C192 changes gradient accumulation semantics; resume must not toggle it."""
    if requested is not None and bool(requested) != bool(
            getattr(cfg, "joint_window_spectral_correction", False)):
        raise ValueError(
            "resume 不允许切换 joint_window_spectral_correction；"
            "请用 --init-from 开始新实验")
    return cfg


def apply_c70_resume_query_mode(cfg, cli_query_mode):
    """resume 默认沿用 ckpt；显式 CLI 可覆盖这个不改变权重形状的实验开关。"""
    if cli_query_mode is not None:
        if cli_query_mode not in ("legacy", "ctx", "alternate"):
            raise ValueError("cross_pred_query_mode 只支持 legacy|ctx|alternate")
        cfg.cross_pred_query_mode = cli_query_mode
    return cfg


def apply_c111_resume_overrides(cfg, args):
    """Apply explicit resume overrides that cannot change parameter shapes.

    C111 added the source-ranking scalars.  C115 found that grad checkpointing
    and C78 frontend-anchor weights were also silently replaced by checkpoint
    cfg even though their CLI defaults are tri-state/None.  ``None`` preserves
    the restored value; an explicit False/0 must still override it.
    """
    for name in ("good_view_enabled", "good_view_data", "good_view_target",
                 "good_view_crop", "good_view_random_caption"):
        value = getattr(args, name, None)
        if value is not None:
            # 数据/目标视图切换不改变参数形状；允许在旧 ckpt 上显式开启/关闭，
            # 但训练语义已变，不是严格 resume 同一数据流。
            setattr(cfg, name, bool(value))
    if getattr(args, "cross_ms_weight", None) is not None:
        cfg.cross_ms_weight = args.cross_ms_weight
    if getattr(args, "cross_ms_max_sources", None) is not None:
        cfg.cross_ms_max_sources = args.cross_ms_max_sources
    if getattr(args, "cross_ms_other_detach", None) is not None:
        cfg.cross_ms_other_detach = args.cross_ms_other_detach
    if getattr(args, "grad_checkpoint", None) is not None:
        cfg.grad_checkpoint = bool(args.grad_checkpoint)
    if getattr(args, "cross_text_decoder_grad_block", None) is not None:
        cfg.cross_text_decoder_grad_block = float(args.cross_text_decoder_grad_block)
    if getattr(args, "freeze_text_decoder", None) is not None:
        cfg.freeze_text_decoder = bool(args.freeze_text_decoder)
    elif not hasattr(cfg, "freeze_text_decoder"):
        cfg.freeze_text_decoder = False
    if getattr(args, "cross_text_gen_point", None) is not None:
        cfg.cross_text_gen_point = str(args.cross_text_gen_point)
    elif not hasattr(cfg, "cross_text_gen_point"):
        cfg.cross_text_gen_point = "reader"
    # DEV §2.2.95 / C344：读出项是纯无损形状开关，旧 ckpt 可显式开启/关闭。
    for name in ("source_word_readout_weight", "source_word_readout_tau",
                 "source_word_readout_chunk", "source_word_readout_recompute",
                 "source_word_readout_detach_source",
                 "source_word_readout_init",
                 "source_word_readout_freeze",
                 "word_readout_bank", "word_readout_bank_capacity",
                 "word_readout_bank_refit_every"):
        value = getattr(args, name, None)
        if value is not None:
            setattr(cfg, name, value)
    for name in ("token_frontend_center_anchor_weight",
                 "token_frontend_center_anchor_img_weight"):
        value = getattr(args, name, None)
        if value is not None:
            setattr(cfg, name, float(value))
    # C127 是可在旧 ckpt 上显式开启的实验开关；None 保留 resume cfg。
    for name in ("pooled_mean_pr_weight", "pooled_mean_pr_eps",
                 "pooled_mean_pr_memory_capacity",
                 "pooled_mean_pr_memory_max_age",
                 "pooled_mean_pr_target_r", "pooled_mean_pr_side",
                 "encoder_co_train_guard", "co_train_window_pr_weight",
                 "co_train_window_pr_r", "co_train_window_pr_samples",
                 "co_train_mean_pr_weight", "co_train_mean_pr_r",
                 "co_train_mean_pr_samples", "co_train_pr_backend",
                 "co_train_pr_ema_beta"):
        value = getattr(args, name, None)
        if value is not None:
            setattr(cfg, name, value)
    for name in ("adaptive_frame", "adaptive_frame_k", "adaptive_frame_center",
                 "adaptive_frame_momentum", "adaptive_frame_lam",
                 "adaptive_frame_decay", "adaptive_frame_refresh",
                 "adaptive_frame_min_rows", "adaptive_frame_tau",
                 "adaptive_frame_var_weight", "adaptive_frame_queue_size",
                 "adaptive_frame_dual_eps", "adaptive_frame_dual_eta",
                 "adaptive_frame_dual_lambda0", "adaptive_frame_dual_lambda_max",
                 "adaptive_frame_sync_readout",
                 "freeze_protected_head", "subspace_protected_head",
                 "pooled_protect_rank", "pooled_protect_basis",
                 "pooled_protect_mode"):
        value = getattr(args, name, None)
        if value is not None:
            setattr(cfg, name, value)
    if getattr(args, "image_recon_reduction", None) is not None:
        cfg.image_recon_reduction = args.image_recon_reduction
    if getattr(args, "rgb_normalization", None) is not None:
        cfg.rgb_normalization = args.rgb_normalization
    # DEV §2.2.266：CG-MCE-M opt-in 开关（None 保留 ckpt/默认；显式值覆盖）。
    for name in ("cg_mce_enabled", "cg_mce_weight", "cg_mce_target_ratio",
                 "cg_mce_tau_teacher", "cg_mce_tau_student",
                 "cg_mce_hard_anchor", "cg_mce_chunk_rows"):
        value = getattr(args, name, None)
        if value is not None:
            setattr(cfg, name, value)
    rgb_stats = getattr(args, "_rgb_stats", None)
    if rgb_stats:
        cfg.rgb_normalization = "fixed"
        cfg.rgb_mean = tuple(rgb_stats.get("mean", ()))
        cfg.rgb_scale = tuple(rgb_stats.get("scale", ()))
        cfg.rgb_stats_n_images = int(rgb_stats.get("n_images", 0) or 0)
        cfg.rgb_stats_source = str(rgb_stats.get("source", ""))
        cfg.rgb_stats_sha256 = str(rgb_stats.get("sha256", ""))
    return cfg


def restore_sequence_mean_memory_from_blob(bank, resume_blob, current_step=None):
    """Restore exact rows; never silently lose a nonempty enabled FIFO.

    Missing state is allowed only for a pre-C127/zero-capacity checkpoint.
    An empty schema-v1 state may accompany an explicit first enable.  Capacity
    overrides may keep the newest rows when shrinking; max-age must match.
    """
    sequence_state = resume_blob.get("sequence_mean_memory")
    ckpt_cfg = resume_blob.get("cfg") or {}
    if hasattr(ckpt_cfg, "__dict__"):
        ckpt_cfg = vars(ckpt_cfg)
    ckpt_capacity = int(ckpt_cfg.get("pooled_mean_pr_memory_capacity", 0) or 0)
    if not sequence_state:
        if ckpt_capacity > 0:
            raise RuntimeError(
                "曾启用 pooled_mean_pr_memory_capacity 的 resume 缺少 "
                "sequence_mean_memory；拒绝静默从空 FIFO 续训")
        print("[C127] checkpoint 无 sequence_mean_memory；"
              "本次按显式配置从空 FIFO 冷启动，不恢复历史序列行")
        return
    saved_rows = sequence_state.get("rows") or {}
    nonempty = any(len(saved_rows.get(mod, [])) for mod in ("image", "text"))
    # Capacity overrides intentionally keep the newest rows when shrinking.
    # A previously disabled/empty bank has no age semantics to preserve.
    bank.load_state_dict(
        sequence_state, strict_capacity=False,
        strict_max_age=nonempty or ckpt_capacity > 0)
    if current_step is not None and nonempty:
        newest = max(step for values in bank.steps.values() for step in values)
        if newest > int(current_step):
            raise RuntimeError(
                f"FIFO newest update step {newest} > resume step {current_step}")


def resolve_resume_micro_step(resume_blob, cfg):
    """C70：恢复全局 microbatch 相位；旧 legacy checkpoint 可由 step*g 推导。"""
    if resume_blob is None:
        return None
    value = resume_blob.get("global_micro_step")
    if value is None:
        if getattr(cfg, "cross_pred_query_mode", "legacy") != "legacy":
            raise ValueError("C70 ctx/alternate resume 需要 checkpoint.global_micro_step")
        return None
    value = int(value)
    if value < 0:
        raise ValueError("checkpoint.global_micro_step 必须为非负整数")
    return value


def init_shared_subspace_distill(model, path):
    """DEV §8.15：加载 p0h 离线标定到 SSD 的 non-trainable 读出。

    只覆盖 mu/proj/adapter/fitted 等拟合产物；FIFO rows/cursor/_filled/_since_fit
    保持新 run 的空状态。这样第 0 步即可用固定 A/CCA 产生 L_SSD，而首次在线
    maybe_fit 仍由本 run 的 warmup/refit 行数决定。resume 不得调用本函数。
    """
    raw = getattr(model, "module", model)
    mod = getattr(raw, "shared_subspace_distill", None)
    if mod is None:
        raise RuntimeError("shared_subspace_distill_init: SSD 模块不存在（检查 weight>0）")
    blob = torch.load(path, map_location="cpu", weights_only=False)
    state = blob.get("state", blob) if isinstance(blob, dict) else None
    if not isinstance(state, dict):
        raise ValueError("shared_subspace_distill_init: 文件缺少 state dict")
    meta = blob.get("meta", {}) if isinstance(blob, dict) else {}
    if int(meta.get("k", getattr(mod, "k", -1))) != int(mod.k):
        raise ValueError("shared_subspace_distill_init: k 与当前配置不一致")
    if str(meta.get("target", getattr(mod, "target", ""))) != str(mod.target):
        raise ValueError(
            f"shared_subspace_distill_init: target {meta.get('target')} != {mod.target}")
    if str(meta.get("side", getattr(mod, "side", ""))) != str(mod.side):
        raise ValueError(
            f"shared_subspace_distill_init: side {meta.get('side')} != {mod.side}")
    expected = {
        "mu_i": (mod.d_image,), "mu_t": (mod.d_text,),
        "proj_i": (mod.d_image, mod.k), "proj_t": (mod.d_text, mod.k),
        "adapter": (mod.d_student, mod.k),
    }
    with torch.no_grad():
        for name, shape in expected.items():
            if name not in state:
                raise ValueError(f"shared_subspace_distill_init: 缺少 {name}")
            value = state[name].detach().float()
            if tuple(value.shape) != shape:
                raise ValueError(
                    f"shared_subspace_distill_init: {name} {tuple(value.shape)} != {shape}")
            getattr(mod, name).copy_(value.to(getattr(mod, name).device,
                                              getattr(mod, name).dtype))
        if "canon_corr" in state:
            value = state["canon_corr"].detach().float()
            if tuple(value.shape) != (mod.k,):
                raise ValueError("shared_subspace_distill_init: canon_corr 形状错误")
            mod.canon_corr.copy_(value.to(mod.canon_corr.device, mod.canon_corr.dtype))
        fit_cos = state.get("fit_cos")
        if fit_cos is not None:
            mod.fit_cos.fill_(float(fit_cos))
        fit_rows = state.get("fit_rows", meta.get("n_fit", 0))
        mod.fit_rows.fill_(int(fit_rows))
        mod.fitted.fill_(True)
    return {"k": int(mod.k), "target": mod.target, "side": mod.side,
            "fit_rows": int(mod.fit_rows), "fit_cos": float(mod.fit_cos)}


def init_text_z_bypass(model, path):
    """DEV §8.14：用闭式 W0 热启动 text_online.z_bypass（只改在线权重）。

    W0 文件可为 ``{"W0": tensor[dim, d_tower]}``（nn.Linear 权重方向）或裸 tensor。target/anchor
    不在此修改：它们在 init-from 后保持零旁路/冻结锚，与零初始化臂的初始条件一致。
    """
    blob = torch.load(path, map_location="cpu", weights_only=False)
    weight = blob["W0"] if isinstance(blob, dict) and "W0" in blob else blob
    weight = weight.detach().float()
    module = getattr(getattr(model, "text_online", None), "z_bypass", None)
    if module is None:
        raise RuntimeError("frontend_z_bypass_init: text_online.z_bypass 不存在")
    if tuple(module.weight.shape) != tuple(weight.shape):
        raise ValueError(
            f"frontend_z_bypass_init: W0 {tuple(weight.shape)} 与 "
            f"text_online.z_bypass.weight {tuple(module.weight.shape)} 不匹配")
    with torch.no_grad():
        module.weight.copy_(weight.to(module.weight.dtype))
    return tuple(weight.shape)


def save_checkpoint(path, model, cfg, vocab_size, tokenizer_meta=None, save_dtype="fp32",
                    optimizer=None, step=0, rng_state=None, flow_optimizer=None,
                    flow_step=0, flow_target_steps=0, global_micro_step=None):
    """落盘模型权重 + 续训所需完整状态（供 inference 加载与 training --resume 续训）。

    tokenizer_meta：字符级为 {"type": "char", "itos": [...]}，
    LLaDA 为 {"type": "llada", "model": "GSAI-ML/LLaDA-8B-Instruct"}。
    save_dtype="bf16" 时权重转 bf16 再落盘（3b 档约 13.7GB，fp32 约 27.4GB）；
    inference 的 load_state_dict 会自动把 bf16 拷贝回 fp32 参数。
    optimizer / step / rng_state 为续训状态（--resume 恢复）；inference 忽略这些键。
    """
    # 小磁盘场景：设 JEPA_SAVE_NO_OPTIMIZER=1 则不持久化优化器状态，ckpt 缩小约 30%（1b 档 ~10G→~7.6G）。
    # resume 时 optimizer 为 None 会被自动跳过（重新初始化优化器），适用于从头训练的磁盘受限过夜场景；
    # 不设该变量时行为不变（仍保存完整续训状态）。
    if os.environ.get("JEPA_SAVE_NO_OPTIMIZER") == "1":
        optimizer = None
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    # 统一落盘 dtype：save_dtype="bf16" 时，model 权重与 optimizer moments 降到 bf16；
    # step 保持 fp32（Adafactor bias correction 依赖整数步数精度）；rng 的 uint8 非浮点原样保留。
    state = model.state_dict_for_save()
    # C43 的 pooled EMA 是统计量而非可训练权重：bf16 存档也保留 fp32。
    # 增量记忆 M̄ 的矩以 fp32 单独落盘（不参与 _cast_floating，统计量需精度），resume 时恢复。
    memory_bank_state = model.memory_bank.state_dict() if hasattr(model, "memory_bank") else None
    sequence_mean_state = (model.sequence_mean_memory.state_dict()
                           if hasattr(model, "sequence_mean_memory") else None)
    optimizer_state = optimizer.state_dict() if optimizer is not None else None
    flow_optimizer_state = flow_optimizer.state_dict() if flow_optimizer is not None else None
    if save_dtype == "bf16":
        # 逐张量转到 CPU 再降精度，避免在 GPU 上额外驻留一份权重。
        # §2.2.155 流式帧的矩与读出 W 是统计量（不是可训练权重）：bf16 存档也保留 fp32，
        # 否则 s_yy 的 8 位尾数会让闭式解在加载后产生可见漂移。
        native_mean_state = {
            k: (v.float() if v.is_floating_point() else v)
            for k, v in state.items()
            if k.startswith("np_") or k.startswith("cpd_text_nomask_")
            or k.startswith("pooled_frame.") or k.startswith("teacher_anchor.")}
        state = _cast_floating(
            {k: v for k, v in state.items() if k not in native_mean_state},
            torch.bfloat16)
        state.update(native_mean_state)
        if optimizer_state is not None:
            # moments（含量化 qmap/absmax）降 bf16；step 保持 fp32。resume 会把
            # 整个 optimizer state 转回 fp32 后再交给 bitsandbytes。
            optimizer_state = cast_optimizer_state_for_save(
                optimizer_state, torch.bfloat16)
        if flow_optimizer_state is not None:
            flow_optimizer_state = _cast_floating(flow_optimizer_state, torch.bfloat16)
            # 与主 optimizer 相同：step 不降到 bf16。
            for pstate in flow_optimizer_state.get("state", {}).values():
                if "step" in pstate and torch.is_tensor(pstate["step"]):
                    pstate["step"] = pstate["step"].float()
    torch.save(
        {
            "model": state,
            "cfg": dataclasses.asdict(cfg),
            "vocab_size": vocab_size,
            "tokenizer_meta": tokenizer_meta,
            "step": step,
            "optimizer": optimizer_state,
            "flow_optimizer": flow_optimizer_state,
            "flow_step": int(flow_step),
            "flow_target_steps": int(flow_target_steps),
            "global_micro_step": global_micro_step,
            "rng_state": rng_state,
            "memory_bank": memory_bank_state,
            "sequence_mean_memory": sequence_mean_state,
            # DEV (10p) gauge fix：帧是非持久属性，必须随 ckpt 保存，否则导出会用回 init 帧。
            "image_gauge_frame": (
                None if getattr(getattr(model, "module", model), "_gauge_R", None) is None
                else getattr(model, "module", model)._gauge_R.detach().clone()),
            # DEV §2.2.130 / C525：内容词辅助头 U 是 trainer 侧参数（不在 model
            # state_dict），作为独立键存取，仅用于续训；推理不读该键。
            "content_word_head": (
                None if getattr(model, "content_word_head", None) is None
                else {k: v.detach().cpu()
                      for k, v in model.content_word_head.state_dict().items()}),
        },
        path,
    )
    print(f"checkpoint 已保存: {path}（dtype={save_dtype}，step={step}）")


def compile_for_training(model, enabled, device):
    """训练侧 torch.compile 开关（不改变数学，仅算子融合 / 代码生成加速）。

    按子模块编译而非整模型：在线编码器主干（image/text/shared_online）+ 预测器
    （image/text_predictor）+ 解码器（image/text_decoder）。编码器内 SSM 的对角扫描
    若触发 graph break，torch.compile 会自动把该段回落 eager、其余线性/注意力/MLP 段
    仍被融合，不影响正确性。

    为什么不整模型编译：DDP(find_unused_parameters=True) + 动态 shape + EMA 目标每步
    load_state_dict 会让整图反复重编译，收益不稳；按子模块编译隔离风险，且编译必须在
    DDP wrap 之前完成（compile → DDP 是推荐顺序）。

    审计结论（除主干外还能加的部分）：
      ✓ 已编译：online 编码器主干、预测器、解码器（纯 matmul/attn/MLP，收益高、风险低）。
      · 可选未编译：target 编码器（EMA、no_grad，结构稳定可编译但收益较低）、
        velocity 流场（含采样循环，可能 graph break，暂缓）、proj（太小不值得）。
      ✗ 不编译：memory_bank（非 nn.Module 的在线统计）、anchor（EMA 副本）。
    CPU 下默认跳过（tiny 冒烟编译开销 > 收益）；--compile 1 可强制在 CPU 上开启用于验证。
    """
    if not enabled or not hasattr(torch, "compile"):
        return
    raw = model.module if isinstance(model, DDP) else model
    # CUDA 上不用 reduce-overhead（CUDA Graphs）：它复用输出张量存储，而本模型一次
    # forward 内多次调用不同 compiled 子模块（online/target encoder、predictor、decoder，
    # image/text），后一次 graph replay 会覆写前一次 backward 仍需的激活 → backward 崩
    # （"accessing tensor output of CUDAGraphs that has been overwritten"）。
    # default 仍走 inductor 算子融合（保留主要加速），但不捕获 graph、输出不复用存储，autograd 安全。
    mode = "default"
    compiled = []
    for name in ("image_online", "text_online", "shared_online", "predictor",
                 "img_from_txt", "txt_from_img", "image_decoder", "text_decoder"):
        mod = getattr(raw, name, None)
        if mod is not None:
            setattr(raw, name, torch.compile(mod, mode=mode))
            compiled.append(name)
    return compiled


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--preset", choices=list(PRESETS), default=None,
                        help="模型规模预设（默认见 model/config.py；不传=1b，CUDA 生产默认）")
    # 模型规模（覆盖 preset 默认值）
    parser.add_argument("--image-size", type=int, default=None)
    parser.add_argument("--text-mask-ratio", type=float, default=None,
                        help="文本侧单独掩码比例（§C556）；缺省沿用 mask_ratio=0.5，"
                             "给出 0–1 时只改文本侧，图像仍用 mask_ratio")
    parser.add_argument("--semantic-anchor-block", type=int, choices=(0, 1), default=None,
                        help="DEV §2.2.171 语义锚定块：冻结教师 pooler 经同一个固定 JL "
                             "投到共享锚定空间（默认 0；只服务样本级语义读出，"
                             "不得进 JEPA 预测/重建/decoder）")
    parser.add_argument("--semantic-anchor-block-dim", type=int, default=None,
                        help="锚定维度 k（0/缺省 = 教师维，P 为方阵 ⇒ 余弦逐位不变）")
    parser.add_argument("--semantic-anchor-teacher-dim", type=int, default=None,
                        help="教师 pooler 维（本仓库 768；换主干时显式覆盖）")
    parser.add_argument("--semantic-anchor-block-seed", type=int, default=None,
                        help="固定 JL 的种子（CPU 生成，与 GPU RNG 无关）")
    parser.add_argument("--patch-size", type=int, default=None)
    parser.add_argument("--dim", type=int, default=None)
    parser.add_argument("--hidden-dim", type=int, default=None)
    parser.add_argument("--depth", type=int, default=None, help="解码器层数")
    parser.add_argument("--frontend-depth", type=int, default=None)
    parser.add_argument("--core-depth", type=int, default=None)
    parser.add_argument("--core-attn-layers", type=int, default=None)
    parser.add_argument("--relation-norm-position", choices=["pre", "post"], default=None,
                        help="C169：关系核心 attention 与跨模态 reader 的 Norm 位置；默认 pre，resume 不可切换")
    parser.add_argument("--modality-update-mode",
                        choices=["all", "text", "image", "text_decoder", "cycle", "phases"], default=None,
                        help="C193：按 optimizer step 限制参数/EMA；all=旧行为，text_decoder=仅文本解码器，phases=顺序阶段")
    parser.add_argument("--modality-update-pattern", default=None,
                        help="cycle 模式，如 text,image,joint,joint")
    parser.add_argument("--modality-update-schedule", default=None,
                        help="phases 模式，如 text:100,image:100,joint:300；按全局 step，resume 禁改")
    parser.add_argument("--text-max-len", type=int, default=None)
    parser.add_argument("--heads", type=int, default=None)
    # 主干选型（§2.2.5）：encoder / trunk / decoder 三处显式分开。
    parser.add_argument("--encoder", choices=["transformer", "mamba", "hybrid"], default=None,
                        help="编码器前端主干（transformer|mamba|hybrid）")
    parser.add_argument("--decoder-source-skip", type=float, default=None,
                        help="C603（DEV §2.2.194）：text_decoder 隐状态残差注入 reader Z 的系数 α（默认 0 关闭）")
    parser.add_argument("--decoder-source-cross-attn",
                        type=lambda s: s.lower() in ("1", "true", "yes"), default=None,
                        help="C612（DEV §2.2.198）：text_decoder 目标 hidden → 源 Z cross-attention 残差（默认关）")
    parser.add_argument("--decoder-query-center-tokens",
                        type=lambda s: s.lower() in ("1", "true", "yes"), default=None,
                        help="DEV §2.2.269：decoder query/self 路径按有效 token 中心化，source 保留原始 Z（默认关）")
    parser.add_argument("--decoder-cross-attn-lr-scale", type=float, default=None,
                        help="C613：cross-attn 分支专属学习率倍数（相对基础 lr；默认 1.0）")
    parser.add_argument("--decoder-cross-attn-gate-learnable",
                        type=lambda s: s.lower() in ("1", "true", "yes"), default=None,
                        help="C616：cross-attn gate 是否可学习（0=固定 gate）")
    parser.add_argument("--decoder-cross-attn-gate-value", type=float, default=None,
                        help="C653（DEV §2.2.213）：固定 gate 的残差增益（默认 1.0；"
                             "g=1/sqrt(depth)=0.2041241452319315 为线性残差）")
    parser.add_argument("--decoder-cross-attn-bounded-linear",
                        type=lambda s: s.lower() in ("1", "true", "yes"), default=None,
                        help="C655（DEV §2.2.216）：V 逐头 RMSNorm + out_proj "
                             "Frobenius 归一化（默认 False=旧路径）")
    parser.add_argument("--decoder-cross-attn-bound-out-norm",
                        type=lambda s: s.lower() in ("1", "true", "yes"), default=None,
                        help="C695（DEV §2.2.235）：固定 out_proj Frobenius 范数为 "
                             "out_std*dim（不 RMSNorm V；默认 False=旧路径）")
    parser.add_argument("--decoder-cross-attn-bound-out-unit",
                        type=lambda s: s.lower() in ("1", "true", "yes"), default=None,
                        help="C696（DEV §2.2.236）：unit-Frobenius out_proj 投影 "
                             "||W||_F=1（不 RMSNorm V；默认 False=旧路径）")
    parser.add_argument("--decoder-source-content-line",
                        type=lambda s: s.lower() in ("1", "true", "yes"), default=None,
                        help="DEV §2.2.221：decoder message 源内容线（源 token max-pool "
                             "内容线与 attention message 凸组合；默认 False=旧路径）")
    parser.add_argument("--decoder-source-content-alpha", type=float, default=None,
                        help="DEV §2.2.221：源内容线与 attention message 凸组合权重 α（默认 0.5）")
    parser.add_argument("--decoder-cross-attn-msg-ratio-cap", type=float, default=None,
                        help="C646（DEV §2.2.209）：cross-attn message 逐 token RMS 上界 ρ（0=旧路径）")
    parser.add_argument("--decoder-cross-attn-msg-cap-mode", choices=["hard", "soft"],
                        default=None,
                        help="C647（DEV §2.2.211）：上界饱和函数 hard=min(1,R/r) | soft=R/sqrt(r²+R²)")
    parser.add_argument("--decoder-cross-attn-qk-norm", choices=["none", "cosine"],
                        default=None,
                        help="C652（DEV §2.2.212）：Q/K 归一化 none=旧路径 | cosine=逐 token ℓ2 余弦 logits")
    parser.add_argument("--decoder", choices=["transformer", "mamba", "hybrid"], default=None,
                        help="解码器主干（transformer|mamba|hybrid）")
    parser.add_argument("--backbone", choices=["transformer", "mamba", "hybrid"], default=None,
                        help="已弃用别名：同时设置 encoder/decoder/trunk_backbone")
    parser.add_argument("--attn-layers", type=int, default=None)
    # h/psi 反塌缩统计的跨 microbatch M̄ 窗口开关。
    parser.add_argument("--psi-h-ac-buffer", type=lambda s: s.lower() in ("1", "true", "yes"), default=None,
                        help="h 反塌缩统计跨 grad_accum microbatch 合并（默认开启；传 0 退回 per-microbatch 单因子对照）")
    parser.add_argument("--psi-var-ac-buffer", type=lambda s: s.lower() in ("1", "true", "yes"), default=None,
                        help="psi 输出 Z* 方差正则接入 M̄（默认开启；传 0 退回 per-microbatch 矩的单因子对照）")
    # 图像前端（§2.2.7）：patch（单层卷积）/ siglip2（LLaDA-V 前端：SigLIP-2 + MLP）
    parser.add_argument("--text-frontend", choices=["patch", "siglip2_text"], default=None)
    parser.add_argument("--siglip2-text-model", type=str, default=None)
    parser.add_argument("--freeze-text-tower", type=lambda s: s.lower() in ("1", "true", "yes"), default=None)
    parser.add_argument("--image-frontend", choices=["patch", "siglip2"], default=None)
    parser.add_argument("--siglip2-model", type=str, default=None)
    parser.add_argument("--freeze-vision", type=lambda s: s.lower() in ("1", "true", "yes"), default=None)
    parser.add_argument("--freeze-frontend-txt", type=lambda s: s.lower() in ("1", "true", "yes"), default=None,
                        help="C18：冻结文本输入嵌入/位置/frontend（head 前）；默认 0")
    parser.add_argument("--freeze-frontend-img", type=lambda s: s.lower() in ("1", "true", "yes"), default=None,
                        help="C18：冻结图像 patch 嵌入/位置/frontend（head 前）；默认 0")
    parser.add_argument("--text-connector-adapter-rank", type=int, default=None,
                        help="DEV §2.2.142 TCA：冻结文本 connector 上的低秩旁路秩；0=关闭")
    parser.add_argument("--text-connector-adapter-scale", type=float, default=None,
                        help="TCA 旁路缩放（rank>0 时生效）；默认 1.0")
    parser.add_argument("--frontend-z-bypass-source", choices=["frontend", "tower"],
                        default=None,
                        help="零初始化 post-core 旁路的输入源；tower 需 siglip2_text")
    parser.add_argument("--train-native-connector-txt", type=lambda s: s.lower() in ("1", "true", "yes"), default=None,
                        help="C53：冻结文本 frontend 时仅训练 SigLIP patch_embed.proj；默认 0")
    parser.add_argument("--train-native-connector-img", type=lambda s: s.lower() in ("1", "true", "yes"), default=None,
                        help="C53：冻结图像 frontend 时仅训练 SigLIP patch_embed.proj；默认 0")
    parser.add_argument("--native-text-no-mask", type=lambda s: s.lower() in ("1", "true", "yes"), default=None,
                        help="C57：仅取消 SigLIP 原生文本塔内部 key mask，下游 valid 不变；默认 0")
    parser.add_argument("--native-text-no-mask-target", type=lambda s: s.lower() in ("1", "true", "yes"),
                        default=None,
                        help="DEV §2.2.152：EMA 文本 target 也使用 no-mask 协议（协议一致臂）；默认 0")
    parser.add_argument("--text-head-input-norm", choices=["none", "running_std"], default=None,
                        help="C195：文本 head 前逐维 running 标准化；默认 none")
    parser.add_argument("--text-head-norm-momentum", type=float, default=None,
                        help="C195：running 标准化 EMA 动量；默认 0.01")
    parser.add_argument("--text-head-residual-scale", type=float, default=None,
                        help="C195：固定 JL 残差分支权重；0 关闭（默认）")
    parser.add_argument("--text-head-lowrank-rank", type=int, default=None,
                        help="C195b：P + U Vᵀ 可训练低秩残差 rank；0 关闭（默认）")
    parser.add_argument("--text-head-dense-residual", type=lambda s: s.lower() in ("1", "true", "yes"),
                        default=None,
                        help="C304：冻结 JL 基 + 稠密零初始化残差 W=base+delta（行空间可学习）；默认关闭")
    parser.add_argument("--text-head-jl-seed", type=int, default=None,
                        help="C195：固定 JL 残差/固定头种子；默认 20261211")
    parser.add_argument("--frontend-z-bypass", type=lambda s: s.lower() in ("1", "true", "yes"),
                        default=None,
                        help="C431/DEV §3.19.10：core(head(h))+零初始化 B h；不绕过 Z，默认关闭")
    parser.add_argument("--frontend-z-bypass-init", type=str, default=None,
                        help="DEV §8.14：可选 .pt 含 W0:[dim,768]（nn.Linear 权重方向），"
                             "init-from 后热启动文本塔旁路；默认空=零初始化")
    parser.add_argument("--pooled-protect-rank", type=int, default=None,
                        help="DEV §2.2.163 / README §3.36：池化侧坐标分配的保护维数 k；"
                             "0=关闭（逐位旧路径）")
    parser.add_argument("--pooled-protect-basis", type=str, default=None,
                        help="保护基 npz（含 {image,text}_basis/_std_head/_std_core）；"
                             "k>0 时必填")
    parser.add_argument("--pooled-protect-mode", choices=("head", "core"), default=None,
                        help="head=保护 Ux=D_head^-1 U（数学设计/新实验默认）；"
                             "core=保护 Uy=D_core U（旧实现，仅复现历史臂）")
    parser.add_argument("--freeze-protected-head",
                        type=lambda s: s.lower() in ("1", "true", "yes"), default=None,
                        help="DEV §2.2.200 / C623：每 step 后恢复 online 保护 head 前 k 行/bias "
                             "到初始化快照（需 pooled_protect_rank>0）")
    parser.add_argument("--subspace-protected-head",
                        type=lambda s: s.lower() in ("1", "true", "yes"), default=None,
                        help="DEV §2.2.207：梯度投影 + optimizer 后仿射回缩，保持任意正交基下的 "
                             "QW/Qb；其余 head 分量可训练（需保护 npz，且不能与 freeze 同开）")
    parser.add_argument("--adaptive-frame",
                        choices=("off", "center", "ridge", "cca", "learnable", "dual"),
                        default=None, help="DEV §2.2.202 / C632：自适应保护坐标帧")
    parser.add_argument("--adaptive-frame-k", type=int, default=None)
    parser.add_argument("--adaptive-frame-center", type=int, default=None)
    parser.add_argument("--adaptive-frame-momentum", type=float, default=None)
    parser.add_argument("--adaptive-frame-lam", type=float, default=None)
    parser.add_argument("--adaptive-frame-decay", type=float, default=None)
    parser.add_argument("--adaptive-frame-refresh", type=int, default=None)
    parser.add_argument("--adaptive-frame-min-rows", type=int, default=None)
    parser.add_argument("--adaptive-frame-tau", type=float, default=None)
    parser.add_argument("--adaptive-frame-var-weight", type=float, default=None)
    parser.add_argument("--adaptive-frame-queue-size", type=int, default=None)
    parser.add_argument("--adaptive-frame-dual-eps", type=float, default=None)
    parser.add_argument("--adaptive-frame-dual-eta", type=float, default=None)
    parser.add_argument("--adaptive-frame-dual-lambda0", type=float, default=None)
    parser.add_argument("--adaptive-frame-dual-lambda-max", type=float, default=None)
    parser.add_argument("--adaptive-frame-sync-readout",
                        type=lambda s: s.lower() in ("1", "true", "yes"), default=None,
                        help="DEV §2.2.210：U→UR 时同步旋转 W_raw 的 C/c（q→qR）；默认 0")
    parser.add_argument("--freeze-text-head", type=lambda s: s.lower() in ("1", "true", "yes"), default=None,
                        help="C195：冻结文本 head（配合固定 JL 头 ckpt）；默认 0")
    parser.add_argument("--text-head-polar-retract", type=lambda s: s.lower() in ("1", "true", "yes"), default=None,
                        help="C196：每个 optimizer step 后回拉文本 head 到行正交 polar 因子；默认 0")
    # 训练编排默认值集中在 model/config.py（单一事实源；training/train_config.py 为兼容 re-export）；以下一律 default=None，
    # parse 后由 DEFAULTS 回填。不要在这里写死数值，避免与入口脚本漂移。
    parser.add_argument("--steps", type=int, default=None)
    parser.add_argument("--schedule-steps", type=int, default=None,
                        help="课程/PAC/交叉掩码的归一化总步数（默认=--steps）；短程诊断可设为原长训练步数")
    parser.add_argument("--batch-size", type=int, default=None,
                        help="单次前向 microbatch（默认见 model/config.py=1；资源、更新延迟与样本条件允许时可显式设为 2/4）")
    parser.add_argument("--lr", type=float, default=None)
    parser.add_argument("--lr-warmup-steps", type=int, default=None,
                        help="C645：前若干 optimizer step 线性 warmup 到 base lr（0=不 warmup）")
    parser.add_argument("--lr-cosine",
                        type=lambda s: s.lower() in ("1", "true", "yes"), default=None,
                        help="C645：warmup 之后按 cosine 衰减到 base lr * lr_min_ratio（默认关）")
    parser.add_argument("--lr-min-ratio", type=float, default=None,
                        help="C645：cosine 末端的 lr 比例（默认 0.1）")
    parser.add_argument("--optim", choices=["adamw", "adafactor", "adamw8bit"], default=None)
    parser.add_argument("--weight-decay", type=float, default=None,
                        help="AdamW 解耦权重衰减；默认见 model/config.py=0.01，消融可显式设 0")
    parser.add_argument("--max-grad-norm", type=float, default=None,
                        help="梯度裁剪阈值（0=不裁剪，仍记录 grad_norm 供诊断爆炸/消失；>0 时裁剪到该范数；默认见 model/config.py）")
    parser.add_argument("--grad-accum", type=int, default=None,
                        help="梯度累积步数（>1 等效增大有效 batch；默认见 model/config.py=4，§2.2.14.16.4：让 M̄ B_eff 生效）")
    # 交叉掩码（§3.2 式 18）与 PAC（§3.4 式 21）
    parser.add_argument("--cross-mask", type=lambda s: s.lower() in ("1", "true", "yes"), default=None)
    parser.add_argument("--cross-text-all-mask-query", type=lambda s: s.lower() in ("1", "true", "yes"), default=None,
                        help="文本→图像跨模态 CE 使用全 mask 文本 query（默认关闭）")
    parser.add_argument("--good-view-enabled", type=lambda s: s.lower() in ("1", "true", "yes"), default=None,
                        help="多 caption + 图像 crop 的 good-view 总开关（默认关闭；需 parquet/HF manifest）")
    parser.add_argument("--good-view-data", type=lambda s: s.lower() in ("1", "true", "yes"), default=None,
                        help="C234：源视图使用 crop + 随机 caption A；None=继承 good-view-enabled")
    parser.add_argument("--good-view-target", type=lambda s: s.lower() in ("1", "true", "yes"), default=None,
                        help="C234：cross-pred target 使用完整图 + caption B；None=继承 good-view-enabled")
    parser.add_argument("--good-view-crop", type=lambda s: s.lower() in ("1", "true", "yes"), default=None,
                        help="C234：源图 random resized crop；None=继承 good-view-data")
    parser.add_argument("--good-view-random-caption", type=lambda s: s.lower() in ("1", "true", "yes"), default=None,
                        help="C234：源 caption A 随机选择；False=首 caption；None=继承 data")
    parser.add_argument("--cross-text-dense-ce", type=lambda s: s.lower() in ("1", "true", "yes"), default=None,
                        help="跨模态文本 CE 监督全部有效位置；必须同时开启全 mask query（默认关闭）")
    parser.add_argument("--cross-text-content-only-ce", type=lambda s: s.lower() in ("1", "true", "yes"), default=None,
                        help="C52：dense 跨模态 CE 排除 tokenizer 特殊/句界 ID；默认关闭")
    parser.add_argument("--cross-text-decoder-valid", type=lambda s: s.lower() in ("1", "true", "yes"), default=None,
                        help="C47：跨模态文本 decoder 接收目标 valid（内容位置/pad 隔离）；默认关闭")
    parser.add_argument("--cross-text-source-access", choices=["off", "append"], default=None,
                        help="DEV §2.2.90 / C331：源 token 直连文本 decoder（append=接到输入尾部，默认 off）")
    parser.add_argument("--cross-text-source-view", choices=["off", "centered", "mean"], default=None,
                        help="DEV §2.2.110 / C364：reader 看到的源 token 视图（centered=去每图 bag 码，默认 off）")
    parser.add_argument("--source-word-readout-weight", type=float, default=None,
                        help="DEV §2.2.95 / C344：源 token→文本 head 行的 logsumexp 加性读出权重（默认 0=关闭）")
    parser.add_argument("--source-word-readout-tau", type=float, default=None,
                        help="读出温度；tau→0 退化为 max_j cos(P s_j, w_k)")
    parser.add_argument("--source-word-readout-chunk", type=int, default=None,
                        help="[B,chunk,V] 中间张量分块大小（默认 64）")
    parser.add_argument("--source-word-readout-recompute",
                        type=lambda s: s.lower() in ("1", "true", "yes"), default=None,
                        help="1=逐分块 checkpoint（默认，反向激活 O(chunk·V)）；0=直接保存 O(S·V)")
    parser.add_argument("--source-word-readout-detach-source",
                        type=lambda s: s.lower() in ("1", "true", "yes"), default=None,
                        help="1=读出项 source 侧 stop-gradient（只改 logits 的对照臂）")
    parser.add_argument("--source-word-readout-init", default=None,
                        help="caption-bag 自监督预热的 P 文件（dev/fit_source_word_readout.py 产物；空=恒等初始化）")
    parser.add_argument("--source-word-readout-freeze",
                        type=lambda s: s.lower() in ("1", "true", "yes"), default=None,
                        help="1=冻结预热的 P（只训练图像路径）")
    parser.add_argument("--word-readout-bank",
                        type=lambda s: s.lower() in ("1", "true", "yes"), default=None,
                        help="DEV §2.2.101 / C351：训练侧配对记忆读出头（默认关闭；不进入损失）")
    parser.add_argument("--word-readout-bank-capacity", type=int, default=None,
                        help="FIFO 容量（默认 1024）")
    parser.add_argument("--word-readout-bank-refit-every", type=int, default=None,
                        help="每 N 个 optimizer step 闭式重拟合一次（默认 25）")
    parser.add_argument("--cross-text-decoder-grad-block", type=float, default=None,
                        help="C117：0=旧行为，1=跨模态文本CE不更新decoder参数；自重建不受影响")
    parser.add_argument("--freeze-text-decoder",
                        type=lambda s: s.lower() in ("1", "true", "yes"), default=None,
                        help="C291：冻结全部 text_decoder 参数更新，保留输入到reader/encoder的梯度")
    parser.add_argument("--cross-text-gen-point", choices=["reader", "predictor"], default=None,
                        help="C302：I→T CE 读取 reader（旧行为）或共享 predictor 的同一 latent 节点")
    parser.add_argument("--cross-cf-weight", type=float, default=None,
                        help="other-source 反事实 CE 排序权重；other 分支 detach，默认 0")
    parser.add_argument("--cross-cf-margin", type=float, default=None)
    parser.add_argument("--cross-cf-other-detach",
                        type=lambda s: s.lower() in ("1", "true", "yes"), default=None,
                        help="1=other 分支 stop-gradient（默认）；0=保留完整 own-other 差分梯度")
    parser.add_argument("--cross-target-logit-weight", type=float, default=None,
                        help="C100：正确 token own-other 平均 logit margin 权重；默认 0")
    parser.add_argument("--cross-ms-weight", type=float, default=None,
                        help="C111：同 step 多源 logistic CE ranking 权重；默认 0")
    parser.add_argument("--cross-ms-max-sources", type=int, default=None)
    parser.add_argument("--cross-ms-other-detach",
                        type=lambda s: s.lower() in ("1", "true", "yes"), default=None)
    parser.add_argument("--cross-zero-util-weight", type=float, default=None,
                        help="C25：own CE 相对 detached zero-attention 基线的 utility 权重，默认 0")
    parser.add_argument("--cross-zero-util-margin", type=float, default=None)
    parser.add_argument("--minimal-pair-enable", type=int, choices=[0, 1],
                        default=None,
                        help="C407：target-side minimal pair（同图像源换目标词），默认关闭")
    parser.add_argument("--minimal-pair-weight", type=float, default=None)
    parser.add_argument("--content-word-head-enable", type=int, choices=[0, 1],
                        default=None,
                        help="DEV §2.2.130 / C525：reader 输出上的丢弃式内容词辅助头（默认关闭）")
    parser.add_argument("--content-word-head-weight", type=float, default=None,
                        help="L_cw = CE(U r_j, w_j) 的权重；0=不创建头、不加损失")
    parser.add_argument("--content-word-head-ids", default=None,
                        help="逗号或换行分隔的内容词 token id（升序建头，集合/顺序即类别契约）")
    parser.add_argument("--snc-enable", type=int, choices=[0, 1], default=None,
                        help="DEV §2.2.149：源必要内容对比 SNC（默认关闭）")
    parser.add_argument("--snc-weight", type=float, default=None,
                        help="L_SNC = relu(tau - Δ) + deadzone_eps(Δ_ctl) 的权重；0=不加损失")
    parser.add_argument("--snc-tau", type=float, default=None,
                        help="内容双差的目标 margin（nat，绑定部署温度；默认 0.5）")
    parser.add_argument("--snc-eps", type=float, default=None,
                        help="同答案 donor 控制项的 deadzone 半宽（nat；默认 0.05）")
    parser.add_argument("--snc-answer-ids", default=None,
                        help="逗号或换行分隔的答案词 token id（决定哪里有内容答案位）")
    parser.add_argument("--snc-donor-capacity", type=int, default=None,
                        help="SNC donor 队列容量（行；默认 64，不进 ckpt）")
    parser.add_argument("--snc-donor-ce-weight", type=float, default=None,
                        help="DEV §2.2.180：donor 答案 CE 铰链的相对权重，绝对系数=snc_weight*本值；0=原 SNC")
    parser.add_argument("--minimal-pair-margin", type=float, default=None,
                        help="softplus(m - (CE_neg - CE_own)) 的 margin，单位 nats")
    parser.add_argument("--minimal-pair-lexicon", type=str, default=None,
                        help="同类单 token 词对，形如 'cat:dog,red:blue'；只在启动时解析一次")
    parser.add_argument("--minimal-pair-require-scene-filter", type=int,
                        choices=[0, 1], default=None,
                        help="1=负词不得出现在同图其他 caption；缺 scene 元数据即报错")
    parser.add_argument("--minimal-pair-delta-reference", type=int,
                        choices=[0, 1], default=None,
                        help="1=相对零注意力先验计算图像差分 delta（M1'，默认 1）")
    parser.add_argument("--cross-txt-reader", choices=["attention", "relation_field", "linear"], default=None,
                        help="C28：文本 query 的图像源读取基元，默认 attention")
    parser.add_argument("--cross-txt-attn-topk", type=int, default=None,
                        help="DEV §2.2.121：attention reader 每个 query/head 的 top-k 支撑；0=全 softmax")
    parser.add_argument("--cross-txt-attn-temp", type=float, default=None,
                        help="DEV §2.2.121：attention reader 的 softmax 温度；1=旧行为")
    parser.add_argument("--cross-txt-attn-temp-learnable",
                        type=lambda s: s.lower() in ("1", "true", "yes"), default=None,
                        help="DEV §2.2.121：逐 head 可学习 log 温度；初始 0=旧行为")
    parser.add_argument("--cross-txt-extra-slots", type=int, default=None,
                        help="C397：reader 的 source-only extra readout slots 数；0=关闭")
    parser.add_argument("--cross-txt-slot-specific",
                        type=lambda s: s.lower() in ("1", "true", "yes"), default=None,
                        help="§2.2.135：每个 slot 使用独立低秩输出残差")
    parser.add_argument("--cross-txt-slot-rank", type=int, default=None,
                        help="slot 专用低秩投影 rank（默认 8）")
    parser.add_argument("--cross-txt-slot-gamma", type=float, default=None,
                        help="slot 专用输出残差缩放（默认 .1）")
    parser.add_argument("--relation-field-k", type=int, default=None)
    parser.add_argument("--relation-field-rank", type=int, default=None)
    parser.add_argument("--relation-field-lambda", type=float, default=None)
    parser.add_argument("--relation-field-eta", type=float, default=None)
    parser.add_argument("--cross-txt-q-adapter", choices=["none", "lif", "gelu"],
                        default=None, help="C66：txt_from_img 的逐位置 Q 残差适配器")
    parser.add_argument("--cross-txt-q-adapter-ratio", type=float, default=None)
    parser.add_argument("--cross-txt-q-adapter-beta", type=float, default=None)
    parser.add_argument("--cross-txt-q-adapter-threshold", type=float, default=None)
    parser.add_argument("--cross-txt-q-adapter-steps", type=int, default=None)
    parser.add_argument("--cross-txt-q-adapter-gamma", type=float, default=None)
    parser.add_argument("--cross-txt-bypass",
                        choices=["none", "scalar", "diag", "lowrank"], default=None,
                        help="DEV §2.2.165：reader 尾部旁路（gate 零初始化，0=逐位等价）")
    parser.add_argument("--cross-txt-bypass-scale", type=float, default=None)
    parser.add_argument("--cross-txt-bypass-rank", type=int, default=None)
    parser.add_argument("--native-pool-distill-weight", type=float, default=None)
    parser.add_argument("--canonical-distill-weight", type=float, default=None,
                        help="DEV §2.2.179：规范坐标蒸馏权重（逐样本、96 维目标）")
    parser.add_argument("--canonical-frame-path", type=str, default=None,
                        help="16k 行标定的 CCA 帧 npz（canonical_frame_probe.py 产出）")
    parser.add_argument("--canonical-k", type=int, default=None)
    parser.add_argument("--canonical-source", choices=["frontend", "teacher"], default=None,
                        help="C571：帧的输入空间（frontend=trunk 池化行；"
                             "teacher=冻结 SigLIP2 pooler）")
    parser.add_argument("--canonical-objective", choices=["self", "cross"], default=None,
                        help="C571：监督自身（self）还是配对侧（cross，与读出同目标）")
    parser.add_argument("--canonical-head-init", type=str, default=None,
                        help="C568：共享头初值（离线闭式解 W，[dim,k] 或 {'W': ...}）")
    parser.add_argument("--canonical-head-frozen", type=int, default=None,
                        help="C568：冻结共享头 ⇒ 该损失只推动主干（z）")
    parser.add_argument("--head-frame-init", type=str, default=None,
                        help="DEV §2.2.182：帧保持的 head 初始化（含 image/text 正交基的 pt）")
    parser.add_argument("--head-frame-init-seed", type=int, default=None)
    parser.add_argument("--relational-metric-weight", type=float, default=None,
                        help="DEV §2.2.159：关系度量蒸馏（Gram 匹配）权重；默认 0（不建模块）")
    parser.add_argument("--relational-metric-queue", type=int, default=None)
    parser.add_argument("--relational-metric-min-rows", type=int, default=None)
    parser.add_argument("--relational-metric-image-weight", type=float, default=None)
    parser.add_argument("--relational-metric-text-weight", type=float, default=None)
    parser.add_argument("--relational-metric-center", type=int, default=None)
    parser.add_argument("--relational-metric-nce-weight", type=float, default=None,
                        help="DEV §2.2.170：队列 InfoNCE 权重；负例=队列里其它样本的教师行")
    parser.add_argument("--relational-metric-nce-tau", type=float, default=None)
    parser.add_argument("--pooled-unmasked-tap", type=lambda s: s.lower() in ("1", "true", "yes"),
                        default=None,
                        help="历史 C562u 冗余开关：默认 pooled 行已来自 clean 前向；"
                             "置 1 仅重复 clean 前向，不是 masked→unmasked 修复。"
                             "真正的 masked-ctx/clean 消融需独立 pooled_source")
    parser.add_argument("--relational-metric-paired-weight", type=float, default=None,
                        help="DEV §2.2.167：跨模态块对角（配对）项平方残差的权重；"
                             "0=均匀平均（默认），n-1=配对/非配对总权重相等")
    parser.add_argument("--relational-metric-joint", type=int, default=None,
                        help="DEV §2.2.164：0=逐模态 Gram（默认）；1=联合 Gram"
                             "（image/text 行拼成 2n 行集合，跨模态块进入目标函数）")
    parser.add_argument("--native-pool-text-last-nomask",
                        type=lambda s: s.lower() in ("1", "true", "yes"), default=None)
    parser.add_argument("--pooled-frame-weight", type=float, default=None,
                        help="DEV §2.2.154：学习式 pooled 帧（text→image 线性）平方对齐"
                             "权重；默认 0（不建模块）")
    parser.add_argument("--pooled-stream-frame", type=float, default=None,
                        help="DEV §2.2.155：流式最小二乘 pooled 帧（配对二阶矩记忆 + "
                             "闭式读出；buffer 非参数，无梯度）。1=开启，0/缺省=关闭")
    parser.add_argument("--pooled-stream-frame-lam", type=float, default=None,
                        help="流式帧的岭系数（相对 tr(Σyy)/d），默认 1e-3")
    parser.add_argument("--pooled-stream-frame-decay", type=float, default=None,
                        help="二阶矩 EMA 衰减；1=精确和（短程），<1=跟踪漂移（有偏）")
    parser.add_argument("--pooled-stream-frame-refresh", type=int, default=None,
                        help="每多少次 observe 闭式 refresh 一次，默认 10")
    parser.add_argument("--pooled-stream-frame-min-rows", type=int, default=None,
                        help="累计行数低于该值时保持恒等帧，默认 64")
    parser.add_argument("--teacher-anchor-frame", type=float, default=None,
                        help="DEV §2.2.156：教师锚定流式帧（两侧 pooled Z → 冻结教师"
                             "空间；buffer 非参数，无梯度）。1=开启，0/缺省=关闭")
    parser.add_argument("--teacher-anchor-lam", type=float, default=None,
                        help="锚定帧的岭系数（相对 tr(Σzz)/d），默认 0.01")
    parser.add_argument("--teacher-anchor-decay", type=float, default=None,
                        help="二阶矩 EMA 衰减；1=精确和，<1=跟踪漂移（有偏）")
    parser.add_argument("--teacher-anchor-refresh", type=int, default=None,
                        help="每多少次 observe 闭式 refresh 一次，默认 10")
    parser.add_argument("--teacher-anchor-min-rows", type=int, default=None,
                        help="累计行数低于该值时 fitted=False，默认 64")
    parser.add_argument("--teacher-anchor-dim", type=int, default=None,
                        help="教师 pooler 维度；缺省 768（SigLIP2-base）")
    parser.add_argument("--native-pool-distill-eps", type=float, default=None)
    parser.add_argument("--native-pool-residual-weight", type=float, default=None)
    parser.add_argument("--native-pool-residual-alpha", type=float, default=None)
    parser.add_argument("--native-token-distill-weight", type=float, default=None)
    parser.add_argument("--native-pool-shared-adapter", type=int, default=None,
                        help="§2.2.29(b)：image/text 教师适配器共享同一线性映射")
    parser.add_argument("--native-pool-init-seed", type=int, default=None,
                        help="C560 配对对照：>0 时在独立 fork RNG 中初始化 NP 适配器；默认 0")
    parser.add_argument("--native-pool-adapter-kind", type=str, default=None,
                        help="DEV §2.2.119(9k)：learned（默认）|closed_form")
    parser.add_argument("--native-pool-adapter-ridge", type=float, default=None,
                        help="闭式适配器的相对岭系数（λ=ridge·mean(diag(XᵀX))）")
    parser.add_argument("--native-pool-adapter-warmup", type=int, default=None,
                        help="闭式适配器首次拟合所需 FIFO 行数（须 > dim）")
    parser.add_argument("--native-pool-adapter-refit", type=int, default=None,
                        help="闭式适配器重估间隔（新增行数；0=只拟合一次）")
    parser.add_argument("--native-pool-adapter-capacity", type=int, default=None,
                        help="闭式适配器 FIFO 容量（行）")
    parser.add_argument("--native-pool-adapter-center", type=int, default=None,
                        help="DEV §2.2.119(9l)：closed_form 下中心化拟合与余弦（0|1）")
    parser.add_argument("--trunk-backbone", type=str, default=None,
                        help="DEV §2.2.119(10r)：共享 core/trunk 主干（空=沿用 encoder）")
    parser.add_argument("--core-backbone", type=str, default=None,
                        help="已弃用别名：等价于 --trunk-backbone")
    parser.add_argument("--core-norm-kind", type=str, default=None,
                        help="DEV §2.2.119(10r)：core 归一化 layernorm|scalar_rms")
    parser.add_argument("--core-qk-norm",
                        type=lambda s: s.lower() in ("1", "true", "yes"), default=None,
                        help="C645 / DEV §2.2.119.10：core attention 在 softmax 前对 Q/K "
                             "做逐头 RMS 归一化（默认关）")
    parser.add_argument("--core-ema-blocks", type=int, default=None,
                        help="DEV §2.2.119(10r)：追加的标量门控 EMA 块数（0=不追加）")
    parser.add_argument("--image-gauge-fix-position", type=str, default=None,
                        help="DEV §2.2.119(10r)：帧位置 post_core|pre_core")
    parser.add_argument("--shared-subspace-distill-weight", type=float, default=None,
                        help="DEV §2.2.132 教师共享子空间非对称蒸馏权重（默认 0）")
    parser.add_argument("--shared-subspace-distill-k", type=int, default=None,
                        help="教师 CCA 共享坐标维数（默认 16）")
    parser.add_argument("--shared-subspace-distill-fifo", type=int, default=None,
                        help="教师对与学生 pooled 的 FIFO 容量（默认 512 行）")
    parser.add_argument("--shared-subspace-distill-warmup-rows", type=int, default=None,
                        help="首次 CCA 拟合所需行数（默认 320）")
    parser.add_argument("--shared-subspace-distill-refit-rows", type=int, default=None,
                        help="CCA/适配器重估间隔（新增行数；0=只拟合一次）")
    parser.add_argument("--shared-subspace-distill-cca-ridge", type=float, default=None,
                        help="CCA 相对岭（λ=ridge·mean(diag(cov))，默认 10）")
    parser.add_argument("--shared-subspace-distill-adapter-ridge", type=float, default=None,
                        help="学生适配器相对岭（默认 1e-2）")
    parser.add_argument("--shared-subspace-distill-side", type=str, default=None,
                        help="被训练的侧：text（默认）|image")
    parser.add_argument("--shared-subspace-distill-target", type=str, default=None,
                        choices=["paired", "average"],
                        help="目标坐标：average=两侧均值（默认）|paired=对侧共享坐标")
    parser.add_argument("--shared-subspace-distill-init", type=str, default=None,
                        help="DEV §8.15：p0h 离线 CCA/适配器 .pt；init-from 后覆盖读出，"
                             "FIFO 仍从空开始；禁止与 resume 同用")
    parser.add_argument("--teacher-token-anchor-weight", type=float, default=None,
                        help="§2.2.29 token 级教师锚定权重（固定共享投影，默认 0）")
    parser.add_argument("--teacher-token-anchor-seed", type=int, default=None,
                        help="固定教师 token 投影的构造种子（默认 20261211）")
    parser.add_argument("--teacher-global-token", type=int, default=None,
                        help="§2.2.30：教师 pooler 固定投影全局 token（默认 0）")
    parser.add_argument("--teacher-global-token-seed", type=int, default=None,
                        help="全局 token 固定投影种子（默认 20261211）")
    parser.add_argument("--teacher-global-pred-weight", type=float, default=None,
                        help="§2.2.32 跨模态全局预测权重（默认 0）")
    parser.add_argument("--teacher-global-pred-hidden", type=int, default=None,
                        help="共享 predictor 隐藏维（默认 512）")
    parser.add_argument("--teacher-global-pred-anti-weight", type=float, default=None,
                        help="§2.2.34 predictor 输出队列 VICReg 权重（默认 0）")
    parser.add_argument("--teacher-global-pred-anti-gamma", type=float, default=None)
    parser.add_argument("--teacher-global-pred-anti-cov", type=float, default=None)
    parser.add_argument("--teacher-global-pred-anti-min-count", type=int, default=None)
    parser.add_argument("--teacher-global-pred-anti-queue", type=int, default=None)
    parser.add_argument("--teacher-global-pred-anti-eps", type=float, default=None)
    parser.add_argument("--raw-teacher-mean-weight", type=float, default=None,
                        help="§2.2.226 raw token-mean teacher-anchor 权重（默认 0；需 teacher_global_token=1）")
    parser.add_argument("--raw-teacher-mean-target-center", type=int, choices=[0, 1], default=None,
                        help="§2.2.271 TGC-RTA：RTA 目标按冻结教师目标共同均值因果中心化（默认 1，仅 raw_teacher_mean_weight>0 生效；0 回退 full-g）")
    parser.add_argument("--raw-teacher-mean-target-center-window", type=int, default=None,
                        help="DEV §2.2.271 TGC-RTA 教师目标均值窗口（默认 200）")
    parser.add_argument("--raw-teacher-shared-proj", type=str, default=None,
                        help="§2.2.256 PSA 固定教师共享子空间基 .pt（键 basis_image/basis_text；默认空=full-g）")
    parser.add_argument("--raw-teacher-shared-mode", choices=["proj", "remove"], default=None,
                        help="§2.2.256 PSA 模式：proj=只约束共享投影残差；remove=目标压到共享投影（默认 proj）")
    parser.add_argument("--raw-teacher-wc-basis", type=str, default=None,
                        help="§2.2.259 WC-RTA 固定教师 CCA 方向/权重 .pt（键 canonical_image/canonical_text/weights）")
    parser.add_argument("--raw-teacher-wc-weight", type=float, default=None,
                        help="§2.2.259 WC-RTA 损失权重（默认 0；需 teacher_global_token=1 且 basis 非空）")
    parser.add_argument("--raw-teacher-pgct-weight", type=float, default=None,
                        help="§2.2.275 候选 K 单目标 PGCT 损失权重（默认 0，不建算子）")
    parser.add_argument("--raw-teacher-pgct-mode", choices=["fixed", "online"], default=None,
                        help="§2.2.275 PGCT 算子模式：fixed=加载标定 .pt；online=训练流 FIFO 周期岭重拟合")
    parser.add_argument("--raw-teacher-pgct-basis", type=str, default=None,
                        help="§2.2.275 PGCT 算子 .pt（schema jepa-pgct-operator/v1；fixed 必填，online 可作初始算子）")
    parser.add_argument("--raw-teacher-pgct-private-weight", type=float, default=None,
                        help="§2.2.275 PGCT 单目标 W_pred=W_lin+W_nl+lambda_p*W_pr 的 lambda_p（默认 1.0）")
    parser.add_argument("--raw-teacher-pgct-metric-norm", choices=["none", "trace"],
                        default=None,
                        help="§2.2.276 PGCT 损失度量归一化：none=旧行为；trace=逐模态乘 d/tr(W_pred) 使 tr=d")
    parser.add_argument("--raw-teacher-pgct-stopgrad", type=int, choices=[0, 1], default=None,
                        help="§2.2.275 PGCT 目标/算子 stop-grad 开关（默认 1；0 仅诊断/未来可训练算子）")
    parser.add_argument("--raw-teacher-pgct-mask-seed", type=int, default=None,
                        help="§2.2.275 PGCT masked-view 确定性 seed 基数（默认 20261222）")
    parser.add_argument("--raw-teacher-pgct-mask-ratio", type=float, default=None,
                        help="§2.2.275 PGCT masked-view 遮蔽比例（默认 0.5）")
    parser.add_argument("--raw-teacher-pgct-online-capacity", type=int, default=None,
                        help="§2.2.275 PGCT online FIFO 容量（默认 128）")
    parser.add_argument("--raw-teacher-pgct-online-min-fit", type=int, default=None,
                        help="§2.2.275 PGCT online 首次/最小拟合行数（默认 32）")
    parser.add_argument("--raw-teacher-pgct-online-refit-every", type=int, default=None,
                        help="§2.2.275 PGCT online 每新增多少样本重拟合一次（默认 20）")
    parser.add_argument("--raw-teacher-pgct-ridge", type=float, default=None,
                        help="§2.2.275 PGCT 两阶段岭/KRR 的 ridge lambda（默认 0.01）")
    parser.add_argument("--raw-teacher-pgct-cov-ridge", type=float, default=None,
                        help="§2.2.275 PGCT 白化协方差 ridge floor（默认 1e-4）")
    parser.add_argument("--raw-teacher-bltca-weight", type=float, default=None,
                        help="§2.2.278 BL-TCA 双通道目标权重（默认 0，不建模块）")
    parser.add_argument("--raw-teacher-bltca-basis", type=str, default=None,
                        help="§2.2.278 BL-TCA 公共正交基 .pt（schema jepa-bltca-basis/v1）")
    parser.add_argument("--raw-teacher-bltca-operator", type=str, default=None,
                        help="§2.2.278 BL-TCA 固定 PGCT 算子 .pt（schema jepa-pgct-operator/v1）")
    parser.add_argument("--raw-teacher-bltca-private-weight", type=float, default=None,
                        help="§2.2.278 BL-TCA 私有通道权重 λ_p（默认 1.0）")
    parser.add_argument("--raw-teacher-bltca-alpha-sh-image", type=float, default=None,
                        help="§2.2.278 BL-TCA 共享通道 image 校准方差 α（默认 C841 校准常量）")
    parser.add_argument("--raw-teacher-bltca-alpha-sh-text", type=float, default=None,
                        help="§2.2.278 BL-TCA 共享通道 text 校准方差 α（默认 C841 校准常量）")
    parser.add_argument("--raw-teacher-bltca-alpha-pr-image", type=float, default=None,
                        help="§2.2.278 BL-TCA 私有通道 image 校准方差 α（默认 C841 校准常量）")
    parser.add_argument("--raw-teacher-bltca-alpha-pr-text", type=float, default=None,
                        help="§2.2.278 BL-TCA 私有通道 text 校准方差 α（默认 C841 校准常量）")
    parser.add_argument("--raw-teacher-obdc-weight", type=float, default=None,
                        help="§2.2.279 OBDC 固定正交分块双通道目标权重（默认 0，不建模块）")
    parser.add_argument("--raw-teacher-obdc-loss-mode", type=str, default=None,
                        help="§2.2.279/§2.2.280 OBDC 损失模式 trace|euclidean（默认 trace）")
    parser.add_argument("--raw-teacher-obdc-basis", type=str, default=None,
                        help="§2.2.279 OBDC 正交基 .pt（schema jepa-bltca-basis/v1，k*=109）")
    parser.add_argument("--raw-teacher-obdc-operator", type=str, default=None,
                        help="§2.2.279 OBDC 固定 PGCT 算子 .pt（schema jepa-pgct-operator/v1）")
    parser.add_argument("--raw-teacher-obdc-private-weight", type=float, default=None,
                        help="§2.2.279 OBDC 私有通道权重 λ_p（默认 1.0）")
    parser.add_argument("--raw-teacher-obdc-alpha-sh-image", type=float, default=None,
                        help="§2.2.279 OBDC 共享通道 image 校准方差 α（默认 C841 校准常量）")
    parser.add_argument("--raw-teacher-obdc-alpha-sh-text", type=float, default=None,
                        help="§2.2.279 OBDC 共享通道 text 校准方差 α（默认 C841 校准常量）")
    parser.add_argument("--raw-teacher-obdc-alpha-pr-image", type=float, default=None,
                        help="§2.2.279 OBDC 私有互补通道 image 校准方差 α（默认 C841 校准常量）")
    parser.add_argument("--raw-teacher-obdc-alpha-pr-text", type=float, default=None,
                        help="§2.2.279 OBDC 私有互补通道 text 校准方差 α（默认 C841 校准常量）")
    parser.add_argument("--semantic-pool-token", type=int, default=None,
                        help="§2.2.227 SAP 语义注意力池化均值通道开关（0/1，默认 0）")
    parser.add_argument("--semantic-pool-stopgrad-non-rta", type=int, default=None,
                        help="Stage 1：非 RTA 损失看到 detached 语义通道，仅 RTA 反传到 semantic_pool（0/1，默认 0）")
    parser.add_argument("--semantic-pool-lr-scale", type=float, default=None,
                        help="§2.2.227 SAP 参数 lr 倍率（默认 1.0）")
    parser.add_argument("--pac-new-lr-scale", type=float, default=None,
                        help="覆盖新模态前端/解码器参数组 lr 倍率（默认 None→3.0）")
    parser.add_argument("--pac-z-lr-scale", type=float, default=None,
                        help="覆盖 S2 起 shared/Z 参数组 lr 倍率（默认 None→0.1；1=不缩小）")
    parser.add_argument("--recon-weight", type=float, default=None,
                        help="自重建总权重（默认 None→cfg=1.0；仅用于损失平衡实验）")
    parser.add_argument("--cross-mask-weight", type=float, default=None,
                        help="cross_pred 权重（默认 None→cfg.cross_mask_weight=1；0=关闭）")
    parser.add_argument("--cross-pred-query-mode", choices=["legacy", "ctx", "alternate"],
                        default=None,
                        help="C70：legacy 旧行为；ctx 第二次掩码上下文+实际 replaced 目标；alternate 与全 mask query 互补交替")
    parser.add_argument("--cross-pred-loss", choices=["cosine", "l1"], default=None,
                        help="C75：cross-prediction 距离（默认 cosine）；l1=token 等权、坐标平均，不改目标集合")
    parser.add_argument("--cross-pred-normalization", choices=["legacy", "layered"], default=None,
                        help="DEV §2.2.72：legacy 旧路径；layered 多边 source/target/行归一化")
    parser.add_argument("--cross-pred-source-norm", choices=["mean", "sum"], default=None)
    parser.add_argument("--cross-pred-target-norm", choices=["mean", "sum"], default=None)
    parser.add_argument("--cross-pred-row-weight", choices=["instance", "token"], default=None)
    parser.add_argument("--cross-pred-missing",
                        choices=["renormalize", "fixed_k", "legacy_target_only"], default=None)
    parser.add_argument("--cross-pred-pair-scale", type=float, default=None,
                        help="layered 最外层尺度；K=3 默认 2 对齐旧 K=2 总常数损失")
    parser.add_argument("--cross-pred-target-weights", type=str, default=None,
                        help='JSON 对象，如 {"image":1,"text":1}；空=全部 1')
    parser.add_argument("--cross-weight", type=float, default=None,
                        help="图像/文本跨模态重建基础权重（默认 None→cfg=0.5；文本未单独覆盖时两者相同）")
    parser.add_argument("--cross-txt-weight", type=float, default=None,
                        help="C96：仅文本 target 跨模态 CE 的独立权重；None→沿用 cross-weight")
    parser.add_argument("--image-recon-reduction", choices=("pixel_mean", "patch_sum_mean"),
                        default=None, help="C119：图像重建 MSE 归约；None=沿用 cfg/ckpt")
    parser.add_argument("--rgb-normalization", choices=("none", "fixed"), default=None,
                        help="C119：图像 decoder 输出坐标协议；None=沿用 cfg/ckpt")
    parser.add_argument("--rgb-stats-file", type=str, default=None,
                        help="C119：训练集固定 RGB 统计 JSON（mean/scale/n_images/source/sha256）")
    parser.add_argument("--jepa-weight", type=float, default=None,
                        help="JEPA 总权重（默认 None→cfg=1.0）")
    parser.add_argument("--jepa-loss-kind", choices=["cosine", "ln_l1", "ln_l2"],
                        default=None, help="cosine=旧行为；ln_l1/ln_l2=V-JEPA 式")
    parser.add_argument("--ladder-stage",
                        choices=["full", "image", "text", "shared", "cross", "decoder"],
                        default=None,
                        help="P0 最小 JEPA 阶梯阶段；默认 full（完整配方）")
    parser.add_argument("--loss-scope", type=str, default=None,
                        help="full（默认）| paired_only | 逗号分隔的损失键（如 recon,cross）")
    parser.add_argument("--ema-decay-schedule", choices=["constant", "cosine"],
                        default=None, help="§2.2.31 目标 EMA 的 cosine 调度，默认 constant")
    parser.add_argument("--ema-decay-start", type=float, default=None,
                        help="cosine EMA 的 μ0，默认取 ema_decay")
    parser.add_argument("--ema-decay-end", type=float, default=None,
                        help="cosine EMA 的 μ1，默认 1.0")
    parser.add_argument("--stat-pred-weight", type=float, default=None,
                        help="C79 文本低维二阶统计掩码预测权重，默认 0")
    parser.add_argument("--stat-pred-img-weight", type=float, default=None,
                        help="C79 图像低维二阶统计掩码预测权重，默认 0")
    parser.add_argument("--stat-pred-rank", type=int, default=None)
    parser.add_argument("--stat-pred-hidden-ratio", type=float, default=None)
    parser.add_argument("--stat-pred-seed", type=int, default=None)
    parser.add_argument("--stat-pred-hidden-dim", type=int, default=None)
    parser.add_argument("--region-jepa-weight", type=float, default=None,
                        help="C92 phrase->masked-region JEPA 权重，默认 0")
    parser.add_argument("--region-jepa-max-groups", type=int, default=None,
                        help="C92 每图最多 phrase group 数，默认 8")
    parser.add_argument("--region-phrase-margin-weight", type=float, default=None,
                        help="C253 同图 phrase–region margin 权重，默认 0")
    parser.add_argument("--region-phrase-margin", type=float, default=None,
                        help="C253 margin 间隔，默认 0.1")
    parser.add_argument("--region-phrase-margin-max-groups", type=int, default=None,
                        help="C253 每图最多 phrase group 数，默认 8")
    parser.add_argument("--asv-verifier-weight", type=float, default=None,
                        help="ASV-D 最小 masked-view 验证器权重，默认 0；不是语义硬负例")
    parser.add_argument("--asv-verifier-margin", type=float, default=None,
                        help="ASV-D 验证器 hinge margin，默认 0.1")
    parser.add_argument("--asv-verifier-eps", type=float, default=None,
                        help="ASV-D 余弦/非空行数值阈值，默认 1e-6")
    parser.add_argument("--cross-pred-center-weight", type=float, default=None,
                        help="序列内中心化 cross-prediction 辅助权重，默认 0")
    parser.add_argument("--cross-pred-center-eps", type=float, default=None,
                        help="中心化目标残差范数门限，默认 1e-6")
    parser.add_argument("--cross-pred-pool-residual-weight", type=float, default=None,
                        help="§2.2.50 pooled 残差余弦权重（先减 FIFO target 均值）；默认 0")
    parser.add_argument("--cross-pred-pool-queue", type=int, default=None,
                        help="§2.2.50 FIFO 容量；默认 256")
    parser.add_argument("--cross-pred-pool-min-rows", type=int, default=None,
                        help="§2.2.50 FIFO 最少行数；默认 2")
    parser.add_argument("--cross-pred-pool-eps", type=float, default=None,
                        help="§2.2.50 目标残差范数门限；默认 1e-6")
    parser.add_argument("--pac", dest="pac_enabled",
                        type=lambda s: s.lower() in ("1", "true", "yes"), default=None,
                        help="覆盖 PAC 开关（默认开启；传 0 关闭）")
    parser.add_argument("--anchor-modality", choices=["image", "text"], default=None)
    # 二阶反塌缩统一为谱势（math.md §2.2.10.7，2026-12-03 精简）：--var-weight/--cov-weight/
    # --align-cov-weight/--align-gauss-weight/--align-ema-weight/--align-ema-alpha/--token-rank-weight
    # 均为谱势可等价替代项，已移除；当前由 --token-spectral-weight 承担 token 空间谱势。
    # 注：--align-var-weight 更早已并入 --escape-loss-weight（τ=1.0 逐字等价；escape 保留作 onset 放大器）。
    parser.add_argument("--anchor-frozen", type=lambda s: s.lower() in ("1", "true", "yes"), default=None,
                        help="冻结初始化锚点 f₀（逐 token Gram teacher；默认开启，传 0 关闭）")
    parser.add_argument("--block-mask", type=lambda s: s.lower() in ("1", "true", "yes"), default=None,
                        help="图像 block masking（I-JEPA 多块连续掩码；默认开启，传 0 退回逐位置 Bernoulli）")
    parser.add_argument("--block-mask-num", type=int, default=None)          # I-JEPA 式多块掩码的块数
    parser.add_argument("--spectral-reg", type=str, default=None)            # 谱势反塌缩：none|gauss|bures|lower|logdet|logsq；lower=单边低谱（DEV §2.2.11.8，默认 gauss）
    parser.add_argument("--joint-window-spectral-correction",
                        type=lambda s: s.lower() in ("1", "true", "yes"), default=None,
                        help="C192 DEV：步末补最终window与各块前缀gauss的行梯度差；仅单卡/full gauss，默认关闭")
    parser.add_argument("--spectral-eps", type=float, default=None)          # bures/logdet/logsq 特征值 clamp；不传=cfg/旧ckpt 1e-6
    parser.add_argument("--token-spectral-weight", type=float, default=None) # 谱势→有效 token Z；默认 0.3 开启
    parser.add_argument("--token-spectral-pac-ungated",
                        type=lambda s: s.lower() in ("1", "true", "yes"), default=None,
                        help="C139：仅 token_spectral 改用等权1/2模态系数，不影响PAC学习率/其他损失；不传=ckpt/preset")
    parser.add_argument("--token-trace-weight", type=float, default=None) # 平均谱能量 >1 的 hinge²；0=关闭
    parser.add_argument("--token-trace-norm-weight", type=float, default=None,
                        help="迹归一化相对谱集中惩罚；T<=eps 旁路，默认 0")
    parser.add_argument("--token-mpr-weight", type=float, default=None,
                        help="最小参与比铰链；PR>=r 后零惩罚，默认 0（DEV C5.3）")
    parser.add_argument("--token-mpr-r-cap", type=int, default=None,
                        help="r=min(d,n-1,r_cap)，默认 32；r<2/零迹时无效旁路")
    parser.add_argument("--token-mpr-eps", type=float, default=None)
    parser.add_argument("--token-corr-weight", type=float, default=None,
                        help="活跃维相关矩阵非对角均方；m<2/n<2/非有限时旁路，默认 0")
    parser.add_argument("--token-corr-var-eps", type=float, default=None,
                        help="相关谱仅排除 Σ_ii<=eps 的坐标，默认 1e-8")
    parser.add_argument("--text-embedding-init", choices=["random", "llada_pca"],
                        default=None, help="仅全新训练的文本嵌入初始化；resume/init-from 不覆盖权重")
    parser.add_argument("--text-embedding-init-path", type=str, default=None,
                        help="含 left/right_vectors、eigenvalues 的 LLaDA PCA .pt")
    parser.add_argument("--text-embedding-projection", choices=["random_orthogonal", "prefix"],
                        default=None, help="wte 4096→H 的初始化坐标投影，默认固定 seed 随机正交")
    parser.add_argument("--token-within-weight", type=float, default=None) # 序列内 rank-adaptive 谱势；0=关闭
    parser.add_argument("--pooled-mean-pr-weight", type=float, default=None,
                        help="C103：等权序列均值前缀窗口 PR 铰链；G<3/零迹旁路，默认0")
    parser.add_argument("--pooled-mean-pr-eps", type=float, default=None)
    parser.add_argument("--pooled-mean-pr-memory-capacity", type=int, default=None,
                        help="C127：跨step序列均值FIFO容量；0=旧step内前缀，仅单rank")
    parser.add_argument("--pooled-mean-pr-memory-max-age", type=int, default=None,
                        help="C127：历史行最大step年龄；0=不额外按年龄淘汰")
    parser.add_argument("--pooled-mean-pr-target-r", type=int, default=None,
                        help="DEV §2.2.119.4(10f)：固定 PR 目标 r；0=旧口径 min(d,G-1)")
    parser.add_argument("--pooled-mean-pr-side", default=None,
                        choices=["both", "image", "text"],
                        help="DEV §2.2.119.4(10f)：PR 守卫作用侧；默认 both")
    parser.add_argument("--pooled-mean-pr-ema-beta", type=float, default=None,
                        help="DEV (10s)：>0 时用跨 step EMA 二阶矩替代窗口谱；"
                             "β=1 且 cap=G 与窗口版逐位相同；默认 0=旧路径")
    parser.add_argument("--encoder-co-train-guard", choices=["auto", "on", "off"],
                        default=None,
                        help="C609/C611：encoder 共训反塌缩守卫（默认 auto：仅 "
                             "jepa_weight<=0 且 recon_weight<=0 的 CE/源训练启用）")
    parser.add_argument("--co-train-window-pr-weight", type=float, default=None,
                        help="C609：窗口总协方差 PR 铰链权重（默认 100）")
    parser.add_argument("--co-train-window-pr-r", type=int, default=None,
                        help="C609：窗口总协方差 PR 目标下限 r（默认 32）")
    parser.add_argument("--co-train-window-pr-samples", type=int, default=None,
                        help="C609：窗口总协方差 FIFO 样本数 K（默认 32）")
    parser.add_argument("--co-train-mean-pr-weight", type=float, default=None,
                        help="C609：图像序列均值 FIFO PR 铰链权重（默认 100）")
    parser.add_argument("--co-train-mean-pr-r", type=int, default=None,
                        help="C609：序列均值 PR 目标上限 r_cap（默认 16）")
    parser.add_argument("--co-train-mean-pr-samples", type=int, default=None,
                        help="C609：序列均值 FIFO 样本数 K（默认 32）")
    parser.add_argument("--co-train-pr-backend", choices=["fifo", "sufficient", "ema"],
                        default=None,
                        help="C630：fifo=旧 raw-token FIFO；sufficient=图像等权充分统计量"
                             "（等长等价/变长推广）；ema=双行数 EMA 有效样本秩")
    parser.add_argument("--co-train-pr-ema-beta", type=float, default=None,
                        help="C630 EMA β；0=由 mean K 推导 2/(K+1)（默认 0）")
    parser.add_argument("--token-pos-spectral-weight", type=float, default=None,
                        help="按内容位置跨 microbatch 中心化的 pooled 谱；ν=N-Q，默认 0")
    parser.add_argument("--token-within-pr-weight", type=float, default=None,
                        help="DEV §2.2.11.9：当前 microbatch 序列 W/N 的固定目标 PR 铰链，默认 0")
    parser.add_argument("--token-pos-pr-weight", type=float, default=None,
                        help="DEV §2.2.11.9：rank-local 位置 q 窗口 W/N 的 PR 铰链，默认 0")
    parser.add_argument("--token-group-pr-r-goal", type=int, default=None,
                        help="分组 PR 固定目标；必须 >=2 且 <=min(d,ν)，否则精确旁路，默认 4")
    parser.add_argument("--token-group-pr-eps", type=float, default=None)
    parser.add_argument("--token-within-energy-weight", type=float, default=None,
                        help="序列 W/N 的逐坐标未平方 energy hinge；默认 0")
    parser.add_argument("--token-pos-energy-weight", type=float, default=None,
                        help="位置 q W/N 的逐坐标未平方 energy hinge；默认 0")
    parser.add_argument("--token-group-energy-tau", type=float, default=None)
    parser.add_argument("--token-group-energy-std-eps", type=float, default=None)
    parser.add_argument("--token-group-energy-gate",
                        type=lambda s: s.lower() in ("1", "true", "yes"), default=None,
                        help="是否以 detach q_sigma 在 q0,q1 间门控 PR；默认 0=固定 gate=1")
    parser.add_argument("--token-group-energy-q0", type=float, default=None)
    parser.add_argument("--token-group-energy-q1", type=float, default=None)
    parser.add_argument("--paired-hsic-weight", type=float, default=None,
                        help="当前 step 配对 masked-mean 的 RBF HSIC；G<min-pairs 为 0（默认 0）")
    parser.add_argument("--paired-hsic-sigma", type=float, default=None,
                        help="RBF 带宽平方；0=当前窗口非零距离中位数（默认 0）")
    parser.add_argument("--paired-contrast-weight", type=float, default=None,
                        help="当前 step paired masked-mean 对称对比损失；G<2 为 0（默认 0）")
    parser.add_argument("--paired-contrast-temperature", type=float, default=None)
    parser.add_argument("--paired-contrast-warmup-steps", type=int, default=None)
    parser.add_argument("--paired-contrast-source", choices=["final", "head"], default=None,
                        help="辅助 InfoNCE 作用点：final=共同 Z（默认），head=shared core 前 head 输出")
    parser.add_argument("--caption-bow-weight", type=float, default=None,
                        help="§2.2.41 共享 pooled Z 内容 token 袋 BCE；默认 0")
    parser.add_argument("--shared-concept-weight", type=float, default=None,
                        help="§2.2.80 文本锚定概念分类器；默认 0")
    parser.add_argument("--shared-concept-lexicon", default=None,
                        help="概念词表 JSON：{\"ids\": [...]} 或 id 列表；权重>0 时必须提供")
    parser.add_argument("--shared-concept-anchor-ckpt", default=None,
                        help="可选：冻结文本锚 W 的 .pt（--save-anchor-w 输出）")
    parser.add_argument("--shared-concept-tau", type=float, default=None,
                        help="概念余弦 logits 温度；默认 0.07")
    parser.add_argument("--shared-concept-image-weight", type=float, default=None,
                        help="图像侧概念 CE 权重；默认 1")
    parser.add_argument("--shared-concept-text-weight", type=float, default=None,
                        help="文本侧锚 CE 权重；默认 1")
    parser.add_argument("--shared-concept-min-rows", type=int, default=None,
                        help="少于此有效行数时旁路；默认 1")
    parser.add_argument("--shared-concept-class-prior", default=None,
                        help="§2.2.81：训练流 gold 类先验 JSON（{prior:[...],ids:[...]}）")
    parser.add_argument("--shared-concept-class-balance", type=float, default=None,
                        help="§2.2.81：类平衡指数 β；0=等权（默认）")
    parser.add_argument("--shared-concept-class-balance-cap", type=float, default=None,
                        help="§2.2.81：权重上截断（0=不截断；C317 用 1）")
    parser.add_argument("--shared-concept-logit-bias", default=None,
                        help="§2.2.82：固定 p0h 参考类均值偏置 JSON（{bias,ids,tau}）")
    parser.add_argument("--shared-concept-logit-bias-ema", type=float, default=None,
                        help="§2.2.89：跨 step EMA 追踪类均值 logit；0=关闭（默认）")
    parser.add_argument("--shared-concept-text-grad", action="store_true",
                        default=None,
                        help="§2.2.117：文本 CE 梯度进入文本 token（对称双侧；默认关闭）")
    parser.add_argument("--shared-concept-multi-positive", action="store_true", default=None,
                        help="§2.2.83：同句所有词表词作为均匀正例（默认关闭）")
    parser.add_argument("--shared-concept-token-weight", type=float, default=None,
                        help="§2.2.114：集合值 token MIL（逐词 logsumexp）；默认 0")
    parser.add_argument("--shared-concept-token-coverage-weight", type=float,
                        default=None,
                        help="§2.2.114：覆盖 hinge 权重；默认 0（只监控）")
    parser.add_argument("--shared-concept-token-coverage-gamma", type=float,
                        default=None,
                        help="§2.2.114：覆盖阈值 γ 相对均匀份额 1/S 的比例；默认 0.5")
    parser.add_argument("--shared-concept-token-center", type=int, default=None,
                        help="§2.2.114：1=每图 token 去均值（默认），0=原始余弦")
    parser.add_argument("--shared-concept-token-class-ce", type=int,
                        choices=[0, 1], default=None,
                        help="§2.2.114/C377：1=词类维多标签 CE（替代纯覆盖项）；默认 0")
    parser.add_argument("--residual-queue-weight", type=float, default=None,
                        help="§2.2.84：per-class EMA 残差队列 InfoNCE；默认 0")
    parser.add_argument("--residual-queue-capacity", type=int, default=None,
                        help="§2.2.84：残差 FIFO 队列容量 K；默认 256")
    parser.add_argument("--residual-queue-beta", type=float, default=None,
                        help="§2.2.84：per-class EMA 速率 β；默认 0.05")
    parser.add_argument("--residual-queue-tau", type=float, default=None,
                        help="§2.2.84：残差余弦温度 τ；默认 0.07")
    parser.add_argument("--residual-queue-uniformity-weight", type=float, default=None,
                        help="§2.2.84：队列均匀性塌缩障碍权重；默认 0.1")
    parser.add_argument("--residual-vicreg-weight", type=float, default=None,
                        help="§2.2.85：残差 VICReg（对齐+方差+协方差）；默认 0")
    parser.add_argument("--cross-spectrum-weight", type=float, default=None,
                        help="§2.2.93：白化跨模态谱目标 1-J/d；默认 0（关闭）")
    parser.add_argument("--cross-spectrum-beta", type=float, default=None,
                        help="§2.2.93：跨 step 协方差 EMA 速率 β；默认 0.05")
    parser.add_argument("--cross-spectrum-eps-rel", type=float, default=None,
                        help="§2.2.93：白化相对谱下限（隐式秩截断）；默认 1e-2")
    parser.add_argument("--cross-spectrum-min-rows", type=int, default=None,
                        help="§2.2.93：协方差记忆就绪所需最小提交次数；默认 4")
    parser.add_argument("--cross-modal-bridge-enabled", type=int, default=None,
                        help="§2.2.101：启用无标签正交跨模态桥记忆；默认 0")
    parser.add_argument("--cross-modal-bridge-beta", type=float, default=None,
                        help="§2.2.101：矩记忆 EMA 速率；0=纯累积平均（默认）")
    parser.add_argument("--cross-modal-bridge-min-rows", type=int, default=None,
                        help="§2.2.101：桥就绪所需最小行数；默认 256")
    parser.add_argument("--cross-modal-bridge-solve-every", type=int, default=None,
                        help="§2.2.101：每多少个 optimizer step 刷新旋转 R；默认 25")
    parser.add_argument("--cross-modal-bridge-readout", type=int, default=None,
                        help="§2.2.101：把桥接进 shared_concept 图像侧读出；默认 0")
    parser.add_argument("--cross-modal-bridge-fifo-capacity", type=int, default=None,
                        help="§2.2.140：精确配对行 FIFO 容量；0=关闭（用 EMA 累积矩），"
                             ">0 时必须 >= min_rows")
    parser.add_argument("--cross-modal-bridge-cca-k", type=int, default=None,
                        help="§2.2.140：岭化 CCA 的 canonical 方向数；默认 0（不建）")
    parser.add_argument("--cross-modal-bridge-cca-ridge", type=float, default=None,
                        help="§2.2.140：CCA 相对岭系数；默认 0.1")
    parser.add_argument("--itm-weight", type=float, default=None,
                        help="§2.2.140.1：Z-only 图文匹配判别头权重；默认 0（不创建）")
    parser.add_argument("--itm-pool-rows", type=int, default=None,
                        help="§2.2.140.1：ITM 运行池容量（行）；默认 16")
    parser.add_argument("--itm-max-age-microbatches", type=int, default=None,
                        help="§2.2.140.1：池行最大 age（microbatch 计）；默认 16")
    parser.add_argument("--itm-temperature", type=float, default=None,
                        help="§2.2.140.1：打分温度；默认 1.0")
    parser.add_argument("--itm-detach-features", type=int, default=None,
                        help="§2.2.140.1：detach 共同 Z，只训 reader+头；默认 1")
    parser.add_argument("--shared-concept-center", type=int, default=None,
                        help="§2.2.101：shared_concept 读出先减运行均值；默认 0")
    parser.add_argument("--residual-vicreg-capacity", type=int, default=None,
                        help="§2.2.85：残差 FIFO 队列容量；默认 256")
    parser.add_argument("--residual-vicreg-beta", type=float, default=None,
                        help="§2.2.85：per-class EMA 速率 β；默认 0.05")
    parser.add_argument("--residual-vicreg-align-weight", type=float, default=None,
                        help="§2.2.85：对齐项权重；默认 0.1")
    parser.add_argument("--residual-vicreg-var-weight", type=float, default=None,
                        help="§2.2.85：方差铰链权重；默认 1.0")
    parser.add_argument("--residual-vicreg-var-target", type=float, default=None,
                        help="§2.2.85：每维 std 下限 γ；默认 0.21（C315 exp100）")
    parser.add_argument("--residual-vicreg-cov-weight", type=float, default=None,
                        help="§2.2.85：协方差去相关权重；默认 0.04")
    parser.add_argument("--residual-vicreg-eps", type=float, default=None,
                        help="§2.2.85：std/cos 平滑 eps；默认 1e-6")
    parser.add_argument("--cross-txt-query-residual-scale", type=float, default=None,
                        help="§2.2.86：txt_from_img query 残差比例；默认 1（0=只用 source attention）")
    parser.add_argument("--source-swap-margin-weight", type=float, default=None,
                        help="§2.2.86：源交换重建 margin；默认 0")
    parser.add_argument("--source-swap-margin-m", type=float, default=None,
                        help="§2.2.86：margin 目标间隔；默认 0.2")
    parser.add_argument("--source-swap-margin-capacity", type=int, default=None,
                        help="§2.2.86：donor bank 容量；默认 64")
    parser.add_argument("--icb-weight", type=float, default=None,
                        help="DEV §2.2.215：ICB 原生 token 集合内容绑定权重；默认 0")
    parser.add_argument("--icb-tau", type=float, default=None,
                        help="ICB 固定温度 τ（默认 0.07；预注册固定，不作扫描参数）")
    parser.add_argument("--icb-bank-capacity", type=int, default=None,
                        help="ICB detached FIFO donor bank 容量（默认 64）")
    parser.add_argument("--icb-seed", type=int, default=None,
                        help="ICB random donor 抽样种子（默认 123）")
    parser.add_argument("--z-output-center", type=int, default=None,
                        help="DEV §2.2.217 B1：Z 输出端因果 running-mean 去共模（0/1，默认 0）")
    parser.add_argument("--z-output-center-window", type=int, default=None,
                        help="Z 输出因果 running mean 窗口 W（默认 200）")
    parser.add_argument("--z-mean-feature-norm", type=int, default=None,
                        help="DEV §2.2.268 NFM-Z 逐样本特征归一化 token 均值通道（0/1，默认 0）")
    parser.add_argument("--z-mean-feature-norm-eps", type=float, default=None,
                        help="NFM-Z 均值通道特征 RMS 平滑 eps（默认 1e-6，须正）")
    parser.add_argument("--z-mean-energy-barrier-weight", type=float, default=None,
                        help="DEV §2.2.218 B2：全局均值能量势垒权重（默认 0 关闭）")
    parser.add_argument("--z-mean-energy-barrier-max-ratio", type=float, default=None,
                        help="DEV §2.2.218 B2：ρ 阈值 τ（默认 0.5）")
    parser.add_argument("--icb-objective", type=str, default=None,
                        help="DEV §2.2.219 D：ICB 方向目标 ce / hinge2（默认 ce）")
    parser.add_argument("--icb-hinge-margin", type=float, default=None,
                        help="DEV §2.2.219 D：hinge2 目标 margin m（默认 0.5）")
    parser.add_argument("--teacher-cross-gram-weight", type=float, default=None,
                        help="教师 Gram 锚定跨模态对齐；G=1 旁路（默认 0）")
    parser.add_argument("--teacher-cross-gram-min-pairs", type=int, default=None)
    parser.add_argument("--teacher-cross-gram-eps", type=float, default=None)
    parser.add_argument("--class-gram-weight", type=float, default=None,
                        help="DEV §2.2.109：类均值 Gram 记忆目标（默认 0）；"
                             "需要 shared_concept_weight>0 提供冻结锚行")
    parser.add_argument("--class-gram-eta", type=float, default=None,
                        help="§2.2.109：逐类 EMA 速率下限；η_c=max(η,1/(n_c+1))，默认 0.05")
    parser.add_argument("--class-gram-min-count", type=int, default=None,
                        help="§2.2.109：进入 Gram 的最少类计数，默认 2")
    parser.add_argument("--class-gram-shrink", type=float, default=None,
                        help="§2.2.109：低计数类向类均值的收缩强度 λ，默认 8（0=不收缩）")
    parser.add_argument("--class-gram-eps", type=float, default=None)
    parser.add_argument("--class-gram-spectral-balance", type=float, default=None,
                        help="§2.2.109：目标 Gram 逆二阶谱加权的相对地板 ρ（0=平权，默认 0）")
    parser.add_argument("--instance-retention-weight", type=float, default=None,
                        help="DEV §2.2.125：实例保护（语义商空间 FIFO 码本 CE）权重，默认 0")
    parser.add_argument("--instance-retention-tau", type=float, default=None,
                        help="实例保护的余弦温度，默认 0.07")
    parser.add_argument("--instance-retention-capacity", type=int, default=None,
                        help="每个查询抽样的冻结负例数（不含正例），默认 256")
    parser.add_argument("--instance-retention-seed", type=int, default=None,
                        help="负例抽样的固定种子，默认 1234")
    parser.add_argument("--instance-retention-ckpt", type=str, default=None,
                        help="dev/build_instance_bank.py 导出的 jepa.instance_bank/v1 冻结制品")
    parser.add_argument("--cross-pool-distill-weight", type=float, default=None,
                        help="逐样本跨模态教师蒸馏；B=1 有定义（默认 0）")
    parser.add_argument("--cross-pool-distill-eps", type=float, default=None)
    parser.add_argument("--cross-pool-distill-shared", type=int, choices=[0, 1],
                        default=None,
                        help="两模态共用同一个无 bias 线性教师适配器（DEV §2.2.119.2）")
    parser.add_argument("--cross-pool-distill-lr-mult", type=float, default=None,
                        help="CPD 适配器的 lr 倍率（默认 1.0；短训里 10–30 可让它先拟合）")
    parser.add_argument("--semantic-cone-weight", type=float, default=None,
                        help="语义锥 hinge（DEV §2.2.119.4）；默认 0")
    parser.add_argument("--semantic-cone-tau", type=float, default=None,
                        help="锥阈值 τ∈(0,1]：中心化配对余弦低于 τ 才施力（默认 .5）")
    parser.add_argument("--semantic-cone-text-weight", type=float, default=None,
                        help="文本侧 hinge 权重；0=文本 stop-grad（默认 0）")
    parser.add_argument("--semantic-cone-eps", type=float, default=None)
    parser.add_argument("--semantic-cone-anchor-project", type=lambda v: str(v).lower() in ("1", "true", "yes"), default=None,
                        help="DEV §2.2.119.4(10k)：锥只作用在冻结锚行空间的正交补；默认关")
    parser.add_argument("--semantic-cone-mean-alpha", type=float, default=None,
                        help="锥的 masked-mean EMA 率（1=每个 optimizer step 直接用该 step "
                             "全部 microbatch 均值；默认 .1，过大滞后会自废 hinge）")
    # DEV §2.2.119.4(10p) 图像侧 gauge fix（默认关）。
    parser.add_argument("--image-gauge-fix", type=lambda v: str(v).lower() in ("1", "true", "yes"),
                        default=None,
                        help="图像侧正交规范固定：R=polar(XcᵀYc) 作用在图像 token Z；默认关")
    parser.add_argument("--image-gauge-fix-init-frame", type=str, default=None,
                        help="配对 npz（image_final_mean/text_final_mean），用于闭式估计 R0")
    parser.add_argument("--image-gauge-fix-ramp-steps", type=int, default=None,
                        help="前 N 步用 polar 插值 ramp 到 R0；0=直接全量")
    parser.add_argument("--image-gauge-fix-track-every", type=int, default=None,
                        help="每 N 步用 FIFO 配对行闭式重估帧；0=固定 init 帧（默认 0）")
    parser.add_argument("--image-gauge-fix-track-rows", type=int, default=None,
                        help="重估帧所需最少行数（默认 256）")
    # DEV §2.2.119.4(9c) 跨模态词原型对齐（WPA，默认关闭）
    parser.add_argument("--word-proto-weight-img", type=float, default=None,
                        help="图像样本对文本词原型的多正例 softmax 权重（0=关）")
    parser.add_argument("--word-proto-weight-text", type=float, default=None,
                        help="文本样本对图像词原型的多正例 softmax 权重（0=关）")
    parser.add_argument("--word-proto-tau", type=float, default=None,
                        help="WPA 余弦温度（默认 0.1）")
    parser.add_argument("--word-proto-momentum", type=float, default=None,
                        help="词原型 EMA 动量（默认 0.99）")
    parser.add_argument("--word-proto-min-count", type=float, default=None,
                        help="某词命中数达到该值后才作为原型使用（默认 1）")
    parser.add_argument("--word-proto-holdout-groups", type=str, default=None,
                        help="留出词类别（逗号分隔，取 lexicon JSON 的 groups 键，如 color,nature）；"
                             "这些词只从 WPA 的 softmax 键与正例中移除，用于留出词验收")
    parser.add_argument("--teacher-memory-distill-weight", type=float, default=None,
                        help="冻结教师记忆检索蒸馏；B=1 有定义（默认 0）")
    parser.add_argument("--teacher-memory-capacity", type=int, default=None)
    parser.add_argument("--teacher-memory-min-size", type=int, default=None)
    parser.add_argument("--teacher-memory-min-energy", type=float, default=None)
    parser.add_argument("--teacher-memory-eps", type=float, default=None)
    parser.add_argument("--sample-contrast-weight", type=float, default=None,
                        help="P1 样本级对比头；B=1 用 FIFO 队列提供负样本（默认 0）")
    parser.add_argument("--sample-contrast-loss", choices=["infonce", "siglip"],
                        default=None, help="默认 infonce；siglip 为逐对 softplus 备选")
    parser.add_argument("--sample-contrast-proj-dim", type=int, default=None)
    parser.add_argument("--sample-contrast-shared", type=int, choices=[0, 1],
                        default=None, help="1=image/text 共用同一投影 MLP")
    parser.add_argument("--sample-contrast-head-kind",
                        choices=["mlp", "linear", "identity"],
                        default=None,
                        help="linear=无 bias 单线性投影（§2.2.27）；identity=无投影（需 "
                             "--sample-contrast-proj-dim==dim，判别项直接落在 pooled Z 上，"
                             "§2.2.137）；默认 mlp")
    parser.add_argument("--sample-contrast-freeze-head", type=int, choices=[0, 1],
                        default=None,
                        help="§2.2.119.7：冻结 shared+linear 头并按对数等距谱初始化。"
                             "可训练的共用端定帧力精确为零（命题 A′），只有冻结且"
                             "谱展布足够大才有定帧力；默认 0（逐位旧路径）")
    parser.add_argument("--sample-contrast-head-condition", type=float, default=None,
                        help="冻结臂的谱条件数 κ≥2（默认 10）；定帧力幅度 ∝ 相对谱展布")
    parser.add_argument("--sample-contrast-head-seed", type=int, default=None,
                        help="冻结臂 W_0 的初始化种子（进 checkpoint）")
    parser.add_argument("--sample-pool-kind", choices=["mean", "attn", "crossattn"], default=None,
                        help="mean=masked mean；attn=单 query；crossattn=样本条件 latent cross-attention（新建默认）")
    parser.add_argument("--sample-pool-lr-scale", type=float, default=None,
                        help="样本读出参数独立组的 lr 倍率；默认 10")
    parser.add_argument("--sample-pool-num-queries", type=int, default=None)
    parser.add_argument("--sample-pool-heads", type=int, default=None)
    parser.add_argument("--sample-pool-cond-rank", type=int, default=None)
    parser.add_argument("--sample-pool-slot-weight", type=float, default=None,
                        help="§2.2.52 共享槽级 InfoNCE；默认 0")
    parser.add_argument("--sample-pool-slot-queue", type=int, default=None)
    parser.add_argument("--sample-pool-slot-min-queue", type=int, default=None)
    parser.add_argument("--sample-pool-slot-temperature", type=float, default=None)
    parser.add_argument("--sample-pool-slot-center", type=int, choices=[0, 1],
                        default=None)
    parser.add_argument("--sample-pool-slot-var-weight", type=float, default=None)
    parser.add_argument("--sample-contrast-use-teacher-global", type=int,
                        choices=[0, 1], default=None)
    parser.add_argument("--sample-contrast-key-source",
                        choices=["online", "target"], default=None,
                        help="target=EMA target pooled Z 作为队列 key（P1-EMA）")
    parser.add_argument("--sample-contrast-queue-size", type=int, default=None)
    parser.add_argument("--sample-contrast-min-queue", type=int, default=None)
    parser.add_argument("--sample-contrast-temperature", type=float, default=None)
    parser.add_argument("--sample-contrast-bias", type=float, default=None)
    parser.add_argument("--sample-anticollapse-weight", type=float, default=None,
                        help="P1 样本级队列 VICReg 方差+协方差；默认 0")
    parser.add_argument("--sample-contrast-center", type=int, choices=[0, 1],
                        default=None,
                        help="1=用 target 队列投影均值去共模后再归一化（§2.2.26）")
    parser.add_argument("--sample-contrast-anti-weight", type=float, default=None,
                        help="P2：target 队列投影后的 VICReg 权重；默认 0")
    parser.add_argument("--sample-contrast-anti-gamma", type=float, default=None)
    parser.add_argument("--sample-contrast-anti-cov-weight", type=float, default=None)
    parser.add_argument("--sample-contrast-anti-min-count", type=int, default=None)
    parser.add_argument("--sample-contrast-anti-eps", type=float, default=None)
    parser.add_argument("--sample-window-weight", type=float, default=None,
                        help="P1 当前 optimizer-step 窗口 VICReg；检测即时塌缩（默认 0）")
    parser.add_argument("--sample-anticollapse-var-gamma", type=float, default=None)
    parser.add_argument("--sample-anticollapse-cov-weight", type=float, default=None)
    parser.add_argument("--sample-anticollapse-min-count", type=int, default=None)
    parser.add_argument("--sample-window-min-count", type=int, default=None)
    parser.add_argument("--sample-anticollapse-eps", type=float, default=None)
    parser.add_argument("--teacher-key-contrast-weight", type=float, default=None,
                        help="§2.2.36 冻结教师 g 作队列 key 的样本级 SigLIP/InfoNCE；默认 0")
    parser.add_argument("--teacher-key-contrast-loss", choices=["siglip", "infonce", "pair"],
                        default=None, help="默认 infonce；siglip=逐对 sigmoid；"
                                           "pair=§2.2.48 逐样本配对余弦（无负例）")
    parser.add_argument("--teacher-key-contrast-shared", type=int, choices=[0, 1],
                        default=None, help="1=image/text 共用同一投影头（默认 1）")
    parser.add_argument("--teacher-key-contrast-kind", choices=["linear", "mlp", "identity"],
                        default=None, help="默认 linear；identity 无参数、仅用于 teacher-key 维度相同的 query")
    parser.add_argument("--teacher-key-contrast-queue", type=int, default=None)
    parser.add_argument("--teacher-key-contrast-min-queue", type=int, default=None)
    parser.add_argument("--teacher-key-contrast-temperature", type=float, default=None)
    parser.add_argument("--teacher-key-contrast-bias", type=float, default=None)
    parser.add_argument("--teacher-key-contrast-center", type=int, choices=[0, 1],
                        default=None, help="1=用教师/query 队列均值去共模（默认 1）")
    parser.add_argument("--teacher-key-contrast-energy-weight", type=float, default=None,
                        help="query 中心化残差的总能量下限权重；默认 0")
    parser.add_argument("--teacher-key-contrast-energy-gamma", type=float, default=None)
    parser.add_argument("--teacher-key-contrast-direction",
                        choices=["both", "i2t", "t2i"], default=None,
                        help="§2.2.46 非对称方向：both=旧行为；i2t=只保留 0.5*i2t；"
                             "t2i=只保留 0.5*t2i")
    parser.add_argument("--teacher-key-contrast-hard-neg-k", type=int, default=None,
                        help="§2.2.47 教师相似度硬负例 top-k；0=关闭（默认）")
    parser.add_argument("--teacher-key-contrast-hard-neg-tau", type=float, default=None,
                        help="§2.2.47 假负例门控：key-key cos>=tau 的负键排除；默认 .9")
    parser.add_argument("--teacher-key-contrast-pair-dual-weight", type=float, default=None,
                        help="§2.2.48 pair 模式的 1-cos(q_i,q_t) 权重；默认 0，仅 direction=both")
    parser.add_argument("--teacher-key-text-nomask", type=int, choices=[0, 1],
                        default=None, help="§2.2.48 教师文本 key 用固定长度 no-mask 末位 pooler；默认 0")
    parser.add_argument("--teacher-key-query-ckpt", type=str, default=None,
                        help="§2.2.49 冻结共享线性 query 读出 A（z->key）的制品；"
                             "需要 teacher-key-contrast-weight>0、kind=linear、shared=1，"
                             "且不能与 --resume 同用")
    parser.add_argument("--teacher-key-query-source", choices=["content", "tokens"],
                        default=None, help="§2.2.39 query 来源；默认 content")
    parser.add_argument("--frozen-bank-weight", type=float, default=None,
                        help="§2.2.36 4f / §2.2.38 P0 冻结教师 pooled 特征 + 可学习 projection + B=1 bank；默认 0")
    parser.add_argument("--frozen-bank-loss", choices=["siglip", "infonce"], default=None)
    parser.add_argument("--frozen-bank-bias", type=float, default=None)
    parser.add_argument("--frozen-bank-queue", type=int, default=None)
    parser.add_argument("--frozen-bank-min-queue", type=int, default=None)
    parser.add_argument("--frozen-bank-temperature", type=float, default=None)
    parser.add_argument("--frozen-bank-center", type=int, choices=[0, 1], default=None)
    parser.add_argument("--frozen-bank-head-kind", choices=["linear", "mlp"], default=None)
    parser.add_argument("--frozen-bank-shared", type=int, choices=[0, 1], default=None)
    parser.add_argument("--teacher-global-proj-ckpt", type=str, default=None,
                        help="§2.2.38：从已有 ckpt 的冻结线性 key 头复制 teacher_global_proj；"
                             "需要 --teacher-global-token 1，且不能与 --resume 同用")
    # §2.2.37 条件样本记忆 / source margin / teacher audit / hard-pair token replay。
    parser.add_argument("--conditional-memory-enable", type=int, choices=[0, 1],
                        default=None)
    parser.add_argument("--conditional-memory-fresh-size", type=int, default=None)
    parser.add_argument("--conditional-memory-hard-size", type=int, default=None)
    parser.add_argument("--conditional-memory-stats-size", type=int, default=None)
    parser.add_argument("--conditional-memory-hard-tau", type=float, default=None)
    parser.add_argument("--conditional-memory-hard-max-age", type=int, default=None)
    parser.add_argument("--conditional-memory-hard-max-per-cluster", type=int,
                        default=None)
    parser.add_argument("--conditional-memory-min-count", type=int, default=None)
    parser.add_argument("--conditional-memory-cf-size", type=int, default=None)
    parser.add_argument("--conditional-memory-cf-tau", type=float, default=None)
    parser.add_argument("--conditional-memory-cf-max-age", type=int, default=None)
    parser.add_argument("--conditional-memory-cf-max-per-cluster", type=int,
                        default=None)
    parser.add_argument("--conditional-memory-cf-min-count", type=int, default=None)
    parser.add_argument("--source-margin-weight", type=float, default=None)
    parser.add_argument("--source-margin-margin", type=float, default=None)
    parser.add_argument("--source-margin-mode",
                        choices=["txt_from_img", "img_from_txt", "both"], default=None)
    parser.add_argument("--source-margin-teacher-gate", type=int, choices=[0, 1],
                        default=None)
    parser.add_argument("--teacher-audit-enable", type=int, choices=[0, 1],
                        default=None)
    parser.add_argument("--teacher-audit-anchor-size", type=int, default=None)
    parser.add_argument("--teacher-audit-audit-size", type=int, default=None)
    parser.add_argument("--teacher-audit-tau-agree", type=float, default=None)
    parser.add_argument("--teacher-audit-tau-disagree", type=float, default=None)
    parser.add_argument("--teacher-audit-fn-tau", type=float, default=None)
    parser.add_argument("--teacher-audit-max-age", type=int, default=None)
    parser.add_argument("--teacher-audit-max-per-cluster", type=int, default=None)
    parser.add_argument("--hard-pair-token-enable", type=int, choices=[0, 1],
                        default=None)
    parser.add_argument("--hard-pair-token-weight", type=float, default=None)
    parser.add_argument("--hard-pair-token-margin", type=float, default=None)
    parser.add_argument("--hard-pair-token-capacity", type=int, default=None)
    parser.add_argument("--hard-pair-token-min-count", type=int, default=None)
    parser.add_argument("--hard-pair-token-teacher-gate", type=int, choices=[0, 1],
                        default=None)
    parser.add_argument("--hard-pair-text-token-enable", type=int,
                        choices=[0, 1], default=None,
                        help="对称 image→text token 路由（默认关闭，仅 B=1）")
    parser.add_argument("--hard-pair-text-token-weight", type=float, default=None)
    parser.add_argument("--hard-pair-text-token-margin", type=float, default=None,
                        help="图像重建 MSE 单位的 margin，不能沿用文本 CE 的 nats margin")
    parser.add_argument("--hard-pair-text-token-capacity", type=int, default=None)
    parser.add_argument("--hard-pair-text-token-min-count", type=int, default=None)
    parser.add_argument("--hard-pair-text-token-teacher-gate", type=int,
                        choices=[0, 1], default=None)
    parser.add_argument("--paired-hsic-min-pairs", type=int, default=None,
                        help="HSIC 最少配对序列数，默认 3")
    parser.add_argument("--spectral-smallbatch-mode", choices=["full", "rank_adaptive"],
                        default=None, help="full=完整 C/n-I；rank_adaptive=按 r=min(n-1,d) 重标定 full gauss（非特征子空间选择，R26.0）")
    parser.add_argument("--gram-anchor-weight", type=float, default=None)    # 冻结锚点的逐 token Gram 权重
    parser.add_argument("--token-anchor-weight", type=float, default=None,
                        help="逐 token 有效位 MSE 到冻结初始锚；默认 0（DEV C6）")
    parser.add_argument("--pooled-spectral-band-target", type=float, default=None,
                        help="§2.2.111 池化谱带目标 PR/d；0=关闭。开启后 pooled 读出经 (z-mu)M+mu")
    parser.add_argument("--pooled-spectral-band-ridge-rel", type=float, default=None)
    parser.add_argument("--pooled-spectral-band-beta", type=float, default=None)
    parser.add_argument("--pooled-spectral-band-min-rows", type=int, default=None)
    parser.add_argument("--pooled-spectral-band-solve-every", type=int, default=None)
    parser.add_argument("--token-spectral-floor-rel", type=float, default=None,
                        help="§2.2.106 谱带证书：每图 token 协方差特征值地板 μ=ρ·λ_max，"
                             "0=关闭；开启后前向（含 eval）满足 PR/d ≥ ρ²")
    parser.add_argument("--token-center-anchor-weight", type=float, default=None,
                        help="C7-N：锚能量归一化的序列内居中几何；默认 0（DEV C8）")
    parser.add_argument("--token-center-anchor-min-energy", type=float, default=None)
    parser.add_argument("--token-var-weight", type=float, default=None,
                        help="§2.2.33 逐序列 token 居中能量下限；默认 0")
    parser.add_argument("--token-var-gamma-img", type=float, default=None,
                        help="§2.2.33 图像 RMS 能量下限；默认 0.2")
    parser.add_argument("--token-var-gamma-txt", type=float, default=None,
                        help="§2.2.33 文本 RMS 能量下限；默认 0.1")
    parser.add_argument("--token-var-eps", type=float, default=None)
    parser.add_argument("--token-rank-sensitive-weight", type=float, default=None,
                        help="§2.2.255 / C775 逐样本文本 token 秩敏感势 L_rank^eps 权重；默认 0（opt-in）")
    parser.add_argument("--token-rank-sensitive-eps", type=float, default=None,
                        help="§2.2.255 秩敏感势正则 eps；默认 1e-8")
    parser.add_argument("--token-center-pr-weight", type=float, default=None,
                        help="能量门控的当前 microbatch 序列内 PR；默认 0（DEV C8）")
    parser.add_argument("--token-center-pr-r-cap", type=int, default=None)
    parser.add_argument("--token-center-pr-energy-low", type=float, default=None)
    parser.add_argument("--token-center-pr-energy-high", type=float, default=None)
    parser.add_argument("--token-center-pr-eps", type=float, default=None)
    parser.add_argument("--token-c9-weight", type=float, default=None,
                        help="C9：逐序列 top-r 锚谱插值匹配；默认 0（DEV）")
    parser.add_argument("--token-c9-r-cap", type=int, default=None)
    parser.add_argument("--token-c9-eta", type=float, default=None)
    parser.add_argument("--token-c9-r99-fraction", type=float, default=None)
    parser.add_argument("--token-c9-min-anchor-energy", type=float, default=None)
    parser.add_argument("--token-c9-energy-low", type=float, default=None)
    parser.add_argument("--token-c9-energy-high", type=float, default=None)
    parser.add_argument("--token-c9-eps", type=float, default=None)
    parser.add_argument("--token-c10-weight", type=float, default=None,
                        help="C10：第 2..r 弱方向单侧地板；默认 0（DEV）")
    parser.add_argument("--token-c10-alpha", type=float, default=None)
    parser.add_argument("--token-c10-r-cap", type=int, default=None)
    parser.add_argument("--token-c10-eps", type=float, default=None)
    parser.add_argument("--token-mid-cos-weight", type=float, default=None,
                        help="C11：指定 frontend block 到冻结锚的逐 token 余弦；默认 0")
    parser.add_argument("--token-mid-cos-block", type=int, default=None)
    parser.add_argument("--token-direct-ctx-weight", type=float, default=None,
                        help="C13：被替换位置 context Z→EMA target 直接余弦；默认 0")
    parser.add_argument("--token-ctx-recon-weight", type=float, default=None,
                        help="C14：masked context 仅在 replaced 位置做同模态重建；默认 0")
    parser.add_argument("--cg-mce-enabled", dest="cg_mce_enabled",
                        type=lambda s: s.lower() in ("1", "true", "yes"),
                        default=None,
                        help="DEV §2.2.266：CG-MCE-M 同 caption 嵌套掩码软教师开关；默认关闭")
    parser.add_argument("--cg-mce-weight", type=float, default=None,
                        help="DEV §2.2.266：CG-MCE-M 损失权重；默认 0")
    parser.add_argument("--cg-mce-target-ratio", type=float, default=None,
                        help="DEV §2.2.266：目标集 E 占学生掩码位置比例 rho∈(0,1]；默认 0.5")
    parser.add_argument("--cg-mce-tau-teacher", type=float, default=None,
                        help="DEV §2.2.266：教师分布温度；默认 1.0")
    parser.add_argument("--cg-mce-tau-student", type=float, default=None,
                        help="DEV §2.2.266：学生分布温度；默认 1.0")
    parser.add_argument("--cg-mce-hard-anchor", type=float, default=None,
                        help="DEV §2.2.266 M10：硬锚定混合教师 α∈[0,1]；0 纯软，1 退化为硬 CE；默认 0")
    parser.add_argument("--cg-mce-chunk-rows", type=int, default=None,
                        help="DEV §2.2.266：词表 softmax/CE 分块行数；默认 256")
    parser.add_argument("--token-center-cos-weight", type=float, default=None,
                        help="C15：文本逐序列居中 context→frozen anchor 余弦；默认 0")
    parser.add_argument("--token-center-cos-img-weight", type=float, default=None,
                        help="C15：图像逐序列居中 context→frozen anchor 余弦；默认 0")
    parser.add_argument("--token-frontend-center-cos-weight", type=float, default=None,
                        help="C16：文本 frontend 最终 norm 输出的居中 anchor 余弦；默认 0")
    parser.add_argument("--token-frontend-center-anchor-weight", type=float, default=None,
                        help="C78：文本 frontend norm 的锚能量归一化残差，默认 0")
    parser.add_argument("--token-frontend-center-anchor-img-weight", type=float, default=None,
                        help="C78：图像 frontend norm 的锚能量归一化残差，默认 0")
    parser.add_argument("--token-frontend-center-cos-img-weight", type=float, default=None,
                        help="C16：图像 frontend 最终 norm 输出的居中 anchor 余弦；默认 0")
    parser.add_argument("--token-c17-weight", type=float, default=None,
                        help="C17：文本 anchor 特征方向白化残差；默认 0（DEV）")
    parser.add_argument("--token-c17-img-weight", type=float, default=None,
                        help="C17：图像同构项；默认 0（DEV）")
    parser.add_argument("--token-c17-rho", type=float, default=None)
    parser.add_argument("--token-c17-r-cap", type=int, default=None)
    parser.add_argument("--token-c17-eps", type=float, default=None)
    parser.add_argument("--gram-max-tokens", type=int, default=None)         # Gram 采样上限（0=不采样；默认 4096 覆盖最大 N）
    # PSCO 状态依赖收缩算子（§3.7.3）
    parser.add_argument("--psi", dest="psi_enabled",
                        type=lambda s: s.lower() in ("1", "true", "yes"), default=None)
    parser.add_argument("--psi-transient-steps", type=int, default=None)
    parser.add_argument("--psi-scan-steps", type=int, default=None)
    parser.add_argument("--psi-delta", type=float, default=None)
    parser.add_argument("--psi-gamma", type=float, default=None)
    parser.add_argument("--psi-residual", choices=["none", "mlp"], default=None)
    parser.add_argument("--psi-readout-weight", type=float, default=None)
    parser.add_argument("--psi-var-weight", type=float, default=None)
    parser.add_argument("--psi-stop-weight", type=float, default=None)
    parser.add_argument("--psi-consist-weight", type=float, default=None)
    parser.add_argument("--psi-h-var-weight", type=float, default=None)   # 防线 4：h 方差下界（防 h 塌缩为常数）
    parser.add_argument("--psi-h-cov-weight", type=float, default=None)   # 防线 4：h 协方差去相关（防 h 低秩）
    # token IPR 仅保留只读健康诊断，不参与损失。
    parser.add_argument("--psi-nontriv-weight", type=float, default=None) # 防线 5：轨迹非平凡性惩罚
    parser.add_argument("--psi-gen-weight", type=float, default=None)     # 生成项权重（旧 cfg 可能非零）
    parser.add_argument("--psi-nontriv-eps", type=float, default=None)    # 防线 5：首步位移下界阈值
    parser.add_argument("--flow", dest="flow_enabled",
                        type=lambda s: s.lower() in ("1", "true", "yes"), default=None)
    parser.add_argument("--flow-depth", type=int, default=None)
    parser.add_argument("--flow-loop-depth", type=int, default=None,
                        help="DEV §4.1.12：共享 flow block 的深度回环次数；1=旧路径")
    parser.add_argument("--flow-heads", type=int, default=None)
    parser.add_argument("--flow-steps", type=int, default=None)
    parser.add_argument("--flow-weight", type=float, default=None)
    parser.add_argument("--flow-cond", dest="flow_cond_enabled",
                        type=lambda s: s.lower() in ("1", "true", "yes"), default=None)
    parser.add_argument("--flow-cond-weight", type=float, default=None)
    parser.add_argument("--flow-adaln", type=lambda s: s.lower() in ("1", "true", "yes"), default=None)
    # EBReg 反塌缩 score 场（§2.2.9 速度-分数对偶：复用 Flow 速度场主干 + score 头）
    parser.add_argument("--score", dest="score_enabled",
                        type=lambda s: s.lower() in ("1", "true", "yes"), default=None,
                        help="EBReg 反塌缩 score 头（共享 Flow 速度场主干；默认开启，传 0 关闭）")
    parser.add_argument("--score-dsm-weight", type=float, default=None)      # DSM score 训练权重（训 score 头拟合 Z 的 score）
    parser.add_argument("--score-anchor-weight", type=float, default=None)   # score 锚权重（‖z+s‖² 推向 N(0,I)）
    parser.add_argument("--score-valid-mask", type=lambda s: s.lower() in ("1", "true", "yes"), default=None,
                        help="C151：score/DSM 屏蔽 pad key 并按有效 token 元素归一化；默认沿用 ckpt/False")
    parser.add_argument("--score-sigma-min", type=float, default=None)       # DSM 噪声尺度下界
    parser.add_argument("--score-sigma-max", type=float, default=None)       # DSM 噪声尺度上界
    parser.add_argument("--score-anchor-sigma", type=float, default=None)    # score 锚平滑评估尺度
    parser.add_argument("--share-trunk", type=lambda s: s.lower() in ("1", "true", "yes"), default=None)
    parser.add_argument("--share-frontend-proj",
                        type=lambda s: s.lower() in ("1", "true", "yes"), default=None)
    parser.add_argument("--frontend-proj-kind", choices=["mlp", "linear_iso"],
                        default=None)
    parser.add_argument("--frontend-proj-seed", type=int, default=None)
    parser.add_argument("--embed-factor", type=int, default=None)  # 文本词嵌入低秩分解维 F（0=关闭）
    parser.add_argument("--grad-checkpoint", type=lambda s: s.lower() in ("1", "true", "yes"), default=None)  # 梯度检查点（省激活显存）
    parser.add_argument("--compile", type=lambda s: s.lower() in ("1", "true", "yes"), default=None,
                        help="torch.compile 训练热路径：不传=auto（CUDA 开 / CPU 关），1=true 强制开，0=false 关。"
                             "编译在线编码器主干 + 预测器 + 解码器（按子模块编译，DDP 前）。")
    # 主干 SSM 选择性扫描后端（math.md §3.7.4）：mamba/hybrid 的 SSM 层用真选择性扫描核
    parser.add_argument("--ssm-selective", type=lambda s: s.lower() in ("1", "true", "yes"), default=None,
                        help="主干 SSM 用 SelectiveSSMBlock（真选择性扫描，§3.7.4）："
                             "不传=auto（CUDA 且 encoder/trunk_backbone/decoder 任一∈{mamba,hybrid} 时开），1=强制开，0=关。"
                             "CUDA+mamba 可用走融合核，否则回退同递推 torch 实现；False 逐字等价旧行为。")
    parser.add_argument("--ssm-spec-weight", type=float, default=None,
                        help="L_spec 谱正则权重（软推 Ā 上界远离 1，默认 0.0 关闭）")
    parser.add_argument("--ssm-token-center", type=float, default=None,
                        help="C12：SSM norm1 前逐序列 token 共模插值 λ∈[0,1]；默认 None→cfg=0 旧路径")
    parser.add_argument("--ssm-scan-residual-scale", type=float, default=None,
                        help="C195c：SSM 扫描分支残差缩放 α∈[0,1]；默认 None→cfg=1.0 旧行为")
    parser.add_argument("--ssm-readout", choices=["state", "cd_rms"], default=None,
                        help="C282：state=旧状态直出；cd_rms=C/D/RMS 读出。结构开关，resume 必须沿用")
    parser.add_argument("--ssm-readout-init-std", type=float, default=None,
                        help="C307：cd_rms 的 D/gamma 初始化标准差；默认 0=C288 零初始化，C 仍恒等")
    parser.add_argument("--ssm-readout-lr-scale", type=float, default=None,
                        help="C307：全部可训练 SSM readout 参数的独立 LR 倍率；默认 1=留在原参数组")
    # 平稳性门控多阶段课程（§3.4.2；默认开启，传 0 退回旧行为）
    parser.add_argument("--curriculum-enabled", type=lambda s: s.lower() in ("1", "true", "yes"), default=None,
                        help="平稳性门控多阶段课程（默认开启；传 0 关闭，退回旧行为）")
    parser.add_argument("--curriculum-psi-reg-scale", type=float, default=None,
                        help="S1/S2 期间 Ψ 纯正则（var/h_var/h_cov）权重缩放（默认 1.0 全权重，区别于读端薄接口 psi_read ×0.3）")
    parser.add_argument("--curriculum-s1-end", type=float, default=None,
                        help="S1→S2 边界（归一化步数）：S1 只写/建 Z（默认 0.45；score_anchor 激活已解耦到 --score-anchor-start）")
    parser.add_argument("--curriculum-s3-start", type=float, default=None,
                        help="S3 起始（归一化步数），即 Ψ 改端 L_consist/L_gen 激活起点（默认 0.55；动态门控开启时仅作固定比例回退路径的默认值）")
    parser.add_argument("--curriculum-eps", type=float, default=None,
                        help="动态门控 drift_t 平稳阈值 ε（默认 0.02，设计断言，tiny 冒烟标定）")
    parser.add_argument("--curriculum-stationary-window", type=int, default=None,
                        help="动态门控滑窗步数 w（默认 200，设计断言）")
    parser.add_argument("--curriculum-dynamic-gating", type=lambda s: s.lower() in ("1", "true", "yes"), default=None,
                        help="S1→S3 指标动态门控（默认开启；传 0 退回固定步数比例，等价旧行为）")
    parser.add_argument("--curriculum-max-s1-frac", type=float, default=None,
                        help="动态门控有界回退上界 t_max（默认 0.6）：S3 最迟在该归一化步数强制开启")
    parser.add_argument("--curriculum-use-mbar-delta", type=lambda s: s.lower() in ("1", "true", "yes"), default=None,
                        help="合成门控：把 M̄ 尺度差 Δ=σ_fast−σ_slow 的启发式阈值合取进 S3 推进判据（默认 False；True 时需 drift<ε 且 |Δ|<δ 才提前推进。Lean 只证合取使调度更严、只延迟；未证 Δ 是平稳证书）")
    parser.add_argument("--curriculum-mbar-delta-eps", type=float, default=None,
                        help="合成门控 Δ 平稳阈值 δ（默认 0.1，设计断言，tiny 冒烟标定）")
    parser.add_argument("--escape-loss-weight", type=float, default=None,
                        help="反塌缩逃逸损失 L_esc 权重 w_esc（默认见 model/config.py=0.5，τ=1.0；math.md §2.2.8.3，Lean 已证 G'(0)≠0）")
    parser.add_argument("--escape-loss-tau", type=float, default=None,
                        help="L_esc 健康阈值 τ（默认 1.0，设计断言；σ_j≥τ 判健康、损失恒 0，绕开 1560× 陷阱）")
    parser.add_argument("--higher-order-weight", type=float, default=None,
                        help="方向 A 边际高阶矩（峰度）反塌缩权重 w_higher（默认见 model/config.py=0.1；math.md §2.2.14.8）")
    parser.add_argument("--higher-order-target-mode", choices=["plug_in", "gaussian_plug_in"],
                        default=None, help="四阶目标：3 或高斯 plug-in 期望校正 3((n-1)/n)^2")
    parser.add_argument("--higher-order-joint-gate", type=lambda s: s.lower() in ("1", "true", "yes"),
                        default=None, help="1=在 n<5 时跳过与二阶单位方差不可联合达标的四阶项")
    parser.add_argument("--score-anchor-start", type=float, default=None,
                        help="score_anchor 激活起点（归一化步数），与课程阶段解耦（默认 0.0=全程开启）")
    parser.add_argument("--image-flow-weight", type=float, default=None,
                        help="C161 图像输出空间 patch flow 权重；默认0，不创建新分支")
    parser.add_argument("--image-flow-sample-steps", type=int, default=None,
                        help="C161 Euler 采样步数，仅生成/评价使用")
    parser.add_argument("--flow-in-pretrain", type=lambda s: s.lower() in ("1", "true", "yes"), default=None,
                        help="主预训是否计 flow 损失（默认 False：Flow 仅在 --flow-stage-steps 冻结 E 阶段）")
    # —— onset 自适应门控 λ(t)（math.md §2.2.14.11，Lean Adapt-M5 已验证契约安全；默认关闭，待 tiny/3B A/B）——
    parser.add_argument("--adapt-gate", type=lambda s: s.lower() in ("1", "true", "yes"), default=None,
                        help="开启 onset 门控：def_m 升高 / Δ_m<0 时放大逃逸/谱势/score_anchor 等损失（默认 False=旧行为，λ≡1）")
    parser.add_argument("--adapt-gate-lambda-min", type=float, default=None, help="门控下界 λ_min（默认 0.5）")
    parser.add_argument("--adapt-gate-lambda-max", type=float, default=None, help="门控上界 λ_max（默认 2.0）")
    parser.add_argument("--adapt-gate-beta", type=float, default=None, help="def_m 系数 β（默认 1.0）")
    parser.add_argument("--adapt-gate-gamma", type=float, default=None, help="Δ_m 系数 γ（默认 1.0）")
    parser.add_argument("--adapt-gate-space", choices=["token", "h", "psi"], default=None,
                        help="def/Δ 取自哪个空间的 M̄（默认 token，估计最干净）")
    # —— URGC 统一重建–生成课程（DEV §2.2.75；默认关闭，逐字等价旧行为）——
    parser.add_argument("--unified-gen-curriculum",
                        type=lambda s: s.lower() in ("1", "true", "yes"), default=None,
                        help="开启统一重建–生成课程权重调度：w_cross 按步数先开，w_gen 需 source gate 或回退上界（默认 False=不改变任何损失权重）")
    parser.add_argument("--gen-ramp-start", type=float, default=None,
                        help="跨模态权重开始上升的归一化步数（默认 0.55，T1 打开）")
    parser.add_argument("--gen-ramp-end", type=float, default=None,
                        help="跨模态权重达 1 的归一化步数（默认 0.85）；<=start 时直接置 1")
    parser.add_argument("--source-gate-max-frac", type=float, default=None,
                        help="源依赖门回退上界（默认 0.9）：t≥此值强制开放生成，只影响 w_gen 调度")
    parser.add_argument("--source-gate-value",
                        type=lambda s: s.lower() in ("1", "true", "yes"), default=None,
                        help="读入 dev/eval_source_gate.py 的 decision.source_gate（只读评测结果，不参与反传；默认 False）")
    # 以下编排默认值均集中在 model/config.py（default=None → parse 后回填；training/train_config.py 为兼容 re-export）
    parser.add_argument("--flow-stage-steps", type=int, default=None)  # >0 时主训练后进入 Flow 阶段（§4.2(e)）
    parser.add_argument("--dataset-size", type=int, default=None)
    parser.add_argument("--eval-samples", type=int, default=None)
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--reseed-after-init", action="store_true",
                        help="实验配对用：模型/优化器/数据管线就绪后、首步前重设 seed，"
                             "使结构不同的对照臂共享同一掩码/随机流；默认关闭，resume 禁用")
    parser.add_argument("--save", type=str, default=None)  # 例如 runs/mjepa.pt；空=不落盘
    parser.add_argument("--save-dtype", choices=["fp32", "bf16"], default=None)  # 落盘精度（DEFAULTS 默认 bf16；可用 fp32 覆盖）
    parser.add_argument("--save-every", type=int, default=None)  # 每 N 步原子落盘（默认 0=仅结束时）
    parser.add_argument("--resume", type=str, default=None)  # 从 checkpoint 续训：恢复 cfg/权重/优化器/步数/rng
    parser.add_argument("--resume-data-skip", type=int, default=0,
                        help="续训时先跳过训练数据流前 N 个样本（数据流偏移对照；默认 0 不跳过；需要 manifest train）")
    parser.add_argument("--init-from", type=str, default=None,
                        help="只加载模型权重作为新运行初始化；不恢复 optimizer/step/memory/RNG")
    parser.add_argument("--init-config-from", choices=["preset", "init"], default="preset",
                        help="preset=新 run 使用 preset/当前默认 cfg；init=继承 --init-from 的模型 cfg，"
                             "仅显式 CLI 覆盖（严格单变量续训对照）；不影响 resume")
    parser.add_argument("--init-reinit-shared-core", action="store_true",
                        help="DEV §2.2.119(10r)：换共享主干结构时丢弃 init-from 的 "
                             "shared_online/shared_target/anchor core 权重并重新初始化，"
                             "其余权重照常加载；init-from 会重新同步 target/anchor")
    parser.add_argument("--ledger", type=str, default=None)  # 数据台账 SQLite 路径（空=关闭）
    # TensorBoard：事件写入 --logdir（空字符串关闭）；默认见 model/config.py；AutoDL 用 /root/tf-logs
    parser.add_argument("--logdir", type=str, default=None)
    # —— 健康断言门控（冒烟真实度优化）：训练结束检查塌缩指标，失败则 exit 1 ——
    parser.add_argument("--assert-health", action="store_true",
                        help="训练结束后断言潜空间/读出/对齐空间健康指标，任一塌缩则 exit 1")
    parser.add_argument("--diag-every", type=int, default=None,
                        help="重诊断/IPR/M̄ 健康统计的采集间隔（步）；首尾步始终采集，损失与 M̄ 训练状态每步更新")
    parser.add_argument("--health-samples", type=int, default=None,
                        help="健康断言平均的 batch 数（默认见 model/config.py；降低小 batch 统计噪声）")
    parser.add_argument("--health-expect-collapse", action="store_true",
                        help="反转健康断言语义（负向测试：确认关闭反塌缩后确实塌缩）")
    # 数据源：synthetic（内置合成图文对，离线） / real（HF datasets 真实图文对）
    parser.add_argument("--data", choices=["synthetic", "synthetic_count", "real"],
                        default=None)
    parser.add_argument("--count-seed-base", type=int, default=None,
                        help="synthetic_count 的图像 seed 基数（默认 700000，与 C529 评估网格不相交）")
    # 文本 tokenizer：llada（现成词表，内置 mask id，见 math.md §2.2.7） / char（字符级，离线冒烟）
    parser.add_argument("--tokenizer", choices=["char", "llada", "siglip_text"], default=None)
    parser.add_argument("--llada-model", type=str, default=None)
    parser.add_argument("--dataset-name", type=str, default=None)
    parser.add_argument("--dataset-config", type=str, default=None)
    parser.add_argument("--split", type=str, default=None)
    parser.add_argument("--tokenizer-name", type=str, default=None)
    parser.add_argument("--image-key", type=str, default=None)
    parser.add_argument("--text-key", type=str, default=None)
    parser.add_argument("--data-dir", type=str, default=None)  # 本地 imagefolder，优先于 dataset-name
    parser.add_argument("--data-config", type=str, default=None)  # 中档 manifest（data_prepare.medium 生成）
    parser.add_argument("--shuffle-buffer", type=int, default=None)  # 流式 buffer shuffle（默认见 model/config.py；0=关）
    parser.add_argument("--prefetch", type=int, default=None,
                        help="真实数据后台预取样本数（有界队列；0=关闭；仅在训练/评估流独立时启用）")
    parser.add_argument("--hf-endpoint", type=str, default=None)
    argv = sys.argv[1:]
    args = parser.parse_args(argv)
    cli_explicit_dests = explicit_cli_dests(argv, parser)

    # 训练编排默认值集中在 model/config.py（单一事实源；training/train_config.py 为兼容 re-export）；argparse 一律 default=None，
    # 此处 None 回填 DEFAULTS，避免 train.py 与入口脚本各自维护默认导致漂移。
    for _f in dataclasses.fields(DEFAULTS):
        if getattr(args, _f.name, None) is None:
            setattr(args, _f.name, _f.default)
    if not math.isfinite(float(args.weight_decay)) or float(args.weight_decay) < 0.0:
        parser.error("--weight-decay 必须是有限非负数")

    # —— 中档 manifest：多数据集加权混合 + 独立 eval 集（data_prepare.medium 生成）——
    data_cfg = None
    if args.data_config:
        with open(args.data_config, encoding="utf-8") as f:
            data_cfg = json.load(f)

    # —— resume：加载 checkpoint（cfg/词表/步数/优化器/rng 都从这里恢复）——
    resume_blob = None
    init_blob = None
    start_step = 0
    if args.init_from:
        init_blob = torch.load(args.init_from, map_location="cpu", weights_only=False)
    if args.resume:
        resume_blob = torch.load(args.resume, map_location="cpu", weights_only=False)
        start_step = int(resume_blob.get("step", 0))

    # —— 分布式初始化（torchrun）：rank/world_size/device；未用 torchrun 时退回单进程 ——
    rank, world_size, device = setup_distributed()

    torch.manual_seed(args.seed + rank)
    np.random.seed(args.seed + rank)
    random.seed(args.seed + rank)
    if resume_blob is not None and resume_blob.get("rng_state"):
        _restore_rng(resume_blob["rng_state"])

    image_size = args.image_size or (data_cfg or {}).get("image_size")
    rgb_stats = None
    if args.rgb_stats_file:
        with open(args.rgb_stats_file, encoding="utf-8") as f:
            rgb_stats = json.load(f)
        if not isinstance(rgb_stats, dict):
            raise ValueError("--rgb-stats-file 必须包含 JSON object")
    args._rgb_stats = rgb_stats
    _scon_ids: tuple[int, ...] = ()
    _scon_prior: tuple[float, ...] = ()
    _scon_bias: tuple[float, ...] = ()
    _scon_path = getattr(args, "shared_concept_lexicon", None)
    _scon_groups: dict[str, list[int]] = {}
    if _scon_path:
        _scon_data = json.loads(Path(_scon_path).read_text(encoding="utf-8"))
        if isinstance(_scon_data, dict):
            _g = _scon_data.get("groups")
            if isinstance(_g, dict):
                _scon_groups = {str(k): [int(v) for v in vs]
                                for k, vs in _g.items() if isinstance(vs, (list, tuple))}
            _scon_data = _scon_data.get("ids", [])
        _scon_ids = tuple(int(x) for x in _scon_data)
    # WPA 留出词（DEV §2.2.119.4(9b)）：按 lexicon 的语义类别取下标；只影响
    # softmax 键与正例，不改变原型更新，因此留出词仍可被事后评估。
    _wp_holdout: tuple[int, ...] = ()
    _ho_spec = getattr(args, "word_proto_holdout_groups", None)
    if _ho_spec:
        if not _scon_groups:
            raise ValueError(
                "--word-proto-holdout-groups 需要 lexicon JSON 含 groups 字段")
        _names = [s.strip() for s in str(_ho_spec).split(",") if s.strip()]
        _missing = [n for n in _names if n not in _scon_groups]
        if _missing:
            raise ValueError(f"--word-proto-holdout-groups 未知类别: {_missing}")
        _idx = sorted({i for n in _names for i in _scon_groups[n]})
        if _scon_ids and _idx and max(_idx) >= len(_scon_ids):
            raise ValueError(
                "word-proto-holdout-groups 的下标超出 lexicon ids 长度")
        _wp_holdout = tuple(_idx)
    _scon_prior_path = getattr(args, "shared_concept_class_prior", None)
    if _scon_prior_path:
        _prior_blob = json.loads(Path(_scon_prior_path).read_text(encoding="utf-8"))
        if isinstance(_prior_blob, dict):
            _prior_ids = _prior_blob.get("ids")
            if _prior_ids is not None and tuple(int(x) for x in _prior_ids) != _scon_ids:
                raise ValueError(
                    "--shared-concept-class-prior ids 与 --shared-concept-lexicon 不一致")
            _prior_blob = _prior_blob.get("prior", [])
        _scon_prior = tuple(float(x) for x in _prior_blob)
        if abs(sum(_scon_prior) - 1.0) > 1e-3:
            raise ValueError("--shared-concept-class-prior 必须先归一化到和=1")
    _scon_bias_path = getattr(args, "shared_concept_logit_bias", None)
    if _scon_bias_path:
        _bias_blob = json.loads(Path(_scon_bias_path).read_text(encoding="utf-8"))
        if isinstance(_bias_blob, dict):
            _bias_ids = _bias_blob.get("ids")
            if _bias_ids is not None and tuple(int(x) for x in _bias_ids) != _scon_ids:
                raise ValueError(
                    "--shared-concept-logit-bias ids 与 --shared-concept-lexicon 不一致")
            _bias_blob = _bias_blob.get("bias", [])
        _scon_bias = tuple(float(x) for x in _bias_blob)
        if not _scon_bias:
            raise ValueError("--shared-concept-logit-bias 为空")
    if ((float(getattr(args, "shared_concept_weight", 0.0) or 0.0) > 0.0
         or float(getattr(args, "shared_concept_token_weight", 0.0) or 0.0) > 0.0)
            and len(_scon_ids) < 2):
        raise ValueError(
            "--shared-concept-weight/--shared-concept-token-weight>0 "
            "需要 --shared-concept-lexicon 提供 >=2 个 ids")
    # 新旧 CLI 字段归一：--encoder/--trunk-backbone/--decoder 优先；旧 --backbone
    # 作为三处总开关，旧 --core-backbone 只覆盖 trunk。
    _legacy_bb = args.backbone
    _encoder_arg = args.encoder if args.encoder is not None else _legacy_bb
    _decoder_arg = args.decoder if args.decoder is not None else _legacy_bb
    _trunk_arg = args.trunk_backbone
    if _trunk_arg is None:
        if args.core_backbone is not None:
            _trunk_arg = args.core_backbone
        elif _legacy_bb is not None:
            _trunk_arg = _legacy_bb
    cfg = build_config(
        args.preset,
        image_size=image_size,
        text_mask_ratio=args.text_mask_ratio,
        semantic_anchor_block=(None if args.semantic_anchor_block is None
                               else bool(args.semantic_anchor_block)),
        semantic_anchor_block_dim=args.semantic_anchor_block_dim,
        semantic_anchor_teacher_dim=args.semantic_anchor_teacher_dim,
        semantic_anchor_block_seed=args.semantic_anchor_block_seed,
        patch_size=args.patch_size,
        dim=args.dim,
        hidden_dim=args.hidden_dim,
        depth=args.depth,
        frontend_depth=args.frontend_depth,
        core_depth=args.core_depth,
        core_attn_layers=args.core_attn_layers,
        relation_norm_position=args.relation_norm_position or "pre",
        modality_update_mode=args.modality_update_mode or "all",
        modality_update_pattern=args.modality_update_pattern or "text,image,joint,joint",
        modality_update_schedule=args.modality_update_schedule or "text:100,image:100,joint:300",
        text_max_len=args.text_max_len,
        heads=args.heads,
        encoder=_encoder_arg,
        decoder=_decoder_arg,
        decoder_source_skip=args.decoder_source_skip,
        decoder_source_cross_attn=args.decoder_source_cross_attn,
        decoder_query_center_tokens=args.decoder_query_center_tokens,
        decoder_cross_attn_lr_scale=args.decoder_cross_attn_lr_scale,
        decoder_cross_attn_gate_learnable=args.decoder_cross_attn_gate_learnable,
        decoder_cross_attn_gate_value=args.decoder_cross_attn_gate_value,
        decoder_cross_attn_bounded_linear=args.decoder_cross_attn_bounded_linear,
        decoder_cross_attn_bound_out_norm=args.decoder_cross_attn_bound_out_norm,
        decoder_cross_attn_bound_out_unit=args.decoder_cross_attn_bound_out_unit,
        decoder_source_content_line=args.decoder_source_content_line,
        decoder_source_content_alpha=args.decoder_source_content_alpha,
        decoder_cross_attn_msg_ratio_cap=args.decoder_cross_attn_msg_ratio_cap,
        decoder_cross_attn_msg_cap_mode=args.decoder_cross_attn_msg_cap_mode,
        decoder_cross_attn_qk_norm=args.decoder_cross_attn_qk_norm,
        attn_layers=args.attn_layers,
        text_frontend=args.text_frontend,
        siglip2_text_model=args.siglip2_text_model,
        freeze_text_tower=args.freeze_text_tower,
        image_frontend=args.image_frontend,
        siglip2_model=args.siglip2_model,
        freeze_vision=args.freeze_vision,
        freeze_frontend_txt=args.freeze_frontend_txt,
        freeze_frontend_img=args.freeze_frontend_img,
        train_native_connector_txt=args.train_native_connector_txt,
        train_native_connector_img=args.train_native_connector_img,
        text_connector_adapter_rank=(args.text_connector_adapter_rank or 0),
        text_connector_adapter_scale=(
            args.text_connector_adapter_scale
            if args.text_connector_adapter_scale is not None else 1.0),
        frontend_z_bypass_source=(
            args.frontend_z_bypass_source
            if args.frontend_z_bypass_source is not None else "frontend"),
        native_text_no_mask=args.native_text_no_mask,
        native_text_no_mask_target=args.native_text_no_mask_target,
        pooled_frame_weight=args.pooled_frame_weight,
        pooled_stream_frame=bool(args.pooled_stream_frame
                                 if args.pooled_stream_frame is not None else 0.0),
        pooled_stream_frame_lam=args.pooled_stream_frame_lam,
        pooled_stream_frame_decay=args.pooled_stream_frame_decay,
        pooled_stream_frame_refresh=args.pooled_stream_frame_refresh,
        pooled_stream_frame_min_rows=args.pooled_stream_frame_min_rows,
        teacher_anchor_frame=bool(args.teacher_anchor_frame
                                  if args.teacher_anchor_frame is not None else 0.0),
        teacher_anchor_lam=args.teacher_anchor_lam,
        teacher_anchor_decay=args.teacher_anchor_decay,
        teacher_anchor_refresh=args.teacher_anchor_refresh,
        teacher_anchor_min_rows=args.teacher_anchor_min_rows,
        teacher_anchor_dim=args.teacher_anchor_dim,
        text_head_input_norm=args.text_head_input_norm,
        text_head_norm_momentum=args.text_head_norm_momentum,
        text_head_residual_scale=args.text_head_residual_scale,
        text_head_lowrank_rank=args.text_head_lowrank_rank,
        text_head_dense_residual=args.text_head_dense_residual,
        text_head_jl_seed=args.text_head_jl_seed,
        frontend_z_bypass=args.frontend_z_bypass,
        frontend_z_bypass_init=(
            args.frontend_z_bypass_init
            if args.frontend_z_bypass_init is not None else ""),
        pooled_protect_rank=args.pooled_protect_rank,
        pooled_protect_basis=args.pooled_protect_basis,
        pooled_protect_mode=args.pooled_protect_mode,
        freeze_protected_head=args.freeze_protected_head,
        subspace_protected_head=args.subspace_protected_head,
        adaptive_frame=args.adaptive_frame or "off",
        adaptive_frame_k=args.adaptive_frame_k or 0,
        adaptive_frame_center=bool(args.adaptive_frame_center
                                   if args.adaptive_frame_center is not None else True),
        adaptive_frame_momentum=(args.adaptive_frame_momentum
                                 if args.adaptive_frame_momentum is not None else 0.02),
        adaptive_frame_lam=(args.adaptive_frame_lam
                            if args.adaptive_frame_lam is not None else 1e-2),
        adaptive_frame_decay=(args.adaptive_frame_decay
                              if args.adaptive_frame_decay is not None else 1.0),
        adaptive_frame_refresh=(args.adaptive_frame_refresh
                                if args.adaptive_frame_refresh is not None else 25),
        adaptive_frame_min_rows=(args.adaptive_frame_min_rows
                                 if args.adaptive_frame_min_rows is not None else 64),
        adaptive_frame_tau=(args.adaptive_frame_tau
                            if args.adaptive_frame_tau is not None else 0.07),
        adaptive_frame_var_weight=(args.adaptive_frame_var_weight
                                   if args.adaptive_frame_var_weight is not None else 0.01),
        adaptive_frame_queue_size=(args.adaptive_frame_queue_size
                                   if args.adaptive_frame_queue_size is not None else 256),
        adaptive_frame_dual_eps=(args.adaptive_frame_dual_eps
                                 if args.adaptive_frame_dual_eps is not None else 0.01),
        adaptive_frame_dual_eta=(args.adaptive_frame_dual_eta
                                 if args.adaptive_frame_dual_eta is not None else 0.01),
        adaptive_frame_dual_lambda0=(args.adaptive_frame_dual_lambda0
                                     if args.adaptive_frame_dual_lambda0 is not None else 1.0),
        adaptive_frame_dual_lambda_max=(args.adaptive_frame_dual_lambda_max
                                        if args.adaptive_frame_dual_lambda_max is not None else 100.0),
        adaptive_frame_sync_readout=bool(args.adaptive_frame_sync_readout
                                         if args.adaptive_frame_sync_readout is not None else False),
        freeze_text_head=args.freeze_text_head,
        text_head_polar_retract=args.text_head_polar_retract,
        anchor_frozen=args.anchor_frozen,
        block_mask=args.block_mask,
        block_mask_num=args.block_mask_num,
        spectral_reg=args.spectral_reg,
        joint_window_spectral_correction=args.joint_window_spectral_correction,
        spectral_eps=getattr(args, "spectral_eps", None),
        token_spectral_weight=args.token_spectral_weight,
        token_spectral_pac_ungated=args.token_spectral_pac_ungated,
        token_trace_weight=args.token_trace_weight,
        token_trace_norm_weight=args.token_trace_norm_weight,
        token_mpr_weight=args.token_mpr_weight,
        token_mpr_r_cap=args.token_mpr_r_cap,
        token_mpr_eps=args.token_mpr_eps,
        token_corr_weight=args.token_corr_weight,
        token_corr_var_eps=args.token_corr_var_eps,
        text_embedding_init=args.text_embedding_init,
        text_embedding_init_path=args.text_embedding_init_path,
        text_embedding_projection=args.text_embedding_projection,
        token_within_weight=args.token_within_weight,
        pooled_mean_pr_weight=args.pooled_mean_pr_weight,
        pooled_mean_pr_eps=args.pooled_mean_pr_eps,
        pooled_mean_pr_memory_capacity=args.pooled_mean_pr_memory_capacity,
        pooled_mean_pr_memory_max_age=args.pooled_mean_pr_memory_max_age,
        pooled_mean_pr_target_r=args.pooled_mean_pr_target_r,
        pooled_mean_pr_ema_beta=args.pooled_mean_pr_ema_beta,
        pooled_mean_pr_side=args.pooled_mean_pr_side,
        encoder_co_train_guard=args.encoder_co_train_guard,
        co_train_window_pr_weight=args.co_train_window_pr_weight,
        co_train_window_pr_r=args.co_train_window_pr_r,
        co_train_window_pr_samples=args.co_train_window_pr_samples,
        co_train_mean_pr_weight=args.co_train_mean_pr_weight,
        co_train_mean_pr_r=args.co_train_mean_pr_r,
        co_train_mean_pr_samples=args.co_train_mean_pr_samples,
        co_train_pr_backend=args.co_train_pr_backend,
        co_train_pr_ema_beta=args.co_train_pr_ema_beta,
        token_pos_spectral_weight=args.token_pos_spectral_weight,
        token_within_pr_weight=args.token_within_pr_weight,
        token_pos_pr_weight=args.token_pos_pr_weight,
        token_group_pr_r_goal=args.token_group_pr_r_goal,
        token_group_pr_eps=args.token_group_pr_eps,
        token_within_energy_weight=args.token_within_energy_weight,
        token_pos_energy_weight=args.token_pos_energy_weight,
        token_group_energy_tau=args.token_group_energy_tau,
        token_group_energy_std_eps=args.token_group_energy_std_eps,
        token_group_energy_gate=args.token_group_energy_gate,
        token_group_energy_q0=args.token_group_energy_q0,
        token_group_energy_q1=args.token_group_energy_q1,
        paired_hsic_weight=args.paired_hsic_weight,
        paired_hsic_sigma=args.paired_hsic_sigma,
        paired_hsic_min_pairs=args.paired_hsic_min_pairs,
        paired_contrast_weight=args.paired_contrast_weight,
        paired_contrast_temperature=args.paired_contrast_temperature,
        paired_contrast_warmup_steps=args.paired_contrast_warmup_steps,
        paired_contrast_source=args.paired_contrast_source,
        caption_bow_weight=args.caption_bow_weight,
        shared_concept_weight=args.shared_concept_weight,
        shared_concept_lexicon_ids=_scon_ids,
        shared_concept_anchor_ckpt=args.shared_concept_anchor_ckpt,
        shared_concept_tau=args.shared_concept_tau,
        shared_concept_image_weight=args.shared_concept_image_weight,
        shared_concept_text_weight=args.shared_concept_text_weight,
        shared_concept_text_grad=bool(args.shared_concept_text_grad),
        shared_concept_min_rows=args.shared_concept_min_rows,
        shared_concept_class_prior=_scon_prior,
        shared_concept_class_balance=args.shared_concept_class_balance,
        shared_concept_class_balance_cap=args.shared_concept_class_balance_cap,
        shared_concept_logit_bias=_scon_bias,
        shared_concept_logit_bias_ema=(
            float(args.shared_concept_logit_bias_ema)
            if getattr(args, "shared_concept_logit_bias_ema", None) is not None else 0.0),
        shared_concept_multi_positive=args.shared_concept_multi_positive,
        shared_concept_token_weight=args.shared_concept_token_weight,
        shared_concept_token_coverage_weight=(
            args.shared_concept_token_coverage_weight),
        shared_concept_token_coverage_gamma=(
            args.shared_concept_token_coverage_gamma),
        shared_concept_token_center=(
            None if args.shared_concept_token_center is None
            else bool(args.shared_concept_token_center)),
        shared_concept_token_class_ce=(
            None if args.shared_concept_token_class_ce is None
            else bool(args.shared_concept_token_class_ce)),
        residual_queue_weight=args.residual_queue_weight,
        residual_queue_capacity=args.residual_queue_capacity,
        residual_queue_beta=args.residual_queue_beta,
        residual_queue_tau=args.residual_queue_tau,
        residual_queue_uniformity_weight=args.residual_queue_uniformity_weight,
        residual_vicreg_weight=args.residual_vicreg_weight,
        cross_spectrum_weight=args.cross_spectrum_weight,
        cross_spectrum_beta=args.cross_spectrum_beta,
        cross_spectrum_eps_rel=args.cross_spectrum_eps_rel,
        cross_spectrum_min_rows=args.cross_spectrum_min_rows,
        cross_modal_bridge_enabled=(
            None if args.cross_modal_bridge_enabled is None
            else bool(args.cross_modal_bridge_enabled)),
        cross_modal_bridge_beta=args.cross_modal_bridge_beta,
        cross_modal_bridge_min_rows=args.cross_modal_bridge_min_rows,
        cross_modal_bridge_solve_every=args.cross_modal_bridge_solve_every,
        cross_modal_bridge_readout=(
            None if args.cross_modal_bridge_readout is None
            else bool(args.cross_modal_bridge_readout)),
        cross_modal_bridge_fifo_capacity=args.cross_modal_bridge_fifo_capacity,
        cross_modal_bridge_cca_k=args.cross_modal_bridge_cca_k,
        cross_modal_bridge_cca_ridge=args.cross_modal_bridge_cca_ridge,
        itm_weight=args.itm_weight,
        itm_pool_rows=args.itm_pool_rows,
        itm_max_age_microbatches=args.itm_max_age_microbatches,
        itm_temperature=args.itm_temperature,
        itm_detach_features=(
            None if args.itm_detach_features is None
            else bool(args.itm_detach_features)),
        shared_concept_center=(
            None if args.shared_concept_center is None
            else bool(args.shared_concept_center)),
        residual_vicreg_capacity=args.residual_vicreg_capacity,
        residual_vicreg_beta=args.residual_vicreg_beta,
        residual_vicreg_align_weight=args.residual_vicreg_align_weight,
        residual_vicreg_var_weight=args.residual_vicreg_var_weight,
        residual_vicreg_var_target=args.residual_vicreg_var_target,
        residual_vicreg_cov_weight=args.residual_vicreg_cov_weight,
        residual_vicreg_eps=args.residual_vicreg_eps,
        cross_txt_query_residual_scale=args.cross_txt_query_residual_scale,
        source_swap_margin_weight=args.source_swap_margin_weight,
        source_swap_margin_m=args.source_swap_margin_m,
        source_swap_margin_capacity=args.source_swap_margin_capacity,
        icb_weight=args.icb_weight,
        icb_tau=args.icb_tau,
        icb_bank_capacity=args.icb_bank_capacity,
        icb_seed=args.icb_seed,
        z_output_center=(None if args.z_output_center is None
                         else bool(int(args.z_output_center))),
        z_output_center_window=args.z_output_center_window,
        z_mean_feature_norm=(None if args.z_mean_feature_norm is None
                             else bool(int(args.z_mean_feature_norm))),
        z_mean_feature_norm_eps=args.z_mean_feature_norm_eps,
        z_mean_energy_barrier_weight=args.z_mean_energy_barrier_weight,
        z_mean_energy_barrier_max_ratio=args.z_mean_energy_barrier_max_ratio,
        icb_objective=args.icb_objective,
        icb_hinge_margin=args.icb_hinge_margin,
        teacher_cross_gram_weight=args.teacher_cross_gram_weight,
        teacher_cross_gram_min_pairs=args.teacher_cross_gram_min_pairs,
        teacher_cross_gram_eps=args.teacher_cross_gram_eps,
        class_gram_weight=args.class_gram_weight,
        class_gram_eta=args.class_gram_eta,
        class_gram_min_count=args.class_gram_min_count,
        class_gram_shrink=args.class_gram_shrink,
        class_gram_eps=args.class_gram_eps,
        class_gram_spectral_balance=args.class_gram_spectral_balance,
        instance_retention_weight=args.instance_retention_weight,
        instance_retention_tau=args.instance_retention_tau,
        instance_retention_capacity=args.instance_retention_capacity,
        instance_retention_seed=args.instance_retention_seed,
        instance_retention_ckpt=(args.instance_retention_ckpt or None),
        cross_pool_distill_weight=args.cross_pool_distill_weight,
        cross_pool_distill_eps=args.cross_pool_distill_eps,
        cross_pool_distill_shared=(None if args.cross_pool_distill_shared is None
                                   else bool(args.cross_pool_distill_shared)),
        cross_pool_distill_lr_mult=args.cross_pool_distill_lr_mult,
        semantic_cone_weight=args.semantic_cone_weight,
        semantic_cone_tau=args.semantic_cone_tau,
        semantic_cone_text_weight=args.semantic_cone_text_weight,
        semantic_cone_eps=args.semantic_cone_eps,
        semantic_cone_mean_alpha=args.semantic_cone_mean_alpha,
        semantic_cone_anchor_project=args.semantic_cone_anchor_project,
        image_gauge_fix=args.image_gauge_fix,
        image_gauge_fix_init_frame=args.image_gauge_fix_init_frame,
        image_gauge_fix_ramp_steps=args.image_gauge_fix_ramp_steps,
        image_gauge_fix_track_every=args.image_gauge_fix_track_every,
        image_gauge_fix_track_rows=args.image_gauge_fix_track_rows,
        word_proto_weight_img=args.word_proto_weight_img,
        word_proto_weight_text=args.word_proto_weight_text,
        word_proto_tau=args.word_proto_tau,
        word_proto_momentum=args.word_proto_momentum,
        word_proto_min_count=args.word_proto_min_count,
        word_proto_holdout=_wp_holdout,
        teacher_memory_distill_weight=args.teacher_memory_distill_weight,
        teacher_memory_capacity=args.teacher_memory_capacity,
        teacher_memory_min_size=args.teacher_memory_min_size,
        teacher_memory_min_energy=args.teacher_memory_min_energy,
        teacher_memory_eps=args.teacher_memory_eps,
        sample_contrast_weight=args.sample_contrast_weight,
        sample_contrast_loss=args.sample_contrast_loss,
        sample_contrast_proj_dim=args.sample_contrast_proj_dim,
        sample_contrast_shared=(None if args.sample_contrast_shared is None
                                else bool(args.sample_contrast_shared)),
        sample_contrast_head_kind=args.sample_contrast_head_kind,
        sample_contrast_freeze_head=(None if args.sample_contrast_freeze_head is None
                                     else bool(args.sample_contrast_freeze_head)),
        sample_contrast_head_condition=args.sample_contrast_head_condition,
        sample_contrast_head_seed=args.sample_contrast_head_seed,
        sample_pool_kind=args.sample_pool_kind,
        sample_pool_lr_scale=args.sample_pool_lr_scale,
        sample_pool_num_queries=args.sample_pool_num_queries,
        sample_pool_heads=args.sample_pool_heads,
        sample_pool_cond_rank=args.sample_pool_cond_rank,
        sample_pool_slot_weight=args.sample_pool_slot_weight,
        sample_pool_slot_queue=args.sample_pool_slot_queue,
        sample_pool_slot_min_queue=args.sample_pool_slot_min_queue,
        sample_pool_slot_temperature=args.sample_pool_slot_temperature,
        sample_pool_slot_center=args.sample_pool_slot_center,
        sample_pool_slot_var_weight=args.sample_pool_slot_var_weight,
        sample_contrast_use_teacher_global=(
            None if args.sample_contrast_use_teacher_global is None
            else bool(args.sample_contrast_use_teacher_global)),
        sample_contrast_key_source=args.sample_contrast_key_source,
        sample_contrast_queue_size=args.sample_contrast_queue_size,
        sample_contrast_min_queue=args.sample_contrast_min_queue,
        sample_contrast_temperature=args.sample_contrast_temperature,
        sample_contrast_bias=args.sample_contrast_bias,
        sample_anticollapse_weight=args.sample_anticollapse_weight,
        sample_contrast_center=(None if args.sample_contrast_center is None
                                else bool(args.sample_contrast_center)),
        sample_contrast_anti_weight=args.sample_contrast_anti_weight,
        sample_contrast_anti_gamma=args.sample_contrast_anti_gamma,
        sample_contrast_anti_cov_weight=args.sample_contrast_anti_cov_weight,
        sample_contrast_anti_min_count=args.sample_contrast_anti_min_count,
        sample_contrast_anti_eps=args.sample_contrast_anti_eps,
        sample_window_weight=args.sample_window_weight,
        sample_anticollapse_var_gamma=args.sample_anticollapse_var_gamma,
        sample_anticollapse_cov_weight=args.sample_anticollapse_cov_weight,
        sample_anticollapse_min_count=args.sample_anticollapse_min_count,
        sample_window_min_count=args.sample_window_min_count,
        sample_anticollapse_eps=args.sample_anticollapse_eps,
        teacher_key_contrast_weight=args.teacher_key_contrast_weight,
        teacher_key_contrast_loss=args.teacher_key_contrast_loss,
        teacher_key_contrast_shared=(None if args.teacher_key_contrast_shared is None
                                     else bool(args.teacher_key_contrast_shared)),
        teacher_key_contrast_kind=args.teacher_key_contrast_kind,
        teacher_key_contrast_queue=args.teacher_key_contrast_queue,
        teacher_key_contrast_min_queue=args.teacher_key_contrast_min_queue,
        teacher_key_contrast_temperature=args.teacher_key_contrast_temperature,
        teacher_key_contrast_bias=args.teacher_key_contrast_bias,
        teacher_key_contrast_center=(None if args.teacher_key_contrast_center is None
                                     else bool(args.teacher_key_contrast_center)),
        teacher_key_contrast_energy_weight=args.teacher_key_contrast_energy_weight,
        teacher_key_contrast_energy_gamma=args.teacher_key_contrast_energy_gamma,
        teacher_key_contrast_direction=args.teacher_key_contrast_direction,
        teacher_key_contrast_hard_neg_k=args.teacher_key_contrast_hard_neg_k,
        teacher_key_contrast_hard_neg_tau=args.teacher_key_contrast_hard_neg_tau,
        teacher_key_contrast_pair_dual_weight=args.teacher_key_contrast_pair_dual_weight,
        teacher_key_text_nomask=(None if args.teacher_key_text_nomask is None
                                 else bool(args.teacher_key_text_nomask)),
        teacher_key_query_frozen=(args.teacher_key_query_ckpt is not None),
        teacher_key_query_source=args.teacher_key_query_source,
        frozen_bank_weight=args.frozen_bank_weight,
        frozen_bank_loss=args.frozen_bank_loss,
        frozen_bank_bias=args.frozen_bank_bias,
        frozen_bank_queue=args.frozen_bank_queue,
        frozen_bank_min_queue=args.frozen_bank_min_queue,
        frozen_bank_temperature=args.frozen_bank_temperature,
        frozen_bank_center=(None if args.frozen_bank_center is None
                            else bool(args.frozen_bank_center)),
        frozen_bank_head_kind=args.frozen_bank_head_kind,
        frozen_bank_shared=(None if args.frozen_bank_shared is None
                            else bool(args.frozen_bank_shared)),
        conditional_memory_enable=(
            None if args.conditional_memory_enable is None
            else bool(args.conditional_memory_enable)),
        conditional_memory_fresh_size=args.conditional_memory_fresh_size,
        conditional_memory_hard_size=args.conditional_memory_hard_size,
        conditional_memory_stats_size=args.conditional_memory_stats_size,
        conditional_memory_hard_tau=args.conditional_memory_hard_tau,
        conditional_memory_hard_max_age=args.conditional_memory_hard_max_age,
        conditional_memory_hard_max_per_cluster=(
            args.conditional_memory_hard_max_per_cluster),
        conditional_memory_min_count=args.conditional_memory_min_count,
        conditional_memory_cf_size=args.conditional_memory_cf_size,
        conditional_memory_cf_tau=args.conditional_memory_cf_tau,
        conditional_memory_cf_max_age=args.conditional_memory_cf_max_age,
        conditional_memory_cf_max_per_cluster=args.conditional_memory_cf_max_per_cluster,
        conditional_memory_cf_min_count=args.conditional_memory_cf_min_count,
        source_margin_weight=args.source_margin_weight,
        source_margin_margin=args.source_margin_margin,
        source_margin_mode=args.source_margin_mode,
        source_margin_teacher_gate=(
            None if args.source_margin_teacher_gate is None
            else bool(args.source_margin_teacher_gate)),
        teacher_audit_enable=(
            None if args.teacher_audit_enable is None
            else bool(args.teacher_audit_enable)),
        teacher_audit_anchor_size=args.teacher_audit_anchor_size,
        teacher_audit_audit_size=args.teacher_audit_audit_size,
        teacher_audit_tau_agree=args.teacher_audit_tau_agree,
        teacher_audit_tau_disagree=args.teacher_audit_tau_disagree,
        teacher_audit_fn_tau=args.teacher_audit_fn_tau,
        teacher_audit_max_age=args.teacher_audit_max_age,
        teacher_audit_max_per_cluster=args.teacher_audit_max_per_cluster,
        hard_pair_token_enable=(
            None if args.hard_pair_token_enable is None
            else bool(args.hard_pair_token_enable)),
        hard_pair_token_weight=args.hard_pair_token_weight,
        hard_pair_token_margin=args.hard_pair_token_margin,
        hard_pair_token_capacity=args.hard_pair_token_capacity,
        hard_pair_token_min_count=args.hard_pair_token_min_count,
        hard_pair_token_teacher_gate=(
            None if args.hard_pair_token_teacher_gate is None
            else bool(args.hard_pair_token_teacher_gate)),
        hard_pair_text_token_enable=(
            None if args.hard_pair_text_token_enable is None
            else bool(args.hard_pair_text_token_enable)),
        hard_pair_text_token_weight=args.hard_pair_text_token_weight,
        hard_pair_text_token_margin=args.hard_pair_text_token_margin,
        hard_pair_text_token_capacity=args.hard_pair_text_token_capacity,
        hard_pair_text_token_min_count=args.hard_pair_text_token_min_count,
        hard_pair_text_token_teacher_gate=(
            None if args.hard_pair_text_token_teacher_gate is None
            else bool(args.hard_pair_text_token_teacher_gate)),
        spectral_smallbatch_mode=args.spectral_smallbatch_mode,
        gram_anchor_weight=args.gram_anchor_weight,
        token_anchor_weight=args.token_anchor_weight,
        token_spectral_floor_rel=args.token_spectral_floor_rel,
        pooled_spectral_band_target=args.pooled_spectral_band_target,
        pooled_spectral_band_ridge_rel=args.pooled_spectral_band_ridge_rel,
        pooled_spectral_band_beta=args.pooled_spectral_band_beta,
        pooled_spectral_band_min_rows=args.pooled_spectral_band_min_rows,
        pooled_spectral_band_solve_every=args.pooled_spectral_band_solve_every,
        token_center_anchor_weight=args.token_center_anchor_weight,
        token_center_anchor_min_energy=args.token_center_anchor_min_energy,
        token_var_weight=args.token_var_weight,
        token_var_gamma_img=args.token_var_gamma_img,
        token_var_gamma_txt=args.token_var_gamma_txt,
        token_var_eps=args.token_var_eps,
        token_rank_sensitive_weight=args.token_rank_sensitive_weight,
        token_rank_sensitive_eps=args.token_rank_sensitive_eps,
        token_center_pr_weight=args.token_center_pr_weight,
        token_center_pr_r_cap=args.token_center_pr_r_cap,
        token_center_pr_energy_low=args.token_center_pr_energy_low,
        token_center_pr_energy_high=args.token_center_pr_energy_high,
        token_center_pr_eps=args.token_center_pr_eps,
        token_c9_weight=args.token_c9_weight,
        token_c9_r_cap=args.token_c9_r_cap,
        token_c9_eta=args.token_c9_eta,
        token_c9_r99_fraction=args.token_c9_r99_fraction,
        token_c9_min_anchor_energy=args.token_c9_min_anchor_energy,
        token_c9_energy_low=args.token_c9_energy_low,
        token_c9_energy_high=args.token_c9_energy_high,
        token_c9_eps=args.token_c9_eps,
        token_c10_weight=args.token_c10_weight,
        token_c10_alpha=args.token_c10_alpha,
        token_c10_r_cap=args.token_c10_r_cap,
        token_c10_eps=args.token_c10_eps,
        token_mid_cos_weight=args.token_mid_cos_weight,
        token_mid_cos_block=args.token_mid_cos_block,
        token_direct_ctx_weight=args.token_direct_ctx_weight,
        token_ctx_recon_weight=args.token_ctx_recon_weight,
        cg_mce_enabled=args.cg_mce_enabled,
        cg_mce_weight=args.cg_mce_weight,
        cg_mce_target_ratio=args.cg_mce_target_ratio,
        cg_mce_tau_teacher=args.cg_mce_tau_teacher,
        cg_mce_tau_student=args.cg_mce_tau_student,
        cg_mce_hard_anchor=args.cg_mce_hard_anchor,
        cg_mce_chunk_rows=args.cg_mce_chunk_rows,
        token_center_cos_weight=args.token_center_cos_weight,
        token_center_cos_img_weight=args.token_center_cos_img_weight,
        token_frontend_center_cos_weight=args.token_frontend_center_cos_weight,
        token_frontend_center_cos_img_weight=args.token_frontend_center_cos_img_weight,
        token_frontend_center_anchor_weight=args.token_frontend_center_anchor_weight,
        token_frontend_center_anchor_img_weight=args.token_frontend_center_anchor_img_weight,
        token_c17_weight=args.token_c17_weight,
        token_c17_img_weight=args.token_c17_img_weight,
        token_c17_rho=args.token_c17_rho,
        token_c17_r_cap=args.token_c17_r_cap,
        token_c17_eps=args.token_c17_eps,
        ssm_token_center=args.ssm_token_center,
        ssm_scan_residual_scale=args.ssm_scan_residual_scale,
        ssm_readout=args.ssm_readout,
        ssm_readout_init_std=args.ssm_readout_init_std,
        ssm_readout_lr_scale=args.ssm_readout_lr_scale,
        gram_max_tokens=args.gram_max_tokens,
        cross_mask=args.cross_mask,
        cross_mask_weight=args.cross_mask_weight,
        cross_pred_query_mode=args.cross_pred_query_mode,
        cross_pred_loss=args.cross_pred_loss,
        cross_pred_normalization=args.cross_pred_normalization,
        cross_pred_source_norm=args.cross_pred_source_norm,
        cross_pred_target_norm=args.cross_pred_target_norm,
        cross_pred_row_weight=args.cross_pred_row_weight,
        cross_pred_missing=args.cross_pred_missing,
        cross_pred_pair_scale=args.cross_pred_pair_scale,
        cross_pred_target_weights=args.cross_pred_target_weights,
        region_jepa_weight=args.region_jepa_weight,
        region_jepa_max_groups=args.region_jepa_max_groups,
        region_phrase_margin_weight=args.region_phrase_margin_weight,
        region_phrase_margin=args.region_phrase_margin,
        region_phrase_margin_max_groups=args.region_phrase_margin_max_groups,
        asv_verifier_weight=args.asv_verifier_weight,
        asv_verifier_margin=args.asv_verifier_margin,
        asv_verifier_eps=args.asv_verifier_eps,
        stat_pred_weight=args.stat_pred_weight,
        stat_pred_img_weight=args.stat_pred_img_weight,
        stat_pred_rank=args.stat_pred_rank,
        stat_pred_hidden_ratio=args.stat_pred_hidden_ratio,
        stat_pred_seed=args.stat_pred_seed,
        stat_pred_hidden_dim=args.stat_pred_hidden_dim,
        cross_text_all_mask_query=args.cross_text_all_mask_query,
        cross_text_source_access=args.cross_text_source_access,
        cross_text_source_view=args.cross_text_source_view,
        source_word_readout_weight=args.source_word_readout_weight,
        source_word_readout_tau=args.source_word_readout_tau,
        source_word_readout_chunk=args.source_word_readout_chunk,
        source_word_readout_recompute=args.source_word_readout_recompute,
        source_word_readout_detach_source=args.source_word_readout_detach_source,
        source_word_readout_init=args.source_word_readout_init,
        source_word_readout_freeze=args.source_word_readout_freeze,
        word_readout_bank=args.word_readout_bank,
        word_readout_bank_capacity=args.word_readout_bank_capacity,
        word_readout_bank_refit_every=args.word_readout_bank_refit_every,
        good_view_enabled=args.good_view_enabled,
        good_view_data=args.good_view_data,
        good_view_target=args.good_view_target,
        good_view_crop=args.good_view_crop,
        good_view_random_caption=args.good_view_random_caption,
        cross_text_dense_ce=args.cross_text_dense_ce,
        cross_text_content_only_ce=args.cross_text_content_only_ce,
        cross_text_decoder_valid=args.cross_text_decoder_valid,
        cross_text_decoder_grad_block=args.cross_text_decoder_grad_block,
        freeze_text_decoder=args.freeze_text_decoder,
        cross_text_gen_point=getattr(args, "cross_text_gen_point", None),
        cross_cf_weight=args.cross_cf_weight,
        cross_cf_margin=args.cross_cf_margin,
        cross_cf_other_detach=args.cross_cf_other_detach,
        cross_target_logit_weight=args.cross_target_logit_weight,
        cross_ms_weight=args.cross_ms_weight,
        cross_ms_max_sources=args.cross_ms_max_sources,
        cross_ms_other_detach=args.cross_ms_other_detach,
        cross_zero_util_weight=args.cross_zero_util_weight,
        cross_zero_util_margin=args.cross_zero_util_margin,
        minimal_pair_enable=(
            None if args.minimal_pair_enable is None
            else bool(args.minimal_pair_enable)),
        minimal_pair_weight=args.minimal_pair_weight,
        minimal_pair_margin=args.minimal_pair_margin,
        minimal_pair_lexicon=(args.minimal_pair_lexicon or None),
        minimal_pair_require_scene_filter=(
            None if args.minimal_pair_require_scene_filter is None
            else bool(args.minimal_pair_require_scene_filter)),
        minimal_pair_delta_reference=(
            None if args.minimal_pair_delta_reference is None
            else bool(args.minimal_pair_delta_reference)),
        content_word_head_enable=(
            None if args.content_word_head_enable is None
            else bool(args.content_word_head_enable)),
        content_word_head_weight=args.content_word_head_weight,
        content_word_head_ids=(args.content_word_head_ids or None),
        snc_enable=(None if args.snc_enable is None else bool(args.snc_enable)),
        snc_weight=args.snc_weight,
        snc_tau=args.snc_tau,
        snc_eps=args.snc_eps,
        snc_answer_ids=(args.snc_answer_ids or None),
        snc_donor_capacity=args.snc_donor_capacity,
        snc_donor_ce_weight=args.snc_donor_ce_weight,
        cross_txt_reader=args.cross_txt_reader,
        cross_txt_attn_topk=args.cross_txt_attn_topk,
        cross_txt_attn_temp=args.cross_txt_attn_temp,
        cross_txt_attn_temp_learnable=args.cross_txt_attn_temp_learnable,
        cross_txt_extra_slots=args.cross_txt_extra_slots,
        cross_txt_slot_specific=args.cross_txt_slot_specific,
        cross_txt_slot_rank=args.cross_txt_slot_rank,
        cross_txt_slot_gamma=args.cross_txt_slot_gamma,
        relation_field_k=args.relation_field_k,
        relation_field_rank=args.relation_field_rank,
        relation_field_lambda=args.relation_field_lambda,
        relation_field_eta=args.relation_field_eta,
        cross_txt_q_adapter=args.cross_txt_q_adapter,
        cross_txt_q_adapter_ratio=args.cross_txt_q_adapter_ratio,
        cross_txt_q_adapter_beta=args.cross_txt_q_adapter_beta,
        cross_txt_q_adapter_threshold=args.cross_txt_q_adapter_threshold,
        cross_txt_q_adapter_steps=args.cross_txt_q_adapter_steps,
        cross_txt_q_adapter_gamma=args.cross_txt_q_adapter_gamma,
        cross_txt_bypass=args.cross_txt_bypass,
        cross_txt_bypass_scale=args.cross_txt_bypass_scale,
        cross_txt_bypass_rank=args.cross_txt_bypass_rank,
        native_pool_distill_weight=args.native_pool_distill_weight,
        canonical_distill_weight=args.canonical_distill_weight,
        canonical_frame_path=args.canonical_frame_path,
        canonical_k=args.canonical_k,
        canonical_source=args.canonical_source or "frontend",
        canonical_objective=args.canonical_objective or "self",
        canonical_head_init=args.canonical_head_init or "",
        canonical_head_frozen=bool(args.canonical_head_frozen or 0),
        head_frame_init=args.head_frame_init or "",
        head_frame_init_seed=args.head_frame_init_seed,
        native_pool_text_last_nomask=args.native_pool_text_last_nomask,
        native_pool_distill_eps=args.native_pool_distill_eps,
        native_pool_residual_weight=args.native_pool_residual_weight,
        native_pool_residual_alpha=args.native_pool_residual_alpha,
        relational_metric_weight=args.relational_metric_weight,
        relational_metric_queue=args.relational_metric_queue,
        relational_metric_min_rows=args.relational_metric_min_rows,
        relational_metric_image_weight=args.relational_metric_image_weight,
        relational_metric_text_weight=args.relational_metric_text_weight,
        relational_metric_center=args.relational_metric_center,
        relational_metric_joint=args.relational_metric_joint,
        relational_metric_paired_weight=args.relational_metric_paired_weight,
        relational_metric_nce_weight=args.relational_metric_nce_weight,
        pooled_unmasked_tap=args.pooled_unmasked_tap,
        relational_metric_nce_tau=args.relational_metric_nce_tau,
        native_token_distill_weight=args.native_token_distill_weight,
        native_pool_shared_adapter=args.native_pool_shared_adapter,
        native_pool_init_seed=args.native_pool_init_seed,
        native_pool_adapter_kind=args.native_pool_adapter_kind,
        native_pool_adapter_ridge=args.native_pool_adapter_ridge,
        native_pool_adapter_warmup=args.native_pool_adapter_warmup,
        native_pool_adapter_refit=args.native_pool_adapter_refit,
        native_pool_adapter_capacity=args.native_pool_adapter_capacity,
        native_pool_adapter_center=args.native_pool_adapter_center,
        trunk_backbone=_trunk_arg,
        core_norm_kind=args.core_norm_kind,
        core_qk_norm=args.core_qk_norm,
        core_ema_blocks=args.core_ema_blocks,
        lr_warmup_steps=args.lr_warmup_steps,
        lr_cosine=args.lr_cosine,
        lr_min_ratio=args.lr_min_ratio,
        image_gauge_fix_position=args.image_gauge_fix_position,
        shared_subspace_distill_weight=args.shared_subspace_distill_weight,
        shared_subspace_distill_k=args.shared_subspace_distill_k,
        shared_subspace_distill_fifo=args.shared_subspace_distill_fifo,
        shared_subspace_distill_warmup_rows=args.shared_subspace_distill_warmup_rows,
        shared_subspace_distill_refit_rows=args.shared_subspace_distill_refit_rows,
        shared_subspace_distill_cca_ridge=args.shared_subspace_distill_cca_ridge,
        shared_subspace_distill_adapter_ridge=args.shared_subspace_distill_adapter_ridge,
        shared_subspace_distill_side=args.shared_subspace_distill_side,
        shared_subspace_distill_target=args.shared_subspace_distill_target,
        shared_subspace_distill_init=(
            args.shared_subspace_distill_init
            if args.shared_subspace_distill_init is not None else ""),
        teacher_token_anchor_weight=args.teacher_token_anchor_weight,
        teacher_token_anchor_seed=args.teacher_token_anchor_seed,
        teacher_global_token=args.teacher_global_token,
        teacher_global_token_seed=args.teacher_global_token_seed,
        teacher_global_pred_weight=args.teacher_global_pred_weight,
        teacher_global_pred_hidden=args.teacher_global_pred_hidden,
        teacher_global_pred_anti_weight=args.teacher_global_pred_anti_weight,
        teacher_global_pred_anti_gamma=args.teacher_global_pred_anti_gamma,
        teacher_global_pred_anti_cov=args.teacher_global_pred_anti_cov,
        teacher_global_pred_anti_min_count=args.teacher_global_pred_anti_min_count,
        teacher_global_pred_anti_queue=args.teacher_global_pred_anti_queue,
        teacher_global_pred_anti_eps=args.teacher_global_pred_anti_eps,
        raw_teacher_mean_weight=args.raw_teacher_mean_weight,
        raw_teacher_mean_target_center=(
            None if args.raw_teacher_mean_target_center is None
            else bool(args.raw_teacher_mean_target_center)),
        raw_teacher_mean_target_center_window=(
            args.raw_teacher_mean_target_center_window),
        raw_teacher_shared_proj=args.raw_teacher_shared_proj,
        raw_teacher_shared_mode=args.raw_teacher_shared_mode,
        raw_teacher_wc_basis=args.raw_teacher_wc_basis,
        raw_teacher_wc_weight=args.raw_teacher_wc_weight,
        raw_teacher_pgct_weight=args.raw_teacher_pgct_weight,
        raw_teacher_pgct_mode=args.raw_teacher_pgct_mode,
        raw_teacher_pgct_basis=args.raw_teacher_pgct_basis,
        raw_teacher_pgct_private_weight=args.raw_teacher_pgct_private_weight,
        raw_teacher_pgct_metric_norm=args.raw_teacher_pgct_metric_norm,
        raw_teacher_pgct_stopgrad=(
            None if args.raw_teacher_pgct_stopgrad is None
            else bool(args.raw_teacher_pgct_stopgrad)),
        raw_teacher_pgct_mask_seed=args.raw_teacher_pgct_mask_seed,
        raw_teacher_pgct_mask_ratio=args.raw_teacher_pgct_mask_ratio,
        raw_teacher_pgct_online_capacity=args.raw_teacher_pgct_online_capacity,
        raw_teacher_pgct_online_min_fit=args.raw_teacher_pgct_online_min_fit,
        raw_teacher_pgct_online_refit_every=args.raw_teacher_pgct_online_refit_every,
        raw_teacher_pgct_ridge=args.raw_teacher_pgct_ridge,
        raw_teacher_pgct_cov_ridge=args.raw_teacher_pgct_cov_ridge,
        raw_teacher_bltca_weight=args.raw_teacher_bltca_weight,
        raw_teacher_bltca_basis=args.raw_teacher_bltca_basis,
        raw_teacher_bltca_operator=args.raw_teacher_bltca_operator,
        raw_teacher_bltca_private_weight=args.raw_teacher_bltca_private_weight,
        raw_teacher_bltca_alpha_sh_image=args.raw_teacher_bltca_alpha_sh_image,
        raw_teacher_bltca_alpha_sh_text=args.raw_teacher_bltca_alpha_sh_text,
        raw_teacher_bltca_alpha_pr_image=args.raw_teacher_bltca_alpha_pr_image,
        raw_teacher_bltca_alpha_pr_text=args.raw_teacher_bltca_alpha_pr_text,
        raw_teacher_obdc_weight=args.raw_teacher_obdc_weight,
        raw_teacher_obdc_loss_mode=args.raw_teacher_obdc_loss_mode,
        raw_teacher_obdc_basis=args.raw_teacher_obdc_basis,
        raw_teacher_obdc_operator=args.raw_teacher_obdc_operator,
        raw_teacher_obdc_private_weight=args.raw_teacher_obdc_private_weight,
        raw_teacher_obdc_alpha_sh_image=args.raw_teacher_obdc_alpha_sh_image,
        raw_teacher_obdc_alpha_sh_text=args.raw_teacher_obdc_alpha_sh_text,
        raw_teacher_obdc_alpha_pr_image=args.raw_teacher_obdc_alpha_pr_image,
        raw_teacher_obdc_alpha_pr_text=args.raw_teacher_obdc_alpha_pr_text,
        semantic_pool_token=(None if args.semantic_pool_token is None
                             else bool(args.semantic_pool_token)),
        semantic_pool_stopgrad_non_rta=(
            None if args.semantic_pool_stopgrad_non_rta is None
            else bool(args.semantic_pool_stopgrad_non_rta)),
        semantic_pool_lr_scale=args.semantic_pool_lr_scale,
        pac_new_lr_scale=args.pac_new_lr_scale,
        pac_z_lr_scale=args.pac_z_lr_scale,
        recon_weight=args.recon_weight,
        cross_weight=args.cross_weight,
        cross_txt_weight=args.cross_txt_weight,
        image_recon_reduction=args.image_recon_reduction,
        rgb_normalization=(args.rgb_normalization or ("fixed" if rgb_stats else None)),
        rgb_mean=tuple(rgb_stats.get("mean", ())) if rgb_stats else (),
        rgb_scale=tuple(rgb_stats.get("scale", ())) if rgb_stats else (),
        rgb_stats_n_images=(int(rgb_stats.get("n_images", 0) or 0) if rgb_stats else 0),
        rgb_stats_source=(str(rgb_stats.get("source", "")) if rgb_stats else ""),
        rgb_stats_sha256=(str(rgb_stats.get("sha256", "")) if rgb_stats else ""),
        jepa_weight=args.jepa_weight,
        weight_decay=args.weight_decay,
        jepa_loss_kind=args.jepa_loss_kind,
        ladder_stage=args.ladder_stage,
        loss_scope=args.loss_scope,
        ema_decay_schedule=args.ema_decay_schedule,
        ema_decay_start=args.ema_decay_start,
        ema_decay_end=args.ema_decay_end,
        cross_pred_center_weight=args.cross_pred_center_weight,
        cross_pred_pool_residual_weight=args.cross_pred_pool_residual_weight,
        cross_pred_pool_queue=args.cross_pred_pool_queue,
        cross_pred_pool_min_rows=args.cross_pred_pool_min_rows,
        cross_pred_pool_eps=args.cross_pred_pool_eps,
        cross_pred_center_eps=args.cross_pred_center_eps,
        pac_enabled=args.pac_enabled,
        anchor_modality=args.anchor_modality,
        psi_enabled=args.psi_enabled,
        psi_transient_steps=args.psi_transient_steps,
        psi_scan_steps=args.psi_scan_steps,
        psi_delta=args.psi_delta,
        psi_gamma=args.psi_gamma,
        psi_residual=args.psi_residual,
        psi_readout_weight=args.psi_readout_weight,
        psi_var_weight=args.psi_var_weight,
        psi_stop_weight=args.psi_stop_weight,
        psi_consist_weight=args.psi_consist_weight,
        psi_h_var_weight=args.psi_h_var_weight,
        psi_h_cov_weight=args.psi_h_cov_weight,
        psi_h_ac_buffer=args.psi_h_ac_buffer,
        psi_var_ac_buffer=args.psi_var_ac_buffer,
        psi_nontriv_weight=args.psi_nontriv_weight,
        psi_gen_weight=args.psi_gen_weight,
        psi_nontriv_eps=args.psi_nontriv_eps,
        flow_enabled=args.flow_enabled,
        flow_depth=args.flow_depth,
        flow_loop_depth=args.flow_loop_depth,
        flow_heads=args.flow_heads,
        flow_steps=args.flow_steps,
        flow_weight=args.flow_weight,
        flow_cond_enabled=args.flow_cond_enabled,
        flow_cond_weight=args.flow_cond_weight,
        flow_adaln=args.flow_adaln,
        image_flow_weight=args.image_flow_weight,
        image_flow_sample_steps=args.image_flow_sample_steps,
        score_enabled=args.score_enabled,
        score_dsm_weight=args.score_dsm_weight,
        score_anchor_weight=args.score_anchor_weight,
        score_valid_mask=getattr(args, "score_valid_mask", None),
        score_sigma_min=args.score_sigma_min,
        score_sigma_max=args.score_sigma_max,
        score_anchor_sigma=args.score_anchor_sigma,
        share_trunk=args.share_trunk,
        share_frontend_proj=args.share_frontend_proj,
        frontend_proj_kind=args.frontend_proj_kind,
        frontend_proj_seed=args.frontend_proj_seed,
        embed_factor=args.embed_factor,
        grad_checkpoint=args.grad_checkpoint,
        curriculum_enabled=args.curriculum_enabled,
        curriculum_psi_reg_scale=args.curriculum_psi_reg_scale,
        curriculum_s1_end=args.curriculum_s1_end,
        curriculum_s3_start=args.curriculum_s3_start,
        curriculum_eps=args.curriculum_eps,
        curriculum_stationary_window=args.curriculum_stationary_window,
        curriculum_dynamic_gating=args.curriculum_dynamic_gating,
        curriculum_max_s1_frac=args.curriculum_max_s1_frac,
        curriculum_use_mbar_delta=args.curriculum_use_mbar_delta,
        curriculum_mbar_delta_eps=args.curriculum_mbar_delta_eps,
        escape_loss_weight=args.escape_loss_weight,
        escape_loss_tau=args.escape_loss_tau,
        higher_order_weight=args.higher_order_weight,
        higher_order_target_mode=args.higher_order_target_mode,
        higher_order_joint_gate=args.higher_order_joint_gate,
        score_anchor_start=args.score_anchor_start,
        flow_in_pretrain=args.flow_in_pretrain,
        adapt_gate_enabled=args.adapt_gate,
        adapt_gate_lambda_min=args.adapt_gate_lambda_min,
        adapt_gate_lambda_max=args.adapt_gate_lambda_max,
        adapt_gate_beta=args.adapt_gate_beta,
        adapt_gate_gamma=args.adapt_gate_gamma,
        adapt_gate_space=args.adapt_gate_space,
        unified_gen_curriculum=args.unified_gen_curriculum,
        gen_ramp_start=args.gen_ramp_start,
        gen_ramp_end=args.gen_ramp_end,
        source_gate_max_frac=args.source_gate_max_frac,
        source_gate_value=args.source_gate_value,
    )
    if args.init_config_from == "init" and resume_blob is None:
        if init_blob is None:
            raise ValueError("--init-config-from=init 需要 --init-from")
        cfg = apply_init_config_overrides(cfg, init_blob, cli_explicit_dests)
        # 新 run 显式更换银行路径时，不得沿用 init ckpt 的旧 SHA；模型构造
        # 会把新制品的实际 SHA 写回。未显式给路径时仍继承原路径/SHA。
        if "instance_retention_ckpt" in cli_explicit_dests:
            cfg.instance_retention_sha256 = ""
        # config_from_checkpoint 只迁移缺失字段；这里继承的是已迁移 cfg，
        # 不会把当前新建配置的 InfoNCE=1/crossattn 默认带回来。
    if os.environ.get("C478_ASSERT_CONFIG") == "1":
        # 实验启动硬门禁：防止 CLI dest/init 继承导致“以为关了，实际还开着”。
        expected_scope = os.environ.get("C478_EXPECTED_SCOPE", "")
        assert cfg.loss_scope == expected_scope, (cfg.loss_scope, expected_scope)
        # 用 not 而非 `is False`：init cfg 可能带入 numpy/非原生 bool，身份比较会假失败。
        assert not cfg.pac_enabled, cfg.pac_enabled
        assert not cfg.curriculum_enabled, cfg.curriculum_enabled
        # weight_decay 是优化器参数（args.weight_decay → build_optimizer），
        # 不是 MJEPAConfig 字段；旧写法 cfg.weight_decay 会在启动时 AttributeError。
        assert float(args.weight_decay) == 0.0, args.weight_decay
        assert cfg.sample_contrast_head_kind == "identity"
        assert int(cfg.sample_contrast_proj_dim) == int(cfg.dim)
        assert cfg.sample_pool_kind == "mean"
        assert not cfg.sample_contrast_use_teacher_global
        if expected_scope == "paired_only":
            assert float(cfg.sample_contrast_weight) == 1.0
        print("C478_CONFIG_ASSERT_PASS",
              json.dumps({"loss_scope": cfg.loss_scope,
                          "pac_enabled": cfg.pac_enabled,
                          "curriculum_enabled": cfg.curriculum_enabled,
                          "weight_decay": args.weight_decay}), flush=True)
    if resume_blob is not None:
        # resume：cfg 以 checkpoint 为准，忽略本次 CLI 覆盖项（保证权重形状一致）。
        # 初始化来源是一次性操作元数据，不应在 resume 时重新触发外部 PCA 加载。
        # 过滤掉已删除/未知字段（如历史 ckpt 中的压缩配置 rho_*），兼容旧 ckpt resume。
        # 旧 ckpt 的未知字段过滤与 align_var_weight → escape_loss_weight 迁移
        # 统一由 config_from_checkpoint 完成，推理/诊断共用同一入口。
        cfg = config_from_checkpoint(resume_blob["cfg"])
        # C785 §2.2.256：纯损失标量/目标投影（不改变权重形状）允许 resume 显式覆盖。
        # 未显式传参时保持 None，不改变旧 resume 行为。
        for _c785_field in (
                "raw_teacher_mean_weight",
                "raw_teacher_shared_proj",
                "raw_teacher_shared_mode",
                "raw_teacher_wc_basis",
                "raw_teacher_wc_weight",
                "native_pool_distill_weight",
                "native_pool_residual_weight",
                "decoder_cross_attn_msg_ratio_cap",
                "decoder_cross_attn_msg_cap_mode"):
            _c785_val = getattr(args, _c785_field, None)
            if _c785_val is not None:
                setattr(cfg, _c785_field, _c785_val)
        # §2.2.275 PGCT 纯损失标量/掩码参数只在本轮 CLI 显式传入时覆盖 resume cfg；
        # 结构/容量（mode/basis/capacity/min_fit）不在此处覆盖，避免权重/队列形状错配。
        for _pgct_field in (
                "raw_teacher_pgct_weight",
                "raw_teacher_pgct_private_weight",
                "raw_teacher_pgct_stopgrad",
                "raw_teacher_pgct_mask_seed",
                "raw_teacher_pgct_mask_ratio",
                "raw_teacher_pgct_online_refit_every",
                "raw_teacher_pgct_ridge",
                "raw_teacher_pgct_cov_ridge"):
            if _pgct_field in cli_explicit_dests:
                setattr(cfg, _pgct_field, getattr(args, _pgct_field))
        # §2.2.278 BL-TCA 纯损失标量/校准参数允许 resume 显式覆盖；basis/operator
        # 结构路径不在此处覆盖，避免与读出头维度/私有均值形状错配。
        for _bltca_field in (
                "raw_teacher_bltca_weight",
                "raw_teacher_bltca_private_weight",
                "raw_teacher_bltca_alpha_sh_image",
                "raw_teacher_bltca_alpha_sh_text",
                "raw_teacher_bltca_alpha_pr_image",
                "raw_teacher_bltca_alpha_pr_text"):
            if _bltca_field in cli_explicit_dests:
                setattr(cfg, _bltca_field, getattr(args, _bltca_field))
        # §2.2.279 OBDC 纯损失标量/校准参数允许 resume 显式覆盖；basis/operator
        # 结构路径不在此处覆盖，避免与固定维度/私有均值形状错配。
        for _obdc_field in (
                "raw_teacher_obdc_weight",
                "raw_teacher_obdc_loss_mode",
                "raw_teacher_obdc_private_weight",
                "raw_teacher_obdc_alpha_sh_image",
                "raw_teacher_obdc_alpha_sh_text",
                "raw_teacher_obdc_alpha_pr_image",
                "raw_teacher_obdc_alpha_pr_text"):
            if _obdc_field in cli_explicit_dests:
                setattr(cfg, _obdc_field, getattr(args, _obdc_field))
        if args.instance_retention_ckpt is not None:
            # 允许制品迁移到新路径；SHA 仍取 ckpt，模型构造会校验内容一致。
            cfg.instance_retention_ckpt = args.instance_retention_ckpt
        if (args.flow_loop_depth is not None
                and int(args.flow_loop_depth) != int(cfg.flow_loop_depth)):
            raise ValueError(
                "resume 不允许切换 flow_loop_depth（"
                f"{cfg.flow_loop_depth} → {args.flow_loop_depth}）；"
                "请用 --init-from 开始新实验")
        apply_relation_norm_resume_guard(cfg, args.relation_norm_position)
        apply_ssm_readout_resume_guard(cfg, args.ssm_readout)
        cfg = apply_modality_update_resume_guard(cfg, args)
        cfg = apply_c70_resume_query_mode(cfg, args.cross_pred_query_mode)
        if args.cross_pred_loss is not None:
            if args.cross_pred_loss not in ("cosine", "l1"):
                raise ValueError("cross_pred_loss 只支持 cosine|l1")
            cfg.cross_pred_loss = args.cross_pred_loss
        # 纯损失归一化选项不改变模型结构，resume 可显式覆盖；未传时沿用 ckpt。
        for _cp_field in (
                "cross_pred_normalization", "cross_pred_source_norm",
                "cross_pred_target_norm", "cross_pred_row_weight",
                "cross_pred_missing", "cross_pred_pair_scale",
                "cross_pred_target_weights"):
            _cp_value = getattr(args, _cp_field, None)
            if _cp_value is not None:
                setattr(cfg, _cp_field, _cp_value)
        cfg = apply_c111_resume_overrides(cfg, args)
        if args.image_flow_sample_steps is not None:
            cfg.image_flow_sample_steps = args.image_flow_sample_steps
        if args.image_flow_weight is not None and float(args.image_flow_weight) > 0.0:
            if float(getattr(cfg, "image_flow_weight", 0.0) or 0.0) <= 0.0:
                raise ValueError(
                    "resume 不允许从 image_flow_weight=0 用 CLI 创建新参数分支；"
                    "请作为新初始化运行，或使用已启用 image_flow 的 checkpoint")
            cfg.image_flow_weight = float(args.image_flow_weight)
        # 纯损失标量 / 布尔开关不影响权重形状，resume 时允许 CLI 覆盖对照。
        # 反塌缩逃逸损失（math.md §2.2.8.3）：旧 ckpt 里 weight=0，对照需可开
        if args.minimal_pair_enable is not None:
            cfg.minimal_pair_enable = bool(args.minimal_pair_enable)
        if args.minimal_pair_weight is not None:
            cfg.minimal_pair_weight = float(args.minimal_pair_weight)
        if args.minimal_pair_margin is not None:
            cfg.minimal_pair_margin = float(args.minimal_pair_margin)
        if args.minimal_pair_lexicon:
            cfg.minimal_pair_lexicon = args.minimal_pair_lexicon
        if args.minimal_pair_require_scene_filter is not None:
            cfg.minimal_pair_require_scene_filter = bool(
                args.minimal_pair_require_scene_filter)
        if args.minimal_pair_delta_reference is not None:
            cfg.minimal_pair_delta_reference = bool(
                args.minimal_pair_delta_reference)
        if args.escape_loss_weight is not None:
            cfg.escape_loss_weight = args.escape_loss_weight
        if args.escape_loss_tau is not None:
            cfg.escape_loss_tau = args.escape_loss_tau
        # 谱势反塌缩（math.md §2.2.10）：纯损失标量 + 字符串开关，不影响权重形状，resume 对照需可开
        if args.spectral_reg is not None:
            cfg.spectral_reg = args.spectral_reg
        if getattr(args, "spectral_eps", None) is not None:
            cfg.spectral_eps = args.spectral_eps
        if getattr(args, "score_valid_mask", None) is not None:
            cfg.score_valid_mask = bool(args.score_valid_mask)
        if args.token_spectral_weight is not None:
            cfg.token_spectral_weight = args.token_spectral_weight
        if getattr(args, "token_rank_sensitive_weight", None) is not None:
            cfg.token_rank_sensitive_weight = float(args.token_rank_sensitive_weight)
        if getattr(args, "token_rank_sensitive_eps", None) is not None:
            cfg.token_rank_sensitive_eps = float(args.token_rank_sensitive_eps)
        if args.token_spectral_pac_ungated is not None:
            cfg.token_spectral_pac_ungated = bool(args.token_spectral_pac_ungated)
        if args.spectral_smallbatch_mode is not None:
            cfg.spectral_smallbatch_mode = args.spectral_smallbatch_mode
        apply_joint_window_resume_guard(cfg, args.joint_window_spectral_correction)
        # 方向 A 边际高阶矩反塌缩（math.md §2.2.14.8）：纯损失标量，不影响权重形状，resume 对照需可开
        if args.higher_order_weight is not None:
            cfg.higher_order_weight = args.higher_order_weight
        if args.higher_order_target_mode is not None:
            cfg.higher_order_target_mode = args.higher_order_target_mode
        if args.higher_order_joint_gate is not None:
            cfg.higher_order_joint_gate = args.higher_order_joint_gate
        # M̄ Δ 合成门控（math.md §3.4.2）：默认关，对照可开
        if args.curriculum_use_mbar_delta is not None:
            cfg.curriculum_use_mbar_delta = bool(args.curriculum_use_mbar_delta)
        if args.curriculum_mbar_delta_eps is not None:
            cfg.curriculum_mbar_delta_eps = args.curriculum_mbar_delta_eps
        # onset 自适应门控 λ(t)（math.md §2.2.14.11）：纯标量/布尔/字符串，不影响权重形状，resume 对照可开
        if args.adapt_gate is not None:
            cfg.adapt_gate_enabled = bool(args.adapt_gate)
        if args.adapt_gate_lambda_min is not None:
            cfg.adapt_gate_lambda_min = float(args.adapt_gate_lambda_min)
        if args.adapt_gate_lambda_max is not None:
            cfg.adapt_gate_lambda_max = float(args.adapt_gate_lambda_max)
        if args.adapt_gate_beta is not None:
            cfg.adapt_gate_beta = float(args.adapt_gate_beta)
        if args.adapt_gate_gamma is not None:
            cfg.adapt_gate_gamma = float(args.adapt_gate_gamma)
        if args.adapt_gate_space is not None:
            cfg.adapt_gate_space = args.adapt_gate_space
        # URGC 统一重建–生成课程（DEV §2.2.75）：纯损失权重标量/布尔，不影响权重形状，resume 对照可开
        if args.unified_gen_curriculum is not None:
            cfg.unified_gen_curriculum = bool(args.unified_gen_curriculum)
        if args.gen_ramp_start is not None:
            cfg.gen_ramp_start = float(args.gen_ramp_start)
        if args.gen_ramp_end is not None:
            cfg.gen_ramp_end = float(args.gen_ramp_end)
        if args.source_gate_max_frac is not None:
            cfg.source_gate_max_frac = float(args.source_gate_max_frac)
        if args.source_gate_value is not None:
            cfg.source_gate_value = bool(args.source_gate_value)
        # resume 不重新执行一次性嵌入初始化，也不要求原 PCA 文件仍存在。
        cfg.text_embedding_init = "random"
        cfg.text_embedding_init_path = ""
        cfg.text_embedding_projection = "random_orthogonal"
        validate_cross_modal_config(cfg, require_content_ids=False)
    # —— 主干 SSM 选择性扫描后端（math.md §3.7.4）：显式 CLI >（fresh auto）> ckpt/fresh 默认 ——
    # ssm_selective 是结构开关（换 SSM 层类）：resume 时默认沿用 ckpt（旧 ckpt 缺省 False → 逐字旧行为）；
    # fresh 未显式传时 auto = CUDA 且 backbone∈{mamba,hybrid}。ssm_spec_weight 是纯损失标量，resume 可覆盖。
    if args.ssm_selective is not None:
        cfg.ssm_selective = bool(args.ssm_selective)
    elif resume_blob is None and args.init_config_from == "preset":
        _ssm_backbones = (cfg.encoder, cfg.decoder, cfg.trunk_backbone or cfg.encoder)
        cfg.ssm_selective = bool(device.type == "cuda" and any(
            str(_b) in ("mamba", "hybrid") for _b in _ssm_backbones))
    if args.ssm_spec_weight is not None:
        cfg.ssm_spec_weight = float(args.ssm_spec_weight)
    if args.ssm_token_center is not None:
        cfg.ssm_token_center = float(args.ssm_token_center)
    assert 0.0 <= float(cfg.ssm_token_center) <= 1.0
    if args.ssm_scan_residual_scale is not None:
        cfg.ssm_scan_residual_scale = float(args.ssm_scan_residual_scale)
    assert 0.0 <= float(cfg.ssm_scan_residual_scale) <= 1.0
    if resume_blob is not None:
        apply_ssm_readout_resume_guard(cfg, args.ssm_readout)
    if args.ssm_readout is not None:
        cfg.ssm_readout = args.ssm_readout
    if args.ssm_readout_init_std is not None:
        cfg.ssm_readout_init_std = float(args.ssm_readout_init_std)
    if args.ssm_readout_lr_scale is not None:
        cfg.ssm_readout_lr_scale = float(args.ssm_readout_lr_scale)
    if (not math.isfinite(float(cfg.ssm_readout_init_std))
            or float(cfg.ssm_readout_init_std) < 0.0):
        raise ValueError("ssm_readout_init_std 必须为有限非负数")
    if (not math.isfinite(float(cfg.ssm_readout_lr_scale))
            or float(cfg.ssm_readout_lr_scale) <= 0.0):
        raise ValueError("ssm_readout_lr_scale 必须为有限正数")
    # shared_concept_lexicon_ids 没有同名 CLI dest（路径是 --shared-concept-lexicon），
    # init-config/resume 合并后必须显式写回，否则 init-from p0h 的旧 cfg 会清空它。
    if _scon_ids:
        cfg.shared_concept_lexicon_ids = tuple(int(x) for x in _scon_ids)
    assert cfg.width % cfg.heads == 0, f"前端宽度 ({cfg.width}) 必须能被 heads ({cfg.heads}) 整除"
    assert cfg.dim % cfg.heads == 0, f"Z/核心宽度 ({cfg.dim}) 必须能被 heads ({cfg.heads}) 整除"
    assert cfg.image_size % cfg.vision_patch == 0, "image_size 必须能被前端 patch 边长整除"

    if rank == 0:
        print(f"device: {device} | world_size: {world_size} | preset: {args.preset} "
              f"| d={cfg.dim} d_hidden={cfg.width} "
          f"depth={cfg.depth} heads={cfg.heads} encoder={cfg.encoder} "
          f"trunk={cfg.trunk_backbone or cfg.encoder} decoder={cfg.decoder} "
          f"frontend={cfg.image_frontend} image={cfg.image_size} patch={cfg.patch_size} "
          f"latent_len={cfg.text_len} "
          f"cross_mask={cfg.cross_mask} pac={cfg.pac_enabled} "
          f"psi={cfg.psi_enabled}")
        print(f"config defaults: decoder_source_cross_attn="
              f"{cfg.decoder_source_cross_attn} cross_attn_lr_scale="
              f"{cfg.decoder_cross_attn_lr_scale} cross_attn_gate_learnable="
              f"{cfg.decoder_cross_attn_gate_learnable} decoder_source_skip="
              f"{cfg.decoder_source_skip}")
        print(f"config defaults: head_frame_init="
              f"{cfg.head_frame_init or 'none'} pooled_protect_rank="
              f"{cfg.pooled_protect_rank} pooled_protect_mode="
              f"{cfg.pooled_protect_mode} pooled_protect_basis="
              f"{'set' if cfg.pooled_protect_basis else 'none'} "
              f"encoder_co_train_guard={cfg.encoder_co_train_guard}"
              f"(active={co_train_guard_enabled(cfg)}) "
              f"co_train_pr_backend={cfg.co_train_pr_backend}"
              f"(ema_beta={cfg.co_train_pr_ema_beta}) "
              f"batch={args.batch_size} grad_accum={args.grad_accum} "
              f"save_dtype={args.save_dtype}")

    # —— 词表（tokenizer）选择 ——
    tokenizer_meta = None
    if resume_blob is not None and resume_blob.get("tokenizer_meta"):
        # resume：优先从 checkpoint 恢复词表，保证 vocab 一致；vocab_size 稍后统一用 checkpoint 值。
        tokenizer_meta = resume_blob["tokenizer_meta"]
        tokenizer = _restore_tokenizer(resume_blob)
        pad_id, mask_id, vocab_size = tokenizer.pad_id, tokenizer.mask_id, tokenizer.vocab_size
    elif args.tokenizer == "llada":
        tokenizer = LLaDATokenizer(args.llada_model)
        pad_id, mask_id, vocab_size = tokenizer.pad_id, tokenizer.mask_id, tokenizer.vocab_size
        tokenizer_meta = {"type": "llada", "model": args.llada_model}
    elif args.tokenizer == "siglip_text":
        tokenizer = SigLIPTokenizer(args.siglip2_text_model)
        pad_id, mask_id, vocab_size = tokenizer.pad_id, tokenizer.mask_id, tokenizer.vocab_size
        tokenizer_meta = {"type": "siglip_text", "model": args.siglip2_text_model,
                          "mask_id": mask_id}
    elif args.data == "real":
        if args.hf_endpoint:
            os.environ["HF_ENDPOINT"] = args.hf_endpoint
        tokenizer = load_hf_tokenizer(args.tokenizer_name)
        pad_id, mask_id, vocab_size = ensure_special_tokens(tokenizer)
    else:
        tokenizer = None  # 由 build_dataset 内部构造 CharTokenizer

    # —— 数据台账（可选）：登记本次公开数据集，训练后记录进度/完成 ——
    ledger = None
    registered = {}
    if args.ledger:
        from data_prepare.ledger import Ledger

        ledger = Ledger(args.ledger)
        registered = register_datasets(ledger, args, data_cfg)
        if rank == 0:
            print(f"数据台账: {args.ledger}（登记 {len(registered)} 个数据集）")

    # —— 数据装配 ——
    eval_gen = None
    _ir_identity = ""
    _icb_require_path = float(getattr(cfg, "icb_weight", 0.0) or 0.0) > 0.0
    if args.data == "real":
        tok_name = (args.llada_model if args.tokenizer == "llada"
                    else args.siglip2_text_model if args.tokenizer == "siglip_text"
                    else args.tokenizer_name)
        if float(getattr(cfg, "instance_retention_weight", 0.0) or 0.0) > 0.0:
            from model.optin.instance_retention import read_instance_bank_identity
            _ir_identity = read_instance_bank_identity(cfg.instance_retention_ckpt)
        if data_cfg and data_cfg.get("train"):
            # 中档 manifest：train 多数据集加权混合 + 独立 eval 集。
            train_specs = data_cfg["train"]
            _region_groups = 0
            if cfg.region_jepa_weight > 0:
                _region_groups = max(_region_groups, int(cfg.region_jepa_max_groups))
            if cfg.region_phrase_margin_weight > 0:
                _region_groups = max(
                    _region_groups, int(cfg.region_phrase_margin_max_groups))
            if _region_groups > 0:
                from data_prepare.flickr_entities import bind_region_train_spec
                train_specs = [
                    bind_region_train_spec(
                        spec, vision_patch=cfg.vision_patch,
                        max_groups=_region_groups)
                    for spec in train_specs
                ]
            if cfg.minimal_pair_weight > 0 and cfg.minimal_pair_require_scene_filter:
                # 同图全部 caption 只作负例过滤，不参与模型前向；显式绑定到
                # Entities 流，避免其他数据源静默缺少审核信息。
                unsupported = [str(spec.get("name") or spec.get("type") or "<unnamed>")
                               for spec in train_specs
                               if spec.get("type") != "flickr_entities"]
                if unsupported:
                    raise ValueError(
                        "minimal_pair_require_scene_filter=1 要求每个训练源都提供"
                        f"同图全部 caption；不支持的源: {unsupported}")
                train_specs = [dict(spec, include_scene_text=True)
                               for spec in train_specs]
            eval_specs = data_cfg.get("eval") or train_specs
            # In-training evaluation always uses the legacy 2-item contract.
            # If no separate eval block exists, do not reuse the region side
            # channel from the training specs.
            from data_prepare.flickr_entities import without_region_metadata
            eval_specs = without_region_metadata(eval_specs)
            gen = mixture_iterator(
                train_specs, tokenizer, pad_id, cfg.text_len, cfg.image_size,
                seed=args.seed + rank, shuffle_buffer=args.shuffle_buffer,
                ledger=ledger, include_source=True,
                require_image_path=(_ir_identity == "image_path"
                                    or _icb_require_path),
                good_view=bool(getattr(cfg, "good_view_data", False)
                               or getattr(cfg, "good_view_target", False)),
                good_view_data=bool(getattr(cfg, "good_view_data", False)),
                good_view_target=bool(getattr(cfg, "good_view_target", False)),
                good_view_crop=getattr(cfg, "good_view_crop", None),
                good_view_random_caption=getattr(
                    cfg, "good_view_random_caption", None),
            )
            eval_gen = mixture_iterator(
                eval_specs, tokenizer, pad_id, cfg.text_len, cfg.image_size,
                seed=args.seed + rank, shuffle_buffer=args.shuffle_buffer,
                augment=False,
            )
            source = f"{len(train_specs)} 个数据集（manifest）"
        else:
            gen = real_batch_iterator(
                args, tokenizer, pad_id, cfg.text_len, cfg.image_size,
                shuffle_buffer=args.shuffle_buffer, seed=args.seed + rank,
                require_image_path=(_ir_identity == "image_path"
                                    or _icb_require_path),
            )
            eval_gen = gen
            source = args.data_dir or args.dataset_name
        # manifest 路径的 eval_gen 是独立流，可安全预取；单生成器路径与评估共享，
        # 后台线程会改变评估取到的样本，因此保持同步。
        _resume_data_skip = int(getattr(args, "resume_data_skip", 0) or 0)
        if _resume_data_skip < 0:
            raise ValueError("--resume-data-skip 必须 >= 0")
        if _resume_data_skip > 0:
            if not args.resume:
                raise ValueError("--resume-data-skip 只用于续训对照，需要 --resume")
            if not (data_cfg and data_cfg.get("train")):
                raise ValueError("--resume-data-skip 需要 manifest train 配置（独立 eval 流）")
            for _ in range(_resume_data_skip):
                next(gen)
            print(f"续训数据流跳过前 {_resume_data_skip} 个样本（--resume-data-skip）")
        if data_cfg and data_cfg.get("train") and args.prefetch > 0:
            gen = prefetch_iterator(gen, args.prefetch)
        batch_fn = real_batch_fn(
            gen, args.batch_size, device,
            pin_memory=(device.type == "cuda"), non_blocking=(device.type == "cuda"),
        )
        print(f"数据: 真实图文对（{source}） | tokenizer: {tok_name} | "
              f"vocab={vocab_size} pad={pad_id} mask={mask_id}")
    else:
        if args.data == "synthetic_count":
            # DEV §2.2.149：计数任务（SNC 的第一臂）。渲染器与 C529 只读评估共用
            # `data_prepare.synthetic.draw_count_image`；训练 seed 基数与评估网格
            # （529000..）不相交，保证评估是 held-out。
            images, caption_ids, captions, tokenizer = build_count_dataset(
                args.dataset_size, cfg.image_size, cfg.text_len,
                seed=args.seed + rank, tokenizer=tokenizer,
                seed_base=int(getattr(args, "count_seed_base", 700000) or 700000),
            )
        else:
            images, caption_ids, captions, tokenizer = build_dataset(
                args.dataset_size, cfg.image_size, cfg.text_len, seed=args.seed + rank, tokenizer=tokenizer
            )
        pad_id, mask_id = tokenizer.pad_id, tokenizer.mask_id
        vocab_size = tokenizer.vocab_size
        if tokenizer_meta is None:
            tokenizer_meta = {"type": "char", "itos": getattr(tokenizer, "itos", None)}
        batch_fn = synthetic_batch_fn(images, caption_ids, args.batch_size, device)

    if (getattr(cfg, "cross_text_content_only_ce", False)
            or float(getattr(cfg, "caption_bow_weight", 0.0) or 0.0) > 0.0
            or float(getattr(cfg, "icb_weight", 0.0) or 0.0) > 0.0):
        # 特殊 ID 由实际 tokenizer 提供，避免在通用损失中硬编码 SigLIP 词表。
        # pad/mask 也显式排除；checkpoint cfg 保存同一集合，供恢复和只读探针复核。
        hf_tok = getattr(tokenizer, "tok", None)
        special_ids = set(getattr(hf_tok, "all_special_ids", []) or [])
        special_ids.update({int(pad_id), int(mask_id)})
        cfg.text_special_token_ids = tuple(sorted(special_ids))
    if float(getattr(cfg, "caption_bow_weight", 0.0) or 0.0) > 0.0:
        cfg.caption_bow_vocab_size = int(vocab_size)
    if _scon_ids:
        if max(_scon_ids) >= int(vocab_size) or min(_scon_ids) < 0:
            raise ValueError(
                "shared_concept_lexicon_ids 超出 tokenizer vocab_size")
        if int(pad_id) in _scon_ids or int(mask_id) in _scon_ids:
            raise ValueError(
                "shared_concept_lexicon_ids 不能包含 pad/mask token")
    validate_cross_modal_config(cfg)
    validate_tokenizer_frontend(cfg, tokenizer)
    # —— DEV §2.2.128 / C407：target-side minimal pair 词对（默认关闭）——
    # 词对只在启动时解析一次并挂到模型；存活词对为 0 时该损失自动关闭并告警一次，
    # 不静默训练一个恒为零的项（也保证 weight>0 但无词对时不产生额外前向）。
    minimal_pair_map = None
    if bool(getattr(cfg, "minimal_pair_enable", False)):
        minimal_pair_map, _mp_kept, _mp_dropped = _parse_minimal_pair_lexicon(
            tokenizer, getattr(cfg, "minimal_pair_lexicon", ""), pad_id, mask_id)
        if int(minimal_pair_map.size(0)) == 0:
            if rank == 0:
                print("[minimal_pair] 警告：无存活单 token 词对，C407 损失已自动关闭 "
                      f"(lexicon={getattr(cfg, 'minimal_pair_lexicon', '')!r}"
                      + (f", dropped={_mp_dropped}" if _mp_dropped else "") + ")",
                      flush=True)
            cfg.minimal_pair_weight = 0.0
            minimal_pair_map = None
        elif rank == 0:
            print(f"[minimal_pair] 存活词对 {int(minimal_pair_map.size(0))} 个："
                  + ", ".join(_mp_kept)
                  + (f" | dropped={_mp_dropped}" if _mp_dropped else ""), flush=True)
    elif rank == 0 and (getattr(cfg, "minimal_pair_lexicon", "") or "").strip():
        print("[minimal_pair] 已给 lexicon 但 minimal_pair_enable=0，忽略", flush=True)

    use_good_data = bool(getattr(cfg, "good_view_data", None)) if getattr(
        cfg, "good_view_data", None) is not None else bool(
            getattr(cfg, "good_view_enabled", False))
    use_good_target = bool(getattr(cfg, "good_view_target", None)) if getattr(
        cfg, "good_view_target", None) is not None else bool(
            getattr(cfg, "good_view_enabled", False))
    cfg.good_view_data = use_good_data
    cfg.good_view_target = use_good_target
    cfg.good_view_crop = use_good_data if getattr(
        cfg, "good_view_crop", None) is None else bool(cfg.good_view_crop)
    cfg.good_view_random_caption = use_good_data if getattr(
        cfg, "good_view_random_caption", None) is None else bool(
            cfg.good_view_random_caption)
    if use_good_data or use_good_target:
        if args.data != "real" or not (data_cfg and data_cfg.get("train")):
            raise SystemExit(
                "good-view data/target 需要 --data real + parquet/HF manifest（多 caption）")
        if not bool(getattr(cfg, "cross_mask", False)):
            raise ValueError(
                "good-view target 需要 cross_mask=True：只接在 cross-pred 目标上")
        if str(getattr(cfg, "cross_pred_query_mode", "legacy")) != "legacy":
            raise ValueError(
                "good-view target 目前只支持 cross_pred_query_mode=legacy；"
                "C70 的 mask 目标位与不同视图不共享位置语义")

    if resume_blob is not None:
        vocab_size = resume_blob["vocab_size"]  # 词表大小以 checkpoint 为准
        if float(getattr(cfg, "caption_bow_weight", 0.0) or 0.0) > 0.0:
            cfg.caption_bow_vocab_size = int(vocab_size)
    validate_cross_modal_config(cfg)
    if rank == 0 and os.environ.get("JEPA_DUMP_EFFECTIVE_CONFIG"):
        config_dump = Path(os.environ["JEPA_DUMP_EFFECTIVE_CONFIG"])
        config_dump.parent.mkdir(parents=True, exist_ok=True)
        config_dump.write_text(json.dumps(dataclasses.asdict(cfg), indent=2, sort_keys=True) + "\n")
        print(f"effective cfg dumped: {config_dump}")
    model = MultimodalJEPA(cfg, vocab_size).to(device)
    raw = _unwrap(model)
    # tap 一致性护栏（experiments/2026-12-16_c560）：所有 pooled 侧损失经由
    # `losses.sample_pooled` 取行，`sample_pool_kind != mean` 时那是学习式池化
    # （`model.sample_pool`）的输出，而导出/读出一律是 masked-mean。两者实测
    # cos≈.036（几乎正交），若不提示，会被误读成"机制无效"。这里只打印，不改路径。
    _pool_kind_eff = str(getattr(cfg, "sample_pool_kind", "crossattn") or "crossattn")
    _pooled_side_w = max(
        float(getattr(cfg, "native_pool_distill_weight", 0.0) or 0.0),
        float(getattr(cfg, "native_pool_residual_weight", 0.0) or 0.0),
        float(getattr(cfg, "cross_pool_distill_weight", 0.0) or 0.0),
        float(getattr(cfg, "relational_metric_weight", 0.0) or 0.0),
        float(getattr(cfg, "relational_metric_nce_weight", 0.0) or 0.0))
    if _pooled_side_w > 0.0 and _pool_kind_eff != "mean":
        print(f"[tap] WARN pooled 侧损失（weight={_pooled_side_w:g}）作用在 "
              f"sample_pool({_pool_kind_eff}) tap，而导出读出是 masked-mean；"
              "两者不是同一个向量（§C560）。需要损失落到可部署 tap 时加 "
              "--sample-pool-kind mean", flush=True)
    if (_ir_identity and getattr(raw, "instance_bank", None) is not None
            and raw.instance_bank.identity_kind != _ir_identity):
        raise RuntimeError(
            "instance bank identity 在数据装配与模型加载之间发生变化："
            f"data={_ir_identity}, model={raw.instance_bank.identity_kind}；"
            "请恢复同一 SHA256 制品后重启")
    # WPA bank 是 opt-in 的 buffer 状态。必须在 load_state_dict_for_restore
    # 之前挂载，否则 resume 时 checkpoint 中的 proto/mean/count 会被当作
    # unexpected keys；旧 ckpt 缺这些键时由恢复过滤器允许从零开始。
    if (float(getattr(cfg, "word_proto_weight_img", 0.0) or 0.0) > 0.0
            or float(getattr(cfg, "word_proto_weight_text", 0.0) or 0.0) > 0.0):
        from model.optin.word_prototype_align import attach_word_prototype_bank
        attach_word_prototype_bank(raw, cfg).to(device)
    # C407：词对表是纯数据（无参数、无 buffer），放在模型上供 forward_losses 读取。
    raw.minimal_pair_map = minimal_pair_map
    if cfg.text_frontend == "siglip2_text":
        tower_limit = raw.text_online.patch_embed.max_length
        if tower_limit and cfg.text_len > tower_limit:
            raise ValueError(
                f"text_max_len={cfg.text_len} 超过 {cfg.siglip2_text_model} "
                f"文本塔位置上限 {tower_limit}；请显式下调 --text-max-len。"
            )
    if init_blob is not None:
        _init_sd = init_blob["model"]
        if bool(getattr(args, "init_reinit_shared_core", False)):
            # 结构开关：旧共享主干与当前块类型/归一化不兼容，整块丢弃并从当前
            # 初始化重建；随后用 init_target_from_online 同步 target/anchor，
            # 避免 target core 停在独立随机初始化。
            _drop = ("shared_online.", "shared_target.",
                     "anchor_image.core.", "anchor_text.core.")
            _init_sd = {k: v for k, v in _init_sd.items()
                        if not k.startswith(_drop)}
            raw.load_state_dict_for_restore(_init_sd, strict=False)
            raw.init_target_from_online()
            if rank == 0:
                print("init-from: 丢弃 shared core 权重并重新初始化（init-reinit-shared-core）")
        else:
            raw.load_state_dict_for_restore(_init_sd)
            raw.restore_missing_targets_from_online(_init_sd)
        if hasattr(raw, "recalibrate_adaptive_readouts"):
            raw.recalibrate_adaptive_readouts()
        if rank == 0:
            print(f"init-from: 仅加载模型权重 {args.init_from}；optimizer/step/memory 重新开始")
    if init_blob is not None and str(getattr(cfg, "head_frame_init", "") or ""):
        # C569 接线修复（math/dev.md §2.2.182）：head 帧初始化在 __init__ 已写入，
        # 但 init-from 的 p0h 同形 image head.weight 会把它覆盖（文本头因 JL 键不同而
        # 幸存）。在 init-from 之后重施，使两模态 online/target/anchor 都按声明落地。
        raw.apply_head_frame_init()
        if rank == 0:
            print("init-from: 重施 head_frame_init（帧保持 head 初始化，§2.2.182）")
    _zb_init_path = str(getattr(args, "frontend_z_bypass_init", "") or "")
    if _zb_init_path:
        if resume_blob is not None:
            raise ValueError(
                "--frontend-z-bypass-init 只用于 init-from 新实验，不能与 --resume 同用；"
                "续训应保留 ckpt 内已训练的旁路权重")
        # DEV §8.14：只覆盖在线文本旁路。target 仍从 0 走 EMA、anchor 保持 0，
        # 与 §8.13 的初始条件一致，确保唯一变量是 online W 的初值。
        init_text_z_bypass(raw, _zb_init_path)
        if rank == 0:
            print(f"frontend-z-bypass-init: 已写入 text_online.z_bypass，"
                  f"path={_zb_init_path}")
    _ssd_init_path = str(getattr(args, "shared_subspace_distill_init", "") or "")
    if _ssd_init_path:
        if resume_blob is not None:
            raise ValueError(
                "--shared-subspace-distill-init 只用于 init-from 新实验，不能与 resume 同用；"
                "续训必须保留 ckpt 内的 CCA/适配器/FIFO 状态")
        _ssd_init_info = init_shared_subspace_distill(raw, _ssd_init_path)
        if rank == 0:
            print(f"shared-subspace-distill-init: 已加载 {_ssd_init_info} "
                  f"path={_ssd_init_path}；FIFO 仍为空", flush=True)
    if args.teacher_global_proj_ckpt:
        if resume_blob is not None:
            raise ValueError("--teacher-global-proj-ckpt 不能与 --resume 同用；"
                             "恢复实验必须沿用 checkpoint 内固定 R")
        if not bool(getattr(cfg, "teacher_global_token", False)):
            raise ValueError("--teacher-global-proj-ckpt 需要 --teacher-global-token 1")
        _proj_blob = torch.load(
            args.teacher_global_proj_ckpt, map_location="cpu", weights_only=False)
        from model.sample_contrast import extract_linear_proj_weight
        _w = extract_linear_proj_weight(_proj_blob["model"], shared=True)
        _R = getattr(raw, "teacher_global_proj", None)
        if _R is None:
            raise RuntimeError("模型缺少 teacher_global_proj buffer")
        if tuple(_w.shape) != tuple(_R.shape):
            raise ValueError(
                f"frozen-bank 线性头 {tuple(_w.shape)} 与 teacher_global_proj "
                f"{tuple(_R.shape)} 形状不一致")
        with torch.no_grad():
            _R.copy_(_w.to(device=_R.device, dtype=_R.dtype))
        if rank == 0:
            print(f"teacher-global-proj: 从 {args.teacher_global_proj_ckpt} 复制冻结线性 key 映射 "
                  f"{tuple(_R.shape)}（不训练）")
    elif resume_blob is None and cfg.text_embedding_init == "llada_pca":
        if cfg.text_frontend == "siglip2_text":
            raise ValueError("text_embedding_init=llada_pca 与 siglip2_text 不兼容")
        # 只在全新训练且没有 init-from 时应用；resume 永远以 ckpt 权重为准。
        from model.optin.text_init import initialize_text_from_llada, sync_initialized_text_copies
        init_info = initialize_text_from_llada(raw.text_online, cfg, vocab_size)
        sync_initialized_text_copies(raw)
        if rank == 0:
            print("text-embedding-init: " + json.dumps(init_info, ensure_ascii=False))
    if args.teacher_key_query_ckpt:
        if resume_blob is not None:
            raise ValueError("--teacher-key-query-ckpt 不能与 --resume 同用；"
                             "恢复实验沿用 checkpoint 内冻结读出")
        if not bool(getattr(cfg, "teacher_key_contrast_weight", 0.0)):
            raise ValueError("--teacher-key-query-ckpt 需要 teacher_key_contrast_weight>0")
        _head = getattr(raw, "teacher_key_head", None)
        if _head is None or not getattr(_head, "shared", False) or _head.kind != "linear":
            raise ValueError("--teacher-key-query-ckpt 需要 shared linear teacher_key_head")
        _q_blob = torch.load(args.teacher_key_query_ckpt, map_location="cpu", weights_only=True)
        if _q_blob.get("format") != "jepa.teacher_key_readout/v1":
            raise ValueError("--teacher-key-query-ckpt 不是 jepa.teacher_key_readout/v1")
        _qw = _q_blob.get("weight")
        _target = _head.shared_proj.net.weight
        if not torch.is_tensor(_qw) or _qw.ndim != 2:
            raise ValueError("query readout 制品缺少二维 weight")
        if tuple(_qw.shape) != tuple(_target.t().shape):
            raise ValueError(
                f"query readout weight {tuple(_qw.shape)} 与 head {tuple(_target.shape)} 不匹配")
        with torch.no_grad():
            _target.copy_(_qw.float().t().to(device=_target.device, dtype=_target.dtype))
        freeze_teacher_key_query_head(raw)
        if rank == 0:
            print(f"teacher-key-query: 从 {args.teacher_key_query_ckpt} 加载冻结线性读出 "
                  f"{tuple(_target.shape)}（不训练）")
    elif bool(getattr(cfg, "teacher_key_query_frozen", False)):
        freeze_teacher_key_query_head(raw)
        if rank == 0:
            print("teacher-key-query: 按 checkpoint cfg 冻结 query 读出")
    if resume_blob is not None:
        raw.load_state_dict_for_restore(resume_blob["model"])
        # 新 checkpoint 保存完整 target/anchor；旧 checkpoint 缺这些键时才从
        # online 重建，避免无条件覆盖已恢复的 EMA 目标与冻结 f0。
        raw.restore_missing_targets_from_online(resume_blob["model"])
        # DEV (10p) gauge fix：帧不持久，resume 必须从 ckpt 恢复最终帧，否则会退回 init 帧。
        if getattr(raw, "_gauge_R", None) is not None:
            _frame = resume_blob.get("image_gauge_frame")
            if _frame is not None:
                raw._gauge_R = _frame.to(device=raw._gauge_R.device,
                                         dtype=raw._gauge_R.dtype)
                raw._gauge_cache = None
                raw._apply_gauge_frame(None)
        # resume 必须携带完整 v2 记忆；缺键/空 dict/旧格式一律拒绝静默从零开始。
        if not hasattr(raw, "memory_bank"):
            raise RuntimeError("当前模型缺少 memory_bank，无法按严格策略 resume")
        memory_state = resume_blob.get("memory_bank")
        if not memory_state:
            from model.cumulative_memory import IncompleteHigherMomentsError
            raise IncompleteHigherMomentsError(
                "resume checkpoint 缺少/为空 memory_bank（旧格式无 v2 高阶完整度）。"
                "若只需恢复模型权重，请使用评估/诊断入口；若确认要重新初始化统计，"
                "请显式移除 checkpoint 的 memory_bank 后作为新训练运行，而不是 resume。")
        raw.memory_bank.load_state_dict(memory_state)
        raw.memory_bank.to(device)
        if raw.sequence_mean_memory.enabled:
            restore_sequence_mean_memory_from_blob(
                raw.sequence_mean_memory, resume_blob, current_step=start_step)
    if raw.sequence_mean_memory.enabled and dist.is_available() and dist.is_initialized():
        raise ValueError("C127 sequence-mean FIFO 首版仅支持 world_size=1；"
                         "请关闭 distributed 或 pooled_mean_pr_memory_capacity")
    # —— DEV §2.2.130 / C525：trainer 侧内容词辅助头（默认不创建）——
    # U∈R^{V_c×d} 只挂在 trainer：用 `__dict__` 直接注入，绕过 nn.Module 注册，
    # 因此不进 model.state_dict（旧 ckpt 完全兼容），推理侧也永远不会构造/使用它。
    # init 在 fork_rng 内完成，不消耗全局随机流 ⇒ A/B 两臂的 mask/数据流逐位相同。
    _cwh_head = None
    if (bool(getattr(cfg, "content_word_head_enable", False))
            and float(getattr(cfg, "content_word_head_weight", 0.0) or 0.0) > 0.0):
        _cwh_ids = content_word_ids_from_spec(cfg.content_word_head_ids)
        if not _cwh_ids:
            raise ValueError("content_word_head 启用但 content_word_head_ids 为空")
        if world_size > 1:
            # U 不在 DDP 包裹的模块里，梯度不会被 all-reduce；多卡下静默不同步
            # 会让各 rank 的 U 漂移。C525 只做单卡 A/B，这里 fail closed。
            raise ValueError("content_word_head 目前只支持 world_size=1")
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(int(args.seed))
            _cwh_head = torch.nn.Linear(int(cfg.dim), len(_cwh_ids), bias=False)
        _cwh_head = _cwh_head.to(device)
        raw.__dict__["content_word_head"] = _cwh_head
        raw.__dict__["content_word_head_ids"] = torch.tensor(
            _cwh_ids, dtype=torch.long, device=device)
        if resume_blob is not None and resume_blob.get("content_word_head") is not None:
            _cwh_head.load_state_dict(resume_blob["content_word_head"])
            _cwh_head.to(device)
        _cwh_sha = hashlib.sha256(
            ",".join(str(i) for i in _cwh_ids).encode("utf-8")).hexdigest()
        if rank == 0:
            print(f"[content_word_head] V_c={len(_cwh_ids)} "
                  f"params={_cwh_head.weight.numel()} (d={cfg.dim}) "
                  f"ids_sha256={_cwh_sha} ids={list(_cwh_ids)}", flush=True)
    # —— DEV §2.2.149：SNC 答案词表（只在开启时注入；不新增参数）——
    if (bool(getattr(cfg, "snc_enable", False))
            and float(getattr(cfg, "snc_weight", 0.0) or 0.0) > 0.0):
        _snc_ids = snc_answer_ids_from_spec(cfg.snc_answer_ids)
        if not _snc_ids:
            raise ValueError("SNC 启用但 snc_answer_ids 为空")
        if world_size > 1:
            # donor 队列是 rank-local 的，多卡下每张卡的 donor 池不同；先 fail closed。
            raise ValueError("SNC 目前只支持 world_size=1")
        raw.__dict__["snc_answer_ids"] = torch.tensor(
            _snc_ids, dtype=torch.long, device=device)
        if rank == 0:
            print(f"[snc] answer_ids={list(_snc_ids)} tau={cfg.snc_tau} "
                  f"eps={cfg.snc_eps} donor_capacity={cfg.snc_donor_capacity}",
                  flush=True)
    validate_distributed_scope(cfg, world_size)
    if bool(getattr(cfg, "freeze_text_decoder", False)):
        # Do not remove parameters from optimizer param groups: preserving the
        # group/order lets old optimizer state restore.  train() excludes them
        # from active/clipped params and grad=None skips AdamW state/weight decay.
        for p in raw.text_decoder.parameters():
            p.requires_grad_(False)
        if rank == 0:
            n_frozen = sum(p.numel() for p in raw.text_decoder.parameters())
            print(f"C291 freeze_text_decoder: {n_frozen} decoder parameters frozen; "
                  "reader/encoder input-gradient path retained")

    # —— torch.compile 训练热路径（不改变数学，仅算子融合加速）——
    # 默认取 cfg.compile（config 默认 True，CUDA 生产开）；CPU 设备守卫自动关，
    # dev/launch_train.sh 还会显式传 --compile 0。必须在 DDP wrap 之前完成（compile → DDP 是推荐顺序）。
    use_compile = args.compile if args.compile is not None else (cfg.compile and device.type == "cuda")
    cfg.compile = use_compile
    if use_compile:
        names = compile_for_training(model, use_compile, device) or []
        if rank == 0:
            print(f"torch.compile: ON mode=default modules={names}")
    elif rank == 0:
        print("torch.compile: OFF（CPU auto 或 --compile 0）")
    if rank == 0:
        _ssm_note = "ON" if cfg.ssm_selective else "OFF"
        if cfg.ssm_selective:
            _ssm_note += f"（spec_weight={cfg.ssm_spec_weight}）"
        print(f"ssm_selective: {_ssm_note}（encoder={cfg.encoder}, trunk={cfg.trunk_backbone or cfg.encoder}, decoder={cfg.decoder}, math.md §3.7.4）")
    if world_size > 1:
        # find_unused_parameters=True：默认 BYOL 下 proj 等分支本步不参与 loss，
        # 需遍历图跳过未用参数，否则 DDP 报「未参与反向」错。代价是一次图遍历。
        # CPU（gloo）下不传 device_ids；CUDA 下绑定本地卡。
        ddp_kwargs = {"device_ids": [device]} if torch.cuda.is_available() else {}
        model = DDP(model, find_unused_parameters=True, **ddp_kwargs)
    total = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    if rank == 0:
        print(f"参数: {total/1e6:.2f}M 总 | {trainable/1e6:.2f}M 可训练 | vocab={vocab_size}")

    writer = make_writer(args.logdir, rank)

    # —— 优化器：统一在 main 创建（PAC 参数分组）；resume 时恢复 optimizer 状态（moment 等）——
    optimizer = make_optimizer(_unwrap(model), args.lr, args.optim,
                              weight_decay=args.weight_decay)
    if _cwh_head is not None:
        # U 不在 model.parameters() 里（trainer 侧、不进 state_dict），必须显式成组；
        # base_lr 是 apply_pac_schedule 的重算基准，缺它会 KeyError。
        optimizer.add_param_group({
            "name": "content_word_head",
            "params": [p for p in _cwh_head.parameters() if p.requires_grad],
            "lr": float(args.lr), "base_lr": float(args.lr),
            "weight_decay": float(args.weight_decay)})
    if resume_blob is not None and resume_blob.get("optimizer") is not None:
        _opt = resume_blob["optimizer"]
        # ckpt 以 save_dtype=bf16 落盘时，optimizer 的浮点 moment（absmax/qmap/exp_avg* 等）
        # 被降到 bf16；bitsandbytes 8-bit 内部以 fp32 维护这些反量化关键量，load 前必须
        # 转回 fp32，否则反量化出 inf/nan，optimizer.step() 把权重更新为 NaN（首步后全崩）。
        _opt = _cast_floating(_opt, torch.float32)
        if getattr(raw, "_sigma_embed_migrated_from_time", False):
            print("[warn] 旧 checkpoint 缺少 velocity.sigma_embed：模型权重已迁移，"
                  "主优化器动量重新初始化，避免参数顺序/状态错位。")
        else:
            optimizer.load_state_dict(_opt)

    resume_micro_step = resolve_resume_micro_step(resume_blob, cfg)
    if args.reseed_after_init:
        if resume_blob is not None:
            raise ValueError("--reseed-after-init 只用于新的 --init-from 对照，不能与 --resume 同用")
        # 只重置训练随机流，不重建数据迭代器或改写已加载权重。真实数据流自身
        # 使用独立 Random(seed)；这里对齐 mask/dropout 等全局 torch RNG。
        torch.manual_seed(int(args.seed) + rank)
        np.random.seed(int(args.seed) + rank)
        random.seed(int(args.seed) + rank)
        if rank == 0:
            print(f"reseed-after-init: global RNG reset to {int(args.seed) + rank} before step 1")
    if bool(getattr(cfg, "freeze_protected_head", False)):
        raw.install_protected_head_freeze()
        if rank == 0:
            print(f"freeze_protected_head: ON k={int(getattr(cfg, 'pooled_protect_rank', 0) or 0)}"
                  "（每 step 恢复 online 保护 head 行/bias；DEV §2.2.200）")
    if bool(getattr(cfg, "subspace_protected_head", False)):
        raw.install_protected_head_subspace()
        if rank == 0:
            print(f"subspace_protected_head: ON k={int(getattr(cfg, 'pooled_protect_rank', 0) or 0)}"
                  "（梯度裁剪前投影 + optimizer 后仿射回缩 QW/Qb；DEV §2.2.207）")
    train(model, batch_fn, pad_id, mask_id, device, args.steps, args.lr, optim=args.optim,
          rank=rank, writer=writer, optimizer=optimizer, start_step=start_step,
          save_path=args.save or None, save_every=args.save_every, save_dtype=args.save_dtype,
          vocab_size=vocab_size, tokenizer_meta=tokenizer_meta,
          max_grad_norm=args.max_grad_norm, grad_accum=args.grad_accum,
          diag_every=args.diag_every, schedule_steps=args.schedule_steps,
          start_micro_step=resume_micro_step)

    flow_optimizer = None
    flow_step = int(resume_blob.get("flow_step", 0)) if resume_blob else 0
    flow_target_steps = int(resume_blob.get("flow_target_steps", 0)) if resume_blob else 0
    # 即使本次跳过 Flow，也保留 checkpoint 中已有的 optimizer 状态，供以后延长阶段。
    if resume_blob and resume_blob.get("flow_optimizer") is not None and _unwrap(model).velocity is not None:
        flow_optimizer = build_optimizer(
            [p for p in _unwrap(model).velocity.parameters() if p.requires_grad],
            args.lr, args.optim)
        flow_opt_state = _cast_floating(resume_blob["flow_optimizer"], torch.float32)
        if getattr(_unwrap(model), "_sigma_embed_migrated_from_time", False):
            print("[warn] 旧 checkpoint 缺少 velocity.sigma_embed：Flow 优化器动量重新初始化。")
        else:
            flow_optimizer.load_state_dict(flow_opt_state)
    if args.flow_stage_steps > 0:
        if flow_step >= args.flow_stage_steps and flow_target_steps == args.flow_stage_steps:
            if rank == 0:
                print(f"\n=== Flow 阶段已完成（{flow_step}/{flow_target_steps} 步），跳过，不重复训练 ===")
        else:
            if rank == 0:
                print(f"\n=== Flow 阶段（§4.2(e)）：冻结 E_ξ/E_θ，只训 v_ψ，"
                      f"{flow_step}→{args.flow_stage_steps} 步 ===")
            if flow_optimizer is None:
                flow_optimizer = build_optimizer(
                    [p for p in _unwrap(model).velocity.parameters() if p.requires_grad],
                    args.lr, args.optim)

            def _save_flow_progress(step, opt):
                if not args.save:
                    return
                tmp = args.save + ".tmp"
                save_checkpoint(tmp, _unwrap(model), cfg, vocab_size,
                                tokenizer_meta=tokenizer_meta, save_dtype=args.save_dtype,
                                optimizer=optimizer, step=max(start_step, args.steps),
                                rng_state=_capture_rng(), flow_optimizer=opt,
                                flow_step=step, flow_target_steps=args.flow_stage_steps,
                                global_micro_step=getattr(raw, "global_micro_step", None))
                os.replace(tmp, args.save)

            _, flow_optimizer = train_flow_stage(
                model, batch_fn, device, args.flow_stage_steps, args.lr, optim=args.optim,
                rank=rank, writer=writer, max_grad_norm=args.max_grad_norm,
                start_step=flow_step, optimizer=flow_optimizer,
                save_callback=_save_flow_progress, save_every=args.save_every)
            flow_step = args.flow_stage_steps
            flow_target_steps = args.flow_stage_steps

    if rank == 0 and args.save:
        # DDP 下 state_dict 键带 "module." 前缀，落盘前解包回裸模型，供 inference 直接加载。
        # 小磁盘友好：先删旧文件与残留 .tmp 再写（峰值 1×），完成后 os.replace 原子可见。
        tmp = args.save + ".tmp"
        for _p in (tmp, args.save):
            if os.path.exists(_p):
                os.remove(_p)
        save_checkpoint(tmp, _unwrap(model), cfg, vocab_size,
                        tokenizer_meta=tokenizer_meta, save_dtype=args.save_dtype,
                        optimizer=optimizer, step=max(start_step, args.steps),
                        rng_state=_capture_rng(), flow_optimizer=flow_optimizer,
                        flow_step=flow_step, flow_target_steps=flow_target_steps,
                        global_micro_step=getattr(raw, "global_micro_step", None))
        os.replace(tmp, args.save)

    # —— 健康断言门控（冒烟真实度优化）：保存后、评测前检查塌缩指标，失败 exit 1 ——
    # 放在 save 之后：即使塌缩也保留 checkpoint 供事后诊断；放在 eval 之前：塌缩模型的检索指标无意义。
    if rank == 0 and args.assert_health:
        hstats = collect_health_stats(
            model, batch_fn, pad_id, mask_id, args.steps, n_batches=args.health_samples,
        )
        from evaluation.health import required_keys_for_config
        assert_health(hstats, expect_collapse=args.health_expect_collapse,
                      required_keys=required_keys_for_config(cfg))

    # —— 数据台账收尾：记录本次训练会话 + 累加数据集进度（仅 rank0）——
    if rank == 0 and ledger is not None:
        trained_steps = max(0, args.steps - start_step)
        ledger.record_run(
            run_id=f"{args.preset}-{int(time.time())}", preset=args.preset,
            ckpt_path=args.save, start_step=start_step,
            end_step=max(start_step, args.steps), steps=args.steps,
            config=dataclasses.asdict(cfg),
        )
        for dsid in registered:
            ledger.update_dataset_progress(dsid, steps=trained_steps)
        ledger.close()

    if rank == 0:
        if args.data == "real":
            i2t, t2i = evaluate_real(_unwrap(model), eval_gen, tokenizer, pad_id, device,
                                     args.eval_samples)
        else:
            i2t, t2i = evaluate(_unwrap(model), images, caption_ids, captions, tokenizer, device,
                                args.eval_samples, pad_id=pad_id)
        if writer is not None and i2t is not None and t2i is not None:
            writer.add_scalar("eval/i2t_top1", i2t, args.steps)
            writer.add_scalar("eval/t2i_top1", t2i, args.steps)

    if writer is not None:
        writer.close()

    if world_size > 1:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
