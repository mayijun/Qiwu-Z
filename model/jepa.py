"""模型组装：双在线/目标编码器 + 表征层（预测器） + 共享双解码器。"""

import contextlib
import copy

import torch
import torch.nn as nn

from .config import MJEPAConfig
from .decoder import ImageDecoder, TextDecoder
from .encoder import ImageEncoder, TextEncoder, build_backbone
from .representation import (
    CrossModalReader,
    LatentPredictor,
    LinearSourceReader,
    RelationFieldReader,
)
from .sample_pool import build_sample_pool
from .operator import PsiLayer
from .flow import VelocityField, conditional_flow_loss, flow_loss
from .cumulative_memory import CumulativeMemoryBank


def _decoder_heads(dim, head_dim=64):
    """解码器在潜空间 d 内做注意力，返回能整除 d 的注意力头数。"""
    heads = max(1, dim // head_dim)
    while heads > 1 and dim % heads != 0:
        heads -= 1
    return heads


def load_teacher_shared_basis(path, dim):
    """§2.2.256 PSA：加载并校验固定教师共享子空间正交基（d×k）。"""
    from pathlib import Path
    _proj_path = Path(path)
    if not _proj_path.exists():
        raise FileNotFoundError(f"raw_teacher_shared_proj 不存在: {path}")
    _pb = torch.load(_proj_path, map_location="cpu", weights_only=False)
    _qi = _pb.get("basis_image", _pb.get("Q_image"))
    _qt = _pb.get("basis_text", _pb.get("Q_text"))
    if _qi is None or _qt is None:
        raise ValueError("raw_teacher_shared_proj 需要键 basis_image/basis_text")
    _qi = _qi.float()
    _qt = _qt.float()
    for _bn, _bq in (("basis_image", _qi), ("basis_text", _qt)):
        if _bq.ndim != 2 or _bq.size(0) != int(dim):
            raise ValueError(
                f"{_bn} 形状必须为 ({int(dim)}, k)，实际 {tuple(_bq.shape)}")
        if _bq.size(1) < 1 or _bq.size(1) > int(dim):
            raise ValueError(f"{_bn} 的 k 必须在 [1, {int(dim)}]")
        _gram = _bq.t() @ _bq
        if not torch.allclose(
                _gram, torch.eye(_bq.size(1), dtype=_bq.dtype), atol=1e-4):
            raise ValueError(f"{_bn} 列必须近似正交归一")
    return _qi, _qt


def load_teacher_wc_basis(path, dim):
    """§2.2.259 WC-RTA：加载并校验固定教师 CCA 方向与权重。"""
    from pathlib import Path
    _wc_path = Path(path)
    if not _wc_path.exists():
        raise FileNotFoundError(f"raw_teacher_wc_basis 不存在: {path}")
    _wb = torch.load(_wc_path, map_location="cpu", weights_only=False)
    _ui = _wb.get("canonical_image", _wb.get("U_image"))
    _ut = _wb.get("canonical_text", _wb.get("U_text"))
    _w = _wb.get("weights", _wb.get("w"))
    if _ui is None or _ut is None or _w is None:
        raise ValueError("raw_teacher_wc_basis 需要键 canonical_image/canonical_text/weights")
    _ui = _ui.float()
    _ut = _ut.float()
    _w = _w.float().reshape(-1)
    for _bn, _bu in (("canonical_image", _ui), ("canonical_text", _ut)):
        if _bu.ndim != 2 or _bu.size(0) != int(dim):
            raise ValueError(
                f"{_bn} 形状必须为 ({int(dim)}, r)，实际 {tuple(_bu.shape)}")
        if _bu.size(1) < 1 or _bu.size(1) > int(dim):
            raise ValueError(f"{_bn} 的 r 必须在 [1, {int(dim)}]")
    if _ui.size(1) != _ut.size(1):
        raise ValueError("canonical_image 与 canonical_text 的 r 必须一致")
    if _w.numel() != _ui.size(1):
        raise ValueError(
            f"weights 长度必须为 {_ui.size(1)}，实际 {_w.numel()}")
    if not torch.isfinite(_w).all() or (_w < 0).any():
        raise ValueError("weights 必须为有限非负数")
    return _ui, _ut, _w


def normalize_state_dict_key(key):
    """去除 DDP / torch.compile 包装产生的模块前缀。"""
    if key.startswith("module."):
        key = key[len("module."):]
    return key.replace("._orig_mod.", ".").replace("_orig_mod.", "")


def normalize_state_dict_keys(state_dict):
    """规范化 checkpoint 的全部键；重复规范键保留首个值并检查冲突。"""
    out = {}
    for key, value in state_dict.items():
        normalized = normalize_state_dict_key(key)
        if normalized in out and out[normalized] is not value:
            # state_dict 中共享参数通常是同一 Tensor 对象；若旧 checkpoint 把
            # 重复别名保存成不同值，不能静默选择其中一个。
            if torch.is_tensor(value) and torch.is_tensor(out[normalized]):
                if value.shape != out[normalized].shape or not torch.equal(value, out[normalized]):
                    raise RuntimeError(f"checkpoint 规范键 {normalized} 存在冲突的重复值")
        out[normalized] = value
    return out


def prefixed_module_keys(module, prefix):
    """子模块 state_dict 键加上 checkpoint 前缀，供“结构是否匹配”检查使用。

    直接对子模块调用 ``state_dict()`` 得到的键没有父模块前缀；而 checkpoint
    键带前缀。比较前必须统一，否则会把已训练的头误判为结构不匹配并静默丢弃。
    """
    return {prefix + normalize_state_dict_key(k) for k in module.state_dict()}


class MultimodalJEPA(nn.Module):
    """图像 + 文本共享 Z 的完整模型：双在线/目标编码器 + 预测器 + 共享双解码器。"""

    def __init__(self, cfg: MJEPAConfig, vocab_size: int):
        super().__init__()
        self.cfg = cfg
        self.dim = cfg.dim
        length = cfg.text_max_len

        # 主干 SSM 选择性扫描后端参数（math.md §3.7.4）：在线/目标/共享主干共用同一份。
        ssm_kw = dict(
            ssm_selective=cfg.ssm_selective, ssm_delta_min=cfg.ssm_delta_min,
            ssm_delta_max=cfg.ssm_delta_max, ssm_spec_gamma=cfg.ssm_spec_gamma,
            ssm_token_center=getattr(cfg, "ssm_token_center", 0.0),
            ssm_scan_residual_scale=getattr(cfg, "ssm_scan_residual_scale", 1.0),
            ssm_readout=getattr(cfg, "ssm_readout", "state"),
            ssm_readout_init_std=getattr(cfg, "ssm_readout_init_std", 0.0),
        )
        # —— 共享主干（§2.8 共享 E）：图文复用同一条 trunk，薄接口每模态一份 ——
        if cfg.share_trunk:
            trunk_kwargs = dict(
                backbone=(getattr(cfg, "trunk_backbone", "") or cfg.encoder),
                dim=cfg.dim, heads=cfg.heads,
                depth=cfg.core_depth, mlp_ratio=cfg.mlp_ratio,
                attn_layers=cfg.core_attn_layers,
                grad_checkpoint=cfg.grad_checkpoint,             **ssm_kw,
                attn_norm_position=getattr(cfg, "relation_norm_position", "pre"),
                norm_kind=str(getattr(cfg, "core_norm_kind", "layernorm")),
                ema_blocks=int(getattr(cfg, "core_ema_blocks", 0) or 0),
                qk_norm=bool(getattr(cfg, "core_qk_norm", False)),
            )
            self.shared_online = build_backbone(**trunk_kwargs)
            self.shared_target = build_backbone(**trunk_kwargs)
        else:
            self.shared_online = None
            self.shared_target = None

        # —— DEV §2.2.202：自适应坐标帧（默认 off，不创建模块）——
        _af_mode = str(getattr(cfg, "adaptive_frame", "off") or "off")
        _af_on = _af_mode != "off"
        _af_k = int(getattr(cfg, "adaptive_frame_k", 0) or 0)
        if _af_k == 0:
            _af_k = int(getattr(cfg, "pooled_protect_rank", 0) or 96)
        self.adaptive_frame_estimator = None
        self.adaptive_queue_image = None
        self.adaptive_queue_text = None
        if _af_on:
            from .optin.adaptive_frame import AdaptiveFrameEstimator, CoordinateFrameAdapter
            _af_kw = dict(
                dim=int(cfg.dim), hidden_dim=int(cfg.hidden_dim or cfg.dim),
                k=_af_k, mode=_af_mode,
                center=bool(getattr(cfg, "adaptive_frame_center", True)),
                track_stats=True,
                center_momentum=float(getattr(cfg, "adaptive_frame_momentum", 0.02)),
                sync_readout=bool(getattr(cfg, "adaptive_frame_sync_readout", False)))
            self._adaptive_factories = {
                "image": lambda: CoordinateFrameAdapter(**_af_kw),
                "text": lambda: CoordinateFrameAdapter(**_af_kw)}
            if _af_mode in ("ridge", "cca"):
                self.adaptive_frame_estimator = AdaptiveFrameEstimator(
                    int(cfg.dim), _af_k, _af_mode,
                    lam=float(getattr(cfg, "adaptive_frame_lam", 1e-2)),
                    decay=float(getattr(cfg, "adaptive_frame_decay", 1.0)),
                    refresh_every=int(getattr(cfg, "adaptive_frame_refresh", 25)),
                    min_rows=int(getattr(cfg, "adaptive_frame_min_rows", 64)))
            if _af_mode == "learnable":
                from .sample_contrast import SampleQueue
                _qsize = int(getattr(cfg, "adaptive_frame_queue_size", 256))
                self.adaptive_queue_image = SampleQueue(_qsize, _af_k)
                self.adaptive_queue_text = SampleQueue(_qsize, _af_k)
        else:
            self._adaptive_factories = None
            self._adaptive_sync_enabled = False

        def _af_arg(modality: str):
            return self._adaptive_factories[modality]() if _af_on else None

        # —— 编码（在线，接收梯度）——
        self.image_online = ImageEncoder(
            cfg.image_size, cfg.patch_size, cfg.image_channels, cfg.dim,
            cfg.heads, cfg.depth, cfg.mlp_ratio,
            hidden_dim=cfg.hidden_dim, backbone=cfg.encoder, attn_layers=cfg.attn_layers,
            frontend_depth=cfg.frontend_depth, core_depth=cfg.core_depth,
            core_attn_layers=cfg.core_attn_layers,
            core_norm_position=getattr(cfg, "relation_norm_position", "pre"),
            image_frontend=cfg.image_frontend, siglip2_model=cfg.siglip2_model,
            freeze_vision=cfg.freeze_vision,
            frontend_z_bypass=(bool(getattr(cfg, "frontend_z_bypass", False))
                               and str(getattr(cfg, "frontend_z_bypass_source",
                                              "frontend")) != "tower"),
            grad_checkpoint=cfg.grad_checkpoint, shared_encoder=self.shared_online,
            core_backbone=str(getattr(cfg, "trunk_backbone", "") or ""),
            core_norm_kind=str(getattr(cfg, "core_norm_kind", "layernorm")),
            core_ema_blocks=int(getattr(cfg, "core_ema_blocks", 0) or 0),
            core_qk_norm=bool(getattr(cfg, "core_qk_norm", False)),
            image_connector_token_adapter_rank=int(
                getattr(cfg, "image_connector_token_adapter_rank", 0) or 0),
            gauge_position=str(getattr(cfg, "image_gauge_fix_position", "post_core")),
            pooled_protect_rank=int(getattr(cfg, "pooled_protect_rank", 0) or 0),
            pooled_protect_basis=str(getattr(cfg, "pooled_protect_basis", "") or ""),
            pooled_protect_mode=str(getattr(cfg, "pooled_protect_mode", "head") or "head"),
            adaptive_frame=_af_arg("image"),
            z_output_center=bool(getattr(cfg, "z_output_center", False)),
            z_output_center_window=int(getattr(cfg, "z_output_center_window", 200)),
            semantic_pool_token=bool(getattr(cfg, "semantic_pool_token", False)),
            semantic_pool_stopgrad_non_rta=bool(getattr(
                cfg, "semantic_pool_stopgrad_non_rta", False)),
            semantic_core_residual=bool(getattr(
                cfg, "semantic_core_residual", False)),
            semantic_pool_block_split=bool(int(getattr(
                cfg, "raw_teacher_obdc_block_split_pool", 0) or 0)),
            semantic_pool_block_basis=str(getattr(
                cfg, "raw_teacher_obdc_basis", "") or ""),
            semantic_pool_block_shrink=bool(int(getattr(
                cfg, "raw_teacher_obdc_private_shrink", 0) or 0)),
            semantic_pool_block_shrink_warmup=int(getattr(
                cfg, "raw_teacher_obdc_private_shrink_warmup", 40)),
            z_mean_feature_norm=bool(getattr(cfg, "z_mean_feature_norm", False)),
            z_mean_feature_norm_eps=float(getattr(
                cfg, "z_mean_feature_norm_eps", 1e-6)),
            **ssm_kw,
        )
        self.text_online = TextEncoder(
            vocab_size, length, cfg.dim, cfg.heads, cfg.depth, cfg.mlp_ratio,
            hidden_dim=cfg.hidden_dim, backbone=cfg.encoder, attn_layers=cfg.attn_layers,
            frontend_depth=cfg.frontend_depth, core_depth=cfg.core_depth,
            core_attn_layers=cfg.core_attn_layers,
            core_norm_position=getattr(cfg, "relation_norm_position", "pre"),
            embed_factor=cfg.embed_factor,
            text_frontend=cfg.text_frontend, siglip2_text_model=cfg.siglip2_text_model,
            freeze_text_tower=cfg.freeze_text_tower,
            native_text_no_mask=cfg.native_text_no_mask,
            text_connector_adapter_rank=int(
                getattr(cfg, "text_connector_adapter_rank", 0) or 0),
            text_connector_adapter_scale=float(
                getattr(cfg, "text_connector_adapter_scale", 1.0)),
            frontend_z_bypass_source=str(
                getattr(cfg, "frontend_z_bypass_source", "frontend")),
            text_head_input_norm=cfg.text_head_input_norm,
            text_head_norm_momentum=cfg.text_head_norm_momentum,
            text_head_residual_scale=cfg.text_head_residual_scale,
            text_head_lowrank_rank=cfg.text_head_lowrank_rank,
            text_head_dense_residual=cfg.text_head_dense_residual,
            text_head_jl_seed=cfg.text_head_jl_seed,
            frontend_z_bypass=bool(getattr(cfg, "frontend_z_bypass", False)),
            pooled_protect_rank=int(getattr(cfg, "pooled_protect_rank", 0) or 0),
            pooled_protect_basis=str(getattr(cfg, "pooled_protect_basis", "") or ""),
            pooled_protect_mode=str(getattr(cfg, "pooled_protect_mode", "head") or "head"),
            adaptive_frame=_af_arg("text"),
            z_output_center=bool(getattr(cfg, "z_output_center", False)),
            z_output_center_window=int(getattr(cfg, "z_output_center_window", 200)),
            semantic_pool_token=bool(getattr(cfg, "semantic_pool_token", False)),
            semantic_pool_stopgrad_non_rta=bool(getattr(
                cfg, "semantic_pool_stopgrad_non_rta", False)),
            semantic_core_residual=bool(getattr(
                cfg, "semantic_core_residual", False)),
            semantic_pool_block_split=bool(int(getattr(
                cfg, "raw_teacher_obdc_block_split_pool", 0) or 0)),
            semantic_pool_block_basis=str(getattr(
                cfg, "raw_teacher_obdc_basis", "") or ""),
            semantic_pool_block_shrink=bool(int(getattr(
                cfg, "raw_teacher_obdc_private_shrink", 0) or 0)),
            semantic_pool_block_shrink_warmup=int(getattr(
                cfg, "raw_teacher_obdc_private_shrink_warmup", 40)),
            z_mean_feature_norm=bool(getattr(cfg, "z_mean_feature_norm", False)),
            z_mean_feature_norm_eps=float(getattr(
                cfg, "z_mean_feature_norm_eps", 1e-6)),
            grad_checkpoint=cfg.grad_checkpoint, shared_encoder=self.shared_online,
            core_backbone=str(getattr(cfg, "trunk_backbone", "") or ""),
            core_norm_kind=str(getattr(cfg, "core_norm_kind", "layernorm")),
            core_ema_blocks=int(getattr(cfg, "core_ema_blocks", 0) or 0),
            core_qk_norm=bool(getattr(cfg, "core_qk_norm", False)),
            **ssm_kw,
        )
        _proj_kind = str(getattr(cfg, "frontend_proj_kind", "mlp"))
        if _proj_kind not in ("mlp", "linear_iso"):
            raise ValueError("frontend_proj_kind 只支持 mlp|linear_iso")
        if _proj_kind == "linear_iso":
            _seed = int(getattr(cfg, "frontend_proj_seed", 20261211))
            _share = bool(getattr(cfg, "share_frontend_proj", False))
            self._apply_frontend_proj_kind(self.image_online, _seed)
            self._apply_frontend_proj_kind(self.text_online, _seed if _share else _seed + 1)
        # 共享冻结前端投影（默认关闭）：image/text 的 SigLIP patch_embed.proj
        # 若是两个独立随机 MLP，各自可旋转教师空间，原生跨模态对齐会在进入
        # 共享 core 前被破坏；共享同一投影对象是归纳偏置，不保证保距/保序。
        if getattr(cfg, "share_frontend_proj", False):
            if cfg.image_frontend != "siglip2" or cfg.text_frontend != "siglip2_text":
                raise ValueError("share_frontend_proj 要求 SigLIP2 image/text 前端")
            img_proj = getattr(self.image_online.patch_embed, "proj", None)
            txt_proj = getattr(self.text_online.patch_embed, "proj", None)
            if img_proj is None or txt_proj is None:
                raise ValueError("share_frontend_proj 需要两个前端都有 patch_embed.proj")

            def _proj_dims(p):
                if isinstance(p, nn.Linear):
                    return int(p.in_features), int(p.out_features)
                return int(p[0].in_features), int(p[-1].out_features)

            if _proj_dims(img_proj) != _proj_dims(txt_proj):
                raise ValueError("image/text 前端投影维度不一致，不能共享")
            self.text_online.patch_embed.proj = img_proj
        # —— 编码（目标，EMA、stop-gradient）——
        shared_vision = (
            self.image_online.patch_embed.vision
            if cfg.image_frontend == "siglip2" and cfg.freeze_vision else None
        )
        shared_text = (
            self.text_online.patch_embed.text
            if cfg.text_frontend == "siglip2_text" and cfg.freeze_text_tower else None
        )
        if _af_on and _af_mode == "learnable":
            # 两个模态共享同一个 Uθ；text 侧只复用 Parameter，不能再次注册，
            # 否则 named_parameters 去重前会出现 non-leaf Tensor 并使 optimizer 失败。
            self.text_online.adaptive_frame.U = self.image_online.adaptive_frame.U
            self.text_online.adaptive_frame._shared_U = True
        self.image_target = ImageEncoder(
            cfg.image_size, cfg.patch_size, cfg.image_channels, cfg.dim,
            cfg.heads, cfg.depth, cfg.mlp_ratio,
            hidden_dim=cfg.hidden_dim, backbone=cfg.encoder, attn_layers=cfg.attn_layers,
            frontend_depth=cfg.frontend_depth, core_depth=cfg.core_depth,
            core_attn_layers=cfg.core_attn_layers,
            core_norm_position=getattr(cfg, "relation_norm_position", "pre"),
            image_frontend=cfg.image_frontend, siglip2_model=cfg.siglip2_model,
            freeze_vision=cfg.freeze_vision,
            frontend_z_bypass=(bool(getattr(cfg, "frontend_z_bypass", False))
                               and str(getattr(cfg, "frontend_z_bypass_source",
                                              "frontend")) != "tower"),
            grad_checkpoint=cfg.grad_checkpoint, shared_encoder=self.shared_target,
            shared_vision=shared_vision,
            core_backbone=str(getattr(cfg, "trunk_backbone", "") or ""),
            core_norm_kind=str(getattr(cfg, "core_norm_kind", "layernorm")),
            core_ema_blocks=int(getattr(cfg, "core_ema_blocks", 0) or 0),
            core_qk_norm=bool(getattr(cfg, "core_qk_norm", False)),
            image_connector_token_adapter_rank=int(
                getattr(cfg, "image_connector_token_adapter_rank", 0) or 0),
            gauge_position=str(getattr(cfg, "image_gauge_fix_position", "post_core")),
            pooled_protect_rank=int(getattr(cfg, "pooled_protect_rank", 0) or 0),
            pooled_protect_basis=str(getattr(cfg, "pooled_protect_basis", "") or ""),
            pooled_protect_mode=str(getattr(cfg, "pooled_protect_mode", "head") or "head"),
            adaptive_frame=_af_arg("image"),
            z_output_center=(bool(getattr(cfg, "z_output_center", False))
                             and not bool(getattr(cfg, "semantic_pool_token", False))),
            z_output_center_window=int(getattr(cfg, "z_output_center_window", 200)),
            z_mean_feature_norm=bool(getattr(cfg, "z_mean_feature_norm", False)),
            z_mean_feature_norm_eps=float(getattr(
                cfg, "z_mean_feature_norm_eps", 1e-6)),
            **ssm_kw,
        )
        self.text_target = TextEncoder(
            vocab_size, length, cfg.dim, cfg.heads, cfg.depth, cfg.mlp_ratio,
            hidden_dim=cfg.hidden_dim, backbone=cfg.encoder, attn_layers=cfg.attn_layers,
            frontend_depth=cfg.frontend_depth, core_depth=cfg.core_depth,
            core_attn_layers=cfg.core_attn_layers,
            core_norm_position=getattr(cfg, "relation_norm_position", "pre"),
            embed_factor=cfg.embed_factor,
            text_frontend=cfg.text_frontend, siglip2_text_model=cfg.siglip2_text_model,
            freeze_text_tower=cfg.freeze_text_tower, shared_text_tower=shared_text,
            # C57：只改变在线学生的原生塔 mask；target/anchor 默认继续提供
            # masked-valid JEPA 目标、Gram 锚和 C42/C43/C46 教师。
            # DEV §2.2.152：`native_text_no_mask_target=1` 时 target 同步 no-mask，
            # 与 online 构成协议一致（平方损失下不一致会把协议差方向压到中点）。
            native_text_no_mask=bool(
                getattr(cfg, "native_text_no_mask_target", False)),
            text_connector_adapter_rank=int(
                getattr(cfg, "text_connector_adapter_rank", 0) or 0),
            text_connector_adapter_scale=float(
                getattr(cfg, "text_connector_adapter_scale", 1.0)),
            frontend_z_bypass_source=str(
                getattr(cfg, "frontend_z_bypass_source", "frontend")),
            text_head_input_norm=cfg.text_head_input_norm,
            text_head_norm_momentum=cfg.text_head_norm_momentum,
            text_head_residual_scale=cfg.text_head_residual_scale,
            text_head_lowrank_rank=cfg.text_head_lowrank_rank,
            text_head_dense_residual=cfg.text_head_dense_residual,
            text_head_jl_seed=cfg.text_head_jl_seed,
            frontend_z_bypass=bool(getattr(cfg, "frontend_z_bypass", False)),
            pooled_protect_rank=int(getattr(cfg, "pooled_protect_rank", 0) or 0),
            pooled_protect_basis=str(getattr(cfg, "pooled_protect_basis", "") or ""),
            pooled_protect_mode=str(getattr(cfg, "pooled_protect_mode", "head") or "head"),
            adaptive_frame=_af_arg("text"),
            z_output_center=(bool(getattr(cfg, "z_output_center", False))
                             and not bool(getattr(cfg, "semantic_pool_token", False))),
            z_output_center_window=int(getattr(cfg, "z_output_center_window", 200)),
            z_mean_feature_norm=bool(getattr(cfg, "z_mean_feature_norm", False)),
            z_mean_feature_norm_eps=float(getattr(
                cfg, "z_mean_feature_norm_eps", 1e-6)),
            grad_checkpoint=cfg.grad_checkpoint, shared_encoder=self.shared_target,
            core_backbone=str(getattr(cfg, "trunk_backbone", "") or ""),
            core_norm_kind=str(getattr(cfg, "core_norm_kind", "layernorm")),
            core_ema_blocks=int(getattr(cfg, "core_ema_blocks", 0) or 0),
            core_qk_norm=bool(getattr(cfg, "core_qk_norm", False)),
            **ssm_kw,
        )
        if _proj_kind == "linear_iso":
            # target 前端也换成同形 Linear，随后从 online 复制权重；否则
            # load_state_dict 会因 MLP/Linear 形状不匹配失败。
            self._apply_frontend_proj_kind(self.image_target, _seed)
            self._apply_frontend_proj_kind(
                self.text_target, _seed if _share else _seed + 1)
        _img_online_sd = self.image_online.state_dict()
        if getattr(self.image_target, "semantic_pool", None) is None:
            _img_online_sd = {k: v for k, v in _img_online_sd.items()
                              if not k.startswith("semantic_pool.")}
        if getattr(self.image_target, "semantic_core_residual", None) is None:
            _img_online_sd = {k: v for k, v in _img_online_sd.items()
                              if not k.startswith("semantic_core_residual.")}
        if not getattr(self.image_target, "z_output_center", False):
            _img_online_sd = {k: v for k, v in _img_online_sd.items()
                              if k not in ("z_out_mean", "z_out_mean_count")}
        self.image_target.load_state_dict(normalize_state_dict_keys(_img_online_sd))
        _txt_online_sd = self.text_online.state_dict()
        if getattr(self.text_target, "semantic_pool", None) is None:
            _txt_online_sd = {k: v for k, v in _txt_online_sd.items()
                              if not k.startswith("semantic_pool.")}
        if getattr(self.text_target, "semantic_core_residual", None) is None:
            _txt_online_sd = {k: v for k, v in _txt_online_sd.items()
                              if not k.startswith("semantic_core_residual.")}
        if not getattr(self.text_target, "z_output_center", False):
            _txt_online_sd = {k: v for k, v in _txt_online_sd.items()
                              if k not in ("z_out_mean", "z_out_mean_count")}
        self.text_target.load_state_dict(normalize_state_dict_keys(_txt_online_sd))
        # §2.2.106 谱带地板：模型前向（eval 也生效），在线与 EMA target 同步；
        # 不新增参数/buffer，关闭时逐位旧行为。
        _floor_rel = float(getattr(cfg, "token_spectral_floor_rel", 0.0) or 0.0)
        if _floor_rel > 0.0:
            self.image_online.spectral_floor_rel = _floor_rel
            self.image_target.spectral_floor_rel = _floor_rel
        # DEV (10p) 图像侧 gauge fix：R0=polar(XcᵀYc)，ramp 后写到两个图像编码器。
        # 默认关：不建属性、不进 state_dict，逐位旧路径。
        if bool(getattr(cfg, "image_gauge_fix", False)):
            import numpy as np
            _frame = str(getattr(cfg, "image_gauge_fix_init_frame", "") or "")
            if not _frame:
                raise ValueError(
                    "image_gauge_fix 需要 image_gauge_fix_init_frame（配对 npz）")
            with np.load(_frame) as _blob:
                _zi = torch.from_numpy(_blob["image_final_mean"]).float()
                _zt = torch.from_numpy(_blob["text_final_mean"]).float()
            if _zi.size(0) != _zt.size(0) or _zi.size(1) != cfg.dim:
                raise ValueError(
                    "image_gauge_fix 帧来源形状不匹配："
                    f"{tuple(_zi.shape)} vs {tuple(_zt.shape)}，dim={cfg.dim}")
            _xc = _zi - _zi.mean(0, keepdim=True)
            _yc = _zt - _zt.mean(0, keepdim=True)
            _u, _, _vt = torch.linalg.svd(_xc.t() @ _yc, full_matrices=False)
            self._gauge_R = _u @ _vt
            self._gauge_cache = None
            self._gauge_rows = {"image": [], "text": []}
            # 默认写全量帧：训练 forward 会按 step 覆盖成 ramp 值；导出/评估直接调用
            # image_online 时（不经 model.forward）必须已经是全量帧。
            self._apply_gauge_frame(None)
        # C18：只冻结在线模态的输入嵌入/投影、位置表和 frontend 块；head 与
        # shared/独立 core 仍可训练。必须在 anchor deepcopy 前执行，使锚保持同值。
        self._frozen_online_frontends = []
        self._c18_frozen_param_ids = set()
        for mod_name, enabled in (("text", cfg.freeze_frontend_txt),
                                  ("image", cfg.freeze_frontend_img)):
            if not enabled:
                continue
            encoder = getattr(self, f"{mod_name}_online")
            modules = [encoder.frontend]
            if getattr(encoder, "patch_embed", None) is not None:
                modules.append(encoder.patch_embed)
            if getattr(encoder, "embedding", None) is not None:
                modules.append(encoder.embedding)
            if getattr(encoder, "pos_embed", None) is not None:
                encoder.pos_embed.requires_grad_(False)
            if mod_name == "text" and getattr(encoder, "embed_proj", None) is not None:
                modules.append(encoder.embed_proj)
            for module in modules:
                for p in module.parameters():
                    p.requires_grad_(False)
                    self._c18_frozen_param_ids.add(id(p))
            if getattr(cfg, f"train_native_connector_{'txt' if mod_name == 'text' else 'img'}", False):
                connector = getattr(getattr(encoder, "patch_embed", None), "proj", None)
                if connector is None:
                    raise ValueError(
                        f"train_native_connector_{mod_name}=1 需要 SigLIP patch_embed.proj")
                # 只恢复随机原生连接器；冻结塔本体、frontend 块、位置和其他嵌入仍冻结。
                for p in connector.parameters():
                    p.requires_grad_(True)
                    self._c18_frozen_param_ids.discard(id(p))
            if getattr(encoder, "pos_embed", None) is not None:
                self._c18_frozen_param_ids.add(id(encoder.pos_embed))
            self._frozen_online_frontends.append(mod_name)

        # DEV §2.2.142（TCA）：冻结 frontend 时豁免文本 connector 的低秩旁路，
        # 只训练 A/B；B 零初始化使开启时逐位复现冻结 connector 输出。
        if (cfg.freeze_frontend_txt
                and int(getattr(cfg, "text_connector_adapter_rank", 0) or 0) > 0):
            _tca_front = getattr(self.text_online, "patch_embed", None)
            for _tca_name in ("adapter_a", "adapter_b"):
                _tca_mod = getattr(_tca_front, _tca_name, None)
                if _tca_mod is None:
                    continue
                for _p in _tca_mod.parameters():
                    _p.requires_grad_(True)
                    self._c18_frozen_param_ids.discard(id(_p))

        # C195：固定 JL 头对照只冻结在线文本 head；target/anchor 仍冻结。
        if cfg.freeze_text_head:
            for p in self.text_online.head.parameters():
                p.requires_grad_(False)
                self._c18_frozen_param_ids.add(id(p))

        # C304：稠密残差头没有 head.weight，极坐标回拉只支持普通 2D Linear。
        if bool(getattr(cfg, "text_head_dense_residual", False)) and bool(
                getattr(cfg, "text_head_polar_retract", False)):
            raise ValueError(
                "text_head_dense_residual 与 text_head_polar_retract 不能同时使用")

        # 目标编码器（含 share_trunk 时的共享目标主干）全部冻结：只被 EMA 更新、仅在
        # no_grad 下前向。冻结 shared_target 还避免 DDP 因「requires_grad 但无梯度」报错。
        target_modules = [self.image_target, self.text_target]
        if self.shared_target is not None:
            target_modules.append(self.shared_target)
        for module in target_modules:
            for p in module.parameters():
                p.requires_grad_(False)
        if _af_on:
            for _enc in (self.image_online, self.text_online,
                         self.image_target, self.text_target):
                _enc.adaptive_frame._rebuild_left_inv()
            if bool(getattr(cfg, "adaptive_frame_sync_readout", False)):
                for _enc in (self.image_online, self.text_online):
                    _enc.adaptive_frame.initialize_readout(_enc.head)
                # 构造时 target 与 online 同权；C/c 也必须一致。
                self.image_target.adaptive_frame.copy_runtime_from(
                    self.image_online.adaptive_frame, self.image_target.head)
                self.text_target.adaptive_frame.copy_runtime_from(
                    self.text_online.adaptive_frame, self.text_target.head)
        if _af_on and _af_mode == "dual":
            _lam0 = float(getattr(cfg, "adaptive_frame_dual_lambda0", 1.0))
            for enc in (self.image_online, self.text_online,
                        self.image_target, self.text_target):
                enc.adaptive_frame.dual_lambda.fill_(_lam0)
        if _af_on and _af_mode == "learnable":
            # 只有 Uθ 由自适应 InfoNCE 训练；主干损失对它 stop-grad。
            for enc in (self.image_target, self.text_target):
                enc.adaptive_frame.U.requires_grad_(False)

        # —— 冻结初始化锚点 f₀（Human-JEPA / SALT，§2.2.4(d) + DINOv3 Gram teacher）——
        # 在线编码器的冻结副本：永不 EMA 更新，为逐 token Gram-anchoring 提供不漂移的
        # 锚定目标，切断「在线塌缩 → EMA 目标跟塌缩 → 锚点失守」。
        if cfg.anchor_frozen:
            if shared_vision is not None:
                # deepcopy 前暂时摘下常量视觉塔，避免复制第三份预训练权重。
                online_vision = self.image_online.patch_embed.vision
                self.image_online.patch_embed.vision = None
                self.anchor_image = copy.deepcopy(self.image_online)
                self.image_online.patch_embed.vision = online_vision
                self.anchor_image.patch_embed.vision = online_vision
            else:
                self.anchor_image = copy.deepcopy(self.image_online)
            if shared_text is not None:
                online_text = self.text_online.patch_embed.text
                self.text_online.patch_embed.text = None
                self.anchor_text = copy.deepcopy(self.text_online)
                self.text_online.patch_embed.text = online_text
                self.anchor_text.patch_embed.text = online_text
            else:
                self.anchor_text = copy.deepcopy(self.text_online)
            if cfg.text_frontend == "siglip2_text":
                # deepcopy 继承 online 的标志；锚点默认保持 masked-valid（旧行为）。
                # DEV §2.2.152：`native_text_no_mask_target=1` 时锚点随 target 同步
                # no-mask，使 online/target/anchor/NP 教师协议一致。
                self.anchor_text.patch_embed.native_no_mask = bool(
                    getattr(cfg, "native_text_no_mask_target", False))
            if cfg.share_trunk:
                # deepcopy 会各自复制一份 trunk；文本锚点复用图像锚点的主干，避免重复两份。
                self.anchor_text.core = self.anchor_image.core
            _sem_pool_on = bool(getattr(cfg, "semantic_pool_token", False))
            for m in (self.anchor_image, self.anchor_text):
                if getattr(m, "semantic_pool", None) is not None:
                    # §2.2.227：anchor 是旧残差几何锚，不携带在线 SAP 语义均值通道。
                    m.semantic_pool = None
                if getattr(m, "semantic_core_residual", None) is not None:
                    # §2.2.287 CORE-MS：anchor 不携带 W_m，保持旧残差几何锚。
                    m.semantic_core_residual = None
                if _sem_pool_on:
                    # C746 §2.2.243：anchor 保持 C696 旧残差行为，不随 online 语义均值平移。
                    m.z_output_center = False
                    m.z_output_mean_self_update = False
                    m._buffers.pop("z_out_mean", None)
                    m._buffers.pop("z_out_mean_count", None)
                for p in m.parameters():
                    p.requires_grad_(False)
                # §2.2.217 B1：冻结 anchor 用自身 raw token 更新自己的 μ（不随 online 训练漂移）。
                m.z_output_mean_self_update = (bool(getattr(cfg, "z_output_center", False))
                                               and not _sem_pool_on)
        else:
            self.anchor_image = None
            self.anchor_text = None

        # —— W3：图文共享的逐位置 Z-JEPA 预测器 ——
        _jepa_kind = str(getattr(cfg, "jepa_loss_kind", "cosine"))
        _jepa_unc = (_jepa_kind == "uncertainty")
        _jepa_unc_cfg = _jepa_kind in ("uncertainty", "uncertainty_feedback")
        if _jepa_unc_cfg:
            _unc_prior = float(getattr(cfg, "jepa_uncertainty_prior", 0.25))
            _unc_smax = float(getattr(cfg, "jepa_uncertainty_s_max", 4.0))
            if not (_unc_prior > 0.0 and _unc_prior < float("inf")):
                raise ValueError("jepa_uncertainty_prior 必须为有限正数")
            if not (_unc_smax > 0.0 and _unc_smax <= 50.0):
                raise ValueError("jepa_uncertainty_s_max 必须在 (0, 50]")
        self.predictor = LatentPredictor(
            cfg.dim, cfg.mlp_ratio, uncertainty_head=_jepa_unc,
            uncertainty_init_bias=float(getattr(
                cfg, "jepa_uncertainty_init_bias", 8.0)))
        # —— P1：样本级对比头与 B=1 FIFO 队列（math/active.md §2.2.18；默认关闭）——
        # 只读 masked pooled Z，不接回 decoder/reader；队列是历史 replay 统计。
        self.sample_contrast = None
        self.sample_pool = None
        self.sample_queue_image = None
        self.sample_queue_text = None
        _sc_w = float(getattr(cfg, "sample_contrast_weight", 0.0) or 0.0)
        _sa_w = float(getattr(cfg, "sample_anticollapse_weight", 0.0) or 0.0)
        if _sc_w > 0.0 or _sa_w > 0.0:
            from .sample_contrast import SampleContrastiveHead, SampleQueue
            _key_source = str(getattr(cfg, "sample_contrast_key_source", "online"))
            if _key_source not in ("online", "target"):
                raise ValueError("sample_contrast_key_source 只支持 online|target")
            if _key_source == "target" and _sa_w > 0.0:
                raise ValueError(
                    "sample_contrast_key_source=target 暂不与 sample_anticollapse_weight 混用；"
                    "anti 需要 online 行，请先置 0")
            if _sc_w > 0.0:
                self.sample_contrast = SampleContrastiveHead(
                    cfg.dim, int(getattr(cfg, "sample_contrast_proj_dim", 128)),
                    shared=bool(getattr(cfg, "sample_contrast_shared", False)),
                    kind=str(getattr(cfg, "sample_contrast_head_kind", "mlp")))
                if bool(getattr(cfg, "sample_contrast_freeze_head", False)):
                    # §2.2.119.7/§2.2.119.8：冻结共享读出。config 已保证
                    # shared+linear+proj_dim<=dim；r<d 是子空间限制读出（保护
                    # S^⊥ 私有内容），r=d 是全空间度量读出；这里 fail-closed 校验满秩。
                    from .sample_contrast import init_log_spectrum_
                    _w0 = self.sample_contrast.shared_proj.net.weight
                    _gen = torch.Generator(device="cpu").manual_seed(
                        int(getattr(cfg, "sample_contrast_head_seed", 20261215)))
                    init_log_spectrum_(
                        _w0, float(getattr(cfg, "sample_contrast_head_condition", 10.0)),
                        _gen)
                    self.sample_contrast.requires_grad_(False)
                    with torch.no_grad():
                        _rank = int(torch.linalg.matrix_rank(_w0.detach().float()))
                        _r = int(_w0.size(0))
                    if _rank != _r:
                        raise ValueError(
                            "sample_contrast_freeze_head 的 W_0 不满秩："
                            f"rank={_rank}/{_r}，ker 方向无法定帧"
                            "（见 math/dev.md §2.2.119.8）")
            self.sample_pool = (
                build_sample_pool(cfg, cfg.dim) if _sc_w > 0.0 else None)
            _qsize = int(getattr(cfg, "sample_contrast_queue_size", 1024))
            self.sample_queue_image = SampleQueue(_qsize, cfg.dim)
            self.sample_queue_text = SampleQueue(_qsize, cfg.dim)
        # §2.2.52：共享槽读出（默认关闭）。同一组 K 个共享 query 作用于图像/
        # 文本 token；队列保存历史 `[K,d]` 槽行，供槽级 InfoNCE 负例与统计。
        self.sample_slot_queue_image = None
        self.sample_slot_queue_text = None
        self._sample_slot_pending = {"image": [], "text": []}
        _slot_w = float(getattr(cfg, "sample_pool_slot_weight", 0.0) or 0.0)
        if _slot_w > 0.0:
            from .sample_contrast import SampleSlotQueue
            _slot_q = int(getattr(cfg, "sample_pool_slot_queue", 256))
            _slot_k = int(getattr(cfg, "sample_pool_num_queries", 4))
            self.sample_slot_queue_image = SampleSlotQueue(
                _slot_q, _slot_k, cfg.dim)
            self.sample_slot_queue_text = SampleSlotQueue(
                _slot_q, _slot_k, cfg.dim)
        # 条件样本记忆（默认关闭）：fresh/hard/stats 三层；只有显式启用才创建。
        self.conditional_memory = None
        if bool(getattr(cfg, "conditional_memory_enable", False)):
            from .optin.conditional_memory import ConditionalSampleMemory
            self.conditional_memory = ConditionalSampleMemory(
                cfg.dim,
                fresh_size=int(getattr(cfg, "conditional_memory_fresh_size", 256)),
                hard_size=int(getattr(cfg, "conditional_memory_hard_size", 128)),
                stats_size=int(getattr(cfg, "conditional_memory_stats_size", 256)),
                hard_tau=float(getattr(cfg, "conditional_memory_hard_tau", 0.9)),
                hard_max_age=int(getattr(cfg, "conditional_memory_hard_max_age", 512)),
                hard_max_per_cluster=int(getattr(
                    cfg, "conditional_memory_hard_max_per_cluster", 32)),
                min_count=int(getattr(cfg, "conditional_memory_min_count", 2)),
                cf_size=int(getattr(cfg, "conditional_memory_cf_size", 128)),
                cf_tau=float(getattr(cfg, "conditional_memory_cf_tau", 0.8)),
                cf_max_age=int(getattr(cfg, "conditional_memory_cf_max_age", 512)),
                cf_max_per_cluster=int(getattr(
                    cfg, "conditional_memory_cf_max_per_cluster", 32)),
                cf_min_count=int(getattr(cfg, "conditional_memory_cf_min_count", 2)),
                teacher_audit_enable=bool(getattr(cfg, "teacher_audit_enable", False)),
                teacher_anchor_size=int(getattr(
                    cfg, "teacher_audit_anchor_size", 128)),
                teacher_audit_size=int(getattr(
                    cfg, "teacher_audit_audit_size", 128)),
                teacher_tau_agree=float(getattr(
                    cfg, "teacher_audit_tau_agree", 0.9)),
                teacher_tau_disagree=float(getattr(
                    cfg, "teacher_audit_tau_disagree", 0.5)),
                teacher_fn_tau=float(getattr(cfg, "teacher_audit_fn_tau", 0.9)),
                teacher_audit_max_age=int(getattr(
                    cfg, "teacher_audit_max_age", 512)),
                teacher_audit_max_per_cluster=int(getattr(
                    cfg, "teacher_audit_max_per_cluster", 32)))
        # hard-pair token-level 路由：token 级 replay 只存源图像 Z，默认关闭。
        self.hard_pair_token_bank = None
        if bool(getattr(cfg, "hard_pair_token_enable", False)):
            from .optin.conditional_memory import HardPairTokenBank
            self.hard_pair_token_bank = HardPairTokenBank(
                int(getattr(cfg, "hard_pair_token_capacity", 16)),
                cfg.dim, int(cfg.n_patches))
        self._hard_pair_pending = {
            "tokens": [], "valid": [], "keys": [], "teacher": []}
        # 对称 image→text token 路由：token 级 replay 存源文本 Z，默认关闭。
        self.hard_pair_text_token_bank = None
        if bool(getattr(cfg, "hard_pair_text_token_enable", False)):
            from .optin.conditional_memory import HardPairTokenBank
            self.hard_pair_text_token_bank = HardPairTokenBank(
                int(getattr(cfg, "hard_pair_text_token_capacity", 16)),
                cfg.dim, int(cfg.text_max_len))
        self._hard_pair_text_pending = {
            "tokens": [], "valid": [], "keys": [], "teacher": []}
        # §2.2.36：教师键控样本级对比（默认关闭）。key 是冻结教师 g（dim），
        # query 均值队列只存投影后的当前 query（dim），用于 B=1 去共模。
        self.teacher_key_head = None
        self.token_readout_image = None
        self.token_readout_text = None
        self.teacher_key_queue_image = None
        self.teacher_key_queue_text = None
        self.teacher_key_q_queue_image = None
        self.teacher_key_q_queue_text = None
        _tk_w = float(getattr(cfg, "teacher_key_contrast_weight", 0.0) or 0.0)
        _tk_src = str(getattr(cfg, "teacher_key_query_source", "content"))
        if _tk_w > 0.0:
            from .sample_contrast import (
                SampleContrastiveHead, SampleQueue, TokenIdentityReadout)
            if _tk_src == "tokens":
                _vis = getattr(self.image_target.patch_embed, "vision", None)
                _txt_tower = getattr(self.text_target.patch_embed, "text", None)
                _D_i = int(getattr(getattr(_vis, "config", None), "hidden_size", cfg.dim))
                _D_t = int(getattr(getattr(_txt_tower, "config", None), "hidden_size", cfg.dim))
                self.token_readout_image = TokenIdentityReadout(_D_i, cfg.dim)
                self.token_readout_text = TokenIdentityReadout(_D_t, cfg.dim)
            else:
                self.teacher_key_head = SampleContrastiveHead(
                    cfg.dim, cfg.dim,
                    shared=bool(getattr(cfg, "teacher_key_contrast_shared", True)),
                    kind=str(getattr(cfg, "teacher_key_contrast_kind", "linear")))
            _tk_q = int(getattr(cfg, "teacher_key_contrast_queue", 256))
            self.teacher_key_queue_image = SampleQueue(_tk_q, cfg.dim)
            self.teacher_key_queue_text = SampleQueue(_tk_q, cfg.dim)
            self.teacher_key_q_queue_image = SampleQueue(_tk_q, cfg.dim)
            self.teacher_key_q_queue_text = SampleQueue(_tk_q, cfg.dim)
        self._teacher_key_pending = {
            "g_image": [], "g_text": [], "q_image": [], "q_text": []}
        # §2.2.50：cross-pred pooled 残差目标的 FIFO target 均值；只跨 step 累积。
        self.cross_pred_pool_queue_image = None
        self.cross_pred_pool_queue_text = None
        self._cross_pred_pool_pending = {"image": [], "text": []}
        if float(getattr(cfg, "cross_pred_pool_residual_weight", 0.0) or 0.0) > 0.0:
            from .sample_contrast import SampleQueue
            _cpr_q = int(getattr(cfg, "cross_pred_pool_queue", 256))
            self.cross_pred_pool_queue_image = SampleQueue(_cpr_q, cfg.dim)
            self.cross_pred_pool_queue_text = SampleQueue(_cpr_q, cfg.dim)
        self._teacher_audit_pending = {
            "teacher_image": [], "teacher_text": [],
            "student_image": [], "student_text": []}
        # §2.2.36 4f / §2.2.38：P0 冻结教师 pooled 特征 + 可学习 projection + B=1 bank。
        # 只训 projection 头，不回传 encoder；队列保存原始教师特征，按当前头重投影。
        self.frozen_bank_head = None
        self.frozen_bank_queue_image = None
        self.frozen_bank_queue_text = None
        _fb_w = float(getattr(cfg, "frozen_bank_weight", 0.0) or 0.0)
        if _fb_w > 0.0:
            from .sample_contrast import SampleContrastiveHead, SampleQueue
            _fb_vision = getattr(self.image_target.patch_embed, "vision", None)
            _fb_h = int(getattr(getattr(_fb_vision, "config", None),
                               "hidden_size", 768))
            self.frozen_bank_head = SampleContrastiveHead(
                _fb_h, cfg.dim,
                shared=bool(getattr(cfg, "frozen_bank_shared", True)),
                kind=str(getattr(cfg, "frozen_bank_head_kind", "linear")))
            _fb_q = int(getattr(cfg, "frozen_bank_queue", 256))
            self.frozen_bank_queue_image = SampleQueue(_fb_q, _fb_h)
            self.frozen_bank_queue_text = SampleQueue(_fb_q, _fb_h)
        self._frozen_bank_pending = {"image": [], "text": []}
        # §2.2.41 C209：共享 caption 内容 token 袋头；只在显式启用时创建。
        self.caption_bow_head = None
        _bow_w = float(getattr(cfg, "caption_bow_weight", 0.0) or 0.0)
        if _bow_w > 0.0:
            _bow_vocab = int(getattr(cfg, "caption_bow_vocab_size", 0))
            if _bow_vocab < 2:
                raise ValueError("caption_bow_weight>0 需要正的 caption_bow_vocab_size")
            # Preserve the RNG stream of the base model when enabling this
            # auxiliary head; control/BoW then share downstream initialization.
            with torch.random.fork_rng():
                self.caption_bow_head = nn.Linear(cfg.dim, _bow_vocab, bias=True)
        # DEV §2.2.80：文本锚定在线概念头；只在显式启用时创建。
        self.shared_concept_head = None
        _sc_w = float(getattr(cfg, "shared_concept_weight", 0.0) or 0.0)
        _sc_tok_w = float(
            getattr(cfg, "shared_concept_token_weight", 0.0) or 0.0)
        _sc_ids = tuple(int(x) for x in
                        (getattr(cfg, "shared_concept_lexicon_ids", ()) or ()))
        if _sc_w > 0.0 or _sc_tok_w > 0.0:
            if len(_sc_ids) < 2:
                raise ValueError(
                    "shared_concept_weight/shared_concept_token_weight>0 "
                    "需要至少两个 lexicon ids")
            with torch.random.fork_rng():
                self.shared_concept_head = nn.Linear(
                    cfg.dim, len(_sc_ids), bias=False)
            self.register_buffer(
                "shared_concept_lexicon_ids",
                torch.tensor(_sc_ids, dtype=torch.long), persistent=True)
            # C315：可选冻结文本锚。文件由 dev/eval_concept_anchor_features.py
            # 的 --save-anchor-w 生成；只在显式给出路径时加载并冻结。
            _sc_anchor = str(getattr(cfg, "shared_concept_anchor_ckpt", "") or "")
            if _sc_anchor:
                _blob = torch.load(_sc_anchor, map_location="cpu", weights_only=False)
                _w = _blob["weight"] if isinstance(_blob, dict) else _blob
                _ids = tuple(int(x) for x in (_blob.get("ids", ()) if isinstance(_blob, dict) else ()))
                _tau = float(_blob.get("tau", cfg.shared_concept_tau)) if isinstance(_blob, dict) else float(cfg.shared_concept_tau)
                if _ids and _ids != _sc_ids:
                    raise ValueError("shared_concept_anchor_ckpt ids 与 lexicon ids 不一致")
                if tuple(_w.shape) != (len(_sc_ids), cfg.dim):
                    raise ValueError(
                        f"shared_concept_anchor weight 形状 {tuple(_w.shape)} != "
                        f"({len(_sc_ids)},{cfg.dim})")
                if abs(_tau - float(cfg.shared_concept_tau)) > 1e-8:
                    raise ValueError("shared_concept_anchor tau 与 cfg.shared_concept_tau 不一致")
                with torch.no_grad():
                    self.shared_concept_head.weight.copy_(
                        _w.to(dtype=self.shared_concept_head.weight.dtype))
                self.shared_concept_head.weight.requires_grad_(False)
            # DEV §2.2.89 / C331：跨 step EMA 类均值 logit 记忆。纯统计 buffer，
            # 不参与随机初始化；初值取固定偏置（若有），否则零并由首个 batch 初始化。
            _sc_bias_init = tuple(float(x) for x in
                                  (getattr(cfg, "shared_concept_logit_bias", ()) or ()))
            _sc_bias0 = (torch.tensor(_sc_bias_init, dtype=torch.float32)
                         if _sc_bias_init else torch.zeros(len(_sc_ids), dtype=torch.float32))
            if _sc_bias0.numel() != len(_sc_ids):
                raise ValueError(
                    "shared_concept_logit_bias 长度必须等于 lexicon ids 长度")
            self.register_buffer("shared_concept_bias_ema", _sc_bias0, persistent=True)
            self.register_buffer(
                "shared_concept_bias_ema_ready",
                torch.tensor([bool(_sc_bias_init)], dtype=torch.bool), persistent=True)
        # DEV §2.2.125：冻结实例码本（opt-in）。
        # A_image/A_text/ids 作为 persistent buffer 保存；keys/codes 不写入
        # checkpoint，resume 必须从同 SHA256 的外部 jepa.instance_bank/v1 重建。
        self.instance_bank = None
        _ir_w = float(getattr(cfg, "instance_retention_weight", 0.0) or 0.0)
        if _ir_w > 0.0:
            from model.optin.instance_retention import FrozenInstanceBank
            _ir_ckpt = str(getattr(cfg, "instance_retention_ckpt", "") or "")
            if not _ir_ckpt:
                raise ValueError(
                    "instance_retention_weight>0 需要 instance_retention_ckpt"
                    "（dev/build_instance_bank.py 导出的 jepa.instance_bank/v1）")
            import hashlib
            _ir_sha = hashlib.sha256()
            with open(_ir_ckpt, "rb") as _ir_file:
                for _chunk in iter(lambda: _ir_file.read(1 << 20), b""):
                    _ir_sha.update(_chunk)
            _ir_sha256 = _ir_sha.hexdigest()
            _expected_sha = str(getattr(cfg, "instance_retention_sha256", "") or "")
            if _expected_sha and _expected_sha != _ir_sha256:
                raise ValueError(
                    "instance_retention_ckpt SHA256 与 checkpoint 配置不一致："
                    f"expected {_expected_sha[:12]}, got {_ir_sha256[:12]}")
            # 新运行把实际摘要写入 cfg；resume 的 cfg 由 checkpoint 恢复。
            try:
                cfg.instance_retention_sha256 = _ir_sha256
            except Exception as exc:
                raise ValueError("cfg 无法记录 instance_retention_sha256") from exc
            _art = torch.load(_ir_ckpt, map_location="cpu", weights_only=False)
            _A_i = _art["A_image"].float()
            _A_t = _art["A_text"].float()
            _keys_ir = _art["keys"].long()
            _codes_ir = _art["codes"].float()
            if _keys_ir.ndim != 1 or _codes_ir.ndim != 2:
                raise ValueError("instance bank keys/codes 形状非法")
            if _keys_ir.numel() != _codes_ir.size(0) or _keys_ir.numel() == 0:
                raise ValueError("instance bank 行数必须与 codes 一致且非空")
            if _keys_ir.unique().numel() != _keys_ir.numel():
                raise ValueError("instance bank keys 必须唯一；caption 碰撞或图像身份重复需先处理")
            if int(getattr(cfg, "instance_retention_capacity", 256)) < 1:
                raise ValueError("instance_retention_capacity 必须 >=1（不含正例）")
            if float(getattr(cfg, "instance_retention_tau", 0.07)) <= 0.0:
                raise ValueError("instance_retention_tau 必须 >0")
            if _codes_ir.size(1) != int(cfg.dim) or not torch.isfinite(_codes_ir).all():
                raise ValueError("instance bank codes 维度不符或含非有限值")
            _ids_ir = [int(x) for x in _art["lexicon_ids"]]
            if _A_i.size(1) != int(cfg.dim) or _A_t.size(1) != int(cfg.dim):
                raise ValueError(
                    f"instance_bank 制品的 d={_A_i.size(1)} 与 cfg.dim={cfg.dim} 不符")
            if _A_i.size(0) != len(_ids_ir) or _A_t.size(0) != len(_ids_ir):
                raise ValueError("instance_bank 制品 A 的行数必须等于 lexicon 长度")
            self.register_buffer("instance_quotient_A_image", _A_i, persistent=True)
            self.register_buffer("instance_quotient_A_text", _A_t, persistent=True)
            self.register_buffer("instance_quotient_lexicon_ids",
                                 torch.tensor(_ids_ir, dtype=torch.long), persistent=True)
            self.instance_bank = FrozenInstanceBank(
                _keys_ir, _codes_ir,
                identity_kind=str(_art.get("identity_kind", "caption")))
        # DEV §2.2.109：类均值 Gram 记忆目标。只在显式权重>0 时创建。
        # 记忆 [C,d] + 计数随 checkpoint 保存；锚行复用冻结的 shared_concept_head。
        self.class_gram = None
        _cg_w = float(getattr(cfg, "class_gram_weight", 0.0) or 0.0)
        if _cg_w > 0.0:
            if self.shared_concept_head is None:
                raise ValueError(
                    "class_gram_weight>0 需要 shared_concept_weight>0"
                    "（锚行来自冻结的 shared_concept_head）")
            from model.optin.class_gram_memory import ClassGramMemory
            self.class_gram = ClassGramMemory(
                len(_sc_ids), int(cfg.dim),
                eta=float(getattr(cfg, "class_gram_eta", 0.05)),
                min_count=int(getattr(cfg, "class_gram_min_count", 2)),
                shrink=float(getattr(cfg, "class_gram_shrink", 8.0)),
                eps=float(getattr(cfg, "class_gram_eps", 1e-6)),
                spectral_balance=float(getattr(cfg, "class_gram_spectral_balance", 0.0)))
        # DEV §2.2.113：逐词角向宽度上限。只在显式权重>0 时创建；纯统计记忆，
        # 不参与随机初始化，记忆 [C,d] + 计数 + R̄ + 冻结自锚随 checkpoint 保存。
        # DEV §2.2.95 / C344：源 token → 文本 head 行的加性读出投影。
        # 只在显式权重>0 时创建；恒等初始化、fork_rng 保持其余初始化流不变。
        self.source_word_readout_proj = None
        if float(getattr(cfg, "source_word_readout_weight", 0.0) or 0.0) > 0.0:
            from .optin.source_word_readout import SourceWordReadout
            with torch.random.fork_rng():
                self.source_word_readout_proj = SourceWordReadout(cfg.dim)
            _swr_init = str(getattr(cfg, "source_word_readout_init", "") or "")
            if _swr_init:
                _blob = torch.load(_swr_init, map_location="cpu", weights_only=False)
                _w = _blob["weight"] if isinstance(_blob, dict) else _blob
                if tuple(_w.shape) != (cfg.dim, cfg.dim):
                    raise ValueError(
                        f"source_word_readout_init 形状 {tuple(_w.shape)} != "
                        f"({cfg.dim},{cfg.dim})")
                with torch.no_grad():
                    self.source_word_readout_proj.proj.weight.copy_(
                        _w.to(dtype=self.source_word_readout_proj.proj.weight.dtype))
                if bool(getattr(cfg, "source_word_readout_freeze", False)):
                    self.source_word_readout_proj.proj.weight.requires_grad_(False)
        # DEV §2.2.84 / C323：per-class EMA 残差 + FIFO 双队列 InfoNCE（默认关闭）。
        # 纯记忆状态，无随机初始化，不消耗 RNG 流；只在显式权重>0 时创建。
        self.residual_queue = None
        _rq_w = float(getattr(cfg, "residual_queue_weight", 0.0) or 0.0)
        if _rq_w > 0.0:
            _rq_ids = tuple(int(x) for x in
                            (getattr(cfg, "shared_concept_lexicon_ids", ()) or ()))
            if len(_rq_ids) < 2:
                raise ValueError(
                    "residual_queue_weight>0 需要 shared_concept_lexicon_ids"
                    " 提供 >=2 个 gold 词类")
            from .optin.residual_queue import ResidualQueueInfoNCE
            self.residual_queue = ResidualQueueInfoNCE(
                cfg.dim, len(_rq_ids),
                capacity=int(getattr(cfg, "residual_queue_capacity", 256)),
                beta=float(getattr(cfg, "residual_queue_beta", 0.05)),
                tau=float(getattr(cfg, "residual_queue_tau", 0.07)),
                uniformity_weight=float(
                    getattr(cfg, "residual_queue_uniformity_weight", 0.1)),
                lexicon_ids=_rq_ids)
        self._residual_queue_pending = []
        # DEV §2.2.93 / C341：白化跨模态谱目标 + 跨 step 协方差记忆（默认关闭）。
        # 纯统计记忆，无可训练参数、不消耗 RNG 流。
        self.cross_spectrum = None
        _cs_w = float(getattr(cfg, "cross_spectrum_weight", 0.0) or 0.0)
        if _cs_w > 0.0:
            from .optin.cross_spectrum import CrossSpectrumMemory
            self.cross_spectrum = CrossSpectrumMemory(
                cfg.dim,
                beta=float(getattr(cfg, "cross_spectrum_beta", 0.05)),
                eps_rel=float(getattr(cfg, "cross_spectrum_eps_rel", 1e-2)),
                min_rows=int(getattr(cfg, "cross_spectrum_min_rows", 4)))
        self._cross_spectrum_pending = []
        # DEV §2.2.101：无标签正交跨模态桥（默认关闭）。纯统计记忆
        # （mu/Sigma + 正交 R），无可训练参数、不消耗 RNG 流；B=1 可估。
        self.cross_modal_bridge = None
        if bool(getattr(cfg, "cross_modal_bridge_enabled", False)):
            from .optin.cross_modal_bridge import CrossModalBridge
            self.cross_modal_bridge = CrossModalBridge(
                cfg.dim,
                beta=float(getattr(cfg, "cross_modal_bridge_beta", 0.0)),
                min_rows=int(getattr(cfg, "cross_modal_bridge_min_rows", 256)),
                solve_every=int(getattr(
                    cfg, "cross_modal_bridge_solve_every", 25)),
                fifo_capacity=int(getattr(
                    cfg, "cross_modal_bridge_fifo_capacity", 0)),
                cca_k=int(getattr(cfg, "cross_modal_bridge_cca_k", 0)),
                cca_ridge=float(getattr(
                    cfg, "cross_modal_bridge_cca_ridge", 0.1)))
        self._cross_modal_bridge_pending = []
        self.last_cross_modal_bridge_info = {}
        # DEV §2.2.140.1：Z-only 图文匹配判别头（默认关闭）。
        # 只有 norm + 线性打分两个参数；reader 复用 txt_from_img，不新建 K/V 通路。
        self.itm_head = None
        if float(getattr(cfg, "itm_weight", 0.0) or 0.0) > 0.0:
            from .optin.itm_head import ITMHead
            self.itm_head = ITMHead(
                cfg.dim,
                temperature=float(getattr(cfg, "itm_temperature", 1.0)),
                pool_rows=int(getattr(cfg, "itm_pool_rows", 16)),
                max_age_microbatches=int(getattr(
                    cfg, "itm_max_age_microbatches", 16)))
        # §2.2.111 池化谱带（默认关闭；target<=0 时不创建）。
        self.pooled_spectral_band = None
        if float(getattr(cfg, "pooled_spectral_band_target", 0.0) or 0.0) > 0.0:
            from .optin.pooled_spectral_band import PooledSpectralBand
            self.pooled_spectral_band = PooledSpectralBand(
                cfg.dim,
                target_pr=float(cfg.pooled_spectral_band_target),
                ridge_rel=float(getattr(cfg, "pooled_spectral_band_ridge_rel", 0.05)),
                beta=float(getattr(cfg, "pooled_spectral_band_beta", 0.0)),
                min_rows=int(getattr(cfg, "pooled_spectral_band_min_rows", 512)),
                solve_every=int(getattr(cfg, "pooled_spectral_band_solve_every", 25)))
        self._pooled_band_pending = []
        self.last_pooled_band_info = {}
        # DEV §2.2.85 / C324：残差 VICReg（对齐 + 类内方差铰链 + 协方差）。默认关闭。
        self.residual_vicreg = None
        _rv_w = float(getattr(cfg, "residual_vicreg_weight", 0.0) or 0.0)
        if _rv_w > 0.0:
            _rv_ids = tuple(int(x) for x in
                            (getattr(cfg, "shared_concept_lexicon_ids", ()) or ()))
            if len(_rv_ids) < 2:
                raise ValueError(
                    "residual_vicreg_weight>0 需要 shared_concept_lexicon_ids"
                    " 提供 >=2 个 gold 词类")
            from .optin.residual_queue import ResidualQueueVICReg
            self.residual_vicreg = ResidualQueueVICReg(
                cfg.dim, len(_rv_ids),
                capacity=int(getattr(cfg, "residual_vicreg_capacity", 256)),
                beta=float(getattr(cfg, "residual_vicreg_beta", 0.05)),
                align_weight=float(getattr(
                    cfg, "residual_vicreg_align_weight", 0.1)),
                var_weight=float(getattr(
                    cfg, "residual_vicreg_var_weight", 1.0)),
                var_target=float(getattr(
                    cfg, "residual_vicreg_var_target", 0.21)),
                cov_weight=float(getattr(
                    cfg, "residual_vicreg_cov_weight", 0.04)),
                eps=float(getattr(cfg, "residual_vicreg_eps", 1e-6)),
                lexicon_ids=_rv_ids)
        self._residual_vicreg_pending = []
        # DEV §2.2.86 / C325：源交换重建 margin 的 donor 记忆（默认关闭）。
        self.source_donor_bank = None
        _sm_w = float(getattr(cfg, "source_swap_margin_weight", 0.0) or 0.0)
        if _sm_w > 0.0:
            from .optin.source_margin import SourceDonorBank
            self.source_donor_bank = SourceDonorBank(
                int(getattr(cfg, "source_swap_margin_capacity", 64)),
                int(cfg.n_patches), int(cfg.dim))
        self._source_donor_pending = []
        # DEV §2.2.149：SNC 的 donor 队列（默认关闭；buffer 非持久化，不进 ckpt，
        # 因此不改变任何旧 ckpt 的 state_dict 与恢复契约）。
        self.snc_donor_bank = None
        _snc_w_cfg = float(getattr(cfg, "snc_weight", 0.0) or 0.0)
        if _snc_w_cfg > 0.0:
            from .optin.source_margin import SncDonorBank
            self.snc_donor_bank = SncDonorBank(
                int(getattr(cfg, "snc_donor_capacity", 64)),
                int(cfg.n_patches), int(cfg.dim))
        self._snc_donor_pending = []
        # §2.2.28 item 6：样本级读出也可能只由 C42/C43 稠密教师蒸馏驱动（无对比），
        # 所以 attention pool 的存在条件不能只绑 sample_contrast。
        if self.sample_pool is None:
            _np_w = float(getattr(cfg, "native_pool_distill_weight", 0.0) or 0.0)
            _np_rw = float(getattr(cfg, "native_pool_residual_weight", 0.0) or 0.0)
            _tk_pool_w = float(getattr(cfg, "teacher_key_contrast_weight", 0.0) or 0.0)
            _sw_w = float(getattr(cfg, "sample_window_weight", 0.0) or 0.0)
            _sm_w = float(getattr(cfg, "source_margin_weight", 0.0) or 0.0)
            _hp_w = float(getattr(cfg, "hard_pair_token_weight", 0.0) or 0.0)
            _hpt_w = float(getattr(cfg, "hard_pair_text_token_weight", 0.0) or 0.0)
            _ss_w = float(getattr(cfg, "sample_pool_slot_weight", 0.0) or 0.0)
            if (_np_w > 0.0 or _np_rw > 0.0 or _tk_pool_w > 0.0
                    or _sw_w > 0.0 or _sm_w > 0.0 or _hp_w > 0.0
                    or _hpt_w > 0.0 or _ss_w > 0.0):
                self.sample_pool = build_sample_pool(cfg, cfg.dim)
        self._sample_pending = {"image": [], "text": []}
        self._sample_step_rows = {"image": [], "text": []}
        self._teacher_memory_pending = []
        self._residual_queue_pending = []
        # 目标 query 读取源共同 Z；图像/文本各有一个模态专用 reader。
        dec_heads = _decoder_heads(cfg.dim)
        _src_residual = bool(getattr(cfg, "reader_source_residual", False))
        self.img_from_txt = CrossModalReader(
            cfg.dim, dec_heads, cfg.mlp_ratio, cfg.grad_checkpoint,
            norm_position=getattr(cfg, "relation_norm_position", "pre"),
            source_residual=_src_residual)
        _txt_reader = str(getattr(cfg, "cross_txt_reader", "attention"))
        if _txt_reader == "relation_field":
            self.txt_from_img = RelationFieldReader(
                cfg.dim, dec_heads, cfg.mlp_ratio, cfg.grad_checkpoint,
                relation_k=cfg.relation_field_k,
                relation_rank=cfg.relation_field_rank,
                relation_lambda=cfg.relation_field_lambda,
                relation_eta=cfg.relation_field_eta)
        elif _txt_reader == "attention":
            self.txt_from_img = CrossModalReader(
                cfg.dim, dec_heads, cfg.mlp_ratio, cfg.grad_checkpoint,
                q_adapter=cfg.cross_txt_q_adapter,
                q_adapter_ratio=cfg.cross_txt_q_adapter_ratio,
                q_adapter_beta=cfg.cross_txt_q_adapter_beta,
                q_adapter_threshold=cfg.cross_txt_q_adapter_threshold,
                q_adapter_steps=cfg.cross_txt_q_adapter_steps,
                q_adapter_gamma=cfg.cross_txt_q_adapter_gamma,
                norm_position=getattr(cfg, "relation_norm_position", "pre"),
                query_residual_scale=float(getattr(
                    cfg, "cross_txt_query_residual_scale", 1.0)),
                attn_topk=int(getattr(cfg, "cross_txt_attn_topk", 0) or 0),
                attn_temp=float(getattr(cfg, "cross_txt_attn_temp", 1.0)),
                attn_temp_learnable=bool(getattr(
                    cfg, "cross_txt_attn_temp_learnable", False)),
                extra_slots=int(getattr(cfg, "cross_txt_extra_slots", 0) or 0),
                slot_specific=bool(getattr(cfg, "cross_txt_slot_specific", False)),
                slot_rank=int(getattr(cfg, "cross_txt_slot_rank", 8)),
                slot_gamma=float(getattr(cfg, "cross_txt_slot_gamma", 0.1)),
                source_residual=_src_residual,
                bypass=str(getattr(cfg, "cross_txt_bypass", "none")),
                bypass_scale=float(getattr(cfg, "cross_txt_bypass_scale", 0.0)),
                bypass_rank=int(getattr(cfg, "cross_txt_bypass_rank", 8)))
        elif _txt_reader == "linear":
            # 诊断用线性 reader（§2.2.25）：源信息只经 masked mean + 一次线性映射。
            self.txt_from_img = LinearSourceReader(
                cfg.dim, dec_heads, cfg.mlp_ratio, cfg.grad_checkpoint)
        else:
            raise ValueError(
                "cross_txt_reader 只支持 attention|relation_field|linear")

        # —— 解码（共享，双向可还原）——
        dec_heads = _decoder_heads(cfg.dim)
        self.image_decoder = ImageDecoder(
            cfg.image_size, cfg.vision_patch, cfg.image_channels, cfg.dim,
            dec_heads, cfg.depth, cfg.mlp_ratio,
            backbone=cfg.decoder, attn_layers=cfg.attn_layers, grad_checkpoint=cfg.grad_checkpoint,
            query_center_tokens=bool(getattr(cfg, "decoder_query_center_tokens", False)),
        )
        _dsvr = bool(getattr(cfg, "decoder_source_value_residual", False))
        _dskr = bool(getattr(cfg, "decoder_source_key_residual", False))
        _dskm = bool(getattr(cfg, "decoder_source_key_mix", False))
        _dscg = bool(getattr(cfg, "decoder_source_cos_gate", False))
        _dsof = bool(getattr(cfg, "decoder_source_orthogonal_frame", False))
        self.text_decoder = TextDecoder(
            vocab_size, length, cfg.dim, dec_heads, cfg.depth, cfg.mlp_ratio,
            backbone=cfg.decoder, attn_layers=cfg.attn_layers, grad_checkpoint=cfg.grad_checkpoint,
            source_skip=float(getattr(cfg, "decoder_source_skip", 0.0) or 0.0),
            source_cross_attn=bool(getattr(cfg, "decoder_source_cross_attn", False)),
            source_msg_ratio_cap=float(
                getattr(cfg, "decoder_cross_attn_msg_ratio_cap", 0.0) or 0.0),
            source_msg_cap_mode=str(getattr(
                cfg, "decoder_cross_attn_msg_cap_mode", "hard") or "hard"),
            source_qk_norm=str(getattr(
                cfg, "decoder_cross_attn_qk_norm", "none") or "none"),
            source_bounded_linear=bool(getattr(
                cfg, "decoder_cross_attn_bounded_linear", False)),
            source_bound_out_norm=bool(getattr(
                cfg, "decoder_cross_attn_bound_out_norm", False)),
            source_bound_out_unit=bool(getattr(
                cfg, "decoder_cross_attn_bound_out_unit", False)),
            source_content_line=bool(getattr(
                cfg, "decoder_source_content_line", False)),
            source_content_alpha=float(getattr(
                cfg, "decoder_source_content_alpha", 0.5)),
            query_center_tokens=bool(getattr(cfg, "decoder_query_center_tokens", False)),
            source_value_residual=_dsvr,
            source_key_residual=_dskr,
            source_key_mix=_dskm,
            source_cos_gate=_dscg,
            source_orthogonal_frame=_dsof,
        )
        if (getattr(self.text_decoder, "source_cross_attn", None) is not None
                and not bool(getattr(cfg, "decoder_cross_attn_gate_learnable", True))):
            # C616：固定 gate 不参与优化（避免 gate 收缩）；C653/DEV §2.2.213
            # 允许固定线性增益 gate_value，默认 1.0 逐位保持旧路径。
            self.text_decoder.source_cross_attn.gate.requires_grad_(False)
            with torch.no_grad():
                self.text_decoder.source_cross_attn.gate.fill_(
                    float(getattr(cfg, "decoder_cross_attn_gate_value", 1.0)))
        # DEV §2.2.266：CG-MCE-M opt-in EMA token 教师拷贝（默认关闭时不创建）。
        self.txt_from_img_target = None
        self.text_decoder_target = None
        if bool(getattr(cfg, "cg_mce_enabled", False)):
            self.txt_from_img_target = copy.deepcopy(self.txt_from_img)
            self.text_decoder_target = copy.deepcopy(self.text_decoder)
            for _module in (self.txt_from_img_target, self.text_decoder_target):
                for _p in _module.parameters():
                    _p.requires_grad_(False)
        self.image_flow = None
        if float(getattr(cfg, "image_flow_weight", 0.0) or 0.0) > 0.0:
            from model.optin.image_flow import ImageFlowDecoder
            patch_dim = cfg.vision_patch ** 2 * cfg.image_channels
            self.image_flow = ImageFlowDecoder(self.image_decoder, cfg.dim, patch_dim)
        # —— PSCO 状态依赖收缩算子（§3.7.3）：共享 Z 上的自映射，防塌缩 ——
        self.psi_layer = (
            PsiLayer(cfg.dim, cfg.psi_transient_steps, cfg.psi_scan_steps,
                     cfg.psi_delta, cfg.psi_gamma, cfg.psi_residual,
         scan_backend=cfg.scan_backend)
            if cfg.psi_enabled else None
        )

        # —— 动作条件转移（DEV §2.2.123 / G1）：默认关闭；只构造，不参与前向/损失 ——
        self.dynamics_gauge = None
        if bool(getattr(cfg, "dynamics_gauge_enable", False)):
            from model.optin.dynamics import ActionConditionedTransition
            self.dynamics_gauge = ActionConditionedTransition(
                cfg.dim,
                int(getattr(cfg, "dynamics_gauge_action_dim", 0) or 0),
                kind=str(getattr(cfg, "dynamics_gauge_kind", "linear")),
                hidden=int(getattr(cfg, "dynamics_gauge_hidden", 0) or 0),
            )

        # —— Flow Matching 速度场（§4.1）：潜空间 v_ψ，欧氏 OT 直线基线 ——
        self.velocity = (
            VelocityField(cfg.dim, cfg.flow_depth, cfg.flow_heads, cfg.mlp_ratio,
                          use_adaln=cfg.flow_adaln, grad_checkpoint=cfg.grad_checkpoint,
                          score_enabled=cfg.score_enabled,
                          loop_depth=cfg.flow_loop_depth)
            if cfg.flow_enabled else None
        )

        # —— 增量记忆 M̄（math.md §2.2.14）：跨 microbatch / 跨 step 的矩 (n, μ, C) 累积 ——
        #    window 尺度（每 step 重置，_reset_ac_buffer）提供 B_eff 矩估计，替代旧 _ac_buf_*
        #    拼接对 var/cov/gauss/ema_var 的矩估计；ema 尺度跨 step 持久，替代旧 _ema_var_buf_*。
        #    矩是统计量、不参与梯度，不入模型 state_dict，由 train.py 单独落盘 / 恢复。
        self.memory_bank = CumulativeMemoryBank(cfg)
        # IPR 只读诊断的 detach 有效 token 行；不参与损失，也不跨 optimizer step 保留。
        self._ac_buf_tok_i: list = []
        self._ac_buf_tok_t: list = []
        # 按内容位置 q 的只读诊断窗口：rank-local、不参与损失、不入 checkpoint。
        self._pos_diag_i = None
        self._pos_diag_t = None
        # 配对 HSIC 的当前 optimizer window：历史块 detach，当前块带梯度。
        self._paired_hsic_rows = []
        # 配对对比的当前窗口行：(image pooled, text pooled)；历史由调用方 detach。
        self._paired_contrast_rows = []
        # TGA（§2.2.19）当前窗口行：(image pooled, text pooled, teacher image,
        # teacher text)；历史学生行与教师全部 detach，每 step 清空、不入 checkpoint。
        self._teacher_cross_gram_rows = []
        # other-source 反事实排序的上一 microbatch 图像 Z/valid；每步清空。
        self._cross_cf_prev_image = None
        # C111：本 step 先前 microbatch 的 detach 图像块，最多保留配置要求的数量。
        self._cross_ms_images = []
        # C103：本 optimizer step 更早 microbatch 的 detach 序列均值。
        # 不进入 M̄、DDP 或模型 state_dict；C127 已提交 FIFO 单独落盘。
        self._pooled_mean_pr_rows = {"image": [], "text": []}
        # DEV (10s) EMA 谱守卫：跨 step 的指数加权均值/二阶矩（fp32、detach、
        # 不进 state_dict）。beta=0 时不建；beta=1 且 FIFO cap=G 时与窗口版逐位相同。
        if float(getattr(cfg, "pooled_mean_pr_ema_beta", 0.0) or 0.0) > 0.0:
            self._pmpr_ema = {"image": None, "text": None}
        from model.optin.sequence_mean_bank import SequenceMeanFIFO
        self.sequence_mean_memory = SequenceMeanFIFO(
            getattr(cfg, "pooled_mean_pr_memory_capacity", 0),
            getattr(cfg, "pooled_mean_pr_memory_max_age", 0),
            row_dim=int(getattr(cfg, "dim", 0)))
        self._sequence_mean_pending = {"image": [], "text": []}
        self._native_pool_teachers = None
        self.stat_predictors = None
        _sp_w = float(getattr(cfg, "stat_pred_weight", 0.0) or 0.0)
        _sp_iw = float(getattr(cfg, "stat_pred_img_weight", 0.0) or 0.0)
        if _sp_w > 0.0 or _sp_iw > 0.0:
            from model.optin.stat_prediction import StatBlockPredictor
            rank = int(getattr(cfg, "stat_pred_rank", 8))
            seed = int(getattr(cfg, "stat_pred_seed", 7901))
            hidden_dim = int(getattr(cfg, "stat_pred_hidden_dim", 0) or 0) or None
            predictors = {}
            if _sp_w > 0.0:
                predictors["text"] = StatBlockPredictor(rank, hidden_dim)
            if _sp_iw > 0.0:
                predictors["image"] = StatBlockPredictor(rank, hidden_dim)
            self.stat_predictors = nn.ModuleDict(predictors)
            # Fixed random orthogonal basis; never updated by optimizer/EMA.
            # CPU generation keeps initialization independent of GPU RNG.
            for mod in predictors:
                gen = torch.Generator(device="cpu").manual_seed(seed + (0 if mod == "text" else 1))
                q, _ = torch.linalg.qr(torch.randn(
                    cfg.dim, rank, generator=gen, dtype=torch.float64))
                self.register_buffer(f"stat_q_{mod}", q.float(), persistent=True)
        self.native_pool_image = None
        self.native_pool_text = None
        # DEV §2.2.182（C569）帧保持的 head 初始化：把 k 个规范方向（正交化）放进
        # （hidden_dim → dim）head 的行空间，其余 dim−k 维取固定的正交补。于是
        # precore 的前 k 维就是 u 的固定线性函数（Lean C3：任意补块都不损失帧坐标）。
        # 纯初始化：不新增参数、不新增前向路径；默认关闭 ⇒ 旧路径逐位不变。
        # 注意：train.py 的 init-from 会用 p0h 同形 head 权重覆盖本次写入（2026-12-16
        # C569 首轮实测 image 侧被覆盖，见 math/dev.md §2.2.182），因此 init-from 加载后
        # 需要再次调用本方法。
        self.apply_head_frame_init()
        # DEV §2.2.179 规范坐标蒸馏（C567）：帧 A/B + 标准化参数是常数缓冲，
        # 只有共享线性头 `canonical_head` 参与训练。默认关闭 ⇒ 不建任何模块。
        self.canonical_head = None
        self._canon_ready = False
        if float(getattr(cfg, "canonical_distill_weight", 0.0) or 0.0) > 0.0:
            _cf = str(getattr(cfg, "canonical_frame_path", "") or "")
            if not _cf:
                raise ValueError(
                    "canonical_distill_weight>0 需要 canonical_frame_path（16k 标定的帧 npz）")
            _fr = torch.load(_cf, map_location="cpu", weights_only=False)
            self.register_buffer("canon_text_map", _fr["A"].float())
            self.register_buffer("canon_image_map", _fr["B"].float())
            self.register_buffer("canon_image_mean", _fr["image_mean"].float())
            self.register_buffer("canon_image_std", _fr["image_std"].float())
            self.register_buffer("canon_text_mean", _fr["text_mean"].float())
            self.register_buffer("canon_text_std", _fr["text_std"].float())
            _k = int(getattr(cfg, "canonical_k", 96) or 96)
            if int(self.canon_text_map.size(1)) != _k:
                raise ValueError(
                    f"canonical_k={_k} 与帧维数 {int(self.canon_text_map.size(1))} 不一致")
            # 帧的输入宽必须等于目标来源的宽，否则目标算不出来。
            # frontend：trunk 池化行（宽 = hidden_dim）。不能用 head.in_features：
            #   文本侧 head 可能是 LowRankJLHead / Identity（无该属性）。
            # teacher（C571）：冻结 SigLIP2 pooler（宽 = canonical_teacher_dim）。
            _src = str(getattr(cfg, "canonical_source", "frontend") or "frontend").lower()
            if _src not in ("frontend", "teacher"):
                raise ValueError(
                    f"canonical_source={_src} 不支持（frontend / teacher）")
            if _src == "teacher":
                _fw = int(getattr(cfg, "canonical_teacher_dim", 768) or 768)
            else:
                _fw = int(getattr(cfg, "hidden_dim", 0) or int(cfg.dim))
            if (int(self.canon_image_map.size(0)) != _fw
                    or int(self.canon_text_map.size(0)) != _fw):
                raise ValueError(
                    f"canonical 帧宽与 {_src} 宽不一致："
                    f"{int(self.canon_image_map.size(0))}/{_fw}, "
                    f"{int(self.canon_text_map.size(0))}/{_fw}")
            self.canonical_head = nn.Linear(int(cfg.dim), _k, bias=False)
            # C568：从离线闭式解装载共享头，并可冻结 ⇒ 臂只检验主干（z）是否移动。
            _hi = str(getattr(cfg, "canonical_head_init", "") or "")
            if _hi:
                _hw = torch.load(_hi, map_location="cpu", weights_only=False)
                _hw = _hw["W"] if isinstance(_hw, dict) else _hw
                _hw = _hw.float()
                # 文件契约：岭回归解 W: [dim, k]（z→u）；nn.Linear 的 weight 是 [k, dim]。
                _want = tuple(self.canonical_head.weight.shape)
                if tuple(_hw.shape) == _want[::-1]:
                    _hw = _hw.t()
                if tuple(_hw.shape) != _want:
                    raise ValueError(
                        f"canonical_head_init 形状 {tuple(_hw.shape)} 与 {_want}"
                        "（或转置）都不一致")
                with torch.no_grad():
                    self.canonical_head.weight.copy_(_hw)
            if bool(getattr(cfg, "canonical_head_frozen", False)):
                if not _hi:
                    raise ValueError(
                        "canonical_head_frozen 需要 canonical_head_init（冻结随机头没有意义）")
                for _p in self.canonical_head.parameters():
                    _p.requires_grad_(False)
            self._canon_ready = True
        _tcg_w = float(getattr(cfg, "teacher_cross_gram_weight", 0.0) or 0.0)
        if _tcg_w > 0.0:
            # TGA 只读冻结 SigLIP2 pooler；非 SigLIP 前端没有教师，必须 fail-closed。
            from model.encoder import SigLIP2Frontend, SigLIPTextFrontend
            if not isinstance(self.image_online.patch_embed, SigLIP2Frontend):
                raise ValueError("teacher_cross_gram 要求 image_frontend=siglip2")
            if not isinstance(self.text_online.patch_embed, SigLIPTextFrontend):
                raise ValueError("teacher_cross_gram 要求 text_frontend=siglip2_text")
            if not cfg.freeze_vision or not cfg.freeze_text_tower:
                raise ValueError("teacher_cross_gram 要求冻结 SigLIP image/text 塔")
        _np_w = float(getattr(cfg, "native_pool_distill_weight", 0.0) or 0.0)
        _np_rw = float(getattr(cfg, "native_pool_residual_weight", 0.0) or 0.0)
        _nt_w = float(getattr(cfg, "native_token_distill_weight", 0.0) or 0.0)
        _tta_w = float(getattr(cfg, "teacher_token_anchor_weight", 0.0) or 0.0)
        _tgt_w = 1.0 if bool(getattr(cfg, "teacher_global_token", False)) else 0.0
        self._native_pool_pending = {} if _np_rw > 0.0 else None
        if _tta_w <= 0.0:
            self.teacher_token_proj = None
        if _tgt_w <= 0.0:
            self.teacher_global_proj = None
        self.teacher_global_predictor = None
        self.teacher_global_pred_queue = None
        self.bltca = None
        self.obdc = None
        self.cdnrd = None
        _tgp_w = float(getattr(cfg, "teacher_global_pred_weight", 0.0) or 0.0)
        _tgp_anti_w = float(
            getattr(cfg, "teacher_global_pred_anti_weight", 0.0) or 0.0)
        if _tgp_anti_w > 0.0 and _tgp_w <= 0.0:
            raise ValueError(
                "teacher_global_pred_anti_weight>0 需要 teacher_global_pred_weight>0")
        if _tgp_w > 0.0 and _tgt_w <= 0.0:
            raise ValueError(
                "teacher_global_pred_weight>0 需要 teacher_global_token=True")
        if _np_w > 0.0 or _np_rw > 0.0 or _nt_w > 0.0 or _tta_w > 0.0 or _tgt_w > 0.0:
            from model.encoder import SigLIP2Frontend, SigLIPTextFrontend
            if not isinstance(self.image_online.patch_embed, SigLIP2Frontend):
                raise ValueError("native pool distill 当前要求 image_frontend=siglip2")
            if not isinstance(self.text_online.patch_embed, SigLIPTextFrontend):
                raise ValueError("native pool distill 当前要求 text_frontend=siglip2_text")
            if not cfg.freeze_vision or not cfg.freeze_text_tower:
                raise ValueError("native pool distill 要求冻结 SigLIP 塔以共享教师")
            teacher_dim = int(self.image_online.patch_embed.vision.config.hidden_size)
            if teacher_dim != int(self.text_online.patch_embed.text.config.hidden_size):
                raise ValueError("image/text native pooler 维度必须一致")
            _np_kind = str(getattr(cfg, "native_pool_adapter_kind", "learned"))
            _np_init_seed = int(getattr(cfg, "native_pool_init_seed", 0) or 0)
            # C560 配对对照：seed>0 时只隔离适配器构造的随机流，退出后恢复
            # 调用前 RNG；默认 0 完全保留旧初始化顺序。
            _np_rng = (torch.random.fork_rng(devices=[]) if _np_init_seed > 0
                       else contextlib.nullcontext())
            with _np_rng:
                if _np_init_seed > 0:
                    torch.manual_seed(_np_init_seed)
                if _np_kind == "closed_form":
                    from .optin.closed_form_adapter import ClosedFormAdapter
                    _np_kw = dict(
                        capacity=int(getattr(cfg, "native_pool_adapter_capacity", 1024)),
                        ridge=float(getattr(cfg, "native_pool_adapter_ridge", 1e-3)),
                        warmup=int(getattr(cfg, "native_pool_adapter_warmup", 512)),
                        refit=int(getattr(cfg, "native_pool_adapter_refit", 0)),
                        center=bool(int(getattr(cfg, "native_pool_adapter_center", 0) or 0)))
                    self.native_pool_image = ClosedFormAdapter(
                        cfg.dim, teacher_dim, **_np_kw)
                else:
                    self.native_pool_image = nn.Linear(
                        cfg.dim, teacher_dim, bias=False)
                if bool(getattr(cfg, "native_pool_shared_adapter", False)):
                    # §2.2.29(b)：共享同一适配器对象；两个属性指向同一模块，
                    # parameters() 去重，state_dict 保留两个键但共享存储。
                    # closed_form 下共享 FIFO 是刻意的：一个 W 必须同时解释两模态的行。
                    self.native_pool_text = self.native_pool_image
                elif _np_kind == "closed_form":
                    self.native_pool_text = ClosedFormAdapter(
                        cfg.dim, teacher_dim, **_np_kw)
                else:
                    self.native_pool_text = nn.Linear(
                        cfg.dim, teacher_dim, bias=False)
            if _tta_w > 0.0:
                if int(cfg.dim) > teacher_dim:
                    raise ValueError(
                        "teacher_token_anchor 需要 cfg.dim <= teacher hidden；"
                        "否则固定投影没有正交行")
                # §2.2.29：固定共享 R（行正交），把教师 token 投到共同 Z 空间；
                # 不学习，避免适配器吸收。种子独立于训练 seed。
                # 行尺度在余弦下严格无影响（正标量被分子分母同时约掉），故不乘
                # sqrt(D/d)：那个因子对 loss/梯度逐位无贡献，只增加一个无用常量。
                gen = torch.Generator(device="cpu").manual_seed(
                    int(getattr(cfg, "teacher_token_anchor_seed", 20261211)))
                q, _ = torch.linalg.qr(torch.randn(
                    teacher_dim, cfg.dim, generator=gen, dtype=torch.float64))
                self.register_buffer(
                    "teacher_token_proj",
                    q.float().t(),
                    persistent=True)
            if _tgt_w > 0.0:
                if int(cfg.dim) > teacher_dim:
                    raise ValueError(
                        "teacher_global_token 需要 cfg.dim <= teacher hidden")
                # §2.2.30：固定共享 JL 投影，把最终教师 pooler 投到共同 d；
                # 全局 token 不学习，对齐由构造保证。
                ggen = torch.Generator(device="cpu").manual_seed(
                    int(getattr(cfg, "teacher_global_token_seed", 20261211)))
                gq, _ = torch.linalg.qr(torch.randn(
                    teacher_dim, cfg.dim, generator=ggen, dtype=torch.float64))
                self.register_buffer(
                    "teacher_global_proj",
                    gq.float().t() * (teacher_dim / int(cfg.dim)) ** 0.5,
                    persistent=True)
            # §2.2.256 PSA：加载离线标定的教师共享子空间正交基（d×k）。
            # 仅非空路径启用；默认空保持 full-g RTA 旧路径，不改变 state_dict。
            _rtm_shared_proj = str(getattr(cfg, "raw_teacher_shared_proj", "") or "")
            if _rtm_shared_proj:
                _qi, _qt = load_teacher_shared_basis(_rtm_shared_proj, int(cfg.dim))
                self.register_buffer(
                    "teacher_shared_basis_image", _qi, persistent=False)
                self.register_buffer(
                    "teacher_shared_basis_text", _qt, persistent=False)
            # §2.2.259 WC-RTA：加载固定教师 CCA 方向/权重（非持久 buffer）。
            _wc_basis = str(getattr(cfg, "raw_teacher_wc_basis", "") or "")
            if _wc_basis:
                _ui, _ut, _w = load_teacher_wc_basis(_wc_basis, int(cfg.dim))
                self.register_buffer(
                    "teacher_wc_basis_image", _ui, persistent=False)
                self.register_buffer(
                    "teacher_wc_basis_text", _ut, persistent=False)
                self.register_buffer(
                    "teacher_wc_weights", _w, persistent=False)
            # §2.2.275 候选 K：固定/在线两阶段岭条件均值 PGCT 算子。
            _pgct_w = float(getattr(cfg, "raw_teacher_pgct_weight", 0.0) or 0.0)
            if _pgct_w > 0.0:
                from .optin.pgct import PGCTOperator

                self.pgct = PGCTOperator(cfg)
            else:
                self.pgct = None
            # §2.2.278 BL-TCA：固定公共基 + 双通道读出头 + 私有均值 buffer。
            _bltca_w = float(getattr(cfg, "raw_teacher_bltca_weight", 0.0) or 0.0)
            if _bltca_w > 0.0:
                from .optin.bltca import BLTCAHead

                self.bltca = BLTCAHead(cfg)
            else:
                self.bltca = None
            # §2.2.279 OBDC：固定正交坐标分块双通道目标（无共享/私有读出头）。
            _obdc_w = float(getattr(cfg, "raw_teacher_obdc_weight", 0.0) or 0.0)
            if _obdc_w > 0.0:
                from .optin.obdc import OBDCHead

                self.obdc = OBDCHead(cfg)
            else:
                self.obdc = None
            # §2.2.281/§2.2.286 CD-NRD / RTA-SP-CDNRD：条件 dropout 单条件共享
            # 预测器（opt-in，默认关闭）。
            _cdnrd_w = float(
                getattr(cfg, "raw_teacher_cdnrd_weight", 0.0) or 0.0)
            _cdnrd_sp = int(
                getattr(cfg, "raw_teacher_cdnrd_rta_sp", 0) or 0)
            if _cdnrd_w > 0.0:
                from .optin.cdnrd import CDNRDHead

                self.cdnrd = CDNRDHead(cfg)
            elif _cdnrd_sp:
                from .optin.cdnrd import CDNRDHead

                # §2.2.286：预测器仅用显式 eye/zero 初始化；隔离构造期全局 RNG，
                # 保证 treatment 与 ctrl 除预测器参数外完全同一初始化。
                with torch.random.fork_rng(devices=[]):
                    self.cdnrd = CDNRDHead(cfg)
            else:
                self.cdnrd = None
            _rtm_center_active = bool(
                getattr(cfg, "raw_teacher_mean_target_center", False)) and (
                float(getattr(cfg, "raw_teacher_mean_weight", 0.0) or 0.0) > 0.0
                or _pgct_w > 0.0 or _bltca_w > 0.0 or _obdc_w > 0.0
                or _cdnrd_w > 0.0 or _cdnrd_sp > 0)
            if _rtm_center_active:
                # §2.2.271 TGC-RTA / §2.2.275 PGCT：冻结教师目标共同均值
                # （训练期因果统计，不带梯度）；RTA 或 PGCT 权重>0 时生效；
                # 保存到 ckpt 支持递进/恢复。
                self.register_buffer(
                    "rta_target_mean_image", torch.zeros(cfg.dim), persistent=True)
                self.register_buffer(
                    "rta_target_mean_text", torch.zeros(cfg.dim), persistent=True)
                self.register_buffer(
                    "rta_target_mean_count",
                    torch.zeros((), dtype=torch.long), persistent=True)
            if _tgp_w > 0.0:
                # §2.2.32：共享 predictor，把内容池化映射到配对模态的教师 g。
                _h = int(getattr(cfg, "teacher_global_pred_hidden", 512))
                if _h < 1:
                    raise ValueError("teacher_global_pred_hidden 必须 >=1")
                self.teacher_global_predictor = nn.Sequential(
                    nn.Linear(cfg.dim, _h), nn.GELU(), nn.Linear(_h, cfg.dim))
                if _tgp_anti_w > 0.0:
                    # §2.2.34：q 的 FIFO 队列，用于 B=1 下的样本级 VICReg。
                    from .sample_contrast import SampleQueue
                    _qcap = int(getattr(cfg, "teacher_global_pred_anti_queue", 512))
                    if _qcap < 2:
                        raise ValueError("teacher_global_pred_anti_queue 必须 >=2")
                    self.teacher_global_pred_queue = SampleQueue(_qcap, cfg.dim)
            if _np_rw > 0.0:
                if not 0.0 < float(getattr(cfg, "native_pool_residual_alpha", 0.1)) <= 1.0:
                    raise ValueError("native_pool_residual_alpha 必须在 (0,1]")
                for mod in ("image", "text"):
                    self.register_buffer(f"np_z_mean_{mod}", torch.zeros(cfg.dim))
                    self.register_buffer(f"np_proj_mean_{mod}", torch.zeros(teacher_dim))
                    self.register_buffer(f"np_teacher_mean_{mod}", torch.zeros(teacher_dim))
                    self.register_buffer(
                        f"np_mean_initialized_{mod}", torch.zeros((), dtype=torch.bool))
        # DEV §2.2.132：教师共享子空间的非对称蒸馏（SSD）。教师对来自同一冻结
        # SigLIP 双塔；FIFO / CCA / 学生侧适配器都是 non-trainable buffer，梯度
        # 只经学生 pooled Z 回 encoder。
        self.shared_subspace_distill = None
        _ssd_w = float(getattr(cfg, "shared_subspace_distill_weight", 0.0) or 0.0)
        if _ssd_w > 0.0:
            from model.encoder import SigLIP2Frontend, SigLIPTextFrontend
            if not isinstance(self.image_online.patch_embed, SigLIP2Frontend):
                raise ValueError("shared_subspace_distill 要求 image_frontend=siglip2")
            if not isinstance(self.text_online.patch_embed, SigLIPTextFrontend):
                raise ValueError("shared_subspace_distill 要求 text_frontend=siglip2_text")
            if not cfg.freeze_vision or not cfg.freeze_text_tower:
                raise ValueError(
                    "shared_subspace_distill 要求冻结 SigLIP 塔以共享教师")
            from .optin.shared_subspace_distill import TeacherSharedSubspace
            self.shared_subspace_distill = TeacherSharedSubspace(
                cfg.dim,
                int(self.image_online.patch_embed.vision.config.hidden_size),
                int(self.text_online.patch_embed.text.config.hidden_size),
                k=int(getattr(cfg, "shared_subspace_distill_k", 16)),
                capacity=int(getattr(cfg, "shared_subspace_distill_fifo", 512)),
                warmup=int(getattr(
                    cfg, "shared_subspace_distill_warmup_rows", 320)),
                refit=int(getattr(cfg, "shared_subspace_distill_refit_rows", 128)),
                cca_ridge=float(getattr(
                    cfg, "shared_subspace_distill_cca_ridge", 10.0)),
                adapter_ridge=float(getattr(
                    cfg, "shared_subspace_distill_adapter_ridge", 1e-2)),
                side=str(getattr(cfg, "shared_subspace_distill_side", "text")),
                target=str(getattr(cfg, "shared_subspace_distill_target", "average")))
        # DEV §2.2.119.4 语义锥的专用 M̄（masked-mean pooled Z）。**不能**复用
        # np_z_mean_*：那是 sample_pooled 空间的均值，init-from 时与 masked mean
        # 不同源（实测预检里锥用错均值后训练内余弦升到 .69 而 eval 中心化余弦仍 .008）。
        if float(getattr(cfg, "semantic_cone_weight", 0.0) or 0.0) > 0.0:
            if not 0.0 < float(getattr(cfg, "semantic_cone_mean_alpha", 0.1)) <= 1.0:
                raise ValueError("semantic_cone_mean_alpha 必须在 (0,1]")
            for mod in ("image", "text"):
                self.register_buffer(f"cone_z_mean_{mod}", torch.zeros(cfg.dim))
            self.register_buffer(
                "cone_mean_initialized", torch.zeros((), dtype=torch.bool))
            self._semantic_cone_pending = []
        else:
            self._semantic_cone_pending = None
        # DEV §2.2.154 学习式 pooled 帧：文本 pooled y → 图像坐标的线性映射。
        # 恒等初始化；0 权重时不建模块、不新增 buffer，逐位旧路径。
        self.pooled_frame = None
        if float(getattr(cfg, "pooled_frame_weight", 0.0) or 0.0) > 0.0:
            if float(getattr(cfg, "pooled_frame_var_weight", 0.0) or 0.0) > 0.0:
                raise ValueError(
                    "pooled_frame_var_weight 暂未实现（B=1 的 EMA 方差梯度口径未定）")
            self.pooled_frame = torch.nn.Linear(cfg.dim, cfg.dim, bias=False)
            with torch.no_grad():
                self.pooled_frame.weight.copy_(torch.eye(cfg.dim))
        elif bool(getattr(cfg, "pooled_stream_frame", False)):
            # §2.2.155：帧来自配对二阶矩的闭式读出（buffer，非参数），不参与优化。
            from model.optin.pooled_frame import StreamingPooledFrame
            self.pooled_frame = StreamingPooledFrame(
                cfg.dim,
                lam=float(getattr(cfg, "pooled_stream_frame_lam", 1e-3)),
                decay=float(getattr(cfg, "pooled_stream_frame_decay", 1.0)),
                refresh_every=int(getattr(cfg, "pooled_stream_frame_refresh", 10)),
                min_rows=int(getattr(cfg, "pooled_stream_frame_min_rows", 64)))
        # DEV §2.2.171 语义锚定块：把冻结教师 pooler 用**同一个**固定 JL 投到共享锚定空间。
        # 与 §2.2.30 的 teacher_global_token 区别：本块**不归一化**（实测 LN/逐维标准化更差），
        # 且维数可独立选（k=教师维时 P 为方阵、余弦逐位不变 = A1 的精确情形）。
        # 非持久 buffer：不进 state_dict、不参与 --init-from/EMA/target 复制；
        # 只服务样本级语义读出，**不得**进入 JEPA 预测/重建/decoder（教师看完整输入 ⇒ 泄漏）。
        self.semantic_anchor_block = bool(
            getattr(cfg, "semantic_anchor_block", False))
        if self.semantic_anchor_block:
            _sa_dim = int(getattr(cfg, "semantic_anchor_teacher_dim", 768) or 768)
            _sa_k = int(getattr(cfg, "semantic_anchor_block_dim", 0) or 0)
            if _sa_k <= 0:
                _sa_k = _sa_dim
            if not 0 < _sa_k <= _sa_dim:
                raise ValueError(
                    f"semantic_anchor_block_dim 必须在 (0,{_sa_dim}]，得到 {_sa_k}")
            _sa_gen = torch.Generator(device="cpu").manual_seed(
                int(getattr(cfg, "semantic_anchor_block_seed", 20261211)))
            _sa_q, _ = torch.linalg.qr(torch.randn(
                _sa_dim, _sa_k, generator=_sa_gen, dtype=torch.float64))
            self.register_buffer("semantic_anchor_proj", _sa_q.float().t(),
                                 persistent=False)
        else:
            # 关闭时的显式属性（不进 _buffers/state_dict），与旧路径逐位一致。
            self.semantic_anchor_proj = None
        # DEV §2.2.156 教师锚定流式帧：两侧 pooled Z 各映到冻结教师 pooler 空间。
        # 与 pooled_frame 相同：buffer 非参数；关闭时不建模块、不加 buffer。
        self.teacher_anchor = None
        if bool(getattr(cfg, "teacher_anchor_frame", False)):
            from model.optin.teacher_anchor import StreamingTeacherAnchor
            _ta_dim = int(getattr(cfg, "teacher_anchor_dim", 0) or 0)
            if _ta_dim <= 0:
                # 本仓库教师为 SigLIP2-base（768 维 pooler）；换主干时用
                # --teacher-anchor-dim 显式覆盖，不按学生 dim 猜。
                _ta_dim = 768
            self.teacher_anchor = StreamingTeacherAnchor(
                cfg.dim, _ta_dim,
                lam=float(getattr(cfg, "teacher_anchor_lam", 0.01)),
                decay=float(getattr(cfg, "teacher_anchor_decay", 1.0)),
                refresh_every=int(getattr(cfg, "teacher_anchor_refresh", 10)),
                min_rows=int(getattr(cfg, "teacher_anchor_min_rows", 64)))
        # DEV §2.2.159 关系度量蒸馏：FIFO 存 detach 的配对 (pooled Z, 教师 pooler)，
        # 损失匹配两侧的 Gram（对正交变换不变）。关闭时不建模块、不加 buffer。
        self.relational_metric = None
        _rm_w = float(getattr(cfg, "relational_metric_weight", 0.0) or 0.0)
        # §2.2.170：只开 InfoNCE 时也需要队列（负例来自教师行），故一并建模块。
        _rm_nce = float(getattr(cfg, "relational_metric_nce_weight", 0.0) or 0.0)
        if _rm_w > 0.0 or _rm_nce > 0.0:
            from model.optin.relational_metric import RelationalMetricMemory
            _rm_tdim = int(getattr(cfg, "teacher_anchor_dim", 0) or 0)
            if _rm_tdim <= 0:
                _rm_tdim = 768      # 本仓库教师为 SigLIP2-base pooler；换主干时显式覆盖
            self.relational_metric = RelationalMetricMemory(
                cfg.dim, _rm_tdim,
                capacity=int(getattr(cfg, "relational_metric_queue", 256)),
                min_rows=int(getattr(cfg, "relational_metric_min_rows", 32)),
                image_weight=float(getattr(cfg, "relational_metric_image_weight", 1.0)),
                text_weight=float(getattr(cfg, "relational_metric_text_weight", 1.0)),
                center=int(getattr(cfg, "relational_metric_center", 0)),
                joint=int(getattr(cfg, "relational_metric_joint", 0)),
                paired_weight=float(getattr(
                    cfg, "relational_metric_paired_weight", 0.0) or 0.0))
        # 逐样本跨模态教师蒸馏（§2.2.20）；两个线性适配器只用于损失侧。
        self.cross_pool_distill = None
        self._cpd_text_pending = None
        _cpd_w = float(getattr(cfg, "cross_pool_distill_weight", 0.0) or 0.0)
        if _cpd_w > 0.0:
            from model.encoder import SigLIP2Frontend, SigLIPTextFrontend
            if not isinstance(self.image_online.patch_embed, SigLIP2Frontend):
                raise ValueError("cross_pool_distill 要求 image_frontend=siglip2")
            if not isinstance(self.text_online.patch_embed, SigLIPTextFrontend):
                raise ValueError("cross_pool_distill 要求 text_frontend=siglip2_text")
            if not cfg.freeze_vision or not cfg.freeze_text_tower:
                raise ValueError("cross_pool_distill 要求冻结 SigLIP image/text 塔")
            if _np_rw <= 0.0:
                raise ValueError(
                    "cross_pool_distill 中心化复用 native_pool_residual 的 M̄ 均值；"
                    "请同时启用 native_pool_residual_weight>0")
            image_teacher_dim = int(
                self.image_online.patch_embed.vision.config.hidden_size)
            text_teacher_dim = int(
                self.text_online.patch_embed.text.config.hidden_size)
            from model.optin.cross_pool_distill import CrossPoolDistill
            self.cross_pool_distill = CrossPoolDistill(
                cfg.dim, image_teacher_dim, text_teacher_dim,
                shared=bool(getattr(cfg, "cross_pool_distill_shared", False)))
            if bool(getattr(cfg, "native_pool_text_last_nomask", False)):
                # C229: CPD's centered text target must not subtract the mean
                # of a different (valid-mask) teacher coordinate.
                self.register_buffer(
                    "cpd_text_nomask_teacher_mean", torch.zeros(text_teacher_dim))
                self.register_buffer(
                    "cpd_text_nomask_mean_initialized", torch.zeros((), dtype=torch.bool))
                self._cpd_text_pending = []
        # 冻结教师记忆检索蒸馏（§2.2.21）；记忆是 persistent buffer。
        self.teacher_memory_distill = None
        _tmd_w = float(getattr(cfg, "teacher_memory_distill_weight", 0.0) or 0.0)
        if _tmd_w > 0.0:
            from model.encoder import SigLIP2Frontend, SigLIPTextFrontend
            if not isinstance(self.image_online.patch_embed, SigLIP2Frontend):
                raise ValueError("teacher_memory_distill 要求 image_frontend=siglip2")
            if not isinstance(self.text_online.patch_embed, SigLIPTextFrontend):
                raise ValueError("teacher_memory_distill 要求 text_frontend=siglip2_text")
            if not cfg.freeze_vision or not cfg.freeze_text_tower:
                raise ValueError("teacher_memory_distill 要求冻结 SigLIP image/text 塔")
            capacity = int(getattr(cfg, "teacher_memory_capacity", 64))
            min_size = int(getattr(cfg, "teacher_memory_min_size", 8))
            if capacity < 2 or min_size < 1 or min_size > capacity:
                raise ValueError("teacher_memory_capacity/min_size 非法")
            image_teacher_dim = int(
                self.image_online.patch_embed.vision.config.hidden_size)
            text_teacher_dim = int(
                self.text_online.patch_embed.text.config.hidden_size)
            from model.optin.teacher_memory_distill import TeacherFeatureMemory
            self.teacher_memory_distill = TeacherFeatureMemory(
                capacity, cfg.dim, image_teacher_dim, text_teacher_dim)
        if getattr(cfg, "share_frontend_proj", False):
            self._tie_shared_frontend_projs()
        # DEV §4.1.14 / SPT：opt-in 无噪 Z 内状态路径输运（默认关闭时不建参数，旧路径逐位不变）。
        # 注册顺序放在 __init__ 末尾：新 opt-in 参数位于 model.parameters() 尾部，
        # 使旧 ckpt resume 时 optimizer 参数组前缀严格对应历史参数（C974 wiring）。
        self.spt = None
        if bool(getattr(cfg, "spt_enabled", False)):
            from model.optin.spt import SPTStatePath
            _spt_mode = str(getattr(cfg, "spt_input_mode", "auto") or "auto")
            if _spt_mode in ("", "none", "off"):
                _spt_mode = "auto"
            if _spt_mode not in ("auto", "query", "reader"):
                raise ValueError(
                    f"SPT spt_input_mode 只支持 auto|query|reader，收到 {_spt_mode}")
            if str(getattr(cfg, "cross_text_gen_point", "reader") or "reader") != "reader":
                raise ValueError("SPT 需要 cross_text_gen_point=reader")
            if int(getattr(cfg, "cross_txt_extra_slots", 0) or 0) > 0:
                raise ValueError("SPT 暂不支持 cross_txt_extra_slots>0")
            _spt_steps = int(getattr(cfg, "spt_steps", 0) or 0)
            _spt_max = int(getattr(cfg, "spt_max_steps", 4) or 4)
            if _spt_steps < 0 or _spt_steps > _spt_max:
                raise ValueError(f"SPT spt_steps={_spt_steps} 必须在 [0,{_spt_max}]")
            self.spt = SPTStatePath(
                cfg.dim,
                depth=int(getattr(cfg, "spt_depth", 4) or 4),
                heads=_decoder_heads(cfg.dim),
                mlp_ratio=float(getattr(cfg, "spt_mlp_ratio", 4.0) or 4.0),
                grad_checkpoint=bool(getattr(cfg, "spt_grad_checkpoint", False)),
                max_steps=_spt_max,
                step_min=float(getattr(cfg, "spt_step_min", 0.05)),
                step_max=float(getattr(cfg, "spt_step_max", 1.0)),
                stop_threshold=float(getattr(cfg, "spt_stop_threshold", 0.5)),
                gate_enabled=bool(getattr(cfg, "spt_gate_enabled", True)),
                gate_temperature=float(getattr(cfg, "spt_gate_temperature", 1.0)),
                gate_init_bias=float(getattr(cfg, "spt_gate_init_bias", 0.0)),
                z0_blend=(_spt_mode == "auto"),
            )
        # DEV §4.1.15：opt-in 源条件 AdaLN（默认关闭不建参数、旧路径逐位不变）。
        # 同样注册在 __init__ 末尾：新参数位于 model.parameters() 尾部，resume 旧 ckpt
        # 时 optimizer 按组前缀保留旧参数动量（C974 wiring 复用）。
        self.source_adaln = None
        if bool(getattr(cfg, "decoder_source_adaln", False)):
            from model.optin.source_adaln import SourceAdaLN
            self.source_adaln = SourceAdaLN(cfg.dim, int(cfg.depth))
            self.text_decoder._source_adaln_ref = [self.source_adaln]
        # DEV §4.1.16：opt-in MLSR 多层逐块源条件重读（默认关闭不建参数、旧路径逐位不变）。
        # 新参数同样注册在 __init__ 末尾，便于旧 ckpt resume 时 optimizer 前缀保留。
        self.block_source_attn = None
        if bool(getattr(cfg, "decoder_block_source_attn", False)):
            from model.optin.source_reread import SourceReRead
            _td_blocks = getattr(getattr(self.text_decoder, "decoder", None), "blocks", None)
            if _td_blocks is None or len(_td_blocks) != int(cfg.depth):
                raise ValueError(
                    "decoder_block_source_attn 需要 text_decoder blocks 数与 cfg.depth 一致"
                    f"（blocks={None if _td_blocks is None else len(_td_blocks)}, "
                    f"depth={int(cfg.depth)}）")
            self.block_source_attn = SourceReRead(
                cfg.dim, int(cfg.depth), _decoder_heads(cfg.dim))
            self.text_decoder._block_source_attn_ref = [self.block_source_attn]

    def _apply_frontend_proj_kind(self, encoder, seed):
        """按 cfg.frontend_proj_kind 替换 SigLIP patch_embed.proj。

        linear_iso 用冻结线性等距 W（WᵀW=I）保留教师内积；mlp 保持原状。
        只处理 SigLIP 前端；其他前端静默跳过。
        """
        kind = str(getattr(self.cfg, "frontend_proj_kind", "mlp"))
        if kind == "mlp":
            return
        if kind != "linear_iso":
            raise ValueError("frontend_proj_kind 只支持 mlp|linear_iso")
        from model.encoder import SigLIP2Frontend, SigLIPTextFrontend
        front = getattr(encoder, "patch_embed", None)
        if isinstance(front, SigLIP2Frontend):
            in_dim = int(front.vision.config.hidden_size)
        elif isinstance(front, SigLIPTextFrontend):
            in_dim = int(front.text.config.hidden_size)
        else:
            return
        proj = getattr(front, "proj", None)
        if proj is None:
            raise ValueError("linear_iso 需要 SigLIP patch_embed.proj")
        if isinstance(proj, nn.Linear):
            out_dim = int(proj.out_features)
        else:
            out_dim = int(proj[-1].out_features)
        from model.optin.isometric_proj import make_isometric_linear
        front.proj = make_isometric_linear(in_dim, out_dim, seed)

    def _tie_shared_frontend_projs(self):
        """share_frontend_proj 时把 text 的在线/目标/锚前端投影指向 image 的同一对象。

        加载旧 ckpt 时 image/text 可能各有一份投影权重；这里统一保留 image
        副本，避免两个对象在 EMA/冻结路径上再次分叉。只处理 SigLIP 前端的
        patch_embed.proj；其他前端/缺失模块静默跳过。
        """
        if not getattr(self.cfg, "share_frontend_proj", False):
            return
        for img_name, txt_name in (
                ("image_online", "text_online"),
                ("image_target", "text_target"),
                ("anchor_image", "anchor_text")):
            img_mod = getattr(self, img_name, None)
            txt_mod = getattr(self, txt_name, None)
            if img_mod is None or txt_mod is None:
                continue
            img_front = getattr(img_mod, "patch_embed", None)
            txt_front = getattr(txt_mod, "patch_embed", None)
            if img_front is None or txt_front is None:
                continue
            img_proj = getattr(img_front, "proj", None)
            if img_proj is not None and getattr(txt_front, "proj", None) is not None:
                txt_front.proj = img_proj

    def _reset_ac_buffer(self):
        """清空本 optimizer step 的 M̄ window 与只读诊断缓冲。

        token/位置缓冲只在完整诊断步更新；ema / calib 尺度跨 step 持久，不在此重置。
        """
        self.memory_bank.reset_window()
        self._ac_buf_tok_i = []
        self._ac_buf_tok_t = []
        self._pos_diag_i = None
        self._pos_diag_t = None
        self._paired_hsic_rows = []
        self._paired_contrast_rows = []
        self._teacher_cross_gram_rows = []
        self._sample_pending = {"image": [], "text": []}
        self._sample_step_rows = {"image": [], "text": []}
        self._teacher_key_pending = {
            "g_image": [], "g_text": [], "q_image": [], "q_text": []}
        self._frozen_bank_pending = {"image": [], "text": []}
        self._teacher_memory_pending = []
        self._residual_queue_pending = []
        self._residual_vicreg_pending = []
        self._source_donor_pending = []
        self._snc_donor_pending = []
        self._cross_cf_prev_image = None
        self._cross_ms_images = []
        self._pooled_mean_pr_rows = {"image": [], "text": []}
        self._sequence_mean_pending = {"image": [], "text": []}
        self._native_pool_teachers = None
        if self._native_pool_pending is not None:
            self._native_pool_pending = {}
        if self._cpd_text_pending is not None:
            self._cpd_text_pending = []
        if getattr(self, "_semantic_cone_pending", None) is not None:
            self._semantic_cone_pending = []

    def retract_text_head_polar(self) -> dict:
        """C196：把在线文本 head 的 W 替换为极分解 UVᵀ。

        必须在 ``optimizer.step()`` 之后、target EMA 之前调用。SVD 在 fp32
        no_grad 下执行；Adam 的 exp_avg/exp_avg_sq 不重置，因此下一步的一阶/
        二阶矩仍对应回拉前的梯度。只支持普通 2D ``nn.Linear``。
        """
        if not bool(getattr(self.cfg, "text_head_polar_retract", False)):
            return {}
        head = self.text_online.head
        weight = getattr(head, "weight", None)
        if weight is None or weight.ndim != 2:
            raise ValueError("text_head_polar_retract 需要普通 2D text head.weight")
        if not weight.requires_grad:
            raise ValueError("text_head_polar_retract 与 freeze_text_head 不能同时使用")
        with torch.no_grad():
            w = weight.detach().float()
            u, _s, vh = torch.linalg.svd(w, full_matrices=False)
            projected = (u @ vh).to(dtype=weight.dtype)
            before = float((w @ w.t() - torch.eye(w.shape[0], device=w.device)).abs().max())
            weight.copy_(projected)
            after = float((weight.detach().float() @ weight.detach().float().t()
                           - torch.eye(w.shape[0], device=w.device)).abs().max())
        return {"before_gram_max_err": before, "after_gram_max_err": after}

    def commit_sample_queue(self):
        """optimizer step 后把本 step 的全局 pooled Z 行提交到 B=1 FIFO 队列。

        pending 由前向按 microbatch 累积，保存的是 rank-major 的全局行；所有 rank
        提交相同顺序，队列因此保持一致。eval/推理不调用本函数。
        """
        if self.sample_queue_image is None:
            return
        if self.hard_pair_token_bank is not None:
            hp = self._hard_pair_pending
            if hp.get("tokens"):
                tokens = torch.cat(hp["tokens"], dim=0)
                valid = torch.cat(hp["valid"], dim=0)
                keys = torch.cat(hp["keys"], dim=0)
                teacher = None
                if hp.get("teacher"):
                    teacher = torch.cat(hp["teacher"], dim=0)
                    if int(teacher.size(0)) != int(tokens.size(0)):
                        teacher = None
                self.hard_pair_token_bank.update(tokens, valid, keys, teacher)
            self._hard_pair_pending = {
                "tokens": [], "valid": [], "keys": [], "teacher": []}
        if self.hard_pair_text_token_bank is not None:
            hpt = self._hard_pair_text_pending
            if hpt.get("tokens"):
                tokens = torch.cat(hpt["tokens"], dim=0)
                valid = torch.cat(hpt["valid"], dim=0)
                keys = torch.cat(hpt["keys"], dim=0)
                teacher = None
                if hpt.get("teacher"):
                    teacher = torch.cat(hpt["teacher"], dim=0)
                    if int(teacher.size(0)) != int(tokens.size(0)):
                        teacher = None
                self.hard_pair_text_token_bank.update(
                    tokens, valid, keys, teacher)
            self._hard_pair_text_pending = {
                "tokens": [], "valid": [], "keys": [], "teacher": []}
        if getattr(self, "conditional_memory", None) is not None:
            rows_i = self._sample_pending.get("image") or []
            rows_t = self._sample_pending.get("text") or []
            if rows_i and rows_t:
                ii = torch.cat(rows_i, dim=0)
                tt = torch.cat(rows_t, dim=0)
                n = min(int(ii.size(0)), int(tt.size(0)))
                if n > 0:
                    ta = self._teacher_audit_pending
                    ta_ready = (
                        bool(ta.get("teacher_image")) and bool(ta.get("teacher_text"))
                        and bool(ta.get("student_image")) and bool(ta.get("student_text")))
                    if ta_ready:
                        ti = torch.cat(ta["teacher_image"], dim=0)
                        ttg = torch.cat(ta["teacher_text"], dim=0)
                        si = torch.cat(ta["student_image"], dim=0)
                        st = torch.cat(ta["student_text"], dim=0)
                        if min(int(ti.size(0)), int(ttg.size(0)),
                               int(si.size(0)), int(st.size(0))) >= n:
                            self.conditional_memory.update(
                                ii[:n], tt[:n],
                                teacher_image=ti[:n], teacher_text=ttg[:n],
                                student_image=si[:n], student_text=st[:n])
                        else:
                            self.conditional_memory.update(ii[:n], tt[:n])
                    else:
                        self.conditional_memory.update(ii[:n], tt[:n])
            self._sample_pending["image"] = []
            self._sample_pending["text"] = []
            self._teacher_audit_pending = {
                "teacher_image": [], "teacher_text": [],
                "student_image": [], "student_text": []}
            return
        for mod, queue in (("image", self.sample_queue_image),
                          ("text", self.sample_queue_text)):
            rows = self._sample_pending.get(mod) or []
            if rows:
                queue.enqueue(torch.cat(rows, dim=0))
            self._sample_pending[mod] = []

    def commit_teacher_key_queue(self):
        """optimizer step 后提交 §2.2.36 的教师 g 与投影 query 行。

        key 队列保存冻结教师 g，query 队列只用于中心化均值；两者都只在训练
        前向中累积，eval/推理不调用本函数。
        """
        if self.teacher_key_head is None and self.token_readout_image is None:
            self._teacher_key_pending = {
                "g_image": [], "g_text": [], "q_image": [], "q_text": []}
            return
        for name, queue in (
                ("g_image", self.teacher_key_queue_image),
                ("g_text", self.teacher_key_queue_text),
                ("q_image", self.teacher_key_q_queue_image),
                ("q_text", self.teacher_key_q_queue_text)):
            rows = self._teacher_key_pending.get(name) or []
            if rows:
                queue.enqueue(torch.cat(rows, dim=0))
            self._teacher_key_pending[name] = []

    def commit_cross_pred_pool_queue(self):
        """optimizer step 后提交 §2.2.50 的 cross-pred target pooled 行。"""
        if self.cross_pred_pool_queue_image is None:
            self._cross_pred_pool_pending = {"image": [], "text": []}
            return
        for mod, queue in (("image", self.cross_pred_pool_queue_image),
                           ("text", self.cross_pred_pool_queue_text)):
            rows = self._cross_pred_pool_pending.get(mod) or []
            if rows:
                queue.enqueue(torch.cat(rows, dim=0))
            self._cross_pred_pool_pending[mod] = []

    def commit_sample_slot_queue(self):
        """optimizer step 后提交 §2.2.52 的共享槽行 `[K,d]`。"""
        if getattr(self, "sample_slot_queue_image", None) is None:
            self._sample_slot_pending = {"image": [], "text": []}
            return
        for mod, queue in (("image", self.sample_slot_queue_image),
                           ("text", self.sample_slot_queue_text)):
            rows = self._sample_slot_pending.get(mod) or []
            if rows:
                queue.enqueue(torch.cat(rows, dim=0))
            self._sample_slot_pending[mod] = []

    def commit_frozen_bank_queue(self):
        """optimizer step 后提交 §2.2.36 4f / §2.2.38 的原始教师 pooled 特征行。"""
        if self.frozen_bank_head is None:
            self._frozen_bank_pending = {"image": [], "text": []}
            return
        for mod, queue in (("image", self.frozen_bank_queue_image),
                           ("text", self.frozen_bank_queue_text)):
            rows = self._frozen_bank_pending.get(mod) or []
            if rows:
                queue.enqueue(torch.cat(rows, dim=0))
            self._frozen_bank_pending[mod] = []

    def commit_teacher_memory(self):
        """optimizer step 后把本 step 的配对学生/教师行提交到冻结教师记忆。"""
        if self.teacher_memory_distill is None:
            self._teacher_memory_pending = []
            return
        rows = self._teacher_memory_pending
        if rows:
            self.teacher_memory_distill.enqueue(
                torch.cat([r[0] for r in rows], dim=0),
                torch.cat([r[1] for r in rows], dim=0),
                torch.cat([r[2] for r in rows], dim=0),
                torch.cat([r[3] for r in rows], dim=0))
        self._teacher_memory_pending = []

    def commit_residual_queue(self):
        """optimizer step 后提交本 step 的配对行到残差记忆（NCE / VICReg）。

        与 ``commit_teacher_memory`` 同一时序：损失只读历史队列，当前 step 的
        行在参数更新后才入队，因此负例/统计永远不含当前正例本身。
        """
        for name, module_attr, pending_attr in (
                ("residual_queue", "residual_queue", "_residual_queue_pending"),
                ("residual_vicreg", "residual_vicreg", "_residual_vicreg_pending")):
            module = getattr(self, module_attr, None)
            rows = getattr(self, pending_attr, [])
            setattr(self, pending_attr, [])
            if module is None or not rows:
                continue
            module.commit(
                torch.cat([r[0] for r in rows], dim=0),
                torch.cat([r[1] for r in rows], dim=0),
                torch.cat([r[2] for r in rows], dim=0))

    def commit_cross_spectrum(self):
        """optimizer step 后把本 step 的配对 pooled Z 写进跨 step 协方差记忆。"""
        module = getattr(self, "cross_spectrum", None)
        rows = getattr(self, "_cross_spectrum_pending", [])
        self._cross_spectrum_pending = []
        if module is None or not rows:
            return 0
        return module.commit(torch.cat([r[0] for r in rows], dim=0),
                             torch.cat([r[1] for r in rows], dim=0))

    def commit_pooled_spectral_band(self, step):
        """optimizer step 后：把本 step 的池化行写进记忆，并按周期刷新收缩映射。"""
        module = getattr(self, "pooled_spectral_band", None)
        rows = getattr(self, "_pooled_band_pending", [])
        self._pooled_band_pending = []
        info = {}
        if module is None:
            return info
        if rows:
            module.observe(torch.cat(rows, dim=0))
        if module.should_solve(step):
            info = module.solve()
        self.last_pooled_band_info = dict(info)
        return info

    def commit_cross_modal_bridge(self, step):
        """optimizer step 后把本 step 的配对 pooled Z 写进桥记忆，并按周期刷新 R。

        返回诊断 dict（未启用时为空）。`step` 是全局 optimizer step，用于
        `solve_every` 周期；写入与求解都在 `no_grad` 下完成，不改梯度路径。
        """
        module = getattr(self, "cross_modal_bridge", None)
        rows = getattr(self, "_cross_modal_bridge_pending", [])
        self._cross_modal_bridge_pending = []
        info = {}
        if module is None:
            return info
        if rows:
            module.observe(torch.cat([r[0] for r in rows], dim=0),
                           torch.cat([r[1] for r in rows], dim=0))
        if module.should_solve(step):
            info = module.solve()
        self.last_cross_modal_bridge_info = dict(info)
        return info

    def commit_source_donor(self):
        """optimizer step 后把本 step 的图像 token Z 写入 donor bank。"""
        bank = getattr(self, "source_donor_bank", None)
        rows = self._source_donor_pending
        self._source_donor_pending = []
        if bank is None or not rows:
            return
        bank.enqueue(torch.cat([r[0] for r in rows], dim=0),
                     torch.cat([r[1] for r in rows], dim=0))

    def commit_snc_donor(self):
        """optimizer step 后把本 step 的 (图像 Z, valid, 答案 id) 写入 SNC 队列。

        只在真正完成一次 optimizer step 后调用（与 ``commit_source_donor`` 同处），
        因此队列里的行都来自已更新的模型，不会出现同 step 自反例。
        """
        bank = getattr(self, "snc_donor_bank", None)
        rows = getattr(self, "_snc_donor_pending", [])
        self._snc_donor_pending = []
        if bank is None or not rows:
            return
        bank.enqueue(torch.cat([r[0] for r in rows], dim=0),
                     torch.cat([r[1] for r in rows], dim=0),
                     torch.cat([r[2] for r in rows], dim=0))

    def commit_sequence_mean_memory(self, step):
        """Commit this optimizer step's detached means after a successful update."""
        if not self.sequence_mean_memory.enabled:
            self._sequence_mean_pending = {"image": [], "text": []}
            return
        self.sequence_mean_memory.commit(self._sequence_mean_pending, step)
        self._sequence_mean_pending = {"image": [], "text": []}

    def commit_native_pool_means(self):
        """optimizer step 后提交本 step 的 pooled 均值（C43，DEV §2.2.16-c43）。

        pending 只保存 detach 的逐模态 sum/count；DDP 先归约再更新 fp32 buffer。
        首步直接赋值，之后按 cfg.native_pool_residual_alpha 做 EMA。未提交的步内
        pending 不入 checkpoint，resume 从上次已提交均值继续，不伪造精确窗口。
        """
        if not self._native_pool_pending:
            return
        import torch.distributed as dist
        keys = sorted(self._native_pool_pending)
        if dist.is_available() and dist.is_initialized():
            for key in keys:
                for tensor in self._native_pool_pending[key]:
                    dist.all_reduce(tensor)
        alpha = float(getattr(self.cfg, "native_pool_residual_alpha", 0.1))
        for key in keys:
            sum_z, sum_proj, sum_teacher, count = self._native_pool_pending[key]
            if float(count) <= 0:
                continue
            values = (sum_z / count, sum_proj / count, sum_teacher / count)
            initialized = getattr(self, f"np_mean_initialized_{key}")
            for kind, value in zip(("z", "proj", "teacher"), values):
                buffer = getattr(self, f"np_{kind}_mean_{key}")
                value = value.to(device=buffer.device, dtype=torch.float32)
                if bool(initialized.item()):
                    buffer.mul_(1.0 - alpha).add_(value, alpha=alpha)
                else:
                    buffer.copy_(value)
            initialized.fill_(True)
        self._native_pool_pending = {}
        self.commit_cpd_text_nomask_mean()

    def commit_semantic_cone_means(self):
        """optimizer step 后提交语义锥的 masked-mean pooled 均值（DEV §2.2.119.4）。

        与 commit_native_pool_means 同构：pending 只存 detach 的逐模态 sum/count，
        DDP 先归约，首步直接赋值、之后按 cfg.semantic_cone_mean_alpha 做 EMA。
        专用缓冲不能与 np_z_mean_*（sample_pooled 空间）混用。
        """
        pending = getattr(self, "_semantic_cone_pending", None)
        if not pending:
            return
        import torch.distributed as dist
        if dist.is_available() and dist.is_initialized():
            for row in pending:
                for tensor in row:
                    dist.all_reduce(tensor)
        sum_i = sum(row[0] for row in pending)
        sum_t = sum(row[1] for row in pending)
        count = float(sum(float(row[2]) for row in pending))
        self._semantic_cone_pending = []
        if count <= 0.0:
            return
        alpha = float(getattr(self.cfg, "semantic_cone_mean_alpha", 0.1))
        initialized = getattr(self, "cone_mean_initialized", None)
        if initialized is None:
            return
        for name, value in (("cone_z_mean_image", sum_i / count),
                            ("cone_z_mean_text", sum_t / count)):
            buffer = getattr(self, name)
            value = value.to(device=buffer.device, dtype=torch.float32)
            if bool(initialized.item()):
                buffer.mul_(1.0 - alpha).add_(value, alpha=alpha)
            else:
                buffer.copy_(value)
        initialized.fill_(True)

    def apply_pooled_frame(self, z):
        """DEV §2.2.154/§2.2.155：把文本 pooled Z 投到图像坐标；未启用时逐位返回输入。

        流式帧（§2.2.155）的 `weight` 是 buffer：导出/推理前若矩已更新但未重算，
        先做一次闭式 refresh，保证 ckpt 里的帧与累计矩一致。
        """
        pf = getattr(self, "pooled_frame", None)
        if pf is None:
            return z
        refresh = getattr(pf, "refresh_if_dirty", None)
        if refresh is not None:
            refresh()
        return z @ pf.weight.t()

    def apply_teacher_anchor(self, z_image, z_text):
        """§2.2.156：把两侧 pooled Z 投到教师空间；未启用/未拟合时返回 ``None``。"""
        ta = getattr(self, "teacher_anchor", None)
        if ta is None:
            return None
        return ta.apply(z_image, z_text)

    def commit_cpd_text_nomask_mean(self):
        """Commit the separate no-mask CPD text-teacher EMA once per step."""
        if not self._cpd_text_pending:
            return
        import torch.distributed as dist
        pending = torch.stack([row[0] for row in self._cpd_text_pending]).sum(dim=0)
        count = torch.stack([row[1] for row in self._cpd_text_pending]).sum()
        if dist.is_available() and dist.is_initialized():
            dist.all_reduce(pending)
            dist.all_reduce(count)
        if float(count.item()) > 0:
            value = (pending / count).to(
                device=self.cpd_text_nomask_teacher_mean.device,
                dtype=torch.float32)
            alpha = float(getattr(self.cfg, "native_pool_residual_alpha", 0.1))
            if bool(self.cpd_text_nomask_mean_initialized.item()):
                self.cpd_text_nomask_teacher_mean.mul_(1.0 - alpha).add_(
                    value, alpha=alpha)
            else:
                self.cpd_text_nomask_teacher_mean.copy_(value)
            self.cpd_text_nomask_mean_initialized.fill_(True)
        self._cpd_text_pending = []

    def maybe_update_gauge(self, step):
        """DEV (10p)：用 FIFO 里最近 ≥track_rows 对 pooled 行闭式重估帧。

        `R ← polar(XcᵀYc) · R`（左乘增量帧）；更新后清空 FIFO（旧行在旧帧里）。
        只在 step 为 `track_every` 的整数倍且行数足够时执行；返回本次是否更新。
        """
        rows = getattr(self, "_gauge_rows", None)
        every = int(getattr(self.cfg, "image_gauge_fix_track_every", 0) or 0)
        if rows is None or every <= 0 or step is None:
            return False
        if (int(step) + 1) % every != 0:
            return False
        need = int(getattr(self.cfg, "image_gauge_fix_track_rows", 256) or 0)
        zi = torch.cat(rows["image"], dim=0).float()
        zt = torch.cat(rows["text"], dim=0).float()
        n = min(zi.size(0), zt.size(0))
        if n < need:
            return False
        zi = zi[-n:]
        zt = zt[-n:]
        xc = zi - zi.mean(0, keepdim=True)
        yc = zt - zt.mean(0, keepdim=True)
        u, _, vt = torch.linalg.svd(xc.t() @ yc, full_matrices=False)
        # 行约定：特征 z = z_raw @ R_old；增量 Δ 把当前帧里的 X 转到 Y（X @ Δ ≈ Y），
        # 故新总帧必须是 R_old @ Δ（不是 Δ @ R_old——两者只在 R_old=I 时相同）。
        self._gauge_R = self._gauge_R @ (u @ vt)
        self._gauge_cache = None
        rows["image"].clear()
        rows["text"].clear()
        return True

    def _apply_gauge_frame(self, step=None):
        """DEV (10p)：把当前 gauge 帧（含 ramp）写到两个图像编码器。

        `R_t = polar((1−t)I + t R0)`，`t=(step+1)/ramp`；`step=None` 或 `t≥1` 用 R0。
        帧是闭式估计的正交矩阵：无梯度、不持久、不进 state_dict；两个编码器同帧，
        保证 JEPA target 与 online 在同一坐标系。
        """
        R0 = getattr(self, "_gauge_R", None)
        if R0 is None:
            return
        ramp = int(getattr(self.cfg, "image_gauge_fix_ramp_steps", 20) or 0)
        s = None if step is None else int(step)
        key = (s, id(R0))
        if getattr(self, "_gauge_cache", None) == key:
            return
        if ramp > 0 and s is not None and s + 1 < ramp:
            t = float(s + 1) / float(ramp)
            eye = torch.eye(R0.size(0), dtype=R0.dtype)
            u, _, vt = torch.linalg.svd((1.0 - t) * eye + t * R0)
            Rt = u @ vt
        else:
            Rt = R0
        self.image_online.gauge_R = Rt
        self.image_target.gauge_R = Rt
        self._gauge_cache = key

    def semantic_block(self, teacher_i, teacher_t):
        """DEV §2.2.171：把冻结教师 pooler 投到共享锚定空间（detach，无梯度）。

        两侧用**同一个** `semantic_anchor_proj`；k=教师维时 P 为方阵，余弦逐位不变。
        该块的用途只有样本级语义读出（检索/探针），**不得**进入 JEPA 预测/重建/decoder。
        """
        if getattr(self, "semantic_anchor_proj", None) is None:
            raise RuntimeError(
                "semantic_block 需要 semantic_anchor_block=True")
        proj = self.semantic_anchor_proj
        ti = teacher_i.detach().float()
        tt = teacher_t.detach().float()
        if ti.size(-1) != proj.size(1) or tt.size(-1) != proj.size(1):
            raise ValueError(
                f"教师维与 semantic_anchor_teacher_dim 不一致："
                f"{ti.size(-1)}/{tt.size(-1)} vs {proj.size(1)}")
        return ti @ proj.t(), tt @ proj.t()

    def forward(self, img, txt, pad_id=None, mask_id=None, step=None, total_steps=None,
                mode="pretrain", drift=None, mbar_delta=None, diagnostics=True,
                return_contrib=False, return_weighted=False, global_micro_step=None,
                region_meta=None, joint_window_recorder=None,
                good_view_img=None, good_view_txt=None, image_keys=None,
                micro_index=None, grad_accum=None, sbpt_loss_mask=None,
                text_alignment_mask=None):
        """训练前向。mode="pretrain"：编码→对齐/推理→解码（§2-§5）；
        mode="flow"：只训速度场 v_ψ（§4.2(e)），冻结 E_ξ/E_θ，仅 velocity 产生梯度。

        包成 model(...) 使 loss 出自 model.forward，从而能被
        torch.nn.parallel.DistributedDataParallel 正确包裹并同步梯度（直接调用
        image_online/text_decoder 等子模块会绕过 DDP 梯度同步）。
        """
        if mode == "flow":
            return self._forward_flow(img, txt, pad_id=pad_id)
        from training.losses import forward_losses
        self._apply_gauge_frame(step)

        return forward_losses(self, img, txt, pad_id, mask_id, step=step,
                              total_steps=total_steps, drift=drift, mbar_delta=mbar_delta,
                              diagnostics=diagnostics, return_contrib=return_contrib,
                              return_weighted=return_weighted,
                              global_micro_step=global_micro_step,
                              region_meta=region_meta,
                              joint_window_recorder=joint_window_recorder,
                              good_view_img=good_view_img,
                              good_view_txt=good_view_txt,
                              image_keys=image_keys,
                              micro_index=micro_index,
                              grad_accum=grad_accum,
                              sbpt_loss_mask=sbpt_loss_mask,
                              text_alignment_mask=text_alignment_mask,
                              source_gate=bool(getattr(self.cfg, "source_gate_value", False)))

    def _forward_flow(self, img, txt, pad_id=None):
        """Flow 阶段：冻结 online 条件与目标分布，只训练速度场。"""
        if self.velocity is None:
            raise ValueError("Flow 阶段需要 flow_enabled=True（模型未启用速度场 v_ψ）。")
        self._apply_gauge_frame(None)
        with torch.no_grad():
            img_tgt, valid_i = self.image_target(img)
            txt_tgt, valid_t = self.text_target(txt, pad_id=pad_id)
            img_cond, _ = self.image_online(img)
            txt_cond, _ = self.text_online(txt, pad_id=pad_id)
        flow = (flow_loss(self.velocity, img_tgt, target_valid=valid_i)
                + flow_loss(self.velocity, txt_tgt, target_valid=valid_t))
        flow_cond = torch.zeros((), device=img_tgt.device)
        if self.cfg.flow_cond_enabled:
            flow_cond = (
                conditional_flow_loss(self.velocity, txt_cond, img_tgt,
                                      source_valid=valid_t, target_valid=valid_i)
                + conditional_flow_loss(self.velocity, img_cond, txt_tgt,
                                        source_valid=valid_i, target_valid=valid_t)
            )
        loss = self.cfg.flow_weight * flow + self.cfg.flow_cond_weight * flow_cond
        # 与 pretrain 分支一致返回三元组 (loss, parts, stats)；flow 阶段暂无额外诊断统计。
        return loss, {"flow": flow, "flow_cond": flow_cond}, {}

    def apply_head_frame_init(self):
        """DEV §2.2.182（C569）：把帧基写入 image/text 的 online/target/anchor head。

        纯初始化：不新增参数、不改前向。默认 ``cfg.head_frame_init`` 为空时不做任何事。
        每个模态独立构造 ``W = [Q^T; 残差补块^T]``（固定 seed 的补块），因此三个副本
        （online / EMA target / 冻结 anchor）都落在同一帧保持初始化上；``init-from``
        加载旧 ckpt 后需要再次调用它，否则同形 ``head.weight`` 会被覆盖（C569 首轮
        image 侧即此故障）。文本头若为 LowRankJLHead 则覆盖其固定 ``base`` 并把残差
        清零，使前向在初始化时正好是 ``W h``。
        ARTIFACT §2.2.199：artifact 的 ``image``/``text`` 可以是**非正交**坐标保持
        矩阵（``W_raw``）；此时用 ``pinv(Q)`` 构造正交补块，并可选读取
        ``{mod}_bias`` 写入 head bias 前 k 维（旧正交 artifact 仍走原逐位路径）。
        """
        _hfi = str(getattr(self.cfg, "head_frame_init", "") or "")
        if not _hfi:
            return
        _hfk = torch.load(_hfi, map_location="cpu", weights_only=False)
        _hd = int(self.cfg.dim)
        _hdi = int(getattr(self.cfg, "hidden_dim", 0) or self.cfg.dim)
        for _mod, _names in (
                ("image", ("image_online", "image_target", "anchor_image")),
                ("text", ("text_online", "text_target", "anchor_text"))):
            _Q = _hfk[_mod].float()
            _k = int(_Q.size(1))
            if int(_Q.size(0)) != _hdi:
                raise ValueError(
                    f"head_frame_init[{_mod}] 宽 {int(_Q.size(0))} != hidden_dim {_hdi}")
            if not 0 < _k < _hd:
                raise ValueError(
                    f"head_frame_init[{_mod}] k={_k} 必须在 (0, dim={_hd}) 内")
            _gen = torch.Generator(device="cpu").manual_seed(
                int(getattr(self.cfg, "head_frame_init_seed", 0) or 20261216))
            _r = torch.randn(_hdi, _hd - _k, generator=_gen, dtype=torch.float64)
            _q64 = _Q.double()
            # 正交帧保持旧投影逐位路径；非正交 W_raw 帧（DEV §2.2.199）用
            # 伪逆把随机补块投影到列空间正交补，保证补块与帧方向正交。
            _gram_err = float(torch.max(torch.abs(
                _q64.t() @ _q64 - torch.eye(_k, dtype=torch.float64))).item())
            if _gram_err < 1e-4:
                _r = _r - _q64 @ (_q64.t() @ _r)
            else:
                _r = _r - _q64 @ (torch.linalg.pinv(_q64) @ _r)
            _comp, _ = torch.linalg.qr(_r)
            _w = torch.cat([_Q.t(), _comp.t().float()], dim=0)  # [dim, hidden_dim]
            _bias_h = None
            try:
                _bias_h = _hfk.get(f"{_mod}_bias")
            except AttributeError:
                _bias_h = None
            for _name in _names:
                _enc = getattr(self, _name, None)
                if _enc is None:
                    continue
                _head = _enc.head
                with torch.no_grad():
                    if isinstance(_head, nn.Linear):
                        if tuple(_head.weight.shape) != (_hd, _hdi):
                            raise ValueError(
                                f"{_name} head.weight 形状 {tuple(_head.weight.shape)} "
                                f"与 ({_hd}, {_hdi}) 不一致")
                        _head.weight.copy_(_w)
                        if _head.bias is not None:
                            _head.bias.zero_()
                            if _bias_h is not None:
                                _head.bias[: _k].copy_(_bias_h.float())
                    elif hasattr(_head, "base"):
                        # LowRankJLHead：固定 JL 基 + 可训练低秩残差；覆盖 base 即可，
                        # 残差 v 初值为 0 ⇒ 前向在 init 时正好是 W h。
                        if tuple(_head.base.shape) != (_hd, _hdi):
                            raise ValueError(
                                f"{_name} head.base 形状 {tuple(_head.base.shape)} "
                                f"与 ({_hd}, {_hdi}) 不一致")
                        _head.base.copy_(_w)
                        if getattr(_head, "bias", None) is not None:
                            _head.bias.zero_()
                            if _bias_h is not None:
                                _head.bias[: _k].copy_(_bias_h.float())
                    else:
                        raise ValueError(
                            f"{_name} head 类型 {type(_head).__name__} 不支持帧初始化；"
                            "请用 --text-head-lowrank-rank 0 或线性头")
                _af = getattr(_enc, "adaptive_frame", None)
                if _af is not None and _af.sync_readout:
                    # online/target/anchor 的 head 都刚被同一 W_raw 覆盖，分别重定 C/c；
                    # 强制清空旧 ready，避免 init-from 携带的旧参考阻止重标定。
                    _af.readout_ready.fill_(False)
                    _af.initialize_readout(_head)

    def _adaptive_sync_encoders(self, include_targets=True):
        if str(getattr(self.cfg, "adaptive_frame", "off") or "off") == "off":
            return []
        names = ["image_online", "text_online"]
        if include_targets:
            names += ["image_target", "text_target", "anchor_image", "anchor_text"]
        return [(name, enc) for name in names
                if (enc := getattr(self, name, None)) is not None
                and getattr(enc, "adaptive_frame", None) is not None]

    def recalibrate_adaptive_readouts(self):
        """init-from 覆盖任意 head 后，以最终权重重建各副本自己的 C/c。"""
        if not bool(getattr(self.cfg, "adaptive_frame_sync_readout", False)):
            return
        for _name, enc in self._adaptive_sync_encoders(include_targets=True):
            enc.adaptive_frame.readout_ready.fill_(False)
            enc.adaptive_frame.initialize_readout(enc.head)

    def project_adaptive_readout_grads(self):
        """C651：累积梯度完成后、裁剪前投影当前 U 的保护 head 分量。"""
        if not bool(getattr(self.cfg, "adaptive_frame_sync_readout", False)):
            return False
        for _name, enc in self._adaptive_sync_encoders(include_targets=False):
            enc.adaptive_frame.project_readout_grads(enc.head)
        return True

    def enforce_adaptive_readout_sync(self):
        """C651：optimizer 后恢复 UᵀW=C、bU=c，并返回最大回缩前误差。"""
        if not bool(getattr(self.cfg, "adaptive_frame_sync_readout", False)):
            return 0.0
        err = 0.0
        for _name, enc in self._adaptive_sync_encoders(include_targets=False):
            af = enc.adaptive_frame
            af.enforce_readout_sync(enc.head)
            err = max(err, float(af.last_readout_coord_err))
        return err

    def _protected_head_modules(self, mode="freeze"):
        """返回 (mod, online head, k)；两种保护更新都要求带 bias 的 nn.Linear。"""
        k = int(getattr(self.cfg, "pooled_protect_rank", 0) or 0)
        if k <= 0:
            raise ValueError(f"{mode}_protected_head 需要 pooled_protect_rank>0")
        out = []
        for mod in ("image", "text"):
            enc = getattr(self, f"{mod}_online", None)
            if enc is None:
                continue
            head = getattr(enc, "head", None)
            if not isinstance(head, nn.Linear) or head.bias is None:
                raise ValueError(
                    f"{mode}_protected_head 要求 {mod}_online.head 为带 bias 的 nn.Linear，"
                    f"实际 {type(head).__name__}")
            if int(head.weight.size(0)) < k:
                raise ValueError(
                    f"{mode}_protected_head: {mod}_online.head 行数 "
                    f"{int(head.weight.size(0))} < k={k}")
            if mode == "subspace":
                matrix = getattr(enc, "pooled_protect", None)
                if matrix is None:
                    raise ValueError(
                        f"subspace_protected_head 需要 {mod}_online.pooled_protect；"
                        "请提供与训练一致的 pooled_protect_basis")
            out.append((mod, head, k))
        return out

    def install_protected_head_freeze(self):
        """DEV §2.2.200 / C623：快照 online 保护 head 前 k 行/bias，供每 step 恢复。"""
        if not bool(getattr(self.cfg, "freeze_protected_head", False)):
            return
        snap = {}
        for _mod, head, k in self._protected_head_modules("freeze"):
            snap[id(head)] = (
                head.weight[:k].detach().clone(),
                head.bias[:k].detach().clone(),
            )
        self._protected_head_snapshot = snap
        self._protected_head_k = int(getattr(self.cfg, "pooled_protect_rank", 0) or 0)

    def enforce_protected_head_freeze(self):
        """把 online 保护 head 前 k 行/bias 恢复为 install 时快照（幂等）。"""
        if not bool(getattr(self.cfg, "freeze_protected_head", False)):
            return False
        snap = getattr(self, "_protected_head_snapshot", None)
        if not snap:
            self.install_protected_head_freeze()
            snap = getattr(self, "_protected_head_snapshot", None)
        if not snap:
            return False
        k = int(getattr(self, "_protected_head_k", 0) or 0)
        with torch.no_grad():
            for _mod, head, _ in self._protected_head_modules("freeze"):
                w, b = snap[id(head)]
                head.weight[:k].copy_(
                    w.to(device=head.weight.device, dtype=head.weight.dtype))
                head.bias[:k].copy_(
                    b.to(device=head.bias.device, dtype=head.bias.dtype))
        return True

    def install_protected_head_subspace(self):
        """DEV §2.2.207：标定 ``Q W0`` / ``Q b0``，启用仿射子空间更新解耦。

        Q 的行是保护读出泛函空间的标准正交基。快照只存在于本次运行：
        新 ``--init-from`` 在 apply_head_frame_init 后安装；``--resume``
        在加载 ckpt 后安装，因此续训以恢复出的当前受保护坐标为基准。
        """
        if not bool(getattr(self.cfg, "subspace_protected_head", False)):
            return
        from .encoder import protected_readout_basis
        snap = {}
        for mod, head, k in self._protected_head_modules("subspace"):
            matrix = getattr(getattr(self, f"{mod}_online"), "pooled_protect")
            q = protected_readout_basis(matrix, k).to(
                device=head.weight.device, dtype=torch.float32)
            w0 = head.weight.detach().float()
            b0 = head.bias.detach().float()
            snap[id(head)] = {
                "q": q,
                "weight": q @ w0,
                "bias": b0 @ q.t(),
                "modality": mod,
            }
        self._protected_subspace_snapshot = snap

    def _protected_subspace_state(self):
        snap = getattr(self, "_protected_subspace_snapshot", None)
        if not snap:
            self.install_protected_head_subspace()
            snap = getattr(self, "_protected_subspace_snapshot", None)
        return snap or {}

    def project_protected_head_grads(self):
        """梯度裁剪前删去 ``Q W`` / ``Q b`` 方向的不可用梯度。

        必须在全部 microbatch backward 完成、梯度累积之后调用。只改 ``grad``，
        不改参数、优化器状态或 DDP 通信；DDP 梯度 all-reduce 已在 backward 内
        完成，因此各 rank 使用相同 Q 与相同投影。
        """
        if not bool(getattr(self.cfg, "subspace_protected_head", False)):
            return False
        snap = self._protected_subspace_state()
        with torch.no_grad():
            for _mod, head, _k in self._protected_head_modules("subspace"):
                state = snap[id(head)]
                q = state["q"]
                wgrad = head.weight.grad
                if wgrad is not None:
                    qg = q @ wgrad.float()
                    wgrad.sub_((q.t() @ qg).to(dtype=wgrad.dtype))
                bgrad = head.bias.grad
                if bgrad is not None:
                    qg = bgrad.float() @ q.t()
                    bgrad.sub_((qg @ q).to(dtype=bgrad.dtype))
        return True

    def enforce_protected_head_subspace(self):
        """优化器/weight decay 后回缩，使 ``Q W``、``Q b`` 回到标定值。

        不假设 Adam 更新位于正交补：逐元素二阶矩和 weight decay 都会把已投影
        的梯度重新引入保护分量，因此 step 后回缩是不变性的必要第二道处理。
        """
        if not bool(getattr(self.cfg, "subspace_protected_head", False)):
            return False
        snap = self._protected_subspace_state()
        max_coord_err = 0.0
        with torch.no_grad():
            for _mod, head, _k in self._protected_head_modules("subspace"):
                state = snap[id(head)]
                q = state["q"]
                w = head.weight.float()
                b = head.bias.float()
                max_coord_err = max(
                    max_coord_err,
                    float((q @ w - state["weight"]).abs().max().item()),
                    float((b @ q.t() - state["bias"]).abs().max().item()))
                head.weight.add_(
                    (q.t() @ (state["weight"] - q @ w)).to(head.weight.dtype))
                head.bias.add_(
                    ((state["bias"] - b @ q.t()) @ q).to(head.bias.dtype))
        self._protected_subspace_last_coord_err = max_coord_err
        return True

    @torch.no_grad()
    def update_z_output_center(self, img_tokens, valid_i, txt_tokens, valid_t):
        """§2.2.217 B1：microbatch 末端更新 online μ 并同步 EMA target μ。"""
        if not bool(getattr(self.cfg, "z_output_center", False)):
            return
        for mod, tok, val in (("image", img_tokens, valid_i),
                              ("text", txt_tokens, valid_t)):
            online = getattr(self, f"{mod}_online", None)
            if online is None or not getattr(online, "z_output_center", False):
                continue
            online.update_z_output_mean(tok, val)
            target = getattr(self, f"{mod}_target", None)
            if target is not None and getattr(target, "z_output_center", False):
                target.sync_z_output_mean_from(online)

    def load_state_dict_for_restore(self, state_dict, *, strict=True):
        """恢复在线权重，兼容 compile / DDP 与旧版重复共享主干 checkpoint。

        ``torch.compile`` 会给被编译子模块加 ``_orig_mod.``，DDP 会在最外层加
        ``module.``。保存时统一规范化，加载旧产物时也先规范化。旧 checkpoint
        可能省略 target/anchor，这些键允许缺失并由调用方重建；share_trunk 下
        W3b 前各模态的 ``encoder.*`` 旧主干键会被显式拒绝；当前 share_trunk
        下各模态的 ``core.*`` 是共享核心别名，加载时过滤并允许缺失。其余键必须匹配。
        """
        normalized = normalize_state_dict_keys(state_dict)
        legacy_markers = (
            ".encoder.blocks.", ".encoder.norm.", "image_predictor.", "text_predictor.",
            "cls_readout.", "align.projector.", "attn_pool.query",
        )
        legacy = [k for k in normalized if any(marker in k for marker in legacy_markers)]
        if legacy:
            raise RuntimeError(
                "检测到 W3b 之前的旧编码器/预测器/pooled checkpoint；新结构不承诺权重迁移。"
                f"请使用旧代码评估或作为新运行初始化。示例: {legacy[:5]}"
            )
        if self.cfg.share_trunk:
            normalized = {
                k: v for k, v in normalized.items()
                if not k.startswith(("image_online.core.", "text_online.core.",
                                     "image_target.core.", "text_target.core.",
                                     "anchor_text.core."))
            }
        else:
            # share_trunk=True 的 init ckpt 只保存 shared_online.*；切到
            # share_trunk=False 做对照时，把它复制到两个模态 core，而不是把
            # 整批 shared_online 当作 unexpected key 拒绝。
            shared_core = {
                k: v for k, v in normalized.items()
                if k.startswith("shared_online.")}
            if shared_core:
                for target in ("image_online.core.", "text_online.core."):
                    for key, value in shared_core.items():
                        new_key = target + key[len("shared_online."):]
                        normalized.setdefault(new_key, value.clone())
                normalized = {
                    k: v for k, v in normalized.items()
                    if not k.startswith("shared_online.")}
            # EMA target core 同理：shared_target.* 是两模态 target core 的冻结副本。
            # 不能依赖 restore_missing_targets_from_online：share_trunk=True 的 ckpt
            # 仍保存 image_target.patch_embed.*，只看前缀会误判 target 已完整，
            # 导致 target core 停在随机初始化（P0 阶梯 share_trunk=0 曾因此被污染）。
            shared_target_core = {
                k: v for k, v in normalized.items()
                if k.startswith("shared_target.")}
            if shared_target_core:
                for target in ("image_target.core.", "text_target.core."):
                    for key, value in shared_target_core.items():
                        new_key = target + key[len("shared_target."):]
                        normalized.setdefault(new_key, value.clone())
                normalized = {
                    k: v for k, v in normalized.items()
                    if not k.startswith("shared_target.")}
            # 冻结 f0 锚点：share_trunk=True 只保存 anchor_image.core（文本锚复用同一
            # 核心）；切到 share_trunk=False 时文本锚必须拿到同一份，不能留随机初始化。
            if getattr(self, "anchor_text", None) is not None:
                anchor_core = {
                    k: v for k, v in normalized.items()
                    if k.startswith("anchor_image.core.")}
                for key, value in anchor_core.items():
                    normalized.setdefault(
                        "anchor_text.core." + key[len("anchor_image.core."):],
                        value.clone())
        # reader 原语之间不承诺权重迁移：linear / attention / relation_field 的
        # txt_from_img 参数语义与形状不同，检测到 ckpt 不是当前原语时整块丢弃，
        # 由当前初始化重建；只有同一原语才逐键恢复。
        _reader_prefix = {
            "attention": "txt_from_img.qkv.",
            "relation_field": "txt_from_img.a.0.",
            "linear": "txt_from_img.source_proj.",
        }[str(getattr(self.cfg, "cross_txt_reader", "attention"))]
        _txt_reader_mismatch = (
            any(k.startswith("txt_from_img.") for k in normalized)
            and not any(k.startswith(_reader_prefix) for k in normalized))
        if _txt_reader_mismatch:
            normalized = {
                k: v for k, v in normalized.items()
                if not k.startswith("txt_from_img.")}
        # 显式关闭样本级头/队列时，旧 checkpoint 的对应键不参与当前模型；
        # anti-only（head=None, queue!=None）仍须恢复队列统计。
        _drop_prefixes = []
        _sample_head_mismatch = False
        _sample_pool_missing = False
        _sample_pool_mismatch = False
        # DEV §2.2.182（C569）：文本头可能是 LowRankJLHead（固定 JL 基 + 低秩残差，
        # ckpt 键为 head.u/head.v）或普通 nn.Linear（head.weight）。两者互换时：
        # 多余的旧键必须丢弃、新键允许缺失（从帧初始化或自身初始化开始）。
        if isinstance(getattr(getattr(self, "text_online", None), "head", None), nn.Linear):
            _drop_prefixes.extend((
                "text_online.head.u", "text_online.head.v",
                "text_target.head.u", "text_target.head.v",
                "anchor_text.head.u", "anchor_text.head.v"))
            _text_head_linear_missing = ("text_online.head.weight",)
        else:
            # 反向：旧 ckpt 是普通线性头时，JL 头的 u/v 允许缺失（v 零初始化即旧行为）。
            _text_head_linear_missing = ("text_online.head.u", "text_online.head.v")
        if getattr(self, "native_pool_image", None) is None:
            # NP 蒸馏关闭时（例如 P0 阶梯臂），旧 ckpt 的适配器键不属于当前模型。
            _drop_prefixes.extend(("native_pool_image.", "native_pool_text."))
        if getattr(self, "native_pool_text", None) is None:
            _drop_prefixes.append("native_pool_text.")
        if getattr(getattr(self, "txt_from_img", None), "bypass_gate", None) is None:
            # DEV §2.2.165：旁路关闭时不创建参数，ckpt 里的旁路键不属于当前模型。
            _drop_prefixes.append("txt_from_img.bypass_")
        if getattr(self, "shared_subspace_distill", None) is None:
            _drop_prefixes.append("shared_subspace_distill.")
        if getattr(self, "sample_contrast", None) is None:
            _drop_prefixes.append("sample_contrast.")
        else:
            # 投影头类型/共享方式变化时参数名与语义不同（MLP net.0.* vs 线性
            # net.weight；shared_proj vs image_proj/text_proj），整块丢弃并由
            # 当前初始化重建，不把旧头权重塞进新结构。
            _cur_head_keys = prefixed_module_keys(self.sample_contrast, "sample_contrast.")
            _ckpt_head_keys = {
                k for k in normalized if k.startswith("sample_contrast.")}
            if _ckpt_head_keys and not (_ckpt_head_keys & _cur_head_keys):
                _drop_prefixes.append("sample_contrast.")
                _sample_head_mismatch = True
        if getattr(self, "sample_queue_image", None) is None:
            _drop_prefixes.extend(("sample_queue_image.", "sample_queue_text."))
        if getattr(self, "conditional_memory", None) is None:
            _drop_prefixes.append("conditional_memory.")
        if getattr(self, "hard_pair_token_bank", None) is None:
            _drop_prefixes.append("hard_pair_token_bank.")
        if getattr(self, "hard_pair_text_token_bank", None) is None:            _drop_prefixes.append("hard_pair_text_token_bank.")
        if getattr(self, "teacher_key_head", None) is None:
            _drop_prefixes.append("teacher_key_head.")
            _drop_prefixes.extend((
                "teacher_key_queue_image.", "teacher_key_queue_text.",
                "teacher_key_q_queue_image.", "teacher_key_q_queue_text."))
        else:
            _cur_tk_keys = prefixed_module_keys(self.teacher_key_head, "teacher_key_head.")
            _ckpt_tk_keys = {
                k for k in normalized if k.startswith("teacher_key_head.")}
            if _ckpt_tk_keys and not (_ckpt_tk_keys & _cur_tk_keys):
                _drop_prefixes.append("teacher_key_head.")
        if getattr(self, "frozen_bank_head", None) is None:
            _drop_prefixes.append("frozen_bank_head.")
            _drop_prefixes.extend((
                "frozen_bank_queue_image.", "frozen_bank_queue_text."))
        else:
            _cur_fb_keys = prefixed_module_keys(self.frozen_bank_head, "frozen_bank_head.")
            _ckpt_fb_keys = {
                k for k in normalized if k.startswith("frozen_bank_head.")}
            if _ckpt_fb_keys and not (_ckpt_fb_keys & _cur_fb_keys):
                _drop_prefixes.append("frozen_bank_head.")
        if getattr(self, "caption_bow_head", None) is None:
            _drop_prefixes.append("caption_bow_head.")
        else:
            _cur_bow = prefixed_module_keys(self.caption_bow_head, "caption_bow_head.")
            _bow_shapes = {
                k: tuple(v.shape) for k, v in self.caption_bow_head.state_dict().items()}
            _bow_mismatch = any(
                k.startswith("caption_bow_head.") and (
                    k not in _cur_bow
                    or k[len("caption_bow_head."):] not in _bow_shapes
                    or tuple(v.shape) != _bow_shapes[k[len("caption_bow_head."):]])
                for k, v in normalized.items())
            if _bow_mismatch:
                _drop_prefixes.append("caption_bow_head.")
        if getattr(self, "shared_concept_head", None) is None:
            _drop_prefixes.append("shared_concept_head.")
            _drop_prefixes.append("shared_concept_lexicon_ids")
        else:
            _cur_sc = prefixed_module_keys(
                self.shared_concept_head, "shared_concept_head.")
            _sc_shapes = {
                k: tuple(v.shape)
                for k, v in self.shared_concept_head.state_dict().items()}
            _sc_mismatch = any(
                k.startswith("shared_concept_head.") and (
                    k not in _cur_sc
                    or k[len("shared_concept_head."):] not in _sc_shapes
                    or tuple(v.shape) != _sc_shapes[k[len("shared_concept_head."):]])
                for k, v in normalized.items())
            _ckpt_lex = normalized.get("shared_concept_lexicon_ids")
            if _ckpt_lex is not None and tuple(_ckpt_lex.shape) != tuple(
                    self.shared_concept_lexicon_ids.shape):
                _sc_mismatch = True
            if _sc_mismatch:
                _drop_prefixes.extend(("shared_concept_head.",
                                       "shared_concept_lexicon_ids"))
        if getattr(self, "source_word_readout_proj", None) is None:
            _drop_prefixes.append("source_word_readout_proj.")
        else:
            _cur_swr = prefixed_module_keys(
                self.source_word_readout_proj, "source_word_readout_proj.")
            _swr_shapes = {
                k: tuple(v.shape)
                for k, v in self.source_word_readout_proj.state_dict().items()}
            _swr_mismatch = any(
                k.startswith("source_word_readout_proj.") and (
                    k not in _cur_swr
                    or k[len("source_word_readout_proj."):] not in _swr_shapes
                    or tuple(v.shape) != _swr_shapes[k[len("source_word_readout_proj."):]])
                for k, v in normalized.items())
            if _swr_mismatch:
                _drop_prefixes.append("source_word_readout_proj.")
        if getattr(self, "residual_queue", None) is None:
            _drop_prefixes.append("residual_queue.")
        else:
            _cur_rq = prefixed_module_keys(self.residual_queue, "residual_queue.")
            _rq_shapes = {
                k: tuple(v.shape)
                for k, v in self.residual_queue.state_dict().items()}
            _rq_mismatch = any(
                k.startswith("residual_queue.") and (
                    k not in _cur_rq
                    or k[len("residual_queue."):] not in _rq_shapes
                    or tuple(v.shape) != _rq_shapes[k[len("residual_queue."):]])
                for k, v in normalized.items())
            _ckpt_rq_ids = normalized.get("residual_queue.lexicon_ids")
            if (_ckpt_rq_ids is not None
                    and not torch.equal(
                        _ckpt_rq_ids.detach().to(device="cpu", dtype=torch.long),
                        self.residual_queue.lexicon_ids.detach().cpu())):
                # 同一容量但词表映射不同：类均值/队列语义不对应，整块重建。
                _rq_mismatch = True
            if _rq_mismatch:
                _drop_prefixes.append("residual_queue.")
        if getattr(self, "class_gram", None) is None:
            _drop_prefixes.append("class_gram.")
        else:
            _cur_cg = prefixed_module_keys(self.class_gram, "class_gram.")
            _cg_shapes = {k: tuple(v.shape)
                          for k, v in self.class_gram.state_dict().items()}
            _cg_mismatch = any(
                k.startswith("class_gram.") and (
                    k not in _cur_cg
                    or k[len("class_gram."):] not in _cg_shapes
                    or tuple(v.shape) != _cg_shapes[k[len("class_gram."):]])
                for k, v in normalized.items())
            if _cg_mismatch:
                _drop_prefixes.append("class_gram.")
        if getattr(self, "residual_vicreg", None) is None:
            _drop_prefixes.append("residual_vicreg.")
        else:
            _cur_rv = prefixed_module_keys(
                self.residual_vicreg, "residual_vicreg.")
            _rv_shapes = {
                k: tuple(v.shape)
                for k, v in self.residual_vicreg.state_dict().items()}
            _rv_mismatch = any(
                k.startswith("residual_vicreg.") and (
                    k not in _cur_rv
                    or k[len("residual_vicreg."):] not in _rv_shapes
                    or tuple(v.shape) != _rv_shapes[k[len("residual_vicreg."):]])
                for k, v in normalized.items())
            _ckpt_rv_ids = normalized.get("residual_vicreg.lexicon_ids")
            if (_ckpt_rv_ids is not None
                    and not torch.equal(
                        _ckpt_rv_ids.detach().to(device="cpu", dtype=torch.long),
                        self.residual_vicreg.lexicon_ids.detach().cpu())):
                _rv_mismatch = True
            if _rv_mismatch:
                _drop_prefixes.append("residual_vicreg.")
        if getattr(self, "source_donor_bank", None) is None:
            _drop_prefixes.append("source_donor_bank.")
        else:
            _cur_sb = prefixed_module_keys(
                self.source_donor_bank, "source_donor_bank.")
            _sb_shapes = {
                k: tuple(v.shape)
                for k, v in self.source_donor_bank.state_dict().items()}
            _sb_mismatch = any(
                k.startswith("source_donor_bank.") and (
                    k not in _cur_sb
                    or k[len("source_donor_bank."):] not in _sb_shapes
                    or tuple(v.shape) != _sb_shapes[k[len("source_donor_bank."):]])
                for k, v in normalized.items())
            if _sb_mismatch:
                _drop_prefixes.append("source_donor_bank.")
        if getattr(self, "sample_pool", None) is None:
            _drop_prefixes.append("sample_pool.")
        else:
            _cur_pool = prefixed_module_keys(self.sample_pool, "sample_pool.")
            _ckpt_pool = {k: v for k, v in normalized.items()
                          if k.startswith("sample_pool.")}
            if not _ckpt_pool:
                _sample_pool_missing = True
            else:
                _cur_shapes = {
                    k: tuple(v.shape) for k, v in self.sample_pool.state_dict().items()}
                _shape_mismatch = any(
                    k not in _cur_pool
                    or k[len("sample_pool."):] not in _cur_shapes
                    or tuple(v.shape) != _cur_shapes[k[len("sample_pool."):]]
                    for k, v in _ckpt_pool.items())
                if _shape_mismatch:
                    # mean/attn/crossattn 以及 query 数、rank、heads 变化时，
                    # 整块从当前初始化重建，避免只加载恰好同名的部分参数。
                    _drop_prefixes.append("sample_pool.")
                    _sample_pool_mismatch = True
        if getattr(self, "cross_pool_distill", None) is None:
            _drop_prefixes.append("cross_pool_distill.")
        if getattr(self, "teacher_memory_distill", None) is None:
            _drop_prefixes.append("teacher_memory_distill.")
        if getattr(self, "teacher_token_proj", None) is None:
            # 未启用 §2.2.29 时，旧 ckpt 的固定投影 buffer 不属于当前模型。
            _drop_prefixes.append("teacher_token_proj")
        if getattr(self, "teacher_global_proj", None) is None:
            # 未启用 §2.2.30 时，旧 ckpt 的全局 token 投影 buffer 不属于当前模型。
            _drop_prefixes.append("teacher_global_proj")
        if getattr(self, "teacher_global_predictor", None) is None:
            # §2.2.32 predictor 只在权重>0 时创建。
            _drop_prefixes.append("teacher_global_predictor.")
        if getattr(self, "teacher_global_pred_queue", None) is None:
            # §2.2.34 q 队列只在 anti 权重>0 时创建。
            _drop_prefixes.append("teacher_global_pred_queue.")
        if getattr(self, "np_mean_initialized_image", None) is None:
            # C43 残差关闭时，旧 ckpt 的四个运行均值 buffer 不属于当前模型。
            _drop_prefixes.extend((
                "np_z_mean_", "np_proj_mean_", "np_teacher_mean_",
                "np_mean_initialized_"))
        if getattr(self, "cone_mean_initialized", None) is None:
            # 语义锥关闭时，旧/实验 ckpt 的专用均值不属于当前模型。
            _drop_prefixes.extend((
                "cone_z_mean_", "cone_mean_initialized"))
        if getattr(self.cfg, "share_frontend_proj", False):
            # 共享投影时只保留 image 副本；text 的独立投影键在 tie 后已无对象。
            _drop_prefixes.extend((
                "text_online.patch_embed.proj.",
                "text_target.patch_embed.proj.",
                "anchor_text.patch_embed.proj.",
            ))
        if getattr(self.cfg, "frontend_proj_kind", "mlp") == "linear_iso":
            # linear_iso 由固定 seed 的 QR 确定性生成；旧 MLP ckpt 的投影键
            # 形状不同，必须丢弃并允许 Linear 投影缺失，不能把 MLP 权重塞进 Linear。
            _drop_prefixes.extend((
                "image_online.patch_embed.proj.",
                "text_online.patch_embed.proj.",
                "image_target.patch_embed.proj.",
                "text_target.patch_embed.proj.",
                "anchor_image.patch_embed.proj.",
                "anchor_text.patch_embed.proj.",
            ))
        if getattr(self, "bltca", None) is None:
            # §2.2.278 BL-TCA 关闭时，ckpt 中的 BL-TCA 读出头/私有均值键不属于当前模型。
            _drop_prefixes.append("bltca.")
        else:
            _cur_bl = prefixed_module_keys(self.bltca, "bltca.")
            _bl_shapes = {
                k: tuple(v.shape) for k, v in self.bltca.state_dict().items()}
            _bl_mismatch = any(
                k.startswith("bltca.") and (
                    k not in _cur_bl
                    or k[len("bltca."):] not in _bl_shapes
                    or tuple(v.shape) != _bl_shapes[k[len("bltca."):]])
                for k, v in normalized.items())
            if _bl_mismatch:
                _drop_prefixes.append("bltca.")
        if getattr(self, "obdc", None) is None:
            # §2.2.279 OBDC 关闭时，ckpt 中的 OBDC 私有均值键不属于当前模型。
            _drop_prefixes.append("obdc.")
        else:
            _cur_ob = prefixed_module_keys(self.obdc, "obdc.")
            _ob_shapes = {
                k: tuple(v.shape) for k, v in self.obdc.state_dict().items()}
            _ob_mismatch = any(
                k.startswith("obdc.") and (
                    k not in _cur_ob
                    or k[len("obdc."):] not in _ob_shapes
                    or tuple(v.shape) != _ob_shapes[k[len("obdc."):]])
                for k, v in normalized.items())
            if _ob_mismatch:
                _drop_prefixes.append("obdc.")
        if getattr(self, "cdnrd", None) is None:
            # §2.2.281 CD-NRD 关闭时，ckpt 中的预测器/风险 EMA/donor 键不属于当前模型。
            _drop_prefixes.append("cdnrd.")
        else:
            _cur_cd = prefixed_module_keys(self.cdnrd, "cdnrd.")
            _cd_shapes = {
                k: tuple(v.shape) for k, v in self.cdnrd.state_dict().items()}
            _cd_mismatch = any(
                k.startswith("cdnrd.") and (
                    k not in _cur_cd
                    or k[len("cdnrd."):] not in _cd_shapes
                    or tuple(v.shape) != _cd_shapes[k[len("cdnrd."):]])
                for k, v in normalized.items())
            if _cd_mismatch:
                _drop_prefixes.append("cdnrd.")
        if _drop_prefixes:
            normalized = {
                k: v for k, v in normalized.items()
                if not k.startswith(tuple(_drop_prefixes))
            }
        self._sigma_embed_migrated_from_time = False
        velocity = getattr(self, "velocity", None)
        if (velocity is not None and getattr(velocity, "score_enabled", False)
                and not any(k.startswith("velocity.sigma_embed.") for k in normalized)
                and any(k.startswith("velocity.time_embed.") for k in normalized)):
            # 旧 checkpoint 只有 time_embed。复制其权重作为 sigma_embed 的确定性初始化，
            # 仅用于恢复旧 score 分支在加载瞬间的条件映射；此后二者独立训练。
            for key, value in list(normalized.items()):
                if key.startswith("velocity.time_embed."):
                    sigma_key = "velocity.sigma_embed." + key[len("velocity.time_embed."):]
                    normalized[sigma_key] = value.clone()
            self._sigma_embed_migrated_from_time = True
        if (int(getattr(self.cfg, "flow_loop_depth", 1)) == 1
                and getattr(self, "velocity", None) is not None):
            # 从 K>1 ckpt init-from 到 K=1：旧 depth_embed 不属于当前模型，
            # 必须在 load_state_dict 前删除，否则会作为 unexpected key 报错。
            normalized = {
                k: v for k, v in normalized.items()
                if not k.startswith("velocity.depth_embed.")}
        result = self.load_state_dict(normalized, strict=False)
        if str(getattr(self.cfg, "ssm_readout", "state")) == "cd_rms":
            # 旧 ckpt 只有 online readout 缺失时，load 后各分支会各自保留构造时
            # 的随机 D/gamma。非零 init_std 下必须显式从对应 online 分支复制，
            # 否则 EMA target/冻结 anchor 与 online 的初始读出不一致。
            branch_source = {
                "shared_target.": "shared_online.",
                "image_target.": "image_online.",
                "text_target.": "text_online.",
                "anchor_image.": "image_online.",
                "anchor_text.": "text_online.",
            }
            named_params = dict(self.named_parameters(remove_duplicate=False))
            with torch.no_grad():
                for key in result.missing_keys:
                    if ".readout." not in key:
                        continue
                    if self.cfg.share_trunk and key.startswith((
                            "image_target.core.", "text_target.core.",
                            "anchor_text.core.")):
                        # 这些是保存时有意省略的别名；shared_target / anchor_image
                        # 的唯一键已负责恢复，不能用 online 覆盖已加载的 EMA/anchor。
                        continue
                    source_prefix = next((src for prefix, src in branch_source.items()
                                          if key.startswith(prefix)), None)
                    if source_prefix is None:
                        continue
                    source_key = source_prefix + key[len(key.split(".", 1)[0]) + 1:]
                    target_param = named_params.get(key)
                    source_param = named_params.get(source_key)
                    if (target_param is not None and source_param is not None
                            and target_param.shape == source_param.shape):
                        target_param.copy_(source_param)
        allowed_missing = ("image_target.", "text_target.", "shared_target.",
                           "anchor_image.", "anchor_text.",
                           "cross_pool_distill.",
                           "teacher_memory_distill.",
                           "sample_contrast.", "sample_queue_image.",
                           "sample_queue_text.")
        if getattr(self, "text_decoder_target", None) is not None:
            # DEV §2.2.266：旧 ckpt 没有新增 CG-MCE 教师拷贝，由 restore 从在线重建。
            allowed_missing += ("text_decoder_target.", "txt_from_img_target.")
        # DEV §2.2.182（C569）：文本头换型后的新键允许缺失（见上方 _drop_prefixes 的说明）。
        allowed_missing += _text_head_linear_missing
        if (getattr(getattr(self, "image_online", None), "semantic_pool", None) is not None
                or getattr(getattr(self, "text_online", None), "semantic_pool", None) is not None):
            # §2.2.227 SAP 是新增池化层；从旧 ckpt init-from 时从当前初始化开始。
            allowed_missing += ("image_online.semantic_pool.", "text_online.semantic_pool.")
        if (getattr(getattr(self, "image_online", None), "semantic_core_residual", None) is not None
                or getattr(getattr(self, "text_online", None), "semantic_core_residual", None) is not None):
            # §2.2.287 CORE-MS：零初始化 W_m；从旧 ckpt init-from 时从 0 开始。
            allowed_missing += ("image_online.semantic_core_residual.",
                                "text_online.semantic_core_residual.")
        if getattr(self, "conditional_memory", None) is not None:
            # §2.2.37 条件记忆是新增运行状态；从旧 checkpoint 初始化时从空 bank 开始。
            allowed_missing += ("conditional_memory.",)
        if getattr(self, "hard_pair_token_bank", None) is not None:
            # token replay 同样只属于当前实验运行状态，旧 ckpt 不包含历史源 token。
            allowed_missing += ("hard_pair_token_bank.",)
        if getattr(self, "hard_pair_text_token_bank", None) is not None:
            allowed_missing += ("hard_pair_text_token_bank.",)
        if (getattr(self, "teacher_key_head", None) is not None
                or getattr(self, "token_readout_image", None) is not None):
            # §2.2.36/§2.2.39 头、token 读出与队列是新模块；旧 ckpt 从当前初始化/空队列开始。
            allowed_missing += ("teacher_key_head.",
                                "token_readout_image.", "token_readout_text.",
                                "teacher_key_queue_image.", "teacher_key_queue_text.",
                                "teacher_key_q_queue_image.", "teacher_key_q_queue_text.")
        if getattr(self, "frozen_bank_head", None) is not None:
            allowed_missing += ("frozen_bank_head.",
                                "frozen_bank_queue_image.", "frozen_bank_queue_text.")
        if int(getattr(self.cfg, "image_connector_token_adapter_rank", 0) or 0) > 0:
            # DEV §2.2.297 MT-LRA：旧 ckpt 没有图像连接器低秩残差 B；
            # 从任意已有 ckpt 初始化时允许缺失（B 从零初始化开始）。
            allowed_missing += ("image_online.connector_token_adapter.B",
                                "image_target.connector_token_adapter.B")
        if int(getattr(self.cfg, "text_connector_adapter_rank", 0) or 0) > 0:
            # DEV §2.2.142（TCA）：旧 ckpt 没有低秩旁路 A/B；A 用当前初始化、
            # B 为零初始化，因此从任意已有 ckpt 增量训练时允许缺失。
            allowed_missing += ("text_online.patch_embed.adapter_a.",
                                "text_online.patch_embed.adapter_b.",
                                "text_target.patch_embed.adapter_a.",
                                "text_target.patch_embed.adapter_b.")
        if getattr(self, "caption_bow_head", None) is not None:
            allowed_missing += ("caption_bow_head.",)
        if getattr(self, "source_word_readout_proj", None) is not None:
            allowed_missing += ("source_word_readout_proj.",)
        if getattr(self, "shared_concept_head", None) is not None:
            allowed_missing += ("shared_concept_head.",
                                "shared_concept_lexicon_ids",
                                # C331 新统计 buffer：旧 ckpt 从固定偏置/首个 batch
                                # 初始化（buffer 自带 ready 标记），不伪造历史。
                                "shared_concept_bias_ema",
                                "shared_concept_bias_ema_ready")
        if getattr(self, "residual_queue", None) is not None:
            # 新记忆状态：旧 ckpt 从空队列/零均值开始，不伪造历史。
            allowed_missing += ("residual_queue.",)
        if getattr(self, "residual_vicreg", None) is not None:
            allowed_missing += ("residual_vicreg.",)
        if getattr(self, "class_gram", None) is not None:
            # DEV §2.2.109：逐类 EMA 记忆是新运行状态，旧 ckpt 从零记忆开始。
            allowed_missing += ("class_gram.",)
        if getattr(self, "source_donor_bank", None) is not None:
            allowed_missing += ("source_donor_bank.",)
        if getattr(self, "shared_subspace_distill", None) is not None:
            # DEV §2.2.132：CCA/适配器/学生 pooled FIFO 都是新运行状态，
            # 旧 ckpt 从空 FIFO 开始（首次 fit 前损失为连接零）。
            allowed_missing += ("shared_subspace_distill.",)
        # C79 新模块只在权重>0时创建；旧 ckpt 缺少这些键时使用当前固定初始化。
        if (float(getattr(self.cfg, "stat_pred_weight", 0.0) or 0.0) > 0.0
                or float(getattr(self.cfg, "stat_pred_img_weight", 0.0) or 0.0) > 0.0):
            allowed_missing += ("stat_predictors.", "stat_q_text", "stat_q_image")
        if self.cfg.image_frontend == "siglip2" and self.cfg.freeze_vision:
            # 固定视觉塔由 from_pretrained 恢复，不写入实验 checkpoint。
            allowed_missing += ("image_online.patch_embed.vision.",
                                "image_target.patch_embed.vision.",
                                "anchor_image.patch_embed.vision.")
        if self.cfg.text_frontend == "siglip2_text" and self.cfg.freeze_text_tower:
            allowed_missing += ("text_online.patch_embed.text.",
                                "text_target.patch_embed.text.",
                                "anchor_text.patch_embed.text.")
        if getattr(self.cfg, "share_frontend_proj", False):
            # text 的投影与 image 共用同一对象；其独立键被丢弃，参数由 image 键加载。
            allowed_missing += ("text_online.patch_embed.proj.",
                                "text_target.patch_embed.proj.",
                                "anchor_text.patch_embed.proj.")
        if getattr(self.cfg, "frontend_proj_kind", "mlp") == "linear_iso":
            # 投影由 seed 确定性重建；旧 ckpt 的 MLP 键被丢弃，Linear 键允许缺失。
            allowed_missing += ("image_online.patch_embed.proj.",
                                "text_online.patch_embed.proj.",
                                "image_target.patch_embed.proj.",
                                "text_target.patch_embed.proj.",
                                "anchor_image.patch_embed.proj.",
                                "anchor_text.patch_embed.proj.")
        if getattr(self.cfg, "text_head_input_norm", "none") == "running_std":
            # C195：running 标准化缓冲从 0/1 初始化；旧 ckpt 允许缺失。
            allowed_missing += ("text_online.head_norm.", "text_target.head_norm.",
                                "anchor_text.head_norm.")
        if (bool(getattr(self.cfg, "raw_teacher_mean_target_center", False))
                and (float(getattr(self.cfg, "raw_teacher_mean_weight", 0.0) or 0.0) > 0.0
                     or float(getattr(self.cfg, "raw_teacher_pgct_weight", 0.0) or 0.0) > 0.0
                     or float(getattr(self.cfg, "raw_teacher_bltca_weight", 0.0) or 0.0) > 0.0
                     or float(getattr(self.cfg, "raw_teacher_obdc_weight", 0.0) or 0.0) > 0.0
                     or float(getattr(self.cfg, "raw_teacher_cdnrd_weight", 0.0) or 0.0) > 0.0)):
            # §2.2.271/§2.2.275/§2.2.278/§2.2.279/§2.2.281：目标规范均值 buffer 为新运行统计，旧 ckpt 从 0 累积。
            allowed_missing += (
                "rta_target_mean_image", "rta_target_mean_text",
                "rta_target_mean_count")
        if getattr(self, "pgct", None) is not None:
            # §2.2.275 PGCT 固定算子为非持久 buffer（从 basis 重建）；在线
            # FIFO/算子统计为持久运行状态，init-from 旧 ckpt 允许缺失从空开始。
            allowed_missing += ("pgct.",)
        if getattr(self, "bltca", None) is not None:
            # §2.2.278 BL-TCA：固定 basis/算子为非持久 buffer；读出头与私有
            # 均值 buffer 为新运行状态，init-from 旧 ckpt 允许缺失从当前初始化开始。
            allowed_missing += ("bltca.",)
        if getattr(self, "obdc", None) is not None:
            # §2.2.279 OBDC：固定基/算子为非持久 buffer；私有均值 buffer 为
            # 新运行状态，init-from 旧 ckpt 允许缺失从当前初始化开始。
            allowed_missing += ("obdc.",)
        if getattr(self, "cdnrd", None) is not None:
            # §2.2.281 CD-NRD：预测器参数/风险 EMA/donor 缓冲为新增运行状态；
            # init-from 旧 ckpt 允许缺失，从当前初始化开始。
            allowed_missing += ("cdnrd.",)
        if str(getattr(self.cfg, "jepa_loss_kind", "cosine")) == "uncertainty":
            # §2.2.294：opt-in 置信度头；init-from 旧 ckpt 允许缺失，从零权/高偏置开始。
            allowed_missing += ("predictor.uncertainty_head.",)
        if bool(getattr(self.cfg, "z_output_center", False)):
            # C664/B1：旧 ckpt 没有因果 running-mean buffer，从 0 开始累积（warmup）。
            allowed_missing += (
                "image_online.z_out_mean", "image_online.z_out_mean_count",
                "image_target.z_out_mean", "image_target.z_out_mean_count",
                "anchor_image.z_out_mean", "anchor_image.z_out_mean_count",
                "text_online.z_out_mean", "text_online.z_out_mean_count",
                "text_target.z_out_mean", "text_target.z_out_mean_count",
                "anchor_text.z_out_mean", "anchor_text.z_out_mean_count")
        if int(getattr(self.cfg, "text_head_lowrank_rank", 0) or 0) > 0:
            # C195b：低秩残差的 U/V 从 U 随机、V=0 初始化；旧 ckpt 允许缺失。
            allowed_missing += ("text_online.head.u", "text_online.head.v",
                                "text_target.head.u", "text_target.head.v",
                                "anchor_text.head.u", "anchor_text.head.v")
        if bool(getattr(self.cfg, "frontend_z_bypass", False)):
            # DEV §3.19.10：旧 ckpt 没有旁路；online/target/anchor 的 B 均保留
            # 构造时的零初始化。新 ckpt resume 时键存在并按原值恢复，不会清零。
            allowed_missing += ("image_online.z_bypass.", "text_online.z_bypass.",
                                "image_target.z_bypass.", "text_target.z_bypass.",
                                "anchor_image.z_bypass.", "anchor_text.z_bypass.")
        if getattr(self.cfg, "image_flow_weight", 0.0) > 0.0:
            # Opt-in branch: old checkpoints initialize only the new adapters;
            # the shared image_decoder weights still have to match exactly.
            allowed_missing += ("image_flow.patch_in.", "image_flow.time_mlp.",
                                "image_flow.velocity_head.", "image_flow.time_embed.freqs")
        if getattr(self, "spt", None) is not None:
            # Opt-in SPT 是全新无噪路径模块；旧 ckpt resume 时按构造初始化缺失的 spt.*。
            allowed_missing += ("spt.",)
        if getattr(self, "source_adaln", None) is not None:
            # DEV §4.1.15 opt-in 源条件 AdaLN；旧 ckpt resume 时按构造（末层零初始化）
            # 初始化缺失的 source_adaln.*，逐位保持 baseline 起点。
            allowed_missing += ("source_adaln.",)
        if getattr(self, "block_source_attn", None) is not None:
            # DEV §4.1.16 opt-in MLSR；旧 ckpt resume 时按构造（outer gate 零初始化）
            # 初始化缺失的 block_source_attn.*，初始化点逐位保持 baseline 起点。
            allowed_missing += ("block_source_attn.",)
        if int(getattr(self.cfg, "flow_loop_depth", 1)) > 1:
            # DEV §4.1.12：深度坐标嵌入是 opt-in 新参数；旧 ckpt 没有时保留零初始化。
            allowed_missing += ("velocity.depth_embed.",)
        if self.cfg.share_trunk:
            allowed_missing += ("image_online.core.", "text_online.core.")
        if _txt_reader_mismatch:
            allowed_missing += ("txt_from_img.",)
        if _sample_head_mismatch:
            allowed_missing += ("sample_contrast.",)
        if _sample_pool_missing or _sample_pool_mismatch:
            allowed_missing += ("sample_pool.",)
        if (float(getattr(self.cfg, "sample_pool_slot_weight", 0.0) or 0.0)
                > 0.0 and getattr(self, "sample_slot_queue_image", None) is not None):
            # §2.2.52：init-from 旧 ckpt 时共享槽队列从空开始；resume 的新 ckpt
            # 会保存它们。队列是历史 replay，缺失不改变模型参数语义。
            allowed_missing += ("sample_slot_queue_image.",
                                "sample_slot_queue_text.")
        if (float(getattr(self.cfg, "teacher_token_anchor_weight", 0.0) or 0.0)
                > 0.0 and self.teacher_token_proj is not None):
            # 固定投影由种子确定性重建；旧 ckpt 没有该 buffer 时允许缺失。
            allowed_missing += ("teacher_token_proj",)
        if (bool(getattr(self.cfg, "teacher_global_token", False))
                and self.teacher_global_proj is not None):
            allowed_missing += ("teacher_global_proj",)
        if (float(getattr(self.cfg, "teacher_global_pred_weight", 0.0) or 0.0)
                > 0.0 and self.teacher_global_predictor is not None):
            allowed_missing += ("teacher_global_predictor.",)
        if (getattr(self, "teacher_global_pred_queue", None) is not None
                and float(getattr(self.cfg, "teacher_global_pred_anti_weight", 0.0) or 0.0)
                > 0.0):
            # 队列是运行状态；旧 ckpt 缺少时从空队列开始。
            allowed_missing += ("teacher_global_pred_queue.",)
        if (getattr(self, "cross_modal_bridge", None) is not None):
            # §2.2.101 桥是运行状态（矩记忆 + 旋转）；旧 ckpt 缺少时从
            # rotation=I、矩为 0 开始，前 min_rows 行内 apply 为恒等。
            allowed_missing += ("cross_modal_bridge.",)
        if (getattr(self, "itm_head", None) is not None):
            # §2.2.140.1 ITM 头是新 opt-in 参数（norm + 线性打分）；从旧 ckpt
            # 初始化时没有该前缀，按随机初始化开始。运行池不是 buffer，不入 ckpt。
            allowed_missing += ("itm_head.",)
        if (getattr(self, "pooled_spectral_band", None) is not None):
            # §2.2.111 池化谱带是运行状态（矩记忆 + 收缩映射）；旧 ckpt 缺少时
            # 从 map=I、n=0 开始，未就绪前 apply 为恒等。
            allowed_missing += ("pooled_spectral_band.",)
        if (getattr(self, "cross_pred_pool_queue_image", None) is not None
                and float(getattr(self.cfg, "cross_pred_pool_residual_weight", 0.0) or 0.0)
                > 0.0):
            # §2.2.50 FIFO 是运行状态；旧 ckpt 缺少时从空队列开始。
            allowed_missing += ("cross_pred_pool_queue_",)
        if (float(getattr(self.cfg, "native_pool_residual_weight", 0.0) or 0.0)
                > 0.0):
            # C43 运行均值从零初始化；旧 ckpt 没有这些 buffer 时允许缺失。
            allowed_missing += ("np_z_mean_", "np_proj_mean_",
                                "np_teacher_mean_", "np_mean_initialized_")
        from .optin.closed_form_adapter import ClosedFormAdapter
        for _np_name in ("native_pool_image", "native_pool_text"):
            _np_mod = getattr(self, _np_name, None)
            if isinstance(_np_mod, ClosedFormAdapter):
                # DEV §2.2.119 (9k/9l)：闭式适配器的 FIFO/拟合状态是新运行状态；
                # 旧 ckpt（含 p0h 的 learned weight）没有这些键时从空 FIFO、
                # 未拟合开始，首次达到 warmup 行再解正规方程。中心化路径的
                # mu_x/mu_y 也允许从旧 ckpt 缺失（拟合前为零，fit 时重算）。
                _suffixes = ("rows_x", "rows_y", "_cursor", "_filled", "_since_fit",
                             "fit_rows", "fit_cos", "fitted")
                if bool(getattr(_np_mod, "center", False)):
                    _suffixes += ("mu_x", "mu_y")
                allowed_missing += tuple(
                    f"{_np_name}.{_suffix}" for _suffix in _suffixes)
        if getattr(self, "cone_mean_initialized", None) is not None:
            # 新锥实验从旧 ckpt init 时没有专用 EMA；首步用真实 masked-mean
            # batch 和初始化，不伪造历史。新 ckpt resume 时按键恢复，不清零。
            allowed_missing += ("cone_z_mean_", "cone_mean_initialized")
        if getattr(self, "pooled_frame", None) is not None:
            # DEV §2.2.154：旧 ckpt 没有帧；从恒等初始化开始（frame 是坐标变换，
            # 恒等起步不会破坏已有读出）。
            allowed_missing += ("pooled_frame.",)
        if str(getattr(self.cfg, "adaptive_frame", "off") or "off") != "off":
            # C632：旧 ckpt 没有在线帧状态；U=I、零矩/空队列是显式初始状态。
            # 新 ckpt 的同名 buffer 仍正常恢复，不能清空。
            allowed_missing += tuple(
                f"{_enc}.adaptive_frame." for _enc in (
                    "image_online", "text_online", "image_target", "text_target",
                    "anchor_image", "anchor_text")) + (
                        "image_online.adaptive_frame.", "text_online.adaptive_frame.",
                        "image_target.adaptive_frame.", "text_target.adaptive_frame.")
            allowed_missing += ("adaptive_frame_estimator.",
                                "adaptive_queue_image.", "adaptive_queue_text.")
        if getattr(self, "relational_metric", None) is not None:
            # DEV §2.2.159：关系度量的 FIFO/计数是新运行状态；旧 ckpt（含 p0h）没有这些键时
            # 从空队列开始，行数未达 min_rows 前损失为连接零（不污染日志分母、不伪造历史）。
            allowed_missing += ("relational_metric.",)
        if getattr(self, "teacher_anchor", None) is not None:
            # §2.2.156：旧 ckpt 没有锚定帧；从零矩/未拟合开始，不伪造历史。
            allowed_missing += ("teacher_anchor.",)
        if bool(getattr(self, "_canon_ready", False)):
            # DEV §2.2.179：CCD 是 init-from 之后新增的模块。帧与标准化参数是
            # npz 常量（构造时已就位），共享头从自己的初始化开始训练；旧 ckpt
            # （含 p0h）必然没有这些键，不能因此拒绝加载。
            allowed_missing += ("canonical_head.", "canon_image_map", "canon_image_mean",
                                "canon_image_std", "canon_text_map", "canon_text_mean",
                                "canon_text_std")
        if (getattr(self, "cpd_text_nomask_teacher_mean", None) is not None):
            # C229: old checkpoints predate this separate teacher statistic.
            allowed_missing += ("cpd_text_nomask_teacher_mean",
                                "cpd_text_nomask_mean_initialized")
        if getattr(self, "shared_concept_bias_ema", None) is not None:
            # C331: optional cross-step EMA class-mean logit buffers. p0h and
            # earlier checkpoints predate them; __init__ already initializes the
            # bias from cfg.shared_concept_logit_bias (or zeros) and ready=False.
            # Missing buffers therefore keep the configured initialization.
            allowed_missing += ("shared_concept_bias_ema",
                                "shared_concept_bias_ema_ready")
        if getattr(self, "_word_prototype_bank", None) is not None:
            # WPA 是 opt-in 的惰性记忆。旧 ckpt 没有原型/均值/计数时从空 bank
            # 开始；新 ckpt resume 时这些键存在并按原名恢复，不能清零。
            allowed_missing += ("_word_prototype_bank.",)
        if getattr(getattr(self, "txt_from_img", None), "bypass_gate", None) is not None:
            # DEV §2.2.165：旧 ckpt 没有旁路参数；gate 零初始化 ⇒ 逐位等价旧路径。
            allowed_missing += ("txt_from_img.bypass_gate", "txt_from_img.bypass_gain",
                                "txt_from_img.bypass_u", "txt_from_img.bypass_v")
        if getattr(getattr(self, "text_decoder", None), "source_cross_attn", None) is not None:
            # DEV §2.2.198：M4 cross-attn 是 opt-in 新模块；旧 ckpt 没有这些参数时从
            # 初始化开始，开启后由训练学习（关闭时模块不存在，不影响旧路径）。
            allowed_missing += ("text_decoder.source_cross_attn.",)
        def _allowed_new_ssm_readout(key):
            # C282：旧 ckpt 没有 cd_rms 的 c_proj/d/gamma；它们使用零门控初始化。
            # 仅当前结构确实为 cd_rms 时放行，不能吞掉其他缺失张量。
            return (str(getattr(self.cfg, "ssm_readout", "state")) == "cd_rms"
                    and ".readout." in key
                    and key.endswith(("readout.c_proj.weight", "readout.c_proj.bias",
                                      "readout.d", "readout.gamma")))

        missing = [k for k in result.missing_keys
                   if not k.startswith(allowed_missing)
                   and not _allowed_new_ssm_readout(k)]
        unexpected = list(result.unexpected_keys)
        if missing or unexpected:
            details = []
            if missing:
                details.append(f"missing({len(missing)}): {missing[:12]}")
            if unexpected:
                details.append(f"unexpected({len(unexpected)}): {unexpected[:12]}")
            message = "checkpoint 与当前模型结构不匹配；请检查 preset/cfg/vocab_size。" + "；".join(details)
            if strict:
                raise RuntimeError(message)
            # 显式 strict=False 是只读诊断工具的兼容通道；普通推理/resume 不使用它。
            print(f"[warn] {message}")
        self._tie_shared_frontend_projs()
        if str(getattr(self.cfg, "adaptive_frame", "off") or "off") != "off":
            for _enc in (self.image_online, self.text_online,
                         getattr(self, "image_target", None),
                         getattr(self, "text_target", None),
                         getattr(self, "anchor_image", None),
                         getattr(self, "anchor_text", None)):
                if _enc is not None and getattr(_enc, "adaptive_frame", None) is not None:
                    _af = _enc.adaptive_frame
                    _af._rebuild_left_inv()
                    if _af.sync_readout and not bool(_af.readout_ready.item()):
                        # 旧 ckpt 没有 C/c：只从当前恢复出的 head 建立基准，
                        # 不声称反推出了历史 W_raw；新 ckpt 的 ready=True 不会被覆盖。
                        _af.initialize_readout(_enc.head)
        return result

    def state_dict_for_save(self):
        """去重后的落盘 state_dict（§2.8 共享 E）。

        share_trunk 下 `image_online.core` / `text_online.core` 与 `shared_online`
        是同一核心对象，`state_dict()` 会把核心参数序列化多份；目标编码器
        （shared_target/image_target/text_target）是 EMA 副本，落盘也属重复。
        在线共享主干只保留一份；target/anchor 也保留各自的唯一副本，确保 resume
        不改变 EMA 目标、Flow 固定目标分布和冻结 f0。旧 checkpoint 若省略它们，
        加载时仍可从在线初始化以保持兼容。
        """
        full = self.state_dict()
        skip = ()
        if self.cfg.share_trunk:
            skip += ("image_online.core.", "text_online.core.",
                     "image_target.core.", "text_target.core.",
                     "anchor_text.core.")
        if self.cfg.image_frontend == "siglip2" and self.cfg.freeze_vision:
            # 冻结视觉塔由 siglip2_model 重新加载；只保存各分支可训练的 proj。
            skip += ("image_online.patch_embed.vision.",
                     "image_target.patch_embed.vision.",
                     "anchor_image.patch_embed.vision.")
        if self.cfg.text_frontend == "siglip2_text" and self.cfg.freeze_text_tower:
            skip += ("text_online.patch_embed.text.",
                     "text_target.patch_embed.text.",
                     "anchor_text.patch_embed.text.")
        out = {}
        for key, value in full.items():
            if key.startswith(skip):
                continue
            out[normalize_state_dict_key(key)] = value
        return out

    def txt_from_img_slots(self, q, source, q_valid=None, source_valid=None,
                           *, n_slots=None, return_logits=False):
        """C397：reader 主 Lq 行 + r 个 source-only slot 行，经 text decoder 后返回。

        只有 ``txt_from_img`` 为 CrossModalReader 且 ``extra_slots>0`` 时才有 slots；
        ``r_eff=0`` 时与普通 reader/decoder 路径逐位等价。返回的 ``h_main`` 只覆盖
        前 Lq 行；``h_ext`` 含 slots，供后续训练损失只取前 Lq 行使用。
        """
        reader = self.txt_from_img
        if not hasattr(reader, "forward_with_slots"):
            raise ValueError("txt_from_img_slots 需要 CrossModalReader")
        L = int(q.size(1))
        max_len = int(self.text_decoder.pos_embed.size(1))
        req = int(getattr(reader, "extra_slots", 0)) if n_slots is None else min(
            int(n_slots), int(getattr(reader, "extra_slots", 0)))
        if L + req <= max_len:
            # 有空间：追加到序列尾部。
            z_main, z_ext, valid_ext = reader.forward_with_slots(
                q, source, q_valid=q_valid, source_valid=source_valid, n_slots=req)
            h_ext = self.text_decoder(z_ext, valid=valid_ext, return_logits=False)
            h_main = h_ext[:, :L]
            slot_mask = torch.zeros_like(valid_ext, dtype=torch.bool)
            if valid_ext is not None:
                slot_mask[:, L:] = True
            out = {"z_main": z_main, "z_ext": z_ext, "h_main": h_main,
                   "h_ext": h_ext, "valid_ext": valid_ext, "slot_mask": slot_mask,
                   "n_slots": req, "mode": "append"}
        else:
            # 固定最大长度：把 slots 写进 pad 空位，不增加张量长度。
            if q_valid is None:
                raise ValueError("txt_from_img_slots 固定长度模式需要 q_valid")
            invalid = ~q_valid.to(torch.bool)
            max_invalid = int(invalid.sum(dim=1).min()) if q_valid.numel() else 0
            r_eff = max(0, min(req, max_invalid))
            positions = [invalid[b].nonzero(as_tuple=False).flatten()[:r_eff].tolist()
                         for b in range(q.size(0))]
            z_ext, valid_ext, slot_mask = reader.forward_with_slot_positions(
                q, source, q_valid, positions, source_valid=source_valid)
            h_ext = self.text_decoder(z_ext, valid=valid_ext, return_logits=False)
            h_main = h_ext
            out = {"z_main": z_ext, "z_ext": z_ext, "h_main": h_main,
                   "h_ext": h_ext, "valid_ext": valid_ext, "slot_mask": slot_mask,
                   "n_slots": r_eff, "mode": "pad_slots"}
        if return_logits:
            out["logits_main"] = self.text_decoder.head(h_main)
        return out

    def restore_missing_targets_from_online(self, state_dict):
        """旧 checkpoint 缺 target/anchor 时才重建；新 checkpoint 的值保持原样。"""
        normalized = normalize_state_dict_keys(state_dict)
        if not any(k.startswith("image_target.") for k in normalized):
            self.init_target_from_online()
        elif getattr(self, "anchor_image", None) is not None and not any(
                k.startswith("anchor_image.") for k in normalized):
            self.reset_anchor_from_online()
        if getattr(self, "text_decoder_target", None) is not None:
            if not any(k.startswith("text_decoder_target.") for k in normalized):
                self.text_decoder_target.load_state_dict(
                    normalize_state_dict_keys(self.text_decoder.state_dict()))
            if (getattr(self, "txt_from_img_target", None) is not None
                    and not any(k.startswith("txt_from_img_target.") for k in normalized)):
                self.txt_from_img_target.load_state_dict(
                    normalize_state_dict_keys(self.txt_from_img.state_dict()))

    def _online_state_for_copy(self, online, dst):
        sd = online.state_dict()
        if getattr(dst, "semantic_pool", None) is None:
            sd = {k: v for k, v in sd.items() if not k.startswith("semantic_pool.")}
        if getattr(dst, "semantic_core_residual", None) is None:
            sd = {k: v for k, v in sd.items() if not k.startswith("semantic_core_residual.")}
        if not getattr(dst, "z_output_center", False):
            sd = {k: v for k, v in sd.items()
                  if k not in ("z_out_mean", "z_out_mean_count")}
        return normalize_state_dict_keys(sd)

    def reset_anchor_from_online(self):
        """仅旧 checkpoint 缺少 anchor 时，从当前 online 重建冻结 f0。"""
        if getattr(self, "anchor_image", None) is not None:
            self.anchor_image.load_state_dict(
                self._online_state_for_copy(self.image_online, self.anchor_image))
            self.anchor_text.load_state_dict(
                self._online_state_for_copy(self.text_online, self.anchor_text))

    def init_target_from_online(self):
        """目标编码器从在线编码器重新初始化（EMA 冷启动），resume 时恢复被省略的目标副本。

        image_target.load_state_dict(image_online.state_dict()) 会把在线共享核心
        一并复制进 shared_target（经 image_target.core 引用），故无需单独处理 shared_target。
        """
        self.image_target.load_state_dict(
            self._online_state_for_copy(self.image_online, self.image_target))
        self.text_target.load_state_dict(
            self._online_state_for_copy(self.text_online, self.text_target))
        # 冻结锚点 f₀ 也从在线编码器重新初始化（resume 时锚点不在 checkpoint 中）。
        if getattr(self, "anchor_image", None) is not None:
            self.anchor_image.load_state_dict(
                self._online_state_for_copy(self.image_online, self.anchor_image))
            self.anchor_text.load_state_dict(
                self._online_state_for_copy(self.text_online, self.anchor_text))
        # DEV §2.2.266：CG-MCE 教师 reader/decoder 冷启动与在线同权。
        if getattr(self, "text_decoder_target", None) is not None:
            self.text_decoder_target.load_state_dict(
                normalize_state_dict_keys(self.text_decoder.state_dict()))
            self.txt_from_img_target.load_state_dict(
                normalize_state_dict_keys(self.txt_from_img.state_dict()))
