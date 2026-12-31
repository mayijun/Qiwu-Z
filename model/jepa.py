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


class StreamingPooledFrame(nn.Module):
    """把文本 pooled 映射到图像坐标的流式岭回归帧（§2.2.155）。

    原位于已删除的 model/optin/pooled_frame.py；为保持 pooled_stream_frame
    活跃路径行为不变，内联到此处（帧是 buffer 而非参数）。
    """

    def __init__(self, dim: int, lam: float = 1e-3, decay: float = 1.0,
                 refresh_every: int = 10, min_rows: int = 64) -> None:
        super().__init__()
        if dim <= 0:
            raise ValueError("dim 必须为正")
        if not 0.0 < decay <= 1.0:
            raise ValueError("decay 必须在 (0,1]：1=精确和，<1=EMA")
        self.dim = int(dim)
        self.lam = float(lam)
        self.decay = float(decay)
        self.refresh_every = max(1, int(refresh_every))
        self.min_rows = max(1, int(min_rows))
        self.register_buffer("s_yy", torch.zeros(self.dim, self.dim))
        self.register_buffer("s_xy", torch.zeros(self.dim, self.dim))
        self.register_buffer("rows", torch.zeros((), dtype=torch.long))
        self.register_buffer("weight", torch.eye(self.dim))
        self._pending = 0      # 自上次 refresh 以来的 observe 次数（非 buffer，不影响 ckpt）
        self._dirty = False    # 矩已更新但 weight 未重算

    @torch.no_grad()
    def observe(self, y: torch.Tensor, x: torch.Tensor) -> None:
        """累加配对二阶矩；`y`=文本 pooled，`x`=图像 pooled（逐样本，可 B=1）。"""
        if y.dim() != 2 or x.shape != y.shape or y.shape[1] != self.dim:
            raise ValueError(f"observe 形状不匹配: y={tuple(y.shape)} x={tuple(x.shape)}")
        yf = y.detach().float()
        xf = x.detach().float()
        if self.decay >= 1.0:
            self.s_yy += yf.t() @ yf
            self.s_xy += xf.t() @ yf
        else:
            keep = self.decay
            self.s_yy.mul_(keep).add_(yf.t() @ yf, alpha=1.0 - keep)
            self.s_xy.mul_(keep).add_(xf.t() @ yf, alpha=1.0 - keep)
        self.rows.add_(yf.size(0))
        self._pending += 1
        self._dirty = True
        if self._pending >= self.refresh_every:
            self.refresh()

    @torch.no_grad()
    def refresh(self) -> bool:
        """用当前矩重解一次岭回归；行数不足时保持旧帧（初始为恒等）。"""
        self._pending = 0
        if int(self.rows.item()) < self.min_rows:
            return False
        a = self.s_yy
        scale = float(torch.diagonal(a).mean().item())
        if not scale > 0.0:
            return False
        lam_abs = max(self.lam * scale, 1e-8)
        eye = torch.eye(self.dim, device=a.device, dtype=a.dtype)
        sol = torch.linalg.solve(a + lam_abs * eye, self.s_xy.t())
        if not torch.isfinite(sol).all():
            return False
        self.weight.copy_(sol.t())
        self._dirty = False
        return True

    def refresh_if_dirty(self) -> None:
        """推理/保存前保证帧与矩一致（导出与 ckpt 都读 `weight`）。"""
        if self._dirty:
            self.refresh()

    def extra_repr(self) -> str:
        return (f"dim={self.dim}, lam={self.lam}, decay={self.decay}, "
                f"refresh_every={self.refresh_every}, rows={int(self.rows.item())}")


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
            pooled_protect_rank=int(getattr(cfg, "pooled_protect_rank", 0) or 0),
            pooled_protect_basis=str(getattr(cfg, "pooled_protect_basis", "") or ""),
            pooled_protect_mode=str(getattr(cfg, "pooled_protect_mode", "head") or "head"),
            z_output_center=bool(getattr(cfg, "z_output_center", False)),
            z_output_center_window=int(getattr(cfg, "z_output_center_window", 200)),
            semantic_pool_token=bool(getattr(cfg, "semantic_pool_token", False)),
            semantic_pool_stopgrad_non_rta=bool(getattr(
                cfg, "semantic_pool_stopgrad_non_rta", False)),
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
            text_tower_segment=bool(getattr(cfg, "text_tower_segment", False)),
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
            z_output_center=bool(getattr(cfg, "z_output_center", False)),
            z_output_center_window=int(getattr(cfg, "z_output_center_window", 200)),
            semantic_pool_token=bool(getattr(cfg, "semantic_pool_token", False)),
            semantic_pool_stopgrad_non_rta=bool(getattr(
                cfg, "semantic_pool_stopgrad_non_rta", False)),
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
        # —— 编码（目标，EMA、stop-gradient）——
        shared_vision = (
            self.image_online.patch_embed.vision
            if cfg.image_frontend == "siglip2" and cfg.freeze_vision else None
        )
        shared_text = (
            self.text_online.patch_embed.text
            if cfg.text_frontend == "siglip2_text" and cfg.freeze_text_tower else None
        )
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
            pooled_protect_rank=int(getattr(cfg, "pooled_protect_rank", 0) or 0),
            pooled_protect_basis=str(getattr(cfg, "pooled_protect_basis", "") or ""),
            pooled_protect_mode=str(getattr(cfg, "pooled_protect_mode", "head") or "head"),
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
            text_tower_segment=bool(getattr(cfg, "text_tower_segment", False)),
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
        _img_online_sd = self.image_online.state_dict()
        if getattr(self.image_target, "semantic_pool", None) is None:
            _img_online_sd = {k: v for k, v in _img_online_sd.items()
                              if not k.startswith("semantic_pool.")}
        if not getattr(self.image_target, "z_output_center", False):
            _img_online_sd = {k: v for k, v in _img_online_sd.items()
                              if k not in ("z_out_mean", "z_out_mean_count")}
        self.image_target.load_state_dict(normalize_state_dict_keys(_img_online_sd))
        _txt_online_sd = self.text_online.state_dict()
        if getattr(self.text_target, "semantic_pool", None) is None:
            _txt_online_sd = {k: v for k, v in _txt_online_sd.items()
                              if not k.startswith("semantic_pool.")}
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
        if _sc_w > 0.0:
            from .sample_contrast import SampleContrastiveHead, SampleQueue
            _key_source = str(getattr(cfg, "sample_contrast_key_source", "online"))
            if _key_source not in ("online", "target"):
                raise ValueError("sample_contrast_key_source 只支持 online|target")
            self.sample_contrast = SampleContrastiveHead(
                cfg.dim, int(getattr(cfg, "sample_contrast_proj_dim", 128)),
                shared=bool(getattr(cfg, "sample_contrast_shared", False)),
                kind=str(getattr(cfg, "sample_contrast_head_kind", "mlp")))
            self.sample_pool = build_sample_pool(cfg, cfg.dim)
            _qsize = int(getattr(cfg, "sample_contrast_queue_size", 1024))
            self.sample_queue_image = SampleQueue(_qsize, cfg.dim)
            self.sample_queue_text = SampleQueue(_qsize, cfg.dim)
        # §2.2.28 item 6：样本级读出也可能只由 C42/C43 稠密教师蒸馏驱动（无对比），
        # 所以 attention pool 的存在条件不能只绑 sample_contrast。
        if self.sample_pool is None:
            _np_w = float(getattr(cfg, "native_pool_distill_weight", 0.0) or 0.0)
            _np_rw = float(getattr(cfg, "native_pool_residual_weight", 0.0) or 0.0)
            if _np_w > 0.0 or _np_rw > 0.0:
                self.sample_pool = build_sample_pool(cfg, cfg.dim)
        self._sample_pending = {"image": [], "text": []}
        self._sample_step_rows = {"image": [], "text": []}
        # 目标 query 读取源共同 Z；图像/文本各有一个模态专用 reader。
        dec_heads = _decoder_heads(cfg.dim)
        self.img_from_txt = CrossModalReader(
            cfg.dim, dec_heads, cfg.mlp_ratio, cfg.grad_checkpoint,
            norm_position=getattr(cfg, "relation_norm_position", "pre"))
        _txt_reader = str(getattr(cfg, "cross_txt_reader", "attention"))
        if _txt_reader == "attention":
            self.txt_from_img = CrossModalReader(
                cfg.dim, dec_heads, cfg.mlp_ratio, cfg.grad_checkpoint,
                q_adapter=cfg.cross_txt_q_adapter,
                q_adapter_ratio=cfg.cross_txt_q_adapter_ratio,
                q_adapter_beta=cfg.cross_txt_q_adapter_beta,
                q_adapter_threshold=cfg.cross_txt_q_adapter_threshold,
                q_adapter_steps=cfg.cross_txt_q_adapter_steps,
                q_adapter_gamma=cfg.cross_txt_q_adapter_gamma,
                norm_position=getattr(cfg, "relation_norm_position", "pre"),
                attn_temp=float(getattr(cfg, "cross_txt_attn_temp", 1.0)))
        elif _txt_reader == "linear":
            # 诊断用线性 reader（§2.2.25）：源信息只经 masked mean + 一次线性映射。
            self.txt_from_img = LinearSourceReader(
                cfg.dim, dec_heads, cfg.mlp_ratio, cfg.grad_checkpoint)
        else:
            raise ValueError(
                "cross_txt_reader 只支持 attention|linear")

        # —— 解码（共享，双向可还原）——
        dec_heads = _decoder_heads(cfg.dim)
        self.image_decoder = ImageDecoder(
            cfg.image_size, cfg.vision_patch, cfg.image_channels, cfg.dim,
            dec_heads, cfg.depth, cfg.mlp_ratio,
            backbone=cfg.decoder, attn_layers=cfg.attn_layers, grad_checkpoint=cfg.grad_checkpoint,
            query_center_tokens=bool(getattr(cfg, "decoder_query_center_tokens", False)),
        )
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
            source_dot_alpha=float(getattr(
                cfg, "decoder_cross_attn_source_dot_alpha", 0.0) or 0.0),
            source_dot_mode=str(getattr(
                cfg, "decoder_cross_attn_source_dot_mode",
                "bounded_debias") or "bounded_debias"),
            source_resid_gain=float(getattr(
                cfg, "decoder_cross_attn_source_resid_gain", 0.0) or 0.0),
            source_vres_align_gain=float(getattr(
                cfg, "decoder_cross_attn_value_resid_align_gain",
                0.0) or 0.0),
            query_center_tokens=bool(getattr(cfg, "decoder_query_center_tokens", False)),
        )
        if (getattr(self.text_decoder, "source_cross_attn", None) is not None
                and not bool(getattr(cfg, "decoder_cross_attn_gate_learnable", True))):
            # C616：固定 gate 不参与优化（避免 gate 收缩）；C653/DEV §2.2.213
            # 允许固定线性增益 gate_value，默认 1.0 逐位保持旧路径。
            self.text_decoder.source_cross_attn.gate.requires_grad_(False)
            with torch.no_grad():
                self.text_decoder.source_cross_attn.gate.fill_(
                    float(getattr(cfg, "decoder_cross_attn_gate_value", 1.0)))
        # —— PSCO 状态依赖收缩算子（§3.7.3）：共享 Z 上的自映射，防塌缩 ——
        self.psi_layer = (
            PsiLayer(cfg.dim, cfg.psi_transient_steps, cfg.psi_scan_steps,
                     cfg.psi_delta, cfg.psi_gamma, cfg.psi_residual,
         scan_backend=cfg.scan_backend)
            if cfg.psi_enabled else None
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
        _np_w = float(getattr(cfg, "native_pool_distill_weight", 0.0) or 0.0)
        _np_rw = float(getattr(cfg, "native_pool_residual_weight", 0.0) or 0.0)
        _nt_w = float(getattr(cfg, "native_token_distill_weight", 0.0) or 0.0)
        _tgt_w = 1.0 if bool(getattr(cfg, "teacher_global_token", False)) else 0.0
        self._native_pool_pending = {} if _np_rw > 0.0 else None
        if _tgt_w <= 0.0:
            self.teacher_global_proj = None
        if _np_w > 0.0 or _np_rw > 0.0 or _nt_w > 0.0 or _tgt_w > 0.0:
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
            _np_init_seed = int(getattr(cfg, "native_pool_init_seed", 0) or 0)
            # C560 配对对照：seed>0 时只隔离适配器构造的随机流，退出后恢复
            # 调用前 RNG；默认 0 完全保留旧初始化顺序。
            _np_rng = (torch.random.fork_rng(devices=[]) if _np_init_seed > 0
                       else contextlib.nullcontext())
            with _np_rng:
                if _np_init_seed > 0:
                    torch.manual_seed(_np_init_seed)
                self.native_pool_image = nn.Linear(
                    cfg.dim, teacher_dim, bias=False)
                if bool(getattr(cfg, "native_pool_shared_adapter", False)):
                    # §2.2.29(b)：共享同一适配器对象；两个属性指向同一模块，
                    # parameters() 去重，state_dict 保留两个键但共享存储。
                    self.native_pool_text = self.native_pool_image
                else:
                    self.native_pool_text = nn.Linear(
                        cfg.dim, teacher_dim, bias=False)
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
            _rtm_center_active = bool(
                getattr(cfg, "raw_teacher_mean_target_center", False)) and (
                float(getattr(cfg, "raw_teacher_mean_weight", 0.0) or 0.0) > 0.0)
            if _rtm_center_active:
                # §2.2.271 TGC-RTA：冻结教师目标共同均值
                # （训练期因果统计，不带梯度）；保存到 ckpt 支持递进/恢复。
                self.register_buffer(
                    "rta_target_mean_image", torch.zeros(cfg.dim), persistent=True)
                self.register_buffer(
                    "rta_target_mean_text", torch.zeros(cfg.dim), persistent=True)
                self.register_buffer(
                    "rta_target_mean_count",
                    torch.zeros((), dtype=torch.long), persistent=True)
            if _np_rw > 0.0:
                if not 0.0 < float(getattr(cfg, "native_pool_residual_alpha", 0.1)) <= 1.0:
                    raise ValueError("native_pool_residual_alpha 必须在 (0,1]")
                for mod in ("image", "text"):
                    self.register_buffer(f"np_z_mean_{mod}", torch.zeros(cfg.dim))
                    self.register_buffer(f"np_proj_mean_{mod}", torch.zeros(teacher_dim))
                    self.register_buffer(f"np_teacher_mean_{mod}", torch.zeros(teacher_dim))
                    self.register_buffer(
                        f"np_mean_initialized_{mod}", torch.zeros((), dtype=torch.bool))
        # DEV §2.2.155 流式 pooled 帧：文本 pooled y → 图像坐标的闭式读出。
        self.pooled_frame = None
        if bool(getattr(cfg, "pooled_stream_frame", False)):
            # §2.2.155：帧来自配对二阶矩的闭式读出（buffer，非参数），不参与优化。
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
            _spt_metric_mode = str(getattr(cfg, "spt_metric_mode", "none") or "none")
            if _spt_metric_mode not in ("none", "g_r"):
                raise ValueError(
                    f"SPT spt_metric_mode 只支持 none|g_r，收到 {_spt_metric_mode}")
            if bool(getattr(cfg, "spt_use_pgsa_bundle", False)) and not bool(
                    getattr(cfg, "pgsa_nrs_enabled", False)):
                raise ValueError(
                    "spt_use_pgsa_bundle=True 需要 pgsa_nrs_enabled=True")
            _spt_online = bool(getattr(cfg, "spt_use_online_stats", False))
            if _spt_online:
                if not bool(getattr(cfg, "pgsa_nrs_enabled", False)):
                    raise ValueError(
                        "spt_use_online_stats=True 需要 pgsa_nrs_enabled=True")
                if (bool(getattr(cfg, "spt_three_way_router", False))
                        or bool(getattr(cfg, "spt_private_reader", False))
                        or bool(getattr(cfg, "spt_use_pgsa_bundle", False))):
                    raise ValueError(
                        "spt_use_online_stats 与旧 three_way_router/"
                        "private_reader/spt_use_pgsa_bundle 消融互斥")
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
                step_param=str(getattr(cfg, "spt_step_param", "sigmoid")),
                stop_threshold=float(getattr(cfg, "spt_stop_threshold", 0.5)),
                gate_enabled=bool(getattr(cfg, "spt_gate_enabled", True)),
                gate_temperature=float(getattr(cfg, "spt_gate_temperature", 1.0)),
                gate_init_bias=float(getattr(cfg, "spt_gate_init_bias", 0.0)),
                z0_blend=(_spt_mode == "auto"),
                three_way_router=bool(getattr(cfg, "spt_three_way_router", False)),
                private_reader=bool(getattr(cfg, "spt_private_reader", False)),
                soft_modulation=bool(getattr(cfg, "spt_use_online_stats", False)),
                soft_mod_init_bias=float(
                    getattr(cfg, "spt_soft_mod_init_bias", 2.0)),
            )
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
                cfg.dim, int(cfg.depth), _decoder_heads(cfg.dim),
                vres_align_gain=float(getattr(
                    cfg, "decoder_cross_attn_value_resid_align_gain",
                    0.0) or 0.0))
            self.text_decoder._block_source_attn_ref = [self.block_source_attn]
        # DEV §2.2.307/§2.2.308 PGSA-NRS：opt-in 门控对齐 + 噪声参考软收缩。
        # 默认关闭时不建模块；开启时仅增加 EMA 统计 buffer（无新参数）。
        self.pgsa_nrs = None
        if bool(getattr(cfg, "pgsa_nrs_enabled", False)):
            from model.optin.pgsa_nrs import PGSANRSState
            self.pgsa_nrs = PGSANRSState(
                cfg.dim,
                ema_decay=float(getattr(cfg, "pgsa_nrs_ema_decay", 0.95)),
                gamma=float(getattr(cfg, "pgsa_nrs_gamma", 2.0)),
                gate_ema_beta=float(getattr(cfg, "pgsa_nrs_gate_ema_beta", 0.9)),
                semantic_rank=int(getattr(cfg, "pgsa_nrs_semantic_rank", 16)),
                noise_rank=int(getattr(cfg, "pgsa_nrs_noise_rank", 8)),
                update_every=int(getattr(cfg, "pgsa_nrs_update_every", 10)),
                metric_head_enabled=bool(getattr(
                    cfg, "pgsa_nrs_metric_head_enabled", False)),
                metric_head_hidden=int(getattr(
                    cfg, "pgsa_nrs_metric_head_hidden", 32)),
                metric_head_cond_max=float(getattr(
                    cfg, "pgsa_nrs_metric_head_cond_max", 100.0)),
                metric_head_stopgrad_inputs=bool(getattr(
                    cfg, "pgsa_nrs_metric_head_stopgrad_inputs", True)),
                fiber_calibrate_enabled=bool(getattr(
                    cfg, "pgsa_nrs_fiber_calibrate_enabled", False)),
                fiber_calibrate_decay=float(getattr(
                    cfg, "pgsa_nrs_fiber_calibrate_decay", 0.95)),
                fiber_calibrate_min_share=float(getattr(
                    cfg, "pgsa_nrs_fiber_calibrate_min_share", 0.02)),
            )
        # DEV §2.2.327：rewrite 分支零初始化残差适配器。注册顺序必须位于
        # __init__ 最末尾，使新参数处于 model.parameters() 尾部（旧 ckpt resume
        # 时 optimizer 前缀保留逻辑依赖该顺序）。
        self.t2t_adapter = None
        if bool(getattr(cfg, "t2t_rewrite_adapter", False)):
            self.t2t_adapter = nn.Linear(cfg.dim, cfg.dim)
            nn.init.zeros_(self.t2t_adapter.weight)
            nn.init.zeros_(self.t2t_adapter.bias)
        # DEV §2.2.329：SPT 语义目标 + decoder 侧 fiber 细节流解码器（opt-in，默认关闭）。
        # 注册顺序位于 __init__ 最末尾，新参数处于 model.parameters() 尾部，
        # 使旧 ckpt resume 的 optimizer 参数组前缀保持历史对应。
        self.spt_fiber_image = None
        self.spt_fiber_text = None
        if bool(getattr(cfg, "spt_fiber_decoder_enabled", False)):
            from model.image_recon import patch_output_dim
            from model.optin.spt_fiber_decoder import SptFiberDecoder
            _fiber_kw = dict(
                readout="identity",
                depth=int(getattr(cfg, "spt_fiber_depth", 2)),
                heads=int(getattr(cfg, "spt_fiber_heads", 4)),
                mlp_ratio=float(getattr(cfg, "spt_fiber_mlp_ratio", 2.0)),
                use_adaln=bool(getattr(cfg, "spt_fiber_use_adaln", True)),
                grad_checkpoint=bool(getattr(
                    cfg, "spt_fiber_grad_checkpoint", False)),
                stopgrad_cond=bool(getattr(
                    cfg, "spt_fiber_stopgrad_cond", True)),
                fiber_floor=float(getattr(cfg, "spt_fiber_floor", 0.05)),
                noncollapse_weight=float(getattr(
                    cfg, "spt_fiber_noncollapse_weight", 0.1)),
                euler_steps=int(getattr(cfg, "spt_fiber_steps", 10)),
                velocity_dim=int(getattr(cfg, "spt_fiber_velocity_dim", 0) or 0),
                endpoint_weight=float(getattr(
                    cfg, "spt_fiber_endpoint_weight", 0.0) or 0.0),
            )
            _img_fiber_dim = patch_output_dim(cfg)
            self.spt_fiber_image = SptFiberDecoder(
                cfg.dim, _img_fiber_dim, _img_fiber_dim, **_fiber_kw)
            self.spt_fiber_text = SptFiberDecoder(
                cfg.dim, cfg.dim, cfg.dim, **_fiber_kw)
        # DEV §2.2.333：SPT 闭式 OU 平稳高斯图像纤维头（opt-in，默认关闭）。
        # 末尾注册，新参数位于 model.parameters() 尾部，旧 ckpt resume 前缀对应不变。
        self.spt_ou_image = None
        if bool(getattr(cfg, "spt_ou_fiber_enabled", False)):
            from model.image_recon import patch_output_dim
            from model.optin.spt_ou_fiber import SptOuFiberHead
            self.spt_ou_image = SptOuFiberHead(
                cond_dim=int(cfg.dim),
                fiber_dim=int(patch_output_dim(cfg)),
                hidden_dim=int(getattr(cfg, "spt_ou_fiber_hidden", 128)),
                init_var=float(getattr(cfg, "spt_ou_fiber_init_var", 1.0)),
                logvar_min=float(getattr(cfg, "spt_ou_fiber_logvar_min", -8.0)),
                logvar_max=float(getattr(cfg, "spt_ou_fiber_logvar_max", 4.0)),
                stopgrad_cond=bool(getattr(
                    cfg, "spt_ou_fiber_stopgrad_cond", True)),
            )

    def _reset_ac_buffer(self):
        """清空本 optimizer step 的 M̄ window 与只读诊断缓冲。

        token/位置缓冲只在完整诊断步更新；ema / calib 尺度跨 step 持久，不在此重置。
        """
        self.memory_bank.reset_window()
        self._ac_buf_tok_i = []
        self._ac_buf_tok_t = []
        self._pos_diag_i = None
        self._pos_diag_t = None
        self._sample_pending = {"image": [], "text": []}
        self._sample_step_rows = {"image": [], "text": []}
        self._pooled_mean_pr_rows = {"image": [], "text": []}
        self._sequence_mean_pending = {"image": [], "text": []}
        self._native_pool_teachers = None
        if self._native_pool_pending is not None:
            self._native_pool_pending = {}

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
        for mod, queue in (("image", self.sample_queue_image),
                          ("text", self.sample_queue_text)):
            rows = self._sample_pending.get(mod) or []
            if rows:
                queue.enqueue(torch.cat(rows, dim=0))
            self._sample_pending[mod] = []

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
                mode="pretrain", diagnostics=True,
                return_contrib=False, return_weighted=False, global_micro_step=None,
                region_meta=None,
                good_view_img=None, good_view_txt=None, image_keys=None,
                micro_index=None, grad_accum=None,
                text_alignment_mask=None, text_condition_mask=None,
                style_meta_pairs=None):
        """训练前向。mode="pretrain"：编码→对齐/推理→解码（§2-§5）；
        mode="flow"：只训速度场 v_ψ（§4.2(e)），冻结 E_ξ/E_θ，仅 velocity 产生梯度。

        包成 model(...) 使 loss 出自 model.forward，从而能被
        torch.nn.parallel.DistributedDataParallel 正确包裹并同步梯度（直接调用
        image_online/text_decoder 等子模块会绕过 DDP 梯度同步）。
        """
        if mode == "flow":
            return self._forward_flow(img, txt, pad_id=pad_id)
        from training.losses import forward_losses

        return forward_losses(self, img, txt, pad_id, mask_id, step=step,
                              total_steps=total_steps,
                              diagnostics=diagnostics, return_contrib=return_contrib,
                              return_weighted=return_weighted,
                              global_micro_step=global_micro_step,
                              region_meta=region_meta,
                              good_view_img=good_view_img,
                              good_view_txt=good_view_txt,
                              image_keys=image_keys,
                              micro_index=micro_index,
                              grad_accum=grad_accum,
                              text_alignment_mask=text_alignment_mask,
                              text_condition_mask=text_condition_mask,
                              style_meta_pairs=style_meta_pairs)

    def _forward_flow(self, img, txt, pad_id=None):
        """Flow 阶段：冻结 online 条件与目标分布，只训练速度场。"""
        if self.velocity is None:
            raise ValueError("Flow 阶段需要 flow_enabled=True（模型未启用速度场 v_ψ）。")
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
        # reader 原语之间不承诺权重迁移：linear / attention 的
        # txt_from_img 参数语义与形状不同，检测到 ckpt 不是当前原语时整块丢弃，
        # 由当前初始化重建；只有同一原语才逐键恢复。
        _reader_prefix = {
            "attention": "txt_from_img.qkv.",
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
        if getattr(self, "teacher_global_proj", None) is None:
            # 未启用 §2.2.30 时，旧 ckpt 的全局 token 投影 buffer 不属于当前模型。
            _drop_prefixes.append("teacher_global_proj")
        if getattr(self, "np_mean_initialized_image", None) is None:
            # C43 残差关闭时，旧 ckpt 的四个运行均值 buffer 不属于当前模型。
            _drop_prefixes.extend((
                "np_z_mean_", "np_proj_mean_", "np_teacher_mean_",
                "np_mean_initialized_"))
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
                           "sample_contrast.", "sample_queue_image.",
                           "sample_queue_text.")
        # DEV §2.2.182（C569）：文本头换型后的新键允许缺失（见上方 _drop_prefixes 的说明）。
        allowed_missing += _text_head_linear_missing
        if (getattr(getattr(self, "image_online", None), "semantic_pool", None) is not None
                or getattr(getattr(self, "text_online", None), "semantic_pool", None) is not None):
            # §2.2.227 SAP 是新增池化层；从旧 ckpt init-from 时从当前初始化开始。
            allowed_missing += ("image_online.semantic_pool.", "text_online.semantic_pool.")
        if int(getattr(self.cfg, "text_connector_adapter_rank", 0) or 0) > 0:
            # DEV §2.2.142（TCA）：旧 ckpt 没有低秩旁路 A/B；A 用当前初始化、
            # B 为零初始化，因此从任意已有 ckpt 增量训练时允许缺失。
            allowed_missing += ("text_online.patch_embed.adapter_a.",
                                "text_online.patch_embed.adapter_b.",
                                "text_target.patch_embed.adapter_a.",
                                "text_target.patch_embed.adapter_b.")
        if self.cfg.image_frontend == "siglip2" and self.cfg.freeze_vision:
            # 固定视觉塔由 from_pretrained 恢复，不写入实验 checkpoint。
            allowed_missing += ("image_online.patch_embed.vision.",
                                "image_target.patch_embed.vision.",
                                "anchor_image.patch_embed.vision.")
        if self.cfg.text_frontend == "siglip2_text" and self.cfg.freeze_text_tower:
            allowed_missing += ("text_online.patch_embed.text.",
                                "text_target.patch_embed.text.",
                                "anchor_text.patch_embed.text.")
        if getattr(self.cfg, "text_head_input_norm", "none") == "running_std":
            # C195：running 标准化缓冲从 0/1 初始化；旧 ckpt 允许缺失。
            allowed_missing += ("text_online.head_norm.", "text_target.head_norm.",
                                "anchor_text.head_norm.")
        if (bool(getattr(self.cfg, "raw_teacher_mean_target_center", False))
                and float(getattr(self.cfg, "raw_teacher_mean_weight", 0.0) or 0.0) > 0.0):
            # §2.2.271：目标规范均值 buffer 为新运行统计，旧 ckpt 从 0 累积。
            allowed_missing += (
                "rta_target_mean_image", "rta_target_mean_text",
                "rta_target_mean_count")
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
        if getattr(self, "spt", None) is not None:
            # Opt-in SPT 是全新无噪路径模块；旧 ckpt resume 时按构造初始化缺失的 spt.*。
            allowed_missing += ("spt.",)
        if getattr(self, "pgsa_nrs", None) is not None:
            # DEV §2.2.307/§2.2.308 PGSA-NRS：仅 EMA buffer，无参数；旧 ckpt 允许缺失。
            allowed_missing += ("pgsa_nrs.",)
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
        if (bool(getattr(self.cfg, "teacher_global_token", False))
                and self.teacher_global_proj is not None):
            allowed_missing += ("teacher_global_proj",)
        if (float(getattr(self.cfg, "native_pool_residual_weight", 0.0) or 0.0)
                > 0.0):
            # C43 运行均值从零初始化；旧 ckpt 没有这些 buffer 时允许缺失。
            allowed_missing += ("np_z_mean_", "np_proj_mean_",
                                "np_teacher_mean_", "np_mean_initialized_")
        if getattr(self, "pooled_frame", None) is not None:
            # DEV §2.2.154：旧 ckpt 没有帧；从恒等初始化开始（frame 是坐标变换，
            # 恒等起步不会破坏已有读出）。
            allowed_missing += ("pooled_frame.",)
        if getattr(getattr(self, "text_decoder", None), "source_cross_attn", None) is not None:
            # DEV §2.2.198：M4 cross-attn 是 opt-in 新模块；旧 ckpt 没有这些参数时从
            # 初始化开始，开启后由训练学习（关闭时模块不存在，不影响旧路径）。
            allowed_missing += ("text_decoder.source_cross_attn.",)
        if getattr(self, "t2t_adapter", None) is not None:
            # DEV §2.2.327：零初始化残差适配器是 opt-in 新模块；旧 ckpt 没有参数时
            # 从零初始化开始（初始恒等）。
            allowed_missing += ("t2t_adapter.",)
        if getattr(self, "spt_fiber_image", None) is not None:
            # DEV §2.2.329：decoder 侧 fiber 细节流是 opt-in 新模块；旧 ckpt resume
            # 时按构造初始化缺失参数。
            allowed_missing += ("spt_fiber_image.", "spt_fiber_text.")
        if getattr(self, "spt_ou_image", None) is not None:
            # DEV §2.2.333：闭式 OU 高斯纤维头是 opt-in 新模块；旧 ckpt resume
            # 时按构造初始化缺失参数。
            allowed_missing += ("spt_ou_image.",)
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

    def restore_missing_targets_from_online(self, state_dict):
        """旧 checkpoint 缺 target/anchor 时才重建；新 checkpoint 的值保持原样。"""
        normalized = normalize_state_dict_keys(state_dict)
        if not any(k.startswith("image_target.") for k in normalized):
            self.init_target_from_online()
        elif getattr(self, "anchor_image", None) is not None and not any(
                k.startswith("anchor_image.") for k in normalized):
            self.reset_anchor_from_online()

    def _online_state_for_copy(self, online, dst):
        sd = online.state_dict()
        if getattr(dst, "semantic_pool", None) is None:
            sd = {k: v for k, v in sd.items() if not k.startswith("semantic_pool.")}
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
