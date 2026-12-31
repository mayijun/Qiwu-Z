"""训练日志追踪策略：默认主干（trunk）白名单与 opt-in 分组加载。

TensorBoard 标量只允许写入两类键：
* trunk 组：`TRUNK_GROUPS` 中当前默认训练配置真正需要的损失、优化器/步时、
  数据统计与反塌缩核心诊断，按 cfg 中的权重/开关条件启用；
* opt-in 组：`training.optin.tracking` 中注册的实验机制与详细诊断分组，只有
  显式传入 ``tracking_optin``（CLI ``--track-optin``，支持逗号分隔或 ``all``）
  时才懒加载并启用。

未匹配任何启用组的键一律不写 TensorBoard，避免日志项随实验机制累积膨胀。
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Callable, Mapping


def _num(cfg: Any, name: str) -> float:
    try:
        return float(getattr(cfg, name, 0.0) or 0.0)
    except (TypeError, ValueError):
        return 0.0


def _any_weight(cfg: Any, names: tuple[str, ...]) -> bool:
    return any(_num(cfg, name) > 0.0 for name in names)


def _matches(patterns: tuple[str, ...], key: str) -> bool:
    for pattern in patterns:
        if pattern.endswith("*"):
            if key.startswith(pattern[:-1]):
                return True
        elif key == pattern:
            return True
    return False


@dataclass(frozen=True)
class TrackingGroup:
    """日志键分组；patterns 支持精确键名或以 ``*`` 结尾的前缀。"""

    name: str
    stats: tuple[str, ...] = ()
    parts: tuple[str, ...] = ()
    contrib: tuple[str, ...] = ()
    enabled: Callable[[Any], bool] | None = None

    def is_enabled(self, cfg: Any) -> bool:
        return True if self.enabled is None else bool(self.enabled(cfg))

    def allow_stat(self, key: str) -> bool:
        return _matches(self.stats, key)

    def allow_part(self, key: str) -> bool:
        return _matches(self.parts, key)

    def allow_contrib(self, key: str) -> bool:
        return _matches(self.contrib, key)


# —— 主干：当前默认训练的核心观测 ——
# 仅保留损失对账、优化器/步时、数据分布和反塌缩/谱几何的核心读数；详细字段
# 与历史实验机制分组见 training/optin/tracking.py。
TRUNK_GROUPS: tuple[TrackingGroup, ...] = (
    TrackingGroup(
        "trunk_loss_core",
        parts=(
            "jepa*",
            "recon_img", "recon_txt",
            "cross_img", "cross_txt",
        ),
        contrib=("jepa", "recon", "cross"),
    ),
    TrackingGroup(
        "trunk_sbpt",
        stats=("sbpt_*",),
        parts=(),
        contrib=(),
        enabled=lambda c: int(getattr(c, "sbpt_step_period", 0) or 0) > 0,
    ),
    TrackingGroup(
        "trunk_spt",
        stats=("spt_*",),
        parts=("spt", "spt_ou_fiber_image"),
        contrib=("spt", "spt_ou_fiber_image"),
        enabled=lambda c: bool(getattr(c, "spt_enabled", False)),
    ),
    TrackingGroup(
        "trunk_pgsa_nrs",
        stats=("pgsa_nrs_*",),
        parts=("pgsa_nrs", "pgsa_nrs_align", "pgsa_nrs_noise"),
        contrib=("pgsa_nrs",),
        enabled=lambda c: bool(getattr(c, "pgsa_nrs_enabled", False)),
    ),
    TrackingGroup(
        "trunk_predictability",
        stats=("predictability_*",),
        parts=(),
        contrib=(),
        enabled=lambda c: bool(getattr(c, "predictability_stratified_loss", False)),
    ),
    TrackingGroup(
        "trunk_text_comp",
        stats=("text_comp_ce", "text_comp_suffix_tokens"),
        parts=("text_comp",),
        contrib=("text_comp",),
        enabled=lambda c: _num(c, "text_comp_weight") > 0.0,
    ),
    TrackingGroup(
        "trunk_grounded_text_comp",
        stats=("grounded_text_comp_ce", "grounded_text_comp_suffix_tokens"),
        parts=("grounded_text_comp",),
        contrib=("grounded_text_comp",),
        enabled=lambda c: _num(c, "grounded_text_comp_weight") > 0.0,
    ),
    TrackingGroup(
        "trunk_image_comp",
        stats=("image_comp_mse", "image_comp_masked_patches"),
        parts=("image_comp",),
        contrib=("image_comp",),
        enabled=lambda c: _num(c, "image_comp_weight") > 0.0,
    ),
    TrackingGroup(
        "trunk_style_meta_invariance",
        stats=("style_meta_invariance_*",),
        parts=("style_meta_invariance",),
        contrib=("style_meta_invariance",),
        enabled=lambda c: _num(c, "style_meta_invariance_weight") > 0.0,
    ),
    TrackingGroup(
        "trunk_decoder_source_dropout",
        stats=("decoder_crossattn_source_dropout_*",),
        enabled=lambda c: _num(c, "decoder_crossattn_source_dropout_prob") > 0.0,
    ),
    TrackingGroup(
        "trunk_decoder_source_corrupt",
        stats=("decoder_crossattn_source_corrupt_*",),
        enabled=lambda c: _num(c, "decoder_crossattn_source_corrupt_prob") > 0.0,
    ),
    TrackingGroup(
        "trunk_geometry_core",
        stats=(
            "z_std_img", "z_std_txt", "cross_cos_sim", "txt_acc",
            "token_ipr_img", "token_ipr_txt",
            "token_std_img", "token_std_txt",
            "token_pr_over_d_img", "token_pr_over_d_txt",
            "token_top1_energy_img", "token_top1_energy_txt",
            "token_rank_r_img", "token_rank_r_txt",
            "token_within_n_image", "token_within_n_text",
            "token_within_pr_over_d_image", "token_within_pr_over_d_text",
            "token_within_top1_energy_image", "token_within_top1_energy_text",
            "token_between_g_image", "token_between_g_text",
            "token_pos_img_*", "token_pos_txt_*",
            "semantic_text_tokens", "control_text_tokens", "valid_text_tokens",
            "update_scope_*", "update_active_*",
        ),
        parts=("token_window_*",),
    ),
    TrackingGroup(
        "trunk_mbar",
        stats=("mbar_final_window_*", "mbar_seq_window_image_g", "mbar_seq_window_text_g"),
        enabled=lambda c: bool(getattr(c, "mbar_enabled", True)),
    ),
    TrackingGroup(
        "trunk_cross_pred",
        stats=(
            "cross_pred_active_rows_img", "cross_pred_active_rows_txt",
            "cross_pred_active_targets",
            "cross_pred_source_present_img", "cross_pred_source_present_txt",
            "cross_pred_target_tokens_img", "cross_pred_target_tokens_txt",
            "cross_pred_target_valid_img", "cross_pred_target_valid_txt",
        ),
        parts=("cross_pred", "cross_pred_img", "cross_pred_txt"),
        contrib=("cross_pred",),
        enabled=lambda c: bool(getattr(c, "cross_mask", True))
        or _num(c, "cross_mask_weight") > 0.0,
    ),
    TrackingGroup(
        "trunk_raw_teacher_mean",
        stats=(
            "raw_teacher_mean_cos_*", "raw_teacher_mean_mse_*",
            "teacher_global_norm_*", "teacher_global_pair_cos",
        ),
        parts=("raw_teacher_mean*",),
        contrib=("raw_teacher_mean",),
        enabled=lambda c: _num(c, "raw_teacher_mean_weight") > 0.0,
    ),
    TrackingGroup(
        "trunk_native_pool",
        stats=("native_pool_*", "native_residual_*", "native_token_*"),
        parts=("native_pool*", "native_token*"),
        contrib=("native_pool", "native_pool_residual", "native_token"),
        enabled=lambda c: _any_weight(c, (
            "native_pool_distill_weight", "native_pool_residual_weight",
            "native_token_distill_weight",
        )),
    ),
    TrackingGroup(
        "trunk_pooled_mean_pr",
        stats=(
            "pooled_mean_pr_value_*", "pooled_mean_pr_r_*",
            "pooled_mean_pr_g_*", "pooled_mean_pr_trace_*",
            "pooled_mean_pr_valid_*", "pooled_mean_pr_guard_*",
        ),
        parts=("pooled_mean_pr",),
        contrib=("pooled_mean_pr",),
        enabled=lambda c: _num(c, "pooled_mean_pr_weight") > 0.0,
    ),
    TrackingGroup(
        "trunk_co_train",
        stats=("co_train_*",),
        parts=("co_train_window_pr", "co_train_mean_pr"),
        contrib=("co_train_window_pr", "co_train_mean_pr"),
        enabled=lambda c: str(getattr(c, "encoder_co_train_guard", "auto") or "auto").lower() != "off"
        and _any_weight(c, ("co_train_window_pr_weight", "co_train_mean_pr_weight")),
    ),
    TrackingGroup(
        "trunk_token_spectral",
        stats=("token_spectral_gate_*", "token_spectral_window_*"),
        parts=("token_spectral*",),
        contrib=("token_spectral*",),
        enabled=lambda c: _num(c, "token_spectral_weight") > 0.0
        or _num(c, "token_trace_weight") > 0.0,
    ),
    TrackingGroup(
        "trunk_escape_align",
        stats=("higher_order_*",),
        parts=("escape_loss", "align_higher"),
        contrib=("escape_loss", "align_higher"),
        enabled=lambda c: _any_weight(c, ("escape_loss_weight", "higher_order_weight")),
    ),
    TrackingGroup(
        "trunk_gram_anchor",
        parts=("gram_anchor",),
        contrib=("gram_anchor",),
        enabled=lambda c: _num(c, "gram_anchor_weight") > 0.0,
    ),
    TrackingGroup(
        "trunk_token_anchor",
        parts=("token_anchor*",),
        contrib=("token_anchor", "token_anchor_img", "token_anchor_txt"),
        enabled=lambda c: _any_weight(c, ("token_anchor_weight", "token_anchor_img_weight")),
    ),
    TrackingGroup(
        "trunk_token_center_anchor",
        parts=("token_center_anchor*",),
        contrib=("token_center_anchor",),
        enabled=lambda c: _any_weight(c, (
            "token_center_anchor_weight", "token_center_anchor_img_weight",
        )),
    ),
    TrackingGroup(
        "trunk_token_frontend_center_anchor",
        parts=("token_frontend_center_anchor*",),
        contrib=("token_frontend_center_anchor", "token_frontend_center_anchor_img"),
        enabled=lambda c: _any_weight(c, (
            "token_frontend_center_anchor_weight",
            "token_frontend_center_anchor_img_weight",
        )),
    ),
    TrackingGroup(
        "trunk_psi",
        parts=("psi_*",),
        contrib=("psi_*",),
        enabled=lambda c: bool(getattr(c, "psi_enabled", True)) and _any_weight(c, (
            "psi_readout_weight", "psi_var_weight", "psi_h_var_weight",
            "psi_h_cov_weight", "psi_stop_weight", "psi_consist_weight",
            "psi_nontriv_weight", "psi_gen_weight",
        )),
    ),
    TrackingGroup(
        "trunk_score",
        stats=("score_valid_mask",),
        parts=("score_dsm", "score_anchor"),
        contrib=("score_dsm", "score_anchor"),
        enabled=lambda c: bool(getattr(c, "score_enabled", True)) and _any_weight(c, (
            "score_dsm_weight", "score_anchor_weight",
        )),
    ),
    TrackingGroup(
        "trunk_sample_contrast",
        stats=(
            "sample_contrast_valid", "sample_contrast_n_query", "sample_contrast_n_key",
            "sample_contrast_center", "sample_contrast_pos_logit", "sample_contrast_neg_logit",
            "sample_queue_*", "sample_global_pairs", "sample_local_pairs",
        ),
        parts=("sample_contrast",),
        contrib=("sample_contrast",),
        enabled=lambda c: _num(c, "sample_contrast_weight") > 0.0,
    ),
    TrackingGroup(
        "trunk_flow_pretrain",
        parts=("flow", "flow_cond", "image_flow"),
        contrib=("flow", "flow_cond", "image_flow"),
        enabled=lambda c: bool(getattr(c, "flow_in_pretrain", False)) and _any_weight(c, (
            "flow_weight", "flow_cond_weight", "image_flow_weight",
        )),
    ),
)


class TrackPolicy:
    """按 trunk / opt-in 组过滤 parts、stats、contrib 的日志键。"""

    def __init__(self, cfg: Any, groups: tuple[TrackingGroup, ...]):
        self.cfg = cfg
        self.groups = tuple(g for g in groups if g.is_enabled(cfg))
        self.dropped_stats: set[str] = set()
        self.dropped_parts: set[str] = set()
        self.dropped_contrib: set[str] = set()

    def allow_stat(self, key: str) -> bool:
        return any(g.allow_stat(key) for g in self.groups)

    def allow_part(self, key: str) -> bool:
        return any(g.allow_part(key) for g in self.groups)

    def allow_contrib(self, key: str) -> bool:
        bare = key[len("loss_contrib_"):] if key.startswith("loss_contrib_") else key
        return any(g.allow_contrib(bare) for g in self.groups)

    def filter_stats(self, mapping: Mapping[str, Any]) -> dict[str, Any]:
        return self._filter(mapping, self.allow_stat, self.dropped_stats)

    def filter_parts(self, mapping: Mapping[str, Any]) -> dict[str, Any]:
        return self._filter(mapping, self.allow_part, self.dropped_parts)

    def filter_contrib(self, mapping: Mapping[str, Any]) -> dict[str, Any]:
        return self._filter(mapping, self.allow_contrib, self.dropped_contrib)

    def _filter(self, mapping, allow, dropped):
        out = {}
        for key, value in mapping.items():
            if allow(key):
                out[key] = value
            else:
                dropped.add(key)
        return out

    @property
    def dropped_keys(self) -> set[str]:
        return self.dropped_stats | self.dropped_parts | self.dropped_contrib


def build_tracking_policy(cfg: Any, tracking_optin: str = "") -> TrackPolicy:
    """构建日志策略；opt-in 分组仅在显式请求时才懒加载。"""
    groups = list(TRUNK_GROUPS)
    requested = {
        part.strip() for part in (tracking_optin or "").split(",") if part.strip()
    }
    if requested:
        from training.optin.tracking import enabled_optin_groups

        groups.extend(enabled_optin_groups(requested))
    return TrackPolicy(cfg, tuple(groups))
