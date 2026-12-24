"""训练日志的 opt-in 分组：历史实验机制与详细诊断。

默认训练不加载本模块；只有 ``--track-optin <group,...>`` 或 ``all`` 才会
按组显式打开对应日志键，避免实验项重新污染默认 TensorBoard。
"""

from __future__ import annotations

from training.tracking import TrackingGroup


def _prefixes(names: tuple[str, ...]) -> tuple[str, ...]:
    return tuple(f"{name}*" for name in names)


_TOKEN_DETAIL = (
    "token_local_", "group_within_", "token_between_pr_over_d_",
    "token_between_top1_energy_", "token_center_cos_", "token_frontend_center_cos_",
    "token_direct_ctx_", "token_ctx_recon_", "token_c9_", "token_c10_", "token_c17_",
    "token_mpr_", "token_corr_", "token_trace_norm_", "token_mid_cos_",
)

_TOKEN_DETAIL_TERMS = (
    "token_local_", "group_within_", "token_between_pr_over_d_",
    "token_between_top1_energy_", "token_center_cos", "token_frontend_center_cos",
    "token_direct_ctx", "token_ctx_recon", "token_c9", "token_c10", "token_c17",
    "token_mpr", "token_corr", "token_trace_norm", "token_mid_cos",
    "token_center_pr", "token_var", "token_trace",
    "token_anchor",
    "token_within", "token_pos_pr", "token_pos_energy", "token_pos_spectral",
)

_LEGACY_TERMS = (
    "asv_verifier", "caption_bow", "itm", "minimal_pair",
    "hard_pair_token", "hard_pair_text_token", "target_logit",
    "cross_cf", "cross_ms", "cross_zero_util", "cross_center",
    "source_swap_margin", "residual_queue", "residual_vicreg",
    "cross_spectrum", "paired_contrast", "paired_hsic",
    "sample_slot", "sample_anti", "sample_window", "sample_window_anti",
    "sample_contrast_anti", "sample_pool",
    "source_margin", "shared_concept", "shared_concept_token",
    "instance_retention", "stat_pred",
    "region_jepa", "region_phrase_margin", "region_",
    "class_gram", "semantic_cone",
    "teacher_memory_distill", "teacher_cross_gram", "teacher_token_anchor",
    "teacher_global_pred", "teacher_global_pred_anti", "teacher_key_contrast",
    "frozen_bank", "cross_pool_distill", "word_proto", "word_bank",
    "shared_subspace", "shared_subspace_distill", "relational_metric",
    "snc", "content_word_head", "icb", "cg_mce",
    "pooled_frame", "adaptive_frame", "ssm_spec",
    "flow", "flow_cond", "image_flow",
    "cross_pred_center", "cross_pred_pool_residual", "cross_txt",
    "z_mean_energy_ratio", "z_mean_energy_barrier",
    "native_token", "native_residual", "native_pool",
    "word_readout", "gauge_frame", "gauge_",
    "cov", "var",
)

OPTIN_GROUPS: dict[str, TrackingGroup] = {
    "mbar_detail": TrackingGroup(
        "mbar_detail",
        stats=(
            "mbar_seq_ema_fast_*", "mbar_seq_ema_slow_*", "mbar_seq_window_*",
            "mbar_def_*", "mbar_delta_*",
        ),
    ),
    "token_detail": TrackingGroup(
        "token_detail",
        stats=_TOKEN_DETAIL,
        parts=_prefixes(_TOKEN_DETAIL_TERMS),
        contrib=_prefixes(_TOKEN_DETAIL_TERMS),
    ),
    "cross_pred_detail": TrackingGroup(
        "cross_pred_detail",
        stats=("cross_pred_*",),
        parts=("cross_pred_*",),
        contrib=("cross_pred_pool_residual",),
    ),
    "pooled_detail": TrackingGroup(
        "pooled_detail",
        stats=("pooled_mean_pr_*",),
        parts=("pooled_mean_pr_*",),
        contrib=("pooled_mean_pr_*",),
    ),
    "sample_contrast_detail": TrackingGroup(
        "sample_contrast_detail",
        stats=(
            "sample_contrast_*", "sample_queue_*",
            "sample_global_pairs", "sample_local_pairs",
        ),
        parts=("sample_contrast*",),
        contrib=("sample_contrast*",),
    ),
    "legacy_features": TrackingGroup(
        "legacy_features",
        stats=_prefixes(_LEGACY_TERMS),
        parts=_prefixes(_LEGACY_TERMS),
        contrib=_prefixes(_LEGACY_TERMS),
    ),
}

OPTIN_GROUP_NAMES = tuple(sorted(OPTIN_GROUPS))


def enabled_optin_groups(requested: set[str]) -> tuple[TrackingGroup, ...]:
    """返回显式请求的 opt-in 分组；未知组名 fail-closed。"""
    if "all" in requested:
        return tuple(OPTIN_GROUPS[name] for name in OPTIN_GROUP_NAMES)
    unknown = sorted(requested - set(OPTIN_GROUPS))
    if unknown:
        raise ValueError(
            f"未知的 tracking_optin 分组 {unknown}；可选: "
            f"{', '.join(OPTIN_GROUP_NAMES)}, all")
    return tuple(OPTIN_GROUPS[name] for name in sorted(requested))
