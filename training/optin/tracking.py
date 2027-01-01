"""训练日志的 opt-in 分组：保留机制的详细诊断。

默认训练不加载本模块；只有 ``--track-optin <group,...>`` 或 ``all`` 才会
按组显式打开对应日志键，避免实验项污染默认 TensorBoard。
2026-12-25 新分支清理后仅保留 pooled_mean_pr 与 DGRA 的详细诊断分组。
"""

from __future__ import annotations

from training.tracking import TrackingGroup

OPTIN_GROUPS: dict[str, TrackingGroup] = {
    "pooled_detail": TrackingGroup(
        "pooled_detail",
        stats=("pooled_mean_pr_*",),
        parts=("pooled_mean_pr_*",),
        contrib=("pooled_mean_pr_*",),
    ),
    "dgra_detail": TrackingGroup(
        "dgra_detail",
        stats=("decoder_region_attn_*",),
        parts=("decoder_region_attn",),
        contrib=("decoder_region_attn",),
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
