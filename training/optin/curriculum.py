"""实验性课程扩展（opt-in；默认关闭，主干不得 eager import 本模块）。

由 ``model/optin/config.py`` 的 ``curriculum_optin_mode`` 激活；当前尚未注册任何
opt-in 课程模式（``OPTIN_CURRICULUM_MODES`` 为空），默认 ``"none"`` 时主干只走
``training/curriculum.py`` 的 trunk 模式（none / stream），不会导入本模块。

后续实验课程模式须先在 math/active.md 推导 + Lean 形式化验证 + dev 小批验证，
再加入 ``OPTIN_CURRICULUM_MODES`` 并实现下列 hook；关闭实验时可直接删除本模块。
"""

from __future__ import annotations

OPTIN_CURRICULUM_MODES = ()


def validate_optin_curriculum(mode):
    mode = str(mode or "none")
    if mode != "none" and mode not in OPTIN_CURRICULUM_MODES:
        raise ValueError(
            f"未知 curriculum_optin_mode={mode!r}；当前未注册任何 opt-in 课程模式"
            f"（已注册：{OPTIN_CURRICULUM_MODES}）")
    return mode


def optin_gates(step, total_steps, cfg):
    """返回覆盖 trunk 默认 1.0 的 gate 字典；当前无已注册模式。"""
    validate_optin_curriculum(getattr(cfg, "curriculum_optin_mode", "none"))
    return {}


def optin_lr_scale(step, total_steps, cfg, group_name):
    """返回参数组 lr 的 opt-in 课程缩放；当前无已注册模式，恒 1.0。"""
    validate_optin_curriculum(getattr(cfg, "curriculum_optin_mode", "none"))
    return 1.0


def optin_cross_mask_ratio(step, total_steps, cfg):
    """返回 opt-in 交叉掩码比例；当前无已注册模式，沿用 trunk 线性爬升。"""
    validate_optin_curriculum(getattr(cfg, "curriculum_optin_mode", "none"))
    from training.curriculum import cross_mask_ratio
    return cross_mask_ratio(
        step, total_steps, cfg.cross_mask_ratio_start, cfg.cross_mask_ratio_end)


def optin_schedule_steps(cfg):
    """返回 opt-in 课程配方自带的 schedule_steps；当前无已注册模式，返回 None。"""
    validate_optin_curriculum(getattr(cfg, "curriculum_optin_mode", "none"))
    return None
