"""课程模式统一入口（trunk；实验扩展见 ``training/optin/curriculum.py``）。

2026-12-25 起旧多阶段课程（math/archive.md §3.4.2 的 S1→S2→S3 平稳性门控）
与渐进锚定课程 PAC 调度已移除并归档。当前默认 ``curriculum_mode="stream"``
固化最新主线实验配方（C935–C955 / C958–C973–C974–C977–C982–C985 的
``0.3b_stream`` fresh-stream 训练方式）：

- 单阶段训练：所有损失项从 step 0 起静态开启（gate=1.0），参数组 lr 不分段；
- 唯一随步数变化的调度是 cross-mask ratio 在 ``curriculum_schedule_steps``
  （默认 300，对应最新实验 ``--schedule-steps 300``）内从
  ``cross_mask_ratio_start`` 线性爬升到 ``cross_mask_ratio_end``，之后恒定；
- ``modality_update_mode=all`` 等训练编排沿用 trunk 配置默认值；
- 实验机制（SPT / AdaLN / SBPT 等）保留在 opt-in 配置中，默认关闭，可叠加到 stream。

另一种 trunk 模式 ``"none"`` 表示不启用课程配方：不提供默认 schedule horizon，
归一化分母沿用训练入口传入的 steps（等价旧全步长行为）；损失门控与 lr 仍恒 1.0。

实验性课程模式不得写入本模块：统一放 ``training/optin/curriculum.py``，由 opt-in
配置字段 ``curriculum_optin_mode`` 激活；仅当该字段非 ``"none"`` 时才按需懒加载
opt-in 实现，默认训练不导入 opt-in 包。任何新课程模式落地前仍须先完成
math/active.md 推导与 Lean 形式化验证，并先在 dev 小批验证，不得恢复旧课程字段。
"""

from __future__ import annotations

CURRICULUM_MODES = ("none", "stream")

_GATE_KEYS = (
    "image",
    "text",
    "psi_read",
    "psi_reg",
    "psi_change",
    "flow",
    "score_anchor",
)


def _validate(cfg):
    mode = str(getattr(cfg, "curriculum_mode", "stream") or "stream")
    if mode not in CURRICULUM_MODES:
        raise ValueError(
            f"未知 curriculum_mode={mode!r}；当前 trunk 支持 {CURRICULUM_MODES}")
    optin = str(getattr(cfg, "curriculum_optin_mode", "none") or "none")
    if optin != "none":
        from training.optin.curriculum import validate_optin_curriculum
        validate_optin_curriculum(optin)
    return mode, optin


def cross_mask_ratio(step, total_steps, start, end):
    """交叉掩码递进（§3.4）：ρ_mask(t)=min(end, start+(end-start)·t/T)。"""
    if step is None or total_steps is None:
        return 0.5 * (start + end)
    t = step / max(1, total_steps)
    return min(end, start + (end - start) * t)


def curriculum_cross_mask_ratio(step, total_steps, cfg):
    """当前课程模式的交叉掩码比例；trunk 模式复用统一线性爬升公式。"""
    _mode, optin = _validate(cfg)
    if optin != "none":
        from training.optin.curriculum import optin_cross_mask_ratio
        return float(optin_cross_mask_ratio(step, total_steps, cfg))
    return cross_mask_ratio(
        step, total_steps, cfg.cross_mask_ratio_start, cfg.cross_mask_ratio_end)


def curriculum_gates(step, total_steps, cfg):
    """返回各损失项的门控系数。

    trunk 的 ``none`` / ``stream`` 均为单阶段会话语义，全部为 1.0；
    若启用 opt-in 课程扩展，则由 opt-in 模块返回覆盖项。
    """
    _mode, optin = _validate(cfg)
    gates = {key: 1.0 for key in _GATE_KEYS}
    if optin != "none":
        from training.optin.curriculum import optin_gates
        over = optin_gates(step, total_steps, cfg)
        unknown = set(over) - set(_GATE_KEYS)
        if unknown:
            raise ValueError(f"opt-in curriculum 返回未知 gate 键: {sorted(unknown)}")
        gates.update({key: float(val) for key, val in over.items()})
    return gates


def curriculum_lr_scale(step, total_steps, cfg, group_name):
    """返回参数组 lr 的课程缩放；trunk 模式恒为 1.0，opt-in 可覆盖。"""
    _mode, optin = _validate(cfg)
    if optin != "none":
        from training.optin.curriculum import optin_lr_scale
        return float(optin_lr_scale(step, total_steps, cfg, group_name))
    return 1.0


def curriculum_schedule_steps(cfg):
    """课程配方自带的默认 schedule_steps；None ⇒ 训练入口沿用训练 steps。

    ``stream`` 取 trunk 字段 ``curriculum_schedule_steps``（最新主线实验为 300）；
    ``none`` 不提供课程 horizon（返回 None）。opt-in 模式可自定义。
    """
    mode, optin = _validate(cfg)
    if optin != "none":
        from training.optin.curriculum import optin_schedule_steps
        return optin_schedule_steps(cfg)
    if mode == "stream":
        steps = int(getattr(cfg, "curriculum_schedule_steps", 300) or 0)
        if steps <= 0:
            raise ValueError("curriculum_schedule_steps 必须为正整数")
        return steps
    return None
