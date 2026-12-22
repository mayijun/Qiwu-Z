"""训练侧 opt-in 初始化辅助函数（默认关闭；由 train.py 按调用点懒加载）。"""

import torch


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
