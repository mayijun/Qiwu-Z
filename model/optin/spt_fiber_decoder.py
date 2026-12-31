"""SPT 语义目标 + decoder 侧 fiber 细节流解码器（DEV §2.2.329，默认关闭）。

几何模型（与 `docs/z-spt-submersion-noise-session.md` 和
`lean-math/LeanMath/Reasoning/SptDetailResidual.lean` 一致）：

    ambient decoder state x = (b, r) ∈ B × F
    semantic projection π(x) = b = z*   （SPT/encoder 的无噪语义目标）
    semantic fiber F_{z*} = {(z*, r) | r ∈ R^{d_f}}
    detail fiber r 只属于 decoder 侧，不写回共享 Z，也不向 Z 注入噪声。

decoder 算法不是把 x_t 硬锚到无噪点 (z*, 0)，而是让 flow 的 base 投影保持
在 z*，fiber 状态 r_t 从高斯噪声 r_0 经条件速度场积分到细节 fiber r_1：
    r_t = (1 - t) r_0 + t r_1,  v_phi(r_t, t, c=z*) -> r_1 - r_0
并在中间路径加 fiber 非塌缩惩罚，避免路径落到无噪点 (z*, 0)。最终细节残差
由 fiber readout head 输出，与既有语义 decoder 基线相加；共享 Z / 语义目标
(z*) 在细节分支中 detach，细节损失不会反写共享 Z。

该模块实现 Lean 已验证的乘积度量特例：
- 到语义纤维的距离只依赖 base 投影（本模块 base 固定为 z*，距离恒为 0）；
- 到无噪点 (z*, 0) 的环境距离由非零 fiber 能量承担。
O'Neill 耦合项在乘积度量下为 0；弯曲非乘积度量/黎曼测地线未在此实现。

2026-12-29 第二轮 opt-in 改进（`math/dev.md` §2.2.331，默认关闭/旧路径不变）：
- `velocity_dim>0`：P 维 fiber 经 in/out 线性瓶颈到 k 维速度主干再回 P 维，
  `vel_out` 零初始化（初始 v=0），identity readout 与完整 P 维残差目标不变；
- `endpoint_weight>0`：在 CFM 同一 (r_t,t) 加直接残差端点重构损失，同时给
  同维零初始化 linear readout head 提供梯度；
- `sample_fiber` 默认 `enforce_floor=True`：积分前与每步后对有效 token 做
  径向 floor 投影，exact-zero 能量回退到 `sqrt(floor*D)` 确定方向；
- `decode_image` 默认由 `out_dim/channels` 推断 patch 边长（匹配 patch16）。
"""

from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from model.flow import VelocityField


def _valid_token_mean(values, valid, zero_ref):
    """按 valid [B,L] 对 [B,L] 或 [B,L,D] 值做有效 token 均值；空集返回连通零。"""
    if valid is None:
        return values.mean()
    mask = valid.to(device=values.device, dtype=torch.bool)
    if mask.shape != values.shape[:2]:
        raise ValueError(
            f"valid 形状 {tuple(mask.shape)} 必须匹配 {tuple(values.shape[:2])}")
    w = mask.to(dtype=values.dtype)
    if values.ndim == 3:
        w = w.unsqueeze(-1)
    denom = w.sum() * (values.size(-1) if values.ndim == 3 else 1)
    out = (values * w).sum() / denom.clamp_min(1.0)
    return torch.where(denom > 0, out, zero_ref)


def patchify_image(images, patch_size):
    """将 [B,C,H,W] 图像切成 [B,L,C*p*p] token patch 序列。"""
    if images.ndim != 4:
        raise ValueError("patchify_image 需要 [B,C,H,W]")
    p = int(patch_size)
    b, c, h, w = images.shape
    if p <= 0 or h % p != 0 or w % p != 0:
        raise ValueError(f"patch_size={p} 必须整除图像尺寸 {h}x{w}")
    hp, wp = h // p, w // p
    patches = images.reshape(b, c, hp, p, wp, p)
    patches = patches.permute(0, 2, 4, 1, 3, 5).contiguous()
    return patches.reshape(b, hp * wp, c * p * p)


def unpatchify_image(patches, image_size, patch_size):
    """将 [B,L,C*p*p] patch 序列还原为 [B,C,H,W]。"""
    if patches.ndim != 3:
        raise ValueError("unpatchify_image 需要 [B,L,C*p*p]")
    p = int(patch_size)
    size = int(image_size)
    if p <= 0 or size % p != 0:
        raise ValueError(f"patch_size={p} 必须整除 image_size={size}")
    hp = wp = size // p
    b, length, dim = patches.shape
    if length != hp * wp:
        raise ValueError(
            f"patch token 数 {length} 与 image_size/patch_size 推导的 {hp * wp} 不一致")
    if dim % (p * p) != 0:
        raise ValueError(f"patch dim={dim} 必须能被 p^2={p * p} 整除")
    c = dim // (p * p)
    x = patches.reshape(b, hp, wp, c, p, p)
    x = x.permute(0, 3, 1, 4, 2, 5).contiguous()
    return x.reshape(b, c, hp * p, wp * p)


def fiber_geometry_metrics(z_base, noise_fiber, z_target=None, valid=None):
    """计算 base/fiber 几何诊断（与 Lean 纤维距离命题对应）。

    - ``base_sq``：``d_B^2(z_base, z_target)``；无 target 时表示 base 相对
      自身 SPT 目标为 0；
    - ``fiber_sq``：有效 token 的平均 ``||r||^2``；
    - ``fiber_distance_sq``：到语义纤维 ``F_{z_target}`` 的平方距离，只依赖 base；
    - ``ambient_noiseless_sq``：到无噪点 ``(z_target, 0)`` 的平方距离 =
      base_sq + fiber_sq。
    """
    if z_base.ndim != 3 or noise_fiber.ndim != 3:
        raise ValueError("z_base/noise_fiber 必须为 [B,L,D]")
    if z_base.shape[:2] != noise_fiber.shape[:2]:
        raise ValueError("z_base 与 noise_fiber 的 [B,L] 必须一致")
    if z_target is None:
        base_sq = z_base.new_zeros(())
    else:
        if z_target.shape != z_base.shape:
            raise ValueError("z_target 形状必须与 z_base 一致")
        diff2 = (z_base - z_target).pow(2).mean(dim=-1)
        base_sq = _valid_token_mean(diff2, valid, z_base.sum() * 0.0)
    fiber_sq = _valid_token_mean(
        noise_fiber.pow(2).mean(dim=-1), valid, noise_fiber.sum() * 0.0)
    return {
        "base_sq": base_sq,
        "fiber_sq": fiber_sq,
        "fiber_distance_sq": base_sq,
        "ambient_noiseless_sq": base_sq + fiber_sq,
    }


class SptFiberDecoder(nn.Module):
    """SPT 无噪语义目标上的 decoder 侧 fiber 细节流算法。

    参数：
      semantic_dim: SPT/encoder 语义 token 维数 d；
      fiber_dim: decoder 细节 fiber 维数 d_f（>0）；
      out_dim: fiber readout 输出残差维数（图像为 C*p*p；文本 hidden 模式为 d，
        vocab 模式为 vocab_size，后者经 ``decode_text(readout_weight=...)`` 读出）；
      readout: identity（fiber 状态直接作输出残差，需 fiber_dim==out_dim）或
        linear（零初始化读出头，初始回退语义基线）；
      depth/heads/mlp_ratio/use_adaln/grad_checkpoint: 复用 VelocityField；
      stopgrad_cond: 细节分支默认 detach 语义目标 z*，防细节损失反写共享 Z；
      fiber_floor/noncollapse_weight: 中间 fiber 能量下界与惩罚权重；
      euler_steps: 推理采样步数。
    """

    def __init__(
        self,
        semantic_dim,
        fiber_dim,
        out_dim,
        *,
        readout="linear",
        depth=2,
        heads=4,
        mlp_ratio=2.0,
        use_adaln=True,
        grad_checkpoint=False,
        stopgrad_cond=True,
        fiber_floor=0.05,
        noncollapse_weight=0.1,
        euler_steps=10,
        velocity_dim=0,
        endpoint_weight=0.0,
    ):
        super().__init__()
        semantic_dim = int(semantic_dim)
        fiber_dim = int(fiber_dim)
        out_dim = int(out_dim)
        depth = int(depth)
        heads = int(heads)
        euler_steps = int(euler_steps)
        velocity_dim = int(velocity_dim or 0)
        endpoint_weight = float(endpoint_weight)
        readout = str(readout)
        if readout not in ("linear", "identity"):
            raise ValueError("readout 只支持 linear|identity")
        if semantic_dim <= 0 or fiber_dim <= 0 or out_dim <= 0:
            raise ValueError("semantic_dim/fiber_dim/out_dim 必须 > 0")
        if readout == "identity" and fiber_dim != out_dim:
            raise ValueError(
                f"readout=identity 需要 fiber_dim==out_dim，收到 {fiber_dim}/{out_dim}")
        if depth < 1:
            raise ValueError("depth 必须 >= 1")
        if heads < 1:
            raise ValueError("heads 必须 >= 1")
        if velocity_dim < 0:
            raise ValueError("velocity_dim 必须 >= 0（0 表示不做 bottleneck）")
        if velocity_dim > fiber_dim:
            raise ValueError(
                f"velocity_dim={velocity_dim} 不能大于 fiber_dim={fiber_dim}")
        if velocity_dim > 0:
            if velocity_dim % heads != 0:
                raise ValueError(
                    f"velocity_dim={velocity_dim} 必须能被 heads={heads} 整除")
            cond_dim = velocity_dim
        else:
            if fiber_dim % heads != 0:
                raise ValueError(
                    f"fiber_dim={fiber_dim} 必须能被 heads={heads} 整除")
            cond_dim = fiber_dim
        if euler_steps < 1:
            raise ValueError("euler_steps 必须 >= 1")
        if float(fiber_floor) < 0.0:
            raise ValueError("fiber_floor 必须 >= 0")
        if float(noncollapse_weight) < 0.0:
            raise ValueError("noncollapse_weight 必须 >= 0")
        if not math.isfinite(endpoint_weight) or endpoint_weight < 0.0:
            raise ValueError("endpoint_weight 必须为有限非负数")
        if endpoint_weight > 0.0 and out_dim != fiber_dim:
            raise ValueError(
                "endpoint_weight>0 需要 out_dim==fiber_dim（残差读出与 target_fiber 同维）")
        self.semantic_dim = semantic_dim
        self.fiber_dim = fiber_dim
        self.out_dim = out_dim
        self.readout = readout
        self.stopgrad_cond = bool(stopgrad_cond)
        self.fiber_floor = float(fiber_floor)
        self.noncollapse_weight = float(noncollapse_weight)
        self.euler_steps = euler_steps
        self.velocity_dim = velocity_dim
        self.endpoint_weight = endpoint_weight
        # 语义条件投影：同维时保持恒等，少参数且不打乱既有 z* 坐标；
        # 不同维时线性投影到速度场条件空间（瓶颈模式下为 velocity_dim）。
        self.cond_proj = (
            nn.Identity() if semantic_dim == cond_dim
            else nn.Linear(semantic_dim, cond_dim))
        if velocity_dim > 0:
            # 参数瓶颈：P 维 fiber 状态 -> velocity_dim 速度主干 -> P 维速度；
            # 输出投影零初始化使初始速度 v=0（采样保持 r0），但保留完整 P 维
            # fiber/残差读出（identity readout），不退化为低秩输出瓶颈。
            self.vel_in = nn.Linear(fiber_dim, velocity_dim)
            self.velocity = VelocityField(
                velocity_dim,
                depth,
                heads,
                mlp_ratio=float(mlp_ratio),
                use_adaln=bool(use_adaln),
                grad_checkpoint=bool(grad_checkpoint),
                score_enabled=False,
                loop_depth=1,
            )
            self.vel_out = nn.Linear(velocity_dim, fiber_dim)
            nn.init.zeros_(self.vel_out.weight)
            nn.init.zeros_(self.vel_out.bias)
        else:
            self.vel_in = None
            self.vel_out = None
            # 复用的条件速度场 v_phi(r_t, t, c=z*)（旧路径逐位不变）。
            self.velocity = VelocityField(
                fiber_dim,
                depth,
                heads,
                mlp_ratio=float(mlp_ratio),
                use_adaln=bool(use_adaln),
                grad_checkpoint=bool(grad_checkpoint),
                score_enabled=False,
                loop_depth=1,
            )
        # identity：fiber 状态直接作为输出残差（图像 patch 残差 / 文本 hidden 残差）。
        # linear：零初始化读出头，使初始输出完全回退到既有语义 decoder 基线。
        if readout == "identity":
            self.head = None
        else:
            self.head = nn.Linear(fiber_dim, out_dim)
            nn.init.zeros_(self.head.weight)
            nn.init.zeros_(self.head.bias)

    def _readout(self, fiber_state):
        if self.readout == "identity":
            return fiber_state
        return self.head(fiber_state)

    def _velocity_forward(self, fiber_state, t, cond, valid):
        """条件速度场前向；瓶颈模式经 in/out 投影回到完整 fiber 维。"""
        if self.velocity_dim > 0:
            h = self.vel_in(fiber_state)
            v = self.velocity(
                h, t, c=cond, source_valid=valid, target_valid=valid)
            return self.vel_out(v)
        return self.velocity(
            fiber_state, t, c=cond, source_valid=valid, target_valid=valid)

    def _condition(self, z_star):
        if z_star.ndim != 3 or int(z_star.shape[-1]) != self.semantic_dim:
            raise ValueError(
                f"z_star 必须为 [B,L,{self.semantic_dim}]，收到 {tuple(z_star.shape)}")
        source = z_star.detach() if self.stopgrad_cond else z_star
        return self.cond_proj(source)

    def _noncollapse_penalty(self, fiber_state, valid):
        if self.noncollapse_weight <= 0.0 or self.fiber_floor <= 0.0:
            return fiber_state.sum() * 0.0
        energy = fiber_state.pow(2).mean(dim=-1)
        pen = F.relu(self.fiber_floor - energy).pow(2)
        return _valid_token_mean(pen, valid, fiber_state.sum() * 0.0)

    def flow_loss(
        self,
        z_star,
        target_fiber,
        valid=None,
        *,
        r0=None,
        t=None,
        return_info=False,
    ):
        """fiber rectified flow 训练损失：CFM + 中间 fiber 非塌缩惩罚。

        ``z_star`` 是 SPT/encoder 的无噪语义目标；``target_fiber [B,L,d_f]`` 是
        训练期目标细节 fiber（例如图像 patch 残差或目标 token 嵌入）。base 始终
        固定在 z*，噪声只在 fiber 中，不进入语义 Z。
        """
        if target_fiber.ndim != 3 or int(target_fiber.shape[-1]) != self.fiber_dim:
            raise ValueError(
                f"target_fiber 必须为 [B,L,{self.fiber_dim}]，"
                f"收到 {tuple(target_fiber.shape)}")
        if target_fiber.shape[:2] != z_star.shape[:2]:
            raise ValueError("z_star 与 target_fiber 的 [B,L] 必须一致")
        if valid is not None:
            valid = valid.to(device=z_star.device, dtype=torch.bool)
            if valid.shape != z_star.shape[:2]:
                raise ValueError("valid 形状必须匹配 [B,L]")
        # CFM 目标只监督纤维速度场；目标细节本身不回传梯度到 base/decoder 或数据。
        target_fiber = target_fiber.detach()
        cond = self._condition(z_star)
        if r0 is None:
            r0 = torch.randn_like(target_fiber)
        else:
            r0 = torch.as_tensor(r0, dtype=target_fiber.dtype,
                                 device=target_fiber.device)
            if r0.shape != target_fiber.shape:
                raise ValueError("r0 形状必须与 target_fiber 一致")
        b = target_fiber.size(0)
        if t is None:
            t = torch.rand(b, device=target_fiber.device,
                           dtype=target_fiber.dtype)
        else:
            t = torch.as_tensor(t, dtype=target_fiber.dtype,
                                device=target_fiber.device)
            if t.ndim == 0:
                t = t.expand(b)
            if t.shape != (b,):
                raise ValueError("t 形状必须为 [B] 或标量")
        tv = t.view(b, 1, 1)
        r_t = (1.0 - tv) * r0 + tv * target_fiber
        target_v = target_fiber - r0
        v_pred = self._velocity_forward(r_t, t, cond, valid)
        diff2 = (v_pred - target_v).pow(2).mean(dim=-1)
        cfm = _valid_token_mean(diff2, valid, v_pred.sum() * 0.0)
        nc = self._noncollapse_penalty(r_t, valid)
        # 直接残差端点重构（可选；默认 0 不改变旧损失）：用当前预测速度一步
        # 还原 r1，再用 readout 解码到输出残差空间；同时给零初始化 linear
        # readout head 提供梯度（identity readout 时等价于残差端点 MSE）。
        if self.endpoint_weight > 0.0:
            r1_hat = r_t + (1.0 - tv) * v_pred
            out_hat = self._readout(r1_hat)
            ep_diff2 = (out_hat - target_fiber).pow(2).mean(dim=-1)
            endpoint = _valid_token_mean(ep_diff2, valid, out_hat.sum() * 0.0)
        else:
            endpoint = v_pred.sum() * 0.0
        loss = cfm + self.noncollapse_weight * nc + self.endpoint_weight * endpoint
        if not return_info:
            return loss
        energy = r_t.pow(2).mean(dim=-1)
        info = {
            "loss": loss,
            "cfm": cfm,
            "noncollapse": nc,
            "endpoint": endpoint,
            "fiber_energy": _valid_token_mean(
                energy, valid, r_t.sum() * 0.0),
            "target_fiber_energy": _valid_token_mean(
                target_fiber.pow(2).mean(dim=-1), valid,
                target_fiber.sum() * 0.0),
            "base_to_fiber_distance_sq": z_star.new_zeros(()),
        }
        return loss, info

    def sample_fiber(
        self,
        z_star,
        valid=None,
        *,
        steps=None,
        r0=None,
        generator=None,
        enforce_floor=True,
        return_trajectory=False,
        return_info=False,
    ):
        """从噪声 r0 积分 fiber 细节流；base 投影恒等于 z*，不经过 (z*,0)。

        默认 ``enforce_floor=True``：积分前与每步积分后对有效 token 做径向
        floor 投影；正能量沿原方向缩放，exact-zero 能量回退到确定方向
        ``sqrt(floor*D)``，保证采样路径不落到无噪点 ``(z*,0)``。返回
        ``residual``（经读出）或 ``(residual, info)``；``info`` 含完整轨迹/
        最小 fiber 能量/距离诊断。
        """
        if z_star.ndim != 3:
            raise ValueError("z_star 必须为 [B,L,D]")
        if valid is not None:
            valid = valid.to(device=z_star.device, dtype=torch.bool)
            if valid.shape != z_star.shape[:2]:
                raise ValueError("valid 形状必须匹配 [B,L]")
        n_steps = self.euler_steps if steps is None else int(steps)
        if n_steps < 1:
            raise ValueError("steps 必须 >= 1")
        b, length, _ = z_star.shape
        device = z_star.device
        dtype = z_star.dtype
        if r0 is None:
            r = torch.randn(
                b, length, self.fiber_dim,
                device=device, dtype=dtype, generator=generator)
        else:
            r = torch.as_tensor(r0, device=device, dtype=dtype)
            if r.shape != (b, length, self.fiber_dim):
                raise ValueError(
                    f"r0 必须为 [B,L,{self.fiber_dim}]，收到 {tuple(r.shape)}")
        cond = self._condition(z_star)

        def _apply_floor(state):
            if not (enforce_floor and self.fiber_floor > 0.0):
                return state
            energy = state.pow(2).mean(dim=-1, keepdim=True)
            active = energy > 0.0
            scale = torch.where(
                active,
                (self.fiber_floor / energy.clamp_min(1e-12)).sqrt().clamp_min(1.0),
                torch.ones_like(energy))
            scaled = state * scale
            # exact-zero 回退：若能量严格为零，径向缩放无效，改为确定方向
            # 的 sqrt(floor) 向量，保证 floor 下界（见 L-SFI-1/3）。
            fallback = torch.zeros_like(state)
            fallback[..., 0] = math.sqrt(self.fiber_floor * self.fiber_dim)
            fixed = torch.where(active, scaled, fallback)
            if valid is not None:
                keep = valid.to(device=state.device, dtype=torch.bool).unsqueeze(-1)
                return torch.where(keep, fixed, state)
            return fixed

        r = _apply_floor(r)
        trajectory = [r] if return_trajectory else None
        dt = 1.0 / n_steps
        for step in range(n_steps):
            t_scalar = step / n_steps
            t = torch.full((b,), t_scalar, device=device, dtype=dtype)
            v = self._velocity_forward(r, t, cond, valid)
            r = _apply_floor(r + dt * v)
            if return_trajectory:
                trajectory.append(r)
        residual = self._readout(r)
        if not (return_info or return_trajectory):
            return residual
        energies = [
            _valid_token_mean(
                state.pow(2).mean(dim=-1), valid, state.sum() * 0.0)
            for state in (trajectory if trajectory is not None else [r])
        ]
        geom = fiber_geometry_metrics(z_star, r, z_target=z_star, valid=valid)
        info = {
            **geom,
            "fiber_energy": geom["fiber_sq"],
            "min_fiber_energy": torch.stack(energies).min(),
            "trajectory_steps": n_steps,
            "base_projection_equals_spt_target": True,
            "fiber_injected_into_shared_z": False,
        }
        if return_trajectory:
            info["trajectory"] = trajectory
        return residual, info

    def decode_image(
        self,
        base_image,
        z_star,
        valid=None,
        *,
        patch_size=None,
        steps=None,
        r0=None,
        enforce_floor=True,
        return_info=False,
    ):
        """图像 decoder 算法：SPT 语义基线 + fiber 细节流 patch 残差。

        ``patch_size=None`` 时由 ``out_dim / channels`` 推断 patch 边长（匹配
        cfg.vision_patch，支持 SigLIP2 的 patch16）；也可显式传入。
        """
        if base_image.ndim != 4:
            raise ValueError("base_image 必须为 [B,C,H,W]")
        h, w = int(base_image.shape[-2]), int(base_image.shape[-1])
        if h != w:
            raise ValueError("decode_image 暂只支持方形 base_image")
        channels = int(base_image.shape[1])
        if patch_size is None:
            if channels <= 0 or self.out_dim % channels != 0:
                raise ValueError(
                    f"无法从 out_dim={self.out_dim} 与通道数 {channels} 推断 patch_size")
            per_channel = self.out_dim // channels
            p = math.isqrt(per_channel)
            if p <= 0 or p * p != per_channel:
                raise ValueError(
                    f"无法从 out_dim={self.out_dim} 与通道数 {channels} 推断方形 patch_size")
            patch_size = p
        else:
            patch_size = int(patch_size)
        residual = self.sample_fiber(
            z_star, valid, steps=steps, r0=r0,
            enforce_floor=enforce_floor, return_info=False)
        patch_res = residual.to(dtype=base_image.dtype)
        unpatched = unpatchify_image(patch_res, h, patch_size)
        if unpatched.shape[1] != base_image.shape[1]:
            raise ValueError(
                f"fiber residual 通道 {unpatched.shape[1]} 与 base_image "
                f"通道 {base_image.shape[1]} 不一致")
        out = base_image + unpatched
        if not return_info:
            return out
        info = {
            "base_image_shape": tuple(base_image.shape),
            "fiber_residual_shape": tuple(unpatched.shape),
            "patch_size": int(patch_size),
            "base_dist_sq": z_star.new_zeros(()),
            "fiber_residual_energy": unpatched.pow(2).mean(),
        }
        return out, info

    def decode_text(
        self,
        base_logits,
        z_star,
        valid=None,
        *,
        readout_weight=None,
        readout_bias=None,
        steps=None,
        r0=None,
        enforce_floor=True,
        return_info=False,
    ):
        """文本 decoder 算法：既有语义 logits 基线 + fiber 细节 logits 残差。

        文本的 fiber 状态通常位于 decoder hidden 空间（out_dim=cfg.dim），需要
        ``readout_weight [V,out_dim]``（例如 detached LM head 权重）映射到词表
        残差 logits；若 fiber 直接位于词表空间（out_dim==V）可省略。
        """
        if base_logits.ndim != 3:
            raise ValueError("base_logits 必须为 [B,L,V]")
        residual = self.sample_fiber(
            z_star, valid, steps=steps, r0=r0,
            enforce_floor=enforce_floor, return_info=False)
        if readout_weight is not None:
            w = readout_weight.to(device=residual.device, dtype=residual.dtype)
            if w.ndim != 2 or int(w.shape[1]) != self.out_dim:
                raise ValueError(
                    f"readout_weight 必须为 [V,{self.out_dim}]，收到 {tuple(w.shape)}")
            b = (None if readout_bias is None
                 else readout_bias.to(device=residual.device, dtype=residual.dtype))
            residual_logits = F.linear(residual, w, b)
            if residual_logits.shape != base_logits.shape:
                raise ValueError(
                    f"text fiber residual logits 形状 {tuple(residual_logits.shape)} "
                    f"与 logits {tuple(base_logits.shape)} 不一致")
        else:
            if residual.shape != base_logits.shape:
                raise ValueError(
                    f"text fiber residual 形状 {tuple(residual.shape)} 与 logits "
                    f"{tuple(base_logits.shape)} 不一致；hidden fiber 需传 readout_weight")
            residual_logits = residual
        out = base_logits + residual_logits.to(dtype=base_logits.dtype)
        if not return_info:
            return out
        info = {
            "base_logits_shape": tuple(base_logits.shape),
            "base_dist_sq": z_star.new_zeros(()),
            "fiber_residual_energy": residual_logits.pow(2).mean(),
        }
        return out, info
