"""SPT 闭式 OU 平稳高斯纤维头（DEV §2.2.333，opt-in 默认关闭）。

在 SPT 无噪语义目标 z*（detached）与确定性基座输出 b(z*) 外，为连续图像细节
残差 r = y - b 学习闭式高斯纤维分布

    p_psi(r | z*) = N(m_psi(z*), diag(v_psi(z*))),   v = exp(clamp(logvar))

它对应 `docs/z-spt-submersion-noise-session.md` §4.3 OU 纤维过程的平稳分布，
`Sigma_inj = lambda (2 - eta lambda) Sigma(z*)` 时平稳协方差正好等于
`Sigma(z*) = diag(v)`；推理时直接闭式采样

    r = m_psi(z*) + sqrt(v_psi(z*)) * xi,   xi ~ N(0, I)

无 Euler 步数预算/离散误差，噪声只在 fiber/输出侧，不进入共同 Z。
训练目标为高斯负对数似然（省略常数 log(2pi)/2）：

    L_OU = 1/2 * E_valid[ mean_dim((r - m)^2 / v + log v) ].

默认 stop-grad 条件/目标，只训练本头参数；基座 encoder/decoder 不受影响。
见 `math/dev.md` §2.2.333 与 `lean-math/LeanMath/Reasoning/SptOuFiber.lean`。
"""

from __future__ import annotations

import math

import torch
import torch.nn as nn

from model.optin.spt_fiber_decoder import (
    patchify_image,
    unpatchify_image,
)


def _valid_mask_shape(valid, ref):
    if valid is None:
        return None
    mask = valid.to(device=ref.device, dtype=torch.bool)
    if tuple(mask.shape) != tuple(ref.shape[:2]):
        raise ValueError(
            f"valid 形状 {tuple(mask.shape)} 必须匹配 {tuple(ref.shape[:2])}")
    return mask


class SptOuFiberHead(nn.Module):
    """闭式 OU 平稳高斯图像细节 fiber 头。"""

    def __init__(
        self,
        cond_dim: int,
        fiber_dim: int,
        hidden_dim: int = 128,
        init_var: float = 1.0,
        logvar_min: float = -8.0,
        logvar_max: float = 4.0,
        stopgrad_cond: bool = True,
    ):
        super().__init__()
        if int(cond_dim) <= 0 or int(fiber_dim) <= 0:
            raise ValueError("cond_dim/fiber_dim 必须 >0")
        if int(hidden_dim) <= 0:
            raise ValueError("hidden_dim 必须 >0")
        if not math.isfinite(float(init_var)) or float(init_var) <= 0.0:
            raise ValueError("init_var 必须为有限正数")
        if not (math.isfinite(float(logvar_min))
                and math.isfinite(float(logvar_max))):
            raise ValueError("logvar_min/max 必须为有限数")
        if float(logvar_min) >= float(logvar_max):
            raise ValueError("logvar_min 必须 < logvar_max")
        self.cond_dim = int(cond_dim)
        self.fiber_dim = int(fiber_dim)
        self.hidden_dim = int(hidden_dim)
        self.init_var = float(init_var)
        self.stopgrad_cond = bool(stopgrad_cond)
        self.register_buffer(
            "logvar_min", torch.tensor(float(logvar_min), dtype=torch.float32))
        self.register_buffer(
            "logvar_max", torch.tensor(float(logvar_max), dtype=torch.float32))
        # 在 fork_rng 内构造/初始化，避免开启本头改变全局 RNG 流（基座对照隔离）。
        with torch.random.fork_rng(devices=[]):
            self.trunk = nn.Sequential(
                nn.LayerNorm(self.cond_dim),
                nn.Linear(self.cond_dim, self.hidden_dim),
                nn.SiLU(),
                nn.Linear(self.hidden_dim, self.hidden_dim),
                nn.SiLU(),
            )
            self.out = nn.Linear(self.hidden_dim, 2 * self.fiber_dim)
        # 零初始化均值头（初始残差均值=0，保持基座恒等）+ 常数 logvar 偏置。
        with torch.no_grad():
            nn.init.zeros_(self.out.weight)
            self.out.bias.zero_()
            self.out.bias[self.fiber_dim:].fill_(math.log(self.init_var))

    def forward(self, z_star):
        """返回 (mean, logvar)，均为 [..., fiber_dim]。"""
        if z_star.ndim < 2 or int(z_star.size(-1)) != self.cond_dim:
            raise ValueError(
                f"z_star 最后一维必须为 cond_dim={self.cond_dim}，得到 {tuple(z_star.shape)}")
        raw = self.out(self.trunk(z_star))
        mean = raw[..., : self.fiber_dim]
        logvar = raw[..., self.fiber_dim:]
        logvar = torch.clamp(logvar, min=self.logvar_min, max=self.logvar_max)
        return mean, logvar

    def loss(self, z_star, target_fiber, valid=None, return_info=False):
        """高斯 NLL（省略常数 log(2pi)/2）；target 与条件默认 stop-grad。"""
        if tuple(target_fiber.shape) != tuple(z_star.shape[:-1]) + (self.fiber_dim,):
            raise ValueError(
                f"target_fiber 形状 {tuple(target_fiber.shape)} 应为 "
                f"{tuple(z_star.shape[:-1]) + (self.fiber_dim,)}")
        cond = z_star.detach() if self.stopgrad_cond else z_star
        target = target_fiber.detach()
        mean, logvar = self.forward(cond)
        var = torch.exp(logvar)
        mask = _valid_mask_shape(valid, target)
        if mask is None:
            mean_v, logvar_v, var_v, tgt_v = mean, logvar, var, target
            n_valid = int(target[..., 0].numel())
            active = True
        else:
            n_valid_t = mask.sum()
            active = bool(n_valid_t.item() > 0)
            n_valid = int(n_valid_t.item())
            if active:
                mean_v = mean[mask]
                logvar_v = logvar[mask]
                var_v = var[mask]
                tgt_v = target[mask]
            else:
                mean_v = mean[mask]
                logvar_v = logvar[mask]
                var_v = var[mask]
                tgt_v = target[mask]
        if not active:
            zero = (mean.sum() + logvar.sum()) * 0.0
            info = {
                "loss": zero,
                "mean_energy": zero,
                "var_mean": zero,
                "logvar_std": zero,
                "target_energy": zero,
                "residual_mse": zero,
                "n_valid": 0.0,
            }
            return (zero, info) if return_info else zero
        diff = tgt_v - mean_v
        per_tok = 0.5 * (
            (diff.pow(2) / var_v).mean(dim=-1)
            + logvar_v.mean(dim=-1)
        )
        loss = per_tok.mean()
        if not return_info:
            return loss
        info = {
            "loss": loss.detach(),
            "mean_energy": mean_v.detach().pow(2).mean(),
            "var_mean": var_v.detach().mean(),
            "logvar_std": logvar_v.detach().std(unbiased=False),
            "target_energy": tgt_v.pow(2).mean(),
            "residual_mse": (tgt_v - mean_v.detach()).pow(2).mean(),
            "n_valid": float(n_valid),
        }
        return loss, info

    def sample(self, z_star, valid=None, generator=None):
        """闭式采样 r = m(z*) + sqrt(v(z*)) * xi；valid 外置零。"""
        mean, logvar = self.forward(z_star)
        eps = torch.randn(
            mean.shape, generator=generator,
            device=mean.device, dtype=mean.dtype)
        res = mean + torch.exp(0.5 * logvar) * eps
        mask = _valid_mask_shape(valid, res)
        if mask is not None:
            res = res * mask.unsqueeze(-1).to(dtype=res.dtype)
        return res

    def decode_image(
        self,
        base_image,
        z_star,
        valid=None,
        *,
        patch_size=None,
        generator=None,
    ):
        """在 base_image 上叠加闭式采样的 patch 细节残差。"""
        if base_image.ndim != 4:
            raise ValueError("base_image 必须为 [B,C,H,W]")
        h, w = int(base_image.shape[-2]), int(base_image.shape[-1])
        if h != w:
            raise ValueError("decode_image 暂只支持方形 base_image")
        channels = int(base_image.shape[1])
        if patch_size is None:
            if channels <= 0 or self.fiber_dim % channels != 0:
                raise ValueError(
                    f"无法从 fiber_dim={self.fiber_dim} 与通道数 {channels} 推断 patch_size")
            per_channel = self.fiber_dim // channels
            p = math.isqrt(per_channel)
            if p <= 0 or p * p != per_channel:
                raise ValueError(
                    f"fiber_dim={self.fiber_dim} 无法被 channels={channels} 分解为 p^2")
            patch_size = p
        p = int(patch_size)
        if p <= 0 or h % p != 0 or self.fiber_dim != channels * p * p:
            raise ValueError(
                f"patch_size={p}/channels={channels}/fiber_dim={self.fiber_dim} "
                f"与图像尺寸 {h}x{w} 不一致")
        residual = self.sample(z_star, valid=valid, generator=generator)
        return base_image + unpatchify_image(residual, image_size=h, patch_size=p)

    def residual_metrics(self, mean, logvar, target, valid=None):
        """只读诊断：均值/方差预测与目标残差能量（无梯度）。"""
        with torch.no_grad():
            var = torch.exp(logvar)
            mask = _valid_mask_shape(valid, target)
            if mask is not None:
                m, lv, v, t = mean[mask], logvar[mask], var[mask], target[mask]
            else:
                m, lv, v, t = mean, logvar, var, target
            if m.numel() == 0:
                z = torch.zeros((), device=mean.device)
                return {
                    "mean_energy": z, "var_mean": z, "logvar_std": z,
                    "target_energy": z, "residual_mse": z,
                }
            return {
                "mean_energy": m.pow(2).mean(),
                "var_mean": v.mean(),
                "logvar_std": lv.std(unbiased=False),
                "target_energy": t.pow(2).mean(),
                "residual_mse": (t - m).pow(2).mean(),
            }


__all__ = ["SptOuFiberHead", "patchify_image", "unpatchify_image"]
