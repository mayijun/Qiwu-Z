"""DEV §2.2.317 图像 masked-region 补全（I2I）工具：masked-region MSE。

只被 opt-in 分支在 `image_comp_weight > 0` 时懒加载；默认路径不导入。
"""
from __future__ import annotations

import torch

from model.image_recon import normalize_image_target


def patch_mask_to_pixel_mask(patch_mask: torch.Tensor, patch: int,
                             height: int, width: int) -> torch.Tensor:
    """`[B, N]` bool patch mask → `[B, 1, H, W]` bool pixel mask（无 unfold 拷贝）。"""
    if patch_mask.ndim != 2:
        raise ValueError("patch_mask 必须是 [B, N]")
    batch, n = patch_mask.shape
    if height % patch or width % patch:
        raise ValueError(f"image {(height, width)} 不能被 vision_patch={patch} 整除")
    hp, wp = height // patch, width // patch
    if n != hp * wp:
        raise ValueError(f"patch_mask N={n} 与 {(hp, wp)} 不匹配")
    return (patch_mask.to(dtype=torch.bool).view(batch, hp, wp)
            .repeat_interleave(patch, dim=1)
            .repeat_interleave(patch, dim=2)
            .unsqueeze(1))


def masked_image_reconstruction_mse(cfg, pred: torch.Tensor, target: torch.Tensor,
                                    patch_mask: torch.Tensor) -> torch.Tensor:
    """只在 masked patch 区域计 MSE；未 mask 像素不贡献损失（§2.2.316 L-F1/L-F2）。

    与 `image_reconstruction_mse` 的 reduction 口径一致：
    - ``pixel_mean``：所有 masked 像素（× 通道）平均；
    - ``patch_sum_mean``：每个 masked patch 先对 C×p×p 求和，再对 masked patch 平均。
    """
    target = normalize_image_target(cfg, target)
    if pred.shape != target.shape or pred.ndim != 4:
        raise ValueError("masked_image_reconstruction_mse 需要匹配的 [B,C,H,W]")
    batch, channels, height, width = pred.shape
    patch = int(cfg.vision_patch)
    pm = patch_mask_to_pixel_mask(patch_mask, patch, height, width).to(
        device=pred.device, dtype=pred.dtype)
    err = (pred - target).square() * pm
    reduction = getattr(cfg, "image_recon_reduction", "pixel_mean")
    if reduction == "pixel_mean":
        denom = pm.sum() * float(channels)
        return err.sum() / denom.clamp_min(1.0)
    if reduction == "patch_sum_mean":
        denom = patch_mask.to(device=pred.device, dtype=pred.dtype).sum()
        return err.sum() / denom.clamp_min(1.0)
    raise ValueError(f"unsupported image_recon_reduction={reduction!r}")
