"""Image reconstruction output protocol and finite-pixel MSE reduction.

The online image encoder always receives images in their original ``[0, 1]``
coordinate system.  ``rgb_normalization="fixed"`` changes only the image
decoder's OUTPUT coordinate system and the reconstruction target; it is not
input normalization for SigLIP.

``pixel_mean`` preserves the historical ``F.mse_loss`` reduction exactly.
``patch_sum_mean`` sums the ``P=vision_patch**2*channels`` outputs at each
image-token position and averages over batch/token positions.  For complete
non-overlapping patches this is exactly ``P * pixel_mean`` at identical
prediction/target tensors, without an ``unfold`` copy.
"""
from __future__ import annotations

import math

import torch
import torch.nn.functional as F


RGB_MODES = ("none", "fixed")
REDUCTIONS = ("pixel_mean", "patch_sum_mean")


def _channel_tensor(values, channels: int, device, dtype):
    tensor = torch.as_tensor(values, dtype=torch.float32, device=device).reshape(-1)
    if tensor.numel() == 1:
        tensor = tensor.expand(channels)
    if tensor.numel() != channels:
        raise ValueError(f"expected {channels} RGB values, got {tensor.numel()}")
    return tensor.to(dtype=dtype).view(1, channels, 1, 1)


def rgb_mean(cfg, ref: torch.Tensor):
    if getattr(cfg, "rgb_normalization", "none") != "fixed":
        return None
    return _channel_tensor(cfg.rgb_mean, int(ref.shape[1]), ref.device, ref.dtype)


def rgb_scale(cfg, ref: torch.Tensor):
    if getattr(cfg, "rgb_normalization", "none") != "fixed":
        return None
    return _channel_tensor(cfg.rgb_scale, int(ref.shape[1]), ref.device, ref.dtype)


def normalize_image_target(cfg, img: torch.Tensor) -> torch.Tensor:
    """Return the decoder-target image in the configured output coordinates."""
    if getattr(cfg, "rgb_normalization", "none") == "none":
        return img
    mean = rgb_mean(cfg, img)
    scale = rgb_scale(cfg, img)
    return (img - mean) / scale


def denormalize_image(cfg, img: torch.Tensor, *, clamp: bool = False) -> torch.Tensor:
    """Convert decoder output back to the original RGB pixel coordinate system."""
    if getattr(cfg, "rgb_normalization", "none") == "none":
        return img
    mean = rgb_mean(cfg, img)
    scale = rgb_scale(cfg, img)
    out = img * scale + mean
    return out.clamp(0.0, 1.0) if clamp else out


def image_reconstruction_mse(cfg, pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    """MSE under the configured target protocol and reduction.

    ``pred`` must already be in the decoder output coordinate system.  The
    target is normalized here so all call sites use the same affine protocol.
    """
    target = normalize_image_target(cfg, target)
    reduction = getattr(cfg, "image_recon_reduction", "pixel_mean")
    if reduction == "pixel_mean":
        return F.mse_loss(pred, target)
    if reduction != "patch_sum_mean":
        raise ValueError(f"unsupported image_recon_reduction={reduction!r}")
    if pred.shape != target.shape or pred.ndim != 4:
        raise ValueError("patch_sum_mean expects matching [B,C,H,W] pred/target")
    batch, channels, height, width = pred.shape
    patch = int(cfg.vision_patch)
    if height % patch or width % patch:
        raise ValueError(
            f"image size {(height, width)} is not divisible by vision_patch={patch}")
    positions = batch * (height // patch) * (width // patch)
    # Sum all C*p*p outputs per position, then divide by B*L.  No unfolding is
    # needed because every scalar output belongs to exactly one patch position.
    return (pred - target).square().sum() / max(positions, 1)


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
    """只在 masked patch 区域计 MSE（masked-region 端点的共享口径）。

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


def patch_output_dim(cfg) -> int:
    return int(cfg.vision_patch) * int(cfg.vision_patch) * int(cfg.image_channels)


def validate_image_recon_config(cfg) -> None:
    reduction = getattr(cfg, "image_recon_reduction", "pixel_mean")
    if reduction not in REDUCTIONS:
        raise ValueError(f"image_recon_reduction only supports {REDUCTIONS}")
    mode = getattr(cfg, "rgb_normalization", "none")
    if mode not in RGB_MODES:
        raise ValueError(f"rgb_normalization only supports {RGB_MODES}")
    channels = int(getattr(cfg, "image_channels", 3))
    if mode == "fixed":
        mean = tuple(getattr(cfg, "rgb_mean", ()))
        scale = tuple(getattr(cfg, "rgb_scale", ()))
        if len(mean) not in (1, channels) or len(scale) not in (1, channels):
            raise ValueError(
                "fixed RGB normalization requires mean/scale of length 1 or image_channels")
        for name, values in (("rgb_mean", mean), ("rgb_scale", scale)):
            if any(not math.isfinite(float(x)) for x in values):
                raise ValueError(f"{name} must contain only finite values")
        if any(float(x) <= 0.0 for x in scale):
            raise ValueError("rgb_scale must be strictly positive")
        count = int(getattr(cfg, "rgb_stats_n_images", 0) or 0)
        if count <= 0:
            raise ValueError("fixed RGB normalization requires rgb_stats_n_images>0")
    else:
        # Historical configs may contain placeholder statistics but must not
        # silently apply them.  No validation of unused values is needed.
        return
