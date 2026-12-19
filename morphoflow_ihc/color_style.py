"""Reference-conditioned color statistics for PPO endpoint rewards.

Inputs are paired RGB tensors in [-1, 1]. Statistics are measured in CIE Lab
(D65) after area downsampling. The reference defines both tissue masks and
normalization, so a policy cannot improve its score by changing the mask.
"""
from dataclasses import dataclass
import math

import torch
import torch.nn.functional as F


def _lab(image):
    """sRGB [-1, 1] to approximately unit-scaled CIE Lab, in FP32."""
    rgb = ((image.float() + 1) * 0.5).clamp(0, 1)
    linear = torch.where(rgb > 0.04045, ((rgb + 0.055) / 1.055).pow(2.4), rgb / 12.92)
    matrix = image.new_tensor(((0.4124564, 0.3575761, 0.1804375),
                               (0.2126729, 0.7151522, 0.0721750),
                               (0.0193339, 0.1191920, 0.9503041)), dtype=torch.float32)
    xyz = torch.einsum("ij,bjhw->bihw", matrix, linear)
    white = xyz.new_tensor((0.95047, 1.0, 1.08883)).view(1, 3, 1, 1)
    ratio = xyz / white
    delta = 6 / 29
    f = torch.where(ratio > delta**3, ratio.clamp_min(1e-12).pow(1/3),
                    ratio / (3 * delta**2) + 4 / 29)
    x, y, z = f.split(1, dim=1)
    return torch.cat(((116 * y - 16) / 100, 500 * (x - y) / 64,
                      200 * (y - z) / 64), dim=1)


def _small(image):
    # Fixed area reduction limits the endpoint cost at native crop sizes.
    height, width = image.shape[-2:]
    return F.adaptive_avg_pool2d(image.float(), (max(1, math.ceil(height / 4)),
                                                max(1, math.ceil(width / 4))))


@dataclass(frozen=True)
class ColorStyleTarget:
    shape: tuple
    masks: torch.Tensor
    scales: tuple
    moments: tuple


def _moments(lab, masks, size):
    # B x class x Lab x H x W; two classes share the reference mask.
    mass = F.adaptive_avg_pool2d(masks, size)
    values = lab[:, None] * masks[:, :, None]
    squares = lab[:, None].square() * masks[:, :, None]
    batch, classes, channels, height, width = values.shape
    def pool(x):
        return F.adaptive_avg_pool2d(x.reshape(batch, classes * channels, height, width),
                                     size).reshape(batch, classes, channels, *size)
    mean = pool(values) / mass[:, :, None].clamp_min(1e-8)
    variance = (pool(squares) / mass[:, :, None].clamp_min(1e-8) - mean.square()).clamp_min(0)
    std = (variance + 1e-5).sqrt()
    return mass, mean, std


@torch.no_grad()
def prepare_color_style(reference, tissue_od, region):
    if reference.ndim != 4 or reference.shape[1] != 3:
        raise ValueError("Color style requires BCHW RGB")
    with torch.autocast(reference.device.type, enabled=False):
        small = _small(reference)
        rgb = ((small + 1) * 0.5).clamp(0, 1)
        od = -torch.log((rgb * 255 + 1) / 256)
        tissue = (od.amax(1, keepdim=True) >= tissue_od).float()
        masks = torch.cat((tissue, 1 - tissue), dim=1)
        height, width = reference.shape[-2:]
        scales = tuple(dict.fromkeys((max(1, math.ceil(height / s)),
                                      max(1, math.ceil(width / s))) for s in (32, region, max(height, width))))
        lab = _lab(small)
        moments = tuple(_moments(lab, masks, size) for size in scales)
        return ColorStyleTarget(tuple(reference.shape), masks, scales, moments)


def color_style_error(generated, target):
    """Return a nonnegative distance and a spatial map whose sum equals it."""
    if tuple(generated.shape) != target.shape or generated.device != target.masks.device:
        raise ValueError("Color style target must match generated shape and device")
    with torch.autocast(generated.device.type, enabled=False):
        lab = _lab(_small(generated))
        fine_size = target.scales[0]
        result = lab.new_zeros((lab.shape[0], 1, *fine_size))
        for size, (mass, ref_mean, ref_std) in zip(target.scales, target.moments):
            _, mean, std = _moments(lab, target.masks, size)
            # Smooth absolute differences for mean and contrast in each Lab channel.
            def robust(x):
                return (x.square() + 1e-4).sqrt() - 0.01
            error = (robust(mean - ref_mean) + robust(std - ref_std)).mean(2)
            total = mass.flatten(2).sum(2).clamp_min(1e-8)
            present = (mass.flatten(2).sum(2) > 0).float()
            weight = mass / total[:, :, None, None]
            weight = weight / present.sum(1).clamp_min(1)[:, None, None, None]
            grid = (error * weight).sum(1, keepdim=True)
            # Resize each scale while preserving the per-image sum for PPO credit.
            resized = F.interpolate(grid, size=fine_size, mode="nearest")
            old_sum = grid.flatten(1).sum(1)[:, None, None, None]
            new_sum = resized.flatten(1).sum(1)[:, None, None, None]
            result += resized * (old_sum / new_sum.clamp_min(1e-12)) / len(target.scales)
        return result.flatten(1).sum(1), result
