"""Small, read-only filter and stain constants used throughout a rollout."""

from functools import lru_cache

import torch


@lru_cache(maxsize=32)
@torch.inference_mode(False)
def _constant(device, dtype, values):
    # An inference-mode first use must not create an inference tensor that
    # autograd cannot subsequently save for backward. Never cache sample data.
    return torch.tensor(values, device=device, dtype=dtype)


def fixed_like(image, values):
    """Like image.new_tensor(values) for immutable numbers. Do not modify in place."""
    return _constant(image.device, image.dtype, tuple(values))


@lru_cache(maxsize=16)
@torch.inference_mode(False)
def lowpass_filters(device, dtype, channels):
    """Reuse the identical depthwise weights at each U-Net resolution."""
    one_d = torch.tensor((0.25, 0.5, 0.25), device=device, dtype=dtype)
    horizontal = one_d.view(1, 1, 1, 3).expand(channels, 1, 1, 3).contiguous()
    vertical = one_d.view(1, 1, 3, 1).expand(channels, 1, 3, 1).contiguous()
    return horizontal, vertical
