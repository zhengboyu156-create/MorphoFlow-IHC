"""Local DAB depth and quality surrogates for full-path PPO."""
from dataclasses import dataclass

import torch
import torch.nn.functional as F

from .spatial_dab import _STRIDE, _contour_features


@dataclass(frozen=True)
class LocalDepth:
    window: int
    means: torch.Tensor
    weights: torch.Tensor


def _pool(level, window):
    # Half-window stride with partial windows at the image edge.
    return F.avg_pool2d(level.float(), window, window // 2, window // 2,
                        count_include_pad=False)


@torch.no_grad()
def prepare_depth(level, window):
    """Balance reference strata within each crop. Level is DAB / marker scale."""
    if level.ndim != 4 or level.shape[1] != 1 or window < 2 * _STRIDE or window % (2 * _STRIDE):
        raise ValueError("Depth requires a single channel and an even window at comparison scale")
    window //= _STRIDE
    means = _pool(level, window)
    area = F.avg_pool2d(torch.ones_like(level[:1]), window, window // 2, window // 2)
    positive = means >= 1
    positive_area = area * positive
    center = ((positive_area * means).sum((-2, -1), keepdim=True)
              / positive_area.sum((-2, -1), keepdim=True).clamp_min(1e-12))
    strata = torch.cat((~positive, positive & (means <= center), positive & (means > center)), 1)
    masses = area * strata
    normalized = masses / masses.sum((-2, -1), keepdim=True).clamp_min(1e-12)
    weights = normalized.sum(1, keepdim=True)
    return LocalDepth(window, means, weights / weights.sum((-2, -1), keepdim=True))


def depth_distance(level, target):
    """Area-weighted window MSE, averaged equally over populated strata."""
    estimate = _pool(level, target.window)
    if estimate.shape != target.means.shape:
        raise ValueError("Local DAB window geometry mismatch")
    return ((estimate - target.means).square() * target.weights).flatten(1).sum(1)


def endpoint_errors(dab, spatial, depth, *, return_pooled=False):
    """Share the aligned contour target, excluding its intensity and mass terms."""
    with torch.autocast(dab.device.type, enabled=False):
        pooled = F.avg_pool2d(dab.float(), _STRIDE)
        level = pooled / spatial.scale.clamp_min(1e-6)
        if level.shape != spatial.dab.shape or spatial.contour is None:
            raise ValueError("Local depth needs a matching contour target")
        energy = (_contour_features(level) - spatial.contour).square().sum(1, keepdim=True)
        structure = spatial.weights * (energy / ((1 + energy).sqrt() + 1))
        errors = depth_distance(level, depth), structure.flatten(1).sum(1)
        return (*errors, pooled) if return_pooled else errors


@dataclass(frozen=True)
class DepthRollout:
    observations: torch.Tensor   # all steps, for the KL bound
    means: torch.Tensor
    steps: tuple[int, ...]       # all steps or one uniformly sampled step
    actions: torch.Tensor        # selected actions only
    depth_advantage: torch.Tensor
    quality_advantage: torch.Tensor
    reward: torch.Tensor


def joint_surrogates(mean, old_mean, action, depth_advantage, quality_advantage, cfg):
    """Two separate clipped objectives. Sum log ratios over the entire step."""
    # Algebraic Gaussian log ratio avoids subtracting nearly equal log densities.
    delta = mean.float() - old_mean.detach().float()
    residual = action.detach().float() - old_mean.detach().float()
    log_ratio = ((residual - delta / 2) * delta).flatten(1).sum(1) / cfg.action_std**2
    ratio = log_ratio.exp()
    clipped = ratio.clamp(1 - cfg.ppo_clip, 1 + cfg.ppo_clip)

    def loss(advantage):
        advantage = advantage.detach().flatten()
        if advantage.shape != ratio.shape:
            raise ValueError("Expected one advantage per step and image")
        return -torch.minimum(ratio * advantage, clipped * advantage).mean()

    return loss(depth_advantage), loss(quality_advantage)
