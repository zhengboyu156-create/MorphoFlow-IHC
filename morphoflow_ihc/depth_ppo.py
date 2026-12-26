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
    steps: tuple[int, ...]       # all, a single uniform draw, or an earlier step plus last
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


# Four-step schedule. The last ablation has no suffix to replay. Mix a
# uniform earlier draw with the cheapest earlier step to keep the old
# expected suffix cost: w*2+(1-w)*1 = (3+2+1+0)/4, hence w=1/2.
EARLY_PROBABILITIES = (1 / 6, 1 / 6, 2 / 3)


def pair_credit(advantages, steps):
    """Correct for step inclusion before a mean over the two selected steps.

    Positive scaling commutes with PPO's sign-dependent minimum. The expected
    clipped surrogate, before any optimizer or acceptance decision, therefore
    matches the equally weighted all-step objective.
    """
    if (len(steps) != 2 or steps[1] != 3 or steps[0] not in range(3)
            or advantages.ndim != 2 or advantages.shape[0] != 2):
        raise ValueError("Expected one earlier step and the final step")
    p = EARLY_PROBABILITIES[steps[0]]
    return advantages * advantages.new_tensor([[1 / (2 * p)], [1 / 2]])


@torch.no_grad()
def redirect_policy_proposal(parameters, before, depth_grad, quality_grad):
    """Keep feasible Adam directions, otherwise try common first-order descent.

    The optimizer supplies the length. Exact surrogate and KL checks still
    decide acceptance, including for nearly antiparallel or flat gradients.
    """
    def flat(values):
        return torch.cat([v.flatten() for v in values]).double()

    delta = flat(p - old for p, old in zip(parameters, before, strict=True))
    depth, quality = flat(depth_grad), flat(quality_grad)
    if not torch.isfinite(torch.stack((delta.norm(), depth.norm(), quality.norm()))).all():
        raise FloatingPointError("Nonfinite paired PPO proposal or gradient")
    if ((delta @ depth < 0) & (delta @ quality <= 0)).item():
        return False
    tiny = torch.finfo(delta.dtype).tiny
    common = -(depth / depth.norm().clamp_min(tiny) + quality / quality.norm().clamp_min(tiny))
    if not ((common @ depth < 0) & (common @ quality <= 0)).item():
        return False
    candidate = common * (delta.norm() / common.norm().clamp_min(tiny))
    pos = 0
    for param, old in zip(parameters, before, strict=True):
        end = pos + param.numel()
        param.copy_(old + candidate[pos:end].view_as(param).to(param.dtype))
        pos = end
    return True


@torch.no_grad()
def project_conflicting_gradient(parameters, quality_grad, *, margin=0.0):
    """Remove only the component of depth_grad (in .grad) conflicting with quality_grad.

    Applied BEFORE optimizer.step() so Adam moments stay synchronized with
    actual parameter updates and non-conflicting depth gradients remain untouched.
    An optional small positive margin nudges the projected direction slightly
    into the quality-preserving half-space without reversing depth descent.
    """
    params = tuple(parameters)
    grads = tuple(p.grad for p in params)
    if any(g is None for g in grads):
        return False
    depth = torch.cat([g.detach().flatten() for g in grads]).double()
    quality = torch.cat([q.detach().flatten() for q in quality_grad]).double()
    if not torch.isfinite(torch.stack((depth.norm(), quality.norm()))).all():
        raise FloatingPointError("Nonfinite paired PPO depth or quality gradient")
    dot = torch.dot(depth, quality)
    q_norm_sq = torch.dot(quality, quality)
    tiny = torch.finfo(depth.dtype).tiny
    if not (dot < 0 and q_norm_sq > tiny):
        return False
    coeff = 1.0 + max(0.0, float(margin))
    projected = depth - coeff * (dot / q_norm_sq) * quality
    if coeff > 1.0 and not (torch.dot(projected, depth) > 0):
        projected = depth - (dot / q_norm_sq) * quality
    pos = 0
    for param in params:
        end = pos + param.numel()
        param.grad.copy_(projected[pos:end].view_as(param).to(param.dtype))
        pos = end
    return True

