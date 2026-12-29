"""Flow-matching bridge losses and endpoint tissue-DAB distribution objectives."""

import math

import torch
from torch import nn
import torch.nn.functional as F

from .targets import regional_average


def regional_velocity_mse(prediction, target, window):
    """Four-phase regional CFM loss with valid-area weighting at image edges."""
    if prediction.shape != target.shape or prediction.ndim != 4:
        raise ValueError("CFM velocity tensors must have identical BCHW shapes")
    batch, channels, height, width = prediction.shape
    half = max(1, window // 2)
    losses = []
    for top, left in ((0, 0), (0, half), (half, 0), (half, half)):
        bottom = (-(height + top)) % window
        right = (-(width + left)) % window
        pad = (left, right, top, bottom)
        valid = F.pad(prediction.new_ones((1, 1, height, width), dtype=torch.float32), pad)
        counts = F.avg_pool2d(valid, window, stride=window) * (window * window)
        pred_sum = F.avg_pool2d(F.pad(prediction.float(), pad), window, stride=window) * (window * window)
        target_sum = F.avg_pool2d(F.pad(target.float(), pad), window, stride=window) * (window * window)
        pred_mean = pred_sum / counts.clamp_min(1)
        target_mean = target_sum / counts.clamp_min(1)
        squared = (pred_mean - target_mean).square()
        losses.append((squared * counts).sum() / (counts.sum() * batch * channels).clamp_min(1))
    return torch.stack(losses).mean()


def phase_regional_velocity_mse(prediction, target, window, stride):
    """Compare regional velocities separately for each phase of the U-Net grid."""
    if prediction.shape != target.shape or prediction.ndim != 4:
        raise ValueError("CFM velocity tensors must have identical BCHW shapes")
    period = math.gcd(stride, window, max(1, window // 2), *prediction.shape[-2:])
    if period == 1:
        return regional_velocity_mse(prediction, target, window)
    return regional_velocity_mse(
        F.pixel_unshuffle(prediction, period),
        F.pixel_unshuffle(target, period),
        window // period,
    )


def phase_regional_centered_detail_mse(residual, weights, window, stride, *, weighted_center=False):
    """Measure within-window detail after removing each phase-window mean."""
    if (residual.ndim != 4 or weights.shape != residual.shape
            or not residual.is_floating_point() or not weights.is_floating_point()):
        raise ValueError("Centered detail expects matching floating BCHW tensors")
    original_channels = residual.shape[1]
    period = math.gcd(stride, window, max(1, window // 2), *residual.shape[-2:])
    if period > 1:
        residual = F.pixel_unshuffle(residual, period)
        weights = F.pixel_unshuffle(weights, period)
        window //= period
    batch, _, height, width = residual.shape
    half = max(1, window // 2)
    losses = []
    for top, left in ((0, 0), (0, half), (half, 0), (half, half)):
        bottom = (-(height + top)) % window
        right = (-(width + left)) % window
        pad = (left, right, top, bottom)
        valid = F.pad(residual.new_ones((batch, 1, height, width)), pad)
        padded = F.pad(residual.float(), pad)
        padded_weights = F.pad(weights.float(), pad)
        counts = F.avg_pool2d(valid, window, stride=window) * (window * window)
        if weighted_center:
            weight_sum = F.avg_pool2d(padded_weights * valid, window, stride=window) * (window * window)
            means = (F.avg_pool2d(padded * padded_weights, window, stride=window) * (window * window)
                     / weight_sum.clamp_min(1e-8))
        else:
            means = (F.avg_pool2d(padded, window, stride=window) * (window * window)
                     / counts.clamp_min(1))
        means = means.repeat_interleave(window, -2).repeat_interleave(window, -1)
        detail = padded - means
        effective_weights = padded_weights * valid
        weighted_error = (detail.square() * effective_weights).reshape(
            batch, original_channels, period * period, *detail.shape[-2:])
        effective_weights = effective_weights.reshape(
            batch, original_channels, period * period, *detail.shape[-2:])
        numerator = weighted_error.sum(dim=(2, 3, 4))
        denominator = effective_weights.sum(dim=(2, 3, 4)).clamp_min(1)
        losses.append((numerator / denominator).mean())
    return torch.stack(losses).mean()


def phase_regional_od_detail_mse(prediction, target, basis, window, stride):
    """Measure regional OD velocity and within-region detail."""
    if prediction.shape != target.shape or prediction.ndim != 4:
        raise ValueError("CFM velocity tensors must have identical BCHW shapes")
    with torch.autocast(prediction.device.type, enabled=False):
        residual = torch.einsum("ij,bjhw->bihw", basis.float(), prediction.float() - target.float())
        regional = phase_regional_velocity_mse(residual, torch.zeros_like(residual), window, stride)
        return torch.lerp(regional, residual.square().mean(), 0.125)


def phase_regional_od_unit_sum_mse(prediction, target, basis, window, stride):
    """One stain-flow objective with unit coefficients for region and pixel OD."""
    if prediction.shape != target.shape or prediction.ndim != 4:
        raise ValueError("CFM velocity tensors must have identical BCHW shapes")
    with torch.autocast(prediction.device.type, enabled=False):
        residual = torch.einsum("ij,bjhw->bihw", basis.float(), prediction.float() - target.float())
        regional = phase_regional_velocity_mse(residual, torch.zeros_like(residual), window, stride)
        pixel = residual.square().mean()
        return regional + pixel


def expression_balance_weights(endpoint, expression_scale):
    """Historical bounded per-image emphasis map from paired target DAB OD."""
    if endpoint.ndim != 4 or endpoint.shape[1] != 3:
        raise ValueError("Expression weights expect a three-channel BCHW stain endpoint")
    scale = torch.as_tensor(expression_scale, device=endpoint.device,
                            dtype=torch.float32).reshape(-1, 1, 1, 1)
    if scale.shape[0] != endpoint.shape[0] or not torch.isfinite(scale).all() or (scale <= 0).any():
        raise ValueError("Expression scales must be finite, positive and match the batch")
    dab_level = endpoint[:, 1:2].detach().float().clamp_min(0) / scale
    weights = (1 + dab_level).sqrt().clamp(max=4.0)
    return weights / weights.mean(dim=(-2, -1), keepdim=True).clamp_min(1e-6)


def balanced_dab_weights(endpoint, expression_scale):
    """Soft positive/background balance for the centered DAB detail term."""
    if endpoint.ndim != 4 or endpoint.shape[1] != 3:
        raise ValueError("DAB weights expect a three-channel BCHW stain endpoint")
    scale = torch.as_tensor(expression_scale, device=endpoint.device,
                            dtype=torch.float32).reshape(-1, 1, 1, 1)
    if scale.shape[0] != endpoint.shape[0] or not (torch.isfinite(scale) & (scale > 0)).all():
        raise ValueError("Expression scales must be finite, positive and match the batch")
    dab_level = endpoint[:, 1:2].detach().float().clamp_min(0)
    positive = torch.sigmoid((dab_level - scale) / (0.25 * scale))
    positive_weight = positive / positive.mean(dim=(-2, -1), keepdim=True).clamp_min(1e-6)
    background = 1 - positive
    background_weight = background / background.mean(dim=(-2, -1), keepdim=True).clamp_min(1e-6)
    return (0.5 * (positive_weight + background_weight)).clamp(max=4.0)


def phase_regional_od_expression_mse(prediction, target_velocity, endpoint, basis,
                                     window, stride, expression_scale, *, return_weights=False):
    """Historical regional plus expression-weighted pixel OD-CFM objective."""
    if (prediction.shape != target_velocity.shape or prediction.ndim != 4
            or endpoint.shape != prediction.shape or prediction.shape[1] != 3):
        raise ValueError("Expression-balanced OD-CFM expects matching three-channel BCHW tensors")
    weights = expression_balance_weights(endpoint, expression_scale)
    with torch.autocast(prediction.device.type, enabled=False):
        basis = basis.float()
        residual = torch.einsum(
            "ij,bjhw->bihw", basis,
            prediction.float() - target_velocity.float(),
        )
        regional = phase_regional_velocity_mse(
            residual, torch.zeros_like(residual), window, stride,
        )
        pixel = (residual.square() * weights).mean()
        loss = regional + pixel
        return (loss, weights) if return_weights else loss


def phase_regional_od_centered_expression_mse(prediction, target_velocity, endpoint, basis,
                                               window, stride, expression_scale, *, return_weights=False):
    """OD-CFM with separate regional means and DAB-balanced centered detail."""
    if (prediction.shape != target_velocity.shape or prediction.ndim != 4
            or endpoint.shape != prediction.shape or prediction.shape[1] != 3):
        raise ValueError("Centered OD-CFM expects matching three-channel BCHW tensors")
    weights = balanced_dab_weights(endpoint, expression_scale)
    with torch.autocast(prediction.device.type, enabled=False):
        residual = torch.einsum("ij,bjhw->bihw", basis.float(),
                                prediction.float() - target_velocity.float())
        regional = phase_regional_velocity_mse(residual, torch.zeros_like(residual), window, stride)
        detail_weights = torch.ones_like(residual)
        detail_weights[:, 1:2] = weights
        detail = phase_regional_centered_detail_mse(residual, detail_weights, window, stride)
        loss = regional + detail
        return (loss, weights) if return_weights else loss


def phase_regional_od_stain_detail_mse(prediction, target_velocity, endpoint, basis,
                                       window, stride, expression_scale, *, return_weights=False):
    """Use RGB OD for regional color and stain coefficients for weighted detail."""
    if (prediction.shape != target_velocity.shape or prediction.ndim != 4
            or endpoint.shape != prediction.shape or prediction.shape[1] != 3):
        raise ValueError("Stain-detail OD-CFM expects matching three-channel BCHW tensors")
    weights = balanced_dab_weights(endpoint, expression_scale)
    loss = _phase_regional_od_stain_detail(prediction, target_velocity, basis, window, stride, weights)
    return (loss, weights) if return_weights else loss


def _phase_regional_od_stain_detail(prediction, target_velocity, basis, window, stride, weights):
    with torch.autocast(prediction.device.type, enabled=False):
        stain_error = prediction.float() - target_velocity.float()
        rgb_od_error = torch.einsum("ij,bjhw->bihw", basis.float(), stain_error)
        regional = phase_regional_velocity_mse(rgb_od_error, torch.zeros_like(rgb_od_error), window, stride)
        detail_weights = torch.ones_like(stain_error)
        detail_weights[:, 1:2] = weights
        detail = phase_regional_centered_detail_mse(stain_error, detail_weights, window, stride,
                                                    weighted_center=True)
        return regional + detail


def phase_regional_od_state_detail_mse(prediction, target_velocity, state, time, basis,
                                       window, stride, expression_scale, *, return_weights=False):
    """Weight stain detail using only the conditioning state and time."""
    if (prediction.shape != target_velocity.shape or prediction.shape != state.shape
            or prediction.ndim != 4 or prediction.shape[1] != 3):
        raise ValueError("State-detail OD-CFM expects matching three-channel BCHW tensors")
    time = torch.as_tensor(time, device=state.device, dtype=torch.float32).detach().reshape(-1, 1, 1, 1)
    if time.shape[0] != state.shape[0] or not (torch.isfinite(time) & (time >= 0) & (time <= 1)).all():
        raise ValueError("Flow time must be finite, in [0, 1], and match the batch")
    state_weights = balanced_dab_weights(state.detach(), expression_scale)
    weights = (1 - time) + time * state_weights
    loss = _phase_regional_od_stain_detail(prediction, target_velocity, basis, window, stride, weights)
    return (loss, weights) if return_weights else loss


def regional_od_state_detail_mse(prediction, target_velocity, state, time, basis,
                                 window, expression_scale, *, detail_weight=0.125, return_weights=False):
    """Misregistration-tolerant contiguous regional OD-CFM with low-weight state detail."""
    if (prediction.shape != target_velocity.shape or prediction.shape != state.shape
            or prediction.ndim != 4 or prediction.shape[1] != 3):
        raise ValueError("Regional state-detail OD-CFM expects matching three-channel BCHW tensors")
    time = torch.as_tensor(time, device=state.device, dtype=torch.float32).detach().reshape(-1, 1, 1, 1)
    if time.shape[0] != state.shape[0] or not (torch.isfinite(time) & (time >= 0) & (time <= 1)).all():
        raise ValueError("Flow time must be finite, in [0, 1], and match the batch")
    state_weights = balanced_dab_weights(state.detach(), expression_scale)
    weights = (1 - time) + time * state_weights
    with torch.autocast(prediction.device.type, enabled=False):
        stain_error = prediction.float() - target_velocity.float()
        rgb_od_error = torch.einsum("ij,bjhw->bihw", basis.float(), stain_error)
        regional = regional_velocity_mse(rgb_od_error, torch.zeros_like(rgb_od_error), window)
        detail_weights = torch.ones_like(stain_error)
        detail_weights[:, 1:2] = weights
        detail = phase_regional_centered_detail_mse(
            stain_error, detail_weights, window, stride=1, weighted_center=True,
        )
        loss = regional + detail_weight * detail
    return (loss, weights) if return_weights else loss


def endpoint_dab_mass_mse(prediction, target, dab_scale):
    """Compare rendered-path endpoint DAB abundance on a smooth relative scale."""
    if prediction.shape != target.shape or prediction.ndim != 4 or prediction.shape[1] != 3:
        raise ValueError("DAB endpoint states must be matching three-channel BCHW tensors")
    scale = torch.as_tensor(dab_scale, device=prediction.device, dtype=torch.float32).reshape(-1, 1)
    if scale.shape[0] != prediction.shape[0] or not torch.isfinite(scale).all() or (scale <= 0).any():
        raise ValueError("DAB endpoint scales must be finite, positive and match the batch")
    with torch.autocast(prediction.device.type, enabled=False):
        predicted_mean = prediction[:, 1:2].float().clamp_min(0).mean(dim=(-2, -1))
        target_mean = target[:, 1:2].float().clamp_min(0).mean(dim=(-2, -1))
        predicted_log = torch.log1p(predicted_mean / scale)
        target_log = torch.log1p(target_mean / scale)
        return (predicted_log - target_log).square().mean()


def endpoint_tissue_dab_mass_loss(predicted_dab, reference_dab, predicted_tissue,
                                  reference_tissue, dab_scale, *, huber_delta=1.0,
                                  loss_mode="asinh"):
    """Match each image's tissue DAB intensity distribution with full-support 1D Wasserstein.

    ``loss_mode="sqrt_tail"`` uses a less compressive square-root transform
    and smooth upper-quantile weighting (up to 3x on the top expression tail)
    so strongly positive 3+ images are not systematically pulled down to the
    cohort mean.
    """
    if loss_mode not in {"asinh", "sqrt_tail"}:
        raise ValueError(f"Unknown global DAB loss mode: {loss_mode}")
    if (predicted_dab.shape != reference_dab.shape or predicted_dab.ndim != 4
            or predicted_dab.shape[1] != 1):
        raise ValueError("Endpoint DAB maps must have matching B1HW geometry")
    expected_mask_shape = (predicted_dab.shape[0], 1, *predicted_dab.shape[-2:])
    if predicted_tissue.shape != expected_mask_shape or reference_tissue.shape != expected_mask_shape:
        raise ValueError("Endpoint DAB tissue masks must match the DAB maps")
    scale = torch.as_tensor(dab_scale, device=predicted_dab.device, dtype=torch.float32).reshape(-1)
    if (scale.numel() != predicted_dab.shape[0] or not torch.isfinite(scale).all()
            or (scale <= 0).any() or not math.isfinite(huber_delta) or huber_delta <= 0):
        raise ValueError("Endpoint DAB scales and Huber delta must be finite and positive")
    with torch.autocast(predicted_dab.device.type, enabled=False):
        losses = []
        for index in range(predicted_dab.shape[0]):
            pred_mask = predicted_tissue[index, 0].bool()
            ref_mask = reference_tissue[index, 0].bool()
            if not pred_mask.any() or not ref_mask.any():
                continue
            pred_norm = predicted_dab[index, 0].float().clamp_min(0)[pred_mask] / scale[index]
            ref_norm = reference_dab[index, 0].float().clamp_min(0)[ref_mask] / scale[index]
            if loss_mode == "sqrt_tail":
                eps = 0.05
                pred = torch.sqrt(pred_norm + eps) - math.sqrt(eps)
                ref = torch.sqrt(ref_norm + eps) - math.sqrt(eps)
            else:
                pred = torch.asinh(pred_norm)
                ref = torch.asinh(ref_norm)
            pred = torch.sort(pred).values
            ref = torch.sort(ref).values
            if ref.numel() == pred.numel():
                ref_matched = ref
            elif pred.numel() == 1:
                ref_matched = ref.mean().reshape(1)
            elif ref.numel() == 1:
                ref_matched = ref.expand_as(pred)
            else:
                ref_matched = F.interpolate(
                    ref[None, None], size=pred.numel(), mode="linear", align_corners=True,
                )[0, 0]
            delta = pred - ref_matched
            if loss_mode == "sqrt_tail":
                ranks = torch.linspace(0.0, 1.0, pred.numel(), device=pred.device, dtype=pred.dtype)
                weights = 1.0 + 2.0 * ranks.square()
                elem = F.smooth_l1_loss(delta, torch.zeros_like(delta), beta=huber_delta, reduction="none")
                losses.append((elem * weights).sum() / weights.sum().clamp_min(1e-6))
            else:
                losses.append(F.smooth_l1_loss(delta, torch.zeros_like(delta), beta=huber_delta))
        return torch.stack(losses).mean() if losses else predicted_dab.sum() * 0


class EMAPearsonRpLoss(nn.Module):
    """Per-marker differentiable cohort Pearson correlation and spread matching.

    Maintains a small non-persistent ring buffer of detached recent
    (pred_mean_dab, ref_mean_dab) pairs per marker so even batch_size=1 training
    receives smooth gradients maximizing global expression correlation (Rp) and
    preventing dynamic-range collapse on strong-positive cases.
    """

    def __init__(self, num_markers: int, queue_size: int = 64, min_samples: int = 8,
                 std_weight: float = 0.25):
        super().__init__()
        self.num_markers = num_markers
        self.queue_size = queue_size
        self.min_samples = min_samples
        self.std_weight = std_weight
        self.register_buffer("pred_queue", torch.zeros(num_markers, queue_size), persistent=False)
        self.register_buffer("ref_queue", torch.zeros(num_markers, queue_size), persistent=False)
        self.register_buffer("counts", torch.zeros(num_markers, dtype=torch.long), persistent=False)
        self.register_buffer("ptrs", torch.zeros(num_markers, dtype=torch.long), persistent=False)

    def forward(self, pred_dab: torch.Tensor, ref_dab: torch.Tensor,
                marker: torch.Tensor) -> torch.Tensor:
        with torch.autocast(pred_dab.device.type, enabled=False):
            pred_mean = pred_dab.float().clamp_min(0).mean(dim=(1, 2, 3))
            ref_mean = ref_dab.detach().float().clamp_min(0).mean(dim=(1, 2, 3))
            losses = []
            for idx in range(pred_mean.shape[0]):
                m = int(marker[idx].item())
                n = int(self.counts[m].item())
                if n >= self.min_samples:
                    hist_p = self.pred_queue[m, :n].detach()
                    hist_r = self.ref_queue[m, :n].detach()
                    vec_p = torch.cat((hist_p, pred_mean[idx:idx + 1]))
                    vec_r = torch.cat((hist_r, ref_mean[idx:idx + 1]))
                    cp = vec_p - vec_p.mean()
                    cr = vec_r - vec_r.mean()
                    std_p = (cp.square().mean() + 1e-8).sqrt()
                    std_r = (cr.square().mean() + 1e-8).sqrt()
                    if float(std_r.detach()) > 1e-4:
                        corr = (cp * cr).mean() / (std_p * std_r)
                        loss = (1.0 - corr.clamp(-1.0, 1.0))
                        if self.std_weight > 0:
                            loss = loss + self.std_weight * torch.log(
                                (std_p / std_r).clamp(min=0.05, max=20.0)
                            ).square()
                        losses.append(loss)
                ptr = int(self.ptrs[m].item())
                with torch.no_grad():
                    self.pred_queue[m, ptr] = pred_mean[idx].detach()
                    self.ref_queue[m, ptr] = ref_mean[idx].detach()
                    self.ptrs[m] = (ptr + 1) % self.queue_size
                    self.counts[m] = min(n + 1, self.queue_size)
            return torch.stack(losses).mean() if losses else pred_dab.sum() * 0.0


def white_grouped_velocity_mse(prediction, target_velocity, endpoint, time, basis, tissue_od, window, stride):
    """Split each phase-window and OD channel by pre-render white clipping."""
    with torch.autocast(prediction.device.type, enabled=False):
        basis = basis.float()
        error = torch.einsum("ij,bjhw->bihw", basis, prediction.float() - target_velocity.float())
        with torch.no_grad():
            reference_od = torch.einsum("ij,bjhw->bihw", basis, endpoint.float())
            predicted_od = reference_od + (1 - time.float().reshape(-1, 1, 1, 1)) * error
            white = ((reference_od >= tissue_od) & (predicted_od <= 0)).float()

        period = math.gcd(stride, window, max(1, window // 2), *error.shape[-2:])
        if period > 1:
            error = F.pixel_unshuffle(error, period)
            white = F.pixel_unshuffle(white, period)
        window //= period
        batch, channels, _, _ = error.shape
        valid = torch.ones_like(error[:1, :1])
        moments = torch.cat((valid.expand(batch, -1, -1, -1), error, white, error * white), dim=1)
        min_pixel = 1 / (window * window)
        losses = []
        for pooled in regional_average(moments, window):
            area, total, white_area, white_sum = pooled.split((1, channels, channels, channels), dim=1)
            rest_area = area - white_area
            rest_sum = total - white_sum
            white_error = white_sum.square() / white_area.clamp_min(min_pixel)
            rest_error = rest_sum.square() / rest_area.clamp_min(min_pixel)
            losses.append((white_error + rest_error).sum() / (area.sum() * channels))
        return torch.stack(losses).mean()


def pixel_velocity_mse(prediction, target):
    if prediction.shape != target.shape or prediction.ndim != 4:
        raise ValueError("CFM velocity tensors must have identical BCHW shapes")
    return (prediction.float() - target.float()).square().mean()


def single_step_endpoint(state, time, velocity):
    """Legacy bridge endpoint helper; not used for generated-image losses."""
    time = time.reshape(-1, *([1] * (state.ndim - 1)))
    return (state + (1 - time) * velocity).clamp(-1, 1)
