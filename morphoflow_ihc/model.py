"""Label-free RGB flow and IHC distribution critic."""

from contextlib import contextmanager
import math

import torch
from torch import nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint
from torchcfm import ConditionalFlowMatcher
from torchcfm.models.unet.unet import UNetModel

from .config import CONTOUR_METRICS, Config
from .fixed import fixed_like
from .morphology import LocalMorphologyFPN, hematoxylin_map, morphology_channels
from .patchnce import PatchSampleF, paired_patchnce
from .spatial_dab import prepare_spatial_dab_target, spatial_dab_error
from .quality import (
    BoundedInferenceAttention,
    antialias_unet,
    decode_stain_state,
    encode_stain_state,
    hematoxylin_edges,
    project_stain_palette,
    reflect_pad_3x3,
    stain_basis,
)

_CHECKPOINT_PIXELS = 512 ** 2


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
    # Keep the original four windows and their valid-area weights. The
    # phase lattice must fit the image and both the window size and shift.
    period = math.gcd(stride, window, max(1, window // 2), *prediction.shape[-2:])
    if period == 1:
        return regional_velocity_mse(prediction, target, window)
    # Space-to-depth puts each (row % period, col % period) in its own
    # channel. Pooling still averages over a whole region, without letting
    # alternating phases cancel before the squared error.
    return regional_velocity_mse(
        F.pixel_unshuffle(prediction, period),
        F.pixel_unshuffle(target, period),
        window // period,
    )


def phase_regional_centered_detail_mse(residual, weights, window, stride, *, weighted_center=False):
    """Measure within-window detail after removing each phase-window mean.

    The regional term already penalizes the signed mean error in each window.
    Centering before the pixel term prevents that mean error from being counted
    a second time. Space-to-depth keeps detail on the same U-Net phase lattice
    used by :func:`phase_regional_velocity_mse`.
    """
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
        # Normalize each stain channel independently so DAB weighting cannot
        # change the contribution of the other two channels.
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
        # The pixel MSE equals the regional MSE plus the within-region
        # variance when both use the same valid-pixel weights. Keep the full
        # weight on regional means and a smaller weight on pixel alignment.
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
    # Equalize the total influence of positive and background pixels, then cap
    # rare-positive amplification. The detail loss normalizes by its local
    # weight sum, so a second global renormalization is unnecessary.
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
    """Use RGB OD for regional color and stain coefficients for weighted detail.

    The flow state is in stain coordinates. Multiplying by the basis maps it
    to RGB OD, whose second channel is green, not DAB. Keep DAB weighting in
    stain coordinates and center detail with the same weights used to score it.
    """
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
    """Weight stain detail using only the conditioning state and time.

    For fixed (t, x_t, H&E), the quadratic metric is independent of the
    sampled target velocity. Its population minimizer is the conditional mean
    velocity when the metric is positive definite. The interpolation starts
    with uniform weights while the state contains little target information.
    """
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
    """Misregistration-tolerant contiguous regional OD-CFM with low-weight state detail.

    Unlike phase-unshuffled 1:1 mean+variance (which collapses to pixel MSE by
    bias-variance identity and splits adjacent pixels across phase channels),
    this compares contiguous overlapping regional RGB-OD velocity means at full
    weight and adds a small (0.125) state-conditioned centered detail term.
    Because the weights depend only on (t, x_t), the conditional-mean velocity
    E[u | t, x_t, H&E] remains the exact population minimizer.
    """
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
                                  reference_tissue, dab_scale, *, huber_delta=1.0):
    """Match each image's tissue DAB intensity distribution with quantile Huber.

    Each tissue mask is fixed from its own input section. Sorting makes the
    loss sensitive to within-image weak/strong staining mixtures even when
    their tissue means match. It remains spatially permutation-invariant, so
    local DAB supervision is still required for membrane location and shape.
    """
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
            pred = torch.asinh(predicted_dab[index, 0].float().clamp_min(0)[pred_mask] / scale[index])
            ref = torch.asinh(reference_dab[index, 0].float().clamp_min(0)[ref_mask] / scale[index])
            pred = torch.sort(pred).values
            ref = torch.sort(ref).values
            # Full-support 1D Wasserstein matching: interpolate the sorted
            # reference distribution onto every sorted predicted tissue pixel so
            # 100% of tissue pixels receive dense, low-variance gradients and
            # sparse nuclear positivity (e.g. Ki67/ER/PR) is never skipped.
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
            losses.append(F.smooth_l1_loss(delta, torch.zeros_like(delta), beta=huber_delta))
        return torch.stack(losses).mean() if losses else predicted_dab.sum() * 0


def white_grouped_velocity_mse(prediction, target_velocity, endpoint, time, basis, tissue_od, window, stride):
    """Split each phase-window and OD channel by pre-render white clipping."""
    from .trajectory import regional_average

    with torch.autocast(prediction.device.type, enabled=False):
        basis = basis.float()
        error = torch.einsum("ij,bjhw->bihw", basis, prediction.float() - target_velocity.float())
        with torch.no_grad():
            reference_od = torch.einsum("ij,bjhw->bihw", basis, endpoint.float())
            # The zero-variance linear bridge gives d_pred = d_ref + (1-t) * error.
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
        # Pools are normalized by the full window area, including any padding.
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


class StainFlow(nn.Module):
    def __init__(self, cfg: Config):
        super().__init__()
        self.cfg = cfg
        self._retain_remaining = 0
        self.net = UNetModel(
            image_size=cfg.crop,
            in_channels=6,
            out_channels=3,
            model_channels=cfg.channels,
            channel_mult=cfg.channel_mult,
            num_res_blocks=cfg.residual_blocks,
            attention_resolutions=(),
            num_classes=len(cfg.markers),
            # TorchCFM's custom backward does not restore autocast. Recompute
            # via PyTorch's non-reentrant checkpoint instead.
            use_checkpoint=False,
        )
        middle_attention = self.net.middle_block[1]
        middle_attention.attention = BoundedInferenceAttention(middle_attention.num_heads)
        reflect_pad_3x3(self.net)
        if cfg.antialias_resampling:
            antialias_unet(self.net, cfg.antialias_filter)
        self.patch_encoder = LocalMorphologyFPN(cfg.morphology_width, cfg.morphology_channels)
        reflect_pad_3x3(self.patch_encoder)
        self.patch_sampler = PatchSampleF(cfg.morphology_channels, cfg.patch_projection_dim)
        self.critic = IHCCritic(len(cfg.markers))
        self.matcher = ConditionalFlowMatcher(sigma=cfg.flow_bridge_sigma)
        if cfg.flow_space == "stain":
            basis = stain_basis(cfg)
            self.register_buffer("stain_basis", basis, persistent=False)
            self.register_buffer("inverse_stain_basis", torch.linalg.inv(basis), persistent=False)

    def flow_target(self, rgb):
        if self.cfg.flow_space == "stain":
            return self.project_stain_state(encode_stain_state(rgb, self.inverse_stain_basis))
        return rgb

    def project_stain_state(self, state):
        if self.cfg.stain_palette_constraint:
            return project_stain_palette(state, self.stain_basis)
        return state

    def initial_state(self, he, noise):
        """Map base noise to a sample from the flow's source distribution."""
        strength = self.cfg.stain_source_noise
        if strength is None:
            return self.project_stain_state(noise)
        with torch.autocast(he.device.type, enabled=False):
            rgb = ((he.float() + 1) / 2).clamp(0, 1)
            he_density = -torch.log((rgb * 255 + 1) / 256)
            h = hematoxylin_map(he, self.cfg, "HE")
            # A weak neutral optical-density component retains structures
            # that have little hematoxylin but are still visible in H&E.
            density = h * self.stain_basis[:, 0].float().view(1, 3, 1, 1)
            density = density + 0.10 * he_density.mean(dim=1, keepdim=True)
            headroom = (math.log(256) - 0.01) * math.exp(-strength)
            peak = density.amax(dim=1, keepdim=True).clamp_min(1e-6)
            density = density * (headroom / peak).clamp(max=1)
            density = density * torch.exp(strength * noise.float().tanh())
            state = torch.einsum("ij,bjhw->bihw", self.inverse_stain_basis.float(), density)
            return self.project_stain_state(state)

    def render_state(self, state):
        if self.cfg.flow_space == "stain":
            return decode_stain_state(self.project_stain_state(state), self.stain_basis,
                                      inward_gradient=self.cfg.stain_inward_gradient)
        return state.clamp(-1, 1)

    def critic_reference(self, rgb):
        if self.cfg.stain_palette_constraint:
            return self.render_state(encode_stain_state(rgb, self.inverse_stain_basis))
        return rgb

    def state_gamut_clip_fraction(self, state):
        with torch.autocast(state.device.type, enabled=False):
            if self.cfg.flow_space == "stain":
                state = self.project_stain_state(state)
                density = torch.einsum("ij,bjhw->bihw", self.stain_basis.float(), state.float())
                return ((density < 0) | (density > math.log(256))).float().mean()
            return ((state < -1) | (state > 1)).float().mean()

    @contextmanager
    def retain_flow_activations(self, count):
        """Spend a per-update activation budget. No tensors survive the graph."""
        previous = self._retain_remaining
        self._retain_remaining = count
        try:
            yield
        finally:
            self._retain_remaining = previous

    def velocity(self, t, z, image, marker):
        def predict(time, state, he, labels):
            return self.net(time, torch.cat((state, he), 1), y=labels).float()

        if torch.is_grad_enabled() and (
            torch.is_autocast_enabled(z.device.type) or z.shape[-2] * z.shape[-1] >= _CHECKPOINT_PIXELS
        ):
            # Native crops normally replay this U-Net during each backward.
            # Retaining a call lets both gradient passes use its original graph.
            if self._retain_remaining == 0:
                return checkpoint(predict, t, z, image, marker, use_reentrant=False)
            self._retain_remaining -= 1
        return predict(t, z, image, marker)

    def morphology(self, image, domain):
        return self.patch_encoder(morphology_channels(image, self.cfg, domain))

    def morphology_loss(self, he, generated, reference=None):
        with torch.no_grad():
            source, _ = self.morphology(he, "HE")
        output, _ = self.morphology(generated, "IHC")
        edges = None
        if self.cfg.edge_aware_patchnce:
            edges = hematoxylin_edges(he, generated, reference, self.cfg, source.shape[-2:])
        return paired_patchnce(source, output, self.patch_sampler,
                               patches=self.cfg.nce_patches,
                               temperature=self.cfg.nce_temperature,
                               edges=edges, negative_weighting=self.cfg.nce_negative_weighting)

    def bridge_loss(self, image, he, marker, *, defer_diagnostics=False):
        """Compute just the supervised velocity branch, independent of the rollout."""
        def diagnostic(value):
            value = value.detach()
            return value if defer_diagnostics else value.item()

        target = self.flow_target(image)
        flow_diagnostics = {}
        t, z, target_velocity = self.matcher.sample_location_and_conditional_flow(
            self.initial_state(he, torch.randn_like(target)), target
        )
        prediction = self.velocity(t, z, he, marker)
        # Pair crops can be locally misregistered. Supervise conditional
        # velocity at regional scale over four grid phases. This preserves
        # coarse spatial expression but does not imply cell-level matching.
        if self.cfg.flow_objective == "pixel":
            flow_loss = pixel_velocity_mse(prediction, target_velocity)
        elif self.cfg.flow_objective == "phase_regional":
            stride = 2 ** (len(self.cfg.channel_mult) - 1)
            flow_loss = phase_regional_velocity_mse(prediction, target_velocity, self.cfg.flow_region, stride)
        elif self.cfg.flow_objective == "phase_regional_od_detail":
            stride = 2 ** (len(self.cfg.channel_mult) - 1)
            flow_loss = phase_regional_od_detail_mse(
                prediction, target_velocity, self.stain_basis, self.cfg.flow_region, stride,
            )
        elif self.cfg.flow_objective == "phase_regional_od_unit_sum":
            stride = 2 ** (len(self.cfg.channel_mult) - 1)
            flow_loss = phase_regional_od_unit_sum_mse(
                prediction, target_velocity, self.stain_basis, self.cfg.flow_region, stride,
            )
        elif self.cfg.flow_objective == "phase_regional_od_state_detail":
            stride = 2 ** (len(self.cfg.channel_mult) - 1)
            scales = fixed_like(target, self.cfg.markers.values())[marker]
            flow_loss, expression_weights = phase_regional_od_state_detail_mse(
                prediction, target_velocity, z, t, self.stain_basis,
                self.cfg.flow_region, stride, scales, return_weights=True,
            )
            flow_diagnostics = {
                "flow_expression_weight_max": diagnostic(expression_weights.amax(dim=(-2, -1)).mean()),
                "flow_expression_weight_above_one_fraction": diagnostic(
                    (expression_weights > 1).float().mean()
                ),
            }
        elif self.cfg.flow_objective == "regional_od_state_detail":
            scales = fixed_like(target, self.cfg.markers.values())[marker]
            flow_loss, expression_weights = regional_od_state_detail_mse(
                prediction, target_velocity, z, t, self.stain_basis,
                self.cfg.flow_region, scales, return_weights=True,
            )
            flow_diagnostics = {
                "flow_expression_weight_max": diagnostic(expression_weights.amax(dim=(-2, -1)).mean()),
                "flow_expression_weight_above_one_fraction": diagnostic(
                    (expression_weights > 1).float().mean()
                ),
            }
        elif self.cfg.flow_objective in {
                "phase_regional_od_expression", "phase_regional_od_centered_expression",
                "phase_regional_od_stain_detail"}:
            stride = 2 ** (len(self.cfg.channel_mult) - 1)
            scales = fixed_like(target, self.cfg.markers.values())[marker]
            objective = {
                "phase_regional_od_expression": phase_regional_od_expression_mse,
                "phase_regional_od_centered_expression": phase_regional_od_centered_expression_mse,
                "phase_regional_od_stain_detail": phase_regional_od_stain_detail_mse,
            }[self.cfg.flow_objective]
            flow_loss, expression_weights = objective(
                prediction, target_velocity, target, self.stain_basis,
                self.cfg.flow_region, stride, scales, return_weights=True,
            )
            flow_diagnostics = {
                "flow_expression_weight_max": diagnostic(expression_weights.amax(dim=(-2, -1)).mean()),
                "flow_expression_weight_above_one_fraction": diagnostic(
                    (expression_weights > 1).float().mean()
                ),
            }
        elif self.cfg.flow_objective == "phase_regional_white":
            stride = 2 ** (len(self.cfg.channel_mult) - 1)
            flow_loss = white_grouped_velocity_mse(prediction, target_velocity, target, t, self.stain_basis,
                                                   self.cfg.tissue_od, self.cfg.flow_region, stride)
        else:
            flow_loss = regional_velocity_mse(prediction, target_velocity, self.cfg.flow_region)
        return flow_loss, target, flow_diagnostics

    def losses(self, image, he, marker, policy=None, *, return_diagnostics=False,
               paired_targets=None, bridge=None, defer_diagnostics=False, separate_global_gradient=False):
        if bridge is None:
            bridge = self.bridge_loss(image, he, marker, defer_diagnostics=defer_diagnostics)
        flow_loss, target, flow_diagnostics = bridge
        # Use the same source-to-endpoint solver path for auxiliary generator
        # losses that is used at inference. A CFM bridge state z contains part
        # of the paired IHC target; using it as the auxiliary fake would make
        # PatchNCE/PatchGAN see a different distribution from deployment.
        from .trajectory import rgb_to_dab, sample_rgb, reference_tissue_mask
        cached_structure = None if paired_targets is None else paired_targets.he_morphology
        noise = torch.randn_like(he)
        if policy is not None and cached_structure is not None:
            generated = sample_rgb(self, he, marker, noise, policy, structure=cached_structure)
        else:
            generated = sample_rgb(self, he, marker, noise, policy)
        diagnostics = flow_diagnostics
        def diagnostic(value):
            value = value.detach() if isinstance(value, torch.Tensor) else value
            return value if defer_diagnostics or not isinstance(value, torch.Tensor) else value.item()

        estimated_dab = None
        reference_dab = None
        if self.cfg.flow_dab_spatial_weight or self.cfg.flow_dab_global_weight:
            if paired_targets is not None:
                reference_dab = paired_targets.reference_dab
            if reference_dab is None:
                with torch.no_grad():
                    reference_dab = rgb_to_dab(image, self.cfg)
            estimated_dab = rgb_to_dab(
                generated, self.cfg, inward_gradient=self.cfg.stain_inward_gradient,
            )
        if self.cfg.flow_dab_spatial_weight:
            local_target = None if paired_targets is None else paired_targets.spatial_target
            if local_target is None:
                local_target = prepare_spatial_dab_target(he, image, reference_dab, self.cfg, marker)
            local_error = spatial_dab_error(estimated_dab, local_target).mean()
            # Training can transfer these detached scalars together after the
            # update instead of synchronizing CUDA for every .item().
            if self.cfg.spatial_dab_metric in CONTOUR_METRICS:
                # Keep the stochastic bridge visible separately from endpoint DAB.
                diagnostics = diagnostics | {"flow_bridge_loss": diagnostic(flow_loss)}
            flow_loss = flow_loss + self.cfg.flow_dab_spatial_weight * local_error
            diagnostics = diagnostics | {
                "flow_local_dab_loss": diagnostic(local_error),
                "dab_alignment_confidence_mean": diagnostic(local_target.confidence.mean()),
                "dab_alignment_confident_fraction": diagnostic((local_target.confidence >= 0.5).float().mean()),
                "dab_alignment_similarity_mean": (
                    diagnostic(local_target.tile_similarity.mean())
                    if local_target.tile_similarity.numel() else 1.0
                ),
                "dab_alignment_margin_mean": (
                    diagnostic(local_target.tile_margin.mean())
                    if local_target.tile_margin.numel() else 1.0
                ),
                "dab_alignment_boundary_mass_mean": (
                    diagnostic(local_target.tile_boundary_mass.mean())
                    if local_target.tile_boundary_mass.numel() else 0.0
                ),
            }
        if self.cfg.flow_dab_global_weight:
            he_tissue = (None if paired_targets is None else paired_targets.he_tissue_mask)
            reference_tissue = (None if paired_targets is None else paired_targets.reference_tissue)
            if he_tissue is None:
                he_tissue = reference_tissue_mask(he, self.cfg)
            if reference_tissue is None:
                reference_tissue = reference_tissue_mask(image, self.cfg)
            dab_scale = fixed_like(image, self.cfg.markers.values())[marker]
            global_mass_loss = endpoint_tissue_dab_mass_loss(
                estimated_dab, reference_dab, he_tissue, reference_tissue, dab_scale,
            )
            if separate_global_gradient:
                diagnostics = diagnostics | {"_flow_without_global": flow_loss,
                                             "_weighted_global": self.cfg.flow_dab_global_weight * global_mass_loss}
            flow_loss = flow_loss + self.cfg.flow_dab_global_weight * global_mass_loss
            diagnostics = diagnostics | {
                "flow_global_dab_mass_loss": diagnostic(global_mass_loss),
                "dab_he_tissue_fraction": diagnostic(he_tissue.float().mean()),
                "dab_ihc_tissue_fraction": diagnostic(reference_tissue.float().mean()),
                "dab_tissue_fraction_abs_diff": diagnostic(
                    (he_tissue.float().mean() - reference_tissue.float().mean()).abs()),
                "dab_global_valid_fraction": diagnostic(
                    (he_tissue.flatten(1).any(1) & reference_tissue.flatten(1).any(1)).float().mean()),
            }
        if self.cfg.flow_dab_mass_weight:
            # Preserve the historical unmasked stain-state endpoint objective
            # for existing configurations and checkpoints.
            generated_state = self.flow_target(generated)
            dab_scale = fixed_like(image, self.cfg.markers.values())[marker]
            legacy_mass_loss = endpoint_dab_mass_mse(generated_state, target, dab_scale)
            flow_loss = flow_loss + self.cfg.flow_dab_mass_weight * legacy_mass_loss
            diagnostics = diagnostics | {"flow_legacy_dab_mass_loss": diagnostic(legacy_mass_loss)}
        nce_loss = (self.morphology_loss(he, generated, reference=image) if self.cfg.nce_weight
                    else flow_loss.new_zeros(()))
        if return_diagnostics:
            return flow_loss, nce_loss, generated, diagnostics
        return flow_loss, nce_loss, generated


class IHCCritic(nn.Module):
    """Marker-conditioned IHC-only PatchGAN for stain realism."""

    def __init__(self, markers: int, base_channels: int = 32, layers: int = 3):
        super().__init__()
        self.markers = markers
        input_channels = 3 + markers  # IHC RGB plus marker indicator map
        sequence = [nn.Conv2d(input_channels, base_channels, 4, stride=2, padding=1),
                    nn.LeakyReLU(0.2, inplace=True)]
        nf_mult = 1
        for layer in range(1, layers):
            nf_mult_previous = nf_mult
            nf_mult = min(2 ** layer, 8)
            sequence.extend((nn.Conv2d(base_channels * nf_mult_previous, base_channels * nf_mult,
                                       4, stride=2, padding=1, bias=False),
                             # GroupNorm has no train/eval running-statistics split.
                             # The discriminator is used in train mode for its update
                             # and eval mode for the generator loss; BatchNorm made
                             # those two fake-image logits disagree at batch size 1.
                             nn.GroupNorm(_group_count(base_channels * nf_mult), base_channels * nf_mult),
                             nn.LeakyReLU(0.2, inplace=True)))
        nf_mult_previous = nf_mult
        nf_mult = min(2 ** layers, 8)
        sequence.extend((nn.Conv2d(base_channels * nf_mult_previous, base_channels * nf_mult,
                                   4, stride=1, padding=1, bias=False),
                          nn.GroupNorm(_group_count(base_channels * nf_mult), base_channels * nf_mult),
                         nn.LeakyReLU(0.2, inplace=True),
                         nn.Conv2d(base_channels * nf_mult, 1, 4, stride=1, padding=1)))
        self.model = nn.Sequential(*sequence)

    def forward(self, image, marker):
        marker_map = F.one_hot(marker, num_classes=self.markers).to(image.dtype)
        marker_map = marker_map[:, :, None, None].expand(-1, -1, *image.shape[-2:])
        return self.model(torch.cat((image.float(), marker_map.float()), dim=1))


def _group_count(channels: int, maximum: int = 32) -> int:
    groups = min(channels, maximum)
    while channels % groups:
        groups -= 1
    return groups


class VelocityPolicy(nn.Module):
    """Diagonal Gaussian actions conditioned on regional or dense flow fields."""

    def __init__(self, cfg: Config):
        super().__init__()
        self.region = cfg.region
        self.policy_field_mode = cfg.policy_field_mode
        self.net = nn.Sequential(
            # 9 flow/condition channels + 3 morphology weights + 1 flow-time map.
            nn.Conv2d(13, 24, 3, padding=1), nn.SiLU(),
            nn.Conv2d(24, 24, 3, padding=1), nn.SiLU(),
            nn.Conv2d(24, 3, 1),
        )
        reflect_pad_3x3(self.net)
        nn.init.zeros_(self.net[-1].weight)
        nn.init.zeros_(self.net[-1].bias)

    def observation(self, h, z, velocity, compartments, time=0.0):
        if h.shape != z.shape or h.shape != velocity.shape or h.ndim != 4:
            raise ValueError("Policy image, state and velocity must have matching BCHW shapes")
        if compartments.ndim != 4 or compartments.shape[:2] != (h.shape[0], 3):
            raise ValueError("Policy morphology weights must have three channels and match the batch")
        source = torch.cat((h, z, velocity), 1)
        if self.policy_field_mode == "dense_smoothed":
            # A dense, translation-equivariant observation removes the fixed
            # region lattice. The action field is smoothed when applied to the
            # flow, so PPO noise does not become pixel-grain texture.
            spatial_size = source.shape[-2:]
            compartments = F.interpolate(
                compartments.float(), size=spatial_size,
                mode="bilinear", align_corners=False,
            )
            coarse = source
        else:
            if min(h.shape[-2:]) < self.region:
                raise ValueError("Regional policy inference needs an image at least as wide and tall as its region")
            if self.policy_field_mode == "overlapping":
                # Overlapping windows soften boundaries while keeping a
                # compact action lattice for intermediate legacy experiments.
                window = min(2 * self.region, min(source.shape[-2:]))
                stride = max(1, window // 2)
                padding = window // 4
                if padding:
                    source = F.pad(source, (padding, padding, padding, padding), mode="reflect")
                coarse = F.avg_pool2d(source, kernel_size=window, stride=stride)
            else:
                # Preserve the observation semantics of checkpoints created
                # before `policy_field_mode` was serialized in the config.
                coarse = F.avg_pool2d(source, self.region)
            compartments = F.adaptive_avg_pool2d(compartments, coarse.shape[-2:])
        time = torch.as_tensor(time, device=coarse.device, dtype=torch.float32).reshape(-1)
        if time.numel() == 1:
            time = time.expand(coarse.shape[0])
        if time.numel() != coarse.shape[0]:
            raise ValueError("Policy flow time must be scalar or have one value per image")
        time_map = time[:, None, None, None].expand(-1, 1, *coarse.shape[-2:])
        return torch.cat((coarse, compartments, time_map), 1).float()

    def forward(self, state):
        # Rollout, likelihood recomputation and deployment share FP32 policy means.
        with torch.autocast(state.device.type, enabled=False):
            return self.net(state.float()).clamp(-5, 5)
