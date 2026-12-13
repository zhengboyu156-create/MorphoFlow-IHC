"""Confidence-weighted local DAB targets for paired serial-section images."""

from dataclasses import dataclass

import torch
import torch.nn.functional as F

from .morphology import hematoxylin_map


_STRIDE = 2
_ALIGNMENT_TEMPERATURE = 0.05


@dataclass(frozen=True)
class SpatialDABTarget:
    dab: torch.Tensor
    unregistered_dab: torch.Tensor
    weights: torch.Tensor
    confidence: torch.Tensor
    scale: torch.Tensor
    comparison_confidence: torch.Tensor
    comparison_dab: torch.Tensor
    comparison_dx: torch.Tensor
    comparison_dy: torch.Tensor
    margin: int
    shift_xy: torch.Tensor
    tile_shifts: torch.Tensor
    tile_similarity: torch.Tensor
    tile_margin: torch.Tensor
    tile_boundary_mass: torch.Tensor
    tile_confidence: torch.Tensor
    tile_origins: torch.Tensor


def _tile_starts(length, tile, stride):
    if length <= tile:
        return [0]
    starts = list(range(0, length - tile + 1, stride))
    if starts[-1] != length - tile:
        starts.append(length - tile)
    return starts


def _raised_cosine(height, width, device):
    y = torch.hann_window(height, periodic=False, device=device).clamp_min(1e-3)
    x = torch.hann_window(width, periodic=False, device=device).clamp_min(1e-3)
    return y[:, None] * x[None, :]


def _balanced_pixel_weights(dab, valid, scale):
    positive = ((dab - scale) / 0.05).sigmoid() * valid
    negative = (1 - ((dab - scale) / 0.05).sigmoid()) * valid
    weights = (positive / positive.sum(dim=(-2, -1), keepdim=True).clamp_min(1e-8)
               + negative / negative.sum(dim=(-2, -1), keepdim=True).clamp_min(1e-8))
    return weights / weights.sum(dim=(-2, -1), keepdim=True).clamp_min(1e-8)


def _binomial_blur(image, passes=1):
    """Small reflected blur used to tolerate serial-section shifts without erasing structure."""
    kernel_1d = image.new_tensor((0.25, 0.5, 0.25))
    kernel = torch.outer(kernel_1d, kernel_1d)[None, None]
    for _ in range(passes):
        image = F.conv2d(F.pad(image, (1, 1, 1, 1), mode="reflect"), kernel)
    return image


def _sobel(image):
    horizontal = image.new_tensor(((-1, 0, 1), (-2, 0, 2), (-1, 0, 1)))[None, None] / 8
    vertical = horizontal.transpose(-1, -2)
    padded = F.pad(image, (1, 1, 1, 1), mode="reflect")
    return F.conv2d(padded, horizontal), F.conv2d(padded, vertical)


def _alignment_confidence(correlations):
    """Return peak similarity, peak margin, and a continuous match confidence.

    A high best correlation is insufficient when several offsets fit equally
    well. The margin term reduces confidence for repeated or ambiguous
    structure, while the similarity term rejects weak matches. Neither term
    makes a hard sample or action decision.
    """
    if correlations.shape[-1] < 2:
        raise ValueError("Alignment confidence needs at least two candidate offsets")
    top_two = correlations.topk(2, dim=-1).values
    similarity = top_two[..., 0]
    margin = (top_two[..., 0] - top_two[..., 1]).clamp_min(0)
    uniqueness = -torch.expm1(-margin / _ALIGNMENT_TEMPERATURE)
    confidence = similarity.clamp(0, 1) * uniqueness
    return similarity, margin, confidence.clamp(0, 1)


def _coarse_offsets(margin):
    """Cover the configured displacement with a 4-pixel coarse grid."""
    values = list(range(-margin, margin + 1, 2))
    if values[-1] != margin:
        values.append(margin)
    return sorted(
        ((dy, dx) for dy in values for dx in values),
        key=lambda shift: shift[0] ** 2 + shift[1] ** 2,
    )


def _patch_correlations(source_patches, target_flat, base_indices, width, offsets):
    """Vectorized centered cosine correlations for static or per-tile shifts."""
    batch, tiles, _ = source_patches.shape
    if offsets.ndim == 2:
        offsets = offsets.view(1, 1, -1, 2).expand(batch, tiles, -1, -1)
    elif offsets.ndim != 4 or offsets.shape[:2] != (batch, tiles) or offsets.shape[-1] != 2:
        raise ValueError("Alignment offsets must have shape (O,2) or (B,N,O,2)")
    linear = offsets[..., 0] * width + offsets[..., 1]
    indices = base_indices[None, :, None, :] + linear[..., None]
    candidates = offsets.shape[2]
    source = target_flat[:, None, None, :].expand(-1, tiles, candidates, -1)
    patches = torch.gather(source, 3, indices)
    patches = F.normalize(patches - patches.mean(dim=-1, keepdim=True), dim=-1, eps=1e-6)
    return (patches * source_patches[:, :, None, :]).sum(dim=-1)


@torch.no_grad()
def prepare_spatial_dab_target(he, reference, reference_dab, cfg, marker):
    """Align paired H/DAB structure by coarse-to-fine local shifts.

    The matcher sees only paired H&E/IHC hematoxylin structure. It searches on
    a 4 px coarse grid, refines around the best offset at 2 px spacing, and
    computes confidence over both scales. Low or ambiguous correlation
    continuously softens local supervision; it never rejects a crop.
    """
    with torch.autocast(he.device.type, enabled=False):
        dab = F.avg_pool2d(reference_dab.float(), _STRIDE)
        unregistered_dab = dab.clone()
        batch, _, height, width = dab.shape
        margin = cfg.dab_alignment_max_shift // _STRIDE
        if he.shape != reference.shape:
            raise ValueError("Spatial DAB needs paired images with a nonempty common crop")

        confidence = dab.new_ones((batch, 1, height, width))
        shift_xy = dab.new_zeros((batch, 2))
        tile_shifts = dab.new_zeros((batch, 0, 2))
        tile_similarity = dab.new_ones((batch, 0))
        tile_margin = dab.new_ones((batch, 0))
        tile_boundary_mass = dab.new_zeros((batch, 0))
        tile_confidence = dab.new_ones((batch, 0))
        tile_origins = torch.zeros((0, 2), device=he.device, dtype=torch.long)

        if margin:
            def structure(rgb, domain):
                h = F.avg_pool2d(hematoxylin_map(rgb, cfg, domain), _STRIDE)
                contextual = F.avg_pool2d(F.pad(h, (2, 2, 2, 2), mode="reflect"), 5, stride=1)
                return h - contextual

            source = structure(he, "HE")
            target = structure(reference, "IHC")
            tile = min(max(8, cfg.dab_alignment_tile_size // _STRIDE), height, width)
            if tile - 2 * margin < 8:
                raise ValueError("DAB alignment tile is too small for the configured shift range")
            stride = max(1, tile // 2)
            offsets = _coarse_offsets(margin)
            origins = [
                (y0, x0)
                for y0 in _tile_starts(height, tile, stride)
                for x0 in _tile_starts(width, tile, stride)
            ]
            origins = torch.as_tensor(origins, device=he.device, dtype=torch.long)
            inner = tile - 2 * margin
            coordinates = torch.arange(inner, device=he.device)
            rows = origins[:, 0, None, None] + margin + coordinates[None, :, None]
            cols = origins[:, 1, None, None] + margin + coordinates[None, None, :]
            rows = rows.expand(-1, inner, inner)
            cols = cols.expand(-1, inner, inner)
            base_indices = (rows * width + cols).reshape(len(origins), -1)
            source_flat = source[:, 0].reshape(batch, -1)
            target_flat = target[:, 0].reshape(batch, -1)
            source_patches = source_flat[:, base_indices]
            source_patches = source_patches - source_patches.mean(dim=-1, keepdim=True)
            source_patches = F.normalize(source_patches, dim=-1, eps=1e-6)

            coarse_offsets = torch.as_tensor(offsets, device=he.device, dtype=torch.long)
            coarse_correlations = _patch_correlations(
                source_patches, target_flat, base_indices, width, coarse_offsets,
            )
            coarse_best = coarse_offsets[coarse_correlations.argmax(dim=-1)]
            refinement = torch.as_tensor(
                [(dy, dx) for dy in (-1, 0, 1) for dx in (-1, 0, 1)
                 if (dy, dx) != (0, 0)],
                device=he.device, dtype=torch.long,
            )
            fine_offsets = coarse_best[:, :, None, :] + refinement[None, None, :, :]
            fine_valid = fine_offsets.abs().le(margin).all(dim=-1)
            fine_offsets = fine_offsets.clamp(-margin, margin)
            fine_correlations = _patch_correlations(
                source_patches, target_flat, base_indices, width, fine_offsets,
            ).masked_fill(~fine_valid, -1e4)
            offsets_tensor = torch.cat((
                coarse_offsets.view(1, 1, -1, 2).expand(batch, len(origins), -1, -1),
                fine_offsets,
            ), dim=2)
            valid_offsets = torch.cat((
                torch.ones_like(coarse_correlations, dtype=torch.bool), fine_valid,
            ), dim=-1)
            correlations = torch.cat((coarse_correlations, fine_correlations), dim=-1)
            tile_similarity, tile_margin, tile_confidence = _alignment_confidence(correlations)
            probabilities = torch.softmax(correlations / _ALIGNMENT_TEMPERATURE, dim=-1)
            boundary_offsets = (offsets_tensor.abs().eq(margin).any(dim=-1) & valid_offsets)
            boundary_offsets = boundary_offsets.to(probabilities.dtype)
            tile_boundary_mass = (probabilities * boundary_offsets).sum(dim=-1)
            # A best match at the search limit may be censored by an actually
            # larger displacement. Soften its pixel supervision without
            # rejecting the tile or discarding the coarse-statistics path.
            tile_confidence = tile_confidence * (1 - 0.5 * tile_boundary_mass)
            expected_offset = torch.einsum("bno,bnod->bnd", probabilities, offsets_tensor.float())

            dab_flat = dab[:, 0].reshape(batch, -1)
            sample_indices = base_indices[None, :, None, :] + (
                offsets_tensor[..., 0] * width + offsets_tensor[..., 1]
            )[..., None]
            dab_candidates = torch.gather(
                dab_flat[:, None, None, :].expand(-1, len(origins), offsets_tensor.shape[2], -1),
                3, sample_indices,
            )
            sampled = (dab_candidates * probabilities[..., None]).sum(dim=2)
            window = _raised_cosine(inner, inner, he.device).reshape(1, 1, -1)
            support = window.expand(batch, len(origins), -1)
            weighted_confidence = support * tile_confidence[..., None]
            destinations = base_indices.reshape(1, 1, -1).expand(batch, 1, -1)

            dab_sum = torch.zeros((batch, 1, height * width), device=he.device, dtype=dab.dtype)
            confidence_sum = torch.zeros_like(dab_sum)
            window_sum = torch.zeros_like(dab_sum)
            dab_sum.scatter_add_(2, destinations, (sampled * weighted_confidence).reshape(batch, 1, -1))
            confidence_sum.scatter_add_(2, destinations, weighted_confidence.reshape(batch, 1, -1))
            window_sum.scatter_add_(2, destinations, support.reshape(batch, 1, -1))
            dab_sum = dab_sum.reshape_as(dab)
            confidence_sum = confidence_sum.reshape_as(dab)
            window_sum = window_sum.reshape_as(dab)
            dab = torch.where(confidence_sum > 0,
                              dab_sum / confidence_sum.clamp_min(1e-8), dab)
            confidence = (confidence_sum / window_sum.clamp_min(1e-8)).clamp(0, 1)
            tile_shifts = expected_offset.flip(-1) * _STRIDE
            tile_origins = origins * _STRIDE
            shift_weights = tile_confidence[..., None]
            shift_xy = ((tile_shifts.float() * shift_weights).sum(dim=1)
                        / shift_weights.sum(dim=1).clamp_min(1e-8))

        scale = dab.new_tensor(list(cfg.markers.values()))[marker].view(-1, 1, 1, 1)
        # Keep a local-statistics path active even in tiles whose paired
        # morphology is ambiguous; confidence controls which spatial scale is
        # trusted rather than rejecting the tile from supervision.
        weights = _balanced_pixel_weights(dab, torch.ones_like(confidence), scale)
        comparison_confidence = _binomial_blur(confidence, passes=1).clamp(0, 1)
        target_tight = _binomial_blur(dab, passes=1)
        target_soft = _binomial_blur(target_tight, passes=1)
        comparison_dab = (comparison_confidence * target_tight
                          + (1 - comparison_confidence) * target_soft)
        comparison_dx, comparison_dy = _sobel(comparison_dab / scale)
        return SpatialDABTarget(
            dab, unregistered_dab, weights, confidence, scale,
            comparison_confidence, comparison_dab, comparison_dx, comparison_dy,
            margin, shift_xy,
            tile_shifts, tile_similarity, tile_margin, tile_boundary_mass,
            tile_confidence, tile_origins,
        )


def spatial_dab_error_map(predicted_dab, target):
    """Return a shift-tolerant local DAB amount-and-structure error map.

    Registration confidence selects how much of the sharper versus softer
    paired structure is compared. It never gates the error to zero, so an
    ambiguous tile retains fine-scale supervision instead of falling back to
    only a regional mean and standard deviation.
    """
    with torch.autocast(predicted_dab.device.type, enabled=False):
        predicted = F.avg_pool2d(predicted_dab.float(), _STRIDE)
        if predicted.shape != target.dab.shape:
            raise ValueError("Predicted and paired DAB maps must have matching geometry")

        # One binomial pass preserves membrane edges; two passes forgive a
        # small local displacement when paired serial sections are ambiguous.
        # Confidence changes tolerance, never whether a region is supervised.
        predicted_tight = _binomial_blur(predicted, passes=1)
        predicted_soft = _binomial_blur(predicted_tight, passes=1)
        confidence = getattr(target, "comparison_confidence", None)
        comparison_dab = getattr(target, "comparison_dab", None)
        target_dx = getattr(target, "comparison_dx", None)
        target_dy = getattr(target, "comparison_dy", None)
        if comparison_dab is None:
            confidence = _binomial_blur(target.confidence.detach().float(), passes=1).clamp(0, 1)
            target_tight = _binomial_blur(target.dab, passes=1)
            target_soft = _binomial_blur(target_tight, passes=1)
            comparison_dab = (confidence * target_tight + (1 - confidence) * target_soft)
            target_dx, target_dy = _sobel(comparison_dab / target.scale)
        target_structure = comparison_dab
        predicted_structure = confidence * predicted_tight + (1 - confidence) * predicted_soft

        intensity_error = F.smooth_l1_loss(
            (predicted_structure - target_structure) / target.scale,
            torch.zeros_like(predicted_structure), reduction="none",
        )
        predicted_dx, predicted_dy = _sobel(predicted_structure / target.scale)
        edge_x_error = F.smooth_l1_loss(
            predicted_dx - target_dx, torch.zeros_like(predicted_dx), reduction="none",
        )
        edge_y_error = F.smooth_l1_loss(
            predicted_dy - target_dy, torch.zeros_like(predicted_dy), reduction="none",
        )
        return (intensity_error + edge_x_error + edge_y_error) * target.weights


def spatial_dab_error(predicted_dab, target):
    """Return balanced per-image local DAB error in marker OD units."""
    return spatial_dab_error_map(predicted_dab, target).flatten(1).sum(1)
