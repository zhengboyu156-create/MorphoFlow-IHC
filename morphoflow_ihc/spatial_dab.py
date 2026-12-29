"""Confidence-weighted local DAB targets for paired serial-section images."""

from dataclasses import dataclass
import math

import torch
import torch.nn.functional as F

from .config import CONTOUR_METRICS
from .fixed import fixed_like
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
    comparison_dx: torch.Tensor | None
    comparison_dy: torch.Tensor | None
    margin: int
    shift_xy: torch.Tensor
    tile_shifts: torch.Tensor
    tile_similarity: torch.Tensor
    tile_margin: torch.Tensor
    tile_boundary_mass: torch.Tensor
    tile_confidence: torch.Tensor
    tile_origins: torch.Tensor
    metric: str = "linear"
    ridge_min: torch.Tensor | None = None
    ridge_max: torch.Tensor | None = None
    mass_targets: tuple[torch.Tensor, ...] | None = None
    contour: torch.Tensor | None = None
    mass_weights: tuple[torch.Tensor, ...] | None = None
    he_compartments: torch.Tensor | None = None
    compartment_targets: torch.Tensor | None = None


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
    fraction = ((dab - scale) / 0.05).sigmoid()
    positive = fraction * valid
    negative = (1 - fraction) * valid
    weights = (positive / positive.sum(dim=(-2, -1), keepdim=True).clamp_min(1e-8)
               + negative / negative.sum(dim=(-2, -1), keepdim=True).clamp_min(1e-8))
    return weights / weights.sum(dim=(-2, -1), keepdim=True).clamp_min(1e-8)


def _binomial_blur(image, passes=1):
    """Small reflected blur used to tolerate serial-section shifts without erasing structure."""
    kernel_1d = fixed_like(image, (0.25, 0.5, 0.25))
    kernel = torch.outer(kernel_1d, kernel_1d)[None, None]
    for _ in range(passes):
        image = F.conv2d(F.pad(image, (1, 1, 1, 1), mode="reflect"), kernel)
    return image


def _sobel(image):
    horizontal = fixed_like(image, ((-1, 0, 1), (-2, 0, 2), (-1, 0, 1)))[None, None] / 8
    vertical = horizontal.transpose(-1, -2)
    padded = F.pad(image, (1, 1, 1, 1), mode="reflect")
    return F.conv2d(padded, horizontal), F.conv2d(padded, vertical)


def _comparison_level(dab, scale, metric):
    """Map DAB OD to the dimensionless scale used by the local distance."""
    if metric == "log_relative":
        return torch.log1p(dab.clamp_min(0) / scale.clamp_min(1e-6))
    if metric in {"linear", "od_structure", "od_local_shift"}:
        return dab / scale.clamp_min(1e-6)
    raise ValueError(f"Unknown spatial DAB metric: {metric}")


def _structure_derivatives(error):
    # Compute the five derivative maps in one convolution with a shared
    # reflected pad. The kernels below include their original /8 or /4 scale.
    kernels = fixed_like(error, (
        ((-0.125, 0, 0.125), (-0.25, 0, 0.25), (-0.125, 0, 0.125)),
        ((-0.125, -0.25, -0.125), (0, 0, 0), (0.125, 0.25, 0.125)),
        ((0, 0, 0), (0.25, -0.5, 0.25), (0, 0, 0)),
        ((0, 0.25, 0), (0, -0.5, 0), (0, 0.25, 0)),
        ((0.25, 0, -0.25), (0, 0, 0), (-0.25, 0, 0.25)),
    ))[:, None]
    return F.conv2d(F.pad(error, (1, 1, 1, 1), mode="reflect"), kernels)


def _structure_distance(error):
    """Robust distance on OD residuals and their local spatial derivatives."""
    derivatives = _structure_derivatives(error)
    dx, dy, dxx, dyy, dxy = derivatives.split(1, dim=1)
    energy = (error.square() + dx.square() + dy.square() + dxx.square()
              + dyy.square() + 2 * dxy.square())
    # sqrt(1 + energy) - 1, written without subtractive cancellation.
    return energy / (torch.sqrt(1 + energy) + 1)


def _local_shift_structure_distance(predicted, target):
    """Compare DAB structure with a bounded, patch-consistent displacement.

    Offsets are in pooled pixels. Each candidate is scored over a 5x5
    neighborhood before choosing the lowest penalized cost. The zero offset
    remains available at every pixel. This is a local tolerance, not a
    registration estimate or an unrestricted transport plan.
    """
    height, width = target.shape[-2:]
    radius = 2
    # Derivatives are linear, so compute them once per image before shifting.
    # Reflecting derivative maps at the image boundary differs from taking
    # derivatives after shifting there. Invalid candidate centers are masked.
    predicted_features = torch.cat((predicted, _structure_derivatives(predicted)), dim=1)
    target_features = torch.cat((target, _structure_derivatives(target)), dim=1)
    padded = F.pad(target_features, (radius,) * 4, mode="replicate")
    offsets = [(dy, dx) for dy in (-radius, 0, radius) for dx in (-radius, 0, radius)]
    y = torch.arange(height, device=target.device).view(1, 1, height, 1)
    x = torch.arange(width, device=target.device).view(1, 1, 1, width)
    candidates = []
    # Process offsets separately to avoid materializing nine copies of the
    # six-channel feature maps and their residuals at the same time.
    for dy, dx in offsets:
        shifted = padded[..., radius + dy:radius + dy + height, radius + dx:radius + dx + width]
        residual = predicted_features - shifted
        energy = residual[:, :5].square().sum(dim=1, keepdim=True) + 2 * residual[:, 5:].square()
        errors = energy / (torch.sqrt(1 + energy) + 1)
        cost = F.avg_pool2d(errors, 5, stride=1, padding=2, count_include_pad=False)
        valid = (y + dy >= 0) & (y + dy < height) & (x + dx >= 0) & (x + dx < width)
        penalty = 0.001 * (dy * dy + dx * dx) / (radius * radius)
        candidates.append((cost + penalty).masked_fill(~valid, torch.inf))
    return torch.stack(candidates, dim=0).amin(dim=0)


def _ridge_weights(dab, scale, balanced_weights):
    """Bounded emphasis on narrow positive DAB structures, not a membrane mask."""
    level = dab / scale.clamp_min(1e-6)
    eroded = -F.max_pool2d(-level, 3, stride=1, padding=1)
    opened = F.max_pool2d(eroded, 3, stride=1, padding=1)
    ridge = (level - opened).clamp_min(0)
    weights = balanced_weights * (1 + ridge / (ridge + 0.1))
    return weights / weights.sum(dim=(-2, -1), keepdim=True).clamp_min(1e-8)


def _ridge_structure_distance(error):
    """Robust OD residual and forward differences at pooled resolution."""
    dx = F.pad(error[..., 1:] - error[..., :-1], (0, 1, 0, 0))
    dy = F.pad(error[..., 1:, :] - error[..., :-1, :], (0, 0, 0, 1))
    energy = error.square() + dx.square() + dy.square()
    return energy / (torch.sqrt(1 + energy) + 1)


def _local_extrema(level):
    return (-F.max_pool2d(-level, 3, stride=1, padding=1),
            F.max_pool2d(level, 3, stride=1, padding=1))


def _ridge_tolerant_distance(predicted, target, target_min, target_max):
    """Bound local OD mismatch while retaining a pointwise structure penalty."""
    pred_min, pred_max = _local_extrema(predicted)
    extra = (predicted - target_max).clamp_min(0) + (target_min - predicted).clamp_min(0)
    missing = (target - pred_max).clamp_min(0) + (pred_min - target).clamp_min(0)
    energy = 0.5 * (extra.square() + missing.square())
    tolerant = energy / (torch.sqrt(1 + energy) + 1)
    return 0.25 * _ridge_structure_distance(predicted - target) + 0.75 * tolerant


def _mass_grids(height, width):
    # Coarse regional means plus the whole crop, in pooled (2 px) coordinates.
    return tuple(dict.fromkeys(((max(1, height // 8), max(1, width // 8)),
                                (max(1, height // 32), max(1, width // 32)), (1, 1))))


def _mass_levels(level):
    return tuple(torch.log1p(F.adaptive_avg_pool2d(level.clamp_min(0), size) / 0.1)
                 for size in _mass_grids(*level.shape[-2:]))


def _mass_distance_map(predicted, target_levels):
    """Nonnegative dense map whose sum is the mean multiscale log-mass error.

    Log scaling retains absolute OD calibration relative to the marker scale
    while giving low-expression regions a finite denominator.
    """
    height, width = predicted.shape[-2:]
    errors = []
    for size, target in zip(_mass_grids(height, width), target_levels):
        residual = torch.log1p(F.adaptive_avg_pool2d(predicted.clamp_min(0), size) / 0.1) - target
        energy = residual.square()
        error = energy / (torch.sqrt(1 + energy) + 1)
        dense = F.interpolate(error, size=(height, width), mode="nearest")
        # Nearest interpolation can give unequal cell areas for odd shapes.
        # Normalize each image to retain the original coarse-grid mean.
        mean = dense.mean(dim=(-2, -1), keepdim=True)
        coarse_mean = error.mean(dim=(-2, -1), keepdim=True)
        dense = dense * (coarse_mean / mean.clamp_min(1e-12))
        errors.append(dense)
    return torch.stack(errors).mean(0) / (height * width)


def _contour_features(level):
    """Local OD structure tensor. Opposite gradients give the same orientation."""
    # Average opposite one-sided outer products. Squaring before averaging
    # retains alternating stripes that centered derivatives would cancel.
    padded = F.pad(level, (1, 1, 1, 1), mode="replicate")
    left = level - padded[..., 1:-1, :-2]
    right = padded[..., 1:-1, 2:] - level
    up = level - padded[..., :-2, 1:-1]
    down = padded[..., 2:, 1:-1] - level
    xx = 0.5 * (left.square() + right.square())
    yy = 0.5 * (up.square() + down.square())
    xy = 0.25 * (left + right) * (up + down)
    tensor = torch.cat((xx, yy, math.sqrt(2) * xy), dim=1)
    tensor = tensor * torch.rsqrt(xx + yy + 0.01)
    return F.avg_pool2d(tensor, 5, 1, 2, count_include_pad=False)


def _contour_levels(level, *, include_pad=False):
    """Overlapping means at 16 and 64 input pixels plus the full crop."""
    positive = level.clamp_min(0)
    for side in (8, 32):
        if min(level.shape[-2:]) > side:
            yield F.avg_pool2d(positive, side, side // 2, side // 2, count_include_pad=include_pad)
    yield positive.mean((-2, -1), keepdim=True)


def _contour_area_weights(level):
    # Same footprint as the mean OD windows. Partial windows have fewer
    # contributing pixels, including at corners and on rectangular crops.
    for area in _contour_levels(torch.ones_like(level[:1]), include_pad=True):
        yield area / area.sum((-2, -1), keepdim=True)


def _depth_transform(x):
    # Retain low-OD sensitivity without a vanishing slope for deep staining.
    return torch.log1p(10 * x) + 0.5 * x


def _compartment_weights(rgb, cfg, domain, *, tissue_mask=None):
    """Soft tissue-normalized nuclear (H-rich) vs extranuclear (H-low) weights at comparison stride.

    Requires no segmentation masks and applies identically to membrane markers
    (HER2) and nuclear markers (Ki67, ER, PR). When ``tissue_mask`` is supplied,
    both H&E and IHC compartments share the same support so pale unstained IHC
    stroma is never dropped from the reference denominator.
    """
    h = hematoxylin_map(rgb, cfg, domain)
    if tissue_mask is None:
        rgb01 = ((rgb.float() + 1) / 2).clamp(0, 1)
        od = -torch.log((rgb01 * 255 + 1) / 256)
        tissue = (od.amax(dim=1, keepdim=True) >= cfg.tissue_od).float()
    else:
        tissue = tissue_mask.float()
    h_pooled = F.avg_pool2d(h.float(), _STRIDE)
    tissue_pooled = (F.avg_pool2d(tissue, _STRIDE) >= 0.5).float()
    scales = []
    for i in range(h_pooled.shape[0]):
        mask = tissue_pooled[i, 0].bool()
        vals = h_pooled[i, 0][mask] if mask.any() else h_pooled[i, 0].reshape(-1)
        if vals.numel() > 65536:
            vals = vals[::max(1, vals.numel() // 65536)]
        scales.append(torch.quantile(vals.float(), 0.75).clamp_min(1e-3))
    scale = torch.stack(scales).view(-1, 1, 1, 1)
    h_norm = h_pooled / scale
    # Nuclear-rich pixels sit near or above the tissue 75th percentile of H.
    nuclear = torch.sigmoid((h_norm - 1.0) / 0.25) * tissue_pooled
    extranuclear = (1.0 - torch.sigmoid((h_norm - 1.0) / 0.25)) * tissue_pooled
    return torch.cat((nuclear, extranuclear), dim=1)


def _compartment_means(level, weights):
    positive = level.clamp_min(0)
    mass = weights.flatten(2).sum(-1).clamp_min(1e-6)
    valid = (weights.flatten(2).sum(-1) > 1.0).float()
    means = (positive * weights).flatten(2).sum(-1) / mass
    return _depth_transform(means), valid


def _contour_error(predicted, target, *, dense):
    """One shared endpoint distance for Flow and spatial PPO credit."""
    level = predicted / target.scale.clamp_min(1e-6)
    ref = target.comparison_dab
    if target.contour is None or target.mass_targets is None:
        raise ValueError("Contour metric requires cached structure and depth targets")
    mismatch = (_contour_features(level) - target.contour).square().sum(1, keepdim=True)
    # Add a normal-profile term at the target's DAB boundaries. The structure
    # tensor above captures orientation and area, while this term measures
    # whether the predicted edge has the same sharpness at that location.
    # It stays inside the existing spatial-DAB objective and is not a new
    # weighted loss. Confidence softens the comparison for serial-section
    # displacement, while a local edge maximum preserves a nearby shifted rim.
    pred_x, pred_y = _sobel(level)
    ref_x, ref_y = _sobel(ref)
    pred_edge = torch.sqrt(pred_x.square() + pred_y.square() + 1e-8)
    ref_edge = torch.sqrt(ref_x.square() + ref_y.square() + 1e-8)
    nearby_edge = F.max_pool2d(pred_edge, 3, stride=1, padding=1)
    nearby_ref_edge = F.max_pool2d(ref_edge, 3, stride=1, padding=1)
    edge_exact = (pred_edge - ref_edge).square() / (0.1 + ref_edge).square()
    # Symmetric 1-pixel shift-tolerant edge envelope: zero when an edge merely
    # shifts by 1 pooled pixel, positive when edges are blurred or hallucinated.
    # Normalize by nearby_ref_edge so shifted pixels never divide by 0.1^2.
    edge_extra = (pred_edge - nearby_ref_edge).relu()
    edge_missing = (ref_edge - nearby_edge).relu()
    edge_shifted = 0.5 * (edge_extra.square() + edge_missing.square()) / (0.1 + nearby_ref_edge).square()
    edge_error = torch.lerp(edge_exact, edge_shifted, 1 - target.confidence)
    # Low certainty relies on a local range plus a neighborhood tensor.
    # High certainty shifts the intensity comparison toward exact locations.
    lo, hi = _local_extrema(level)
    extra = (level - target.ridge_max).relu() + (target.ridge_min - level).relu()
    missing = (ref - hi).relu() + (lo - ref).relu()
    envelope = 0.5 * (extra.square() + missing.square())
    energy = mismatch + edge_error + torch.lerp(envelope, (level - ref).square(), target.confidence)
    local = target.weights * (energy / (torch.sqrt(1 + energy) + 1))
    output = local if dense else local.flatten(1).sum(1)
    if target.metric in {"od_contour_area", "od_universal"} and target.mass_weights is None:
        raise ValueError("Area-aware contour targets require valid window weights")
    for i, (amount, reference) in enumerate(zip(_contour_levels(level), target.mass_targets, strict=True)):
        square = (_depth_transform(amount) - reference).square()
        error = square / (torch.sqrt(1 + square) + 1)
        if target.mass_weights is None:
            average = error.mean((-2, -1), keepdim=True)
        else:
            error = error * target.mass_weights[i]
            average = error.sum((-2, -1), keepdim=True)
        average = average / len(target.mass_targets)
        if dense:
            # Bilinear interpolation avoids credit jumps at cell boundaries.
            # Normalize each scale so the map sums to the scalar loss.
            if error.shape[-2:] == (1, 1):
                contribution = average / (level.shape[-2] * level.shape[-1])
            else:
                field = F.interpolate(error, level.shape[-2:], mode="bilinear", align_corners=False)
                total = field.sum((-2, -1), keepdim=True)
                contribution = field * (average / total.clamp_min(torch.finfo(field.dtype).tiny))
        else:
            contribution = average.flatten()
        output = output + contribution
    if target.metric == "od_universal" and target.he_compartments is not None and target.compartment_targets is not None:
        pred_comp, valid_pred = _compartment_means(level, target.he_compartments)
        ref_comp, valid_ref = target.compartment_targets
        valid = valid_pred * valid_ref
        sq = (pred_comp - ref_comp).square()
        comp_err = sq / (torch.sqrt(1 + sq) + 1)
        comp_scalar = (comp_err * valid).sum(1) / valid.sum(1).clamp_min(1.0)
        if dense:
            output = output + comp_scalar[:, None, None, None] / (level.shape[-2] * level.shape[-1])
        else:
            output = output + comp_scalar
    return output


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


def _separated_alignment_confidence(correlations):
    """Compare the best displacement with a distinct, spatially separated peak.

    Adjacent offsets belong to the same broad correlation peak. Comparing
    them makes smooth, unambiguous matches look uncertain. Repeated structures
    outside the exclusion radius still compete with the best match.
    """
    count = correlations.shape[-1]
    side = math.isqrt(count)
    if side * side != count or side < 3:
        return _alignment_confidence(correlations)
    index = correlations.argmax(dim=-1)
    positions = torch.arange(count, device=correlations.device)
    radius = min(2, (side - 1) // 4)
    distance = torch.maximum(
        (positions // side - (index[..., None] // side)).abs(),
        (positions % side - (index[..., None] % side)).abs(),
    )
    competitor = correlations.masked_fill(distance <= radius, -torch.inf).amax(dim=-1)
    similarity = correlations.amax(dim=-1)
    margin = (similarity - competitor).clamp_min(0)
    confidence = similarity.clamp(0, 1) * (-torch.expm1(-margin / _ALIGNMENT_TEMPERATURE))
    return similarity, margin, confidence.clamp(0, 1)


def _tile_correlations(source, target, origins, tile, margin):
    """Centered cosine at every pooled displacement, in row-major (dy, dx) order."""
    def tiles(image):
        windows = image[:, 0].unfold(1, tile, 1).unfold(2, tile, 1)
        return windows[:, origins[:, 0], origins[:, 1]]

    # A 4 px shortlist can miss the only high correlation between its samples.
    # Each tile is a separate convolution group. Sliding its centered template
    # over the IHC tile covers all (2 * margin + 1)^2 positions without a
    # tensor of per-offset patch indices or copies of every candidate patch.
    template = tiles(source)[..., margin:-margin, margin:-margin]
    # Subtract a local origin first so a constant template is exactly zero.
    template = template - template[..., :1, :1]
    template = template - template.mean(dim=(-2, -1), keepdim=True)
    template = F.normalize(template.flatten(2), dim=-1, eps=1e-6).view_as(template)
    search = tiles(target)
    batch, count, inner, _ = template.shape
    dot = F.conv2d(search.reshape(1, batch * count, tile, tile),
                   template.reshape(batch * count, 1, inner, inner),
                   groups=batch * count).reshape(batch, count, -1)

    # Within-row plus between-row variance avoids cancellation on flat tissue.
    # Reuse each row statistic across vertically overlapping candidate windows.
    row_var, row_mean = torch.var_mean(search.unfold(-1, inner, 1), dim=-1, correction=0)
    between, mean = torch.var_mean(row_mean.unfold(-2, inner, 1), dim=-1, correction=0)
    variance = (between + row_var.unfold(-2, inner, 1).mean(-1)).flatten(2)
    norm = inner * variance.sqrt()
    centered = dot - mean.flatten(2) * template.sum(dim=(-2, -1))[..., None]
    scores = centered / norm.clamp_min(1e-6)
    return torch.where(norm == 0, 0.0, scores.clamp(-1, 1))


@torch.no_grad()
def prepare_spatial_dab_target(he, reference, reference_dab, cfg, marker):
    """Align DAB using only paired hematoxylin structure at 2 px spacing.

    Confidence reflects competing shifts. Blend displacements before
    sampling DAB to avoid averaging many displaced copies of a membrane.
    """
    with torch.autocast(he.device.type, enabled=False):
        dab = F.avg_pool2d(reference_dab.float(), _STRIDE)
        unregistered_dab = dab.clone()
        batch, _, height, width = dab.shape
        align_stride = getattr(cfg, "dab_alignment_stride", _STRIDE)
        margin = cfg.dab_alignment_max_shift // align_stride
        if he.shape != reference.shape or reference_dab.shape != he[:, :1].shape:
            raise ValueError("Spatial DAB needs paired images with a nonempty common crop")

        confidence = (
            dab.new_zeros((batch, 1, height, width))
            if cfg.dab_alignment_confidence_mode == "unregistered"
            else dab.new_ones((batch, 1, height, width))
        )
        shift_xy = dab.new_zeros((batch, 2))
        tile_shifts = dab.new_zeros((batch, 0, 2))
        tile_similarity = dab.new_ones((batch, 0))
        tile_margin = dab.new_ones((batch, 0))
        tile_boundary_mass = dab.new_zeros((batch, 0))
        tile_confidence = dab.new_ones((batch, 0))
        tile_origins = torch.zeros((0, 2), device=he.device, dtype=torch.long)

        if margin:
            def structure(rgb, domain):
                # Limit aliasing when a translation falls between pooled pixels.
                passes = 1 if align_stride == _STRIDE else 2
                h = _binomial_blur(hematoxylin_map(rgb, cfg, domain), passes=passes)
                h = F.avg_pool2d(h, align_stride)
                kernel = 5 if align_stride == _STRIDE else 15
                pad = kernel // 2
                contextual = F.avg_pool2d(F.pad(h, (pad, pad, pad, pad), mode="reflect"), kernel, stride=1)
                return h - contextual

            source = structure(he, "HE")
            target = structure(reference, "IHC")
            a_height, a_width = source.shape[-2:]
            tile = min(max(8, cfg.dab_alignment_tile_size // align_stride), a_height, a_width)
            min_inner = 4 if align_stride == 4 else 8
            if tile - 2 * margin < min_inner:
                raise ValueError("DAB alignment tile is too small for the configured shift range")
            inner = tile - 2 * margin
            stride = min(tile // 2, inner)
            origins = [
                (y0, x0)
                for y0 in _tile_starts(a_height, tile, stride)
                for x0 in _tile_starts(a_width, tile, stride)
            ]
            origins = torch.as_tensor(origins, device=he.device, dtype=torch.long)
            coordinates = torch.arange(inner, device=he.device)
            rows = origins[:, 0, None, None] + margin + coordinates[None, :, None]
            cols = origins[:, 1, None, None] + margin + coordinates[None, None, :]
            rows = rows.expand(-1, inner, inner)
            cols = cols.expand(-1, inner, inner)
            base_indices = (rows * a_width + cols).reshape(len(origins), -1)
            # Evaluate both directions in one batch. Each tile remains an
            # independent convolution group with its own centered template.
            # The original bidirectional search and candidate offsets are kept.
            if cfg.dab_alignment_confidence_mode == "reciprocal_peak" and cfg.dab_alignment_batch_directions:
                both = _tile_correlations(
                    torch.cat((source, target), dim=0),
                    torch.cat((target, source), dim=0), origins, tile, margin,
                )
                correlations, reverse = both.split(batch, dim=0)
            else:
                correlations = _tile_correlations(source, target, origins, tile, margin)
            confidence_fn = (_separated_alignment_confidence
                             if cfg.dab_alignment_confidence_mode in {"separated_peak", "reciprocal_peak"}
                             else _alignment_confidence)
            tile_similarity, tile_margin, tile_confidence = confidence_fn(correlations)
            # Fisher z separates near-perfect peaks from adjacent offsets made
            # similar by filtering, while weak correlations stay near their
            # original values. Confidence still uses the raw cosine scores.
            limit = 1 - torch.finfo(correlations.dtype).eps
            logits = torch.atanh(correlations.clamp(-limit, limit))
            probabilities = torch.softmax(logits / _ALIGNMENT_TEMPERATURE, dim=-1)
            axis = torch.arange(-margin, margin + 1, device=he.device, dtype=dab.dtype)
            offsets_xy = torch.stack(torch.meshgrid(axis, axis, indexing="xy"), dim=-1).reshape(-1, 2)
            boundary = offsets_xy.abs().eq(margin).any(dim=-1)
            tile_boundary_mass = (probabilities * boundary).sum(dim=-1)
            # The peak may be censored at the edge of the search range.
            tile_confidence = tile_confidence * (1 - 0.5 * tile_boundary_mass)
            expected_xy = probabilities @ offsets_xy
            if cfg.dab_alignment_confidence_mode == "reciprocal_peak":
                if not cfg.dab_alignment_batch_directions:
                    reverse = _tile_correlations(target, source, origins, tile, margin)
                # Independently match IHC to H&E. Opposite offsets must agree
                # before the estimated displacement can move a target.
                _, _, reverse_confidence = confidence_fn(reverse)
                reverse_probs = torch.softmax(
                    torch.atanh(reverse.clamp(-limit, limit)) / _ALIGNMENT_TEMPERATURE, dim=-1)
                reverse_xy = reverse_probs @ offsets_xy
                reverse_confidence = reverse_confidence * (1 - 0.5 * reverse_probs[..., boundary].sum(-1))
                cycle = (expected_xy + reverse_xy).square().sum(-1)
                tile_confidence = torch.minimum(tile_confidence, reverse_confidence) / (1 + cycle)
                expected_xy = 0.5 * (expected_xy - reverse_xy)

            window = _raised_cosine(inner, inner, he.device).reshape(1, 1, -1)
            support = window.expand(batch, len(origins), -1)
            weighted_confidence = support * tile_confidence[..., None]
            destinations = base_indices.reshape(1, 1, -1).expand(batch, 1, -1)

            confidence_sum = dab.new_zeros((batch, 1, a_height * a_width))
            window_sum = torch.zeros_like(confidence_sum)
            confidence_sum.scatter_add_(2, destinations, weighted_confidence.reshape(batch, 1, -1))
            window_sum.scatter_add_(2, destinations, support.reshape(batch, 1, -1))
            confidence_a = (confidence_sum / window_sum.clamp_min(1e-8)).reshape(batch, 1, a_height, a_width).clamp(0, 1)

            # One bilinear sample per output pixel, even in overlapping tiles.
            # Unsupported borders and completely ambiguous tiles keep zero motion.
            motion = dab.new_zeros((batch, 2, a_height * a_width))
            weighted_xy = expected_xy.transpose(1, 2)[..., None] * weighted_confidence[:, None]
            motion.scatter_add_(2, destinations.expand(-1, 2, -1), weighted_xy.flatten(2))
            motion_a = (motion / confidence_sum.clamp_min(1e-8)).reshape(batch, 2, a_height, a_width)
            if (getattr(cfg, "spatial_dab_metric", "linear") in {"log_relative", "od_structure", "od_local_shift", "od_ridge_mass", *CONTOUR_METRICS}
                    or cfg.dab_alignment_confidence_mode in {"separated_peak", "reciprocal_peak"}):
                # A tiny nonzero confidence must not apply a full displacement:
                # the weighted average above otherwise cancels the confidence.
                # Uncertain tiles stay close to the original paired coordinates.
                motion_a = motion_a * confidence_a
            if align_stride != _STRIDE:
                scale_factor = align_stride / _STRIDE
                confidence = F.interpolate(confidence_a, size=(height, width), mode="bilinear", align_corners=False).clamp(0, 1)
                motion = F.interpolate(motion_a * scale_factor, size=(height, width), mode="bilinear", align_corners=False)
            else:
                confidence = confidence_a
                motion = motion_a
            y, x = torch.meshgrid(torch.arange(height, device=he.device),
                                  torch.arange(width, device=he.device), indexing="ij")
            grid = torch.stack(((x + 0.5 + motion[:, 0]) * (2 / width) - 1,
                                (y + 0.5 + motion[:, 1]) * (2 / height) - 1), dim=-1)
            aligned = F.grid_sample(dab, grid, mode="bilinear", padding_mode="border", align_corners=False)
            dab = torch.where(confidence > 0, aligned, dab)
            tile_shifts = expected_xy * align_stride
            tile_origins = origins * align_stride
            shift_weights = tile_confidence[..., None]
            shift_xy = ((tile_shifts.float() * shift_weights).sum(dim=1)
                        / shift_weights.sum(dim=1).clamp_min(1e-8))

        scale = fixed_like(dab, cfg.markers.values())[marker].view(-1, 1, 1, 1)
        # Keep a local-statistics path active even in tiles whose paired
        # morphology is ambiguous; confidence controls which spatial scale is
        # trusted rather than rejecting the tile from supervision.
        weights = _balanced_pixel_weights(dab, torch.ones_like(confidence), scale)
        metric = getattr(cfg, "spatial_dab_metric", "linear")
        if metric in CONTOUR_METRICS:
            level = dab / scale.clamp_min(1e-6)
            lo, hi = _local_extrema(level)
            he_comp, comp_targets = None, None
            if metric == "od_universal":
                he_od = -torch.log((((he.float() + 1) / 2).clamp(0, 1) * 255 + 1) / 256)
                ref_od = -torch.log((((reference.float() + 1) / 2).clamp(0, 1) * 255 + 1) / 256)
                common_tissue = (
                    (he_od.amax(dim=1, keepdim=True) >= cfg.tissue_od)
                    | (ref_od.amax(dim=1, keepdim=True) >= cfg.tissue_od)
                )
                he_comp = _compartment_weights(he, cfg, "HE", tissue_mask=common_tissue)
                ihc_comp = _compartment_weights(reference, cfg, "IHC", tissue_mask=common_tissue)
                comp_targets = _compartment_means(unregistered_dab / scale.clamp_min(1e-6), ihc_comp)
            # No target-dependent ridge boost for isolated brown spots.
            return SpatialDABTarget(
                dab, unregistered_dab, weights, confidence, scale,
                confidence, level, None, None, margin, shift_xy,
                tile_shifts, tile_similarity, tile_margin, tile_boundary_mass,
                tile_confidence, tile_origins, metric, lo, hi,
                tuple(_depth_transform(x) for x in _contour_levels(level)),
                _contour_features(level),
                tuple(_contour_area_weights(level)) if metric in {"od_contour_area", "od_universal"} else None,
                he_comp, comp_targets,
            )
        if metric in {"od_ridge", "od_ridge_mass"}:
            # Cache target statistics once for both Flow and PPO.
            weights = _ridge_weights(dab, scale, weights)
            ridge_min, ridge_max = _local_extrema(dab / scale.clamp_min(1e-6))
            return SpatialDABTarget(
                dab, unregistered_dab, weights, confidence, scale,
                confidence, dab, None, None, margin, shift_xy,
                tile_shifts, tile_similarity, tile_margin, tile_boundary_mass,
                tile_confidence, tile_origins, metric, ridge_min, ridge_max,
                _mass_levels(dab / scale.clamp_min(1e-6)) if metric == "od_ridge_mass" else None,
            )
        comparison_confidence = _binomial_blur(confidence, passes=1).clamp(0, 1)
        if metric in {"log_relative", "od_structure", "od_local_shift"}:
            # DAB is already pooled at stride 2. Keep its sharper map when
            # aligned and use one additional pass for uncertain locations.
            target_tight = dab
            target_soft = _binomial_blur(dab, passes=1)
        else:
            target_tight = _binomial_blur(dab, passes=1)
            target_soft = _binomial_blur(target_tight, passes=1)
        comparison_dab = (comparison_confidence * target_tight
                          + (1 - comparison_confidence) * target_soft)
        # The structure metric differentiates the residual directly and never
        # reads target derivatives. Avoid preparing unused maps for each batch.
        if metric in {"od_structure", "od_local_shift"}:
            comparison_dx, comparison_dy = None, None
        else:
            comparison_level = _comparison_level(comparison_dab, scale, metric)
            comparison_dx, comparison_dy = _sobel(comparison_level)
        return SpatialDABTarget(
            dab, unregistered_dab, weights, confidence, scale,
            comparison_confidence, comparison_dab, comparison_dx, comparison_dy,
            margin, shift_xy,
            tile_shifts, tile_similarity, tile_margin, tile_boundary_mass,
            tile_confidence, tile_origins, metric,
        )


def spatial_dab_error_map(predicted_dab, target):
    """Return a shift-tolerant local DAB depth-and-structure error map.

    For blur-based modes registration confidence selects sharper versus softer
    paired structure. Contour mode blends exact and local-range intensity. It never gates the error to zero, so an
    ambiguous tile retains fine-scale supervision instead of falling back to
    only a regional mean and standard deviation.
    """
    with torch.autocast(predicted_dab.device.type, enabled=False):
        predicted = F.avg_pool2d(predicted_dab.float(), _STRIDE)
        if predicted.shape != target.dab.shape:
            raise ValueError("Predicted and paired DAB maps must have matching geometry")
        if getattr(target, "metric", "linear") in CONTOUR_METRICS:
            return _contour_error(predicted, target, dense=True)
        if getattr(target, "metric", "linear") == "od_local_shift":
            # Do not blur away membrane structure merely because cross-stain
            # registration is uncertain. Allow only bounded local shifts.
            return _local_shift_structure_distance(
                _comparison_level(predicted, target.scale, "od_local_shift"),
                _comparison_level(target.dab, target.scale, "od_local_shift"),
            ) * target.weights

        if getattr(target, "metric", "linear") in {"od_ridge", "od_ridge_mass"}:
            # Keep narrow structures in the target. Errors outside ridges
            # remain supervised to penalize spurious brown staining.
            scale = target.scale.clamp_min(1e-6)
            level = target.dab / scale
            lo, hi = target.ridge_min, target.ridge_max
            if lo is None or hi is None:
                lo, hi = _local_extrema(level)
            structure = _ridge_tolerant_distance(predicted / scale, level, lo, hi) * target.weights
            if target.metric == "od_ridge_mass":
                levels = target.mass_targets or _mass_levels(level)
                return structure + _mass_distance_map(predicted / scale, levels)
            return structure
        # Confidence changes tolerance, never whether a region is supervised.
        # The opt-in metric retains one more level of membrane detail.
        metric = getattr(target, "metric", "linear")
        if metric in {"log_relative", "od_structure"}:
            predicted_tight = predicted
            predicted_soft = _binomial_blur(predicted, passes=1)
        else:
            predicted_tight = _binomial_blur(predicted, passes=1)
            predicted_soft = _binomial_blur(predicted_tight, passes=1)
        confidence = getattr(target, "comparison_confidence", None)
        comparison_dab = getattr(target, "comparison_dab", None)
        target_dx = getattr(target, "comparison_dx", None)
        target_dy = getattr(target, "comparison_dy", None)
        if comparison_dab is None:
            confidence = _binomial_blur(target.confidence.detach().float(), passes=1).clamp(0, 1)
            if metric in {"log_relative", "od_structure"}:
                target_tight, target_soft = target.dab, _binomial_blur(target.dab, passes=1)
            else:
                target_tight = _binomial_blur(target.dab, passes=1)
                target_soft = _binomial_blur(target_tight, passes=1)
            comparison_dab = (confidence * target_tight + (1 - confidence) * target_soft)
            target_level = _comparison_level(comparison_dab, target.scale, getattr(target, "metric", "linear"))
            target_dx, target_dy = _sobel(target_level)
        target_structure = comparison_dab
        predicted_structure = confidence * predicted_tight + (1 - confidence) * predicted_soft

        # Log-relative depth is opt-in; linear OD preserves historical runs.
        predicted_level = _comparison_level(predicted_structure, target.scale, metric)
        target_level = _comparison_level(target_structure, target.scale, metric)
        if metric == "od_structure":
            return _structure_distance(predicted_level - target_level) * target.weights
        if target_dx is None or target_dy is None:
            target_dx, target_dy = _sobel(target_level)
        intensity_error = F.smooth_l1_loss(
            predicted_level - target_level,
            torch.zeros_like(predicted_level), reduction="none",
        )
        predicted_dx, predicted_dy = _sobel(predicted_level)
        edge_x_error = F.smooth_l1_loss(
            predicted_dx - target_dx, torch.zeros_like(predicted_dx), reduction="none",
        )
        edge_y_error = F.smooth_l1_loss(
            predicted_dy - target_dy, torch.zeros_like(predicted_dy), reduction="none",
        )
        return (intensity_error + edge_x_error + edge_y_error) * target.weights


def spatial_dab_error(predicted_dab, target):
    """Return balanced per-image local DAB error in marker OD units."""
    if getattr(target, "metric", "linear") in CONTOUR_METRICS:
        with torch.autocast(predicted_dab.device.type, enabled=False):
            predicted = F.avg_pool2d(predicted_dab.float(), _STRIDE)
            if predicted.shape != target.dab.shape:
                raise ValueError("Predicted and paired DAB maps must have matching geometry")
            return _contour_error(predicted, target, dense=False)
    return spatial_dab_error_map(predicted_dab, target).flatten(1).sum(1)
