"""Shared paired-image optical-density targets, tissue masks, and regional pooling."""

from dataclasses import dataclass
import math
import sys

import torch
import torch.nn.functional as F

from .fixed import fixed_like
from .morphology import morphology_channels
from .quality import clamp_optical_density
from .spatial_dab import SpatialDABTarget, prepare_spatial_dab_target


@dataclass(frozen=True)
class PairedDABTargets:
    """Read-only DAB targets and cached H&E morphology shared by PPO and generator updates."""

    reference_dab: torch.Tensor | None
    spatial_target: SpatialDABTarget | None
    he_tissue_mask: torch.Tensor | None = None
    reference_tissue: torch.Tensor | None = None
    he_morphology: torch.Tensor | None = None


def regional_average(values, window):
    """Return the four-phase non-overlapping regional averages."""
    values = values.float()
    height, width = values.shape[-2:]
    half = max(1, window // 2)
    phases = []
    for top, left in ((0, 0), (0, half), (half, 0), (half, half)):
        bottom = (-(height + top)) % window
        right = (-(width + left)) % window
        padded = F.pad(values, (left, right, top, bottom))
        phases.append(F.avg_pool2d(padded, kernel_size=window, stride=window))
    return phases


def rgb_to_dab(image, cfg, *, inward_gradient=False):
    """Project normalized RGB [-1, 1] onto nonnegative DAB optical density."""
    with torch.autocast(image.device.type, enabled=False):
        return _rgb_to_dab_fp32(image, cfg, inward_gradient=inward_gradient)


def _rgb_to_dab_fp32(image, cfg, *, inward_gradient=False):
    rgb = ((image.float() + 1) / 2).clamp(0, 1)
    od = -torch.log((rgb * 255 + 1) / 256)
    h = F.normalize(fixed_like(od, cfg.stain_h), dim=0)
    d = F.normalize(fixed_like(od, cfg.stain_d), dim=0)
    vectors = torch.stack((h, d), dim=1)
    projections = torch.einsum("ji,bjhw->bihw", vectors, od)
    cosine = torch.dot(h, d)
    concentrations = (projections - cosine * projections.flip(1)) / (1 - cosine.square())
    boundary = (concentrations < 0).any(1, keepdim=True)
    candidates = projections.clamp_min(0)
    edge = candidates.argmax(1, keepdim=True)
    signed_dab = concentrations[:, 1:2]
    zero_dab = 0.0
    if inward_gradient and signed_dab.requires_grad:
        # Preserve the NNLS forward result on the H-only edge but allow the
        # endpoint loss to increase a negative DAB coefficient toward zero.
        proxy = clamp_optical_density(signed_dab, math.inf, inward_gradient=True)
        zero_dab = proxy - proxy.detach()
    edge_dab = torch.where(edge == 1, candidates[:, 1:2], zero_dab)
    return torch.where(boundary, edge_dab, signed_dab)


def reference_tissue_mask(reference, cfg):
    """Compute the paired reference tissue mask once for reuse across rollouts."""
    if reference.ndim != 4 or reference.shape[1] != 3:
        raise ValueError("Tissue mask expects BCHW RGB reference images")
    with torch.autocast(reference.device.type, enabled=False):
        ref_rgb = ((reference.float() + 1) / 2).clamp(0, 1)
        ref_od = -torch.log((ref_rgb * 255 + 1) / 256)
        return ref_od.amax(dim=1, keepdim=True) >= cfg.tissue_od


def _resolve_trajectory_fn(name, default):
    traj = sys.modules.get(f"{__package__}.trajectory")
    return getattr(traj, name, default) if traj is not None else default


def paired_tissue_white_fraction(generated, reference, cfg, *, tissue_mask=None):
    """Measure the inference PNG white boundary on reference-tissue pixels."""
    if generated.shape != reference.shape or generated.ndim != 4 or generated.shape[1] != 3:
        raise ValueError("White-clipping gate expects paired BCHW RGB images")
    if tissue_mask is None:
        tissue_mask = _resolve_trajectory_fn("reference_tissue_mask", reference_tissue_mask)(reference, cfg)
    elif tissue_mask.shape != generated[:, :1].shape or tissue_mask.device != generated.device:
        raise ValueError("Precomputed tissue mask must match the paired image batch and device")
    with torch.autocast(generated.device.type, enabled=False):
        pred_u8 = ((generated.float().clamp(-1, 1) + 1) * 127.5).round()
        white = (pred_u8 >= 255).any(dim=1, keepdim=True)
        numerator = (white & tissue_mask).flatten(1).sum(1).float()
        denominator = tissue_mask.flatten(1).sum(1).clamp_min(1).float()
        return numerator / denominator


@torch.no_grad()
def prepare_paired_dab_targets(reference, he, marker, cfg, *, need_reference=True,
                               need_spatial=False, need_tissue_masks=False):
    """Build deterministic paired targets once for a training batch."""
    rgb_to_dab_fn = _resolve_trajectory_fn("rgb_to_dab", rgb_to_dab)
    tissue_mask_fn = _resolve_trajectory_fn("reference_tissue_mask", reference_tissue_mask)
    reference_dab = None
    if need_reference or need_spatial:
        reference_dab = rgb_to_dab_fn(reference, cfg).detach()
    spatial_target = None
    if need_spatial:
        if reference_dab is None:
            raise ValueError("Spatial DAB targets require a reference DAB map")
        spatial_target = prepare_spatial_dab_target(he, reference, reference_dab, cfg, marker)
    he_tissue_mask = tissue_mask_fn(he, cfg) if need_tissue_masks else None
    reference_tissue_target = tissue_mask_fn(reference, cfg) if need_tissue_masks else None
    he_morphology = morphology_channels(he, cfg, "HE").detach()
    return PairedDABTargets(
        reference_dab, spatial_target, he_tissue_mask, reference_tissue_target, he_morphology,
    )
