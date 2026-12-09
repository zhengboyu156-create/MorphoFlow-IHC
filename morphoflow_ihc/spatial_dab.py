"""Local DAB supervision with translation estimated from paired hematoxylin."""

from dataclasses import dataclass

import torch
import torch.nn.functional as F

from .morphology import hematoxylin_map


# Average 2x2 pixels before matching or scoring. Offsets remain in native
# pixels in the config, while the search and loss use this shared grid.
_STRIDE = 2


@dataclass(frozen=True)
class SpatialDABTarget:
    dab: torch.Tensor
    weights: torch.Tensor
    scale: torch.Tensor
    margin: int
    shift_xy: torch.Tensor


def _crop(image, margin, dy=0, dx=0):
    height, width = image.shape[-2:]
    return image[..., margin + dy:height - margin + dy, margin + dx:width - margin + dx]


def _normalize_structure(image):
    flattened = image.flatten(start_dim=-3)
    centered = flattened - flattened.mean(dim=-1, keepdim=True)
    return F.normalize(centered, dim=-1, eps=1e-6)


@torch.no_grad()
def prepare_spatial_dab_target(he, reference, reference_dab, cfg, marker):
    """Choose one H&E-to-IHC translation per crop before scoring any output."""
    with torch.autocast(he.device.type, enabled=False):
        dab = F.avg_pool2d(reference_dab.float(), _STRIDE)
        margin = cfg.dab_alignment_max_shift // _STRIDE
        if he.shape != reference.shape or min(dab.shape[-2:]) <= 2 * margin:
            raise ValueError("Spatial DAB needs paired images with a nonempty common crop")
        if margin:
            def structure(rgb, domain):
                h = F.avg_pool2d(hematoxylin_map(rgb, cfg, domain), _STRIDE)
                return h - F.avg_pool2d(h, 5, stride=1, padding=2, count_include_pad=False)

            source = _normalize_structure(_crop(structure(he, "HE"), margin))
            target = structure(reference, "IHC")
            # Put the smallest displacement first so uninformative ties select zero.
            offsets = sorted(
                ((dy, dx) for dy in range(-margin, margin + 1)
                 for dx in range(-margin, margin + 1)),
                key=lambda shift: shift[0] ** 2 + shift[1] ** 2,
            )
            windows = torch.stack([_crop(target, margin, dy, dx) for dy, dx in offsets], dim=1)
            correlation = (_normalize_structure(windows) * source[:, None]).sum(dim=-1)
            selected = torch.as_tensor(offsets, device=he.device)[correlation.argmax(dim=1)]
            # Gather just the chosen DAB crop. No padding enters the spatial loss.
            height, width = dab.shape[-2:]
            rows = torch.arange(margin, height - margin, device=he.device)
            cols = torch.arange(margin, width - margin, device=he.device)
            rows = rows[None, :, None] + selected[:, 0, None, None]
            cols = cols[None, None, :] + selected[:, 1, None, None]
            batch = torch.arange(dab.shape[0], device=he.device)[:, None, None]
            dab = dab[batch, 0, rows, cols][:, None]
            shift_xy = selected.flip(-1) * _STRIDE
        else:
            shift_xy = torch.zeros((dab.shape[0], 2), device=he.device, dtype=torch.long)

        scale = dab.new_tensor(list(cfg.markers.values()))[marker].view(-1, 1, 1, 1)
        positive = ((dab - scale) / 0.05).sigmoid()
        negative = 1 - positive
        axes = (-2, -1)
        weights = (positive / positive.sum(dim=axes, keepdim=True).clamp_min(1e-8)
                   + negative / negative.sum(dim=axes, keepdim=True).clamp_min(1e-8))
        weights = weights / weights.sum(dim=axes, keepdim=True).clamp_min(1e-8)
        return SpatialDABTarget(dab, weights, scale, margin, shift_xy)


def spatial_dab_error(predicted_dab, target):
    """Return a per-image balanced Huber error in marker OD units."""
    with torch.autocast(predicted_dab.device.type, enabled=False):
        predicted = _crop(F.avg_pool2d(predicted_dab.float(), _STRIDE), target.margin)
        residual = (predicted - target.dab) / target.scale
        error = F.smooth_l1_loss(residual, torch.zeros_like(residual), reduction="none")
        return (error * target.weights).flatten(1).sum(1)
