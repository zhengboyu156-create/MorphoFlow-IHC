"""Opt-in sampling, stain and structure controls for RGB flow."""

import torch
from torch import nn
import torch.nn.functional as F
from torchcfm.models.unet.unet import Downsample, Upsample

from .morphology import hematoxylin_map
from .trajectory import regional_average


class AntialiasedDownsample(nn.Module):
    """Average each 2-by-2 cell before applying the learned convolution."""

    def __init__(self, layer):
        super().__init__()
        self.use_conv = layer.use_conv
        self.op = layer.op
        if self.use_conv:
            self.op.stride = (1, 1)

    def forward(self, image):
        image = F.avg_pool2d(image, kernel_size=2, stride=2)
        return self.op(image) if self.use_conv else image


class BilinearUpsample(nn.Module):
    """Upsample on the same half-pixel grid as the averaging downsampler."""

    def __init__(self, layer):
        super().__init__()
        self.conv = layer.conv if layer.use_conv else None

    def forward(self, image):
        image = F.interpolate(image, scale_factor=2, mode="bilinear", align_corners=False)
        return self.conv(image) if self.conv is not None else image


def antialias_unet(unet):
    """Replace the 2D TorchCFM resamplers, preserving convolution weights and keys."""
    for parent in tuple(unet.modules()):
        for name, child in parent.named_children():
            if isinstance(child, Downsample):
                setattr(parent, name, AntialiasedDownsample(child))
            elif isinstance(child, Upsample):
                setattr(parent, name, BilinearUpsample(child))


def ihc_stain_amounts(image, cfg):
    """Smooth nonnegative H and DAB optical-density estimates for supervision."""
    with torch.autocast(image.device.type, enabled=False):
        rgb = ((image.float() + 1) / 2).clamp(0, 1)
        od = -torch.log((rgb * 255 + 1) / 256)
        basis = F.normalize(od.new_tensor((cfg.stain_h, cfg.stain_d)), dim=1)
        projections = torch.einsum("ci,bihw->bchw", basis, od)
        cosine = torch.dot(basis[0], basis[1])
        signed = (projections - cosine * projections.flip(1)) / (1 - cosine.square())
        # A smooth positive part keeps a gradient at zero stain concentration.
        return 0.5 * (signed + torch.sqrt(signed.square() + 0.05 ** 2))


def regional_stain_loss(generated, reference, marker, cfg):
    """Match endpoint H/DAB amounts in shifted windows of paired serial sections."""
    estimate = ihc_stain_amounts(generated, cfg)
    with torch.no_grad():
        target = ihc_stain_amounts(reference, cfg)
    scale = estimate.new_tensor(tuple(cfg.markers.values()))[marker].view(-1, 1, 1, 1)
    counts = regional_average(torch.ones_like(estimate[:1, :1]), cfg.flow_region)
    # Equal-area weighting keeps partially padded windows from distorting totals.
    totals = regional_average((estimate - target) / scale, cfg.flow_region)
    losses = []
    for count, total in zip(counts, totals):
        error = total / count.clamp_min(1e-8)
        robust = F.smooth_l1_loss(error, torch.zeros_like(error), reduction="none")
        losses.append((robust * count).sum() / (count.sum() * error.shape[0] * error.shape[1]))
    return torch.stack(losses).mean()


def structure_edge_loss(he, generated, reference, cfg):
    """Match signed H&E/output hematoxylin gradients on the input coordinate grid."""
    with torch.no_grad():
        source = hematoxylin_map(he, cfg, "HE")
        reference_h = hematoxylin_map(reference, cfg, "IHC")
        source_scale = source.mean(dim=(-1, -2), keepdim=True).clamp_min(0.05)
        reference_scale = reference_h.mean(dim=(-1, -2), keepdim=True).clamp_min(0.05)
    estimate = hematoxylin_map(generated, cfg, "IHC")
    # Normalize with observed stain levels, allowing different H&E and IHC
    # contrast scales without letting the estimate normalize away lost edges.
    source = F.avg_pool2d(source / source_scale, 3, stride=1, padding=1, count_include_pad=False)
    estimate = F.avg_pool2d(estimate / reference_scale, 3, stride=1, padding=1, count_include_pad=False)
    return sum(F.smooth_l1_loss(estimate.diff(dim=axis), source.diff(dim=axis), beta=0.1)
               for axis in (-2, -1)) / 2
