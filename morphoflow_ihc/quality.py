"""Opt-in sampling, stain and structure controls for RGB flow."""

import math

import torch
from torch import nn
import torch.nn.functional as F
from torchcfm.models.unet.unet import Downsample, QKVAttentionLegacy, Upsample

from .morphology import hematoxylin_map


class BoundedInferenceAttention(QKVAttentionLegacy):
    """Keep global attention while computing large inference queries in blocks."""

    def forward(self, qkv):
        batch, width, tokens = qkv.shape
        if torch.is_grad_enabled() or tokens <= 4096:
            return super().forward(qkv)
        channels = width // (3 * self.n_heads)
        q, k, v = qkv.reshape(batch * self.n_heads, 3 * channels, tokens).split(channels, dim=1)
        scale = channels ** -0.25
        k = k * scale
        result = torch.empty_like(q)
        for start in range(0, tokens, 256):
            stop = min(start + 256, tokens)
            scores = torch.einsum("bct,bcs->bts", q[:, :, start:stop] * scale, k)
            weights = scores.float().softmax(dim=-1).to(scores.dtype)
            result[:, :, start:stop] = torch.einsum("bts,bcs->bct", weights, v)
        return result.reshape(batch, -1, tokens)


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


def stain_basis(cfg):
    """Full color basis with unit H, DAB and orthogonal residual directions."""
    h = F.normalize(torch.tensor(cfg.stain_h, dtype=torch.float32), dim=0)
    dab = F.normalize(torch.tensor(cfg.stain_d, dtype=torch.float32), dim=0)
    residual = F.normalize(torch.linalg.cross(h, dab), dim=0)
    return torch.stack((h, dab, residual), dim=1)


def encode_stain_state(image, inverse_basis):
    """Map normalized RGB to signed optical-density coefficients."""
    with torch.autocast(image.device.type, enabled=False):
        rgb = (image.float() + 1) / 2
        density = -torch.log((rgb * 255 + 1) / 256)
        return torch.einsum("ij,bjhw->bihw", inverse_basis.float(), density)


class _InwardDensityClamp(torch.autograd.Function):
    """Keep hard clipping in the forward pass and permit inward updates outside gamut."""

    @staticmethod
    def forward(ctx, density, upper):
        ctx.save_for_backward(density <= 0, density >= upper)
        return density.clamp(0, upper)

    @staticmethod
    def backward(ctx, gradient):
        below, above = ctx.saved_tensors
        points_outward = (below & (gradient > 0)) | (above & (gradient < 0))
        return gradient.masked_fill(points_outward, 0), None


def decode_stain_state(state, basis, *, inward_gradient=False):
    """Render the integrated state as bounded RGB, keeping colors in gamut."""
    with torch.autocast(state.device.type, enabled=False):
        density = torch.einsum("ij,bjhw->bihw", basis.float(), state.float())
        upper = math.log(256)
        density = (_InwardDensityClamp.apply(density, upper)
                   if inward_gradient and density.requires_grad else density.clamp(0, upper))
        return ((256 * torch.exp(-density) - 1) / 255 * 2 - 1).clamp(-1, 1)


def hematoxylin_edges(he, generated, reference, cfg, size):
    """Aligned, signed edge descriptors at the PatchNCE feature resolution."""
    with torch.autocast(he.device.type, enabled=False):
        with torch.no_grad():
            source = hematoxylin_map(he, cfg, "HE")
            reference_h = source if reference is None else hematoxylin_map(reference, cfg, "IHC")
            source_scale = source.mean(dim=(-2, -1), keepdim=True).clamp_min(0.05)
            reference_scale = reference_h.mean(dim=(-2, -1), keepdim=True).clamp_min(0.05)
            source_edges = _edge_features(source / source_scale, size)
        estimate = hematoxylin_map(generated, cfg, "IHC")
        return source_edges, _edge_features(estimate / reference_scale, size)


def _edge_features(hematoxylin, size):
    smooth = F.avg_pool2d(hematoxylin, 3, stride=1, padding=1, count_include_pad=False)
    dx = F.pad(smooth.diff(dim=-1), (0, 1))
    dy = F.pad(smooth.diff(dim=-2), (0, 0, 0, 1))
    # A constant coordinate preserves information about edge magnitude under
    # cosine normalization. Pool absolute derivatives as well to retain edges
    # of opposing sign inside the same feature cell.
    descriptor = torch.cat((torch.ones_like(smooth), dx, dy, dx.abs(), dy.abs()), dim=1)
    return F.adaptive_avg_pool2d(descriptor, size)
