"""Opt-in sampling, stain and structure controls for RGB flow."""

import math

import torch
from torch import nn
import torch.nn.functional as F
from torch.nn.attention import SDPBackend, sdpa_kernel
from torchcfm.models.unet.unet import Downsample, QKVAttentionLegacy, Upsample

from .fixed import lowpass_filters
from .morphology import hematoxylin_map


def _chunked_math_sdpa(q, k, v, query_chunk=256):
    """Compute exact scaled dot-product attention with bounded score blocks."""
    if q.ndim != 4 or k.ndim != 4 or v.ndim != 4:
        raise ValueError("Attention query, key and value tensors must be BHLD")
    if q.shape[:2] != k.shape[:2] or k.shape != v.shape or q.shape[-1] != k.shape[-1]:
        raise ValueError("Attention query, key and value shapes are incompatible")
    if query_chunk < 1:
        raise ValueError("Attention query chunk must be positive")
    outputs = []
    with sdpa_kernel(SDPBackend.MATH):
        for start in range(0, q.shape[-2], query_chunk):
            stop = min(start + query_chunk, q.shape[-2])
            outputs.append(F.scaled_dot_product_attention(q[..., start:stop, :], k, v))
    return torch.cat(outputs, dim=-2)


class BoundedInferenceAttention(QKVAttentionLegacy):
    """Keep global attention with fused training and blockwise inference."""

    def forward(self, qkv):
        batch, width, tokens = qkv.shape
        channels = width // (3 * self.n_heads)
        if torch.is_grad_enabled() and tokens >= 4096:
            # Fused attention avoids retaining a full score matrix for each
            # generator solver step when the backend supports this kernel.
            packed = qkv.reshape(batch, self.n_heads, 3, channels, tokens)
            q, k, v = packed.permute(2, 0, 1, 4, 3).contiguous().unbind()
            # PyTorch's Windows build may dispatch FP32 SDPA to its efficient
            # CUDA backward, which can return NaNs on high-magnitude training
            # activations. Chunked math SDPA keeps the same attention equation
            # while bounding the score matrix and avoiding that backend.
            if q.dtype == torch.float32:
                values = _chunked_math_sdpa(q, k, v)
            else:
                values = F.scaled_dot_product_attention(q, k, v)
            return values.transpose(-2, -1).reshape(batch, -1, tokens)
        if tokens <= 4096:
            return super().forward(qkv)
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


def lowpass_downsample(image):
    """Low-pass each feature map before decimating on the legacy half-pixel grid.

    The separable 3-tap binomial filter suppresses frequencies above the
    stride-2 Nyquist limit more strongly than a 2-tap box filter. The final
    2x2 average preserves the half-pixel sampling phase used by old checkpoints.
    """
    if image.ndim != 4 or min(image.shape[-2:]) < 3:
        raise ValueError("Antialiased downsampling expects BCHW input at least 3x3")
    channels = image.shape[1]
    row, column = lowpass_filters(image.device, image.dtype, channels)
    horizontal = F.conv2d(
        F.pad(image, (1, 1, 0, 0), mode="reflect"),
        row, groups=channels,
    )
    filtered = F.conv2d(
        F.pad(horizontal, (0, 0, 1, 1), mode="reflect"),
        column, groups=channels,
    )
    return F.avg_pool2d(filtered, kernel_size=2, stride=2)


class AntialiasedDownsample(nn.Module):
    """Apply the configured fixed low-pass before the learned downsample conv."""

    def __init__(self, layer, filter_kind="box"):
        super().__init__()
        if filter_kind not in {"box", "binomial3"}:
            raise ValueError("filter_kind must be box or binomial3")
        self.filter_kind = filter_kind
        self.use_conv = layer.use_conv
        self.op = layer.op
        if self.use_conv:
            self.op.stride = (1, 1)

    def forward(self, image):
        image = (lowpass_downsample(image) if self.filter_kind == "binomial3"
                 else F.avg_pool2d(image, kernel_size=2, stride=2))
        return self.op(image) if self.use_conv else image


class BilinearUpsample(nn.Module):
    """Upsample on the same half-pixel grid as the averaging downsampler."""

    def __init__(self, layer):
        super().__init__()
        self.conv = layer.conv if layer.use_conv else None

    def forward(self, image):
        image = F.interpolate(image, scale_factor=2, mode="bilinear", align_corners=False)
        return self.conv(image) if self.conv is not None else image


def antialias_unet(unet, filter_kind="box"):
    """Replace the 2D TorchCFM resamplers, preserving weights and old defaults."""
    for parent in tuple(unet.modules()):
        for name, child in parent.named_children():
            if isinstance(child, Downsample):
                setattr(parent, name, AntialiasedDownsample(child, filter_kind))
            elif isinstance(child, Upsample):
                setattr(parent, name, BilinearUpsample(child))


def reflect_pad_3x3(module):
    """Use reflected image context for padded 3x3 convolutions without new weights."""
    for layer in module.modules():
        if (isinstance(layer, nn.Conv2d) and tuple(layer.kernel_size) == (3, 3)
                and tuple(layer.padding) == (1, 1)):
            layer.padding_mode = "reflect"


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


def project_stain_palette(state, basis):
    """Fit the H/DAB cone, then scale excessive density without shifting hue."""
    with torch.autocast(state.device.type, enabled=False):
        h, dab, residual = state.float().split(1, dim=1)
        palette = basis[:, :2].float()
        cosine = torch.dot(palette[:, 0], palette[:, 1])
        # Unit basis vectors make the closest single-stain fit their positive
        # dot product. The larger dot product yields the smaller OD residual.
        h_axis = (h + cosine * dab).clamp_min(0)
        dab_axis = (dab + cosine * h).clamp_min(0)
        use_h = h_axis >= dab_axis
        outside = (h < 0) | (dab < 0)
        zeros = torch.zeros_like(residual)
        h = torch.where(outside, torch.where(use_h, h_axis, zeros), h)
        dab = torch.where(outside, torch.where(use_h, zeros, dab_axis), dab)
        pair = torch.cat((h, dab), dim=1)
        peak = torch.einsum("ij,bjhw->bihw", palette, pair).amax(dim=1, keepdim=True)
        scale = ((math.log(256) - 1e-5) / peak.clamp_min(1e-6)).clamp(max=1)
        return torch.cat((scale * pair, zeros), dim=1)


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


def clamp_optical_density(density, upper, *, inward_gradient=False):
    if inward_gradient and density.requires_grad:
        return _InwardDensityClamp.apply(density, upper)
    return density.clamp(0, upper)


def decode_stain_state(state, basis, *, inward_gradient=False):
    """Render the integrated state as bounded RGB, keeping colors in gamut."""
    with torch.autocast(state.device.type, enabled=False):
        density = torch.einsum("ij,bjhw->bihw", basis.float(), state.float())
        density = clamp_optical_density(density, math.log(256), inward_gradient=inward_gradient)
        rgb = (256 * torch.exp(-density) - 1) / 255 * 2 - 1
        if inward_gradient and rgb.requires_grad:
            return rgb + (rgb.clamp(-1, 1) - rgb).detach()
        return rgb.clamp(-1, 1)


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
