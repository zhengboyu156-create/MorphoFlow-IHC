"""Stain-neutral dense morphology features without explicit segmentation.

The local encoder follows the residual BasicBlock and top-down FPN design used
by torchvision.  It is implemented locally so the training core does not need
torchvision operators.  See docs/UPSTREAM.md for the pinned public reference.
"""

from __future__ import annotations

import math

import torch
from torch import nn
import torch.nn.functional as F

from .fixed import fixed_like


def _unit(image: torch.Tensor, values) -> torch.Tensor:
    vector = fixed_like(image, values)
    return F.normalize(vector, dim=0)


def _norm(channels: int) -> nn.GroupNorm:
    return nn.GroupNorm(math.gcd(8, channels), channels)


@torch.no_grad()
def _macenko_he_vectors(
    od_chw: torch.Tensor,
    h_prior: torch.Tensor,
    e_prior: torch.Tensor,
    *,
    min_od: float = 0.15,
    quantile: float = 0.05,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Estimate per-image (H, E) unit OD stain vectors via Macenko SVD.

    Center- and marker-agnostic: adapts to any H&E scanner/reagent spectrum
    without hardcoded dataset stain vectors, and falls back safely on empty or
    single-stain crops (e.g. pure pink stroma or pure dense nuclei).
    """
    pts = od_chw.permute(1, 2, 0).reshape(-1, 3)
    if pts.shape[0] > 65536:
        pts = pts[::max(1, pts.shape[0] // 65536)]
    pts = pts[pts.amax(dim=-1) >= min_od]
    if pts.shape[0] < 64:
        return h_prior, e_prior
    # Use the uncentered second-moment matrix: in Beer-Lambert OD space, pure
    # 2-stain mixtures span a 2D plane through the origin (0, 0, 0). Centering
    # collapses rank to 1 on low-variance two-tone crops.
    gram = (pts.T @ pts) / max(1, pts.shape[0])
    if not torch.isfinite(gram).all():
        return h_prior, e_prior
    eigvals, eigvecs = torch.linalg.eigh(gram)
    diff = h_prior - e_prior
    if float(eigvals[1]) > 1e-8:
        v1 = eigvecs[:, 2]
        v2 = eigvecs[:, 1]
        if float(v1.sum()) < 0:
            v1 = -v1
        phi = torch.atan2(pts @ v2, pts @ v1)
        lo = torch.quantile(phi, quantile)
        hi = torch.quantile(phi, 1.0 - quantile)
        w1 = torch.cos(lo) * v1 + torch.sin(lo) * v2
        w2 = torch.cos(hi) * v1 + torch.sin(hi) * v2
        if float(w1.sum()) < 0:
            w1 = -w1
        if float(w2.sum()) < 0:
            w2 = -w2
        w1 = w1.clamp_min(0)
        w2 = w2.clamp_min(0)
        if float(w1.norm()) > 1e-6 and float(w2.norm()) > 1e-6:
            w1 = F.normalize(w1, dim=0)
            w2 = F.normalize(w2, dim=0)
            h_cand, e_cand = (w1, w2) if float(torch.dot(w1, diff)) >= float(torch.dot(w2, diff)) else (w2, w1)
            cos_he = float(torch.dot(h_cand, e_cand))
            if (cos_he < 0.992
                    and float(torch.dot(h_cand, h_prior)) > 0.75
                    and float(torch.dot(e_cand, e_prior)) > 0.60):
                return h_cand, e_cand
    # Single-stain or near-collinear crop fallback: eosin absorbs much more
    # strongly in green than red (G/R > 1.35), whereas hematoxylin has G/R ~ 1.0-1.15.
    # For pure pink/magenta stroma crops, cancel along the crop's mean OD vector.
    m_vec = pts.mean(dim=0).clamp_min(0)
    if float(m_vec.norm()) > 1e-6:
        m_vec = F.normalize(m_vec, dim=0)
        if float(m_vec[1]) > 1.35 * float(m_vec[0]) and float(torch.dot(h_prior, m_vec)) < 0.985:
            return h_prior, m_vec
    return h_prior, e_prior


def hematoxylin_map(image: torch.Tensor, cfg, domain: str) -> torch.Tensor:
    """Differentiably estimate hematoxylin while cancelling the other dye.

    ``domain`` selects eosin for H&E and DAB for IHC.  DAB concentration is not
    returned and therefore cannot enter morphology matching through this API.
    When ``cfg.he_hematoxylin_mode == "macenko"`` and ``domain == "HE"``, stain
    vectors are estimated per image from the H&E optical-density cloud so pink
    eosin stroma cancels cleanly across centers and reagent formulations.
    """
    if domain not in {"HE", "IHC"}:
        raise ValueError(f"Unsupported morphology domain: {domain}")
    rgb = ((image.float() + 1) / 2).clamp(0, 1)
    optical_density = -torch.log((rgb * 255 + 1) / 256)
    with torch.autocast(image.device.type, enabled=False):
        h_prior = _unit(optical_density, cfg.stain_h)
        other_prior = _unit(optical_density, cfg.stain_e if domain == "HE" else cfg.stain_d)
        if domain == "HE" and getattr(cfg, "he_hematoxylin_mode", "fixed") == "macenko":
            maps = []
            for index in range(optical_density.shape[0]):
                h_vec, e_vec = _macenko_he_vectors(optical_density[index].detach(), h_prior, other_prior)
                projection = h_vec - torch.dot(h_vec, e_vec) * e_vec
                denominator = torch.dot(projection, h_vec).clamp_min(1e-4)
                maps.append(torch.einsum("c,chw->hw", projection, optical_density[index]).div(denominator).clamp_min(0))
            return torch.stack(maps, dim=0)[:, None]
        projection = h_prior - torch.dot(h_prior, other_prior) * other_prior
        denominator = torch.dot(projection, h_prior)
        return torch.einsum("c,bchw->bhw", projection, optical_density)[:, None].div(denominator).clamp_min(0)


def _hematoxylin_scale(image: torch.Tensor, h: torch.Tensor, cfg) -> torch.Tensor:
    if getattr(cfg, "morphology_norm_mode", "image_mean") != "tissue_quantile":
        return h.flatten(2).mean(-1, keepdim=True).clamp_min(1e-3)[:, :, None]
    with torch.autocast(image.device.type, enabled=False):
        rgb = ((image.float() + 1) / 2).clamp(0, 1)
        od = -torch.log((rgb * 255 + 1) / 256)
        tissue = od.amax(dim=1, keepdim=True) >= cfg.tissue_od
        scales = []
        for index in range(h.shape[0]):
            mask = tissue[index, 0]
            values = h[index, 0][mask] if mask.any() else h[index, 0].reshape(-1)
            # Subsample deterministically if very large so quantile stays fast on 1024px.
            if values.numel() > 65536:
                stride = max(1, values.numel() // 65536)
                values = values[::stride]
            scales.append(torch.quantile(values.float(), 0.75).clamp_min(1e-3))
        return torch.stack(scales).view(-1, 1, 1, 1)


def morphology_channels(image: torch.Tensor, cfg, domain: str) -> torch.Tensor:
    """Return H concentration, gradient magnitude and Laplacian channels."""
    h = hematoxylin_map(image, cfg, domain)
    sobel_x = fixed_like(h, ((-1, 0, 1), (-2, 0, 2), (-1, 0, 1)))[None, None] / 8
    sobel_y = sobel_x.transpose(-1, -2)
    laplace = fixed_like(h, ((0, 1, 0), (1, -4, 1), (0, 1, 0)))[None, None]
    padded = F.pad(h, (1, 1, 1, 1), mode="reflect")
    gx = F.conv2d(padded, sobel_x).float()
    gy = F.conv2d(padded, sobel_y).float()
    gradient = torch.sqrt(gx.square() + gy.square() + 1e-8)
    curvature = F.conv2d(padded, laplace).abs()
    scale = _hematoxylin_scale(image, h, cfg)
    return torch.cat((h / scale, gradient / scale, curvature / scale), dim=1).clamp(0, 8)


def morphology_weights(structure, target):
    local = F.adaptive_avg_pool2d(structure[:, :2], target)
    hematoxylin_level, edge_level = local[:, :1], local[:, 1:2]
    return torch.cat((hematoxylin_level, edge_level, -(hematoxylin_level + edge_level)), dim=1).softmax(1)


class BasicBlock(nn.Module):
    """Two 3x3 convolutions with a residual projection when shape changes."""

    def __init__(self, input_channels: int, output_channels: int, stride: int = 1):
        super().__init__()
        self.conv1 = nn.Conv2d(input_channels, output_channels, 3, stride=stride, padding=1, bias=False)
        self.norm1 = _norm(output_channels)
        self.conv2 = nn.Conv2d(output_channels, output_channels, 3, padding=1, bias=False)
        self.norm2 = _norm(output_channels)
        self.skip = (nn.Identity() if stride == 1 and input_channels == output_channels else
                     nn.Sequential(nn.Conv2d(input_channels, output_channels, 1, stride=stride, bias=False),
                                   _norm(output_channels)))

    def forward(self, image):
        residual = self.skip(image)
        image = F.silu(self.norm1(self.conv1(image)))
        return F.silu(self.norm2(self.conv2(image)) + residual)


class LocalMorphologyFPN(nn.Module):
    """High-resolution residual pyramid and heuristic morphology weights."""

    def __init__(self, width: int = 32, output_channels: int = 64):
        super().__init__()
        self.stem = nn.Sequential(nn.Conv2d(3, width, 3, padding=1, bias=False),
                                  _norm(width), nn.SiLU())
        self.stage1 = BasicBlock(width, width)
        self.stage2 = BasicBlock(width, width * 2, stride=2)
        self.stage3 = BasicBlock(width * 2, width * 4, stride=2)
        self.lateral = nn.ModuleList((nn.Conv2d(width, output_channels, 1),
                                      nn.Conv2d(width * 2, output_channels, 1),
                                      nn.Conv2d(width * 4, output_channels, 1)))
        self.smooth = nn.ModuleList(nn.Conv2d(output_channels, output_channels, 3, padding=1)
                                    for _ in range(3))
        self.fuse = nn.Sequential(nn.Conv2d(3 * output_channels, output_channels, 1, bias=False),
                                  _norm(output_channels), nn.SiLU())

    def forward(self, structure: torch.Tensor):
        c1 = self.stage1(self.stem(structure))
        c2 = self.stage2(c1)
        c3 = self.stage3(c2)
        p3 = self.lateral[2](c3)
        p2 = self.lateral[1](c2) + F.interpolate(p3, c2.shape[-2:], mode="bilinear", align_corners=False)
        p1 = self.lateral[0](c1) + F.interpolate(p2, c1.shape[-2:], mode="bilinear", align_corners=False)
        target = c3.shape[-2:]
        pyramid = [F.interpolate(layer(value), target, mode="bilinear", align_corners=False)
                   for layer, value in zip(self.smooth, (p1, p2, p3))]
        features = self.fuse(torch.cat(pyramid, dim=1))
        return features, morphology_weights(structure, target)
