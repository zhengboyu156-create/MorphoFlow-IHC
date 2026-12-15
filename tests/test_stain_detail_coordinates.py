from dataclasses import replace
from pathlib import Path

import pytest
import torch
import torch.nn.functional as F

from morphoflow_ihc.config import read_config
from morphoflow_ihc.model import (
    phase_regional_centered_detail_mse, phase_regional_od_stain_detail_mse, StainFlow,
)
from morphoflow_ihc.quality import stain_basis


def test_dab_weights_do_not_reweight_hematoxylin_or_residual_coefficients():
    cfg = read_config(Path(__file__).resolve().parents[1] / "configs/mist_her2_spatial_dab_stain_detail.json")
    basis = stain_basis(cfg)
    torch.manual_seed(42)
    error = torch.zeros(1, 3, 16, 16)
    error[:, 0] = torch.randn(1, 16, 16)
    error[:, 2] = torch.randn(1, 16, 16)
    target = torch.zeros_like(error)
    positive = target.clone()
    positive[:, 1, :4, :4] = 1
    scale = torch.tensor([0.35])
    loss = lambda endpoint: phase_regional_od_stain_detail_mse(
        error, target, endpoint, basis, 8, 2, scale)
    torch.testing.assert_close(loss(target), loss(positive))
    error[:, 1] = torch.randn(1, 16, 16)
    assert not torch.isclose(loss(target), loss(positive))


def test_weighted_centering_uses_weighted_window_means():
    error = torch.tensor([[[[0., 1., 2., 3.], [2., 0., 1., 4.],
                            [1., 2., 4., 1.], [0., 3., 1., 2.]]]], requires_grad=True)
    weights = torch.tensor([[[[1., 2., 3., 4.], [2., 1., 4., 2.],
                              [3., 1., 2., 1.], [2., 4., 1., 3.]]]])
    expected = []
    for top, left in ((0, 0), (0, 2), (2, 0), (2, 2)):
        pad = (left, (-4-left) % 4, top, (-4-top) % 4)
        x, w = F.pad(error, pad), F.pad(weights, pad)
        for y in range(0, x.shape[-2], 4):
            for z in range(0, x.shape[-1], 4):
                xx, ww = x[..., y:y+4, z:z+4], w[..., y:y+4, z:z+4]
                mean = (xx * ww).sum() / ww.sum().clamp_min(1e-8)
                expected.append(((xx - mean).square() * ww).sum())
    expected = torch.stack(expected).sum() / (4 * weights.sum())
    actual = phase_regional_centered_detail_mse(error, weights, 4, 1, weighted_center=True)
    torch.testing.assert_close(actual, expected)
    actual.backward()
    assert torch.isfinite(error.grad).all()


def test_stain_detail_profile_is_opt_in_and_bridge_runs():
    configs = Path(__file__).resolve().parents[1] / "configs"
    previous = read_config(configs / "mist_her2_spatial_dab_separate_gradients.json")
    candidate = read_config(configs / "mist_her2_spatial_dab_stain_detail.json")
    assert candidate == replace(previous, flow_objective="phase_regional_od_stain_detail")
    cfg = replace(candidate, crop=32, region=8, context=16, overlap=8, reward_region=16,
                  flow_region=8, channel_mult=(1, 1), dab_alignment_max_shift=4)
    model = StainFlow(cfg)
    he = torch.rand(1, 3, 32, 32) * 2 - 1
    loss, _, _ = model.bridge_loss(torch.rand_like(he) * 2 - 1, he, torch.zeros(1, dtype=torch.long))
    loss.backward()
    assert torch.isfinite(loss)
    assert any(p.grad is not None and torch.isfinite(p.grad).all() for p in model.net.parameters())
