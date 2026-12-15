from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

from morphoflow_ihc.config import Config, read_config
from morphoflow_ihc.spatial_dab import _structure_distance, spatial_dab_error


def target_for(dab, metric):
    return SimpleNamespace(
        dab=dab, weights=torch.ones_like(dab) / dab[0].numel(),
        confidence=torch.ones_like(dab), scale=torch.tensor(0.35).view(1, 1, 1, 1),
        metric=metric,
    )


def at_rgb_resolution(dab):
    return dab.repeat_interleave(2, -2).repeat_interleave(2, -1)


def test_od_structure_keeps_equal_absolute_depth_errors_at_high_od():
    low = torch.full((1, 1, 16, 16), 0.2)
    high = torch.full_like(low, 1.2)
    low_pred = at_rgb_resolution(low - 0.1).requires_grad_()
    high_pred = at_rgb_resolution(high - 0.1).requires_grad_()
    low_loss = spatial_dab_error(low_pred, target_for(low, "od_structure")).mean()
    high_loss = spatial_dab_error(high_pred, target_for(high, "od_structure")).mean()
    torch.testing.assert_close(low_loss, high_loss, rtol=1e-5, atol=1e-6)
    low_grad, = torch.autograd.grad(low_loss, low_pred)
    high_grad, = torch.autograd.grad(high_loss, high_pred)
    torch.testing.assert_close(low_grad, high_grad, rtol=1e-5, atol=1e-6)

    # The log profile compresses the same absolute error at high OD.
    log_low = spatial_dab_error(low_pred, target_for(low, "log_relative")).mean()
    log_high = spatial_dab_error(high_pred, target_for(high, "log_relative")).mean()
    assert log_high < log_low


def test_structure_distance_is_finite_at_zero_and_symmetric_under_transpose():
    error = torch.zeros(1, 1, 12, 16, requires_grad=True)
    distance = _structure_distance(error).mean()
    distance.backward()
    assert distance.item() == 0
    assert torch.isfinite(error.grad).all() and not error.grad.any()
    torch.manual_seed(22)
    error = torch.randn(1, 1, 12, 16, requires_grad=True)
    score = _structure_distance(error).mean()
    torch.testing.assert_close(score, _structure_distance(error.transpose(-1, -2)).mean())
    score.backward()
    assert torch.isfinite(error.grad).all()


def test_equal_mass_patterns_are_compared_by_location_and_structure():
    ring = torch.zeros(1, 1, 20, 20)
    ring[..., 4:16, 4:16] = 0.8
    ring[..., 7:13, 7:13] = 0
    stripe = torch.zeros_like(ring)
    stripe[..., 5:10, 2:18] = 0.8
    stripe[..., 10, 2:18] = 0.8
    stripe[..., 11, 2:14] = 0.8
    speckles = torch.zeros_like(ring)
    positions = torch.randperm(400, generator=torch.Generator().manual_seed(23))[:108]
    speckles.view(-1)[positions] = 0.8
    torch.testing.assert_close(ring.sum(), stripe.sum())
    torch.testing.assert_close(ring.sum(), speckles.sum())
    target = target_for(ring, "od_structure")
    exact = spatial_dab_error(at_rgb_resolution(ring), target)
    assert exact.item() == 0
    assert spatial_dab_error(at_rgb_resolution(stripe), target).item() > 0
    assert spatial_dab_error(at_rgb_resolution(speckles), target).item() > 0


def test_structure_profile_is_opt_in_and_preserves_outer_weights():
    root = Path(__file__).resolve().parents[1] / "configs"
    previous = read_config(root / "mist_her2_spatial_dab_centered.json")
    current = read_config(root / "mist_her2_spatial_dab_structure.json")
    assert previous.spatial_dab_metric == "log_relative"
    assert current == replace(previous, spatial_dab_metric="od_structure")
    assert current.nce_weight == current.adversarial_weight == 1
    assert current.flow_dab_spatial_weight == 0.125
    assert current.policy_dab_spatial_weight == 0.25
    with pytest.raises(ValueError, match="requires stain-space"):
        Config(flow_space="rgb", spatial_dab_metric="od_structure")
