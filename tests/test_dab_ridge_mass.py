from dataclasses import replace
from pathlib import Path

import pytest
import torch

from morphoflow_ihc.config import Config, read_config
from morphoflow_ihc.spatial_dab import (
    _mass_distance_map, _mass_grids, _mass_levels, prepare_spatial_dab_target,
    spatial_dab_error, spatial_dab_error_map,
)


def test_mass_penalizes_both_understaining_and_overstaining():
    target = torch.full((2, 1, 64, 64), 0.8)
    levels = _mass_levels(target)
    exact = _mass_distance_map(target, levels)
    assert exact.max() == 0
    weak = (target * 0.25).requires_grad_()
    strong = (target * 1.75).requires_grad_()
    under = _mass_distance_map(weak, levels).flatten(1).sum(1).mean()
    over = _mass_distance_map(strong, levels).flatten(1).sum(1).mean()
    assert under > 0 and over > 0
    under.backward()
    over.backward()
    assert torch.isfinite(weak.grad).all() and weak.grad.sum() < 0
    assert torch.isfinite(strong.grad).all() and strong.grad.sum() > 0


def test_mass_zero_and_odd_geometry_have_finite_gradients():
    target = torch.zeros(1, 1, 17, 23)
    pred = torch.full_like(target, 0.4, requires_grad=True)
    result = _mass_distance_map(pred, _mass_levels(target))
    assert result.shape == target.shape and result.min() >= 0
    result.sum().backward()
    assert torch.isfinite(pred.grad).all() and pred.grad.sum() > 0
    assert len(_mass_grids(4, 4)) == 1


def test_mass_spatial_map_preserves_multiscale_mean():
    torch.manual_seed(33)
    target, pred = (torch.rand(2, 1, 33, 47) for _ in range(2))
    levels = _mass_levels(target)
    result = _mass_distance_map(pred, levels).flatten(1).sum(1)
    distances = []
    for size, ref in zip(_mass_grids(33, 47), levels):
        delta = torch.log1p(torch.nn.functional.adaptive_avg_pool2d(pred, size) / 0.1) - ref
        distances.append((delta.square() / (torch.sqrt(1 + delta.square()) + 1)).flatten(1).mean(1))
    torch.testing.assert_close(result, torch.stack(distances).mean(0))


def test_mass_profile_is_opt_in_and_target_reused():
    root = Path(__file__).resolve().parents[1] / "configs"
    base = read_config(root / "mist_her2_spatial_dab_ridge_pilot.json")
    cfg = read_config(root / "mist_her2_spatial_dab_ridge_mass_pilot.json")
    assert cfg == replace(base, spatial_dab_metric="od_ridge_mass")
    cfg = replace(cfg, crop=32, region=8, reward_region=16, flow_region=16, context=16,
                  overlap=8, channel_mult=(1, 1), dab_alignment_max_shift=4,
                  dab_alignment_tile_size=32)
    torch.manual_seed(42)
    he, ref = (torch.rand(1, 3, 32, 32) * 2 - 1 for _ in range(2))
    dab = torch.rand(1, 1, 32, 32)
    target = prepare_spatial_dab_target(he, ref, dab, cfg, torch.zeros(1, dtype=torch.long))
    assert target.mass_targets is not None
    exact = target.dab.repeat_interleave(2, -2).repeat_interleave(2, -1)
    assert spatial_dab_error(exact, target).max() == 0
    prediction = (dab * 0.5).requires_grad_()
    error_map = spatial_dab_error_map(prediction, target)
    torch.testing.assert_close(error_map.flatten(1).sum(1), spatial_dab_error(prediction, target))
    error_map.sum().backward()
    assert torch.isfinite(prediction.grad).all() and prediction.grad.abs().sum() > 0
