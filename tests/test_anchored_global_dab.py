from dataclasses import replace
from pathlib import Path

import pytest
import torch

from morphoflow_ihc.anchored import anchored_depth_update
from morphoflow_ihc.config import read_config
from morphoflow_ihc.engine import flow_optimizers, flow_update
from morphoflow_ihc.model import StainFlow, endpoint_tissue_dab_mass_loss

CONFIG = Path(__file__).resolve().parents[1] / "configs/mist_her2_local_depth_global_mass_pilot.json"


def test_global_cannot_cancel_protected_local():
    c = torch.tensor([1., 0., 0.], dtype=torch.float64)
    local = torch.tensor([0., 2., 0.], dtype=torch.float64)
    global_dab = torch.tensor([-10., -40., 1.], dtype=torch.float64)
    aux = torch.tensor([-5., -8., -9.], dtype=torch.float64)
    update, stats = anchored_depth_update(c, local, global_dab, aux)
    assert torch.dot(c, update - c) >= -1e-12
    assert torch.dot(local, update - c) >= -1e-12
    assert (update - c).norm() <= c.norm() + 1e-12
    assert stats["global_dab_retained_grad_norm"] <= c.norm() + 1e-12
    assert 0. <= stats["global_dab_retention_fraction"] <= 1.
    assert 0. <= stats["spatial_retention_fraction"] <= 1.
    assert -1. <= stats["cfm_correction_cosine"] <= 1.


@pytest.mark.parametrize("scale", [1e-8, 1., 1e8])
def test_gradient_constraints_with_large_global(scale):
    torch.manual_seed(7)
    c, local, glob, aux = [torch.randn(50, dtype=torch.float64) for _ in range(4)]
    update, _ = anchored_depth_update(c, local, glob * scale, aux)
    assert c @ (update - c) >= -1e-10
    assert (update - c).norm() <= c.norm() + 1e-10


def test_empty_masks_and_different_areas():
    pred = torch.ones(2, 1, 8, 8, requires_grad=True)
    ref = torch.ones_like(pred) * 2
    pm = torch.zeros_like(pred, dtype=torch.bool)
    rm = torch.ones_like(pm)
    pm[0, :, :2] = True
    loss = endpoint_tissue_dab_mass_loss(pred, ref, pm, rm, torch.tensor([.35, .35]))
    grad, = torch.autograd.grad(loss, pred)
    assert torch.isfinite(loss) and grad[0].abs().sum() > 0
    assert grad[1].abs().sum() == 0
    assert grad[0, :, 2:].abs().sum() == 0


def test_reject_duplicate_legacy_mass():
    with pytest.raises(ValueError, match="Legacy DAB"):
        replace(read_config(CONFIG), flow_dab_mass_weight=1.)


def test_joint_update_with_separate_global_gradient():
    cfg = replace(read_config(CONFIG), crop=32, context=16, overlap=8, region=8,
                  reward_region=16, channel_mult=(1, 1), flow_region=8,
                  dab_alignment_max_shift=4, dab_alignment_tile_size=32)
    torch.manual_seed(9)
    model = StainFlow(cfg)
    opt, critic_opt = flow_optimizers(model)
    image = torch.rand(1, 3, 32, 32) * 1.4 - 1
    he = torch.rand_like(image) * 1.4 - 1
    stats = flow_update(model, opt, critic_opt, image, he, torch.tensor([0]), amp="fp32")
    assert stats["generator_update_skipped"] == 0
    assert stats["critic_update_skipped"] == 0
    assert "global_dab_grad_norm" in stats and "dab_global_valid_fraction" in stats
    assert "global_dab_retention_fraction" in stats and "spatial_retention_fraction" in stats
    assert "cfm_correction_cosine" in stats and "dab_tissue_fraction_abs_diff" in stats


def test_large_auxiliary_cannot_starve_local_or_global_dab():
    c = torch.tensor([1., 0., 0., 0.], dtype=torch.float64)
    local = torch.tensor([0., 50., 0., 0.], dtype=torch.float64)
    global_dab = torch.tensor([0., 0., 20., 0.], dtype=torch.float64)
    aux = torch.tensor([0., 0., 0., 1e6], dtype=torch.float64)
    update, stats = anchored_depth_update(c, local, global_dab, aux)
    assert (update - c).norm() <= c.norm() + 1e-12
    # Each orthogonal capped component should retain 1/sqrt(3) of the CFM budget.
    expected = 1.0 / (3.0 ** 0.5)
    assert stats["spatial_retained_grad_norm"].item() == pytest.approx(expected, rel=1e-6)
    assert stats["global_dab_retained_grad_norm"].item() == pytest.approx(expected, rel=1e-6)


def test_anchor_budget_floor_prevents_late_epoch_cfm_shrinkage_starvation():
    from morphoflow_ihc.anchored import anchored_update

    # Simulate late epoch where CFM norm shrinks to 0.25 while DAB & aux remain large.
    c = torch.tensor([0.25, 0.0, 0.0], dtype=torch.float64)
    dab = torch.tensor([-5.0, 25.0, 0.0], dtype=torch.float64)
    aux = torch.tensor([-3.0, -4.0, 30.0], dtype=torch.float64)
    update, stats = anchored_update(c, dab, aux, budget_scale=2.0, budget_floor=2.0)
    assert stats["cfm_correction_dot"].item() >= -1e-12
    assert stats["non_cfm_grad_norm"].item() == pytest.approx(2.0, rel=1e-6)
    # DAB retains 2.0 / sqrt(2) ~= 1.414 instead of starving at 0.25 / sqrt(2) ~= 0.177.
    assert stats["spatial_retained_grad_norm"].item() == pytest.approx(2.0 / (2.0 ** 0.5), rel=1e-6)


