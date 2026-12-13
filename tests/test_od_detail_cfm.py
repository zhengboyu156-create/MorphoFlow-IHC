from dataclasses import asdict
from pathlib import Path

import pytest
import torch

from morphoflow_ihc.config import Config, read_config
from morphoflow_ihc.model import (
    expression_balance_weights,
    phase_regional_od_detail_mse,
    phase_regional_od_expression_mse,
    phase_regional_od_unit_sum_mse,
    phase_regional_velocity_mse,
)
from morphoflow_ihc.quality import stain_basis


def test_od_detail_cfm_preserves_constant_color_error_after_projection():
    basis = stain_basis(Config(flow_space="stain"))
    target = torch.zeros(1, 3, 32, 32)
    prediction = torch.tensor([0.1, 0.3, -0.2]).view(1, 3, 1, 1).expand_as(target)
    expected = (basis @ prediction[0, :, 0, 0]).square().mean()
    with torch.autocast("cpu", dtype=torch.bfloat16):
        loss = phase_regional_od_detail_mse(prediction, target, basis, 16, 8)
    assert loss.dtype == torch.float32
    torch.testing.assert_close(loss, expected)


def test_od_detail_cfm_penalizes_stripes_that_cancel_inside_windows():
    rows = torch.where(torch.arange(64) % 16 < 8, -1.0, 1.0)
    cols = torch.where(torch.arange(80) % 16 < 8, -1.0, 1.0)
    # Under both window offsets this cancels except at padded corners.
    prediction = (rows[:, None] * cols).expand(1, 3, -1, -1).clone().requires_grad_()
    target = torch.zeros_like(prediction)
    base = phase_regional_velocity_mse(prediction, target, 16, 8)
    loss = phase_regional_od_detail_mse(prediction, target, torch.eye(3), 16, 8)
    assert base < 0.02
    torch.testing.assert_close(loss, 0.875 * base + 0.125 * prediction.square().mean())
    loss.backward()
    assert torch.all((prediction.grad * prediction)[..., 16:-16, 16:-16] > 0)


def test_unit_sum_od_cfm_adds_region_and_pixel_errors_without_mixing_coefficients():
    basis = stain_basis(Config(flow_space="stain"))
    torch.manual_seed(38)
    prediction = torch.randn(2, 3, 32, 40)
    target = torch.randn_like(prediction) * 0.4
    residual = torch.einsum("ij,bjhw->bihw", basis, prediction - target)
    regional = phase_regional_velocity_mse(residual, torch.zeros_like(residual), 16, 8)
    pixel = residual.square().mean()

    loss = phase_regional_od_unit_sum_mse(prediction, target, basis, 16, 8)

    torch.testing.assert_close(loss, regional + pixel)


def test_expression_balanced_od_cfm_keeps_one_objective_and_increases_strong_dab_credit():
    basis = torch.eye(3)
    endpoint = torch.zeros(1, 3, 32, 32)
    endpoint[:, 1:2, :, 16:] = 0.7
    endpoint[:, 1:2, :, :16] = 0.05
    prediction = torch.full_like(endpoint, 0.1, requires_grad=True)
    target_velocity = torch.zeros_like(endpoint)
    loss = phase_regional_od_expression_mse(
        prediction, target_velocity, endpoint, basis, 16, 8, torch.tensor([0.35])
    )
    expression_weights = expression_balance_weights(endpoint, torch.tensor([0.35]))
    expected = (
        phase_regional_velocity_mse(prediction, target_velocity, 16, 8)
        + ((prediction - target_velocity).square() * expression_weights).mean()
    )
    torch.testing.assert_close(loss, expected)
    loss.backward()
    low_credit = prediction.grad[:, 1:2, :, :16].abs().mean()
    high_credit = prediction.grad[:, 1:2, :, 16:].abs().mean()
    assert torch.isfinite(loss) and loss.item() > 0
    assert high_credit > low_credit * 1.15

    exact = phase_regional_od_expression_mse(
        target_velocity, target_velocity, endpoint, basis, 16, 8, torch.tensor([0.35])
    )
    torch.testing.assert_close(exact, torch.zeros_like(exact))


def test_od_detail_candidate_changes_only_cfm():
    configs = Path(__file__).resolve().parents[1] / "configs"
    base = asdict(read_config(configs / "mist_her2_formal_ppo1_dab_axis_pilot.json"))
    candidate = asdict(read_config(configs / "mist_her2_dab_axis_od_detail_cfm.json"))
    assert candidate == base | {"flow_objective": "phase_regional_od_detail"}
    with pytest.raises(ValueError, match="requires stain-space flow"):
        Config(flow_objective="phase_regional_od_detail")
    with pytest.raises(ValueError, match="requires stain-space flow"):
        Config(flow_objective="phase_regional_od_unit_sum")
    with pytest.raises(ValueError, match="requires stain-space flow"):
        Config(flow_objective="phase_regional_od_expression")
