from dataclasses import asdict
from pathlib import Path

import pytest
import torch

from morphoflow_ihc.config import Config, read_config
from morphoflow_ihc.model import (
    balanced_dab_weights,
    phase_regional_centered_detail_mse,
    phase_regional_od_centered_expression_mse,
)
from morphoflow_ihc.spatial_dab import _comparison_level


def test_centered_detail_excludes_constant_error_and_detects_local_variation():
    constant = torch.full((1, 3, 32, 40), 0.3)
    weights = torch.ones_like(constant)
    detail = phase_regional_centered_detail_mse(constant, weights, 16, 8)
    torch.testing.assert_close(detail, torch.zeros_like(detail), atol=1e-12, rtol=0)

    rows = torch.where(torch.arange(32) % 16 < 8, -0.3, 0.3)
    texture = rows.view(1, 1, 32, 1).expand_as(constant).clone().requires_grad_()
    texture_detail = phase_regional_centered_detail_mse(texture, weights, 16, 8)
    assert texture_detail > 0.01
    texture_detail.backward()
    assert torch.isfinite(texture.grad).all()


def test_dab_balance_does_not_reweight_other_stain_axes():
    torch.manual_seed(12)
    prediction = torch.zeros(1, 3, 32, 32)
    prediction[:, :1] = torch.randn(1, 1, 32, 32) * 0.1
    endpoint = torch.zeros_like(prediction)
    endpoint[:, 1:2, :, -8:] = 0.7
    scale = torch.tensor([0.35])
    weights = balanced_dab_weights(endpoint, scale)
    assert weights[..., -8:].mean() > weights[..., :-8].mean() * 1.5
    target = torch.zeros_like(prediction)
    weighted = phase_regional_od_centered_expression_mse(
        prediction, target, endpoint, torch.eye(3), 16, 8, scale)
    uniform = phase_regional_od_centered_expression_mse(
        prediction, target, torch.zeros_like(endpoint), torch.eye(3), 16, 8, scale)
    torch.testing.assert_close(weighted, uniform)


def test_relative_depth_scale_and_legacy_profile_are_explicit():
    root = Path(__file__).resolve().parents[1] / "configs"
    legacy = asdict(read_config(root / "mist_her2_spatial_dab.json"))
    candidate = asdict(read_config(root / "mist_her2_spatial_dab_centered.json"))
    assert candidate == legacy | {
        "flow_objective": "phase_regional_od_centered_expression",
        "spatial_dab_metric": "log_relative",
    }
    assert legacy["spatial_dab_metric"] == "linear"
    level = torch.tensor([0.0, 0.35, 0.7])
    scale = torch.tensor(0.35)
    torch.testing.assert_close(_comparison_level(level, scale, "log_relative"),
                               torch.log1p(level / scale)
    )
    torch.testing.assert_close(_comparison_level(level, scale, "linear"), level / scale)
    with pytest.raises(ValueError, match="spatial_dab_metric"):
        Config(spatial_dab_metric="unknown")
    with pytest.raises(ValueError, match="stain-space"):
        Config(spatial_dab_metric="log_relative")
