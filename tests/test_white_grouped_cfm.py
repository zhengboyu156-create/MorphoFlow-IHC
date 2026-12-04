import json
from dataclasses import asdict
from pathlib import Path

import pytest
import torch

from morphoflow_ihc.cli import main
from morphoflow_ihc.config import Config, read_config
from morphoflow_ihc.model import phase_regional_velocity_mse, white_grouped_velocity_mse
from morphoflow_ihc.quality import decode_stain_state, stain_basis


def test_stain_render_keeps_hard_forward_and_only_restores_inward_gradients():
    density = torch.tensor([-0.5, -0.5, 6.0, 6.0, 0.8]).view(1, 1, 1, -1).requires_grad_()
    basis = torch.eye(1)
    weights = torch.tensor([1., -1., -1., 1., 1.]).view_as(density)
    hard = decode_stain_state(density, basis)
    inward = decode_stain_state(density, basis, inward_gradient=True)
    torch.testing.assert_close(hard, inward, rtol=0, atol=0)
    hard_gradient, = torch.autograd.grad((hard * weights).sum(), density)
    gradient, = torch.autograd.grad((inward * weights).sum(), density)
    assert torch.count_nonzero(hard_gradient.flatten()[:4]) == 0
    assert gradient.flatten()[0] < 0
    assert gradient.flatten()[2] > 0
    assert gradient.flatten()[1] == gradient.flatten()[3] == 0
    torch.testing.assert_close(gradient.flatten()[-1], hard_gradient.flatten()[-1])
    with torch.no_grad():
        torch.testing.assert_close(decode_stain_state(density, basis, inward_gradient=True), hard, rtol=0, atol=0)


def test_white_clipping_errors_cannot_cancel_with_darker_errors():
    basis = stain_basis(Config(flow_space="stain"))
    inverse = basis.inverse()
    # Both the 64-px windows and their 32-px shifts contain equal counts
    # of -2 and +2 errors in every 8-px lattice phase.
    rows = torch.where(torch.arange(128) % 16 < 8, -2.0, 2.0)
    error_od = torch.zeros(1, 3, 128, 128)
    error_od[:, 0] = rows.view(-1, 1)
    error_od.requires_grad_()
    prediction = torch.einsum("ij,bjhw->bihw", inverse, error_od)
    target_velocity = torch.zeros_like(prediction)
    reference = torch.einsum("ij,bjhw->bihw", inverse, torch.full_like(prediction, 0.25))
    time = torch.tensor([0.5])

    baseline = phase_regional_velocity_mse(prediction, target_velocity, 64, 8)
    corrected = white_grouped_velocity_mse(prediction, target_velocity, reference, time, basis, 0.1, 64, 8)
    true_white = white_grouped_velocity_mse(prediction, target_velocity, torch.zeros_like(reference),
                                          time, basis, 0.1, 64, 8)
    assert baseline.item() == pytest.approx(0)
    assert true_white.item() == pytest.approx(0)
    assert corrected.item() == pytest.approx(4 / 3)
    corrected.backward()
    assert (error_od.grad[0, 0, rows < 0] < 0).all()
    assert (error_od.grad[0, 0, rows > 0] > 0).all()
    other_channels = error_od.grad[:, 1:]
    torch.testing.assert_close(other_channels, torch.zeros_like(other_channels), atol=1e-9, rtol=0)


def test_white_grouping_preserves_unsplit_od_means_and_valid_area():
    generator = torch.Generator().manual_seed(1234)
    prediction = torch.randn(2, 3, 96, 80, generator=generator)
    target = torch.randn(2, 3, 96, 80, generator=generator)
    basis = stain_basis(Config(flow_space="stain"))
    reference = torch.full_like(prediction, 0.25)
    time = torch.ones(2)
    with torch.autocast("cpu", dtype=torch.bfloat16):
        actual = white_grouped_velocity_mse(prediction, target, reference, time, basis, 0.1, 64, 8)
    expected = phase_regional_velocity_mse(
        torch.einsum("ij,bjhw->bihw", basis, prediction),
        torch.einsum("ij,bjhw->bihw", basis, target),
        64, 8,
    )
    assert actual.dtype == torch.float32
    torch.testing.assert_close(actual, expected)


def test_quality_pilot_changes_only_cfm_and_rejects_rgb_override(tmp_path, capsys):
    configs = Path(__file__).resolve().parents[1] / "configs"
    control = asdict(read_config(configs / "mist_her2_quality.json"))
    candidate = asdict(read_config(configs / "mist_her2_quality_white_cfm.json"))
    assert candidate == control | {"flow_objective": "phase_regional_white"}

    invalid_rgb = asdict(read_config(configs / "mist_her2_quality.json"))
    invalid_rgb["flow_space"] = "rgb"
    invalid_rgb["stain_inward_gradient"] = False
    invalid_config = tmp_path / "rgb_quality.json"
    invalid_config.write_text(json.dumps(invalid_rgb), encoding="utf-8")
    with pytest.raises(SystemExit, match="2"):
        main(["train", "--cache", str(tmp_path / "cache"), "--output", str(tmp_path / "ckpt.pt"),
              "--config", str(invalid_config),
              "--flow-objective", "phase_regional_white"])
    assert "requires stain-space flow" in capsys.readouterr().err
