from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

from morphoflow_ihc.color_style import _lab, prepare_color_style, color_style_error
from morphoflow_ihc.config import read_config
from morphoflow_ihc.trajectory import (
    reward_reference, paired_expression_reward_with_credit, _distance_grid,
    _counterfactual_spatial_advantage,
)


def config():
    # Unit-test fixture only; production candidate requires measured calibration.
    return replace(read_config(Path(__file__).resolve().parents[1] /
                               "configs/mist_her2_contour_color_ppo_pilot.json"),
                   policy_color_style_weight=1., policy_dab_spatial_weight=1.)


def test_lab_known_colors():
    x = torch.tensor([[-1., -1., -1.], [1., 1., 1.], [1., -1., -1.]]).view(3, 3, 1, 1)
    lab = _lab(x)[:, :, 0, 0]
    torch.testing.assert_close(lab[0], torch.zeros(3), atol=1e-5, rtol=0)
    assert abs(lab[1, 0].item() - 1) < 1e-4
    assert lab[2, 1] > 1 and lab[2, 2] > .9


def test_color_depth_background_and_local_variation():
    torch.manual_seed(1)
    ref = torch.full((2, 3, 64, 64), 1.)
    ref[:, :, :48, :48] = torch.tensor([-.2, -.4, -.6]).view(1, 3, 1, 1)
    target = prepare_color_style(ref, .1, 32)
    same, grid = color_style_error(ref, target)
    torch.testing.assert_close(same, torch.zeros_like(same), atol=1e-6, rtol=0)
    red = ref.clone()
    red[:, 0, :48, :48] += .25
    pale = ref.clone()
    pale[:, :, :48, :48] += .25
    background = ref.clone()
    background[:, :, 48:, :] -= .25
    for candidate in (red, pale, background):
        score, grid = color_style_error(candidate, target)
        assert (score > 0).all() and torch.isfinite(grid).all()
        torch.testing.assert_close(score, grid.flatten(1).sum(1))
    # Same global color histogram, displaced local staining.
    shifted = ref.roll(32, dims=-1)
    assert (color_style_error(shifted, target)[0] > 0).all()


@pytest.mark.parametrize("value", [-1., float("nan"), float("inf")])
def test_invalid_weight(value):
    with pytest.raises(ValueError):
        replace(config(), policy_color_style_weight=value)


def test_reward_and_spatial_credit_include_color():
    cfg = replace(config(), crop=64, region=8, reward_region=32, context=16,
                  overlap=8, channel_mult=(1, 1), dab_alignment_max_shift=4,
                  policy_dab_spatial_weight=0)
    ref = torch.full((2, 3, 64, 64), -.2)
    wrong = ref.clone()
    wrong[:, 0, :32, :32] += .3
    marker = torch.zeros(2, dtype=torch.long)
    model = SimpleNamespace(cfg=cfg)
    prepared = reward_reference(ref, cfg, marker)
    good = paired_expression_reward_with_credit(model, ref, ref, marker, prepared=prepared)
    bad = paired_expression_reward_with_credit(model, wrong, ref, marker, prepared=prepared)
    assert (good["reward"] > bad["reward"]).all()
    assert (bad["color_style_error"] > 0).all()
    grid = _distance_grid(bad, cfg, (4, 4))
    assert (grid.mean((1, 2, 3)) > 0).all()
    advantage = _counterfactual_spatial_advantage(good, bad, cfg, (4, 4))
    torch.testing.assert_close(advantage.flatten(1).mean(1), good["reward"] - bad["reward"],
                               atol=1e-6, rtol=1e-5)
    legacy = replace(cfg, policy_color_style_weight=0)
    legacy_model = SimpleNamespace(cfg=legacy)
    old = paired_expression_reward_with_credit(legacy_model, wrong, ref, marker)
    assert "color_style_error_map" not in old
    assert (old["reward"] >= bad["reward"] - 1e-6).all()


def test_color_style_full_path_update():
    from morphoflow_ihc.model import StainFlow, VelocityPolicy
    from morphoflow_ihc.trajectory import sample_full_path_counterfactual, policy_update
    torch.manual_seed(13)
    cfg = replace(config(), crop=64, region=8, reward_region=32, context=16,
                  overlap=8, channel_mult=(1, 1), dab_alignment_max_shift=4,
                  policy_counterfactual_sampling="all",
                  policy_counterfactual_estimator="exact")
    model = StainFlow(cfg).eval().requires_grad_(False)
    policy = VelocityPolicy(cfg)
    he, ref, noise = (torch.rand(1, 3, 64, 64) * 2 - 1 for _ in range(3))
    experience = sample_full_path_counterfactual(model, policy, he, torch.zeros(1, dtype=torch.long),
                                               noise, ref)
    optimizer = torch.optim.AdamW(policy.parameters(), lr=cfg.rl_lr, weight_decay=0)
    result = policy_update(policy, optimizer, experience, cfg)
    assert torch.isfinite(torch.tensor(result["policy_loss"]))
    assert result["kl"] <= cfg.policy_target_kl
