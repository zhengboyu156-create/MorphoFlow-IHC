from dataclasses import replace
from pathlib import Path

import pytest
import torch

from morphoflow_ihc.config import read_config
from morphoflow_ihc.trajectory import (
    _regional_mass_error, _regional_mass_statistics, _regional_mass_distance_map,
    _counterfactual_spatial_advantage, _distance_grid,
)


def config():
    return read_config(Path(__file__).resolve().parents[1] / "configs/mist_her2_contour_balanced_ppo_pilot.json")


def test_under_and_over_and_reference_balance():
    target = torch.tensor([[[[0., 0., 0., 1.]]]])
    area = torch.ones_like(target)
    scale = torch.full((1, 1, 1, 1), 0.35)
    def score(prediction):
        return _regional_mass_statistics([prediction], [target], [area], scale, 1., 1.5)[0]
    assert score(target).item() == 0
    # Equal signed magnitude at the same positive region.
    low = target.clone()
    high = target.clone()
    low[..., -1] -= 0.2
    high[..., -1] += 0.2
    assert score(low) > score(high)
    error, weights = _regional_mass_error(target, target, area, scale, 1., 1.5)
    assert torch.isfinite(weights).all() and weights[..., -1] > weights[..., 0]
    torch.testing.assert_close(weights.sum(), area.sum())
    pred = low.requires_grad_()
    score(pred).sum().backward()
    assert pred.grad[..., -1] < 0


@pytest.mark.parametrize("balance,under", [(0., 1.), (1., 1.5), (.5, 2.)])
def test_dense_scalar_credit_agreement(balance, under):
    torch.manual_seed(5)
    cfg = config()
    scale = torch.full((2, 1, 1, 1), .35)
    target = torch.rand(2, 1, 5, 5)
    area = torch.rand(1, 1, 5, 5) + .1
    full = torch.rand_like(target)
    other = torch.rand_like(target)
    results = []
    for pred in (full, other):
        dist, _ = _regional_mass_statistics([pred], [target], [area], scale, balance, under)
        dense = _regional_mass_distance_map([pred], [target], [area], scale, 8, (32, 32), balance, under)
        torch.testing.assert_close(dense.flatten(1).sum(1), dist)
        results.append(dict(reward=(1+dist).reciprocal(), dab_mass_distance_map=dense))
    advantage = _counterfactual_spatial_advantage(*results, cfg, (4, 4))
    torch.testing.assert_close(advantage.flatten(1).mean(1), results[0]["reward"]-results[1]["reward"])


def test_legacy_and_empty_positive_regions():
    cfg = config()
    with pytest.raises(ValueError):
        replace(cfg, policy_mass_balance=1.1)
    with pytest.raises(ValueError):
        replace(cfg, policy_underestimate_weight=float("nan"))
    target = torch.zeros(2, 1, 3, 3)
    pred = torch.ones_like(target)
    area = torch.ones(1, 1, 3, 3)
    scale = torch.full((2, 1, 1, 1), .35)
    old, _ = _regional_mass_statistics([pred], [target], [area], scale)
    expected = (pred.square() / (pred + scale)).flatten(1).mean(1) / .35
    torch.testing.assert_close(old, expected)
    new, _ = _regional_mass_statistics([pred], [target], [area], scale, 1., 1.5)
    assert torch.isfinite(new).all() and (new > 0).all()


def test_balanced_rollout_policy_update():
    from morphoflow_ihc.model import StainFlow, VelocityPolicy
    from morphoflow_ihc.trajectory import sample_full_path_counterfactual, policy_update
    torch.manual_seed(12)
    cfg = replace(config(), crop=64, region=8, reward_region=32, context=16,
                  overlap=8, channel_mult=(1, 1), dab_alignment_max_shift=4)
    model = StainFlow(cfg).eval().requires_grad_(False)
    policy = VelocityPolicy(cfg)
    he, ref, noise = (torch.rand(2, 3, 64, 64) * 2 - 1 for _ in range(3))
    experience = sample_full_path_counterfactual(model, policy, he, torch.zeros(2, dtype=torch.long),
                                               noise, ref)
    optimizer = torch.optim.AdamW(policy.parameters(), lr=cfg.rl_lr, weight_decay=0)
    result = policy_update(policy, optimizer, experience, cfg)
    assert result["kl"] <= cfg.policy_target_kl
    assert result["kl_observation_count"] == cfg.ode_steps * 2
    assert torch.isfinite(torch.tensor(result["policy_loss"]))
