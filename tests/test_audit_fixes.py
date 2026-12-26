from dataclasses import replace
from pathlib import Path

import pytest
import torch

from morphoflow_ihc.config import read_config
from morphoflow_ihc.depth_ppo import DepthRollout, project_conflicting_gradient
from morphoflow_ihc.engine import flow_optimizers, flow_update
from morphoflow_ihc.model import StainFlow, VelocityPolicy
from morphoflow_ihc.trajectory import (
    policy_mean_action,
    policy_update,
    sample_full_path_counterfactual,
)


@pytest.fixture
def cfg():
    path = Path(__file__).resolve().parents[1] / "configs/mist_her2_local_depth_global_mass_pilot.json"
    return replace(
        read_config(path),
        crop=32,
        region=8,
        reward_region=16,
        context=16,
        overlap=8,
        channel_mult=(1, 1),
        flow_region=8,
        dab_alignment_max_shift=4,
        dab_alignment_tile_size=32,
        policy_counterfactual_baseline="mean",
        policy_projection_mode="pre_step",
        merge_dab_endpoint_gradients=True,
    )


def test_mean_baseline_gives_zero_advantage_when_exploration_noise_is_zero(cfg, monkeypatch):
    torch.manual_seed(11)
    model = StainFlow(cfg).eval()
    policy = VelocityPolicy(cfg)
    # Set nonzero policy mean so R(mean) != R(0).
    with torch.no_grad():
        policy.net[-1].bias.fill_(0.8)
    he = torch.rand(1, 3, 32, 32) * 1.4 - 0.7
    ref = torch.rand_like(he) * 1.4 - 0.7
    noise = torch.randn_like(he)
    marker = torch.zeros(1, dtype=torch.long)

    # Zero exploration perturbation -> mean baseline must yield exact zero advantage,
    # whereas legacy zero-action baseline leaks R(mean) - R(0) != 0.
    monkeypatch.setattr(torch, "randn_like", lambda t: torch.zeros_like(t))
    roll_mean = sample_full_path_counterfactual(model, policy, he, marker, noise, ref)
    torch.testing.assert_close(roll_mean.depth_advantage, torch.zeros_like(roll_mean.depth_advantage))
    torch.testing.assert_close(roll_mean.quality_advantage, torch.zeros_like(roll_mean.quality_advantage))

    model.cfg = replace(cfg, policy_counterfactual_baseline="zero")
    roll_zero = sample_full_path_counterfactual(model, policy, he, marker, noise, ref)
    assert roll_zero.depth_advantage.abs().max().item() > 1e-6


def test_pre_step_conflict_projection_preserves_nonconflict_and_removes_opposition():
    p = torch.nn.Parameter(torch.zeros(2))
    # Aligned gradients: left untouched.
    p.grad = torch.tensor([1.0, 2.0])
    assert not project_conflicting_gradient([p], [torch.tensor([0.5, 1.0])])
    torch.testing.assert_close(p.grad, torch.tensor([1.0, 2.0]))

    # Conflicting gradients: dot product becomes 0 while remaining descent on depth.
    p.grad = torch.tensor([1.0, 1.0])
    q = torch.tensor([-2.0, 0.0])
    assert project_conflicting_gradient([p], [q])
    assert torch.dot(p.grad, q).item() == pytest.approx(0.0, abs=1e-6)
    assert torch.dot(p.grad, torch.tensor([1.0, 1.0])).item() > 0


def test_pre_step_ppo_update_improves_depth_without_quality_regression(cfg):
    torch.manual_seed(17)
    policy = VelocityPolicy(cfg)
    opt = torch.optim.AdamW(policy.parameters(), lr=0.01, weight_decay=0.0)
    obs = torch.randn(4, 1, 13, 4, 4)
    means = torch.stack([policy_mean_action(policy, o, cfg) for o in obs]).detach()
    roll = DepthRollout(
        obs, means, (1, 3), means[[1, 3]] + 0.2 * torch.randn_like(means[:2]),
        torch.tensor([[0.8], [0.4]]), torch.tensor([[-0.2], [0.9]]), torch.tensor([0.5]),
    )
    stats = policy_update(policy, opt, roll, cfg)
    assert stats["accepted"] > 0
    assert stats["policy_loss"] < stats["depth_loss_before"]
    assert stats["policy_quality_surrogate_loss"] <= stats["quality_loss_before"]
    assert all(state["step"] == stats["accepted"] for state in opt.state.values())


def test_merged_dab_endpoint_gradients_uses_single_dab_backward(cfg):
    torch.manual_seed(19)
    model = StainFlow(cfg)
    opt, critic_opt = flow_optimizers(model)
    image = torch.rand(1, 3, 32, 32) * 1.4 - 0.7
    he = torch.rand_like(image) * 1.4 - 0.7
    stats = flow_update(model, opt, critic_opt, image, he, torch.tensor([0]), amp="fp32")
    assert stats["generator_update_skipped"] == 0
    assert stats["critic_update_skipped"] == 0
    assert stats["non_cfm_grad_norm"] <= stats["cfm_grad_norm"] + 1e-6
    assert stats["spatial_retained_grad_norm"] > 0
    assert "flow_global_dab_mass_loss" in stats


def test_pre_step_margin_and_tolerance_avoid_spurious_adam_momentum_rollbacks(cfg):
    torch.manual_seed(29)
    cfg_tol = replace(cfg, policy_quality_tolerance=0.001)
    policy = VelocityPolicy(cfg_tol)
    opt = torch.optim.AdamW(policy.parameters(), lr=0.005, weight_decay=0.0)
    # Prime Adam momentum with a prior step so subsequent steps have non-zero momentum tilt.
    obs = torch.randn(4, 1, 13, 4, 4)
    means = torch.stack([policy_mean_action(policy, o, cfg_tol) for o in obs]).detach()
    warm = DepthRollout(
        obs, means, (0, 3), means[[0, 3]] + 0.2 * torch.randn_like(means[:2]),
        torch.tensor([[0.3], [0.2]]), torch.tensor([[0.2], [0.3]]), torch.tensor([0.5]),
    )
    policy_update(policy, opt, warm, cfg_tol)
    # Now present a mild sign conflict where depth & quality partially oppose.
    means2 = torch.stack([policy_mean_action(policy, o, cfg_tol) for o in obs]).detach()
    mild = DepthRollout(
        obs, means2, (1, 3), means2[[1, 3]] + 0.2 * torch.randn_like(means2[:2]),
        torch.tensor([[0.6], [0.4]]), torch.tensor([[-0.15], [0.5]]), torch.tensor([0.5]),
    )
    stats = policy_update(policy, opt, mild, cfg_tol)
    assert stats["accepted"] > 0
    assert stats["policy_loss"] < stats["depth_loss_before"]

