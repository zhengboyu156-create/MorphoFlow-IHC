from dataclasses import replace
from pathlib import Path

import pytest
import torch
from torch.distributions import Normal

from morphoflow_ihc.config import read_config
from morphoflow_ihc.depth_ppo import DepthRollout, depth_distance, joint_surrogates, prepare_depth
from morphoflow_ihc.model import StainFlow, VelocityPolicy
from morphoflow_ihc.trajectory import (
    _bounded_policy_step, paired_expression_reward_components, policy_mean_action, policy_update,
    reward_reference, sample_full_path_counterfactual,
)


@pytest.fixture
def cfg():
    path = Path(__file__).resolve().parents[1] / "configs/mist_her2_local_depth_ppo_pilot.json"
    return replace(read_config(path), crop=64, region=8, reward_region=32,
                   context=16, overlap=8, channel_mult=(1, 1), dab_alignment_max_shift=4)


@pytest.mark.parametrize("changes", [
    {"policy_mass_balance": 0.5}, {"policy_color_style_weight": 0},
    {"policy_dab_spatial_weight": 0}, {"policy_counterfactual_estimator": "frozen_flow_cv"},
    {"policy_counterfactual_sampling": "cost_adaptive"}, {"policy_control_space": "all"},
    {"policy_target_kl": None}, {"spatial_dab_metric": "od_ridge_mass"},
])
def test_invalid_depth_combinations(cfg, changes):
    with pytest.raises(ValueError):
        replace(cfg, **changes)


def test_per_image_strata_partial_edges_and_fixed_reference():
    x = torch.zeros(3, 1, 32, 32)
    x[0, :, :, 16:24] = 1.5
    x[0, :, :, 24:] = 4
    x[1] = 2
    t = prepare_depth(x.requires_grad_(), 8)
    assert not t.weights.requires_grad and not t.means.requires_grad
    torch.testing.assert_close(t.weights.flatten(1).sum(1), torch.ones(3))
    weak = t.means[0] < 1
    high = t.means[0] > 3
    for group in (weak, high, ~(weak | high)):
        assert t.weights[0][group].sum().item() == pytest.approx(1/3)
    assert t.weights[2, 0, 0, 0] * 4 == t.weights[2, 0, 1, 1]
    assert not depth_distance(x, t).any()
    assert depth_distance(x.detach().roll(16, -1), t)[0] > 0
    torch.testing.assert_close(depth_distance(x + 1, t), torch.ones(3))


@pytest.mark.parametrize("offset", [-0.5, 0.5])
def test_gradient_and_no_second_mass_term(cfg, offset):
    model = StainFlow(cfg)
    marker = torch.zeros(1, dtype=torch.long)
    ref = torch.zeros(1, 3, 64, 64)
    dab = torch.full_like(ref[:, :1], 0.7)
    prepared = reward_reference(ref, cfg, marker, he=ref, target_dab=dab)
    def evaluate(img, value):
        return paired_expression_reward_components(model, img, ref, marker, prepared=prepared,
                                                   estimated_dab=value)
    shifted = (dab * (1 + offset)).requires_grad_()
    result = evaluate(ref, shifted)
    assert result["depth_distance"].item() == pytest.approx(1.)
    assert result["reward"].item() == pytest.approx(0.5)
    assert result["contour_error"] == 0
    grad, = torch.autograd.grad(-result["reward"].sum(), shifted)
    assert (grad * offset > 0).all()
    # Alter only the rendered color, holding the estimated DAB fixed.
    colored = evaluate(ref + 0.4, shifted)
    assert colored["reward"] == result["reward"]
    assert colored["quality_reward"] < result["quality_reward"]
    assert evaluate(ref + 1, shifted)["quality_reward"] == 0
    stripes = dab.clone()
    stripes[..., 2::4, :] = 0
    stripes[..., 0::4, :] *= 2
    assert evaluate(ref, stripes)["contour_error"] > 0


def test_joint_ratio_and_two_sided_clipping(cfg):
    old = torch.zeros(2, 1, 4, 4)
    mean = old + 0.04
    action = old + torch.tensor([.2, -.2])[:, None, None, None]
    a = torch.tensor([.4, -.1])
    b = -a
    ratio = (Normal(mean, cfg.action_std).log_prob(action)
             - Normal(old, cfg.action_std).log_prob(action)).flatten(1).sum(1).exp()
    assert ratio[0] > 1 + cfg.ppo_clip and ratio[1] < 1 - cfg.ppo_clip
    for loss, advantage in zip(joint_surrogates(mean, old, action, a, b, cfg), (a, b)):
        clipped = ratio.clamp(1 - cfg.ppo_clip, 1 + cfg.ppo_clip)
        torch.testing.assert_close(loss, -torch.minimum(ratio * advantage, clipped * advantage).mean())


def test_uniform_matches_exact_all_including_exploration_noise(cfg, monkeypatch):
    torch.manual_seed(13)
    model = StainFlow(cfg).eval()
    policy = VelocityPolicy(cfg)
    he, ref, noise = (torch.rand(2, 3, 64, 64) * 2 - 1 for _ in range(3))
    marker = torch.zeros(2, dtype=torch.long)
    calls = []
    real = model.velocity
    def count(*args):
        calls.append(1)
        return real(*args)
    monkeypatch.setattr(model, "velocity", count)
    def sample(mode):
        calls.clear()
        model.cfg = replace(cfg, policy_counterfactual_sampling=mode)
        torch.manual_seed(25)
        return sample_full_path_counterfactual(model, policy, he, marker, noise, ref)
    all_steps = sample("all")
    assert len(calls) == 10
    selected = sample("uniform")
    k, = selected.steps
    assert len(calls) == 4 + 3 - k
    for field in ("actions", "depth_advantage", "quality_advantage"):
        torch.testing.assert_close(getattr(selected, field)[0], getattr(all_steps, field)[k])
    assert all_steps.depth_advantage.abs().max() > 0
    torch.testing.assert_close(selected.reward, all_steps.reward)


def synthetic(cfg, policy, depth, quality):
    obs = torch.randn(4, len(depth), 13, 4, 4)
    means = torch.stack([policy_mean_action(policy, o, cfg) for o in obs]).detach()
    return DepthRollout(obs, means, (0,), means[:1] + .2, torch.tensor([depth]),
                        torch.tensor([quality]), torch.ones(len(depth)))


def test_depth_update_and_conflicts_preserve_adam(cfg):
    torch.manual_seed(10)
    policy = VelocityPolicy(cfg)
    opt = torch.optim.AdamW(policy.parameters(), lr=.1, weight_decay=0)
    stats = policy_update(policy, opt, synthetic(cfg, policy, [.3], [.4]), cfg)
    assert stats["accepted"] and stats["kl_observation_count"] == 4
    assert stats["policy_proposed_kl"] > cfg.policy_target_kl >= stats["kl"]
    assert stats["policy_loss"] < -.3 and stats["policy_quality_surrogate_loss"] <= -.4
    before = [p.detach().clone() for p in policy.parameters()]
    for d, q in ((0., 1.), (.2, -.1), (-.2, .1)):
        reject = policy_update(policy, opt, synthetic(cfg, policy, [d], [q]), cfg)
        assert reject["accepted"] == 0 and reject["quality_conflict"] == int(d != 0)
    assert all(torch.equal(a, b) for a, b in zip(before, policy.parameters()))
    assert all(state["step"] == stats["accepted"] for state in opt.state.values())


def test_rollback_when_quality_fails_within_kl(cfg):
    policy = VelocityPolicy(cfg)
    opt = torch.optim.AdamW(policy.parameters(), lr=cfg.rl_lr)
    base = synthetic(cfg, policy, [.2], [-.3])
    obs = base.observations.flatten(0, 1)
    means = base.means.flatten(0, 1)
    policy(obs).sum().backward()
    before = [p.detach().clone() for p in policy.parameters()]
    kl, proposal, scale, accepted = _bounded_policy_step(policy, opt, obs, means, cfg,
                                                         accept=lambda: False)
    assert proposal < cfg.policy_target_kl and not accepted and scale == 0 and kl == 0
    assert not opt.state and all(torch.equal(a, b) for a, b in zip(before, policy.parameters()))


def test_nonfinite_and_missing_kl_states_fail_closed(cfg):
    policy = VelocityPolicy(cfg)
    opt = torch.optim.AdamW(policy.parameters())
    base = synthetic(cfg, policy, [float("nan")], [.5])
    with pytest.raises(FloatingPointError):
        policy_update(policy, opt, base, cfg)
    with pytest.raises(ValueError):
        policy_update(policy, opt, replace(base, observations=base.observations[:1]), cfg)


def test_conflicting_batch_backtracks_and_reports_surrogate_not_kl(cfg):
    from morphoflow_ihc.engine import PPOTrainingDiagnostics
    torch.manual_seed(100)
    policy = VelocityPolicy(cfg)
    opt = torch.optim.AdamW(policy.parameters(), lr=cfg.rl_lr)
    conflicting = synthetic(cfg, policy, [.5, .5], [-.5, -.5])
    stats = policy_update(policy, opt, conflicting, cfg)
    assert not opt.state and not stats["accepted"]
    summary = PPOTrainingDiagnostics()
    summary.add(stats, 2)
    summary.add(policy_update(policy, opt, synthetic(cfg, policy, [.2], [-.3]), cfg), 1)
    result = summary.as_dict()
    assert result["surrogate_rollback_passes"] == result["depth_quality_conflict_groups"] == 1
    assert result["kl_rollback_passes"] == 0


def test_no_background_blind_spot_or_target_leakage(cfg):
    level = torch.zeros(1, 1, 32, 32)
    target = prepare_depth(level, cfg.region)
    estimate = level.clone()
    estimate[..., :3, -4:] = 1.
    estimate.requires_grad_()
    error = depth_distance(estimate, target)
    error.backward()
    assert error > 0 and estimate.grad[..., :3, -4:].min() > 0
    assert target.means.max() == 0


def test_joint_gradient_is_step_score_function_with_detached_credit(cfg):
    torch.manual_seed(23)
    old = torch.randn(4, 1, 3, 3, requires_grad=True)
    action = (old.detach() + cfg.action_std * torch.randn_like(old)).requires_grad_()
    mean = old.detach().clone().requires_grad_()
    credit = torch.tensor([.2, -.3, 0., .7], requires_grad=True)
    quality = torch.tensor([-.1, .2, .3, -.4], requires_grad=True)
    loss, _ = joint_surrogates(mean, old, action, credit, quality, cfg)
    loss.backward()
    expected = -credit.detach()[:, None, None, None] * (action.detach() - old.detach())
    torch.testing.assert_close(mean.grad, expected / (len(credit) * cfg.action_std**2))
    assert all(t.grad is None for t in (old, action, credit, quality))


def test_depth_mode_leaves_base_velocity_unchanged(cfg):
    from dataclasses import asdict
    from morphoflow_ihc.config import Config
    params = asdict(cfg)
    params.update(policy_counterfactual_estimator="frozen_flow_cv",
                  policy_reward_mode="regional_mass", policy_mass_balance=1.)
    legacy = Config(**params)
    assert legacy.policy_reward_mode == "regional_mass"
    he, state = (torch.randn(1, 3, 64, 64) for _ in range(2))
    marker = torch.tensor([0])
    a = StainFlow(cfg).eval()
    b = StainFlow(legacy).eval()
    b.load_state_dict(a.state_dict())
    with torch.no_grad():
        torch.testing.assert_close(a.velocity(torch.tensor(.25), state, he, marker),
                                   b.velocity(torch.tensor(.25), state, he, marker), rtol=0, atol=0)
