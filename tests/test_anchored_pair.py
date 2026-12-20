from copy import deepcopy
from dataclasses import replace
from pathlib import Path

import pytest
import torch

from morphoflow_ihc.anchored import anchored_update, apply_anchor
from morphoflow_ihc.config import read_config
from morphoflow_ihc.depth_ppo import (
    EARLY_PROBABILITIES, DepthRollout, joint_surrogates, pair_credit, redirect_policy_proposal,
)
from morphoflow_ihc.engine import flow_optimizers, flow_update
from morphoflow_ihc.model import StainFlow, VelocityPolicy
from morphoflow_ihc.trajectory import (
    action_kl, policy_mean_action, policy_update, sample_full_path_counterfactual,
)


@pytest.fixture
def cfg():
    path = Path(__file__).parents[1] / "configs/mist_her2_local_depth_balanced_pilot.json"
    return replace(read_config(path), crop=64, region=8, reward_region=32, context=16, overlap=8,
                   channel_mult=(1, 1), dab_alignment_max_shift=4)


def test_only_sampling_and_gradient_mode_change(cfg):
    path = Path(__file__).parents[1] / "configs/mist_her2_local_depth_ppo_pilot.json"
    old = replace(read_config(path), crop=64, region=8, reward_region=32, context=16, overlap=8,
                  channel_mult=(1, 1), dab_alignment_max_shift=4)
    assert cfg == replace(old, auxiliary_gradient_mode="cfm_anchor",
                          policy_counterfactual_sampling="paired_last")
    assert cfg.nce_weight == cfg.adversarial_weight == cfg.flow_dab_spatial_weight == 1


@pytest.mark.parametrize("changes", [
    {"flow_dab_spatial_weight": 0}, {"policy_reward_mode": "regional_mass"},
    {"policy_counterfactual_estimator": "frozen_flow_cv"}, {"ode_steps": 3},
    {"align_auxiliary_gradients": False}, {"nce_weight": 0, "adversarial_weight": 0},
])
def test_invalid_combinations_rejected(cfg, changes):
    with pytest.raises(ValueError):
        replace(cfg, **changes)


@pytest.mark.parametrize("magnitude", [0., 1e-18, .1, 10., 1e10])
def test_adversarial_gradients_cannot_reverse_anchor(magnitude):
    torch.manual_seed(5)
    c, d, a = torch.randn(3, 400, dtype=torch.float64)
    d = magnitude * (d - 2*c)
    update, stats = anchored_update(c, d, -1000*(a + c + d))
    assert (update - c).norm() <= c.norm() + 1e-10
    assert c @ update >= c.square().sum() - 1e-10
    assert stats["spatial_retained_grad_norm"] <= min(d.norm(), c.norm()) + 1e-10
    assert torch.isfinite(update).all()


def test_degenerate_anchors_and_scale_invariance():
    c = torch.tensor([1., 0.])
    d = torch.tensor([0., 100.])
    z = torch.zeros_like(c)
    torch.testing.assert_close(anchored_update(c, -c, z)[0], c)
    torch.testing.assert_close(anchored_update(z, d, z)[0], d)
    torch.testing.assert_close(anchored_update(z, z, c)[0], c)
    for scale in (1., 65536.):
        p = torch.nn.Parameter(z.clone())
        p.grad = z.clone()
        info = apply_anchor([p], [c * scale], [d * scale], amp_scale=scale)
        torch.testing.assert_close(p.grad / scale, torch.ones(2))
        assert info["spatial_grad_norm"] == 100 and info["spatial_retained_grad_norm"] == 1


def test_pair_cost_and_expected_clipped_surrogate_and_gradient(cfg):
    assert sum(EARLY_PROBABILITIES) == pytest.approx(1)
    assert sum((3-i)*p for i, p in enumerate(EARLY_PROBABILITIES)) == pytest.approx(1.5)
    torch.manual_seed(21)
    old = torch.zeros(4, 2, 1, 3, 3)
    mean = (.04 * torch.randn_like(old)).requires_grad_()
    actions = cfg.action_std * torch.randn_like(old)
    credits = torch.randn(2, 4, 2)
    def losses(steps):
        a, b = credits[:, list(steps)]
        if len(steps) == 2:
            a, b = pair_credit(a, steps), pair_credit(b, steps)
        obs = [t[list(steps)].flatten(0, 1) for t in (mean, old, actions)]
        return torch.stack(joint_surrogates(*obs, a, b, cfg))
    expected = sum(p * losses((i, 3)) for i, p in enumerate(EARLY_PROBABILITIES))
    reference = losses(range(4))
    torch.testing.assert_close(expected, reference)
    for x, y in zip(expected, reference):
        gx, = torch.autograd.grad(x, mean, retain_graph=True)
        gy, = torch.autograd.grad(y, mean, retain_graph=True)
        torch.testing.assert_close(gx, gy)


def test_collected_pair_equals_same_steps_of_all_step_replay(cfg, monkeypatch):
    torch.manual_seed(8)
    model, policy = StainFlow(cfg).eval(), VelocityPolicy(cfg)
    he, ref, noise = torch.rand(3, 1, 3, 64, 64) * 2 - 1
    calls, original = [], model.velocity
    def count(*args):
        calls.append(1)
        return original(*args)
    monkeypatch.setattr(model, "velocity", count)
    def sample(mode):
        model.cfg = replace(cfg, policy_counterfactual_sampling=mode)
        torch.manual_seed(39)
        calls.clear()
        return sample_full_path_counterfactual(model, policy, he, torch.tensor([0]), noise, ref)
    all_steps = sample("all")
    assert len(calls) == 10
    pair = sample("paired_last")
    i, last = pair.steps
    assert last == 3 and len(calls) == 4 + 3 - i
    for key in ("actions", "depth_advantage", "quality_advantage"):
        torch.testing.assert_close(getattr(pair, key), getattr(all_steps, key)[[i, 3]])


def test_common_direction_and_unchanged_feasible_direction():
    p = torch.nn.Parameter(torch.tensor([-1., 0.]))
    old = torch.zeros_like(p)
    d, q = torch.tensor([1., 0.]), torch.tensor([-1., 1.])
    assert redirect_policy_proposal([p], [old], [d], [q])
    assert p @ d < 0 and p @ q < 0
    assert p.norm().item() == pytest.approx(1.)
    previous = p.detach().clone()
    assert not redirect_policy_proposal([p], [old], [d], [q])
    assert torch.equal(p, previous)


@pytest.mark.parametrize("impossible", [False, True])
def test_paired_ppo_obeys_full_kl_and_never_forces_incompatible_update(cfg, impossible):
    torch.manual_seed(5)
    policy = VelocityPolicy(cfg)
    before = deepcopy(policy.state_dict())
    opt = torch.optim.AdamW(policy.parameters(), lr=.01, weight_decay=0)
    obs = torch.randn(4, 1, 13, 4, 4)
    means = torch.stack([policy_mean_action(policy, o, cfg) for o in obs]).detach()
    depth = torch.tensor([[1.], [.5]])
    quality = -depth if impossible else torch.tensor([[-.25], [1.]])
    roll = DepthRollout(obs, means, (1, 3), torch.randn_like(means[:2])*.2, depth, quality,
                        torch.tensor([.6]))
    stats = policy_update(policy, opt, roll, cfg)
    if impossible:
        assert not stats["accepted"] and not opt.state
        torch.testing.assert_close(before, policy.state_dict(), rtol=0, atol=0)
    else:
        assert stats["accepted"] > 0
        assert stats["policy_loss"] < stats["depth_loss_before"]
        assert stats["policy_quality_surrogate_loss"] <= stats["quality_loss_before"]
    assert action_kl(policy, obs.flatten(0, 1), means.flatten(0, 1), cfg) <= cfg.policy_target_kl
    with pytest.raises(ValueError):
        policy_update(policy, opt, replace(roll, steps=(1, 2)), cfg)


def test_anchored_flow_updates_without_extra_network_calls(cfg):
    torch.manual_seed(17)
    ref, he = torch.rand(2, 1, 3, 64, 64)*2 - 1
    original = StainFlow(cfg)
    def run(retain):
        torch.manual_seed(33)
        model = deepcopy(original)
        calls = []
        model.net.register_forward_pre_hook(lambda *_: calls.append(1))
        stats = flow_update(model, *flow_optimizers(model), ref, he, torch.tensor([0]),
                            amp="fp32", retain_flow_activations=retain)
        assert len(calls) == 5
        assert stats["generator_loss"] == pytest.approx(sum(stats[k] for k in
            ("flow_bridge_loss", "flow_local_dab_loss", "nce_loss", "adversarial_loss")))
        assert stats["non_cfm_grad_norm"] <= stats["cfm_grad_norm"] + 1e-9
        assert stats["cfm_correction_dot"] >= -1e-9
        assert stats["spatial_grad_norm"] > 0 and not stats["generator_update_skipped"]
        return model.state_dict()
    torch.testing.assert_close(run(0), run(2), rtol=0, atol=0)


def test_cumulative_stats_distinguish_opposing_credits_and_rejected_batches():
    from morphoflow_ihc.engine import PPOTrainingDiagnostics
    aggregate = PPOTrainingDiagnostics()
    aggregate.add(dict(signal_fraction=1., paired_sign_conflicts=3, redirected_proposals=2,
                       accepted=1, surrogate_rejected_passes=1), 2)
    result = aggregate.as_dict()
    assert result["paired_credits"] == 4 and result["paired_sign_conflicts"] == 3
    assert result["redirected_proposals"] == 2
    assert result["groups_with_accepted_pass"] == 2 and result["surrogate_rollback_passes"] == 1
