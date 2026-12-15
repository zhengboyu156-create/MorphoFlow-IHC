from dataclasses import replace
from unittest.mock import patch

import pytest
import torch

from morphoflow_ihc.config import Config
from morphoflow_ihc.model import StainFlow, VelocityPolicy
from morphoflow_ihc.trajectory import CounterfactualSample, policy_update, sample_full_path_counterfactual


def config():
    return Config(crop=32, region=8, reward_region=16, flow_region=16,
                  context=16, overlap=8, channel_mult=(1, 1), ode_steps=4,
                  policy_trajectory_mode="full_path_counterfactual",
                  policy_reward_mode="regional_mass", flow_space="stain",
                  policy_control_space="dab_only", nce_weight=0, adversarial_weight=0,
                  policy_counterfactual_sampling="uniform",
                  policy_counterfactual_estimator="frozen_flow_cv",
                  policy_sensitivity_exact_probability=0.25)


def inputs():
    return (*(torch.rand(1, 3, 32, 32) * 2 - 1 for _ in range(3)), torch.zeros(1, dtype=torch.long))


@pytest.mark.parametrize("audit", [False, True])
@pytest.mark.parametrize("step", [0, 1, 2])
def test_sensitivity_only_recomputes_when_exact_is_sampled(step, audit):
    cfg = config()
    model = StainFlow(cfg).eval().requires_grad_(False)
    policy = VelocityPolicy(cfg).eval()
    he, reference, noise, marker = inputs()
    model.cfg = replace(cfg, policy_counterfactual_sampling="all", policy_counterfactual_estimator="exact")
    torch.manual_seed(91)
    full = sample_full_path_counterfactual(model, policy, he, marker, noise, reference)
    model.cfg = cfg
    torch.manual_seed(91)
    with patch("torch.multinomial", return_value=torch.tensor([step])), \
            patch("torch.rand", return_value=torch.tensor(0.0 if audit else 1.0)), \
            patch.object(model, "velocity", wraps=model.velocity) as velocity:
        result = sample_full_path_counterfactual(model, policy, he, marker, noise, reference)
    assert velocity.call_count == 4 + (3 - step if audit else 0)
    sample = result[7]
    assert sample.approximate and sample.exact_probability == 0.25
    for actual, expected in zip(result[:4], full[:4]):
        torch.testing.assert_close(actual, expected[step:step + 1])
    if audit:
        torch.testing.assert_close(sample.exact_advantage, full[4][step])
        torch.testing.assert_close(sample.exact_quality, full[6][step])
    else:
        assert sample.exact_advantage is None and sample.exact_quality is None
    stats = policy_update(policy, torch.optim.AdamW(policy.parameters(), lr=0), result, cfg, passes=1)
    assert stats["sensitivity_exact_sampled"] == int(audit)


def test_last_step_and_probability_one_use_exact_path():
    cfg = config()
    model = StainFlow(cfg).eval().requires_grad_(False)
    policy = VelocityPolicy(cfg).eval()
    he, reference, noise, marker = inputs()
    for step, probability in ((3, 0.25), (0, 1.0)):
        model.cfg = replace(cfg, policy_sensitivity_exact_probability=probability)
        with patch("torch.multinomial", return_value=torch.tensor([step])), \
                patch.object(model, "velocity", wraps=model.velocity) as velocity:
            result = sample_full_path_counterfactual(model, policy, he, marker, noise, reference)
        assert not result[7].approximate
        assert velocity.call_count == 4 + (3 - step)


def test_control_variate_matches_exact_loss_and_gradients_even_with_clipping():
    cfg = config()
    model = StainFlow(cfg).eval().requires_grad_(False)
    policy = VelocityPolicy(cfg).eval()
    he, reference, noise, marker = inputs()
    result = list(sample_full_path_counterfactual(model, policy, he, marker, noise, reference)[:7])
    # Use opposing signs and ratios outside the PPO clip interval.
    result[3] = result[3] - torch.linspace(-0.5, 0.5, result[3].numel()).reshape_as(result[3])
    result[4] = torch.randn_like(result[4]) * 1e-5
    result[6] = torch.full_like(result[6], 0.8)
    step = 0
    approximate = tuple(t[step:step + 1] for t in result)
    exact_adv = -2 * approximate[4][0]
    exact_quality = torch.full_like(approximate[6][0], 0.6)
    optimizer = torch.optim.AdamW(policy.parameters(), lr=0, weight_decay=0)

    def loss_and_grad(experience, settings):
        stats = policy_update(policy, optimizer, experience, settings, passes=1)
        return stats["policy_loss"], torch.cat([p.grad.flatten() for p in policy.parameters()])

    base_sample = CounterfactualSample(step, 0.25, 4)
    exact_data = list(approximate)
    exact_data[4], exact_data[6] = exact_adv[None], exact_quality[None]
    exact_loss, exact_grad = loss_and_grad((*exact_data, base_sample),
                                         replace(cfg, policy_counterfactual_estimator="exact"))
    q = cfg.policy_sensitivity_exact_probability
    no_audit = replace(base_sample, approximate=True, exact_probability=q)
    audited = replace(no_audit, exact_advantage=exact_adv, exact_quality=exact_quality)
    a_loss, a_grad = loss_and_grad((*approximate, no_audit), cfg)
    b_loss, b_grad = loss_and_grad((*approximate, audited), cfg)
    assert (1 - q) * a_loss + q * b_loss == pytest.approx(exact_loss, rel=3e-5, abs=1e-10)
    torch.testing.assert_close((1 - q) * a_grad + q * b_grad, exact_grad, rtol=3e-4, atol=2e-8)


def test_sensitivity_configuration_validation():
    with pytest.raises(ValueError, match="requires sampled"):
        replace(config(), policy_counterfactual_sampling="all")
    with pytest.raises(ValueError, match="exact_probability"):
        replace(config(), policy_sensitivity_exact_probability=0)


@pytest.mark.parametrize("mode", ["uniform", "cost_adaptive"])
def test_sensitivity_joint_update_is_finite(mode):
    from morphoflow_ihc.engine import flow_optimizers, flow_update

    cfg = replace(config(), policy_counterfactual_sampling=mode)
    model, policy = StainFlow(cfg), VelocityPolicy(cfg)
    flow_optimizer, critic_optimizer = flow_optimizers(model)
    policy_optimizer = torch.optim.AdamW(policy.parameters(), lr=cfg.rl_lr, weight_decay=0)
    he, reference, noise, marker = inputs()
    model.eval().requires_grad_(False)
    with torch.no_grad():
        experience = sample_full_path_counterfactual(model, policy, he, marker, noise, reference)
    policy_stats = policy_update(policy, policy_optimizer, experience, cfg, passes=1)
    model.train().requires_grad_(True)
    flow_stats = flow_update(model, flow_optimizer, critic_optimizer, reference, he, marker,
                             policy=policy, amp="fp32")
    assert torch.isfinite(torch.tensor(policy_stats["policy_loss"]))
    assert all(torch.isfinite(torch.as_tensor(value)) for value in flow_stats.values())
