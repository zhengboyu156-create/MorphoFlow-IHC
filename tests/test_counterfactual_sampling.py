from dataclasses import replace
from unittest.mock import patch

import pytest
import torch

from morphoflow_ihc.config import Config
from morphoflow_ihc.engine import open_checkpoint, save_checkpoint
from morphoflow_ihc.model import StainFlow, VelocityPolicy
from morphoflow_ihc.trajectory import (
    counterfactual_probabilities, policy_update, sample_full_path_counterfactual,
)


def config():
    return Config(crop=32, region=8, reward_region=16, flow_region=16,
                  context=16, overlap=8, channel_mult=(1, 1), ode_steps=4,
                  policy_trajectory_mode="full_path_counterfactual",
                  policy_reward_mode="regional_mass", flow_space="stain",
                  policy_control_space="dab_only", nce_weight=0, adversarial_weight=0)


@pytest.mark.parametrize("mode", ["uniform", "cost_adaptive"])
def test_sampling_matches_selected_full_path_and_reduces_calls(mode):
    cfg = replace(config(), policy_counterfactual_sampling=mode)
    model = StainFlow(cfg).eval().requires_grad_(False)
    policy = VelocityPolicy(cfg).eval()
    he, ref, noise = (torch.rand(1, 3, 32, 32) * 2 - 1 for _ in range(3))
    marker = torch.zeros(1, dtype=torch.long)
    full_cfg = model.cfg.policy_counterfactual_sampling
    model.cfg.policy_counterfactual_sampling = "all"
    torch.manual_seed(81)
    full = sample_full_path_counterfactual(model, policy, he, marker, noise, ref)
    model.cfg.policy_counterfactual_sampling = full_cfg
    for step in range(4):
        torch.manual_seed(81)
        with patch("torch.multinomial", return_value=torch.tensor([step])), \
                patch.object(model, "velocity", wraps=model.velocity) as velocity:
            sampled = sample_full_path_counterfactual(model, policy, he, marker, noise, ref)
        assert velocity.call_count == 4 + (3 - step)
        for actual, expected in zip(sampled[:7], full):
            torch.testing.assert_close(actual, expected[step:step + 1])
        assert sampled[7].step == step
        assert sampled[7].probability > 0
        optimizer = torch.optim.AdamW(policy.parameters(), lr=0, weight_decay=0)
        stats = policy_update(policy, optimizer, sampled, cfg, passes=1)
        assert stats["counterfactual_importance_weight"] == pytest.approx(
            1 / (4 * sampled[7].probability)
        )


def test_probabilities_and_importance_preserve_full_surrogate_expectation():
    cfg = replace(config(), policy_counterfactual_sampling="cost_adaptive")
    probabilities = counterfactual_probabilities(cfg, [1, 4, 9, 16])
    assert probabilities.sum().item() == pytest.approx(1)
    assert (probabilities >= cfg.policy_sampling_uniform_mix / 4).all()
    values = torch.tensor([0.8, -0.4, 0.2, 1.1], dtype=torch.float64)
    torch.testing.assert_close((probabilities * values / (4 * probabilities)).sum(), values.mean())
    uniform = counterfactual_probabilities(replace(cfg, policy_counterfactual_sampling="uniform"))
    torch.testing.assert_close(uniform, torch.full_like(uniform, 0.25))
    with pytest.raises(ValueError):
        counterfactual_probabilities(cfg, [1, float("nan"), 1, 1])


def test_adaptive_history_checkpoint_roundtrip(tmp_path):
    cfg = replace(config(), policy_counterfactual_sampling="cost_adaptive")
    model, policy = StainFlow(cfg), VelocityPolicy(cfg)
    policy.counterfactual_second_moments = [0.1, 0.2, 0.3, 0.4]
    optimizer = torch.optim.AdamW(policy.parameters())
    path = tmp_path / "sample.pt"
    save_checkpoint(path, model, optimizer, 5, "rl", policy)
    _, restored, _ = open_checkpoint(path, "cpu")
    assert restored.counterfactual_second_moments == policy.counterfactual_second_moments
    torch.testing.assert_close(counterfactual_probabilities(cfg, restored.counterfactual_second_moments),
                               counterfactual_probabilities(cfg, policy.counterfactual_second_moments))


def test_sampling_configuration_rejects_unsupported_objective():
    with pytest.raises(ValueError, match="Sampled counterfactuals"):
        Config(policy_counterfactual_sampling="uniform")
    with pytest.raises(ValueError, match="policy_sampling_uniform_mix"):
        replace(config(), policy_sampling_uniform_mix=0)


def test_weighted_sample_losses_recover_full_ppo_loss():
    from morphoflow_ihc.trajectory import CounterfactualSample

    cfg = config()
    model = StainFlow(cfg).eval().requires_grad_(False)
    policy = VelocityPolicy(cfg).eval()
    he, ref, noise = (torch.rand(1, 3, 32, 32) * 2 - 1 for _ in range(3))
    full = sample_full_path_counterfactual(model, policy, he, torch.zeros(1, dtype=torch.long), noise, ref)
    optimizer = torch.optim.AdamW(policy.parameters(), lr=0, weight_decay=0)
    full_loss = policy_update(policy, optimizer, full, cfg, passes=1)["policy_loss"]
    sampled_cfg = replace(cfg, policy_counterfactual_sampling="cost_adaptive")
    probabilities = counterfactual_probabilities(sampled_cfg, [1, 2, 3, 4])
    estimate = 0
    for step, probability in enumerate(probabilities.tolist()):
        experience = tuple(tensor[step:step + 1] for tensor in full)
        experience += (CounterfactualSample(step, probability, 4),)
        loss = policy_update(policy, optimizer, experience, sampled_cfg, passes=1)["policy_loss"]
        estimate += probability * loss
    assert estimate == pytest.approx(full_loss, rel=3e-5, abs=1e-9)


def test_importance_weighted_policy_gradients_match_before_clipping():
    from morphoflow_ihc.trajectory import CounterfactualSample

    cfg = config()
    model = StainFlow(cfg).eval().requires_grad_(False)
    policy = VelocityPolicy(cfg).eval()
    he, ref, noise = (torch.rand(1, 3, 32, 32) * 2 - 1 for _ in range(3))
    full = list(sample_full_path_counterfactual(model, policy, he, torch.zeros(1, dtype=torch.long), noise, ref))
    full[4] = torch.randn_like(full[4]) * 1e-5
    full[6] = torch.ones_like(full[6])
    optimizer = torch.optim.AdamW(policy.parameters(), lr=0, weight_decay=0)

    def gradients(experience, settings):
        policy_update(policy, optimizer, experience, settings, passes=1)
        return torch.cat([p.grad.flatten() for p in policy.parameters()])

    expected = gradients(tuple(full), cfg)
    sampled_cfg = replace(cfg, policy_counterfactual_sampling="cost_adaptive")
    probabilities = counterfactual_probabilities(sampled_cfg, [1, 2, 3, 4]).tolist()
    actual = torch.zeros_like(expected)
    for step, probability in enumerate(probabilities):
        experience = tuple(tensor[step:step + 1] for tensor in full)
        experience += (CounterfactualSample(step, probability, 4),)
        actual += probability * gradients(experience, sampled_cfg)
    torch.testing.assert_close(actual, expected, rtol=2e-4, atol=2e-8)
