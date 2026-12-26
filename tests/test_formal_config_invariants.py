"""Invariants that the formal training configurations must satisfy."""
from dataclasses import replace
from pathlib import Path

import pytest
import torch

from morphoflow_ihc.anchored import anchored_depth_update, anchored_update
from morphoflow_ihc.config import read_config

ROOT = Path(__file__).resolve().parents[1]
FORMAL_CONFIGS = ("configs/mist_her2_formal_v2.json", "configs/universal_ihc_v2.json")


@pytest.mark.parametrize("name", FORMAL_CONFIGS)
def test_formal_anchor_budget_is_scale_invariant(name):
    # Adam is invariant to a global gradient scale. An absolute floor would make
    # the auxiliary/CFM direction ratio drift as the CFM gradient shrinks.
    cfg = read_config(ROOT / name)
    assert cfg.anchor_budget_floor == 0.0
    assert cfg.anchor_budget_scale == 1.0
    assert cfg.global_dab_mask_mode == "union"
    assert cfg.dab_alignment_confidence_mode == "unregistered"
    assert cfg.dab_alignment_max_shift == 0
    assert 0.0 < cfg.policy_quality_tolerance <= 0.1


def test_ppo_quality_slack_scales_proportionally_with_advantage(monkeypatch):
    import morphoflow_ihc.ppo_update as ppo_update
    from morphoflow_ihc.depth_ppo import DepthRollout
    from morphoflow_ihc.model import VelocityPolicy

    cfg = replace(
        read_config(ROOT / "configs/mist_her2_formal_v2.json"),
        crop=32, region=8, reward_region=16, context=16, overlap=8,
        channel_mult=(1, 1), flow_region=8, policy_counterfactual_sampling="all",
        policy_quality_tolerance=0.05,
    )
    torch.manual_seed(0)
    policy = VelocityPolicy(cfg)
    obs = torch.randn(cfg.ode_steps, 2, 13, 4, 4)
    means = torch.zeros(cfg.ode_steps, 2, 1, 4, 4)
    actions = torch.randn_like(means) * 0.1
    # Tiny quality advantage (~1e-6) must NOT accept a 1e-4 quality regression!
    da = torch.full((cfg.ode_steps, 2), 1e-5)
    qa = torch.full((cfg.ode_steps, 2), -1e-6)
    rollout = DepthRollout(obs, means, tuple(range(cfg.ode_steps)), actions, da, qa, torch.ones(2))
    opt = torch.optim.AdamW(policy.parameters(), lr=1e-3, weight_decay=0.0)
    # Force acceptable() to test a regression of 5e-5 (50x |qa|, yet < 0.001).
    orig_joint = ppo_update.joint_surrogates
    calls = {"n": 0}
    def spy_joint(*args, **kwargs):
        d, q = orig_joint(*args, **kwargs)
        calls["n"] += 1
        if calls["n"] >= 2:
            return d - 1e-4, (-qa.mean()) + 5e-5
        return d, q
    monkeypatch.setattr(ppo_update, "joint_surrogates", spy_joint)
    stats = ppo_update.policy_update(policy, opt, rollout, cfg, passes=1)
    assert stats["accepted"] == 0 and stats["surrogate_rejected_passes"] == 1


@pytest.mark.parametrize("factor", [1e-3, 0.1, 10.0])
def test_anchored_update_direction_does_not_depend_on_gradient_scale(factor):
    torch.manual_seed(0)
    cfm, dab, aux = (torch.randn(64, dtype=torch.float64) for _ in range(3))
    dab = dab * 40
    update, stats = anchored_update(cfm, dab, aux)
    scaled, scaled_stats = anchored_update(cfm * factor, dab * factor, aux * factor)
    torch.testing.assert_close(scaled, update * factor)
    ratio = stats["non_cfm_grad_norm"] / stats["cfm_grad_norm"]
    torch.testing.assert_close(scaled_stats["non_cfm_grad_norm"] / scaled_stats["cfm_grad_norm"], ratio)


def test_anchored_depth_update_direction_does_not_depend_on_gradient_scale():
    torch.manual_seed(1)
    cfm, local, global_dab, aux = (torch.randn(64, dtype=torch.float64) for _ in range(4))
    update, _ = anchored_depth_update(cfm, local * 30, global_dab * 5, aux)
    scaled, _ = anchored_depth_update(cfm * 0.01, local * 0.3, global_dab * 0.05, aux * 0.01)
    torch.testing.assert_close(scaled, update * 0.01)
