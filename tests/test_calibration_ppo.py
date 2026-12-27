"""Tests for Plan 2a: low-dimensional coarse_4x4 calibration PPO."""
from dataclasses import replace
from pathlib import Path

import pytest
import torch

from morphoflow_ihc.config import read_config
from morphoflow_ihc.engine import flow_optimizers, flow_update
from morphoflow_ihc.model import StainFlow, VelocityPolicy
from morphoflow_ihc.ppo_update import policy_update
from morphoflow_ihc.targets import prepare_paired_dab_targets
from morphoflow_ihc.trajectory import (
    collect,
    paired_expression_reward_components,
    policy_mean_diagnostics,
    reward_reference,
    sample_rgb,
)

ROOT = Path(__file__).resolve().parents[1]


def make_cfg(**overrides):
    base = read_config(ROOT / "configs/mist_her2_formal_v2_cal_ppo.json")
    return replace(
        base,
        crop=64, region=8, reward_region=32, context=16, overlap=8,
        channel_mult=(1, 1), flow_region=8, **overrides,
    )


def test_coarse_4x4_action_grid_is_resolution_invariant():
    cfg = make_cfg()
    policy = VelocityPolicy(cfg)
    for size in (64, 128, 256):
        h = torch.randn(2, 3, size, size)
        z = torch.randn_like(h)
        v = torch.randn_like(h)
        c = torch.softmax(torch.randn(2, 3, size // 4, size // 4), dim=1)
        obs = policy.observation(h, z, v, c, time=0.5)
        assert obs.shape == (2, 13, 4, 4)
        out = policy(obs)
        assert out.shape == (2, 3, 4, 4)


def test_calibration_reward_peaks_at_gt_and_penalizes_errors():
    cfg = make_cfg()
    model = StainFlow(cfg)
    marker = torch.tensor([0])
    ref_state = torch.zeros(1, 3, 64, 64)
    ref_state[:, 1, :32, :] = 0.5
    ref_state[:, 1, 32:, :] = 0.05
    ref_rgb = model.render_state(ref_state)
    prepared = reward_reference(ref_rgb, cfg, marker, he=ref_rgb)

    gt = paired_expression_reward_components(model, ref_rgb, ref_rgb, marker, prepared=prepared)
    assert gt["reward"].item() == pytest.approx(1.0, abs=1e-3)
    assert gt["pos_score"].item() == pytest.approx(1.0, abs=1e-6)
    assert gt["white_fraction"].item() == pytest.approx(0.0, abs=1e-6)

    under = model.render_state(ref_state * 0.2)
    over = model.render_state(torch.clamp(ref_state + 0.35, min=0))
    white = torch.ones_like(ref_rgb)
    for bad in (under, over, white):
        score = paired_expression_reward_components(model, bad, ref_rgb, marker, prepared=prepared)
        assert score["reward"].item() < gt["reward"].item() - 0.1
    assert paired_expression_reward_components(model, white, ref_rgb, marker, prepared=prepared)["white_fraction"].item() > 0.5


def test_calibration_config_validation():
    with pytest.raises(ValueError, match="calibration requires"):
        make_cfg(policy_control_space="all")
    with pytest.raises(ValueError, match="calibration requires"):
        make_cfg(policy_color_style_weight=0.0)
    with pytest.raises(ValueError, match="paired_last requires"):
        make_cfg(policy_counterfactual_sampling="paired_last")


def test_calibration_ppo_end_to_end_collect_update_flow_and_infer():
    cfg = make_cfg(policy_counterfactual_sampling="uniform")
    torch.manual_seed(7)
    model = StainFlow(cfg)
    policy = VelocityPolicy(cfg)
    flow_opt, critic_opt = flow_optimizers(model)
    policy_opt = torch.optim.AdamW(policy.parameters(), lr=cfg.rl_lr, weight_decay=0.0)

    he = torch.rand(1, 3, 64, 64) * 1.4 - 0.7
    ref = torch.rand_like(he) * 1.4 - 0.7
    marker = torch.tensor([0])
    targets = prepare_paired_dab_targets(ref, he, marker, cfg, need_spatial=True, need_tissue_masks=True)

    model.eval().requires_grad_(False)
    with torch.no_grad():
        exp = collect(model, policy, he, ref, marker, paired_targets=targets)
    assert exp[0].shape[-2:] == (4, 4)  # coarse 4x4 observation
    assert exp[2].shape[-2:] == (4, 4)  # 16 action dims per step
    p_stats = policy_update(policy, policy_opt, exp, cfg)
    assert torch.isfinite(torch.tensor(p_stats["reward"]))
    assert p_stats["kl_observation_count"] == cfg.ode_steps

    diag = policy_mean_diagnostics(model, policy, he, ref, marker, torch.randn_like(he), paired_targets=targets)
    assert "mean_action_pos_score" in diag and "mean_action_color_score" in diag

    model.train().requires_grad_(True)
    f_stats = flow_update(model, flow_opt, critic_opt, ref, he, marker, policy=policy, amp="fp32", paired_targets=targets)
    assert f_stats["generator_update_skipped"] == 0
    assert f_stats["critic_update_skipped"] == 0

    with torch.no_grad():
        out = sample_rgb(model.eval(), he, marker, torch.randn_like(he), policy.eval())
        assert out.shape == he.shape and torch.isfinite(out).all()
