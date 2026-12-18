from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

from morphoflow_ihc.config import Config, read_config
from morphoflow_ihc.spatial_dab import (
    _balanced_pixel_weights, _local_extrema, _ridge_structure_distance, _ridge_tolerant_distance, _ridge_weights,
    prepare_spatial_dab_target, spatial_dab_error,
)


def test_ridge_weights_are_bounded_and_preserve_background():
    dab = torch.zeros(1, 1, 32, 32)
    dab[..., 8:24, 15:17] = 0.8
    scale = torch.tensor(0.35).view(1, 1, 1, 1)
    base = _balanced_pixel_weights(dab, torch.ones_like(dab), scale)
    weights = _ridge_weights(dab, scale, base)
    torch.testing.assert_close(weights.sum(), torch.tensor(1.0))
    assert (weights > 0).all()
    ratio = weights / base
    assert ratio.max() / ratio.min() <= 2.00001


def test_ridge_distance_penalizes_missing_and_spurious_stain():
    target = torch.zeros(1, 1, 32, 32)
    target[..., 5:27, 5:27] = 0.8
    target[..., 8:24, 8:24] = 0
    wrong = target.clone()
    wrong[..., 10:22, 10:22] = 0.8
    missing = torch.zeros_like(target, requires_grad=True)
    assert _ridge_structure_distance(target - target).max() == 0
    assert _ridge_structure_distance(wrong - target).mean() > 0
    loss = _ridge_structure_distance(missing - target).mean()
    loss.backward()
    assert torch.isfinite(missing.grad).all() and missing.grad.abs().sum() > 0


def test_local_tolerance_preserves_identity_and_penalizes_wrong_structure():
    target = torch.zeros(1, 1, 32, 32)
    target[..., 5:27, 5:27] = 0.8
    target[..., 8:24, 8:24] = 0
    lo, hi = _local_extrema(target)
    shifted = torch.roll(target, 1, -1).requires_grad_()
    wrong = torch.zeros_like(target)
    wrong[..., 11:21, 5:27] = 0.8
    assert _ridge_tolerant_distance(target, target, lo, hi).max() == 0
    close = _ridge_tolerant_distance(shifted, target, lo, hi).mean()
    far = _ridge_tolerant_distance(wrong, target, lo, hi).mean()
    assert 0 < close < far
    close.backward()
    assert torch.isfinite(shifted.grad).all()


def test_ridge_target_reused_and_spatial_error_is_finite():
    cfg = Config(markers={"HER2": 0.35}, crop=32, region=8, reward_region=16,
                 flow_region=16, context=16, overlap=8, channel_mult=(1, 1),
                 flow_space="stain", spatial_dab_metric="od_ridge",
                 dab_alignment_max_shift=4, dab_alignment_tile_size=32,
                 dab_alignment_confidence_mode="separated_peak")
    torch.manual_seed(42)
    he, ref = (torch.rand(1, 3, 32, 32) * 2 - 1 for _ in range(2))
    dab = torch.rand(1, 1, 32, 32)
    target = prepare_spatial_dab_target(he, ref, dab, cfg, torch.zeros(1, dtype=torch.long))
    predicted = dab.clone().requires_grad_()
    loss = spatial_dab_error(predicted, target).mean()
    loss.backward()
    assert torch.isfinite(loss) and torch.isfinite(predicted.grad).all()
    exact = target.dab.repeat_interleave(2, -2).repeat_interleave(2, -1)
    assert spatial_dab_error(exact, target).max() == 0


def test_ridge_profile_only_changes_local_metric():
    root = Path(__file__).resolve().parents[1] / "configs"
    base = read_config(root / "mist_her2_spatial_dab_sensitivity_stable.json")
    ridge = read_config(root / "mist_her2_spatial_dab_ridge_pilot.json")
    assert ridge == replace(base, spatial_dab_metric="od_ridge")
    with pytest.raises(ValueError):
        replace(ridge, flow_space="rgb")


def test_ridge_joint_update_cpu():
    from morphoflow_ihc.engine import flow_optimizers, flow_update
    from morphoflow_ihc.model import StainFlow, VelocityPolicy
    from morphoflow_ihc.trajectory import collect, policy_update, prepare_paired_dab_targets

    torch.manual_seed(17)
    cfg = Config(markers={"HER2": 0.35}, crop=32, region=8, reward_region=16,
                 flow_region=16, context=16, overlap=8, channel_mult=(1, 1),
                 flow_space="stain", spatial_dab_metric="od_ridge",
                 dab_alignment_max_shift=4, dab_alignment_tile_size=32,
                 dab_alignment_confidence_mode="separated_peak", policy_target_kl=0.05,
                 flow_dab_spatial_weight=0.125, policy_dab_spatial_weight=0.25,
                 policy_trajectory_mode="full_path_counterfactual",
                 policy_reward_mode="regional_mass", policy_control_space="dab_only",
                 policy_counterfactual_sampling="uniform")
    model, policy = StainFlow(cfg), VelocityPolicy(cfg)
    he, ref = (torch.rand(1, 3, 32, 32) * 2 - 1 for _ in range(2))
    marker = torch.zeros(1, dtype=torch.long)
    targets = prepare_paired_dab_targets(ref, he, marker, cfg, need_spatial=True)
    model.eval().requires_grad_(False)
    with torch.no_grad():
        experience = collect(model, policy, he, ref, marker, direct=False, paired_targets=targets)
    stats = policy_update(policy, torch.optim.AdamW(policy.parameters(), lr=cfg.rl_lr), experience, cfg)
    assert stats["kl"] <= cfg.policy_target_kl
    model.train().requires_grad_(True)
    flow, critic = flow_optimizers(model)
    result = flow_update(model, flow, critic, ref, he, marker, policy=policy,
                         amp="fp32", paired_targets=targets)
    assert torch.isfinite(torch.tensor(result["flow_loss"]))
