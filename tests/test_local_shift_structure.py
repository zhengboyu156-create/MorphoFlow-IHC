from dataclasses import replace

import pytest
import torch

from morphoflow_ihc.config import Config
from morphoflow_ihc.spatial_dab import _local_shift_structure_distance, _structure_distance


def test_local_shift_preserves_identity_and_reduces_small_translation_error():
    torch.manual_seed(7)
    target = torch.rand(1, 1, 32, 32)
    shifted = torch.roll(target, (2, -2), (-2, -1)).requires_grad_()
    assert _local_shift_structure_distance(target, target).max() == 0
    local = _local_shift_structure_distance(shifted, target)
    pointwise = _structure_distance(shifted - target)
    assert local[..., 5:-5, 5:-5].mean() < pointwise[..., 5:-5, 5:-5].mean() * 0.3
    local.mean().backward()
    assert torch.isfinite(shifted.grad).all()


def test_local_shift_does_not_make_wrong_structure_free():
    target = torch.zeros(1, 1, 32, 32)
    target[..., 5:27, 5:27] = 0.8
    target[..., 8:24, 8:24] = 0
    shifted = torch.roll(target, (2, 0), (-2, -1))
    stripe = torch.zeros_like(target)
    stripe[..., 9:23, 5:27] = 0.8
    assert _local_shift_structure_distance(shifted, target).mean() < _local_shift_structure_distance(stripe, target).mean()


def test_offset_loop_matches_batched_values_and_gradients():
    import torch.nn.functional as F
    from morphoflow_ihc.spatial_dab import _structure_derivatives

    torch.manual_seed(33)
    predicted = torch.rand(2, 1, 19, 23, requires_grad=True)
    target = torch.rand(2, 1, 19, 23, requires_grad=True)
    pf = torch.cat((predicted, _structure_derivatives(predicted)), dim=1)
    tf = torch.cat((target, _structure_derivatives(target)), dim=1)
    padded = F.pad(tf, (2,) * 4, mode="replicate")
    offsets = [(dy, dx) for dy in (-2, 0, 2) for dx in (-2, 0, 2)]
    shifted = torch.cat([padded[..., 2+dy:21+dy, 2+dx:25+dx] for dy, dx in offsets])
    residual = pf.repeat(9, 1, 1, 1) - shifted
    energy = residual[:, :5].square().sum(1, keepdim=True) + 2 * residual[:, 5:].square()
    costs = F.avg_pool2d(energy / (torch.sqrt(1 + energy) + 1), 5, 1, 2, count_include_pad=False)
    costs = costs.reshape(9, 2, 1, 19, 23)
    y = torch.arange(19).view(1, 1, 19, 1)
    x = torch.arange(23).view(1, 1, 1, 23)
    reference = torch.stack([
        (costs[i] + 0.001 * (dy*dy + dx*dx) / 4).masked_fill(
            ~((y+dy >= 0) & (y+dy < 19) & (x+dx >= 0) & (x+dx < 23)), torch.inf
        ) for i, (dy, dx) in enumerate(offsets)
    ]).amin(0)
    actual = _local_shift_structure_distance(predicted, target)
    torch.testing.assert_close(actual, reference)
    g1 = torch.autograd.grad(actual.mean(), (predicted, target), retain_graph=True)
    g2 = torch.autograd.grad(reference.mean(), (predicted, target))
    for a, b in zip(g1, g2):
        torch.testing.assert_close(a, b, atol=1e-7, rtol=1e-5)


def test_local_shift_configuration_requires_stain_space():
    cfg = Config(flow_space="stain", spatial_dab_metric="od_local_shift")
    assert cfg.spatial_dab_metric == "od_local_shift"
    with pytest.raises(ValueError):
        replace(cfg, flow_space="rgb")


def test_pilot_profile_keeps_existing_loss_weights():
    from pathlib import Path
    from morphoflow_ihc.config import read_config

    root = Path(__file__).resolve().parents[1] / "configs"
    stable = read_config(root / "mist_her2_spatial_dab_sensitivity_stable.json")
    pilot = read_config(root / "mist_her2_spatial_dab_local_shift_pilot.json")
    assert pilot == replace(stable, spatial_dab_metric="od_local_shift")


def test_local_shift_joint_cpu_update():
    from morphoflow_ihc.engine import flow_optimizers, flow_update
    from morphoflow_ihc.model import StainFlow, VelocityPolicy
    from morphoflow_ihc.trajectory import collect, policy_update, prepare_paired_dab_targets

    torch.manual_seed(17)
    cfg = Config(markers={"HER2": 0.35}, crop=32, region=8, reward_region=16,
                 flow_region=16, context=16, overlap=8, channel_mult=(1, 1),
                 flow_space="stain", spatial_dab_metric="od_local_shift",
                 dab_alignment_max_shift=4, dab_alignment_tile_size=32,
                 dab_alignment_confidence_mode="separated_peak", policy_target_kl=0.05,
                 flow_dab_spatial_weight=0.125, policy_dab_spatial_weight=0.25,
                 policy_trajectory_mode="full_path_counterfactual",
                 policy_reward_mode="regional_mass", policy_control_space="dab_only",
                 policy_counterfactual_sampling="uniform")
    model, policy = StainFlow(cfg), VelocityPolicy(cfg)
    he, reference = (torch.rand(1, 3, 32, 32) * 2 - 1 for _ in range(2))
    marker = torch.zeros(1, dtype=torch.long)
    targets = prepare_paired_dab_targets(reference, he, marker, cfg, need_spatial=True)
    model.eval().requires_grad_(False)
    with torch.no_grad():
        experience = collect(model, policy, he, reference, marker, direct=False, paired_targets=targets)
    stats = policy_update(policy, torch.optim.AdamW(policy.parameters(), lr=cfg.rl_lr), experience, cfg)
    assert stats["kl"] <= cfg.policy_target_kl
    model.train().requires_grad_(True)
    flow, critic = flow_optimizers(model)
    result = flow_update(model, flow, critic, reference, he, marker, policy=policy,
                         amp="fp32", paired_targets=targets)
    assert torch.isfinite(torch.tensor(result["flow_loss"]))
