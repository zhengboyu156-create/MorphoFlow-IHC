from dataclasses import replace

import pytest
import torch
from torch import nn

from morphoflow_ihc.config import Config, read_config
from morphoflow_ihc.spatial_dab import (
    _alignment_confidence, _separated_alignment_confidence, prepare_spatial_dab_target,
)
from morphoflow_ihc.trajectory import _bounded_policy_step, action_kl, policy_mean_action


class ConstantPolicy(nn.Module):
    def __init__(self):
        super().__init__()
        self.value = nn.Parameter(torch.zeros(1, 3, 1, 1))

    def forward(self, observation):
        return self.value.expand(observation.shape[0], 3, *observation.shape[-2:])


def test_separated_peak_distinguishes_broad_peak_from_repeated_structure():
    axis = torch.arange(-8, 9, dtype=torch.float32)
    y, x = torch.meshgrid(axis, axis, indexing="ij")
    broad = (0.95 - 0.012 * (x.square() + y.square())).clamp_min(0)
    repeated = broad.clone()
    repeated[1, 1] = 0.95
    flat = torch.zeros_like(broad)
    scores = torch.stack([broad, repeated, flat]).flatten(1)
    _, _, old = _alignment_confidence(scores)
    _, _, new = _separated_alignment_confidence(scores)
    assert new[0] > old[0] * 2
    assert new[1] < 1e-6
    assert new[2] == 0


def test_separated_mode_recovers_known_shift_and_keeps_blank_uncertain():
    from morphoflow_ihc.quality import decode_stain_state, stain_basis
    from morphoflow_ihc.trajectory import rgb_to_dab
    from morphoflow_ihc.spatial_dab import spatial_dab_error

    cfg = Config(markers={"HER2": 0.35}, crop=128, region=16, reward_region=32,
                 flow_region=16, context=32, overlap=16, channel_mult=(1, 1),
                 flow_space="stain", dab_alignment_tile_size=128,
                 dab_alignment_max_shift=16, dab_alignment_confidence_mode="separated_peak")
    torch.manual_seed(43)
    h = 0.1 + 0.7 * torch.rand(1, 1, 128, 128)
    dab = torch.zeros_like(h)
    he = decode_stain_state(torch.cat((h, dab, dab), dim=1), stain_basis(cfg))
    shifted = torch.roll(he, (8, -6), (-2, -1))
    target = prepare_spatial_dab_target(he, shifted, rgb_to_dab(shifted, cfg), cfg, torch.zeros(1, dtype=torch.long))
    torch.testing.assert_close(target.shift_xy, torch.tensor([[-6., 8.]]), atol=2, rtol=0)
    dab[:, :, 35:85, 40:80] = 0.6
    reference = decode_stain_state(torch.cat((h, dab, torch.zeros_like(dab)), dim=1), stain_basis(cfg))
    shifted = torch.roll(reference, (8, -6), (-2, -1))
    target = prepare_spatial_dab_target(he, shifted, rgb_to_dab(shifted, cfg), cfg, torch.zeros(1, dtype=torch.long))
    assert spatial_dab_error(dab, target) < spatial_dab_error(torch.roll(dab, (8, -6), (-2, -1)), target)
    blank = torch.ones_like(he)
    target = prepare_spatial_dab_target(blank, blank, rgb_to_dab(blank, cfg), cfg, torch.zeros(1, dtype=torch.long))
    assert target.confidence.max() < 1e-4


def test_uncertain_shift_is_not_applied_at_full_strength(monkeypatch):
    import morphoflow_ihc.spatial_dab as spatial

    cfg = Config(markers={"HER2": 0.35}, crop=128, region=16, reward_region=32,
                 flow_region=16, context=32, overlap=16, channel_mult=(1, 1),
                 flow_space="stain", dab_alignment_tile_size=128,
                 dab_alignment_max_shift=16, dab_alignment_confidence_mode="separated_peak")

    def weak_peak(source, target, origins, tile, margin):
        scores = source.new_full((1, len(origins), 17 * 17), -0.8)
        scores[..., 8 * 17 + 12] = 0.01
        return scores

    monkeypatch.setattr(spatial, "_tile_correlations", weak_peak)
    image = torch.zeros(1, 3, 128, 128)
    dab = torch.linspace(0, 1, 128).view(1, 1, 1, 128).expand(1, 1, 128, 128)
    target = spatial.prepare_spatial_dab_target(image, image, dab, cfg, torch.zeros(1, dtype=torch.long))
    assert 0 < target.confidence.max() <= 0.01
    assert (target.dab - target.unregistered_dab).abs().max() < 0.002


def test_ppo_backtracking_bounds_joint_kl_and_preserves_optimizer_progress():
    cfg = Config(policy_control_space="dab_only", flow_space="stain", policy_target_kl=0.05)
    policy = ConstantPolicy()
    obs = torch.zeros(2, 4, 3, 3)
    old = policy_mean_action(policy, obs, cfg).detach().clone()
    optimizer = torch.optim.AdamW(policy.parameters(), lr=1.0, weight_decay=0)
    (-policy.value[:, 1].sum()).backward()
    kl, proposed, scale, accepted = _bounded_policy_step(policy, optimizer, obs, old, cfg)
    assert accepted and 0 < scale < 1 and proposed > cfg.policy_target_kl
    assert 0 < float(kl) <= cfg.policy_target_kl
    assert float(action_kl(policy, obs, old, cfg)) == pytest.approx(float(kl))
    assert optimizer.state[policy.value]["step"] == 1
    # The second pass is constrained against the same rollout, not the last pass.
    optimizer.zero_grad()
    (-policy.value[:, 1].sum()).backward()
    kl, _, _, _ = _bounded_policy_step(policy, optimizer, obs, old, cfg)
    assert float(kl) <= cfg.policy_target_kl


def test_nonfinite_proposal_restores_parameters_and_optimizer(monkeypatch):
    import morphoflow_ihc.trajectory as trajectory

    cfg = Config(policy_control_space="dab_only", flow_space="stain", policy_target_kl=0.05)
    policy = ConstantPolicy()
    obs = torch.zeros(1, 4, 2, 2)
    old = policy_mean_action(policy, obs, cfg).detach().clone()
    optimizer = torch.optim.AdamW(policy.parameters(), lr=1)
    before = policy.value.detach().clone()
    policy.value.sum().backward()
    monkeypatch.setattr(trajectory, "action_kl", lambda *args: torch.tensor(float("nan")))
    with pytest.raises(FloatingPointError, match="Nonfinite proposed"):
        _bounded_policy_step(policy, optimizer, obs, old, cfg)
    torch.testing.assert_close(policy.value, before)
    assert not optimizer.state


def test_stable_profile_and_validation():
    from pathlib import Path
    cfg = read_config(Path(__file__).resolve().parents[1] / "configs/mist_her2_spatial_dab_sensitivity_stable.json")
    assert cfg.policy_target_kl == 0.05
    assert cfg.dab_alignment_confidence_mode == "separated_peak"
    assert cfg.policy_counterfactual_estimator == "frozen_flow_cv"
    for value in (0, -1, float("nan"), float("inf"), True):
        with pytest.raises(ValueError, match="policy_target_kl"):
            replace(cfg, policy_target_kl=value)
    with pytest.raises(ValueError, match="confidence mode"):
        replace(cfg, dab_alignment_confidence_mode="invalid")


def test_explicit_checkpoint_migration_preserves_source_and_flow(tmp_path):
    from dataclasses import asdict
    import json
    from morphoflow_ihc.engine import open_checkpoint, save_checkpoint
    from morphoflow_ihc.model import StainFlow, VelocityPolicy
    from scripts.migrate_policy_stability_checkpoint import migrate, sha256

    cfg = Config(markers={"HER2": 0.35}, crop=32, region=8, reward_region=16,
                 flow_region=16, context=16, overlap=8, channel_mult=(1, 1),
                 flow_space="stain", policy_control_space="dab_only",
                 policy_trajectory_mode="full_path_counterfactual",
                 policy_reward_mode="regional_mass")
    model, policy = StainFlow(cfg), VelocityPolicy(cfg)
    flow = torch.optim.AdamW(model.parameters())
    critic = torch.optim.AdamW(model.critic.parameters())
    ppo = torch.optim.AdamW(policy.parameters())
    sum(p.sum() for p in policy.parameters()).backward()
    ppo.step()
    source, destination = tmp_path / "source.pt", tmp_path / "new.pt"
    save_checkpoint(source, model, ppo, 42, "rl", policy, critic, "ppo", flow,
                    run={"schedule": "joint_flow_ppo_each_batch_v1"})
    original_hash = sha256(source)
    updated = replace(cfg, dab_alignment_confidence_mode="separated_peak", policy_target_kl=0.05)
    profile = tmp_path / "config.json"
    profile.write_text(json.dumps(asdict(updated)))
    record = migrate(source, destination, profile)
    assert sha256(source) == original_hash == record["source_sha256"]
    loaded, _, state = open_checkpoint(destination, torch.device("cpu"))
    assert loaded.cfg == updated and state["step"] == 42
    assert state["optimizer"]["state"] == {}
    assert state["flow_optimizer"] == flow.state_dict()
    assert state["critic_optimizer"] == critic.state_dict()
    with pytest.raises(ValueError, match="new files"):
        migrate(source, destination, profile)
    profile.write_text(json.dumps(asdict(replace(updated, rl_lr=0.001))))
    with pytest.raises(ValueError, match="Only the two"):
        migrate(source, tmp_path / "bad.pt", profile)


def test_training_crop_audit_reports_both_modes(monkeypatch, tmp_path):
    from dataclasses import asdict
    import json
    import scripts.audit_alignment_confidence as audit_script

    cfg = Config(markers={"HER2": 0.35}, crop=32, region=8, reward_region=16,
                 flow_region=16, context=16, overlap=8, channel_mult=(1, 1),
                 flow_space="stain", dab_alignment_max_shift=4, dab_alignment_tile_size=32)
    profile = tmp_path / "config.json"
    profile.write_text(json.dumps(asdict(cfg)))

    class Crops:
        def __init__(self, *args, **kwargs):
            pass

        def __len__(self):
            return 2

        def __getitem__(self, index):
            image = torch.zeros(3, 32, 32)
            return 0, image, image

    monkeypatch.setattr(audit_script, "IHCCrops", Crops)
    result = audit_script.audit(tmp_path, profile, 2, 1234, "cpu")
    assert result["count"] == 2
    assert set(result["mean"]) == {"adjacent_peak", "separated_peak"}
    assert result["mean"]["separated_peak"]["confidence"] == 0


def test_full_path_ppo_uses_bounded_step():
    from morphoflow_ihc.model import StainFlow, VelocityPolicy
    from morphoflow_ihc.trajectory import policy_update, sample_full_path_counterfactual

    cfg = Config(markers={"HER2": 0.35}, crop=32, region=8, reward_region=16,
                 flow_region=16, context=16, overlap=8, channel_mult=(1, 1),
                 flow_space="stain", policy_control_space="dab_only",
                 policy_trajectory_mode="full_path_counterfactual",
                 policy_reward_mode="regional_mass", policy_counterfactual_sampling="uniform",
                 policy_target_kl=0.00001)
    model = StainFlow(cfg).eval().requires_grad_(False)
    policy = VelocityPolicy(cfg).eval()
    he, reference, noise = (torch.rand(1, 3, 32, 32) * 2 - 1 for _ in range(3))
    experience = sample_full_path_counterfactual(model, policy, he, torch.zeros(1, dtype=torch.long),
                                                 noise, reference)
    stats = policy_update(policy, torch.optim.AdamW(policy.parameters(), lr=0.1), experience, cfg)
    assert stats["accepted"] > 0
    assert stats["kl"] <= cfg.policy_target_kl
    assert 0 < stats["policy_step_scale"] <= 1
