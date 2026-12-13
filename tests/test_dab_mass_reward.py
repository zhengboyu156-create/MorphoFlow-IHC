from dataclasses import asdict, replace
import json
import math
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch
from torch.distributions import Normal
from PIL import Image

from morphoflow_ihc.cli import main
from morphoflow_ihc.config import Config, read_config
from morphoflow_ihc.model import VelocityPolicy
from morphoflow_ihc.quality import decode_stain_state, stain_basis
from morphoflow_ihc.trajectory import (
    action_distribution,
    paired_expression_reward,
    paired_expression_reward_components,
    _counterfactual_spatial_advantage,
    policy_mean_action,
    policy_update,
    reference_tissue_mask,
    reward_reference,
    rgb_to_dab,
    paired_tissue_white_fraction,
)


def mass_config():
    return Config(
        markers={"HER2": 0.35}, flow_space="stain", policy_control_space="dab_only",
        policy_trajectory_mode="full_path_counterfactual", policy_reward_mode="regional_mass",
        crop=32, context=16, region=8, reward_region=16, overlap=8, channel_mult=(1, 1),
    )


def render(dab, cfg):
    state = torch.stack((torch.full_like(dab, 0.2), dab, torch.zeros_like(dab)), dim=0)
    return decode_stain_state(state.unsqueeze(0), stain_basis(cfg))


def test_mass_reward_resolves_intensity_after_coverage_saturates_and_corrects_both_signs():
    cfg = mass_config()
    model = SimpleNamespace(cfg=cfg)
    marker = torch.zeros(1, dtype=torch.long)
    dab = torch.ones(25, 29)
    true = render(1.4 * dab, cfg)
    correct = paired_expression_reward_components(model, true, true, marker)
    pale = paired_expression_reward_components(model, render(0.8 * dab, cfg), true, marker)
    dark = paired_expression_reward_components(model, render(2.0 * dab, cfg), true, marker)
    assert correct["reward"].item() == pytest.approx(1.0)
    torch.testing.assert_close(correct["support_score"], pale["support_score"], atol=1e-3, rtol=0)
    for score, predicted in ((pale, 0.8), (dark, 2.0)):
        tau = cfg.markers["HER2"]
        expected = 1 / (1 + ((predicted - 1.4) ** 2 / (predicted + 1.4 + tau)) / tau)
        assert score["reward"].item() == pytest.approx(expected, abs=1e-5)
        assert score["dab_mean_signed_error"].item() == pytest.approx(predicted - 1.4, abs=1e-5)


def test_mass_reward_penalizes_moving_stain_even_if_image_mean_is_unchanged():
    cfg = mass_config()
    model = SimpleNamespace(cfg=cfg)
    marker = torch.zeros(1, dtype=torch.long)
    dab = torch.zeros(32, 32)
    dab[:8, :8] = 1.6
    moved = dab.roll((24, 24), dims=(0, 1))
    true = render(dab, cfg)
    score = paired_expression_reward_components(model, render(moved, cfg), true, marker)
    assert score["dab_mean_signed_error"].item() == pytest.approx(0, abs=1e-6)
    assert score["reward"].item() < 0.99
    empty = render(torch.zeros_like(dab), cfg)
    assert paired_expression_reward(model, empty, empty, marker).item() == pytest.approx(1)
    assert paired_expression_reward(model, true, empty, marker).item() < 1


def test_reusing_dab_targets_and_tissue_mask_preserves_rewards_exactly():
    cfg = mass_config()
    model = SimpleNamespace(cfg=cfg)
    marker = torch.zeros(2, dtype=torch.long)
    generator = torch.Generator().manual_seed(4321)
    reference = torch.rand((2, 3, 32, 32), generator=generator).mul(2).sub(1)
    generated = torch.rand((2, 3, 32, 32), generator=generator).mul(2).sub(1)
    he = torch.rand((2, 3, 32, 32), generator=generator).mul(2).sub(1)
    reference_dab = rgb_to_dab(reference, cfg)
    generated_dab = rgb_to_dab(generated, cfg)

    for window in (None, cfg.region):
        kwargs = {"he": he} if window is None else {}
        original = reward_reference(reference, cfg, marker, window=window, **kwargs)
        cached = reward_reference(reference, cfg, marker, window=window,
                                  target_dab=reference_dab, **kwargs)
        original_score = paired_expression_reward_components(
            model, generated, reference, marker, prepared=original
        )
        cached_score = paired_expression_reward_components(
            model, generated, reference, marker, prepared=cached, estimated_dab=generated_dab
        )
        assert original_score.keys() == cached_score.keys()
        for name in original_score:
            torch.testing.assert_close(original_score[name], cached_score[name], rtol=0, atol=0)

    tissue = reference_tissue_mask(reference, cfg)
    expected = paired_tissue_white_fraction(generated, reference, cfg)
    reused = paired_tissue_white_fraction(generated, reference, cfg, tissue_mask=tissue)
    torch.testing.assert_close(expected, reused, rtol=0, atol=0)


@pytest.mark.parametrize("grid_size", [2, 4])
def test_full_path_mass_ppo_preserves_scale_across_action_grid_sizes(grid_size):
    cfg = mass_config()
    policy = VelocityPolicy(cfg)
    obs = torch.zeros(cfg.ode_steps, 1, 13, grid_size, grid_size)
    with torch.no_grad():
        flat_means = policy_mean_action(policy, obs.flatten(0, 1), cfg)
        means = flat_means.reshape(cfg.ode_steps, 1, *flat_means.shape[1:])
        actions = means + 0.1
        log_probs = Normal(means, cfg.action_std).log_prob(actions)
    advantages = torch.tensor([0.001, 0.002, -0.001, 0.003]).view(4, 1, 1, 1, 1).expand(
        cfg.ode_steps, 1, 1, grid_size, grid_size
    )
    weights = torch.ones((cfg.ode_steps, 1))
    baselines = torch.full_like(weights, 0.8)
    optimizer = torch.optim.AdamW(policy.parameters(), lr=cfg.rl_lr)
    stats = policy_update(policy, optimizer, (obs, means, actions, log_probs, advantages, baselines, weights),
                          cfg, passes=1)
    assert stats["accepted"] == 1
    confidence = advantages.abs() / (advantages.abs() + cfg.min_reward_spread)
    expected = -(advantages * confidence).mean()
    assert stats["policy_loss"] == pytest.approx(expected.item())


@pytest.mark.parametrize("image_size", [(32, 32), (25, 29)])
def test_spatial_mass_credit_preserves_scalar_advantage_and_localizes_error(image_size):
    cfg = mass_config()
    model = SimpleNamespace(cfg=cfg)
    marker = torch.zeros(1, dtype=torch.long)
    height, width = image_size
    target_dab = torch.zeros(1, 1, height, width)
    target_dab[:, :, 2:4, 2:4] = 1.4
    wrong_dab = target_dab.clone()
    wrong_dab[:, :, 2:4, 2:4] = 0
    wrong_dab[:, :, height - 12:height - 10, width - 12:width - 10] = 1.4
    reference = render(target_dab[0, 0], cfg)
    prepared = reward_reference(reference, cfg, marker)
    full = paired_expression_reward_components(
        model, reference, reference, marker, prepared=prepared,
        estimated_dab=target_dab, return_credit_maps=True,
    )
    counterfactual = paired_expression_reward_components(
        model, render(wrong_dab[0, 0], cfg), reference, marker, prepared=prepared,
        estimated_dab=wrong_dab, return_credit_maps=True,
    )

    full_mass_distance = full["dab_mass_distance_map"].flatten(1).sum(1)
    cf_mass_distance = counterfactual["dab_mass_distance_map"].flatten(1).sum(1)
    torch.testing.assert_close(full_mass_distance, full["reward"].reciprocal() - 1,
                               atol=1e-6, rtol=1e-5)
    torch.testing.assert_close(cf_mass_distance, counterfactual["reward"].reciprocal() - 1,
                               atol=1e-6, rtol=1e-5)

    advantage = _counterfactual_spatial_advantage(full, counterfactual, cfg, (4, 4))
    torch.testing.assert_close(advantage.mean(dim=(-2, -1)).flatten(),
                               full["reward"] - counterfactual["reward"],
                               atol=1e-6, rtol=1e-5)
    assert advantage.std() > 0
    assert torch.isfinite(advantage).all()


def test_candidate_uses_od_detail_cfm_and_retains_existing_generator_weights():
    configs = Path(__file__).resolve().parents[1] / "configs"
    prior = asdict(read_config(configs / "mist_her2_dab_axis_od_detail_cfm.json"))
    candidate = asdict(read_config(configs / "mist_her2_dab_mass_counterfactual.json"))
    assert candidate == prior | {"policy_reward_mode": "regional_mass"}
    with pytest.raises(ValueError, match="requires full_path_counterfactual"):
        Config(policy_reward_mode="regional_mass")


@pytest.mark.parametrize("profile", ["dab_mass_counterfactual", "spatial_dab"])
def test_mass_reward_candidate_trains_saves_and_renders_through_cli(tmp_path, capsys, profile):
    configs = Path(__file__).resolve().parents[1] / "configs"
    # Preserve the candidate's full 16 px radius and leave a valid interior.
    side = 64 if profile == "spatial_dab" else 32
    cfg = replace(read_config(configs / f"mist_her2_{profile}.json"),
                  crop=side, region=8, context=16, overlap=8, reward_region=16,
                  channel_mult=(1, 1))
    config = tmp_path / "candidate.json"
    config.write_text(json.dumps(asdict(cfg)))
    manifest = tmp_path / "pairs.csv"
    manifest.write_text("path,marker,group,domain,split,pair_id\n"
                        "he.png,,p1,HE,train,p1\nihc.png,HER2,p1,IHC,train,p1\n")
    he = tmp_path / "he.png"
    rgb = np.random.default_rng(4).integers(50, 256, (side, side, 3), dtype=np.uint8)
    Image.fromarray(rgb).save(he)
    Image.fromarray(rgb[:, ::-1]).save(tmp_path / "ihc.png")
    cache, checkpoint = tmp_path / "cache", tmp_path / "joint.pt"
    main(["prepare", "--manifest", str(manifest), "--config", str(config), "--output", str(cache)])
    main(["train-joint", "--device", "cpu", "--config", str(config), "--cache", str(cache),
          "--output", str(checkpoint), "--groups", "2", "--no-time-limit"])
    rows = [json.loads(line) for line in capsys.readouterr().out.splitlines() if line.startswith("{")]
    logged = [row for row in rows if "policy_loss" in row]
    assert len(logged) == 2 and rows[-1]["groups"] == 2
    for row in logged:
        assert row["accepted"] == 2
        for name in ("flow_loss", "nce_loss", "adversarial_loss", "policy_loss",
                     "mean_action_dab_mean_signed_error", "mean_action_dab_mean_abs_error"):
            assert math.isfinite(row[name])
        if profile == "spatial_dab":
            assert math.isfinite(row["mean_action_dab_spatial_error"])
            assert math.isfinite(row["zero_action_dab_spatial_error"])
            assert math.isfinite(row["flow_expression_weight_max"])
            assert math.isfinite(row["flow_expression_weight_above_one_fraction"])
    state = torch.load(checkpoint, map_location="cpu", weights_only=True)
    expected_flow_objective = (
        "phase_regional_od_expression" if profile == "spatial_dab"
        else "phase_regional_od_detail"
    )
    assert state["config"]["flow_objective"] == expected_flow_objective
    if profile == "spatial_dab":
        assert state["config"]["dab_alignment_max_shift"] == 16
    assert state["config"]["policy_reward_mode"] == "regional_mass"
    assert state["config"]["flow_dab_spatial_weight"] == cfg.flow_dab_spatial_weight
    assert state["config"]["policy_dab_spatial_weight"] == cfg.policy_dab_spatial_weight
    assert state["run"]["full_path_ppo_update"] == "factorized_cellwise_credit_v1"
    legacy_checkpoint = tmp_path / "legacy_scalar_ppo.pt"
    legacy_state = dict(state)
    legacy_state["run"] = dict(state["run"])
    legacy_state["run"].pop("full_path_ppo_update")
    torch.save(legacy_state, legacy_checkpoint)
    with pytest.raises(SystemExit, match="2"):
        main(["train-joint", "--device", "cpu", "--config", str(config), "--cache", str(cache),
              "--output", str(legacy_checkpoint), "--groups", "2", "--no-time-limit",
              "--resume", str(legacy_checkpoint)])
    assert "different policy update objective" in capsys.readouterr().err
    output = tmp_path / "prediction.png"
    main(["infer", "--checkpoint", str(checkpoint), "--device", "cpu",
          "--image", str(he), "--marker", "HER2", "--output", str(output)])
    with Image.open(output) as prediction:
        assert prediction.mode == "RGB" and prediction.size == (side, side)
