import csv
import json
import math
from dataclasses import asdict
from types import SimpleNamespace

import numpy as np
from PIL import Image
import pytest
import torch

from morphoflow_ihc.cli import main
from morphoflow_ihc.config import Config
from morphoflow_ihc.data import IHCCrops, _manifest_rows, prepare
from morphoflow_ihc.engine import amp_dtype
from morphoflow_ihc.model import VelocityPolicy
from morphoflow_ihc.morphology import LocalMorphologyFPN, hematoxylin_map, morphology_channels
from morphoflow_ihc.quality import AntialiasedDownsample, lowpass_downsample
from morphoflow_ihc.stains import decompose, unit
from morphoflow_ihc.trajectory import action_distribution, policy_update, terminal_reward


def test_default_flow_region_fits_crop_and_preserves_64px_training_scale():
    tiny = Config(crop=32, region=8, context=16, overlap=8, channel_mult=(1, 1))
    standard = Config(crop=256, region=32)
    assert tiny.flow_region == 32
    assert standard.flow_region == 64
    assert Config(flow_objective="pixel").flow_objective == "pixel"
    with pytest.raises(ValueError, match="flow_objective"):
        Config(flow_objective="unknown")
    with pytest.raises(ValueError, match="policy_field_mode"):
        Config(policy_field_mode="unknown")
    with pytest.raises(ValueError, match="antialias_filter"):
        Config(antialias_filter="unknown")
    with pytest.raises(ValueError, match="requires antialias_resampling"):
        Config(antialias_filter="binomial3")


def test_binomial_downsampling_suppresses_stride_two_aliasing_and_preserves_constants():
    from types import SimpleNamespace

    signal = torch.tensor((1.0, 0.0, -1.0, 0.0)).repeat(32)
    stripes = signal.view(1, 1, -1, 1).expand(1, 1, 128, 64)
    legacy_box = torch.nn.functional.avg_pool2d(stripes, 2, 2)
    filtered = lowpass_downsample(stripes)
    old_checkpoint_path = AntialiasedDownsample(SimpleNamespace(use_conv=False, op=None))(stripes)
    candidate_path = AntialiasedDownsample(
        SimpleNamespace(use_conv=False, op=None), filter_kind="binomial3",
    )(stripes)
    assert filtered.shape == legacy_box.shape
    assert filtered.std() < legacy_box.std() * 0.6
    torch.testing.assert_close(old_checkpoint_path, legacy_box)
    torch.testing.assert_close(candidate_path, filtered)

    constant = torch.full((1, 3, 64, 80), 0.37)
    torch.testing.assert_close(lowpass_downsample(constant), torch.full((1, 3, 32, 40), 0.37))


@pytest.mark.parametrize("period", (2, 4, 8))
def test_phase_regional_flow_penalizes_zero_mean_stripes(period):
    from morphoflow_ihc.model import phase_regional_velocity_mse, regional_velocity_mse

    # 96px height exercises the partial windows of the unshifted grid.
    target = torch.zeros(1, 3, 96, 128)
    phase = torch.arange(period, dtype=target.dtype) - (period - 1) / 2
    rows = phase[torch.arange(96) % period].view(1, 1, 96, 1)
    columns = phase[torch.arange(128) % period].view(1, 1, 1, 128)
    for stripe in (rows, columns, rows * columns):
        prediction = stripe.expand_as(target).clone().requires_grad_()
        assert regional_velocity_mse(prediction, target, 64).item() == 0
        loss = phase_regional_velocity_mse(prediction, target, 64, 8)
        torch.testing.assert_close(loss, stripe.square().mean())
        loss.backward()
        assert prediction.grad is not None and torch.count_nonzero(prediction.grad) > 0


def test_phase_regional_flow_preserves_constant_and_small_window_behavior():
    from morphoflow_ihc.model import phase_regional_velocity_mse, regional_velocity_mse

    target = torch.zeros(2, 3, 96, 128)
    prediction = torch.full_like(target, 0.5)
    torch.testing.assert_close(
        phase_regional_velocity_mse(prediction, target, 64, 8),
        regional_velocity_mse(prediction, target, 64),
    )
    varied = torch.arange(35, dtype=torch.float32).view(1, 1, 5, 7)
    torch.testing.assert_close(
        phase_regional_velocity_mse(varied, torch.zeros_like(varied), 5, 8),
        regional_velocity_mse(varied, torch.zeros_like(varied), 5),
    )


def test_reward_rejects_uniform_typing_and_respects_absent_classes():
    target = torch.zeros(1, 1, 8, 8)
    target[:, :, :4, :4] = 0.8
    tissue = torch.ones_like(target, dtype=torch.bool)
    threshold = torch.tensor([[[[0.35]]]])
    full = torch.ones_like(target)
    blank = torch.zeros_like(target)
    def score(prediction, truth=target):
        return terminal_reward(prediction, truth, tissue, threshold, 4, .2).item()
    assert score(target) == pytest.approx(1)
    assert score(full) == score(blank) == 0
    assert score(blank, blank) == 1


def test_policy_runs_updates_for_ties_and_does_not_rollback_on_kl():
    torch.manual_seed(12)
    cfg = Config(rl_lr=1e-4)
    model = VelocityPolicy(cfg)
    optimizer = torch.optim.AdamW(model.parameters(), lr=cfg.rl_lr)
    observation = torch.rand(1, 13, 2, 2)
    with torch.no_grad():
        mean = model(observation)
        actor = action_distribution(mean, cfg.action_std)
        actions = actor.sample((2,))
        experience = observation, mean, actions, actor.log_prob(actions), torch.tensor([[0.9], [0.2]])
    result = policy_update(model, optimizer, experience, cfg, passes=1)
    assert result["accepted"] == 1
    assert result["kl"] > 0
    assert result["signal_fraction"] == 1
    assert not torch.equal(mean, model(observation))
    tied = (*experience[:-1], torch.tensor([[0.5000001], [0.5]]))
    result = policy_update(model, optimizer, tied, cfg, passes=1)
    assert result["accepted"] == 1
    assert result["signal_fraction"] == 0

    with torch.no_grad():
        current = model(observation)
        old = action_distribution(current, cfg.action_std)
        current_actions = old.sample((2,))
        experience = observation, current, current_actions, old.log_prob(current_actions), torch.tensor([[0.9], [0.2]])
    result = policy_update(model, optimizer, experience, cfg, passes=1)
    assert result["accepted"] == 1
    assert result["kl_rejected_passes"] == 0
    assert result["kl"] > 0


def test_finite_ppo_update_above_legacy_kl_limit_is_kept():
    torch.manual_seed(12)
    cfg = Config(rl_lr=1e-2)
    policy = VelocityPolicy(cfg)
    optimizer = torch.optim.AdamW(policy.parameters(), lr=cfg.rl_lr, weight_decay=0.0)
    observation = torch.rand(1, 13, 2, 2)
    with torch.no_grad():
        mean = policy(observation)
        actor = action_distribution(mean, cfg.action_std)
        actions = actor.sample((2,))
        experience = (observation, mean, actions, actor.log_prob(actions),
                      torch.tensor([[0.9], [0.2]]))

    result = policy_update(policy, optimizer, experience, cfg, passes=2)

    assert result["accepted"] == 2
    assert result["kl"] > 0.02
    assert result["kl_rejected_passes"] == 0


def test_read_config_migrates_removed_policy_veto_settings(tmp_path):
    from morphoflow_ihc.config import read_config

    config_path = tmp_path / "legacy-policy.json"
    config_path.write_text(json.dumps({
        "policy_counterfactual_feasibility_gate": True,
        "kl_limit": 0.02,
        "advantage_scale": 0.3,
    }))
    cfg = read_config(config_path)
    assert not hasattr(cfg, "policy_counterfactual_feasibility_gate")
    assert not hasattr(cfg, "kl_limit")


def test_tied_samples_receive_soft_weight_without_skipping_ppo_update():
    torch.manual_seed(44)
    cfg = Config(rl_lr=1e-4)
    initial = VelocityPolicy(cfg).state_dict()
    observation = torch.rand(2, 13, 2, 2)
    with torch.no_grad():
        policy = VelocityPolicy(cfg)
        policy.load_state_dict(initial)
        mean = policy(observation)
        noise = torch.randn(2, 2, *mean.shape[1:])
        actions = mean.unsqueeze(0) + cfg.action_std * noise
        log_prob = action_distribution(mean, cfg.action_std).log_prob(actions)
        rewards = torch.tensor([[0.9, 0.5], [0.2, 0.5]])

    def update(indices):
        model = VelocityPolicy(cfg)
        model.load_state_dict(initial)
        optimizer = torch.optim.AdamW(model.parameters(), lr=cfg.rl_lr)
        experience = (observation[indices], mean[indices], actions[:, indices],
                      log_prob[:, indices], rewards[:, indices])
        result = policy_update(model, optimizer, experience, cfg, passes=1)
        return model, result

    informative_only, alone = update(torch.tensor([0]))
    mixed_batch, mixed = update(torch.tensor([0, 1]))
    assert alone["signal_fraction"] == 1
    assert mixed["signal_fraction"] == 0.5
    assert alone["accepted"] == mixed["accepted"] == 1
    assert torch.isfinite(torch.tensor([alone["kl"], mixed["kl"]])).all()


def test_group_leakage_detected_before_reading_any_image(tmp_path):
    manifest = tmp_path / "images.csv"
    manifest.write_text("path,marker,group,domain,split,pair_id\n"
                        "a.png,HER2,p1,IHC,train,p1-a\n"
                        "b.png,,p1,HE,train,p1-a\n"
                        "c.png,HER2,p1,IHC,test,p1-b\n"
                        "d.png,,p1,HE,test,p1-b\n")
    with pytest.raises(ValueError, match="Source group spans splits"):
        prepare(manifest, tmp_path / "bad-cache", Config())


def test_unmatched_pair_is_rejected_before_opening_images(tmp_path):
    manifest = tmp_path / "images.csv"
    manifest.write_text("path,marker,group,domain,split,pair_id\n"
                        "missing.png,HER2,p1,IHC,train,pair-1\n")
    with pytest.raises(ValueError, match="exactly one H&E and one IHC"):
        prepare(manifest, tmp_path / "bad-cache", Config())


def test_mist_archive_preserves_official_train_and_test_cohorts(tmp_path):
    manifest = tmp_path / "manifest.csv"
    rows = ["split,source_prefix,filename,bytes,sha256"]
    for index in range(10):
        prefix = "shared-case-prefix"
        filename = f"{prefix}_train_{index}.jpg"
        rows.extend((f"trainA,{prefix},{filename},0,hash",
                     f"trainB,{prefix},{filename},0,hash"))
    for index in range(3):
        prefix = "shared-case-prefix"
        filename = f"{prefix}_test_{index}.jpg"
        rows.extend((f"valA,{prefix},{filename},0,hash",
                     f"valB,{prefix},{filename},0,hash"))
    manifest.write_text("\n".join(rows) + "\n")
    normalized = _manifest_rows(manifest, Config(markers={"HER2": 0.35}))
    pair_splits = {}
    pair_cohorts = {}
    modalities = {}
    for row in normalized:
        pair_splits.setdefault(row["pair_id"], set()).add(row["split"])
        pair_cohorts.setdefault(row["pair_id"], set()).add(row["source_cohort"])
        modalities.setdefault(row["pair_id"], set()).add(row["domain"])
    assignments = {pair: next(iter(splits)) for pair, splits in pair_splits.items()}
    assert len(normalized) == 26
    assert sum(split == "train" for split in assignments.values()) == 10
    assert sum(split == "val" for split in assignments.values()) == 0
    assert sum(split == "test" for split in assignments.values()) == 3
    assert all(pair_cohorts[pair] == {"official_test"} and assignments[pair] == "test"
               for pair in assignments if "_test_" in pair)
    assert all(assignments[pair] == "train" and pair_cohorts[pair] == {"official_train"}
               for pair in assignments if "_train_" in pair)
    assert all(domains == {"HE", "IHC"} for domains in modalities.values())
    assert _manifest_rows(manifest, Config(markers={"HER2": 0.35})) == normalized


def test_cli_pipeline(tmp_path):
    torch.set_num_threads(2)
    config = tmp_path / "tiny.json"
    config.write_text(json.dumps({"crop": 32, "region": 8, "context": 16, "overlap": 8,
                                  "channel_mult": [1, 1], "ode_steps": 4, "action_step": 2}))
    cfg = Config(**json.loads(config.read_text()))
    yy, xx = np.mgrid[:40, :42]
    h = 0.2 + 0.6 * np.exp(-((yy - 20) ** 2 + (xx - 19) ** 2) / 48)
    d = ((yy - 20) ** 2 + (xx - 19) ** 2 < 36).astype(float) * 0.7
    for marker in ("HER2", "KI67"):
        rgb_ihc = np.rint(256 * np.exp(-h[..., None] * unit(cfg.stain_h) - d[..., None] * unit(cfg.stain_d)) - 1)
        Image.fromarray(np.clip(rgb_ihc, 0, 255).astype(np.uint8)).save(tmp_path / f"{marker}.png")
    source = tmp_path / "he.png"
    rgb = np.rint(256 * np.exp(-h[..., None] * unit(cfg.stain_h) - .2 * unit(cfg.stain_e)) - 1)
    Image.fromarray(rgb.astype(np.uint8)).save(source)
    manifest = tmp_path / "images.csv"
    with manifest.open("w", newline="") as stream:
        output = csv.writer(stream)
        output.writerow(("path", "marker", "group", "domain", "split", "pair_id"))
        output.writerows((("HER2.png", "HER2", "p1", "IHC", "train", "pair-her2"),
                          ("he.png", "", "p1", "HE", "train", "pair-her2"),
                          ("KI67.png", "KI67", "p2", "IHC", "train", "pair-ki67"),
                          ("he.png", "", "p2", "HE", "train", "pair-ki67"),
                          ("unopened.png", "HER2", "p3", "IHC", "test", "pair-test"),
                          ("unopened-he.png", "", "p3", "HE", "test", "pair-test")))
    cache, flow, rl = [str(tmp_path / x) for x in ("cache", "flow.pt", "rl.pt")]
    cfg_path = str(config)
    main(["prepare", "--manifest", str(manifest), "--config", cfg_path, "--output", cache])
    paired = IHCCrops(tmp_path / "cache", cfg)
    marker, paired_ihc, paired_he = paired[0]
    assert marker in (0, 1)
    assert paired_ihc.shape == paired_he.shape == (3, 32, 32)
    base = ["train", "--cache", cache, "--config", cfg_path, "--output", flow,
            "--device", "cpu", "--no-time-limit"]
    main(base + ["--steps", "1"])
    joint_path = tmp_path / "joint.pt"
    main(["train-joint", "--cache", cache, "--config", cfg_path, "--output", str(joint_path),
          "--device", "cpu", "--groups", "1", "--batch", "1", "--seed", "1234",
          "--amp", "fp32", "--no-time-limit"])
    joint_state = torch.load(joint_path, weights_only=True)
    assert joint_state["optimizer"]["param_groups"][0]["weight_decay"] == 0.0
    assert joint_state["run"]["policy_weight_decay"] == 0.0
    with pytest.raises(SystemExit, match="2"):
        main(base + ["--steps", "2", "--resume", flow, "--batch", "2"])
    main(base + ["--steps", "2", "--resume", flow])
    continuous_path = tmp_path / "continuous.pt"
    main(["train", "--cache", cache, "--config", cfg_path, "--output", str(continuous_path),
          "--device", "cpu", "--no-time-limit", "--steps", "2"])
    resumed_model = torch.load(flow, weights_only=True)["model"]
    continuous_model = torch.load(continuous_path, weights_only=True)["model"]
    assert all(torch.equal(tensor, continuous_model[name]) for name, tensor in resumed_model.items())
    main(["train-rl", "--cache", cache, "--checkpoint", flow, "--output", rl, "--groups", "2",
          "--policy-lr", "0.0001", "--device", "cpu", "--no-time-limit"])
    joint = torch.load(rl, weights_only=True)
    initial = torch.load(flow, weights_only=True)
    assert joint["step"] == 2
    assert joint["optimizer"]["param_groups"][0]["lr"] == pytest.approx(0.0001 * 10 / 11)
    assert {"flow_optimizer", "critic_optimizer"} <= joint.keys()
    assert any(not torch.equal(value, initial["model"][name])
               for name, value in joint["model"].items() if name.startswith("net."))
    main(["train-rl", "--cache", cache, "--checkpoint", rl, "--output", rl,
          "--groups", "3", "--device", "cpu"])
    assert torch.load(rl, weights_only=True)["step"] == 3
    direct = tmp_path / "direct.pt"
    main(["train-rl", "--cache", cache, "--checkpoint", flow, "--output", str(direct),
          "--objective", "direct", "--groups", "2", "--device", "cpu"])
    assert torch.load(direct, weights_only=True)["policy_objective"] == "direct"
    out, maps, evaluation = [str(tmp_path / x) for x in ("virtual.png", "maps.npz", "score.json")]
    main(["infer", "--checkpoint", rl, "--image", str(source), "--marker", "KI67", "--output", out,
          "--maps", maps, "--device", "cpu"])
    assert Image.open(out).size == (42, 40)
    with np.load(maps) as data:
        assert np.isfinite(data["dab"]).all()
        assert data.files == ["dab"]
    main(["evaluate", "--prediction", maps, "--reference", str(tmp_path / "KI67.png"), "--marker",
          "KI67", "--config", cfg_path, "--output", evaluation])
    report = json.loads(open(evaluation).read())
    assert 0 <= report["region_support_fraction_mae"] <= 1
    assert "pixel_support_reward" not in report

    temporal_values = json.loads(config.read_text()) | {
        "ode_steps": 2, "nce_weight": 0, "adversarial_weight": 0,
        "policy_trajectory_mode": "counterfactual_time",
        "flow_space": "stain",
        "policy_total_correction_budget": True,
        "policy_stain_gamut_guard": False,
    }
    temporal_config = tmp_path / "temporal.json"
    temporal_config.write_text(json.dumps(temporal_values))
    temporal_cache, temporal_checkpoint = str(tmp_path / "temporal-cache"), str(tmp_path / "temporal.pt")
    main(["prepare", "--manifest", str(manifest), "--config", str(temporal_config),
          "--output", temporal_cache])
    main(["train-joint", "--cache", temporal_cache, "--config", str(temporal_config),
          "--output", temporal_checkpoint, "--groups", "1", "--epochs", "1",
          "--device", "cpu", "--no-time-limit"])
    temporal_state = torch.load(temporal_checkpoint, weights_only=True)
    assert temporal_state["format"] == 12
    assert temporal_state["config"]["policy_trajectory_mode"] == "counterfactual_time"
    temporal_image = tmp_path / "temporal.png"
    main(["infer", "--checkpoint", temporal_checkpoint, "--image", str(source),
          "--marker", "HER2", "--output", str(temporal_image), "--seed", "5", "--device", "cpu"])
    assert Image.open(temporal_image).size == (42, 40)


def test_evaluate_distinguishes_regional_dab_amount_from_support(tmp_path):
    from morphoflow_ihc.stains import decompose

    cfg = Config(markers={"HER2": 0.35})
    config = tmp_path / "config.json"
    config.write_text(json.dumps({"markers": cfg.markers}))
    rgb = np.full((40, 36, 3), 255, dtype=np.uint8)
    rgb[4:28, 4:32] = (91, 62, 45)
    reference = tmp_path / "reference.png"
    Image.fromarray(rgb).save(reference)
    _, dab, tissue = decompose(rgb, cfg, "IHC")
    assert tissue.any() and not tissue.all()
    assert (dab[tissue] > cfg.markers["HER2"]).all()
    prediction = tmp_path / "maps.npz"
    np.savez(prediction, dab=np.where(tissue, dab + 0.05, 2.0))
    evaluation = tmp_path / "evaluation.json"

    main(["evaluate", "--prediction", str(prediction), "--reference", str(reference),
          "--config", str(config), "--marker", "HER2", "--output", str(evaluation)])

    scores = json.loads(evaluation.read_text())
    assert scores["region_support_fraction_mae"] == scores["reward_region_support_fraction_mae"] == 0
    assert scores["region_dab_mean_mae"] == pytest.approx(0.05, abs=1e-6)
    assert scores["reward_region_dab_mean_mae"] == pytest.approx(0.05, abs=1e-6)
    assert "pixel_dab_mae" not in scores

    shifted = tmp_path / "shifted_maps.npz"
    np.savez(shifted, dab=np.roll(dab, 8, axis=0))
    aligned_scores = tmp_path / "same_section_scores.json"
    main(["evaluate", "--prediction", str(shifted), "--reference", str(reference),
          "--config", str(config), "--marker", "HER2", "--same-section", "--output", str(aligned_scores)])
    pixel_scores = json.loads(aligned_scores.read_text())
    assert pixel_scores["pixel_dab_positive_mask_iou"] < 1
    assert pixel_scores["pixel_dab_positive_mask_dice"] < 1


def test_maps_40_10_learning_rate_schedule():
    from morphoflow_ihc.engine import maps_40_10_lr_factor
    assert maps_40_10_lr_factor(0) == pytest.approx(1.0)
    assert maps_40_10_lr_factor(39) == pytest.approx(1.0)
    assert maps_40_10_lr_factor(40) == pytest.approx(10 / 11)
    assert maps_40_10_lr_factor(49) == pytest.approx(1 / 11)
    assert maps_40_10_lr_factor(50) == pytest.approx(0.0)


def test_bounded_inference_attention_matches_dense_attention():
    from torchcfm.models.unet.unet import QKVAttentionLegacy

    from morphoflow_ihc.quality import BoundedInferenceAttention

    # Exercise the large-query path and its last, partial query block.
    qkv = torch.randn(1, 24, 4101, generator=torch.Generator().manual_seed(1234))
    with torch.no_grad():
        expected = QKVAttentionLegacy(2)(qkv)
        actual = BoundedInferenceAttention(2)(qkv)
    torch.testing.assert_close(actual, expected, atol=2e-6, rtol=2e-5)


def test_chunked_math_sdpa_matches_full_output_and_gradients():
    import torch.nn.functional as F

    from morphoflow_ihc.quality import _chunked_math_sdpa

    generator = torch.Generator().manual_seed(1234)
    inputs = [torch.randn(1, 2, length, 8, generator=generator, requires_grad=True)
              for length in (19, 27, 27)]
    q, k, v = inputs
    weights = torch.randn(1, 2, 19, 8, generator=generator)
    actual = _chunked_math_sdpa(q, k, v, query_chunk=6)
    actual_grads = torch.autograd.grad((actual * weights).sum(), inputs)

    reference_inputs = [value.detach().clone().requires_grad_(True) for value in inputs]
    reference = F.scaled_dot_product_attention(*reference_inputs)
    reference_grads = torch.autograd.grad((reference * weights).sum(), reference_inputs)
    torch.testing.assert_close(actual, reference, atol=1e-6, rtol=1e-6)
    for actual_grad, reference_grad in zip(actual_grads, reference_grads):
        torch.testing.assert_close(actual_grad, reference_grad, atol=1e-6, rtol=1e-6)


def test_joint_mean_action_diagnostic_detects_dab_correction():
    from morphoflow_ihc.model import StainFlow
    from morphoflow_ihc.trajectory import policy_mean_diagnostics

    cfg = Config(markers={"HER2": 0.35}, crop=32, region=8, context=16,
                 overlap=8, channel_mult=(1, 1), flow_space="stain", velocity_limit=1.0)
    model, policy = StainFlow(cfg).eval(), VelocityPolicy(cfg).eval()
    marker = torch.zeros(1, dtype=torch.long)
    noise = torch.zeros(1, 3, 32, 32)
    noise[:, 0], noise[:, 1] = 0.05, 0.33
    target = noise.clone()
    target[:, 1] = 0.38
    reference = model.render_state(target)
    he = torch.zeros_like(noise)
    baseline = policy_mean_diagnostics(model, policy, he, reference, marker, noise)
    assert baseline["mean_minus_zero_reward"] == 0
    assert baseline["mean_vs_zero_rgb01_mae"] == 0
    with torch.no_grad():
        policy.net[-1].bias[1] = 1.0
    corrected = policy_mean_diagnostics(model, policy, he, reference, marker, noise)
    assert corrected["mean_minus_zero_reward"] > 0.01
    assert corrected["mean_minus_zero_fine_support_score"] > 0.01
    assert corrected["mean_vs_zero_rgb01_mae"] > 0
    assert corrected["zero_action_reward"] == baseline["zero_action_reward"]


def test_policy_pair_matches_independently_sampled_guided_and_zero_paths():
    from morphoflow_ihc.model import StainFlow, VelocityPolicy
    from morphoflow_ihc.trajectory import sample_policy_pair, sample_rgb

    cfg = Config(markers={"HER2": 0.35}, crop=32, region=8, context=16, overlap=8,
                 channel_mult=(1, 1), flow_space="stain")
    model, policy = StainFlow(cfg).eval(), VelocityPolicy(cfg).eval()
    he = torch.zeros(1, 3, 32, 32)
    marker = torch.zeros(1, dtype=torch.long)
    noise = torch.randn(he.shape, generator=torch.Generator().manual_seed(1234))
    with torch.no_grad():
        policy.net[-1].bias[1] = -1
        guided, baseline = sample_policy_pair(model, he, marker, noise, policy)
        torch.testing.assert_close(guided, sample_rgb(model, he, marker, noise, policy), rtol=0, atol=0)
        torch.testing.assert_close(baseline, sample_rgb(model, he, marker, noise), rtol=0, atol=0)
    assert not torch.equal(guided, baseline)


def test_white_protection_falls_back_to_whole_control_pixels(monkeypatch):
    from morphoflow_ihc import engine

    baseline = np.array([[[254, 120, 20], [255, 30, 20], [15, 25, 35], [240, 240, 255]]], dtype=np.uint8)
    guided = np.array([[[255, 110, 30], [253, 255, 25], [10, 30, 35], [240, 245, 255]]], dtype=np.uint8)

    def state(rgb):
        return torch.from_numpy(rgb).permute(2, 0, 1)[None].float().div(127.5).sub(1)

    image = state(baseline)
    model = object()
    policy = object()
    monkeypatch.setattr(engine, "sample_policy_pair", lambda *args: (state(guided), image))
    monkeypatch.setattr(engine, "sample_rgb", lambda *args: image if args[-1] is None else state(guided))
    result = engine.render_prediction_rgb8(model, image, None, image, policy, protect_policy_white=True)
    expected = guided.copy()
    expected[:, :2] = baseline[:, :2]
    np.testing.assert_array_equal(result, expected)
    for size in ((4, 1), (8, 2)):
        control = engine.render_prediction_rgb8(model, image, None, image, output_size=size)
        protected = engine.render_prediction_rgb8(model, image, None, image, policy,
                                                   output_size=size, protect_policy_white=True)
        assert not (((protected == 255) & (control < 255)).any())
    with pytest.raises(ValueError, match="active policy"):
        engine.render_prediction_rgb8(model, image, None, image, protect_policy_white=True)


@pytest.mark.parametrize("zero_action", [False, True])
def test_joint_deadline_saves_resumable_checkpoint(tmp_path, capsys, monkeypatch, zero_action):
    from types import SimpleNamespace

    from morphoflow_ihc import engine

    config = tmp_path / "tiny.json"
    config.write_text(json.dumps({
        "markers": {"HER2": 0.35}, "crop": 32, "region": 8, "context": 16,
        "overlap": 8, "channel_mult": [1, 1], "flow_space": "stain",
        "flow_objective": "phase_regional", "edge_aware_patchnce": True,
        "antialias_resampling": True,
    }))
    source = np.random.default_rng(1234).integers(0, 256, (32, 32, 3), dtype=np.uint8)
    Image.fromarray(source).save(tmp_path / "he.png")
    Image.fromarray(source[:, ::-1]).save(tmp_path / "ihc.png")
    manifest = tmp_path / "pairs.csv"
    manifest.write_text("path,marker,group,domain,split,pair_id\n"
                        "he.png,,p1,HE,train,p1\nihc.png,HER2,p1,IHC,train,p1\n")
    cache = tmp_path / "cache"
    checkpoint = tmp_path / "joint.pt"
    main(["prepare", "--manifest", str(manifest), "--config", str(config), "--output", str(cache)])
    command = ["train-joint", "--cache", str(cache), "--config", str(config),
               "--output", str(checkpoint), "--device", "cpu", "--epochs", "2"]
    if zero_action:
        command.append("--zero-action")

        def unexpected_rollout(*args, **kwargs):
            pytest.fail("The zero-action control must never collect PPO trajectories")

        monkeypatch.setattr(engine, "collect", unexpected_rollout)

    # Allow the first update, then expire before the next minibatch.
    clock = iter([0.0, 0.0, 2.0])
    monkeypatch.setattr(engine, "time", SimpleNamespace(monotonic=lambda: next(clock, 2.0)))
    main(command + ["--hours", str(1 / 3600)])
    rows = [json.loads(line) for line in capsys.readouterr().out.splitlines()
            if line.startswith("{")]
    assert rows[-1]["stop_reason"] == "time_limit"
    assert rows[-1]["groups"] == 1
    start = next(row for row in rows if row.get("event") == "start")
    assert start["effective_config"]["flow_space"] == "stain"
    assert len(start["effective_config_sha256"]) == 64
    batch = rows[-2]
    state = torch.load(checkpoint, weights_only=True)
    assert bool(state["run"].get("zero_action")) == zero_action
    if zero_action:
        assert "mean_action_reward" not in batch
        assert not state["optimizer"]["state"]
        assert torch.count_nonzero(state["policy"]["net.4.weight"]) == 0
        assert torch.count_nonzero(state["policy"]["net.4.bias"]) == 0
        with pytest.raises(SystemExit, match="2"):
            main(command[:-1] + ["--resume", str(checkpoint), "--no-time-limit"])
        assert "same --zero-action setting" in capsys.readouterr().err
    else:
        assert 0 <= batch["mean_action_reward"] <= 1
        assert 0 <= batch["zero_action_reward"] <= 1
        assert batch["mean_minus_zero_reward"] == pytest.approx(
            batch["mean_action_reward"] - batch["zero_action_reward"]
        )
    main(command + ["--resume", str(checkpoint), "--no-time-limit"])
    assert torch.load(checkpoint, weights_only=True)["step"] == 2
    assert json.loads(capsys.readouterr().out.splitlines()[-1])["stop_reason"] == "target_reached"

    if zero_action:
        main(["infer", "--checkpoint", str(checkpoint), "--device", "cpu", "--marker", "HER2",
              "--image", str(tmp_path / "he.png"), "--output", str(tmp_path / "control.png")])
        assert not json.loads(capsys.readouterr().out)["rl"]


def test_amp_modes_keep_cpu_in_fp32_and_reject_cpu_half_precision():
    cpu = torch.device("cpu")
    assert amp_dtype(cpu, "auto") is None
    assert amp_dtype(cpu, "fp32") is None
    with pytest.raises(ValueError, match="requires CUDA"):
        amp_dtype(cpu, "fp16")


def test_joint_batch_boundary_resume_matches_continuous_training(tmp_path):
    from types import SimpleNamespace
    from morphoflow_ihc.engine import group_target

    with pytest.raises(ValueError, match="previous boundary: 2"):
        group_target(SimpleNamespace(batch=2, groups=3, epochs=2), 5, 0)
    with pytest.raises(ValueError, match="stopped inside a batch"):
        group_target(SimpleNamespace(batch=2, groups=10, epochs=2), 5, 3)

    cfg = tmp_path / "joint.json"
    cfg.write_text(json.dumps({
        "markers": {"HER2": 0.35}, "crop": 32, "region": 8, "context": 16,
        "overlap": 8, "channel_mult": [1, 1], "flow_space": "stain",
        "flow_objective": "phase_regional",
    }))
    rng = np.random.default_rng(1234)
    manifest = tmp_path / "train.csv"
    rows = ["path,marker,group,domain,split,pair_id"]
    for case in range(5):
        for domain in ("HE", "IHC"):
            path = tmp_path / f"{case}-{domain}.png"
            Image.fromarray(rng.integers(0, 256, (32, 32, 3), dtype=np.uint8)).save(path)
            rows.append(f"{path.name},HER2,{case},{domain},train,{case}")
    manifest.write_text("\n".join(rows) + "\n")
    cache = tmp_path / "cache"
    main(["prepare", "--manifest", str(manifest), "--config", str(cfg), "--output", str(cache)])
    command = ["train-joint", "--cache", str(cache), "--config", str(cfg), "--device", "cpu",
               "--epochs", "2", "--batch", "2", "--no-time-limit", "--stain-inward-gradient"]
    full = str(tmp_path / "continuous.pt")
    resume = str(tmp_path / "resume.pt")
    main(command + ["--output", full, "--groups", "7"])
    main(command + ["--output", resume, "--groups", "4"])
    main(command + ["--output", resume, "--groups", "7", "--resume", resume])
    uninterrupted = torch.load(full, weights_only=True)
    restarted = torch.load(resume, weights_only=True)
    assert uninterrupted["step"] == restarted["step"] == 7
    assert restarted["config"]["stain_inward_gradient"]
    for module in ("policy", "model"):
        torch.testing.assert_close(uninterrupted[module], restarted[module], rtol=0, atol=0)


def test_patchnce_reaches_rgb_generator_and_old_checkpoints_rejected(tmp_path, monkeypatch):
    from morphoflow_ihc.model import StainFlow
    from morphoflow_ihc.engine import open_checkpoint
    torch.set_num_threads(2)
    cfg = Config(markers={"HER2": 0.35}, crop=32, region=8, context=16,
                 overlap=8, channel_mult=(1, 1), ode_steps=4, action_step=2)
    model = StainFlow(cfg)
    rgb = torch.rand(1, 3, 32, 32) * 2 - 1
    he = torch.rand(1, 3, 32, 32) * 2 - 1
    _, nce, _ = model.losses(rgb, he, torch.tensor([0]))
    nce.backward()
    assert torch.isfinite(nce) and nce.item() > 0
    assert any(p.grad is not None and p.grad.abs().sum() > 0 for p in model.net.parameters())
    assert any(p.grad is not None and p.grad.abs().sum() > 0 for p in model.patch_encoder.parameters())
    no_nce_cfg = Config(markers={"HER2": 0.35}, crop=32, region=8, context=16,
                        overlap=8, channel_mult=(1, 1), ode_steps=4, action_step=2,
                        nce_weight=0)
    no_nce_model = StainFlow(no_nce_cfg)
    def unexpected_nce(*_):
        raise AssertionError("NCE-off must skip morphology feature and patch computation")
    monkeypatch.setattr(no_nce_model, "morphology_loss", unexpected_nce)
    _, skipped_nce, _ = no_nce_model.losses(rgb, he, torch.tensor([0]))
    assert skipped_nce.item() == 0
    old = tmp_path / 'old.pt'
    torch.save({'format': 1, 'stage': 'flow'}, old)
    with pytest.raises(ValueError, match='(?i)checkpoint'):
        open_checkpoint(old, torch.device('cpu'))
    legacy = tmp_path / 'legacy-format-8.pt'
    legacy_config = asdict(cfg) | {'advantage_scale': 0.01}
    torch.save({'format': 8, 'stage': 'flow', 'config': legacy_config,
                'model': model.state_dict()}, legacy)
    with pytest.raises(ValueError, match='format 12'):
        open_checkpoint(legacy, torch.device('cpu'))
    torch.save({"format": 10, "stage": "flow", "config": asdict(cfg), "model": model.state_dict()}, legacy)
    with pytest.raises(ValueError, match="format 12"):
        open_checkpoint(legacy, torch.device("cpu"))
    open_checkpoint(legacy, torch.device("cpu"), allow_legacy=True)


def test_rgb_dab_diagnostic_matches_numpy_decomposition():
    from morphoflow_ihc.trajectory import rgb_to_dab
    cfg = Config()
    rng = np.random.default_rng(5)
    rgb = rng.integers(0, 256, size=(17, 19, 3), dtype=np.uint8)
    _, expected, _ = decompose(rgb, cfg, 'IHC')
    x = torch.from_numpy(rgb.copy()).permute(2, 0, 1)[None].float() / 127.5 - 1
    actual = rgb_to_dab(x, cfg)[0, 0].numpy()
    np.testing.assert_allclose(actual, expected, atol=2e-5)


def test_morphology_projection_cancels_pure_dab_change():
    cfg = Config()
    h = torch.linspace(0.05, 0.8, 64).reshape(1, 1, 8, 8)
    h_vector = torch.tensor(cfg.stain_h)
    h_vector = h_vector / h_vector.norm()
    d_vector = torch.tensor(cfg.stain_d)
    d_vector = d_vector / d_vector.norm()
    images = []
    for dab in (0.1, 0.9):
        od = h[:, None, 0] * h_vector[None, :, None, None] + dab * d_vector[None, :, None, None]
        images.append((2 * torch.exp(-od) - 1).clamp(-1, 1))
    first = hematoxylin_map(images[0], cfg, "IHC")
    second = hematoxylin_map(images[1], cfg, "IHC")
    # The RGB<->OD convention includes the standard +1/256 stabilizer, so the
    # cancellation is numerical rather than bit exact.
    assert (first - second).abs().max() < 1e-3


def test_local_morphology_fpn_is_dense_and_soft_not_a_hard_segmentation():
    cfg = Config(crop=32, region=8, context=16, overlap=8)
    image = torch.rand(2, 3, 32, 32) * 2 - 1
    structure = morphology_channels(image, cfg, "HE")
    features, compartments = LocalMorphologyFPN(16, 24)(structure)
    assert features.shape == (2, 24, 8, 8)
    assert compartments.shape == (2, 3, 8, 8)
    torch.testing.assert_close(compartments.sum(1), torch.ones(2, 8, 8), atol=1e-6, rtol=0)
    assert ((compartments > 0) & (compartments < 1)).all()


def test_flow_target_uses_its_paired_he_condition():
    from morphoflow_ihc.model import StainFlow
    torch.set_num_threads(2)
    cfg = Config(markers={'HER2': 0.35}, crop=32, region=8, context=16, overlap=8,
                 channel_mult=(1, 1), ode_steps=4, action_step=2, nce_weight=0)
    model = StainFlow(cfg)
    real_velocity = model.velocity
    observed = []
    def traced(t, z, condition, marker):
        observed.append(condition.detach().clone())
        return real_velocity(t, z, condition, marker)
    model.velocity = traced
    rgb = torch.rand(2, 3, 32, 32) * 2 - 1
    he = torch.rand_like(rgb) * 2 - 1
    model.losses(rgb, he, torch.zeros(2, dtype=torch.long))
    assert len(observed) == 1 + cfg.ode_steps
    for condition in observed:
        torch.testing.assert_close(condition, he)


def test_single_step_cfm_endpoint_recovers_straight_bridge_target():
    from morphoflow_ihc.model import single_step_endpoint
    noise = torch.full((2, 3, 8, 8), -0.5)
    target = torch.full_like(noise, 0.5)
    time = torch.tensor([0.25, 0.75])
    state = noise * (1 - time[:, None, None, None]) + target * time[:, None, None, None]
    velocity = target - noise
    torch.testing.assert_close(single_step_endpoint(state, time, velocity), target)


def test_paired_reward_prefers_reference_and_stays_bounded():
    from morphoflow_ihc.model import StainFlow
    from morphoflow_ihc.trajectory import paired_expression_reward
    torch.manual_seed(12)
    cfg = Config(markers={'HER2': 0.35}, crop=32, region=8, context=16, overlap=8,
                 channel_mult=(1, 1), ode_steps=4, action_step=2)
    model = StainFlow(cfg).eval()
    he_vector = torch.tensor(cfg.stain_h)
    he_vector = he_vector / he_vector.norm()
    dab_vector = torch.tensor(cfg.stain_d)
    dab_vector = dab_vector / dab_vector.norm()
    he_od = torch.full((1, 1, 32, 32), 0.2)
    dab = torch.zeros_like(he_od)
    dab[:, :, 4:12, 4:12] = 0.8
    dab[:, :, 20:28, 20:28] = 0.6
    reference = (2 * torch.exp(-he_od * he_vector[None, :, None, None]
                               - dab * dab_vector[None, :, None, None]) - 1)
    fake = (2 * torch.exp(-he_od * he_vector[None, :, None, None]) - 1)
    with torch.no_grad():
        good = paired_expression_reward(model, reference, reference, torch.zeros(1, dtype=torch.long))
        other = paired_expression_reward(model, fake, reference, torch.zeros(1, dtype=torch.long))
    assert torch.isfinite(good).all() and ((good >= 0) & (good <= 1)).all()
    assert torch.isfinite(other).all() and ((other >= 0) & (other <= 1)).all()
    assert torch.all(good > other)
    torch.testing.assert_close(good, torch.ones_like(good))


def test_candidate_zero_win_rate_is_measured_not_constant():
    from morphoflow_ihc.trajectory import reward_group_stats
    rewards = torch.tensor([[0.9, 0.8], [0.5, 0.8], [0.1, 0.0], [0.2, 0.1]])
    _, stats = reward_group_stats(rewards, Config())
    assert stats["candidate0_win_rate"] == pytest.approx(0.75)


def test_epoch_order_resumes_at_exact_pair_and_crop_seed():
    from morphoflow_ihc.engine import EpochOrder
    continuous = EpochOrder(7, 1234, 0)
    first = list(continuous)
    second = list(continuous)
    resumed = EpochOrder(7, 1234, 4)
    assert list(resumed) == first[4:]
    assert list(resumed) == second


def test_policy_action_can_modify_rgb_channels_independently():
    from morphoflow_ihc.trajectory import corrected_velocity
    cfg = Config(markers={'HER2': 0.35}, crop=32, region=8, context=16, overlap=8,
                 channel_mult=(1, 1), ode_steps=4, action_step=2)
    policy = VelocityPolicy(cfg)
    observation = torch.zeros(1, 13, 4, 4)
    assert policy(observation).shape == (1, 3, 4, 4)
    class Dummy:
        pass
    model = Dummy()
    model.cfg = cfg
    base = torch.ones(1, 3, 32, 32)
    action = torch.zeros(1, 3, 4, 4)
    action[:, 0] = 2
    output = corrected_velocity(model, base, action)
    assert torch.all(output[:, 0] > 1)
    torch.testing.assert_close(output[:, 1:], base[:, 1:])
    assert torch.max(torch.abs(output - base)) <= cfg.velocity_limit + 1e-6


def test_policy_observation_uses_overlapping_windows_and_reflected_padding():
    cfg = Config(crop=32, region=8, context=16, overlap=8, channel_mult=(1, 1),
                 policy_field_mode="overlapping")
    policy = VelocityPolicy(cfg)
    h = torch.rand(1, 3, 32, 32)
    state = torch.rand(1, 3, 32, 32)
    velocity = torch.rand_like(state)
    compartments = torch.rand(1, 3, 8, 8)
    observation = policy.observation(h, state, velocity, compartments, 0.5)
    # This compatibility mode keeps a compact PPO action dimension.
    assert observation.shape == (1, 13, 4, 4)
    assert all(layer.padding_mode == "reflect" for layer in policy.net
               if isinstance(layer, torch.nn.Conv2d) and layer.kernel_size == (3, 3))

    def impulse_at(column):
        image = torch.zeros_like(h)
        image[0, 0, 16, column] = 1
        return policy.observation(image, torch.zeros_like(state), torch.zeros_like(velocity),
                                  torch.zeros_like(compartments), 0.5)

    # The intermediate mode keeps observations continuous across boundaries.
    torch.testing.assert_close(impulse_at(7)[:, 0], impulse_at(8)[:, 0], rtol=0, atol=0)


def test_dense_policy_field_is_translation_equivariant_and_pixel_resolved():
    from morphoflow_ihc.trajectory import _policy_morphology_weights

    cfg = Config(crop=32, region=8, context=16, overlap=8, channel_mult=(1, 1),
                 policy_field_mode="dense_smoothed")
    policy = VelocityPolicy(cfg)
    h = torch.zeros(1, 3, 32, 32)
    state = torch.zeros_like(h)
    velocity = torch.zeros_like(h)
    compartments = torch.zeros(1, 3, 8, 8)

    def impulse_at(column):
        image = h.clone()
        image[0, 0, 16, column] = 1
        return policy.observation(image, state, velocity, compartments, 0.5)

    first = impulse_at(12)
    shifted = impulse_at(13)
    assert first.shape == (1, 13, 32, 32)
    torch.testing.assert_close(shifted, torch.roll(first, shifts=1, dims=-1), rtol=0, atol=0)
    structure = torch.rand(1, 3, 32, 32)
    assert _policy_morphology_weights(structure, cfg).shape == (1, 3, 32, 32)
    legacy = Config(crop=32, region=8, context=16, overlap=8, channel_mult=(1, 1))
    assert _policy_morphology_weights(structure, legacy).shape == (1, 3, 8, 8)


def test_dense_policy_correction_smooths_latent_actions_without_a_region_lattice():
    from morphoflow_ihc.trajectory import corrected_velocity

    cfg = Config(crop=32, region=8, context=16, overlap=8, channel_mult=(1, 1),
                 flow_space="stain", policy_control_space="dab_only",
                 policy_field_mode="dense_smoothed", velocity_limit=1.0)
    model = SimpleNamespace(cfg=cfg)
    base = torch.zeros(1, 3, 32, 32)
    action = torch.where(torch.arange(32).view(1, 1, 1, 32) % 2 == 0, 6.0, -6.0)
    action = action.expand(1, 1, 32, 32)
    corrected = corrected_velocity(model, base, action)
    expected_raw = action.tanh() * cfg.velocity_rms_floor
    raw_variation = (expected_raw[..., 1:] - expected_raw[..., :-1]).abs().mean()
    corrected_variation = (corrected[:, 1:2, ..., 1:] - corrected[:, 1:2, ..., :-1]).abs().mean()
    assert corrected.shape == base.shape
    assert corrected_variation < raw_variation * 0.1
    assert torch.count_nonzero(corrected[:, (0, 2)]) == 0


def test_dab_only_policy_controls_one_stain_coordinate_and_reuses_three_channel_checkpoint():
    from morphoflow_ihc.trajectory import corrected_velocity, policy_mean_action

    cfg = Config(markers={"HER2": 0.35}, crop=32, region=8, context=16, overlap=8,
                 channel_mult=(1, 1), flow_space="stain", policy_control_space="dab_only")
    policy = VelocityPolicy(cfg)
    observation = torch.randn(1, 13, 4, 4)
    mean = policy_mean_action(policy, observation, cfg)
    assert policy(observation).shape == (1, 3, 4, 4)  # legacy checkpoint tensor shape
    assert mean.shape == (1, 1, 4, 4)
    mean.sum().backward()
    output_weight_grad = policy.net[-1].weight.grad
    output_bias_grad = policy.net[-1].bias.grad
    assert torch.count_nonzero(output_weight_grad[[0, 2]]) == 0
    assert torch.count_nonzero(output_bias_grad[[0, 2]]) == 0

    class Dummy:
        pass
    model = Dummy()
    model.cfg = cfg
    base = torch.ones(1, 3, 32, 32)
    action = torch.ones(1, 1, 4, 4)
    corrected = corrected_velocity(model, base, action)
    correction = corrected - base
    assert torch.count_nonzero(correction[:, 0]) == 0
    assert torch.count_nonzero(correction[:, 2]) == 0
    assert torch.all(correction[:, 1] > 0)


def test_dab_only_policy_control_rejects_rgb_flow():
    with pytest.raises(ValueError, match="requires stain-space flow"):
        Config(markers={"HER2": 0.35}, crop=32, region=8, context=16, overlap=8,
               channel_mult=(1, 1), policy_control_space="dab_only")


def test_dab_axis_formal_pilot_changes_only_the_policy_control_space():
    from dataclasses import asdict
    from pathlib import Path
    from morphoflow_ihc.config import read_config

    root = Path(__file__).resolve().parents[1] / "configs"
    formal = asdict(read_config(root / "mist_her2_formal_ppo1.json"))
    pilot = asdict(read_config(root / "mist_her2_formal_ppo1_dab_axis_pilot.json"))
    formal["policy_control_space"] = "dab_only"
    assert pilot == formal


def test_counterfactual_time_policy_observes_flow_time_and_zero_action_anchors_advantage():
    from morphoflow_ihc.trajectory import reward_group_stats

    cfg = Config(crop=32, region=8, context=16, overlap=8, channel_mult=(1, 1),
                 ode_steps=4, policy_trajectory_mode="counterfactual_time")
    policy = VelocityPolicy(cfg)
    torch.nn.init.normal_(policy.net[-1].weight, std=0.01)
    observation = torch.zeros(2, 13, 2, 2)
    observation[:, -1] = torch.tensor([0.25, 0.75])[:, None, None]
    means = policy(observation)
    assert means.shape == (2, 3, 2, 2)
    assert not torch.equal(means[0], means[1])

    rewards = torch.tensor([[0.31, 0.28], [0.27, 0.29]])
    zero_action = torch.tensor([0.40, 0.25])
    informative, stats = reward_group_stats(rewards, cfg, zero_action)
    assert informative.tolist() == [True, True]
    assert stats["candidate_beats_zero_fraction"] == pytest.approx(0.5)
    assert stats["zero_action_reward"] == pytest.approx(0.325)


def test_counterfactual_time_sampling_compares_each_step_to_same_trajectory_noop():
    from morphoflow_ihc.model import StainFlow
    from morphoflow_ihc.trajectory import collect, sample_rgb

    torch.set_num_threads(2)
    torch.manual_seed(121)
    cfg = Config(crop=32, region=8, reward_region=16, flow_region=16,
                 context=16, overlap=8, channel_mult=(1, 1), ode_steps=2,
                 policy_trajectory_mode="counterfactual_time", nce_weight=0,
                 adversarial_weight=0, flow_space="stain",
                 policy_total_correction_budget=True, policy_stain_gamut_guard=False)
    model = StainFlow(cfg).eval()
    policy = VelocityPolicy(cfg).eval()
    he = torch.rand(1, 3, 32, 32).mul(2).sub(1)
    reference = torch.rand_like(he).mul(2).sub(1)
    marker = torch.zeros(1, dtype=torch.long)
    torch.manual_seed(5)
    with torch.no_grad():
        experience = collect(model, policy, he, reference, marker)
    observation, mean, actions, log_prob, rewards, zero_reward, step = experience[:7]
    quality_weights = experience[7]
    assert observation.shape == (1, 13, 4, 4)
    assert actions.shape == (cfg.trajectory_candidates, 1, 3, 4, 4)
    assert log_prob.shape == rewards.shape == (cfg.trajectory_candidates, 1)
    assert zero_reward.shape == (1,)
    assert quality_weights.shape == rewards.shape
    assert torch.all((quality_weights > 0) & (quality_weights <= 1))
    assert step in (0, 1)
    assert torch.isfinite(rewards).all() and torch.isfinite(zero_reward).all()
    noise = torch.randn_like(he)
    with torch.no_grad():
        guided = sample_rgb(model, he, marker, noise, policy)
        baseline = sample_rgb(model, he, marker, noise, None)
    # Zero-initialized policy means deployment must initially match the base flow.
    torch.testing.assert_close(guided, baseline, rtol=0, atol=0)


def test_soft_quality_weights_never_reject_and_downweight_regressions():
    from morphoflow_ihc.trajectory import soft_quality_weight

    baseline_support = torch.tensor([0.8, 0.8])
    baseline_white = torch.tensor([0.1, 0.1])
    support = torch.tensor([0.6, 0.8])
    white = torch.tensor([0.2, 0.1])
    weights = soft_quality_weight(support, white, baseline_support, baseline_white)
    assert torch.all((weights > 0) & (weights <= 1))
    assert weights[0] < weights[1]


@pytest.mark.parametrize("reward_mode", ["support_amount", "regional_mass"])
def test_full_path_counterfactual_collects_stepwise_leave_one_out_ppo_data(reward_mode):
    from unittest.mock import patch

    from morphoflow_ihc.model import StainFlow
    from morphoflow_ihc import trajectory
    from morphoflow_ihc.trajectory import policy_update, sample_full_path_counterfactual

    torch.set_num_threads(2)
    torch.manual_seed(45)
    cfg = Config(crop=32, region=8, reward_region=16, flow_region=16,
                 context=16, overlap=8, channel_mult=(1, 1), ode_steps=4,
                 policy_trajectory_mode="full_path_counterfactual", nce_weight=0,
                 adversarial_weight=0, flow_space="stain",
                 policy_control_space="dab_only",
                 policy_field_mode="dense_smoothed",
                 policy_reward_mode=reward_mode,
                 policy_total_correction_budget=True, policy_stain_gamut_guard=False)
    model = StainFlow(cfg).eval().requires_grad_(False)
    policy = VelocityPolicy(cfg).eval()
    he = torch.rand(1, 3, 32, 32).mul(2).sub(1)
    reference = torch.rand_like(he).mul(2).sub(1)
    marker = torch.zeros(1, dtype=torch.long)
    noise = torch.rand_like(he).mul(2).sub(1)
    torch.manual_seed(46)
    with patch.object(model, "velocity", wraps=model.velocity) as velocity, \
            patch.object(trajectory, "rgb_to_dab", wraps=trajectory.rgb_to_dab) as dab_projection, \
            patch.object(trajectory, "reference_tissue_mask",
                         wraps=trajectory.reference_tissue_mask) as tissue_mask:
        experience = sample_full_path_counterfactual(model, policy, he, marker, noise, reference)
        # Four original steps plus three, two, one and zero suffix steps.
        assert velocity.call_count == 10
        # One reference projection, one for each of the five terminal paths.
        assert dab_projection.call_count == 1 + cfg.ode_steps + 1
        # The reference tissue mask is shared by the full path and all ablations.
        assert tissue_mask.call_count == 1
    observations, means, actions, log_probs, advantages, baselines, quality_weights = experience
    assert observations.shape == (4, 1, 13, 32, 32)
    assert means.shape == actions.shape == (4, 1, 1, 32, 32)
    assert log_probs.shape == actions.shape
    assert advantages.shape == (4, 1, 1, 32, 32)
    assert baselines.shape == quality_weights.shape == (4, 1)
    assert torch.isfinite(advantages).all() and torch.isfinite(baselines).all()
    assert torch.all((quality_weights > 0) & (quality_weights <= 1))
    optimizer = torch.optim.AdamW(policy.parameters(), lr=cfg.rl_lr)
    stats = policy_update(policy, optimizer, experience, cfg, passes=1)
    assert 0.0 <= stats["signal_fraction"] <= 1.0
    assert torch.isfinite(torch.tensor(stats["policy_loss"]))


def test_policy_step_masks_match_all_off_and_all_on_trajectory_controls():
    from morphoflow_ihc.model import StainFlow
    from morphoflow_ihc.trajectory import sample_policy_step_mask, sample_rgb

    torch.set_num_threads(2)
    torch.manual_seed(46)
    cfg = Config(crop=32, region=8, context=16, overlap=8, channel_mult=(1, 1),
                 ode_steps=2, policy_trajectory_mode="full_path_counterfactual")
    model = StainFlow(cfg).eval()
    policy = VelocityPolicy(cfg).eval()
    he = torch.rand(1, 3, 32, 32).mul(2).sub(1)
    noise = torch.rand_like(he).mul(2).sub(1)
    with torch.inference_mode():
        all_off = sample_policy_step_mask(model, policy, he, torch.zeros(1, dtype=torch.long), noise,
                                          (False, False))
        all_on = sample_policy_step_mask(model, policy, he, torch.zeros(1, dtype=torch.long), noise,
                                         (True, True))
        base = sample_rgb(model, he, torch.zeros(1, dtype=torch.long), noise, None)
        guided = sample_rgb(model, he, torch.zeros(1, dtype=torch.long), noise, policy)
    torch.testing.assert_close(all_off, base, rtol=0, atol=0)
    torch.testing.assert_close(all_on, guided, rtol=0, atol=0)


def test_policy_trajectory_budget_matches_single_step_integrated_limit():
    from types import SimpleNamespace
    from morphoflow_ihc.trajectory import corrected_velocity

    base = torch.full((1, 3, 8, 8), 0.2)
    action = torch.full((1, 3, 2, 2), 0.7)
    single = SimpleNamespace(cfg=Config(crop=32, region=8, context=16, overlap=8,
                                        channel_mult=(1, 1), velocity_limit=1.0,
                                        ode_steps=4, policy_total_correction_budget=False))
    temporal = SimpleNamespace(cfg=Config(crop=32, region=8, context=16, overlap=8,
                                           channel_mult=(1, 1), velocity_limit=1.0,
                                           ode_steps=4, policy_trajectory_mode="counterfactual_time",
                                           policy_total_correction_budget=True))
    one_step_delta = corrected_velocity(single, base, action) - base
    each_temporal_step_delta = corrected_velocity(temporal, base, action) - base
    torch.testing.assert_close(each_temporal_step_delta * temporal.cfg.ode_steps, one_step_delta)


def test_policy_stain_gamut_guard_cannot_add_out_of_gamut_od_at_euler_step():
    from morphoflow_ihc.model import StainFlow
    from morphoflow_ihc.trajectory import corrected_velocity

    torch.manual_seed(23)
    cfg = Config(crop=32, region=8, context=16, overlap=8, channel_mult=(1, 1),
                 flow_space="stain", ode_steps=4, policy_trajectory_mode="counterfactual_time",
                 policy_total_correction_budget=True,
                 policy_stain_gamut_guard=True)
    model = StainFlow(cfg).eval()
    # Construct coefficient states from valid per-RGB optical densities, then
    # assert the policy intervention stays within the uncorrected step's gamut.
    rgb_od = torch.rand(1, 3, 8, 8) * 2.0
    state = torch.einsum("ij,bjhw->bihw", torch.linalg.inv(model.stain_basis), rgb_od)
    base = torch.randn_like(state) * 0.1
    action = torch.randn(1, 3, 2, 2)
    dt = 0.25
    guided_velocity = corrected_velocity(model, base, action, state=state, dt=dt)
    guided_od = torch.einsum("ij,bjhw->bihw", model.stain_basis, state + dt * guided_velocity)
    base_od = torch.einsum("ij,bjhw->bihw", model.stain_basis, state + dt * base)
    guided_outside = (-guided_od).clamp_min(0) + (guided_od - math.log(256)).clamp_min(0)
    base_outside = (-base_od).clamp_min(0) + (base_od - math.log(256)).clamp_min(0)
    assert torch.all(guided_outside <= base_outside + 1e-6)
    base_white = (256 * torch.exp(-base_od) - 1).round() >= 255
    guided_white = (256 * torch.exp(-guided_od) - 1).round() >= 255
    assert torch.all(guided_white.sum(dim=1) <= base_white.sum(dim=1))


def test_legacy_policy_checkpoint_pads_time_channel_without_changing_old_function(tmp_path):
    from morphoflow_ihc.engine import open_checkpoint
    from morphoflow_ihc.model import StainFlow

    cfg = Config(crop=32, region=8, context=16, overlap=8, channel_mult=(1, 1))
    model, old_policy = StainFlow(cfg), VelocityPolicy(cfg)
    old_weight = old_policy.net[0].weight[:, :12].clone()
    legacy_policy = old_policy.state_dict()
    legacy_policy["net.0.weight"] = old_weight
    path = tmp_path / "legacy_joint.pt"
    torch.save({"format": 11, "stage": "rl", "step": 1, "config": asdict(cfg),
                "model": model.state_dict(), "policy": legacy_policy}, path)
    loaded_model, loaded_policy, _ = open_checkpoint(path, torch.device("cpu"), allow_legacy=True)
    assert loaded_model.cfg.policy_trajectory_mode == "single_step"
    assert loaded_policy.net[0].weight.shape[1] == 13
    assert torch.count_nonzero(loaded_policy.net[0].weight[:, 12]) == 0
    observation = torch.rand(1, 13, 2, 2)
    observation[:, 12] = 0
    with torch.no_grad():
        old_hidden = torch.nn.functional.conv2d(
            observation[:, :12], old_weight, old_policy.net[0].bias, padding=1
        )
        expected = old_policy.net[1:](old_hidden).clamp(-5, 5)
    torch.testing.assert_close(expected, loaded_policy(observation))


def test_paired_reward_is_smoother_to_small_section_shifts():
    from morphoflow_ihc.model import StainFlow
    from morphoflow_ihc.trajectory import paired_expression_reward

    cfg = Config(markers={"HER2": 0.35}, crop=32, region=8, context=16, overlap=8,
                 channel_mult=(1, 1), ode_steps=4, action_step=2)
    model = StainFlow(cfg).eval()
    he_vector = torch.tensor(cfg.stain_h)
    he_vector = he_vector / he_vector.norm()
    dab_vector = torch.tensor(cfg.stain_d)
    dab_vector = dab_vector / dab_vector.norm()
    he_od = torch.full((1, 1, 32, 32), 0.2)
    target = torch.zeros_like(he_od)
    target[:, :, 4:12, 4:12] = 0.8
    nearby = torch.zeros_like(he_od)
    nearby[:, :, 6:14, 6:14] = 0.8
    distant = torch.zeros_like(he_od)
    distant[:, :, 20:28, 20:28] = 0.8

    def render(dab):
        return 2 * torch.exp(-he_od * he_vector[None, :, None, None]
                             - dab * dab_vector[None, :, None, None]) - 1

    reference = render(target)
    with torch.no_grad():
        exact = paired_expression_reward(model, reference, reference, torch.zeros(1, dtype=torch.long))
        small_shift = paired_expression_reward(model, render(nearby), reference, torch.zeros(1, dtype=torch.long))
        large_shift = paired_expression_reward(model, render(distant), reference, torch.zeros(1, dtype=torch.long))
    assert exact.item() > small_shift.item() > large_shift.item()


def test_regional_score_uses_overlapping_windows_and_normalizes_image_edges():
    from morphoflow_ihc.trajectory import overlapping_average

    image = torch.arange(64, dtype=torch.float32).view(1, 1, 8, 8)
    windows = overlapping_average(image, 4)
    valid = overlapping_average(torch.ones_like(image), 4)
    assert len(windows) == len(valid) == 1
    assert windows[0].shape == (1, 1, 5, 5)
    assert windows[0][0, 0, 0, 0].item() == pytest.approx(18 / 16)
    # The first window overlaps the image by only one quarter; division by
    # this support fraction recovers the true mean of its valid 2x2 pixels.
    assert (windows[0][0, 0, 0, 0] / valid[0][0, 0, 0, 0]).item() == pytest.approx(4.5)


def test_cfm_regional_average_keeps_four_phase_semantics():
    from morphoflow_ihc.trajectory import regional_average

    image = torch.arange(64, dtype=torch.float32).view(1, 1, 8, 8)
    phases = regional_average(image, 4)
    assert len(phases) == 4
    assert [tuple(phase.shape[-2:]) for phase in phases] == [(2, 2), (2, 3), (3, 2), (3, 3)]


def test_paired_reward_gradient_reaches_flow():
    from morphoflow_ihc.model import StainFlow
    from morphoflow_ihc.trajectory import paired_expression_reward, sample_rgb

    torch.set_num_threads(2)
    torch.manual_seed(39)
    cfg = Config(crop=32, region=8, context=16, overlap=8,
                 channel_mult=(1, 1), ode_steps=2, action_step=0)
    model = StainFlow(cfg)
    model.critic.requires_grad_(False)
    model.patch_encoder.requires_grad_(False)
    policy = VelocityPolicy(cfg).requires_grad_(False)
    he = torch.rand(1, 3, 32, 32).mul(2).sub(1)
    marker = torch.zeros(1, dtype=torch.long)
    reference = torch.rand_like(he).mul(2).sub(1)
    generated = sample_rgb(model, he, marker, torch.randn_like(he), policy)
    reward = paired_expression_reward(model, generated, reference, marker).mean()
    reward.backward()
    assert any(p.grad is not None and torch.isfinite(p.grad).all() and p.grad.abs().sum() > 0
               for p in model.net.parameters())
    assert all(p.grad is None for module in (policy, model.critic, model.patch_encoder)
               for p in module.parameters())




def test_policy_guides_generator_rollout_without_being_updated_by_generator_step():
    from morphoflow_ihc.engine import flow_optimizers, flow_update
    from morphoflow_ihc.model import StainFlow

    torch.set_num_threads(2)
    torch.manual_seed(51)
    cfg = Config(markers={"HER2": 0.35}, crop=32, region=8, context=16, overlap=8,
                 channel_mult=(1, 1), ode_steps=2, action_step=0,
                 morphology_width=8, morphology_channels=8,
                 patch_projection_dim=8, nce_patches=4)
    model, policy = StainFlow(cfg), VelocityPolicy(cfg)
    with torch.no_grad():
        policy.net[-1].bias.fill_(0.5)
    image = torch.rand(1, 3, 32, 32).mul(2).sub(1)
    he = torch.rand_like(image).mul(2).sub(1)
    marker = torch.zeros(1, dtype=torch.long)
    torch.manual_seed(77)
    _, _, base = model.losses(image, he, marker)
    torch.manual_seed(77)
    _, _, guided = model.losses(image, he, marker, policy=policy)
    assert not torch.allclose(base, guided)

    generator_optimizer, critic_optimizer = flow_optimizers(model)
    generator_parameter = next(model.net.parameters())
    generator_before = generator_parameter.detach().clone()
    policy_before = {name: value.detach().clone() for name, value in policy.state_dict().items()}
    flow_update(model, generator_optimizer, critic_optimizer, image, he, marker, policy=policy)
    assert not torch.equal(generator_before, generator_parameter)
    assert all(torch.equal(value, policy.state_dict()[name]) for name, value in policy_before.items())
    assert all(parameter.requires_grad for parameter in policy.parameters())


def test_cut_style_patchnce_uses_shared_positive_positions_and_gradients():
    from morphoflow_ihc.patchnce import PatchNCELoss, PatchSampleF

    torch.manual_seed(9)
    sampler = PatchSampleF(8, 16)
    source = torch.randn(2, 8, 4, 4)
    generated = torch.randn(2, 8, 4, 4, requires_grad=True)
    positions = torch.tensor([0, 2, 5, 9, 12, 15])
    key = sampler(source, positions)
    query = sampler(generated, positions)
    loss = PatchNCELoss(temperature=0.07)(query, key)
    loss.backward()
    assert torch.isfinite(loss) and loss.item() > 0
    assert generated.grad is not None and generated.grad.abs().sum() > 0
    assert all(parameter.grad is not None and parameter.grad.abs().sum() > 0
               for parameter in sampler.parameters())
    assert key.shape == query.shape == (2, 6, 16)
