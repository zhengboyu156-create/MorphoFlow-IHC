from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

from morphoflow_ihc.config import Config, read_config
from morphoflow_ihc.maps_protocol import fp32_no_tf32
from morphoflow_ihc.model import StainFlow
from morphoflow_ihc.quality import decode_stain_state, stain_basis
from morphoflow_ihc.spatial_dab import (
    _alignment_confidence,
    _binomial_blur,
    _tile_correlations,
    prepare_spatial_dab_target,
    spatial_dab_error,
)
from morphoflow_ihc.trajectory import (
    _counterfactual_spatial_advantage,
    prepare_paired_dab_targets,
    paired_expression_reward_components,
    rgb_to_dab,
    reward_reference,
)


def candidate_config(**overrides):
    path = Path(__file__).resolve().parents[1] / "configs" / "mist_her2_spatial_dab.json"
    settings = {
        "crop": 32, "context": 16, "region": 8, "reward_region": 16,
        "overlap": 8, "channel_mult": (1, 1),
        # Tiny synthetic crops cannot exercise the full 16px training search.
        "dab_alignment_max_shift": 4,
    }
    settings.update(overrides)
    return replace(read_config(path), **settings)


def test_spatial_dab_profile_uses_unit_coefficients_for_three_generator_objectives():
    path = Path(__file__).resolve().parents[1] / "configs" / "mist_her2_spatial_dab.json"
    cfg = read_config(path)
    assert cfg.flow_objective == "phase_regional_od_expression"
    assert cfg.flow_dab_spatial_weight == 0.125
    assert cfg.nce_weight == 1.0
    assert cfg.adversarial_weight == 1.0
    assert cfg.flow_dab_mass_weight == 0.0
    assert cfg.policy_field_mode == "regional"
    assert cfg.dab_alignment_max_shift == 16
    assert cfg.antialias_filter == "binomial3"
    # Checkpoints created before this setting existed retain regional inputs.
    assert Config().policy_field_mode == "regional"


def test_config_rejects_alignment_tiles_without_search_context():
    with pytest.raises(ValueError, match="alignment crop/tile"):
        Config(crop=24, region=8, reward_region=8, flow_region=8, context=16,
               overlap=8, channel_mult=(1, 1), dab_alignment_max_shift=8,
               dab_alignment_tile_size=16)

    # Shift is configured in RGB pixels and converted to pooled pixels once.
    valid = Config(crop=32, region=8, reward_region=8, flow_region=8, context=16,
                   overlap=8, channel_mult=(1, 1), dab_alignment_max_shift=8,
                   dab_alignment_tile_size=32)
    assert valid.dab_alignment_max_shift == 8


def test_coarse_to_fine_alignment_finds_twelve_pixel_local_translation():
    cfg = candidate_config(crop=128, reward_region=32, overlap=16,
                           dab_alignment_tile_size=128, dab_alignment_max_shift=16)
    marker = torch.zeros(1, dtype=torch.long)
    torch.manual_seed(9)
    h = 0.1 + 0.7 * torch.rand(1, 1, 128, 128)
    dab = torch.zeros_like(h)
    dab[:, :, 40:76, 38:70] = 0.8
    translated_h = torch.roll(h, shifts=(12, -10), dims=(-2, -1))
    translated_dab = torch.roll(dab, shifts=(12, -10), dims=(-2, -1))
    he = render(h, torch.zeros_like(h), cfg)
    reference = render(translated_h, translated_dab, cfg)

    target = prepare_spatial_dab_target(
        he, reference, rgb_to_dab(reference, cfg), cfg, marker,
    )

    torch.testing.assert_close(target.shift_xy, torch.tensor([[ -10.0, 12.0 ]]), atol=2.0, rtol=0)
    assert target.tile_boundary_mass.max() < 0.5
    # The corrected label must favor the original membrane coordinates.
    assert spatial_dab_error(dab, target).item() < spatial_dab_error(translated_dab, target).item()


def test_unregistered_mode_skips_search_and_keeps_shift_tolerant_envelope():
    cfg = candidate_config(
        crop=64, reward_region=32, overlap=16,
        dab_alignment_tile_size=64, dab_alignment_max_shift=0,
        dab_alignment_confidence_mode="unregistered",
        spatial_dab_metric="od_universal",
    )
    marker = torch.zeros(1, dtype=torch.long)
    he = torch.full((1, 3, 64, 64), -0.1)
    dab = torch.zeros(1, 1, 64, 64)
    dab[:, :, 20:44, 20:44] = 0.8
    ref = render(torch.full_like(dab, 0.2), dab, cfg)
    target = prepare_spatial_dab_target(he, ref, rgb_to_dab(ref, cfg), cfg, marker)
    # Must NOT fall into the confidence=1.0 pixel-MSE trap when max_shift=0.
    assert float(target.confidence.max()) == 0.0
    assert target.tile_similarity.numel() == 0
    # A 1-pixel shift in pooled coordinates (2 native px) must stay tolerated
    # far better than exact pixel matching (confidence=1.0).
    shifted_dab = torch.roll(dab, shifts=(2, 0), dims=(-2, -1))
    err_unreg = spatial_dab_error(shifted_dab, target).item()
    cfg_exact = replace(cfg, dab_alignment_confidence_mode="reciprocal_peak")
    target_exact = prepare_spatial_dab_target(he, ref, rgb_to_dab(ref, cfg_exact), cfg_exact, marker)
    assert float(target_exact.confidence.min()) == 1.0
    err_exact = spatial_dab_error(shifted_dab, target_exact).item()
    assert err_unreg < err_exact
    # Blurred edges (losing membrane sharpness) must still be strongly penalized.
    blurred = _binomial_blur(dab, passes=3)
    assert spatial_dab_error(blurred, target).item() > spatial_dab_error(dab, target).item()

    with pytest.raises(ValueError, match="dab_alignment_max_shift=0"):
        candidate_config(dab_alignment_confidence_mode="unregistered", dab_alignment_max_shift=4)


def test_tile_correlations_match_centered_cosines_for_overlapping_and_flat_patches():
    generator = torch.Generator().manual_seed(71)
    source = torch.randn(2, 1, 28, 32, generator=generator)
    target = torch.randn(2, 1, 28, 32, generator=generator)
    origins = torch.tensor([[0, 0], [7, 9], [12, 16]])
    # Include nonzero constants in just part of the search area.
    target[0, :, :10, :10] = 0.1
    source[1, :, 15:25, 19:29] = 0.1
    scores = _tile_correlations(source, target, origins, tile=16, margin=3)
    expected = []
    for y, x in origins.tolist():
        query = source[:, 0, y + 3:y + 13, x + 3:x + 13].double().flatten(1)
        region = target[:, 0, y:y + 16, x:x + 16].double()
        patches = region.unfold(1, 10, 1).unfold(2, 10, 1).reshape(2, 49, 100)
        expected.append(torch.nn.functional.cosine_similarity(
            (query - query.mean(-1, keepdim=True))[:, None],
            patches - patches.mean(-1, keepdim=True), dim=-1,
        ))
    torch.testing.assert_close(scores, torch.stack(expected, dim=1).float(), atol=1e-6, rtol=1e-5)
    assert scores[0, 0, 0] == 0
    assert torch.count_nonzero(scores[1, 2]) == 0


@pytest.mark.parametrize("device", ["cpu", "cuda"] if torch.cuda.is_available() else ["cpu"])
def test_alignment_recovers_integer_translations_including_between_grid_points(device):
    cfg = candidate_config(crop=128, reward_region=32, overlap=16,
                           dab_alignment_tile_size=128, dab_alignment_max_shift=16)
    h = 0.1 + 0.7 * torch.rand(1, 1, 128, 128, generator=torch.Generator().manual_seed(9527))
    dab = torch.zeros_like(h)
    dab[:, :, 32:88, 36:78] = 0.66
    dab[:, :, 36:84, 40:74] = 0
    axis = range(-16, 17)
    he = render(h, torch.zeros_like(h), cfg).to(device).expand(len(axis), -1, -1, -1)
    reference = render(h, dab, cfg).to(device)
    marker = torch.zeros(len(axis), device=device, dtype=torch.long)
    expected_dab = dab[:, :, 16:-16:2, 16:-16:2].to(device).expand(len(axis), -1, -1, -1)
    with fp32_no_tf32():
        for dx in axis:
            shifted = torch.cat([torch.roll(reference, (dy, dx), (-2, -1)) for dy in axis])
            target = prepare_spatial_dab_target(he, shifted, rgb_to_dab(shifted, cfg), cfg, marker)
            expected_xy = h.new_tensor([(dx, dy) for dy in axis]).to(device)
            torch.testing.assert_close(target.shift_xy, expected_xy, atol=2.0, rtol=0)
            # Only on-grid translations can reproduce the pooled DAB samples exactly.
            if dx % 2 == 0:
                torch.testing.assert_close(target.dab[::2, :, 8:-8, 8:-8], expected_dab[::2],
                                           atol=1e-4, rtol=0)
                boundary = expected_xy[::2].abs().amax(dim=1) == 16
                assert torch.equal(target.tile_boundary_mass[::2, 0] > 0.5, boundary)
            unsupported = target.confidence == 0
            assert torch.equal(target.dab[unsupported], target.unregistered_dab[unsupported])


def test_minimum_valid_template_handles_overlapping_tiles_without_gaps():
    cfg = candidate_config(crop=96, reward_region=32, overlap=16,
                           dab_alignment_tile_size=48, dab_alignment_max_shift=16)
    h = torch.rand(1, 1, 96, 96, generator=torch.Generator().manual_seed(311))
    he = render(h, torch.zeros_like(h), cfg)
    reference = render(h, h * 0.2, cfg)
    target = prepare_spatial_dab_target(he, reference, rgb_to_dab(reference, cfg), cfg,
                                        torch.zeros(1, dtype=torch.long))
    assert (target.confidence[..., 8:-8, 8:-8] > 0).all()
    torch.testing.assert_close(target.dab, target.unregistered_dab, atol=1e-5, rtol=0)


def render(hematoxylin, dab, cfg):
    state = torch.cat((hematoxylin, dab, torch.zeros_like(dab)), dim=1)
    return decode_stain_state(state, stain_basis(cfg))


def test_candidate_retains_real_color_and_raw_critic_reference():
    cfg = candidate_config()
    model = StainFlow(cfg)
    legacy = StainFlow(replace(cfg, stain_palette_constraint=True, flow_dab_spatial_weight=0.0,
                               policy_dab_spatial_weight=0.0))
    samples = torch.tensor([[220, 220, 220], [80, 150, 180], [180, 90, 120],
                            [0, 0, 0], [255, 255, 255]]).T[None, :, None, :]
    rgb = samples.float().div(127.5).sub(1)
    torch.testing.assert_close(model.render_state(model.flow_target(rgb)), rgb, atol=1e-6, rtol=0)
    torch.testing.assert_close(model.critic_reference(rgb), rgb, atol=0, rtol=0)
    assert (legacy.render_state(legacy.flow_target(rgb)) - rgb).abs().max() > 0.05


def test_translation_comes_from_paired_h_not_from_dab():
    cfg = candidate_config()
    marker = torch.zeros(2, dtype=torch.long)
    h = torch.zeros(2, 1, 32, 32)
    h[:, :, 8:16, 8:12] = 0.45
    h[:, :, 12:22, 18:24] = 0.7
    dab = torch.zeros_like(h)
    dab[:, :, 10:12, 8:14] = 0.8
    shifts = ((-2, 4), (4, -2))
    translated_h = torch.stack([
        torch.roll(image, shift, dims=(-2, -1)) for image, shift in zip(h, shifts)
    ])
    translated_dab = torch.stack([
        torch.roll(image, shift, dims=(-2, -1)) for image, shift in zip(dab, shifts)
    ])
    he = render(h, torch.zeros_like(h), cfg)
    reference = render(translated_h, translated_dab, cfg)
    target = prepare_spatial_dab_target(he, reference, rgb_to_dab(reference, cfg), cfg, marker)
    torch.testing.assert_close(target.shift_xy, torch.tensor([[4.0, -2.0], [-2.0, 4.0]]),
                               atol=1e-3, rtol=0)
    assert target.tile_boundary_mass.max() > 0.8
    assert target.tile_confidence.max() > 0
    assert target.tile_confidence.max() < target.tile_similarity.max()
    aligned = spatial_dab_error(rgb_to_dab(render(h, dab, cfg), cfg), target)
    shifted = spatial_dab_error(rgb_to_dab(render(h, translated_dab, cfg), cfg), target)
    # Boundary hits are deliberately softened because the true shift may be
    # larger than the configured search range.
    assert torch.all(aligned < 0.01)
    assert torch.all(shifted > 0.1)


def test_local_alignment_confidence_is_high_on_matching_texture_and_soft_on_blank_tiles():
    cfg = replace(candidate_config(), crop=128, reward_region=32, overlap=16,
                  dab_alignment_tile_size=64)
    marker = torch.zeros(1, dtype=torch.long)
    h = torch.zeros(1, 1, 128, 128)
    h[:, :, 8:24, 8:14] = 0.45
    h[:, :, 17:31, 18:26] = 0.7
    h[:, :, 42:52, 10:23] = 0.35
    dab = torch.zeros_like(h)
    dab[:, :, 10:16, 8:20] = 0.8
    he = render(h, torch.zeros_like(h), cfg)
    reference = render(h, dab, cfg)
    target = prepare_spatial_dab_target(he, reference, rgb_to_dab(reference, cfg), cfg, marker)
    assert target.tile_confidence.shape[1] > 1
    assert target.tile_confidence.max() > 0.8
    assert target.tile_similarity.max() > 0.8
    assert target.tile_margin.max() > 0
    assert target.tile_confidence.min() < 1e-4
    assert target.confidence.min() == 0
    assert target.confidence.max() > 0.5


def test_alignment_confidence_requires_both_similarity_and_a_unique_offset():
    correlations = torch.tensor([
        [0.95, 0.10, -0.20, -0.10],  # Strong, unambiguous match.
        [0.95, 0.94, 0.10, 0.00],   # Strong but ambiguous repeated structure.
        [0.08, 0.07, 0.06, 0.00],   # Weak match, even with a nonzero margin.
        [0.00, 0.00, 0.00, 0.00],   # Featureless/equal offsets.
    ])
    similarity, margin, confidence = _alignment_confidence(correlations)

    torch.testing.assert_close(similarity, torch.tensor([0.95, 0.95, 0.08, 0.0]))
    assert margin[0] > margin[1] > 0
    assert confidence[0] > 0.9
    assert 0 < confidence[1] < confidence[0] * 0.25
    assert confidence[2] < 0.02
    assert confidence[3] == 0


def test_ambiguous_registration_keeps_shift_tolerant_structure_supervision():
    cfg = candidate_config()
    marker = torch.zeros(1, dtype=torch.long)
    he = render(torch.full((1, 1, 32, 32), 0.2), torch.zeros(1, 1, 32, 32), cfg)
    target_dab = torch.zeros(1, 1, 32, 32)
    target_dab[:, :, 4:8, 4:8] = 0.8
    reference = render(torch.full_like(target_dab, 0.2), target_dab, cfg)
    target = prepare_spatial_dab_target(he, reference, rgb_to_dab(reference, cfg), cfg, marker)

    assert target.confidence.max() == 0  # Blank H structure makes pixel correspondence ambiguous.
    torch.testing.assert_close(spatial_dab_error(target_dab, target), torch.zeros(1), atol=1e-6, rtol=0)
    one_pixel_shift = torch.zeros_like(target_dab)
    one_pixel_shift[..., 1:, 1:] = target_dab[..., :-1, :-1]
    far_shift = torch.zeros_like(target_dab)
    far_shift[..., 8:, 8:] = target_dab[..., :-8, :-8]
    small_error = spatial_dab_error(one_pixel_shift, target)
    far_error = spatial_dab_error(far_shift, target)
    assert small_error.item() > 0  # Confidence no longer turns detail supervision off.
    assert far_error.item() > small_error.item()  # Blur forgives small shifts, not relocation.

    # Same local mean but missing within-tile variation must still be penalized.
    uniform = torch.zeros_like(target_dab)
    uniform[:, :, :16, :16] = target_dab.sum() / (16 * 16)
    assert spatial_dab_error(uniform, target).item() > 0.01


def test_spatial_distance_distinguishes_membranes_stripes_and_speckles_at_equal_mass_and_variance():
    side = 16
    ring = torch.zeros(1, 1, side, side)
    ring[:, :, 4:12, 4:12] = 0.8
    ring[:, :, 6:10, 6:10] = 0
    stripe = torch.zeros_like(ring)
    stripe[:, :, 5:8, :] = 0.8
    speckles = torch.zeros_like(ring)
    speckles[:, :, 1::2, 1:13:2] = 0.8
    # Use exactly the same number of positive pixels, so mean and variance match.
    torch.testing.assert_close(ring.mean(), stripe.mean())
    torch.testing.assert_close(ring.var(), stripe.var())
    torch.testing.assert_close(ring.mean(), speckles.mean())
    torch.testing.assert_close(ring.var(), speckles.var())
    target = SimpleNamespace(
        dab=ring, weights=torch.ones_like(ring), confidence=torch.zeros_like(ring),
        scale=torch.tensor(0.35).view(1, 1, 1, 1),
    )
    ring_rgb_resolution = ring.repeat_interleave(2, -2).repeat_interleave(2, -1)
    stripe_rgb_resolution = stripe.repeat_interleave(2, -2).repeat_interleave(2, -1)
    speckles_rgb_resolution = speckles.repeat_interleave(2, -2).repeat_interleave(2, -1)
    ring_error = spatial_dab_error(ring_rgb_resolution, target)
    stripe_error = spatial_dab_error(stripe_rgb_resolution, target)
    speckles_error = spatial_dab_error(speckles_rgb_resolution, target)
    assert ring_error.item() == pytest.approx(0.0, abs=1e-6)
    assert stripe_error.item() > ring_error.item()
    assert speckles_error.item() > ring_error.item()


def test_relative_depth_error_prefers_correct_stain_and_pushes_pale_dab_up():
    target_dab = torch.zeros(1, 1, 16, 16)
    target_dab[:, :, 4:12, 4:12] = 0.8
    target = SimpleNamespace(
        dab=target_dab, weights=torch.ones_like(target_dab),
        confidence=torch.ones_like(target_dab), scale=torch.tensor(0.35).view(1, 1, 1, 1),
        metric="log_relative",
    )
    rendered_target = target_dab.repeat_interleave(2, -2).repeat_interleave(2, -1)
    pale = (rendered_target * 0.25).requires_grad_()
    darker = rendered_target * 0.75

    exact_error = spatial_dab_error(rendered_target, target)
    pale_error = spatial_dab_error(pale, target)
    darker_error = spatial_dab_error(darker, target)
    torch.testing.assert_close(exact_error, torch.zeros_like(exact_error), atol=1e-6, rtol=0)
    assert pale_error.item() > darker_error.item() > exact_error.item()
    pale_error.mean().backward()
    assert torch.isfinite(pale.grad).all()
    assert pale.grad[:, :, 12:20, 12:20].mean() < 0


def test_relative_profile_retains_detail_when_registration_is_ambiguous():
    cfg = candidate_config(spatial_dab_metric="log_relative")
    marker = torch.zeros(1, dtype=torch.long)
    h = torch.full((1, 1, 32, 32), 0.2)
    dab = torch.zeros_like(h)
    dab[:, :, 10:16, 10:16] = 0.8
    he = render(h, torch.zeros_like(h), cfg)
    reference = render(h, dab, cfg)
    target = prepare_spatial_dab_target(he, reference, rgb_to_dab(reference, cfg), cfg, marker)
    torch.testing.assert_close(target.confidence, torch.zeros_like(target.confidence))
    torch.testing.assert_close(target.comparison_dab, _binomial_blur(target.dab, passes=1))


def test_relative_profile_damps_uncertain_displacements(monkeypatch):
    import morphoflow_ihc.spatial_dab as spatial

    original = spatial._alignment_confidence

    def low_confidence(correlations):
        similarity, margin, confidence = original(correlations)
        return similarity, margin, torch.full_like(confidence, 0.01)

    monkeypatch.setattr(spatial, "_alignment_confidence", low_confidence)
    cfg = candidate_config(crop=128, reward_region=32, overlap=16,
                           dab_alignment_tile_size=128, dab_alignment_max_shift=16)
    marker = torch.zeros(1, dtype=torch.long)
    torch.manual_seed(51)
    h = 0.1 + 0.7 * torch.rand(1, 1, 128, 128)
    dab = torch.zeros_like(h)
    dab[:, :, 40:76, 38:70] = 0.8
    he = render(h, torch.zeros_like(h), cfg)
    reference = render(torch.roll(h, (8, -8), (-2, -1)),
                       torch.roll(dab, (8, -8), (-2, -1)), cfg)
    legacy = prepare_spatial_dab_target(he, reference, rgb_to_dab(reference, cfg), cfg, marker)
    revised = prepare_spatial_dab_target(
        he, reference, rgb_to_dab(reference, cfg), replace(cfg, spatial_dab_metric="log_relative"), marker)
    legacy_motion = (legacy.dab - legacy.unregistered_dab).abs().mean()
    revised_motion = (revised.dab - revised.unregistered_dab).abs().mean()
    assert legacy_motion > 0.01
    assert revised_motion < legacy_motion * 0.1


def test_same_regional_mass_with_wrong_location_loses_reward_and_has_correct_gradients():
    cfg = candidate_config(dab_alignment_max_shift=0)
    marker = torch.zeros(1, dtype=torch.long)
    h = torch.full((1, 1, 32, 32), 0.2)
    dab = torch.zeros_like(h)
    dab[:, :, 2:4, 2:4] = 0.8
    misplaced = torch.zeros_like(dab)
    misplaced[:, :, 4:6, 4:6] = 0.8
    he = render(h, torch.zeros_like(h), cfg)
    reference = render(h, dab, cfg)
    correct, wrong = reference, render(h, misplaced, cfg)
    regional = SimpleNamespace(cfg=replace(cfg, policy_dab_spatial_weight=0.0))
    score = paired_expression_reward_components
    torch.testing.assert_close(score(regional, correct, reference, marker)["reward"],
                               score(regional, wrong, reference, marker)["reward"], rtol=0, atol=1e-7)

    model = SimpleNamespace(cfg=cfg)
    with pytest.raises(ValueError, match="paired H&E"):
        reward_reference(reference, cfg, marker)
    prepared = reward_reference(reference, cfg, marker, he=he)
    assert score(model, correct, reference, marker, prepared=prepared)["reward"].item() == pytest.approx(1.0)
    wrong_score = score(model, wrong, reference, marker, prepared=prepared)
    assert wrong_score["reward"].item() < 0.99
    assert wrong_score["dab_spatial_error"].item() > 0

    target = prepare_spatial_dab_target(he, reference, rgb_to_dab(reference, cfg), cfg, marker)
    predicted = (misplaced + 0.02).requires_grad_()
    loss = spatial_dab_error(rgb_to_dab(render(h, predicted, cfg), cfg), target).mean()
    loss.backward()
    assert predicted.grad[0, 0, 2, 2] < 0    # Add stain where it is missing.
    assert predicted.grad[0, 0, 4, 4] > 0    # Remove stain where it was added.
    assert torch.isfinite(predicted.grad).all()


def test_spatial_loo_credit_localizes_a_within_region_membrane_error():
    cfg = replace(candidate_config(dab_alignment_max_shift=0),
                  policy_dab_spatial_weight=0.25, policy_reward_mode="regional_mass")
    marker = torch.zeros(1, dtype=torch.long)
    h = torch.full((1, 1, 32, 32), 0.2)
    target_dab = torch.zeros_like(h)
    target_dab[:, :, 2:4, 2:4] = 0.8
    misplaced_dab = torch.zeros_like(h)
    misplaced_dab[:, :, 4:6, 4:6] = 0.8
    he = render(h, torch.zeros_like(h), cfg)
    reference = render(h, target_dab, cfg)
    paired = prepare_paired_dab_targets(reference, he, marker, cfg, need_spatial=True)
    prepared = reward_reference(reference, cfg, marker, he=he, paired_targets=paired)
    model = SimpleNamespace(cfg=cfg)
    full = paired_expression_reward_components(
        model, reference, reference, marker, prepared=prepared,
        estimated_dab=rgb_to_dab(reference, cfg), return_credit_maps=True,
    )
    wrong_rgb = render(h, misplaced_dab, cfg)
    wrong = paired_expression_reward_components(
        model, wrong_rgb, reference, marker, prepared=prepared,
        estimated_dab=rgb_to_dab(wrong_rgb, cfg), return_credit_maps=True,
    )

    advantage = _counterfactual_spatial_advantage(full, wrong, cfg, (4, 4))
    torch.testing.assert_close(advantage.mean(dim=(-2, -1)).flatten(),
                               full["reward"] - wrong["reward"], atol=1e-6, rtol=1e-5)
    assert full["reward"].item() > wrong["reward"].item()
    assert advantage[0, 0, 0, 0] > advantage[0, 0, 1:, :].max()


def test_flow_uses_local_error_on_the_existing_rendered_path(monkeypatch):
    from morphoflow_ihc import trajectory

    cfg = candidate_config(nce_weight=0.0, dab_alignment_max_shift=0)
    model = StainFlow(cfg)
    marker = torch.zeros(1, dtype=torch.long)
    h = torch.full((1, 1, 32, 32), 0.2)
    dab = torch.zeros_like(h)
    dab[:, :, 4:8, 4:8] = 0.8
    he = render(h, torch.zeros_like(h), cfg)
    reference = render(h, dab, cfg)
    concentration = torch.full_like(h, 0.05, requires_grad=True)
    generated = render(h, concentration, cfg)
    calls = []

    def sample_rgb(*_):
        calls.append(True)
        return generated

    monkeypatch.setattr(trajectory, "sample_rgb", sample_rgb)
    torch.manual_seed(11)
    with_spatial, _, returned, diagnostics = model.losses(
        reference, he, marker, return_diagnostics=True
    )
    assert returned is generated and len(calls) == 1
    assert 0 <= diagnostics["dab_alignment_confidence_mean"] <= 1
    assert 0 <= diagnostics["dab_alignment_confident_fraction"] <= 1
    assert 0 <= diagnostics["dab_alignment_similarity_mean"] <= 1
    assert diagnostics["dab_alignment_margin_mean"] >= 0
    assert 0 <= diagnostics["dab_alignment_boundary_mass_mean"] <= 1
    assert diagnostics["flow_local_dab_loss"] > 0
    model.cfg = replace(cfg, flow_dab_spatial_weight=0.0)
    torch.manual_seed(11)
    base, _, _ = model.losses(reference, he, marker)
    target = prepare_spatial_dab_target(he, reference, rgb_to_dab(reference, cfg), cfg, marker)
    expected = cfg.flow_dab_spatial_weight * spatial_dab_error(rgb_to_dab(generated, cfg), target).mean()
    torch.testing.assert_close(with_spatial - base, expected)
    with_spatial.backward()
    assert concentration.grad[0, 0, 4, 4] < 0


def test_paired_alignment_target_is_shared_by_reward_and_flow(monkeypatch):
    import morphoflow_ihc.model as model_module
    from morphoflow_ihc import trajectory

    cfg = candidate_config(flow_dab_spatial_weight=0.125, policy_dab_spatial_weight=0.25,
                           nce_weight=0.0, adversarial_weight=0.0, dab_alignment_max_shift=0)
    model = StainFlow(cfg)
    marker = torch.zeros(1, dtype=torch.long)
    he = render(torch.full((1, 1, 32, 32), 0.2), torch.zeros(1, 1, 32, 32), cfg)
    reference = render(torch.full((1, 1, 32, 32), 0.2),
                       torch.full((1, 1, 32, 32), 0.4), cfg)
    targets = prepare_paired_dab_targets(reference, he, marker, cfg, need_spatial=True)
    prepared = reward_reference(reference, cfg, marker, he=he, paired_targets=targets)
    assert prepared[-1] is targets.spatial_target

    generated = reference.clone()
    monkeypatch.setattr(trajectory, "sample_rgb", lambda *args: generated)
    monkeypatch.setattr(
        model_module, "prepare_spatial_dab_target",
        lambda *args: (_ for _ in ()).throw(AssertionError("alignment recomputed")),
    )
    flow_loss, _, _, diagnostics = model.losses(
        reference, he, marker, return_diagnostics=True, paired_targets=targets
    )
    assert torch.isfinite(flow_loss)
    assert diagnostics["flow_local_dab_loss"] >= 0


def test_inward_gradient_recovers_missing_dab_without_changing_forward_score():
    cfg = candidate_config(dab_alignment_max_shift=0)
    h = torch.full((1, 1, 32, 32), 0.6)
    dab = torch.zeros_like(h)
    dab[:, :, 4:8, 4:8] = 0.8
    he = render(h, torch.zeros_like(h), cfg)
    reference = render(h, dab, cfg)
    target = prepare_spatial_dab_target(he, reference, rgb_to_dab(reference, cfg),
                                        cfg, torch.zeros(1, dtype=torch.long))
    concentration = torch.full_like(h, -0.05, requires_grad=True)
    generated = render(h, concentration, cfg)
    regular = rgb_to_dab(generated, cfg)
    inward = rgb_to_dab(generated, cfg, inward_gradient=True)
    assert not regular.any()
    torch.testing.assert_close(inward, regular, atol=0, rtol=0)
    (grad_before,) = torch.autograd.grad(spatial_dab_error(regular, target).mean(),
                                         concentration, retain_graph=True)
    (grad_after,) = torch.autograd.grad(spatial_dab_error(inward, target).mean(), concentration)
    assert not grad_before.any()
    assert grad_after[0, 0, 4, 4] < 0
    # The reflected blur spreads a useful, decaying correction a few pixels
    # beyond the positive boundary instead of making the membrane edge brittle.
    assert abs(grad_after[0, 0, 8, 8].item()) < abs(grad_after[0, 0, 4, 4].item())
