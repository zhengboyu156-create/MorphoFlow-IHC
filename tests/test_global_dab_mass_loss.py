from dataclasses import asdict, replace
from pathlib import Path

import pytest
import torch

from morphoflow_ihc.config import Config, read_config
from morphoflow_ihc.model import StainFlow, endpoint_tissue_dab_mass_loss
from morphoflow_ihc.trajectory import prepare_paired_dab_targets, rgb_to_dab


def test_tissue_global_mass_loss_is_symmetric_and_ignores_background():
    scale = torch.tensor([0.35])
    reference = torch.zeros(1, 1, 8, 8)
    predicted = torch.zeros_like(reference)
    tissue = torch.zeros_like(reference, dtype=torch.bool)
    tissue[:, :, :4] = True
    reference[tissue] = 0.7
    predicted[tissue] = 0.3
    # Arbitrary background values must not affect the normalized tissue means.
    reference[~tissue] = 2.0
    predicted[~tissue] = 0.0

    under = endpoint_tissue_dab_mass_loss(
        predicted, reference, tissue, tissue, scale,
    )
    reference_depth = torch.asinh(torch.tensor(0.7 / 0.35))
    under_depth = torch.asinh(torch.tensor(0.3 / 0.35))
    over_value = 2 * reference_depth - under_depth
    over_dab = 0.35 * torch.sinh(over_value)
    over = endpoint_tissue_dab_mass_loss(
        torch.where(tissue, over_dab, predicted), reference, tissue, tissue, scale,
    )
    torch.testing.assert_close(under, over, atol=1e-6, rtol=1e-6)

    predicted.requires_grad_()
    under = endpoint_tissue_dab_mass_loss(predicted, reference, tissue, tissue, scale)
    gradient, = torch.autograd.grad(under, predicted)
    assert gradient[tissue].mean() < 0
    torch.testing.assert_close(gradient[~tissue], torch.zeros_like(gradient[~tissue]))


def test_candidate_config_enables_global_amount_with_existing_spatial_loss():
    configs = Path(__file__).resolve().parents[1] / "configs"
    base = asdict(read_config(configs / "mist_her2_local_depth_balanced_pilot.json"))
    candidate = asdict(read_config(configs / "mist_her2_local_depth_global_mass_pilot.json"))
    assert candidate == base | {"flow_dab_global_weight": 1.0}
    assert candidate["flow_dab_spatial_weight"] == 1.0


def test_generator_adds_global_term_and_reuses_endpoint_dab(monkeypatch):
    import morphoflow_ihc.trajectory as trajectory

    configs = Path(__file__).resolve().parents[1] / "configs"
    cfg = replace(
        read_config(configs / "mist_her2_local_depth_global_mass_pilot.json"),
        crop=32, context=16, overlap=8, region=8, reward_region=16,
        channel_mult=(1, 1), flow_objective="pixel", spatial_dab_metric="linear",
        dab_alignment_max_shift=4, flow_dab_spatial_weight=0.5,
        policy_reward_mode="regional_mass", policy_counterfactual_sampling="all",
        align_auxiliary_gradients=False, auxiliary_gradient_mode="combined",
        nce_weight=0.0, adversarial_weight=0.0,
    )
    model = StainFlow(cfg)
    marker = torch.tensor([cfg.marker_id("HER2")])
    reference_state = torch.zeros(1, 3, 32, 32)
    reference_state[:, 0] = 0.2
    reference_state[:, 1] = 0.8
    image = model.render_state(reference_state)
    he = torch.full_like(image, 0.1)
    generated_state = reference_state.clone()
    generated_state[:, 1] = 0.35
    fake = model.render_state(generated_state)
    matched = {}

    def matcher(source, target):
        time = source.new_tensor([0.5])
        velocity = target - source
        matched["target_velocity"] = velocity
        return time, torch.lerp(source, target, 0.5), velocity

    monkeypatch.setattr(model.matcher, "sample_location_and_conditional_flow", matcher)
    monkeypatch.setattr(model, "velocity", lambda time, state, condition, labels: torch.zeros_like(state))
    monkeypatch.setattr(trajectory, "sample_rgb", lambda *args, **kwargs: fake)
    paired_targets = prepare_paired_dab_targets(
        image, he, marker, cfg, need_spatial=True, need_tissue_masks=True,
    )

    flow_loss, nce_loss, output, diagnostics = model.losses(
        image, he, marker, paired_targets=paired_targets, return_diagnostics=True,
    )
    predicted_dab = rgb_to_dab(fake, cfg, inward_gradient=cfg.stain_inward_gradient)
    expected_global = endpoint_tissue_dab_mass_loss(
        predicted_dab, paired_targets.reference_dab, paired_targets.he_tissue_mask,
        paired_targets.reference_tissue, torch.tensor([cfg.markers["HER2"]]),
    )
    expected_local = diagnostics["flow_local_dab_loss"]
    expected_bridge = matched["target_velocity"].square().mean()
    torch.testing.assert_close(
        flow_loss, expected_bridge + 0.5 * expected_local + expected_global,
        atol=1e-6, rtol=1e-5,
    )
    assert diagnostics["flow_global_dab_mass_loss"] == pytest.approx(expected_global.item())
    assert nce_loss.item() == 0.0
    assert output is fake


def test_distribution_loss_detects_same_mean_weak_strong_cancellation():
    mask = torch.ones(1, 1, 8, 8, dtype=torch.bool)
    reference = torch.zeros(1, 1, 8, 8)
    prediction = torch.full_like(reference, 0.5, requires_grad=True)
    reference[..., :4, :] = 0.0
    reference[..., 4:, :] = 1.0
    assert reference.mean() == prediction.mean()
    loss = endpoint_tissue_dab_mass_loss(
        prediction, reference, mask, mask, torch.tensor([0.35]),
    )
    assert loss > 0
    gradient, = torch.autograd.grad(loss, prediction)
    assert torch.isfinite(gradient).all() and gradient.abs().sum() > 0


def test_union_global_dab_mask_prevents_stroma_overstaining_bias(monkeypatch):
    """When IHC has pale unstained stroma (OD < tissue_od) inside H&E tissue,
    union masking keeps that stroma in the reference CDF so predicting the true
    IHC image has zero loss instead of penalizing it for being too pale.
    """
    import morphoflow_ihc.trajectory as trajectory

    cfg = Config(
        crop=32, context=16, overlap=8, region=8, reward_region=16,
        channel_mult=(1, 1), flow_objective="pixel", flow_space="stain",
        flow_dab_global_weight=1.0, flow_dab_spatial_weight=0.0,
        global_dab_mask_mode="union", nce_weight=0.0, adversarial_weight=0.0,
    )
    model = StainFlow(cfg)
    marker = torch.tensor([0])
    # H&E is tissue everywhere (pink eosin stroma has OD >= 0.1).
    he = torch.full((1, 3, 32, 32), -0.2)
    # IHC is 75% pure white unstained stroma (DAB=0, OD=0) and 25% DAB=0.8.
    ref_state = torch.zeros(1, 3, 32, 32)
    ref_state[:, 1, :8, :] = 0.8
    ihc = model.render_state(ref_state)

    monkeypatch.setattr(
        model.matcher, "sample_location_and_conditional_flow",
        lambda s, t: (s.new_tensor([0.5]), torch.lerp(s, t, 0.5), t - s),
    )
    monkeypatch.setattr(model, "velocity", lambda t, z, h, m: torch.zeros_like(z))
    monkeypatch.setattr(trajectory, "sample_rgb", lambda *args, **kwargs: ihc.clone())

    _, _, _, diag_union = model.losses(ihc, he, marker, return_diagnostics=True)
    assert diag_union["flow_global_dab_mass_loss"] == pytest.approx(0.0, abs=1e-6)

    # Under the old per_domain mode, predicting the exact ground-truth IHC
    # gets a large spurious loss because the 75% unstained stroma was dropped
    # only from the reference mask!
    model.cfg = replace(cfg, global_dab_mask_mode="per_domain")
    _, _, _, diag_old = model.losses(ihc, he, marker, return_diagnostics=True)
    assert diag_old["flow_global_dab_mass_loss"] > 0.2


def test_distribution_loss_is_per_image_and_ignores_cross_image_sign_cancellation():
    ref = torch.stack((torch.zeros(1, 8, 8), torch.ones(1, 8, 8)))
    pred = torch.stack((torch.ones(1, 8, 8), torch.zeros(1, 8, 8))).requires_grad_()
    mask = torch.ones_like(ref, dtype=torch.bool)
    loss = endpoint_tissue_dab_mass_loss(pred, ref, mask, mask, torch.tensor([0.35, 0.35]))
    assert loss > 0
    grad, = torch.autograd.grad(loss, pred)
    assert grad[0].mean() > 0 and grad[1].mean() < 0


def test_distribution_loss_gives_dense_gradients_and_detects_sparse_positivity():
    mask = torch.ones(1, 1, 64, 64, dtype=torch.bool)
    ref = torch.zeros(1, 1, 64, 64)
    # 1% sparse positive nuclear-like spots (would fall between coarse quantiles).
    ref[..., :8, :5] = 1.0
    pred = torch.full_like(ref, 0.2, requires_grad=True)
    loss = endpoint_tissue_dab_mass_loss(pred, ref, mask, mask, torch.tensor([0.35]))
    assert loss > 0
    grad, = torch.autograd.grad(loss, pred)
    assert (grad.abs() > 0).all()
    # Sparse positive spots must still pull an all-zero prediction upward.
    zero_pred = torch.zeros_like(ref, requires_grad=True)
    sparse_loss = endpoint_tissue_dab_mass_loss(zero_pred, ref, mask, mask, torch.tensor([0.35]))
    sparse_grad, = torch.autograd.grad(sparse_loss, zero_pred)
    assert sparse_loss > 0 and (sparse_grad < 0).sum() == 40

