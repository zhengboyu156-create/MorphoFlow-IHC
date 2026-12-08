from dataclasses import asdict, replace
import math
from pathlib import Path

import pytest
from scipy.optimize import nnls
import torch
import torch.nn.functional as F

from morphoflow_ihc.config import Config, read_config
from morphoflow_ihc.engine import (
    align_auxiliary_gradients,
    clip_grad_norm_safely,
    critic_logistic_loss,
    flow_optimizers,
    flow_update,
)
from morphoflow_ihc.model import StainFlow, VelocityPolicy
from morphoflow_ihc.model import endpoint_dab_mass_mse, phase_regional_od_detail_mse
from morphoflow_ihc.quality import BoundedInferenceAttention, QKVAttentionLegacy, project_stain_palette
from morphoflow_ihc.trajectory import (
    paired_expression_reward,
    rgb_to_dab,
    sample_counterfactual_step,
    sample_full_path_counterfactual,
    sample_policy_step_mask,
    sample_rgb,
)


def pilot_config():
    configs = Path(__file__).resolve().parents[1] / "configs"
    return read_config(configs / "mist_her2_morphology_anchored_flow.json")


def small_model(**overrides):
    return StainFlow(replace(pilot_config(), crop=32, region=8, context=16, overlap=8,
                             reward_region=16, channel_mult=(1, 1), **overrides))


def test_candidate_changes_source_and_critic_only():
    cfg = pilot_config()
    configs = Path(__file__).resolve().parents[1] / "configs"
    prior = read_config(configs / "mist_her2_dab_mass_counterfactual.json")
    assert asdict(cfg) == asdict(prior) | {"stain_source_noise": 0.05, "critic_label_smoothing": 0.1}
    assert read_config(configs / "mist_her2_stain_palette_flow.json").flow_dab_mass_weight == 0.0
    with pytest.raises(ValueError, match="requires stain-space"):
        Config(stain_source_noise=0.05)
    with pytest.raises(ValueError, match="critic_label_smoothing"):
        Config(critic_label_smoothing=0.5)
    with pytest.raises(ValueError, match="requires stain-space"):
        Config(flow_dab_mass_weight=0.5)


def test_rendered_endpoint_dab_mass_term_pushes_low_expression_toward_reference():
    target = torch.zeros(1, 3, 32, 32)
    target[:, 1] = 0.8
    generated = target.clone()
    generated[:, 1] = 0.2
    generated.requires_grad_()
    loss = endpoint_dab_mass_mse(generated, target, torch.tensor([0.35]))
    gradient, = torch.autograd.grad(loss, generated)
    assert loss > 0
    assert gradient[:, 1].mean() < 0
    torch.testing.assert_close(gradient[:, 0], torch.zeros_like(gradient[:, 0]))


def test_rendered_endpoint_dab_mass_term_is_zero_at_reference_abundance():
    endpoint = torch.zeros(2, 3, 32, 32)
    endpoint[:, 1] = torch.tensor([0.2, 1.1]).view(2, 1, 1)
    loss = endpoint_dab_mass_mse(
        endpoint.clone().requires_grad_(), endpoint, torch.tensor([0.35, 0.35]))
    torch.testing.assert_close(loss, torch.zeros_like(loss), atol=1e-8, rtol=0)


def test_dab_endpoint_term_is_inside_the_existing_cfm_loss(monkeypatch):
    import morphoflow_ihc.trajectory as trajectory

    model = small_model(flow_dab_mass_weight=0.5, nce_weight=0.0, adversarial_weight=0.0)
    reference_state = torch.zeros(1, 3, 32, 32)
    reference_state[:, 0] = 0.2
    reference_state[:, 1] = 0.8
    image = model.render_state(reference_state)
    he = torch.zeros_like(image)
    marker = torch.tensor([model.cfg.marker_id("HER2")])

    matched = {}

    def matcher(source, target):
        time = source.new_tensor([0.5])
        velocity = target - source
        matched["target_velocity"] = velocity
        return time, torch.lerp(source, target, 0.5), velocity

    monkeypatch.setattr(model.matcher, "sample_location_and_conditional_flow", matcher)
    monkeypatch.setattr(model, "velocity", lambda time, state, condition, labels: torch.zeros_like(state))
    fake = model.render_state(reference_state * 0.5)
    monkeypatch.setattr(trajectory, "sample_rgb", lambda *args, **kwargs: fake)

    flow_loss, nce_loss, generated = model.losses(image, he, marker)
    target = model.flow_target(image)
    rendered = model.flow_target(generated)
    expected_cfm = phase_regional_od_detail_mse(
        torch.zeros_like(target), matched["target_velocity"], model.stain_basis, model.cfg.flow_region, 2)
    expected_endpoint = endpoint_dab_mass_mse(rendered, target, torch.tensor([0.35]))

    assert flow_loss.item() > expected_cfm.item()
    torch.testing.assert_close(flow_loss, expected_cfm + 0.5 * expected_endpoint)
    assert nce_loss.item() == 0.0
    assert generated is fake


def test_source_density_gamut_multiplicative_bound_and_legacy_gaussian():
    model = small_model()
    he = torch.linspace(-1, 1, 3 * 32 * 32).reshape(1, 3, 32, 32)
    he[:, :, :2] = 1
    he[:, :, -2:] = -1
    noise = torch.randn_like(he) * 10
    base = model.initial_state(he, torch.zeros_like(noise))
    state = model.initial_state(he, noise)
    base_density = torch.einsum("ij,bjhw->bihw", model.stain_basis, base)
    density = torch.einsum("ij,bjhw->bihw", model.stain_basis, state)
    strength = model.cfg.stain_source_noise
    torch.testing.assert_close(density, base_density * (strength * noise.tanh()).exp())
    assert density.min() >= 0
    assert density.max() <= math.log(256) - 0.009
    assert model.state_gamut_clip_fraction(state) == 0
    assert torch.equal(model.render_state(state)[:, :, :2], he[:, :, :2])
    assert (density[:, :, 2:-2] > 0).all()
    legacy = small_model(stain_source_noise=None)
    assert legacy.initial_state(he, noise) is noise


@pytest.mark.parametrize("mode", ["single_step", "counterfactual_time", "full_path_counterfactual"])
def test_cfm_and_deployed_rollouts_share_the_source_mapping(mode, monkeypatch):
    reward = "regional_mass" if mode == "full_path_counterfactual" else "support_amount"
    model = small_model(nce_weight=0, policy_trajectory_mode=mode, policy_reward_mode=reward,
                        policy_total_correction_budget=mode != "single_step",
                        policy_control_space="dab_only" if mode == "full_path_counterfactual" else "all")
    policy = VelocityPolicy(model.cfg)
    he = torch.rand(1, 3, 32, 32) * 2 - 1
    image = torch.rand_like(he) * 2 - 1
    marker = torch.zeros(1, dtype=torch.long)
    noise = torch.randn_like(he)
    expected = model.initial_state(he, noise)
    starts = []

    def velocity(time, state, condition, labels):
        if time == 0:
            starts.append(state)
        return torch.zeros_like(state)

    def match(source, target):
        torch.testing.assert_close(source, expected)
        return source.new_tensor([0.5]), (source + target) / 2, target - source

    monkeypatch.setattr(model, "velocity", velocity)
    monkeypatch.setattr(model.matcher, "sample_location_and_conditional_flow", match)
    with monkeypatch.context() as fixed_noise:
        fixed_noise.setattr(torch, "randn_like", lambda t: noise.clone())
        model.losses(image, he, marker, policy=policy)
    sample_rgb(model, he, marker, noise)
    sample_rgb(model, he, marker, noise, policy)
    sample_policy_step_mask(model, policy, he, marker, noise, [True] * model.cfg.ode_steps)
    if mode == "counterfactual_time":
        sample_counterfactual_step(model, policy, he, marker, noise, image)
    elif mode == "full_path_counterfactual":
        sample_full_path_counterfactual(model, policy, he, marker, noise, image)
    assert len(starts) == (4 if mode == "single_step" else 5)
    for state in starts:
        torch.testing.assert_close(state, expected)


def test_smoothed_adversary_has_finite_optimum_and_penalizes_saturation():
    epsilon = 0.1
    optimum = math.log((1 - epsilon) / epsilon)
    real = torch.tensor(optimum, dtype=torch.float64, requires_grad=True)
    fake = torch.tensor(-optimum, dtype=torch.float64, requires_grad=True)
    loss = critic_logistic_loss(real, fake, epsilon)
    expected = -(1 - epsilon) * math.log(1 - epsilon) - epsilon * math.log(epsilon)
    assert loss.item() == pytest.approx(expected)
    for gradient in torch.autograd.grad(loss, (real, fake)):
        assert gradient.abs().item() < 1e-12
    saturated = critic_logistic_loss(10 * real, 10 * fake, epsilon)
    assert saturated > loss
    assert torch.equal(critic_logistic_loss(real, fake, 0), 0.5 * (F.softplus(-real) + F.softplus(fake)))


@pytest.mark.parametrize("auxiliary", [(-8.0, 6.0), (4.0, 3.0), (0.0, 0.25)])
def test_auxiliary_gradient_alignment_is_global_and_keeps_cfm_descent(auxiliary):
    flow = torch.tensor([2.0, 0.0], dtype=torch.float64)
    aux = torch.tensor(auxiliary, dtype=flow.dtype)
    params = [torch.nn.Parameter(torch.zeros(1, dtype=flow.dtype)) for _ in range(2)]
    for param, update in zip(params, (flow + aux).split(1)):
        param.grad = update
    align_auxiliary_gradients(params, flow.split(1))
    update = torch.cat([param.grad for param in params])
    adjusted_aux = update - flow
    assert torch.dot(update, flow) >= flow.square().sum() - 1e-12
    assert adjusted_aux.norm() <= flow.norm() + 1e-12
    if aux.norm() <= flow.norm() and aux.dot(flow) >= 0:
        torch.testing.assert_close(adjusted_aux, aux)
    for param in params:
        param.grad.fill_(10)
    align_auxiliary_gradients(params, torch.zeros_like(flow).split(1))
    assert torch.count_nonzero(torch.cat([param.grad for param in params])) == 0


def test_auxiliary_gradient_alignment_is_stable_for_small_fp32_flow_norm():
    flow = torch.tensor([1e-20, 0.0], dtype=torch.float32)
    total = torch.tensor([-1e10, 1e10], dtype=torch.float32)
    params = [torch.nn.Parameter(torch.zeros(1, dtype=torch.float32)) for _ in range(2)]
    for param, update in zip(params, total.split(1)):
        param.grad = update.clone()

    assert align_auxiliary_gradients(params, flow.split(1))
    update = torch.cat([param.grad for param in params]).double()
    flow64 = flow.double()
    adjusted_auxiliary = update - flow64
    assert torch.isfinite(update).all()
    assert torch.dot(update, flow64) >= flow64.square().sum() - 1e-50
    assert adjusted_auxiliary.norm() <= flow64.norm() + 1e-35


def test_safe_gradient_clip_recovers_finite_fp32_norm_overflow():
    parameter = torch.nn.Parameter(torch.zeros(3, dtype=torch.float32))
    parameter.grad = torch.full_like(parameter, 3e38)

    result = clip_grad_norm_safely([parameter], 1.0)

    assert result["finite"]
    assert result["fp64_fallback"]
    assert torch.isfinite(parameter.grad).all()
    assert parameter.grad.double().norm() <= 1.00001


def test_safe_gradient_clip_rejects_nonfinite_values_without_mutating_them():
    parameter = torch.nn.Parameter(torch.zeros(2, dtype=torch.float32))
    parameter.grad = torch.tensor([float("nan"), 1.0], dtype=torch.float32)

    result = clip_grad_norm_safely([parameter], 1.0)

    assert not result["finite"]
    assert result["nonfinite_values"] == 1
    assert torch.isnan(parameter.grad[0])


def test_cfm_aligned_candidate_updates_both_networks():
    model = small_model(align_auxiliary_gradients=True)
    cfg_path = Path(__file__).resolve().parents[1] / "configs/mist_her2_cfm_aligned_flow.json"
    assert read_config(cfg_path) == replace(
        pilot_config(), align_auxiliary_gradients=True, flow_dab_mass_weight=0.0)
    policy = VelocityPolicy(model.cfg)
    optimizer, critic_optimizer = flow_optimizers(model)
    flow_before = model.net.out[-1].weight.detach().clone()
    critic_before = next(model.critic.parameters()).detach().clone()
    he = torch.rand(1, 3, 32, 32) * 2 - 1
    stats = flow_update(model, optimizer, critic_optimizer, torch.rand_like(he) * 2 - 1, he,
                        torch.zeros(1, dtype=torch.long), policy=policy, amp="fp32")
    assert all(math.isfinite(v) for v in stats.values())
    assert not torch.equal(model.net.out[-1].weight, flow_before)
    assert not torch.equal(next(model.critic.parameters()), critic_before)
    assert all(parameter.grad is None for parameter in policy.parameters())


def test_palette_projection_matches_nnls_and_limits_density_without_hue_shift():
    model = small_model(stain_palette_constraint=True)
    random = torch.Generator().manual_seed(5)
    state = 0.25 * torch.randn(1, 3, 8, 8, generator=random)
    basis = model.stain_basis
    projected = project_stain_palette(state, basis)
    density = torch.einsum("ij,bjhw->bihw", basis, state)
    expected = torch.tensor([nnls(basis[:, :2].numpy(), pixel.numpy())[0].tolist()
                             for pixel in density.permute(0, 2, 3, 1).reshape(-1, 3)])
    torch.testing.assert_close(projected[:, :2].permute(0, 2, 3, 1).reshape(-1, 2), expected,
                               atol=2e-6, rtol=1e-5)
    assert torch.count_nonzero(projected[:, 2]) == 0
    bright = torch.tensor([0.5, 0.25, -10.0]).view(1, 3, 1, 1)
    dark = project_stain_palette(100 * bright, basis)
    torch.testing.assert_close(dark[:, :1], 2 * dark[:, 1:2])
    assert model.state_gamut_clip_fraction(dark) == 0
    torch.testing.assert_close(project_stain_palette(dark, basis), dark)
    cfg_path = Path(__file__).resolve().parents[1] / "configs/mist_her2_stain_palette_flow.json"
    assert read_config(cfg_path) == replace(
        pilot_config(), align_auxiliary_gradients=True, stain_palette_constraint=True,
        flow_dab_mass_weight=0.0)


def test_palette_is_shared_by_cfm_reference_critic_source_and_output():
    model = small_model(stain_palette_constraint=True)
    state = torch.randn(1, 3, 32, 32, generator=torch.Generator().manual_seed(2))
    reference = state.sin()
    for encoded in (model.flow_target(reference), model.initial_state(reference, state)):
        assert (encoded[:, :2] >= 0).all()
        assert (encoded[:, 2:] == 0).all()
        assert model.state_gamut_clip_fraction(encoded) == 0
    torch.testing.assert_close(model.critic_reference(reference), model.render_state(model.flow_target(reference)))
    # With the configured H/DAB vectors, all valid mixtures absorb at
    # least as much green as red and cannot render a green-dominant pixel.
    generated = model.render_state(state * 20)
    assert (generated[:, 0] >= generated[:, 1]).all()


def test_palette_preserves_dab_actuation_and_reward_in_the_physical_range():
    model = small_model(stain_palette_constraint=True)
    state = torch.ones(1, 3, 32, 32)
    marker = torch.zeros(1, dtype=torch.long)

    def image(amount):
        weights = torch.tensor([0.5, amount, -3.0]).view(1, 3, 1, 1)
        return model.render_state(state * weights)

    reference = image(1.25)
    correct = paired_expression_reward(model, reference, reference, marker)
    for amount in (0.5, 2.0):
        trial = image(amount)
        measured = rgb_to_dab(trial, model.cfg)
        torch.testing.assert_close(measured, torch.full_like(measured, amount), atol=2e-6, rtol=0)
        assert (paired_expression_reward(model, trial, reference, marker) < correct).all()


def test_large_training_attention_matches_legacy_values_and_gradients():
    packed = torch.randn(1, 24, 4096, generator=torch.Generator().manual_seed(59), requires_grad=True)
    legacy = QKVAttentionLegacy(1)(packed)
    expected, = torch.autograd.grad(legacy.square().mean(), packed)
    fused = BoundedInferenceAttention(1)(packed)
    actual, = torch.autograd.grad(fused.square().mean(), packed)
    torch.testing.assert_close(fused, legacy, atol=1e-5, rtol=1e-4)
    torch.testing.assert_close(actual, expected, atol=1e-8, rtol=1e-4)
