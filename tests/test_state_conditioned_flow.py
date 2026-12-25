from dataclasses import replace
from pathlib import Path

import pytest
import torch

from morphoflow_ihc.config import read_config
from morphoflow_ihc.model import (
    StainFlow, phase_regional_od_stain_detail_mse, phase_regional_od_state_detail_mse,
)
from morphoflow_ihc.quality import stain_basis


def test_state_metric_preserves_conditional_mean_velocity():
    configs = Path(__file__).resolve().parents[1] / "configs"
    basis = stain_basis(read_config(configs / "mist_her2_spatial_dab_state_detail.json"))
    rng = torch.Generator().manual_seed(35)
    state = torch.rand(1, 3, 16, 16, generator=rng)
    a = torch.randn(1, 3, 16, 16, generator=rng)
    b = torch.randn(1, 3, 16, 16, generator=rng)
    mean = (0.3 * a + 0.7 * b).requires_grad_()
    scale, time = torch.tensor([0.35]), torch.tensor([0.6])
    objective = lambda velocity: phase_regional_od_state_detail_mse(
        mean, velocity, state, time, basis, 8, 2, scale)
    gradient, = torch.autograd.grad(0.3 * objective(a) + 0.7 * objective(b), mean)
    torch.testing.assert_close(gradient, torch.zeros_like(gradient), atol=2e-7, rtol=0)

    # Endpoint-dependent weights can move the optimum at the same state.
    endpoint_a, endpoint_b = torch.zeros_like(state), torch.zeros_like(state)
    endpoint_a[:, 1, :8, :8] = 1
    endpoint_b[:, 1, 8:, 8:] = 1
    old = lambda velocity, endpoint: phase_regional_od_stain_detail_mse(
        mean, velocity, endpoint, basis, 8, 2, scale)
    old_gradient, = torch.autograd.grad(0.3 * old(a, endpoint_a) + 0.7 * old(b, endpoint_b), mean)
    assert old_gradient.abs().max() > 1e-5


def test_state_weights_start_uniform_and_reach_state_balance():
    from morphoflow_ihc.model import balanced_dab_weights

    state = torch.rand(2, 3, 16, 16)
    prediction, target = torch.randn_like(state), torch.randn_like(state)
    basis, scales = torch.eye(3), torch.tensor([0.35, 0.35])
    _, early = phase_regional_od_state_detail_mse(
        prediction, target, state, torch.zeros(2), basis, 8, 2, scales, return_weights=True)
    _, late = phase_regional_od_state_detail_mse(
        prediction, target, state, torch.ones(2), basis, 8, 2, scales, return_weights=True)
    torch.testing.assert_close(early, torch.ones_like(early))
    torch.testing.assert_close(late, balanced_dab_weights(state, scales))
    with pytest.raises(ValueError, match="Flow time"):
        phase_regional_od_state_detail_mse(prediction, target, state, torch.tensor([1.1, 0.]),
                                           basis, 8, 2, scales)


def test_state_conditioned_profile_runs_bridge_and_preserves_legacy():
    configs = Path(__file__).resolve().parents[1] / "configs"
    previous = read_config(configs / "mist_her2_spatial_dab_stain_detail.json")
    candidate = read_config(configs / "mist_her2_spatial_dab_state_detail.json")
    assert candidate == replace(previous, flow_objective="phase_regional_od_state_detail")
    cfg = replace(candidate, crop=32, region=8, context=16, overlap=8, reward_region=16,
                  flow_region=8, channel_mult=(1, 1), dab_alignment_max_shift=4)
    model = StainFlow(cfg)
    he = torch.rand(1, 3, 32, 32) * 2 - 1
    loss, _, _ = model.bridge_loss(torch.rand_like(he) * 2 - 1, he, torch.zeros(1, dtype=torch.long))
    loss.backward()
    assert torch.isfinite(loss)
    assert any(p.grad is not None and torch.isfinite(p.grad).all() for p in model.net.parameters())


def test_regional_od_state_detail_is_unbiased_and_shift_tolerant():
    from morphoflow_ihc.model import regional_od_state_detail_mse
    from morphoflow_ihc.quality import decode_stain_state

    configs = Path(__file__).resolve().parents[1] / "configs"
    basis = stain_basis(read_config(configs / "mist_her2_spatial_dab_state_detail.json"))
    rng = torch.Generator().manual_seed(41)
    state = torch.rand(1, 3, 32, 32, generator=rng)
    a = torch.randn(1, 3, 32, 32, generator=rng)
    b = torch.randn(1, 3, 32, 32, generator=rng)
    mean = (0.3 * a + 0.7 * b).requires_grad_()
    scale, time = torch.tensor([0.35]), torch.tensor([0.6])
    obj = lambda velocity: regional_od_state_detail_mse(
        mean, velocity, state, time, basis, 16, scale,
    )
    grad, = torch.autograd.grad(0.3 * obj(a) + 0.7 * obj(b), mean)
    torch.testing.assert_close(grad, torch.zeros_like(grad), atol=2e-7, rtol=0)

    # Genuine shift tolerance: unlike phase-unshuffled 1:1 MSE (where 1px==32px),
    # a 1-px shift of a stained structure incurs strictly less error than a 32-px shift,
    # and a realistic 8x8 stained region shifted by 1 px is strongly tolerated.
    pred = torch.zeros(1, 3, 64, 64)
    pred[0, 1, 16:24, 16:24] = 10.0
    shift_1 = torch.zeros_like(pred)
    shift_1[0, 1, 16:24, 17:25] = 10.0
    shift_32 = torch.zeros_like(pred)
    shift_32[0, 1, 48:56, 48:56] = 10.0
    t0 = torch.zeros(1)
    loss_1 = regional_od_state_detail_mse(pred, shift_1, torch.zeros_like(pred), t0, basis, 16, scale)
    loss_32 = regional_od_state_detail_mse(pred, shift_32, torch.zeros_like(pred), t0, basis, 16, scale)
    assert loss_1.item() < 0.25 * loss_32.item()

    # Inward gradient survives exact density=0 boundary in decode_stain_state.
    zero_state = torch.zeros(1, 3, 4, 4, requires_grad=True)
    rgb = decode_stain_state(zero_state, basis, inward_gradient=True)
    # Pulling RGB downward (increasing density from 0 into gamut) must propagate gradient.
    (rgb.sum()).backward()
    assert zero_state.grad.abs().sum() > 0


def test_bridge_sigma_adds_stochastic_noise_to_bridge_states():
    configs = Path(__file__).resolve().parents[1] / "configs"
    cfg = replace(read_config(configs / "mist_her2_spatial_dab_state_detail.json"),
                  crop=32, region=8, context=16, overlap=8, reward_region=16,
                  flow_region=8, channel_mult=(1, 1), dab_alignment_max_shift=4,
                  flow_objective="regional_od_state_detail", flow_bridge_sigma=0.15)
    model = StainFlow(cfg)
    assert model.matcher.sigma == pytest.approx(0.15)
    he = torch.zeros(1, 3, 32, 32)
    target = torch.zeros(1, 3, 32, 32)
    torch.manual_seed(1)
    _, z1, _ = model.matcher.sample_location_and_conditional_flow(he, target)
    assert z1.std().item() > 0.1

