from copy import deepcopy
from dataclasses import replace
from pathlib import Path

import pytest
import torch

from morphoflow_ihc import engine, model
from morphoflow_ihc.config import read_config
from morphoflow_ihc.fixed import fixed_like
from morphoflow_ihc.quality import lowpass_downsample
from scripts.benchmark_joint_speed import changed_fields, compare


@pytest.mark.parametrize("retained,spatial", [(1, True), (3, True), (4, True), (3, False)])
def test_retained_flow_matches_both_gradient_passes(monkeypatch, retained, spatial):
    # Force the native recomputation path on a small crop, keeping all four
    # solver steps. Capture the gradients *before* the alignment can mask errors.
    monkeypatch.setattr(model, "_CHECKPOINT_PIXELS", 1)
    cfg = read_config(Path(__file__).parents[1] / "configs/mist_her2_spatial_dab.json")
    cfg = replace(cfg, crop=64, region=8, reward_region=16, context=16, overlap=8,
                  channel_mult=(1, 1), flow_dab_spatial_weight=0.125 if spatial else 0.0)
    torch.manual_seed(123)
    source = model.StainFlow(cfg)
    for p in source.net.parameters():
        if not p.detach().any():
            torch.nn.init.normal_(p, std=0.02)
    policy = model.VelocityPolicy(cfg)
    he, image = torch.rand(2, 1, 3, 64, 64) * 2 - 1
    marker = torch.tensor([0])
    align = engine.align_auxiliary_gradients
    captures = []

    def capture(params, flow):
        captures.append(([g.clone() for g in flow], [p.grad.clone() for p in params]))
        return align(params, flow)

    monkeypatch.setattr(engine, "align_auxiliary_gradients", capture)

    def run(n):
        network = deepcopy(source)
        calls = []
        network.net.register_forward_pre_hook(lambda *_: calls.append(1))
        opt, critic = engine.flow_optimizers(network)
        torch.manual_seed(1234)
        stats = engine.flow_update(network, opt, critic, image, he, marker, policy=policy,
                                   amp="fp32", retain_flow_activations=n)
        assert network._retain_remaining == 0
        return len(calls), (stats, network.state_dict(), opt.state_dict(), critic.state_dict(),
                            torch.random.get_rng_state())

    base_count, base = run(0)
    fast_count, fast = run(retained)
    passes = 2 if spatial else 1
    assert base_count == 5 + 2 + 4 * passes
    assert fast_count == 5 + (4 - retained) * passes
    assert len(captures) == 2
    torch.testing.assert_close(captures[0], captures[1], rtol=0, atol=0)
    torch.testing.assert_close(base, fast, rtol=0, atol=0)


def test_filter_cache_can_be_populated_during_inference_before_backward():
    x = torch.randn(1, 7, 12, 12, dtype=torch.float64)
    with torch.inference_mode():
        lowpass_downsample(x)
        c = fixed_like(x, (0.125, 0.25))
    assert not c.is_inference()
    assert c is fixed_like(x, (0.125, 0.25))
    assert fixed_like(x.float(), (0.125, 0.25)).dtype == torch.float32
    lowpass_downsample(x.requires_grad_()).sum().backward()
    assert torch.isfinite(x.grad).all()


def test_benchmark_checks_optimizer_state_and_rejects_nonfinite():
    a = {"optimizer": {"state": {0: {"exp_avg": torch.tensor([1.0])}}}}
    b = deepcopy(a)
    assert compare(a, b)["different_tensors"] == 0
    b["optimizer"]["state"][0]["exp_avg"].add_(0.125)
    assert compare(a, b) == {"tensors": 1, "different_tensors": 1, "max_abs_difference": 0.125}
    b["optimizer"]["state"][0]["exp_avg"].fill_(float("nan"))
    with pytest.raises(ValueError, match="Nonfinite"):
        compare(a, b)


def test_benchmark_changed_fields_counts_nested_numeric_drift():
    a = {"loss": 1.0, "nested": {"kl": 0.25, "step": 2}}
    b = {"loss": 1.001, "nested": {"kl": 0.25, "step": 2}}
    assert changed_fields(a, a) == 0
    assert changed_fields(a, b) == 1
