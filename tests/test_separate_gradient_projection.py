from dataclasses import replace
from pathlib import Path

import pytest
import torch

from morphoflow_ihc.config import Config, read_config
from morphoflow_ihc.engine import align_auxiliary_gradients, flow_optimizers, flow_update
from morphoflow_ihc.model import StainFlow


def test_separate_projection_removes_conflict_hidden_by_auxiliary_sum():
    flow = torch.tensor([1., 0.])
    nce = torch.tensor([-1., 1.])
    adv = torch.tensor([1., 1.])
    parameter = torch.nn.Parameter(torch.zeros(2))
    parameter.grad = flow + nce + adv
    assert align_auxiliary_gradients([parameter], [flow], [nce])
    direction = parameter.grad - flow
    expected = torch.tensor([1., 2.]) / 5 ** 0.5
    torch.testing.assert_close(direction, expected)
    assert torch.dot(direction, flow) >= 0
    assert direction.norm() <= flow.norm() + 1e-6


def test_separate_projection_rejects_nonfinite_component():
    parameter = torch.nn.Parameter(torch.zeros(2))
    parameter.grad = torch.ones(2)
    assert not align_auxiliary_gradients([parameter], [torch.ones(2)],
                                        [torch.tensor([float('nan'), 0.])])
    torch.testing.assert_close(parameter.grad, torch.ones(2))


def test_separate_profile_is_opt_in():
    configs = Path(__file__).resolve().parents[1] / "configs"
    previous = read_config(configs / "mist_her2_spatial_dab_relative_objectives.json")
    candidate = read_config(configs / "mist_her2_spatial_dab_separate_gradients.json")
    assert candidate == replace(previous, auxiliary_gradient_mode="separate")
    assert previous.auxiliary_gradient_mode == "combined"
    with pytest.raises(ValueError, match="require gradient alignment"):
        Config(auxiliary_gradient_mode="separate")
    with pytest.raises(ValueError, match="auxiliary_gradient_mode"):
        Config(auxiliary_gradient_mode="invalid")


@pytest.mark.parametrize("retain", [0, 1])
def test_separate_projection_joint_update(retain):
    configs = Path(__file__).resolve().parents[1] / "configs"
    cfg = replace(read_config(configs / "mist_her2_spatial_dab_separate_gradients.json"),
                  crop=32, region=8, context=16, overlap=8, reward_region=16,
                  flow_region=8, channel_mult=(1, 1), dab_alignment_max_shift=4)
    model = StainFlow(cfg)
    optimizer, critic_optimizer = flow_optimizers(model)
    before = model.net.out[-1].weight.detach().clone()
    he = torch.rand(1, 3, 32, 32) * 2 - 1
    stats = flow_update(model, optimizer, critic_optimizer, torch.rand_like(he) * 2 - 1,
                        he, torch.zeros(1, dtype=torch.long), amp="fp32",
                        retain_flow_activations=retain)
    assert all(torch.isfinite(torch.as_tensor(value)) for value in stats.values())
    assert stats["gradient_alignment_fallback"] == 0
    assert not torch.equal(before, model.net.out[-1].weight)
