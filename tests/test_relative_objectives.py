from dataclasses import replace
from pathlib import Path

import pytest
import torch

from morphoflow_ihc.config import Config, read_config
from morphoflow_ihc.engine import (
    flow_optimizers, flow_update, relativistic_critic_loss, relativistic_generator_loss,
)
from morphoflow_ihc.model import StainFlow
from morphoflow_ihc.patchnce import PatchNCELoss


def test_source_similarity_weights_ambiguous_negatives_with_finite_gradients():
    key = torch.tensor([[[1., 0.], [1., 0.], [0., 1.]]])
    query = key.clone().requires_grad_()
    uniform = PatchNCELoss(0.2)(query, key)
    weighted = PatchNCELoss(0.2, "source_similarity")(query, key)
    assert 0 < weighted < uniform
    weighted.backward()
    assert torch.isfinite(query.grad).all()
    assert query.grad.abs().sum() > 0


def test_relative_losses_are_invariant_to_common_logit_shift():
    real = torch.tensor([1.2, 0.5], requires_grad=True)
    fake = torch.tensor([-0.5, 0.1], requires_grad=True)
    for loss in (lambda r, f: relativistic_critic_loss(r, f, 0.1),
                 relativistic_generator_loss):
        torch.testing.assert_close(loss(real, fake), loss(real + 4, fake + 4))
    critic = relativistic_critic_loss(real, fake, 0.1)
    real_grad, fake_grad = torch.autograd.grad(critic, (real, fake))
    torch.testing.assert_close(real_grad.sum() + fake_grad.sum(), torch.tensor(0.), atol=1e-6, rtol=0)
    generator = relativistic_generator_loss(real, fake)
    real_grad, fake_grad = torch.autograd.grad(generator, (real, fake), allow_unused=True)
    assert real_grad is None and (fake_grad < 0).all()


def test_relative_profile_is_opt_in_and_validated():
    configs = Path(__file__).resolve().parents[1] / "configs"
    base = read_config(configs / "mist_her2_spatial_dab_structure.json")
    candidate = read_config(configs / "mist_her2_spatial_dab_relative_objectives.json")
    assert candidate == replace(base, nce_negative_weighting="source_similarity",
                                adversarial_objective="relativistic_average")
    assert base.nce_negative_weighting == "uniform"
    assert base.adversarial_objective == "non_saturating"
    with pytest.raises(ValueError, match="nce_negative_weighting"):
        Config(nce_negative_weighting="invalid")
    with pytest.raises(ValueError, match="adversarial_objective"):
        Config(adversarial_objective="invalid")


def test_relative_objectives_complete_joint_generator_and_critic_update():
    configs = Path(__file__).resolve().parents[1] / "configs"
    cfg = replace(read_config(configs / "mist_her2_spatial_dab_relative_objectives.json"),
                  crop=32, region=8, context=16, overlap=8, reward_region=16,
                  flow_region=8, channel_mult=(1, 1), dab_alignment_max_shift=4)
    model = StainFlow(cfg)
    optimizer, critic_optimizer = flow_optimizers(model)
    critic_before = next(model.critic.parameters()).detach().clone()
    generator_before = model.net.out[-1].weight.detach().clone()
    he = torch.rand(1, 3, 32, 32) * 2 - 1
    stats = flow_update(model, optimizer, critic_optimizer, torch.rand_like(he) * 2 - 1,
                        he, torch.zeros(1, dtype=torch.long), amp="fp32")
    assert all(torch.isfinite(torch.as_tensor(value)) for value in stats.values())
    assert not torch.equal(critic_before, next(model.critic.parameters()))
    assert not torch.equal(generator_before, model.net.out[-1].weight)
