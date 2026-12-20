from copy import deepcopy
from dataclasses import replace
from pathlib import Path

import pytest
import torch
import torch.nn.functional as F

from morphoflow_ihc import engine
from morphoflow_ihc.config import read_config
from morphoflow_ihc.model import StainFlow
from morphoflow_ihc.patchnce import PatchNCELoss
from morphoflow_ihc.quality import clamp_optical_density
from morphoflow_ihc.spatial_dab import (
    _contour_area_weights, _contour_levels, prepare_spatial_dab_target,
    spatial_dab_error, spatial_dab_error_map,
)
from morphoflow_ihc.trajectory import PairedDABTargets, _depth_scores, reward_reference


@pytest.fixture
def cfg():
    path = Path(__file__).parents[1] / "configs/mist_her2_local_depth_ppo_pilot.json"
    return replace(read_config(path), crop=64, region=8, reward_region=32,
                   context=16, overlap=8, channel_mult=(1, 1), dab_alignment_max_shift=4)


def test_unit_weights_and_opt_in_guard(cfg):
    assert cfg.flow_dab_spatial_weight == cfg.nce_weight == cfg.adversarial_weight == 1
    assert cfg.flow_dab_mass_weight == 0
    assert cfg.auxiliary_gradient_mode == "independent"
    assert cfg.spatial_dab_metric == "od_contour_area"
    with pytest.raises(ValueError, match="require gradient alignment"):
        replace(cfg, align_auxiliary_gradients=False)


@pytest.mark.parametrize("shape", [(32, 32), (64, 96)])
def test_area_weighting_matches_pixel_mean_including_edges(shape):
    level = torch.randn(2, 1, *shape).abs()
    for mean, area in zip(_contour_levels(level), _contour_area_weights(level), strict=True):
        torch.testing.assert_close((mean * area).sum((-2, -1)), level.mean((-2, -1)))
        if mean.shape[-1] > 1:
            assert area[0, 0, 0, 0] * 4 == area[0, 0, 1, 1]


@pytest.mark.parametrize("metric", ["od_contour", "od_contour_area"])
def test_dense_and_scalar_agree_on_irregular_shape(cfg, metric):
    cfg = replace(cfg, spatial_dab_metric=metric, dab_alignment_max_shift=0)
    rgb = torch.zeros(2, 3, 96, 112)
    dab = torch.rand_like(rgb[:, :1])
    target = prepare_spatial_dab_target(rgb, rgb, dab, cfg, torch.zeros(2, dtype=torch.long))
    assert (target.mass_weights is None) == (metric == "od_contour")
    assert not spatial_dab_error(dab, target).any()
    estimate = torch.rand_like(dab, requires_grad=True)
    dense = spatial_dab_error_map(estimate, target).flatten(1).sum(1)
    scalar = spatial_dab_error(estimate, target)
    torch.testing.assert_close(scalar, dense)
    ga, = torch.autograd.grad(scalar.sum(), estimate)
    gb, = torch.autograd.grad(dense.sum(), estimate)
    torch.testing.assert_close(ga, gb, atol=1e-6, rtol=1e-4)


def test_support_and_depth_share_aligned_reference(cfg):
    rgb = torch.zeros(1, 3, 64, 64)
    marker = torch.tensor([0])
    aligned = torch.zeros_like(rgb[:, :1])
    aligned[..., 16:32, 16:32] = .8
    raw = aligned.roll(12, dims=-1)
    spatial = prepare_spatial_dab_target(rgb, rgb, aligned, cfg, marker)
    prepared = reward_reference(rgb, cfg, marker, paired_targets=PairedDABTargets(raw, spatial))
    same = _depth_scores(rgb, rgb, aligned, prepared, cfg)
    shifted = _depth_scores(rgb, rgb, raw, prepared, cfg)
    assert same["support_score"].item() == 1 and same["depth_distance"].item() == 0
    assert shifted["support_score"] < 1 and shifted["depth_distance"] > 0


def test_inward_clamp_breaks_subtraction_and_independent_alignment_fixes_it():
    x = torch.nn.Parameter(torch.tensor([-1., .5]))
    y = clamp_optical_density(x, 1., inward_gradient=True)
    flow, aux = 2 * y[0] + 2 * y[1], -y[0]
    def grad(loss):
        return torch.autograd.grad(loss, x, retain_graph=True)[0]
    primary = grad(flow)
    independent = grad(aux)
    assert not torch.equal(grad(flow + aux) - primary, independent)
    x.grad = independent.clone()
    assert engine.align_auxiliary_gradients([x], [primary], auxiliary_only=True)
    torch.testing.assert_close(x.grad, torch.tensor([-1., 2.]))


def test_forward_and_aligned_updates_match_across_retention(cfg, monkeypatch):
    torch.manual_seed(2026)
    model = StainFlow(cfg)
    ref, he = torch.rand(2, 1, 3, 64, 64) * 2 - 1
    captures = []
    original = engine.align_auxiliary_gradients
    def capture(parameters, primary, *, auxiliary_only):
        assert auxiliary_only
        captures.append((torch.cat([g.flatten() for g in primary]),
                         torch.cat([p.grad.flatten() for p in parameters])))
        return original(parameters, primary, auxiliary_only=True)
    monkeypatch.setattr(engine, "align_auxiliary_gradients", capture)
    def run(retain):
        torch.manual_seed(333)
        current = deepcopy(model)
        opt, critic = engine.flow_optimizers(current)
        stats = engine.flow_update(current, opt, critic, ref, he, torch.tensor([0]),
                                   amp="fp32", retain_flow_activations=retain)
        assert stats["flow_loss"] == pytest.approx(stats["flow_bridge_loss"] + stats["flow_local_dab_loss"])
        assert stats["generator_loss"] == pytest.approx(
            stats["flow_loss"] + stats["nce_loss"] + stats["adversarial_loss"])
        assert not (stats["generator_update_skipped"] or stats["critic_update_skipped"]
                    or stats["gradient_alignment_fallback"])
        return current.state_dict()
    normal, retained = run(0), run(2)
    assert len(captures) == 2 and all(g.norm() > 0 for g in captures[0])
    torch.testing.assert_close(captures[0], captures[1])
    torch.testing.assert_close(normal, retained)


@pytest.mark.parametrize("temp", [.07, 10.])
def test_patchnce_has_one_logit_per_real_key(temp):
    torch.manual_seed(16)
    q, k = F.normalize(torch.randn(2, 2, 5, 8), dim=-1)
    q.requires_grad_()
    expected = F.cross_entropy((q @ k.mT / temp).flatten(0, 1), torch.arange(5).repeat(2))
    actual = PatchNCELoss(temp)(q, k)
    torch.testing.assert_close(actual, expected)
    torch.testing.assert_close(torch.autograd.grad(actual, q)[0], torch.autograd.grad(expected, q)[0])
