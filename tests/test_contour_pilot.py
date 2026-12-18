from dataclasses import replace
from pathlib import Path

import pytest
import torch
import torch.nn.functional as F

from morphoflow_ihc.config import read_config
from morphoflow_ihc.model import StainFlow, VelocityPolicy
from morphoflow_ihc.quality import decode_stain_state, stain_basis
from morphoflow_ihc.spatial_dab import (
    _contour_features, _depth_transform, prepare_spatial_dab_target,
    spatial_dab_error, spatial_dab_error_map,
)
from morphoflow_ihc.trajectory import (
    _counterfactual_spatial_advantage, action_kl, paired_expression_reward,
    paired_expression_reward_with_credit, policy_update, reward_reference,
    sample_full_path_counterfactual,
)


def profile():
    return read_config(Path(__file__).resolve().parents[1] / "configs/mist_her2_contour_pilot.json")


def target_for(dab, cfg):
    blank = torch.ones_like(dab).expand(-1, 3, -1, -1)
    return prepare_spatial_dab_target(blank, blank, dab, cfg, torch.zeros(len(dab), dtype=torch.long))


@pytest.mark.parametrize("radius", [12, 20, 32])
@pytest.mark.parametrize("width", [2, 4, 6])
def test_equal_mass_membrane_ordering(radius, width):
    y, x = torch.meshgrid(torch.arange(128.) - 64, torch.arange(128.) - 64, indexing="ij")
    d = torch.hypot(x, y)
    ring = ((d - radius).abs() < width / 2).float()[None, None]
    target = target_for(ring, profile())
    assert target.confidence.max() < 1e-5
    def score(p):
        return spatial_dab_error(p * ring.sum() / p.sum(), target).item()
    shift = score(ring.roll(2, -1))
    gap = score(ring * ((x < 0) | (y.abs() > radius * 0.6)))
    diffuse = score(F.avg_pool2d(ring, 13, 1, 6))
    assert score(ring) == 0 < shift < gap < diffuse
    assert score((d < radius).float()[None, None]) > shift
    assert score(ring * torch.randint(0, 2, ring.shape, generator=torch.Generator().manual_seed(1234))) > shift
    assert score((y.remainder(8) < 2).float()[None, None]) > shift


def test_orientation_and_depth_response():
    stripes = (torch.arange(32) % 2).float()[None, None, None, :].expand(1, 1, 32, 32)
    features = _contour_features(stripes)
    assert features[:, 0].mean() > 0.8 and features[:, 1].max() == 0
    torch.testing.assert_close(features[:, 0], _contour_features(stripes.mT)[:, 1].mT)
    x = torch.tensor([0., 0.1, 1., 5., 100.], requires_grad=True)
    _depth_transform(x).sum().backward()
    assert (x.grad >= 0.5).all() and x.grad.isfinite().all()


def test_depth_and_structure_are_shared_by_flow_and_ppo():
    torch.manual_seed(5)
    cfg = replace(profile(), reward_region=32)
    dab = torch.rand(2, 1, 96, 96)
    target = target_for(dab, cfg)
    ref = torch.ones(2, 3, 96, 96)
    marker = torch.zeros(2, dtype=torch.long)
    model = StainFlow(cfg)
    prepared = reward_reference(ref, cfg, marker, he=ref, target_dab=dab)
    scores = []
    for factor in (1., 0.4, 1.6):
        p = (factor * dab).requires_grad_()
        scalar = spatial_dab_error(p, target)
        dense = spatial_dab_error_map(p, target).flatten(1).sum(1)
        torch.testing.assert_close(scalar, dense)
        gs, = torch.autograd.grad(scalar.sum(), p)
        gd, = torch.autograd.grad(dense.sum(), p)
        torch.testing.assert_close(gs, gd, atol=1e-6, rtol=1e-4)
        assert gs.isfinite().all()
        if factor != 1:
            assert (((gs * dab).flatten(1).sum(1) * (factor - 1)) > 0).all()
        with torch.no_grad():
            result = paired_expression_reward_with_credit(
                model, ref, ref, marker, prepared=prepared, estimated_dab=p)
            plain = paired_expression_reward(model, ref, ref, marker, prepared=prepared, estimated_dab=p)
            torch.testing.assert_close(result["reward"], plain)
            scores.append(result)
    for bad in scores[1:]:
        advantage = _counterfactual_spatial_advantage(scores[0], bad, cfg, (3, 3))
        delta = scores[0]["reward"] - bad["reward"]
        assert (delta > 0).all()
        torch.testing.assert_close(advantage.flatten(1).mean(1), delta)


def test_reciprocal_alignment_and_disagreement(monkeypatch):
    import morphoflow_ihc.spatial_dab as module
    cfg = profile()
    torch.manual_seed(11)
    h = torch.rand(1, 1, 128, 128) * 0.7 + 0.1
    dab = torch.zeros_like(h)
    he = decode_stain_state(torch.cat((h, dab, dab), 1), stain_basis(cfg))
    dab[..., 40:80, 40:80] = 0.7
    marker = torch.zeros(1, dtype=torch.long)
    target = prepare_spatial_dab_target(he, he.roll((12, -6), (-2, -1)),
                                        dab.roll((12, -6), (-2, -1)), cfg, marker)
    torch.testing.assert_close(target.shift_xy, torch.tensor([[-6., 12.]]), atol=2, rtol=0)
    assert spatial_dab_error(dab, target) < spatial_dab_error(dab.roll((12, -6), (-2, -1)), target)
    def inconsistent(source, target, origins, tile, margin):
        scores = source.new_zeros((1, len(origins), 17 * 17))
        scores[..., 8 * 17 + 14] = 0.99
        return scores
    monkeypatch.setattr(module, "_tile_correlations", inconsistent)
    target = prepare_spatial_dab_target(he, he, dab, cfg, marker)
    assert target.confidence.max() < 0.01
    torch.testing.assert_close(target.dab, target.unregistered_dab)


def test_sampled_ppo_backtracks_on_all_states():
    torch.manual_seed(72)
    cfg = replace(profile(), crop=64, region=8, reward_region=32, context=16, overlap=8,
                  channel_mult=(1, 1), dab_alignment_max_shift=4)
    policy = VelocityPolicy(cfg)
    model = StainFlow(cfg).eval().requires_grad_(False)
    he, ref, noise = (torch.rand(2, 3, 64, 64) * 2 - 1 for _ in range(3))
    exp = sample_full_path_counterfactual(model, policy, he, torch.zeros(2, dtype=torch.long), noise, ref)
    sample = exp[-1]
    assert sample.kl_observations.shape[0] == 8 and exp[0].shape[:2] == (1, 2)
    opt = torch.optim.AdamW(policy.parameters(), lr=0.1, weight_decay=0)
    stats = policy_update(policy, opt, exp, cfg)
    assert stats["policy_proposed_kl"] > cfg.policy_target_kl
    assert stats["accepted"] > 0 and stats["kl_observation_count"] == 8
    current = action_kl(policy, sample.kl_observations, sample.kl_means, cfg)
    assert float(current) == pytest.approx(stats["kl"])
    assert 0 < current <= cfg.policy_target_kl
    with pytest.raises(ValueError, match="full rollout"):
        policy_update(policy, opt, exp[:-1] + (replace(sample, kl_means=None),), cfg)
    with pytest.raises(ValueError, match="KL target"):
        replace(cfg, policy_target_kl=None)


def test_flow_diagnostics_separate_cfm_and_endpoint():
    cfg = replace(profile(), crop=64, region=8, reward_region=32, context=16, overlap=8,
                  channel_mult=(1, 1), dab_alignment_max_shift=4)
    model = StainFlow(cfg)
    he, ref = (torch.rand(1, 3, 64, 64) * 2 - 1 for _ in range(2))
    loss, _, _, diag = model.losses(ref, he, torch.zeros(1, dtype=torch.long), return_diagnostics=True)
    assert float(loss.detach()) == pytest.approx(
        diag["flow_bridge_loss"] + cfg.flow_dab_spatial_weight * diag["flow_local_dab_loss"])
