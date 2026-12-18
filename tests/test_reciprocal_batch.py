import pytest
import torch

from morphoflow_ihc.spatial_dab import _tile_correlations


@pytest.mark.parametrize("batch", [1, 2])
def test_batched_reciprocal_correlations_match_separate_calls(batch):
    torch.manual_seed(42)
    source = torch.rand(batch, 1, 40, 40)
    target = torch.rand_like(source)
    origins = torch.tensor([[0, 0], [4, 6], [16, 16]])
    forward = _tile_correlations(source, target, origins, 24, 4)
    reverse = _tile_correlations(target, source, origins, 24, 4)
    both = _tile_correlations(torch.cat((source, target)), torch.cat((target, source)),
                              origins, 24, 4)
    actual_forward, actual_reverse = both.split(batch)
    torch.testing.assert_close(actual_forward, forward, atol=2e-6, rtol=2e-5)
    torch.testing.assert_close(actual_reverse, reverse, atol=2e-6, rtol=2e-5)


def test_batched_alignment_preserves_target_loss_and_gradient():
    from dataclasses import replace
    from pathlib import Path
    from morphoflow_ihc.config import read_config
    from morphoflow_ihc.spatial_dab import prepare_spatial_dab_target, spatial_dab_error
    cfg = read_config(Path(__file__).resolve().parents[1] / "configs/mist_her2_contour_pilot.json")
    torch.manual_seed(3)
    he, ref = torch.rand(2, 3, 96, 96), torch.rand(2, 3, 96, 96)
    dab = torch.rand(2, 1, 96, 96)
    marker = torch.zeros(2, dtype=torch.long)
    targets = [prepare_spatial_dab_target(he, ref, dab, c, marker)
               for c in (cfg, replace(cfg, dab_alignment_batch_directions=True))]
    torch.testing.assert_close(targets[0].dab, targets[1].dab, atol=2e-5, rtol=2e-4)
    torch.testing.assert_close(targets[0].confidence, targets[1].confidence, atol=2e-5, rtol=2e-4)
    p = (dab * 0.7).requires_grad_()
    losses = [spatial_dab_error(p, t).sum() for t in targets]
    grads = [torch.autograd.grad(loss, p)[0] for loss in losses]
    torch.testing.assert_close(losses[0], losses[1], atol=2e-6, rtol=2e-4)
    torch.testing.assert_close(grads[0], grads[1], atol=2e-7, rtol=2e-3)
