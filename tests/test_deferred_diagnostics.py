from dataclasses import replace
from pathlib import Path

import torch

from morphoflow_ihc.config import read_config
from morphoflow_ihc.model import StainFlow


def test_deferred_diagnostics_preserve_losses_and_gradients():
    cfg = read_config(Path(__file__).resolve().parents[1] / "configs/mist_her2_contour_pilot.json")
    cfg = replace(cfg, crop=64, region=8, reward_region=32, context=16, overlap=8,
                  channel_mult=(1, 1), dab_alignment_max_shift=4, nce_patches=8)
    torch.manual_seed(17)
    model = StainFlow(cfg)
    image, he = (torch.rand(1, 3, 64, 64) * 2 - 1 for _ in range(2))
    marker = torch.zeros(1, dtype=torch.long)
    results = []
    for deferred in (False, True):
        torch.manual_seed(31)
        flow, nce, fake, diagnostics = model.losses(
            image, he, marker, return_diagnostics=True, defer_diagnostics=deferred)
        grad, = torch.autograd.grad(flow + nce + fake.mean(), next(model.net.parameters()))
        results.append((flow.detach(), nce.detach(), grad, diagnostics))
    for a, b in zip(results[0][:3], results[1][:3]):
        torch.testing.assert_close(a, b)
    for key, value in results[0][3].items():
        actual = results[1][3][key]
        assert float(actual) == value
        if isinstance(actual, torch.Tensor):
            assert not actual.requires_grad


def test_bridge_weight_diagnostics_can_be_deferred_without_changing_values():
    cfg = read_config(Path(__file__).resolve().parents[1] / "configs/mist_her2_contour_pilot.json")
    cfg = replace(cfg, crop=64, region=8, reward_region=32, context=16, overlap=8,
                  channel_mult=(1, 1), dab_alignment_max_shift=4)
    torch.manual_seed(23)
    model = StainFlow(cfg)
    image, he = (torch.rand(1, 3, 64, 64) * 2 - 1 for _ in range(2))
    marker = torch.zeros(1, dtype=torch.long)
    torch.manual_seed(41)
    _, _, eager = model.bridge_loss(image, he, marker)
    torch.manual_seed(41)
    _, _, deferred = model.bridge_loss(image, he, marker, defer_diagnostics=True)
    assert set(eager) == set(deferred)
    for key in eager:
        assert isinstance(eager[key], float)
        assert isinstance(deferred[key], torch.Tensor)
        assert not deferred[key].requires_grad
        torch.testing.assert_close(deferred[key].cpu(), torch.tensor(eager[key]))
