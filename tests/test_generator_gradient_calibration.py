import pytest
import torch

from scripts.calibrate_generator_gradients import gradient_norm, scales


def test_gradient_norm_and_unused_parameters():
    p = torch.tensor([3., 4.], requires_grad=True)
    unused = torch.tensor([1.], requires_grad=True)
    assert gradient_norm(p.square().sum() / 2, (p, unused)) == 5.


def test_scales_are_measured_and_reject_degenerate_values():
    weights, medians = scales([
        dict(bridge=2., spatial=4., nce=1., adversarial=2.),
        dict(bridge=4., spatial=8., nce=3., adversarial=4.),
    ])
    assert medians["bridge"] == 3.
    assert weights == dict(spatial=.5, nce=1.5, adversarial=1.)
    with pytest.raises(ValueError):
        scales([dict(bridge=1., spatial=0., nce=1., adversarial=1.)])
    with pytest.raises(ValueError):
        scales([dict(bridge=float("nan"), spatial=1., nce=1., adversarial=1.)])
