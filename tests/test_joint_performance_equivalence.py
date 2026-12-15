"""Numerical checks for the optimized projection and spatial derivative paths."""
import pytest
import torch
import torch.nn.functional as F

from morphoflow_ihc.engine import align_auxiliary_gradients
from morphoflow_ihc.fixed import fixed_like
from morphoflow_ihc.spatial_dab import _sobel, _structure_distance


def reference_structure(error):
    dx, dy = _sobel(error)
    xx = fixed_like(error, ((0, 0, 0), (1, -2, 1), (0, 0, 0)))[None, None] / 4
    xy = fixed_like(error, ((1, 0, -1), (0, 0, 0), (-1, 0, 1)))[None, None] / 4
    padded = F.pad(error, (1, 1, 1, 1), mode="reflect")
    dxx = F.conv2d(padded, xx)
    dyy = F.conv2d(padded, xx.transpose(-1, -2))
    dxy = F.conv2d(padded, xy)
    energy = (error.square() + dx.square() + dy.square() + dxx.square()
              + dyy.square() + 2 * dxy.square())
    return energy / (torch.sqrt(1 + energy) + 1)


@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
@pytest.mark.parametrize("transpose", [False, True])
def test_fused_derivatives_match_values_and_gradients(dtype, transpose):
    generator = torch.Generator().manual_seed(101)
    x = torch.randn((2, 1, 23, 31), generator=generator, dtype=dtype)
    if transpose:
        x = x.transpose(-1, -2)
    x.requires_grad_()
    actual, expected = _structure_distance(x), reference_structure(x)
    torch.testing.assert_close(actual, expected, rtol=2e-6, atol=2e-7)
    actual_grad, = torch.autograd.grad(actual.sum(), x)
    expected_grad, = torch.autograd.grad(expected.sum(), x)
    torch.testing.assert_close(actual_grad, expected_grad, rtol=3e-6, atol=5e-7)


def reference_projection(flow, total, nce=None):
    flow, total = flow.double(), total.double()
    norm = flow.norm()
    direction = flow / norm
    auxiliary = total - flow
    def project(g):
        return g - torch.dot(g, direction).clamp(max=0) * direction
    aligned = project(auxiliary) if nce is None else project(nce.double()) + project(auxiliary - nce.double())
    return (flow + (norm / aligned.norm().clamp_min(torch.finfo(torch.float64).tiny)).clamp(max=1) * aligned).float()


@pytest.mark.parametrize("separate", [False, True])
@pytest.mark.parametrize("magnitude", [1e-25, 1.0, 1e20])
def test_projection_matches_original(separate, magnitude):
    generator = torch.Generator().manual_seed(102)
    flow = torch.randn(1001, generator=generator) * magnitude
    total = torch.randn(1001, generator=generator) * magnitude
    nce = torch.randn(1001, generator=generator) * magnitude if separate else None
    parameters = [torch.nn.Parameter(torch.zeros(400)), torch.nn.Parameter(torch.zeros(601))]
    for p, g in zip(parameters, total.split([400, 601])):
        p.grad = g.clone()
    assert align_auxiliary_gradients(parameters, flow.split([400, 601]),
                                     nce.split([400, 601]) if separate else None)
    actual = torch.cat([p.grad for p in parameters])
    torch.testing.assert_close(actual, reference_projection(flow, total, nce), rtol=3e-6, atol=0)


def test_projection_zero_and_nonfinite_behavior():
    p = torch.nn.Parameter(torch.zeros(2))
    p.grad = torch.ones(2)
    assert not align_auxiliary_gradients([p], [torch.zeros(2)])
    torch.testing.assert_close(p.grad, torch.zeros(2))
    p.grad = torch.ones(2)
    assert not align_auxiliary_gradients([p], [torch.tensor([float("nan"), 1.])])
    torch.testing.assert_close(p.grad, torch.ones(2))

    p.grad = torch.tensor([float("inf"), 1.])
    assert not align_auxiliary_gradients([p], [torch.zeros(2)])
    assert torch.isinf(p.grad[0]) and p.grad[1] == 1
