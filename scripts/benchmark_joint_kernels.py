"""Compare legacy and optimized kernels. No dataset or checkpoint is required."""
import argparse
import statistics
import time

import torch
import torch.nn.functional as F

from morphoflow_ihc.engine import align_auxiliary_gradients
from morphoflow_ihc.fixed import fixed_like
from morphoflow_ihc.spatial_dab import _sobel, _structure_distance


def legacy_structure(error):
    dx, dy = _sobel(error)
    xx = fixed_like(error, ((0, 0, 0), (1, -2, 1), (0, 0, 0)))[None, None] / 4
    xy = fixed_like(error, ((1, 0, -1), (0, 0, 0), (-1, 0, 1)))[None, None] / 4
    padded = F.pad(error, (1, 1, 1, 1), mode="reflect")
    dxx = F.conv2d(padded, xx)
    dyy = F.conv2d(padded, xx.transpose(-1, -2))
    dxy = F.conv2d(padded, xy)
    energy = error.square() + dx.square() + dy.square() + dxx.square() + dyy.square() + 2 * dxy.square()
    return energy / (torch.sqrt(1 + energy) + 1)


@torch.no_grad()
def legacy_projection(parameters, flow_gradients, nce_gradients=None):
    updates = tuple(p.grad for p in parameters)
    flow = torch.cat([g.detach().reshape(-1) for g in flow_gradients]).double()
    total = torch.cat([g.detach().reshape(-1) for g in updates]).double()
    if not (torch.isfinite(flow).all() & torch.isfinite(total).all()):
        return False
    norm = torch.linalg.vector_norm(flow)
    tiny = torch.finfo(flow.dtype).tiny
    if not torch.isfinite(norm):
        return False
    if norm <= tiny:
        for update, gradient in zip(updates, flow_gradients):
            update.copy_(gradient)
        return False
    direction = flow / norm
    auxiliary = total - flow

    def project(g):
        return g - torch.dot(g, direction).clamp(max=0) * direction

    if nce_gradients is None:
        aligned = project(auxiliary)
    else:
        nce = torch.cat([g.detach().reshape(-1) for g in nce_gradients]).double()
        if not torch.isfinite(nce).all():
            return False
        aligned = project(nce) + project(auxiliary - nce)
    aux_norm = torch.linalg.vector_norm(aligned)
    if not torch.isfinite(aux_norm):
        return False
    result = flow + (norm / aux_norm.clamp_min(tiny)).clamp(max=1) * aligned
    if not torch.isfinite(result).all():
        return False
    result = result.to(updates[0].dtype)
    offset = 0
    for update in updates:
        end = offset + update.numel()
        update.copy_(result[offset:end].view_as(update))
        offset = end
    return True


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--threads", type=int, default=1)
    parser.add_argument("--size", type=int, default=256)
    parser.add_argument("--parameters", type=int, default=1_000_000)
    parser.add_argument("--iterations", type=int, default=20)
    args = parser.parse_args()
    torch.set_num_threads(args.threads)
    torch.manual_seed(101)
    device = torch.device(args.device)

    def sync():
        if device.type == "cuda":
            torch.cuda.synchronize(device)

    def measure(fn):
        for _ in range(3):
            fn()
        sync()
        samples = []
        for _ in range(args.iterations):
            sync()
            start = time.perf_counter()
            fn()
            sync()
            samples.append((time.perf_counter() - start) * 1000)
        return statistics.median(samples)

    x = torch.randn(1, 1, args.size, args.size, device=device, requires_grad=True)

    def structure(fn):
        return torch.autograd.grad(fn(x).mean(), x)[0]

    torch.testing.assert_close(legacy_structure(x), _structure_distance(x), rtol=2e-5, atol=2e-6)
    torch.testing.assert_close(structure(legacy_structure), structure(_structure_distance), rtol=3e-5, atol=2e-6)
    print(f"structure forward+backward median ms: legacy={measure(lambda: structure(legacy_structure)):.3f}, "
          f"optimized={measure(lambda: structure(_structure_distance)):.3f}")
    p = torch.nn.Parameter(torch.zeros(args.parameters, device=device))
    flow, total, nce = (torch.randn_like(p) for _ in range(3))
    for separate in (False, True):
        def project(fn):
            p.grad = total.clone()
            assert fn([p], [flow], [nce] if separate else None)
            return p.grad

        torch.testing.assert_close(project(legacy_projection), project(align_auxiliary_gradients),
                                   rtol=3e-6, atol=1e-7)
        print(f"projection separate={separate} median ms: legacy={measure(lambda: project(legacy_projection)):.3f}, "
              f"optimized={measure(lambda: project(align_auxiliary_gradients)):.3f}")


if __name__ == "__main__":
    main()
