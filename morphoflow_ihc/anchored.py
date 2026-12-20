"""CFM-anchored updates for a separately differentiated DAB endpoint."""
import torch


def _remove_conflict(vector, anchor):
    norm = anchor.norm()
    unit = anchor / norm.clamp_min(torch.finfo(anchor.dtype).tiny)
    return vector - torch.dot(vector, unit).clamp_max(0) * unit


def _cap(norm, budget):
    # An exactly zero anchor supplies no scale. Let the next objective lead.
    return torch.where(budget > 0, budget / norm.clamp_min(torch.finfo(norm.dtype).tiny),
                       torch.ones_like(norm)).clamp_max(1)


@torch.no_grad()
def anchored_update(cfm, dab, aux):
    """Return a shared gradient and diagnostics before global clipping or AdamW.

    Each projection adds a nonnegative multiple of the anchor. Once DAB is
    compatible with CFM, the second auxiliary projection cannot undo the first.
    """
    c, d = cfm.norm(), dab.norm()
    safe = _remove_conflict(dab, cfm)
    safe = safe * _cap(safe.norm(), c)
    # Protect the CFM and the retained part of the DAB gradient. Do not let
    # a large auxiliary term erase the endpoint when the CFM gradient is zero.
    other = _remove_conflict(_remove_conflict(aux, cfm), safe)
    residual = safe + other
    budget = torch.where(c > 0, c, safe.norm())
    scale = _cap(residual.norm(), budget)
    correction = scale * residual
    stats = {"cfm_grad_norm": c, "spatial_grad_norm": d,
             "spatial_retained_grad_norm": scale * safe.norm(),
             "non_cfm_grad_norm": correction.norm(),
             "cfm_correction_dot": torch.dot(cfm, correction)}
    return cfm + correction, stats


@torch.no_grad()
def apply_anchor(shared, bridge, endpoint, *, amp_scale):
    """Use the existing two solver backwards and a disjoint bridge backward."""
    def flat(parts):
        return torch.cat([g.detach().flatten() for g in parts]).double() / amp_scale

    update, stats = anchored_update(flat(bridge), flat(endpoint), flat(p.grad for p in shared))
    # Leave invalid components visible to the engine's normal nonfinite checks.
    update = (update * amp_scale).to(shared[0].dtype)
    pos = 0
    for parameter in shared:
        end = pos + parameter.numel()
        parameter.grad.copy_(update[pos:end].view_as(parameter))
        pos = end
    return stats
