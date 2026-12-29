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


def _anchor_budget(c, fallback, budget_scale=1.0, budget_floor=0.0):
    scaled = c * budget_scale
    if budget_floor > 0:
        scaled = torch.maximum(scaled, torch.full_like(c, budget_floor))
    return torch.where(c > 0, scaled, fallback)


@torch.no_grad()
def anchored_update(cfm, dab, aux, *, budget_scale=1.0, budget_floor=0.0,
                    adv=None, free_adv_max_ratio=2.0):
    """Return a shared gradient and diagnostics before global clipping or AdamW.

    Each projection adds a nonnegative multiple of the anchor. Once DAB is
    compatible with CFM, the second auxiliary projection cannot undo the first.
    When ``adv`` is supplied (cfm_anchor_free_adv), it is NOT orthogonalized
    against DAB so PatchGAN realism gradients can sharpen textures without
    being suppressed behind regional-mean DAB averaging, while still capped at
    ``free_adv_max_ratio * ||cfm||`` for stability.
    """
    c, d = cfm.norm(), dab.norm()
    safe = _remove_conflict(dab, cfm)
    cap_safe = _anchor_budget(c, safe.norm(), budget_scale, budget_floor)
    safe = safe * _cap(safe.norm(), cap_safe)
    # Protect the CFM and the retained part of the DAB gradient. Cap auxiliary
    # gradients to the same budget before summing so large auxiliary terms
    # cannot starve the higher-priority DAB endpoint gradient.
    other = _remove_conflict(_remove_conflict(aux, cfm), safe)
    budget = _anchor_budget(c, safe.norm(), budget_scale, budget_floor)
    other = other * _cap(other.norm(), budget)
    residual = safe + other
    scale = _cap(residual.norm(), budget)
    correction = scale * residual
    stats = {"cfm_grad_norm": c, "spatial_grad_norm": d,
             "spatial_retained_grad_norm": scale * safe.norm(),
             "non_cfm_grad_norm": correction.norm(),
             "cfm_correction_dot": torch.dot(cfm, correction)}
    total = cfm + correction
    if adv is not None:
        adv_norm = adv.norm()
        # Protect CFM (never cancel the primary flow-matching direction!) while
        # still freeing adversarial realism gradients from orthogonalization
        # behind blurry regional spatial-DAB averages.
        adv_safe = _remove_conflict(adv, cfm)
        adv_cap = torch.where(c > 0, c * free_adv_max_ratio, adv_safe.norm())
        adv_scaled = adv_safe * _cap(adv_safe.norm(), adv_cap)
        stats["adv_grad_norm"] = adv_norm
        stats["adv_retained_grad_norm"] = adv_scaled.norm()
        total = total + adv_scaled
    return total, stats


@torch.no_grad()
def anchored_depth_update(cfm, local, global_dab, aux, *, budget_scale=1.0, budget_floor=0.0):
    """Protect CFM and local structure before admitting global amount and auxiliary gradients.

    Guarantees concern raw shared gradients before AdamW, up to roundoff.
    """
    c = cfm.norm()
    local_safe = _remove_conflict(local, cfm)
    cap_local = _anchor_budget(c, local_safe.norm(), budget_scale, budget_floor)
    local_safe = local_safe * _cap(local_safe.norm(), cap_local)
    global_safe = _remove_conflict(_remove_conflict(global_dab, cfm), local_safe)
    cap_global = _anchor_budget(c, local_safe.norm(), budget_scale, budget_floor)
    global_safe = global_safe * _cap(global_safe.norm(), cap_global)
    other = _remove_conflict(_remove_conflict(_remove_conflict(aux, cfm), local_safe), global_safe)
    budget = _anchor_budget(c, (local_safe + global_safe).norm(), budget_scale, budget_floor)
    other = other * _cap(other.norm(), budget)
    residual = local_safe + global_safe + other
    scale = _cap(residual.norm(), budget)
    correction = scale * residual
    correction_norm = correction.norm()
    global_norm = global_dab.norm()
    local_norm = local.norm()
    eps = torch.finfo(c.dtype).eps
    cosine_denom = c * correction_norm
    correction_cosine = torch.where(
        cosine_denom > 0,
        torch.dot(cfm, correction) / cosine_denom.clamp_min(eps),
        torch.zeros_like(c),
    )
    global_retained = scale * global_safe.norm()
    local_retained = scale * local_safe.norm()
    return cfm + correction, {
        "cfm_grad_norm": c, "spatial_grad_norm": local.norm(),
        "global_dab_grad_norm": global_norm,
        "spatial_retained_grad_norm": local_retained,
        "spatial_retention_fraction": local_retained / local_norm.clamp_min(eps),
        "global_dab_retained_grad_norm": global_retained,
        "global_dab_retention_fraction": global_retained / global_norm.clamp_min(eps),
        "non_cfm_grad_norm": correction.norm(), "cfm_correction_dot": torch.dot(cfm, correction),
        "cfm_correction_cosine": correction_cosine,
        "local_global_dot": torch.dot(local_safe, global_safe),
    }


@torch.no_grad()
def apply_anchor(shared, bridge, endpoint, *, amp_scale, global_gradients=None,
                 budget_scale=1.0, budget_floor=0.0, adv_gradients=None,
                 free_adv_max_ratio=2.0):
    """Use the existing two solver backwards and a disjoint bridge backward."""
    def flat(parts):
        return torch.cat([g.detach().flatten() for g in parts]).double() / amp_scale

    if global_gradients is None:
        update, stats = anchored_update(
            flat(bridge), flat(endpoint), flat(p.grad for p in shared),
            budget_scale=budget_scale, budget_floor=budget_floor,
            adv=None if adv_gradients is None else flat(adv_gradients),
            free_adv_max_ratio=free_adv_max_ratio,
        )
    else:
        update, stats = anchored_depth_update(
            flat(bridge), flat(endpoint), flat(global_gradients),
            flat(p.grad for p in shared),
            budget_scale=budget_scale, budget_floor=budget_floor,
        )
    # Leave invalid components visible to the engine's normal nonfinite checks.
    update = (update * amp_scale).to(shared[0].dtype)
    pos = 0
    for parameter in shared:
        end = pos + parameter.numel()
        parameter.grad.copy_(update[pos:end].view_as(parameter))
        pos = end
    return stats
