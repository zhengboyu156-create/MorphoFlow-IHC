"""Paired RGB flow reward and one-step group PPO."""

from copy import deepcopy
import math

import torch
from torch.distributions import Independent, Normal
import torch.nn.functional as F
from torchdiffeq import odeint

from .morphology import morphology_channels, morphology_weights


def regional_average(values, window):
    """Return non-overlapping regional averages over four half-window offsets.

    Each grid uses stride == window. Averaging scores over shifted grid phases
    reduces sensitivity to one arbitrary boundary without overlapping windows
    inside any phase. This does not replace image registration.
    """
    values = values.float()
    height, width = values.shape[-2:]
    half = max(1, window // 2)
    phases = []
    for top, left in ((0, 0), (0, half), (half, 0), (half, half)):
        bottom = (-(height + top)) % window
        right = (-(width + left)) % window
        padded = F.pad(values, (left, right, top, bottom))
        phases.append(F.avg_pool2d(padded, kernel_size=window, stride=window))
    return phases


def window_mean(values, selection, window):
    counts = regional_average(selection.float(), window)
    totals = regional_average(values.float() * selection, window)
    results = []
    for count, total in zip(counts, totals):
        values = total / count.clamp_min(1e-8)
        present = count > 0
        result = (values * present).flatten(1).sum(1) / present.flatten(1).sum(1).clamp_min(1)
        results.append((result, present.flatten(1).any(1)))
    return results


def terminal_reward(estimate, reference, tissue, tau, window, intensity_weight):
    """Balance reference hits and abstention on low-DAB tissue by region."""
    estimate, reference = estimate.float(), reference.float()
    positive = (reference > tau) & tissue
    low = (~positive) & tissue
    predicted = estimate > tau
    hits = window_mean(predicted, positive, window)
    specificity = window_mean(~predicted, low, window)
    error = window_mean((estimate - reference).abs(), positive, window)
    rewards = []
    for (hit, has_positive), (specific, has_low), (amount_error, _) in zip(hits, specificity, error):
        intensity = 1 / (1 + amount_error / tau.flatten(1)[:, 0].clamp_min(1e-6))
        balanced = (2 * hit * specific) / (hit + specific).clamp_min(1e-8)
        support = torch.where(has_positive & has_low, balanced, torch.where(has_positive, hit, specific))
        amplitude = torch.where(has_positive, 1 - intensity_weight + intensity_weight * intensity, 1.0)
        rewards.append((support * amplitude).clamp(0, 1))
    return torch.stack(rewards).mean(0)


def grid(model, z):
    return torch.linspace(0, 1, model.cfg.ode_steps + 1, device=z.device, dtype=torch.float32)


def integrate(model, h, marker, state, times):
    if times.numel() == 1:
        return state
    return odeint(
        lambda t, z: model.velocity(t, z, h, marker),
        state,
        times,
        method="euler",
    )[-1]


def corrected_velocity(model, base, action):
    # Keep policy control alive when a cold-start flow has near-zero velocity.
    # Positive bilinear weights preserve an L-infinity bound at each pixel.
    rms = torch.linalg.vector_norm(base, dim=(1, 2, 3), keepdim=True) / math.sqrt(base[0].numel())
    scale = rms.clamp_min(model.cfg.velocity_rms_floor)
    residual = model.cfg.velocity_limit * scale * F.interpolate(action.tanh(), size=base.shape[-2:], mode="bilinear", align_corners=False)
    return base + residual


def policy_state(model, policy, h, marker, noise, times):
    k = model.cfg.action_step
    state = integrate(model, h, marker, noise, times[:k + 1])
    base = model.velocity(times[k], state, h, marker)
    structure = morphology_channels(h, model.cfg, "HE")
    target = tuple((side + 3) // 4 for side in structure.shape[-2:])
    observation = policy.observation(h, state, base, morphology_weights(structure, target))
    return state, base, observation


def finish_action(model, h, marker, times, state, base, action):
    k = model.cfg.action_step
    initial = state + (times[k + 1] - times[k]) * corrected_velocity(model, base, action)
    return model.render_state(integrate(model, h, marker, initial, times[k + 1:]))


def sample_rgb(model, h, marker, noise, policy=None):
    times = grid(model, noise)
    if policy is None:
        return model.render_state(integrate(model, h, marker, noise, times))
    state, base, observation = policy_state(model, policy, h, marker, noise, times)
    return finish_action(model, h, marker, times, state, base, policy(observation))


def action_distribution(mean, std):
    return Independent(Normal(mean.float(), std), reinterpreted_batch_ndims=3)


def reward_reference(reference, cfg, marker, *, window=None):
    target = rgb_to_dab(reference, cfg).detach()
    window = cfg.reward_region if window is None else window
    thresholds = target.new_tensor(list(cfg.markers.values()))[marker].view(-1, 1, 1, 1)
    valid = regional_average(torch.ones_like(target[:1]), window)
    def pool(values):
        return [total / area for total, area in zip(regional_average(values, window), valid)]

    return (thresholds, pool, valid, pool(torch.sigmoid((target - thresholds) / 0.05)), pool(target),
            [fraction > 0.01 for fraction in pool((target > thresholds).float())])


def _paired_expression_reward(model, generated, reference, marker, *, prepared=None, components=False):
    cfg = model.cfg
    estimated = rgb_to_dab(generated, cfg)
    if prepared is None:
        prepared = reward_reference(reference, cfg, marker)
    thresholds, pool, valid, target_fractions, target_amounts, active_windows = prepared
    predicted_fractions = pool(torch.sigmoid((estimated - thresholds) / 0.05))
    # Include empty/background windows so extra DAB outside tissue is penalized.
    predicted_amounts = pool(estimated)

    def balanced_error(error, active, area):
        positive_area = area * active
        negative_area = area * ~active
        positive = (error * positive_area).flatten(1).sum(1) / positive_area.flatten(1).sum(1).clamp_min(1e-8)
        negative = (error * negative_area).flatten(1).sum(1) / negative_area.flatten(1).sum(1).clamp_min(1e-8)
        has_positive = active.flatten(1).any(1)
        has_negative = (~active).flatten(1).any(1)
        return torch.where(has_positive & has_negative, 0.5 * (positive + negative),
                           torch.where(has_positive, positive, negative))

    scores, support_scores, amount_scores = [], [], []
    for predicted_fraction, target_fraction, predicted_amount, target_amount, active, area in zip(
        predicted_fractions, target_fractions, predicted_amounts, target_amounts, active_windows, valid
    ):
        support_error = balanced_error((predicted_fraction - target_fraction).abs(), active, area)
        amount_error = balanced_error((predicted_amount - target_amount).abs(), active, area)
        amount_score = torch.exp(-amount_error / thresholds.flatten(1)[:, 0].clamp_min(1e-6))
        support_score = (1 - support_error).clamp(0, 1)
        weight = cfg.intensity_weight
        scores.append(((1 - weight) * support_score + weight * amount_score).clamp(0, 1))
        if components:
            support_scores.append(support_score)
            amount_scores.append(amount_score)
    reward = torch.stack(scores).mean(0)
    if not components:
        return reward
    return {"reward": reward,
            "support_score": torch.stack(support_scores).mean(0),
            "amount_score": torch.stack(amount_scores).mean(0)}


def paired_expression_reward(model, generated, reference, marker, *, prepared=None):
    """Differentiable regional DAB support/amount reward from paired IHC.

    Coarse regional pooling reduces sensitivity to local serial-section shifts;
    it does not establish exact cell-wise correspondence or correct large warps.
    """
    return _paired_expression_reward(model, generated, reference, marker, prepared=prepared)


def paired_expression_reward_components(model, generated, reference, marker, *, prepared=None):
    """Return the training reward and its support/amount components for diagnostics."""
    return _paired_expression_reward(model, generated, reference, marker, prepared=prepared, components=True)


def tissue_white_fraction(generated, reference, cfg):
    """Measure saturated generated pixels inside the paired reference tissue mask."""
    with torch.autocast(generated.device.type, enabled=False):
        reference_rgb = ((reference.float() + 1) / 2).clamp(0, 1)
        reference_od = -torch.log((reference_rgb * 255 + 1) / 256)
        tissue = reference_od.amax(dim=1, keepdim=True) >= cfg.tissue_od
        # Match the uint8 evaluator's round-to-nearest conversion to white.
        white_threshold = 1 - 1 / 255
        saturated = (generated.float() >= white_threshold).any(dim=1, keepdim=True)
        count = tissue.flatten(1).sum(1).clamp_min(1)
        return (saturated & tissue).flatten(1).sum(1).float() / count


def policy_reward_with_white_guard(reward, generated, zero_action, reference, cfg):
    """Penalize policy candidates that exceed zero-action tissue clipping tolerance."""
    candidate_white = tissue_white_fraction(generated, reference, cfg)
    baseline_white = tissue_white_fraction(zero_action, reference, cfg)
    violation = (candidate_white - baseline_white - cfg.policy_white_tolerance).clamp_min(0)
    return reward - violation / max(cfg.policy_white_tolerance, 1e-6)


@torch.no_grad()
def policy_mean_diagnostics(model, policy, he, reference, marker, noise):
    """Compare deployment and zero actions at the same state on the same batch."""
    times = grid(model, noise)
    state, base, observation = policy_state(model, policy, he, marker, noise, times)
    action = policy(observation)
    guided = finish_action(model, he, marker, times, state, base, action)
    baseline = finish_action(model, he, marker, times, state, base, torch.zeros_like(action))
    prepared = reward_reference(reference, model.cfg, marker)
    guided_reward = paired_expression_reward(model, guided, reference, marker, prepared=prepared)
    baseline_reward = paired_expression_reward(model, baseline, reference, marker, prepared=prepared)
    guarded_reward = policy_reward_with_white_guard(guided_reward, guided, baseline, reference, model.cfg)
    fine = reward_reference(reference, model.cfg, marker, window=model.cfg.region)
    guided_support = paired_expression_reward_components(model, guided, reference, marker, prepared=fine)["support_score"]
    baseline_support = paired_expression_reward_components(model, baseline, reference, marker, prepared=fine)["support_score"]
    return {
        "mean_action_reward": guided_reward.mean().item(),
        "zero_action_reward": baseline_reward.mean().item(),
        "mean_minus_zero_reward": (guided_reward - baseline_reward).mean().item(),
        "mean_minus_zero_fine_support_score": (guided_support - baseline_support).mean().item(),
        "mean_vs_zero_rgb01_mae": ((guided.float() - baseline.float()).abs().mean() / 2).item(),
        "mean_minus_zero_tissue_white_fraction": (tissue_white_fraction(guided, reference, model.cfg)
                                                   - tissue_white_fraction(baseline, reference, model.cfg)).mean().item(),
        "mean_minus_zero_guarded_reward": (guarded_reward - baseline_reward).mean().item(),
    }


def collect(model, policy, he, reference, marker, *, direct=False):
    cfg = model.cfg
    noise = torch.randn_like(he)
    times = grid(model, noise)
    state, base, observation = policy_state(model, policy, he, marker, noise, times)
    mean = policy(observation)
    dist = action_distribution(mean, cfg.action_std)
    actions = dist.rsample((cfg.trajectory_candidates,)) if direct else dist.sample((cfg.trajectory_candidates,))
    log_prob = dist.log_prob(actions)
    prepared = reward_reference(reference, cfg, marker)
    zero_action = finish_action(model, he, marker, times, state, base, torch.zeros_like(mean))
    rewards = []
    for action in actions:
        rgb = finish_action(model, he, marker, times, state, base, action)
        reward = paired_expression_reward(model, rgb, reference, marker, prepared=prepared)
        rewards.append(policy_reward_with_white_guard(reward, rgb, zero_action, reference, cfg))
    return observation, mean, actions, log_prob, torch.stack(rewards)


def action_kl(policy, observation, old_mean, cfg):
    with torch.no_grad():
        delta = policy(observation).float() - old_mean
        return (delta.square() / (2 * cfg.action_std ** 2)).flatten(1).sum(1).mean()


def reward_group_stats(rewards, cfg):
    """Summarize within-state candidate rewards and flag near-ties."""
    if rewards.ndim != 2 or rewards.shape[0] < 2:
        raise ValueError("Policy updates require at least two candidate rewards per sample")
    if not torch.isfinite(rewards).all():
        raise FloatingPointError("Nonfinite trajectory reward")
    spread = rewards.amax(dim=0) - rewards.amin(dim=0)
    informative = spread >= cfg.min_reward_spread
    best = rewards == rewards.amax(dim=0, keepdim=True)
    wins = best.float() / best.sum(dim=0, keepdim=True).clamp_min(1)
    return informative, {
        "reward": rewards.mean().item(),
        "spread": spread.mean().item(),
        "spread_median": spread.median().item(),
        "signal_fraction": informative.float().mean().item(),
        "candidate0_win_rate": wins[0].mean().item(),
    }


def direct_policy_update(policy, optimizer, experience, cfg, scaler=None):
    observation, old_mean, _, _, rewards = experience
    _, stats = reward_group_stats(rewards, cfg)
    stats.update({"accepted": 0, "policy_loss": 0.0, "kl": 0.0})
    snapshot = deepcopy(policy.state_dict()), deepcopy(optimizer.state_dict())
    scale_before = scaler.get_scale() if scaler is not None else None
    optimizer.zero_grad(set_to_none=True)
    loss = -rewards.mean()
    if not torch.isfinite(loss):
        raise FloatingPointError("Nonfinite direct policy loss")
    (scaler.scale(loss) if scaler is not None else loss).backward()
    if scaler is not None:
        scaler.unscale_(optimizer)
    torch.nn.utils.clip_grad_norm_(policy.parameters(), 1.0, error_if_nonfinite=scaler is None)
    if scaler is not None:
        scaler.step(optimizer)
        scaler.update()
    else:
        optimizer.step()
    kl = action_kl(policy, observation, old_mean.detach(), cfg)
    overflow = scaler is not None and scaler.get_scale() < scale_before
    accepted = bool(not overflow and torch.isfinite(kl) and kl <= cfg.kl_limit)
    if not accepted:
        policy.load_state_dict(snapshot[0])
        optimizer.load_state_dict(snapshot[1])
    stats.update({"accepted": int(accepted), "policy_loss": loss.item(), "kl": kl.item(),
                  "policy_amp_overflow": int(overflow)})
    return stats


def policy_update(policy, optimizer, experience, cfg, passes=2):
    observation, old_mean, actions, old_log_prob, rewards = experience
    informative, stats = reward_group_stats(rewards, cfg)
    stats.update({"accepted": 0, "policy_loss": 0.0, "kl": 0.0})
    # Group-standardize each sample's candidate returns. The minimum
    # spread gate prevents tiny numerical differences from becoming unit
    # advantages and driving a noisy policy update.
    advantage = rewards - rewards.mean(dim=0, keepdim=True)
    group_std = rewards.std(dim=0, unbiased=False).clamp_min(cfg.min_reward_spread)
    advantage = (advantage / group_std.unsqueeze(0)).clamp(-1, 1)
    advantage = torch.where(informative.unsqueeze(0), advantage, 0.0)
    if not informative.any():
        return stats
    for _ in range(passes):
        # Revert optimizer moments as well as the weights if a step exceeds the budget.
        before = deepcopy(policy.state_dict()), deepcopy(optimizer.state_dict())
        optimizer.zero_grad(set_to_none=True)
        dist = action_distribution(policy(observation), cfg.action_std)
        ratio = (dist.log_prob(actions) - old_log_prob).clamp(-30, 30).exp()
        surrogate = torch.minimum(
            ratio * advantage,
            ratio.clamp(1 - cfg.ppo_clip, 1 + cfg.ppo_clip) * advantage,
        )
        # Tied samples are excluded from the signal fraction; they must also
        # be excluded from the denominator, or they silently shrink updates.
        loss = -surrogate[:, informative].mean()
        if not torch.isfinite(loss):
            raise FloatingPointError("Nonfinite trajectory policy loss")
        loss.backward()
        torch.nn.utils.clip_grad_norm_(policy.parameters(), 1.0, error_if_nonfinite=True)
        optimizer.step()
        kl = action_kl(policy, observation[informative], old_mean[informative], cfg)
        stats["policy_loss"], stats["kl"] = loss.item(), kl.item()
        if not torch.isfinite(kl) or kl > cfg.kl_limit:
            policy.load_state_dict(before[0])
            optimizer.load_state_dict(before[1])
            break
        stats["accepted"] += 1
    return stats


def rgb_to_dab(image, cfg):
    with torch.autocast(image.device.type, enabled=False):
        return _rgb_to_dab_fp32(image, cfg)


def _rgb_to_dab_fp32(image, cfg):
    rgb = ((image.float()+1)/2).clamp(0, 1)
    od = -torch.log((rgb * 255 + 1) / 256)
    h = F.normalize(od.new_tensor(cfg.stain_h), dim=0)
    d = F.normalize(od.new_tensor(cfg.stain_d), dim=0)
    vectors = torch.stack((h, d), dim=1)
    projections = torch.einsum("ji,bjhw->bihw", vectors, od)
    cosine = torch.dot(h, d)
    concentrations = (projections - cosine * projections.flip(1)) / (1 - cosine.square())
    boundary = (concentrations < 0).any(1, keepdim=True)
    candidates = projections.clamp_min(0)
    edge = candidates.argmax(1, keepdim=True)
    edge_dab = torch.where(edge == 1, candidates[:, 1:2], 0.0)
    return torch.where(boundary, edge_dab, concentrations[:, 1:2])
