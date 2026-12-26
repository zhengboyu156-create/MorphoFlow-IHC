"""Paired RGB flow reward and one-step group PPO."""

from dataclasses import dataclass, replace
import copy
import math

import torch
from torch.distributions import Independent, Normal
import torch.nn.functional as F
from torchdiffeq import odeint

from .color_style import prepare_color_style, color_style_error
from .depth_ppo import (
    EARLY_PROBABILITIES, DepthRollout, endpoint_errors, joint_surrogates,
    pair_credit, prepare_depth, project_conflicting_gradient, redirect_policy_proposal,
)
from .fixed import fixed_like
from .morphology import morphology_channels, morphology_weights
from .quality import clamp_optical_density
from .spatial_dab import (
    SpatialDABTarget,
    _STRIDE,
    prepare_spatial_dab_target,
    spatial_dab_error,
    spatial_dab_error_map,
)


@dataclass(frozen=True)
class PairedDABTargets:
    """Read-only DAB targets shared by PPO rewards and the generator update."""

    reference_dab: torch.Tensor | None
    spatial_target: SpatialDABTarget | None
    he_tissue_mask: torch.Tensor | None = None
    reference_tissue: torch.Tensor | None = None
    he_morphology: torch.Tensor | None = None


@torch.no_grad()
def prepare_paired_dab_targets(reference, he, marker, cfg, *, need_reference=True,
                               need_spatial=False, need_tissue_masks=False):
    """Build deterministic paired targets once for a training batch."""
    reference_dab = None
    if need_reference or need_spatial:
        reference_dab = rgb_to_dab(reference, cfg).detach()
    spatial_target = None
    if need_spatial:
        if reference_dab is None:
            raise ValueError("Spatial DAB targets require a reference DAB map")
        spatial_target = prepare_spatial_dab_target(he, reference, reference_dab, cfg, marker)
    he_tissue_mask = reference_tissue_mask(he, cfg) if need_tissue_masks else None
    reference_tissue_target = reference_tissue_mask(reference, cfg) if need_tissue_masks else None
    he_morphology = morphology_channels(he, cfg, "HE").detach()
    return PairedDABTargets(reference_dab, spatial_target, he_tissue_mask, reference_tissue_target, he_morphology)


def regional_average(values, window):
    """Return the legacy four-phase non-overlapping regional averages."""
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


def overlapping_average(values, window):
    """Return half-window-stride averages with valid-area edge weights.

    PPO's regional reward uses overlapping windows so it does not depend on a
    single fixed partition. Explicit zero padding is paired with a valid-area
    map by callers to keep image edges correctly normalized.
    """
    values = values.float()
    stride = max(1, window // 2)
    pad = window // 2
    padded = F.pad(values, (pad, pad, pad, pad))
    return [F.avg_pool2d(padded, kernel_size=window, stride=stride)]


def window_mean(values, selection, window):
    counts = overlapping_average(selection.float(), window)
    totals = overlapping_average(values.float() * selection, window)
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


def _policy_morphology_weights(structure, cfg):
    target = (structure.shape[-2:] if cfg.policy_field_mode == "dense_smoothed"
              else tuple((side + 3) // 4 for side in structure.shape[-2:]))
    return morphology_weights(structure, target)


def integrate(model, h, marker, state, times):
    if times.numel() == 1:
        return state
    return odeint(
        lambda t, z: model.velocity(t, z, h, marker),
        state,
        times,
        method="euler",
    )[-1]


def corrected_velocity(model, base, action, *, state=None, dt=None):
    # Keep policy control alive when a cold-start flow has near-zero velocity.
    # Positive bilinear weights preserve an L-infinity bound at each pixel.
    rms = torch.linalg.vector_norm(base, dim=(1, 2, 3), keepdim=True) / math.sqrt(base[0].numel())
    scale = rms.clamp_min(model.cfg.velocity_rms_floor)
    with torch.autocast(action.device.type, enabled=False):
        controlled = action.float().tanh()
        if model.cfg.policy_field_mode == "dense_smoothed":
            if controlled.shape[-2:] != base.shape[-2:]:
                raise ValueError("Dense policy actions must match the flow field geometry")
            # A reflected binomial low-pass gives a continuous correction field
            # without tying it to a region-sized action lattice. It also filters
            # the sampled latent action, while PPO still scores that latent sample.
            one_d = fixed_like(controlled, (1, 4, 6, 4, 1)) / 16
            kernel = torch.outer(one_d, one_d)[None, None]
            channels = controlled.shape[1]
            padded = F.pad(controlled, (2, 2, 2, 2), mode="reflect")
            controlled = F.conv2d(
                padded, kernel.expand(channels, 1, 5, 5), groups=channels,
            )
    if model.cfg.policy_control_space == "dab_only":
        if action.shape[1] != 1 or base.shape[1] != 3:
            raise ValueError("DAB-only control expects one action channel and a three-channel stain state")
        stain_control = controlled.new_zeros((action.shape[0], 3, *action.shape[-2:]))
        stain_control[:, 1:2] = controlled
    else:
        if action.shape[1] != base.shape[1]:
            raise ValueError("Policy action channels must match the flow state")
        stain_control = controlled
    residual = model.cfg.velocity_limit * scale * F.interpolate(
        stain_control, size=base.shape[-2:], mode="bilinear", align_corners=False
    )
    if model.cfg.policy_total_correction_budget:
        # The old single-step controller spends its whole budget over one Euler
        # interval. A time-conditioned controller acts K times, so divide each
        # velocity correction by K to keep the maximum integrated budget equal.
        residual = residual / model.cfg.ode_steps
    if model.cfg.policy_stain_gamut_guard:
        if state is None or dt is None:
            raise ValueError("The stain-gamut guard needs the current state and Euler step size")
        base_next = state + dt * base
        base_od = torch.einsum("ij,bjhw->bihw", model.stain_basis.float(), base_next.float())
        delta_od = torch.einsum("ij,bjhw->bihw", model.stain_basis.float(), (dt * residual).float())
        upper = math.log(256.0)
        # PNG export rounds `256 * exp(-OD) - 1`; this is the OD boundary at
        # which a channel first rounds to 255. Preserve an already-white base
        # channel, but do not let the policy push a non-white one over it.
        white_floor = -math.log(255.49 / 256.0)
        # Allow a correction only inside the set whose white/black clipping
        # is no worse than the uncorrected Euler step.
        lower_bound = torch.where(base_od > white_floor, torch.full_like(base_od, white_floor), base_od)
        upper_bound = torch.maximum(base_od, torch.full_like(base_od, upper))
        eps = torch.finfo(delta_od.dtype).eps
        positive_cap = (upper_bound - base_od) / delta_od.clamp_min(eps)
        negative_cap = (lower_bound - base_od) / delta_od.clamp_max(-eps)
        cap = torch.where(delta_od > 0, positive_cap,
                          torch.where(delta_od < 0, negative_cap, torch.ones_like(delta_od)))
        cap = cap.amin(dim=1, keepdim=True).clamp(0, 1).detach()
        residual = residual * cap
    return base + residual


def policy_mean_action(policy, observation, cfg):
    """Return the policy distribution mean in the configured control subspace.

    The network keeps its historical three-channel head for checkpoint
    compatibility. In DAB-only mode only the DAB-coordinate output is part of
    the action distribution, so unused output channels receive no PPO signal.
    """
    mean = policy(observation)
    if cfg.policy_control_space == "dab_only":
        return mean[:, 1:2]
    return mean


def policy_action_channels(cfg):
    """Number of stochastic action channels used by rollout and PPO."""
    return 1 if cfg.policy_control_space == "dab_only" else 3


def policy_state(model, policy, h, marker, noise, times, action_step=None):
    k = model.cfg.action_step if action_step is None else action_step
    state = integrate(model, h, marker, model.initial_state(h, noise), times[:k + 1])
    base = model.velocity(times[k], state, h, marker)
    structure = morphology_channels(h, model.cfg, "HE")
    observation = policy.observation(
        h, state, base, _policy_morphology_weights(structure, model.cfg), times[k]
    )
    return state, base, observation


def finish_action(model, h, marker, times, state, base, action, action_step=None):
    k = model.cfg.action_step if action_step is None else action_step
    dt = times[k + 1] - times[k]
    initial = state + dt * corrected_velocity(model, base, action, state=state, dt=dt)
    return model.render_state(integrate(model, h, marker, initial, times[k + 1:]))


def _policy_step(model, policy, h, marker, state, time, next_time, structure,
                 action=None, structure_weights=None):
    """Take one Euler step with the deployment-mean action or a supplied intervention."""
    base = model.velocity(time, state, h, marker)
    if structure_weights is None:
        structure_weights = _policy_morphology_weights(structure, model.cfg)
    observation = policy.observation(
        h, state, base, structure_weights, time
    )
    applied = policy_mean_action(policy, observation, model.cfg) if action is None else action
    dt = next_time - time
    next_state = state + dt * corrected_velocity(model, base, applied, state=state, dt=dt)
    return next_state, base, observation


def sample_counterfactual_step(model, policy, h, marker, noise, reference, *, paired_targets=None):
    """Sample one time-local action and compare it with zero at the same trajectory state.

    The prefix and all later policy-mean actions are shared by the intervention
    and no-op counterfactual. This gives a terminal-reward marginal effect for
    the sampled flow time without assigning semantic rewards to noisy states.
    """
    cfg = model.cfg
    times = grid(model, noise)
    action_step = int(torch.randint(cfg.ode_steps, (), device=noise.device).item())
    structure = morphology_channels(h, cfg, "HE")
    structure_weights = _policy_morphology_weights(structure, cfg)
    state = model.initial_state(h, noise)
    for index in range(action_step):
        state, _, _ = _policy_step(
            model, policy, h, marker, state, times[index], times[index + 1], structure,
            structure_weights=structure_weights,
        )
    selected_state = state
    base = model.velocity(times[action_step], selected_state, h, marker)
    observation = policy.observation(
        h, selected_state, base, structure_weights, times[action_step]
    )
    mean = policy_mean_action(policy, observation, cfg)
    dist = action_distribution(mean, cfg.action_std)
    actions = dist.sample((cfg.trajectory_candidates,))
    log_prob = dist.log_prob(actions)
    dt = times[action_step + 1] - times[action_step]
    baseline_state = selected_state + dt * corrected_velocity(
        model, base, torch.zeros_like(mean), state=selected_state, dt=dt
    )

    def finish_tail(next_state):
        for index in range(action_step + 1, cfg.ode_steps):
            next_state, _, _ = _policy_step(
                model, policy, h, marker, next_state, times[index], times[index + 1], structure,
                structure_weights=structure_weights,
            )
        return model.render_state(next_state)

    if paired_targets is None:
        paired_targets = prepare_paired_dab_targets(
            reference, h, marker, cfg, need_spatial=bool(cfg.policy_dab_spatial_weight)
        )
    prepared = reward_reference(reference, cfg, marker, he=h, paired_targets=paired_targets)
    baseline = finish_tail(baseline_state)
    baseline_dab = rgb_to_dab(baseline, cfg)
    baseline_reward = paired_expression_reward(
        model, baseline, reference, marker, prepared=prepared, estimated_dab=baseline_dab
    )
    fine_prepared = reward_reference(reference, cfg, marker, window=cfg.region,
                                     paired_targets=paired_targets)
    baseline_support = torch.stack(_support_scores(baseline_dab, fine_prepared)).mean(0)
    tissue_mask = (paired_targets.reference_tissue if paired_targets is not None
                   and paired_targets.reference_tissue is not None
                   else reference_tissue_mask(reference, cfg))
    baseline_white = paired_tissue_white_fraction(baseline, reference, cfg, tissue_mask=tissue_mask)
    rewards = []
    quality_weights = []
    for action in actions:
        next_state = selected_state + dt * corrected_velocity(
            model, base, action, state=selected_state, dt=dt
        )
        rendered = finish_tail(next_state)
        rendered_dab = rgb_to_dab(rendered, cfg)
        rewards.append(paired_expression_reward(
            model, rendered, reference, marker, prepared=prepared, estimated_dab=rendered_dab
        ))
        candidate_support = torch.stack(_support_scores(rendered_dab, fine_prepared)).mean(0)
        candidate_white = paired_tissue_white_fraction(
            rendered, reference, cfg, tissue_mask=tissue_mask
        )
        quality_weights.append(soft_quality_weight(
            candidate_support, candidate_white, baseline_support, baseline_white
        ))
    rewards = torch.stack(rewards)
    quality_weights = torch.stack(quality_weights)
    return (observation, mean, actions, log_prob, rewards, baseline_reward,
            action_step, quality_weights)


@dataclass(frozen=True)
class CounterfactualSample:
    """Sampling metadata for an importance-weighted single-step PPO surrogate."""
    step: int
    probability: float
    steps: int
    approximate: bool = False
    exact_probability: float = 1.0
    exact_advantage: torch.Tensor | None = None
    exact_quality: torch.Tensor | None = None
    kl_observations: torch.Tensor | None = None
    kl_means: torch.Tensor | None = None


def counterfactual_probabilities(cfg, second_moments=None):
    """Choose from history only, before observing the current trajectory.

    The cost proxy counts full-path and suffix velocity evaluations plus one
    unit for endpoint work. Adaptive moments are action-mean gradient proxies,
    not measured parameter-gradient norms.
    """
    count = cfg.ode_steps
    if cfg.policy_counterfactual_sampling == "uniform":
        return torch.full((count,), 1.0 / count, dtype=torch.float64)
    if cfg.policy_counterfactual_sampling != "cost_adaptive":
        raise ValueError("Sampling probabilities require a sampled PPO mode")
    moments = torch.ones(count, dtype=torch.float64) if second_moments is None else torch.as_tensor(
        second_moments, dtype=torch.float64, device="cpu"
    )
    if moments.shape != (count,) or not torch.isfinite(moments).all() or (moments < 0).any():
        raise ValueError("Invalid counterfactual sampling history")
    costs = count + torch.arange(count - 1, -1, -1, dtype=torch.float64) + 1
    scores = (moments.clamp_min(1e-16) / costs).sqrt()
    probabilities = scores / scores.sum()
    mix = cfg.policy_sampling_uniform_mix
    return (1 - mix) * probabilities + mix / count


def _record_counterfactual_moment(policy, sample, actions, means, advantages, weights, cfg):
    """Update a detached history once per collected batch, after PPO passes."""
    if cfg.policy_counterfactual_sampling != "cost_adaptive":
        return
    # At the old Gaussian policy, d log pi / d mean = (action - mean) / sigma^2.
    # This ignores the policy Jacobian and is used only to allocate samples.
    score = (actions - means) / (cfg.action_std ** 2)
    moment = ((score * advantages * weights).square().mean()).detach().item()
    if not math.isfinite(moment):
        raise FloatingPointError("Nonfinite counterfactual sampling moment")
    history = list(getattr(policy, "counterfactual_second_moments", [1.0] * sample.steps))
    decay = cfg.policy_sampling_ema_decay
    history[sample.step] = decay * history[sample.step] + (1 - decay) * moment
    policy.counterfactual_second_moments = history


def sample_policy_step_mask(model, policy, h, marker, noise, active_steps):
    """Render a deterministic policy-on/off mask over the flow solver steps."""
    cfg = model.cfg
    if (len(active_steps) != cfg.ode_steps
            or any(type(active) is not bool for active in active_steps)):
        raise ValueError("A policy step mask must have one entry per Euler interval")
    times = grid(model, noise)
    structure = morphology_channels(h, cfg, "HE")
    structure_weights = _policy_morphology_weights(structure, cfg)
    state = model.initial_state(h, noise)
    for index, active in enumerate(active_steps):
        base = model.velocity(times[index], state, h, marker)
        observation = policy.observation(
            h, state, base, structure_weights, times[index]
        )
        mean = policy_mean_action(policy, observation, cfg)
        action = mean if active else torch.zeros_like(mean)
        dt = times[index + 1] - times[index]
        state = state + dt * corrected_velocity(model, base, action, state=state, dt=dt)
    return model.render_state(state)


@torch.no_grad()
def sample_full_path_counterfactual(model, policy, h, marker, noise, reference, *, paired_targets=None):
    """Collect one stochastic full-policy path and leave-one-time-step-out returns.

    Each counterfactual shares the full path's prefix and per-step Gaussian
    exploration noise. At the ablated step its action is zero; later policy
    means are recomputed on the counterfactual state. For regional-mass reward,
    each leave-one-step-out advantage is a soft spatial approximation whose
    action-grid mean equals R(full)-R(path without k). Cells are not strict
    causal effects because actions and network features interact.
    """
    cfg = model.cfg
    times = grid(model, noise)
    structure = (paired_targets.he_morphology
                 if paired_targets is not None and paired_targets.he_morphology is not None
                 else morphology_channels(h, cfg, "HE"))
    structure_weights = _policy_morphology_weights(structure, cfg)
    state = model.initial_state(h, noise)
    states, base_velocities = [], []
    observations, means, actions, log_probs, epsilons = [], [], [], [], []
    for index in range(cfg.ode_steps):
        states.append(state)
        base = model.velocity(times[index], state, h, marker)
        base_velocities.append(base)
        observation = policy.observation(
            h, state, base, structure_weights, times[index]
        )
        mean = policy_mean_action(policy, observation, cfg)
        epsilon = torch.randn_like(mean)
        action = mean + cfg.action_std * epsilon
        if cfg.policy_reward_mode != "local_depth":
            log_probs.append(Normal(mean.float(), cfg.action_std).log_prob(action))
        dt = times[index + 1] - times[index]
        state = state + dt * corrected_velocity(
            model, base, action, state=state, dt=dt
        )
        observations.append(observation)
        means.append(mean)
        actions.append(action)
        epsilons.append(epsilon)

    full_rgb = model.render_state(state)
    if paired_targets is None:
        paired_targets = prepare_paired_dab_targets(
            reference, h, marker, cfg, need_spatial=bool(cfg.policy_dab_spatial_weight)
        )
    prepared = reward_reference(reference, cfg, marker, he=h, paired_targets=paired_targets)
    full_dab = rgb_to_dab(full_rgb, cfg)

    def exact_endpoint(ablated_step):
        # Reuse the full prefix and exploration noise, then recompute the suffix.
        # In "mean" baseline mode, compare the sampled exploration action against
        # the deterministic current policy mean to eliminate R(mean)-R(0) bias.
        dt = times[ablated_step + 1] - times[ablated_step]
        if cfg.policy_counterfactual_baseline == "mean":
            baseline_velocity = corrected_velocity(
                model, base_velocities[ablated_step], means[ablated_step],
                state=states[ablated_step], dt=dt,
            )
        else:
            baseline_velocity = base_velocities[ablated_step]
        counterfactual_state = states[ablated_step] + dt * baseline_velocity
        for index in range(ablated_step + 1, cfg.ode_steps):
            base = model.velocity(times[index], counterfactual_state, h, marker)
            observation = policy.observation(
                h, counterfactual_state, base, structure_weights, times[index]
            )
            action = policy_mean_action(policy, observation, cfg) + cfg.action_std * epsilons[index]
            dt = times[index + 1] - times[index]
            counterfactual_state = counterfactual_state + dt * corrected_velocity(
                model, base, action, state=counterfactual_state, dt=dt
            )
        return counterfactual_state

    if cfg.policy_reward_mode == "local_depth":
        if cfg.policy_counterfactual_sampling == "paired_last":
            early = int(torch.multinomial(torch.tensor(EARLY_PROBABILITIES), 1).item())
            steps = (early, cfg.ode_steps - 1)
        elif cfg.policy_counterfactual_sampling == "all":
            steps = tuple(range(cfg.ode_steps))
        else:
            steps = (int(torch.randint(cfg.ode_steps, ()).item()),)
        full = _depth_scores(full_rgb, reference, full_dab, prepared, cfg)
        depth_adv, quality_adv = [], []
        for k in steps:
            rgb = model.render_state(exact_endpoint(k))
            cf = _depth_scores(rgb, reference, rgb_to_dab(rgb, cfg), prepared, cfg)
            # R(full)-R(cf), factored to retain small distance differences.
            depth_adv.append((cf["depth_distance"] - full["depth_distance"])
                             * full["reward"] * cf["reward"])
            quality_adv.append(full["quality_reward"] - cf["quality_reward"])
        return DepthRollout(torch.stack(observations), torch.stack(means), steps,
                            torch.stack([actions[k] for k in steps]), torch.stack(depth_adv),
                            torch.stack(quality_adv), full["reward"])

    # Reuse the endpoint DAB projection for scalar reward and spatial credit.
    if cfg.policy_reward_mode == "regional_mass":
        full_reward_stats = paired_expression_reward_with_credit(
            model, full_rgb, reference, marker, prepared=prepared, estimated_dab=full_dab,
        )
    else:
        full_reward_stats = {"reward": paired_expression_reward(
            model, full_rgb, reference, marker, prepared=prepared, estimated_dab=full_dab
        )}
    full_reward = full_reward_stats["reward"]
    fine_prepared = reward_reference(reference, cfg, marker, window=cfg.region,
                                     paired_targets=paired_targets)
    full_support = torch.stack(_support_scores(full_dab, fine_prepared)).mean(0)
    tissue_mask = (paired_targets.reference_tissue if paired_targets is not None
                   and paired_targets.reference_tissue is not None
                   else reference_tissue_mask(reference, cfg))
    full_white = paired_tissue_white_fraction(full_rgb, reference, cfg, tissue_mask=tissue_mask)

    action_grid = means[0].shape[-2:]
    full_distance = (_distance_grid(full_reward_stats, cfg, action_grid)
                     if "dab_mass_distance_map" in full_reward_stats else None)
    baselines, advantages, quality_weights = [], [], []
    sample = None
    if cfg.policy_counterfactual_sampling != "all":
        probabilities = counterfactual_probabilities(
            cfg, getattr(policy, "counterfactual_second_moments", None)
        )
        selected = int(torch.multinomial(probabilities, 1).item())
        sample = CounterfactualSample(selected, float(probabilities[selected]), cfg.ode_steps)
        ablated_steps = (selected,)
    else:
        ablated_steps = range(cfg.ode_steps)

    def evaluate_endpoint(counterfactual_state):
        counterfactual_rgb = model.render_state(counterfactual_state)
        counterfactual_dab = rgb_to_dab(counterfactual_rgb, cfg)
        if cfg.policy_reward_mode == "regional_mass":
            baseline_reward_stats = paired_expression_reward_with_credit(
                model, counterfactual_rgb, reference, marker, prepared=prepared,
                estimated_dab=counterfactual_dab,
            )
        else:
            baseline_reward_stats = {"reward": paired_expression_reward(
                model, counterfactual_rgb, reference, marker, prepared=prepared,
                estimated_dab=counterfactual_dab,
            )}
        spatial_advantage = _counterfactual_spatial_advantage(
            full_reward_stats, baseline_reward_stats, cfg, action_grid, full_distance=full_distance
        )
        baseline_support = torch.stack(_support_scores(counterfactual_dab, fine_prepared)).mean(0)
        baseline_white = paired_tissue_white_fraction(
            counterfactual_rgb, reference, cfg, tissue_mask=tissue_mask
        )
        quality_weight = soft_quality_weight(
            full_support, full_white, baseline_support, baseline_white
        )
        return baseline_reward_stats["reward"], spatial_advantage, quality_weight

    for ablated_step in ablated_steps:
        use_sensitivity = (sample is not None
                           and cfg.policy_counterfactual_estimator == "frozen_flow_cv"
                           and cfg.policy_sensitivity_exact_probability < 1
                           and ablated_step < cfg.ode_steps - 1)
        if not use_sensitivity:
            baseline, advantage, quality = evaluate_endpoint(exact_endpoint(ablated_step))
        else:
            # Approximate the suffix transition Jacobian by I. The removed
            # Euler increment is propagated to the endpoint without new U-Net
            # calls. Rendering and reward evaluation still use the real maps.
            dt = times[ablated_step + 1] - times[ablated_step]
            base = base_velocities[ablated_step]
            increment = dt * (corrected_velocity(
                model, base, actions[ablated_step], state=states[ablated_step], dt=dt
            ) - base)
            baseline, advantage, quality = evaluate_endpoint(state - increment)
            probability = cfg.policy_sensitivity_exact_probability
            # An independent Bernoulli sample corrects the *PPO surrogate*
            # below. Never clip or mix the advantages before that correction.
            if torch.rand(()).item() < probability:
                _, exact_advantage, exact_quality = evaluate_endpoint(exact_endpoint(ablated_step))
            else:
                exact_advantage, exact_quality = None, None
            sample = CounterfactualSample(
                sample.step, sample.probability, sample.steps, True, probability,
                exact_advantage, exact_quality,
            )
        baselines.append(baseline)
        advantages.append(advantage)
        quality_weights.append(quality)

    if sample is not None:
        if cfg.policy_kl_scope == "rollout_max":
            # The rollout already evaluated every state. Only the inexpensive
            # policy head is replayed during the line search.
            sample = replace(sample, kl_observations=torch.cat(observations),
                             kl_means=torch.cat(means))
        # Preserve a leading step axis of length one for the PPO updater.
        observations = [observations[sample.step]]
        means = [means[sample.step]]
        actions = [actions[sample.step]]
        log_probs = [log_probs[sample.step]]
    experience = (
        torch.stack(observations), torch.stack(means), torch.stack(actions),
        torch.stack(log_probs), torch.stack(advantages), torch.stack(baselines),
        torch.stack(quality_weights),
    )
    return experience if sample is None else (*experience, sample)


def sample_rgb(model, h, marker, noise, policy=None, *, structure=None):
    times = grid(model, noise)
    if policy is None:
        return model.render_state(integrate(model, h, marker, model.initial_state(h, noise), times))
    if model.cfg.policy_trajectory_mode in {"counterfactual_time", "full_path_counterfactual"}:
        if structure is None:
            structure = morphology_channels(h, model.cfg, "HE")
        structure_weights = _policy_morphology_weights(structure, model.cfg)
        state = model.initial_state(h, noise)
        for index in range(model.cfg.ode_steps):
            state, _, _ = _policy_step(
                model, policy, h, marker, state, times[index], times[index + 1], structure,
                structure_weights=structure_weights,
            )
        return model.render_state(state)
    state, base, observation = policy_state(model, policy, h, marker, noise, times)
    return finish_action(model, h, marker, times, state, base,
                         policy_mean_action(policy, observation, model.cfg))


def sample_policy_pair(model, h, marker, noise, policy):
    """Render the policy and its zero-correction control with a shared Euler prefix."""
    if model.cfg.policy_trajectory_mode in {"counterfactual_time", "full_path_counterfactual"}:
        return sample_rgb(model, h, marker, noise, policy), sample_rgb(model, h, marker, noise, None)
    times = grid(model, noise)
    state, base, observation = policy_state(model, policy, h, marker, noise, times)
    action = policy_mean_action(policy, observation, model.cfg)
    guided = finish_action(model, h, marker, times, state, base, action)
    baseline = finish_action(model, h, marker, times, state, base, torch.zeros_like(action))
    return guided, baseline


def action_distribution(mean, std):
    return Independent(Normal(mean.float(), std), reinterpreted_batch_ndims=3)


def reward_reference(reference, cfg, marker, *, window=None, he=None, target_dab=None,
                     paired_targets=None):
    if paired_targets is not None:
        if paired_targets.reference_dab is None:
            raise ValueError("Paired reward targets need a reference DAB map")
        target_dab = paired_targets.reference_dab
    target = (rgb_to_dab(reference, cfg) if target_dab is None else target_dab).detach()
    spatial = None
    # Explicit windows are used by the support diagnostics. Prepare the local
    # term only for the main reward, once per paired crop.
    if window is None and cfg.policy_dab_spatial_weight:
        spatial = None if paired_targets is None else paired_targets.spatial_target
        if spatial is None:
            if he is None:
                raise ValueError("Spatial DAB reward needs the paired H&E for alignment")
            spatial = prepare_spatial_dab_target(he, reference, target, cfg, marker)
        if cfg.policy_reward_mode == "local_depth":
            # Compare support in the same frame as the depth and contour.
            aligned = spatial.metric in {"od_contour_area", "od_universal"}
            tissue_mask = (paired_targets.reference_tissue
                           if paired_targets is not None and paired_targets.reference_tissue is not None
                           else reference_tissue_mask(reference, cfg))
            return (prepare_depth(spatial.comparison_dab, cfg.region), spatial,
                    prepare_color_style(reference, cfg.tissue_od, cfg.reward_region),
                    reward_reference(reference, cfg, marker,
                                     window=cfg.region // _STRIDE if aligned else cfg.region,
                                     target_dab=spatial.dab if aligned else target),
                    tissue_mask)
    window = cfg.reward_region if window is None else window
    thresholds = fixed_like(target, cfg.markers.values())[marker].view(-1, 1, 1, 1)
    valid = overlapping_average(torch.ones_like(target[:1]), window)
    def pool(values):
        return [total / area for total, area in zip(overlapping_average(values, window), valid)]

    style = (prepare_color_style(reference, cfg.tissue_od, cfg.reward_region)
             if window == cfg.reward_region and cfg.policy_color_style_weight
             and cfg.policy_reward_mode != "local_depth" else None)
    base = (thresholds, pool, valid, pool(torch.sigmoid((target - thresholds) / 0.05)), pool(target),
            [fraction > 0.01 for fraction in pool((target > thresholds).float())])
    return (*base, spatial) if style is None else (*base, style, spatial)


def _regional_mass_error(predicted, target, area, scale, balance=0.0, underweight=1.0):
    """Return regional error and normalized reference-derived area weights.

    Positive and low-expression regions receive bounded inverse-frequency
    weights. The pseudocount keeps absent classes from dominating. Weights
    depend only on the reference, so the policy cannot change its own weights.
    """
    error = (predicted - target).square() / (predicted + target + scale)
    if balance == 0 and underweight == 1:
        return error, area
    membership = target / (target + scale)
    positive = membership.square()
    negative = (1 - membership).square()
    total_area = area.flatten(1).sum(1).view(-1, 1, 1, 1).clamp_min(1e-8)
    positive_mean = (positive * area).flatten(1).sum(1).view(-1, 1, 1, 1) / total_area
    negative_mean = (negative * area).flatten(1).sum(1).view(-1, 1, 1, 1) / total_area
    balanced = positive / (positive_mean + 0.05) + negative / (negative_mean + 0.05)
    weights = area * ((1 - balance) + balance * balanced)
    # A fixed reference normalization makes the scalar and spatial credit
    # maps agree, including when a sample contains no positive regions.
    weight_sum = weights.flatten(1).sum(1).view(-1, 1, 1, 1).clamp_min(1e-8)
    weights = weights * (total_area / weight_sum)
    error = error * (1 + (underweight - 1) * (predicted < target).to(error.dtype))
    return error, weights


def _regional_mass_statistics(predicted_amounts, target_amounts, valid, scale,
                              balance=0.0, underweight=1.0):
    """Area-weighted DAB error and unweighted signed image-mean bias."""
    distances, biases = [], []
    for predicted, target, area in zip(predicted_amounts, target_amounts, valid):
        total_area = area.flatten(1).sum(1)
        error, weights = _regional_mass_error(predicted, target, area, scale, balance, underweight)
        distances.append((error * weights).flatten(1).sum(1) / total_area)
        biases.append(((predicted - target) * area).flatten(1).sum(1) / total_area)
    distance = torch.stack(distances).mean(0) / scale.flatten(1).squeeze(1)
    return distance, torch.stack(biases).mean(0)


def _regional_mass_distance_map(predicted_amounts, target_amounts, valid, scale, window, image_size,
                                balance=0.0, underweight=1.0):
    """Interpolate the same regional error to pixels with an exact image sum."""
    height, width = image_size
    batch = scale.shape[0]
    contribution = scale.new_zeros((batch, 1, height, width))
    scale = scale.float().clamp_min(1e-8)
    phase_count = max(1, len(predicted_amounts))
    for predicted, target, area in zip(predicted_amounts, target_amounts, valid):
        total_area = area.flatten(1).sum(1).clamp_min(1e-8)
        error, weights = _regional_mass_error(predicted, target, area, scale, balance, underweight)
        grid_error = error * weights
        phase_distance = grid_error.flatten(1).sum(1) / total_area
        phase_distance = phase_distance / scale.flatten(1).squeeze(1) / phase_count
        dense = F.interpolate(grid_error, size=image_size, mode="bilinear", align_corners=False)
        dense_sum = dense.flatten(1).sum(1).view(batch, 1, 1, 1).clamp_min(1e-12)
        contribution += dense * (phase_distance[:, None, None, None] / dense_sum)
    return contribution


def _pool_error_map(error_map, target_sum, output_size):
    """Pool a nonnegative error map while preserving its scalar sum as mean."""
    if error_map.ndim != 4 or target_sum.shape != (error_map.shape[0],):
        raise ValueError("Spatial credit maps need BCHW errors and one scalar per image")
    pixels = error_map.shape[-2] * error_map.shape[-1]
    pooled = F.adaptive_avg_pool2d(error_map.float() * pixels, output_size)
    mean = pooled.mean(dim=(-2, -1), keepdim=True)
    scale = target_sum.float().reshape(-1, 1, 1, 1)
    return torch.where(mean > 1e-12, pooled * (scale / mean.clamp_min(1e-12)),
                       torch.zeros_like(pooled))


def _distance_grid(stats, cfg, action_grid):
    mass_map = stats["dab_mass_distance_map"]
    mass_sum = mass_map.flatten(1).sum(1)
    distance = _pool_error_map(mass_map, mass_sum, action_grid)
    local_map = stats.get("dab_spatial_error_map")
    if local_map is not None:
        local_sum = local_map.flatten(1).sum(1)
        local = _pool_error_map(local_map, local_sum, action_grid)
        distance = distance + cfg.policy_dab_spatial_weight * local
    style_map = stats.get("color_style_error_map")
    if style_map is not None:
        distance = distance + cfg.policy_color_style_weight * _pool_error_map(
            style_map, style_map.flatten(1).sum(1), action_grid
        )
    return distance


def _counterfactual_spatial_advantage(full, counterfactual, cfg, action_grid, *, full_distance=None):
    """Approximate per-action-cell credit from already-rendered endpoints.

    For regional-mass reward, each endpoint map decomposes the same additive
    mass and local distance used by the scalar reward. The transform below
    makes the mean cell advantage exactly equal the scalar reward difference.
    This is a spatial credit approximation; it is not a cell-wise causal effect.
    """
    full_reward = full["reward"]
    counter_reward = counterfactual["reward"]
    if "dab_mass_distance_map" not in full or "dab_mass_distance_map" not in counterfactual:
        scalar = full_reward - counter_reward
        return scalar[:, None, None, None].expand(-1, 1, *action_grid)

    if full_distance is None:
        full_distance = _distance_grid(full, cfg, action_grid)
    counter_distance = _distance_grid(counterfactual, cfg, action_grid)
    return (counter_distance - full_distance) * (
        full_reward * counter_reward
    )[:, None, None, None]


def _balanced_error(error, active, area):
    positive_area = area * active
    negative_area = area * ~active
    positive = (error * positive_area).flatten(1).sum(1) / positive_area.flatten(1).sum(1).clamp_min(1e-8)
    negative = (error * negative_area).flatten(1).sum(1) / negative_area.flatten(1).sum(1).clamp_min(1e-8)
    has_positive = active.flatten(1).any(1)
    has_negative = (~active).flatten(1).any(1)
    return torch.where(has_positive & has_negative, 0.5 * (positive + negative),
                       torch.where(has_positive, positive, negative))


def _support_scores(estimated, prepared):
    """The fine quality weight needs only support, not another mass reward."""
    thresholds, pool, valid, target_fractions, _, active_windows = prepared[:6]
    fractions = pool(torch.sigmoid((estimated - thresholds) / 0.05))
    return [(1 - _balanced_error((predicted - target).abs(), active, area)).clamp(0, 1)
            for predicted, target, active, area in zip(fractions, target_fractions, active_windows, valid)]


def _depth_scores(generated, reference, dab, prepared, cfg):
    depth, spatial, style, fine, mask = prepared
    distance, contour, pooled = endpoint_errors(dab, spatial, depth, return_pooled=True)
    color, _ = color_style_error(generated, style)
    support_dab = pooled if spatial.metric in {"od_contour_area", "od_universal"} else dab
    support = torch.stack(_support_scores(support_dab, fine)).mean(0)
    white = paired_tissue_white_fraction(generated, reference, cfg, tissue_mask=mask)
    # The quality surrogate bounds a proposal. It is never added to depth.
    penalty = cfg.policy_dab_spatial_weight * contour + cfg.policy_color_style_weight * color
    return {"reward": (1 + distance).reciprocal(), "depth_distance": distance,
            "quality_reward": support * (1 - white) / (1 + penalty),
            "support_score": support, "white_fraction": white,
            "contour_error": contour, "color_style_error": color}


def _paired_expression_reward(model, generated, reference, marker, *, prepared=None, he=None,
                              estimated_dab=None, components=False, return_credit_maps=False):
    cfg = model.cfg
    estimated = rgb_to_dab(generated, cfg) if estimated_dab is None else estimated_dab
    if prepared is None:
        prepared = reward_reference(reference, cfg, marker, he=he)
    if cfg.policy_reward_mode == "local_depth":
        if return_credit_maps:
            raise ValueError("Local depth uses joint step credit, not cell credit maps")
        scores = _depth_scores(generated, reference, estimated, prepared, cfg)
        return scores if components else scores["reward"]
    thresholds, pool, valid, _, target_amounts, active_windows = prepared[:6]
    style = prepared[6] if len(prepared) == 8 else None
    spatial = prepared[-1]
    # Include empty/background windows so extra DAB outside tissue is penalized.
    predicted_amounts = pool(estimated)
    mass_mode = cfg.policy_reward_mode == "regional_mass"
    if mass_mode:
        mass_distance, mass_bias = _regional_mass_statistics(
            predicted_amounts, target_amounts, valid, thresholds,
            cfg.policy_mass_balance, cfg.policy_underestimate_weight,
        )
        distance = mass_distance
        local_error_map = None
        if spatial is not None:
            local_error_map = (spatial_dab_error_map(estimated, spatial)
                               if return_credit_maps else None)
            local_error = (local_error_map.flatten(1).sum(1) if local_error_map is not None
                           else spatial_dab_error(estimated, spatial))
            distance = distance + cfg.policy_dab_spatial_weight * local_error
        style_error, style_map = None, None
        if style is not None and cfg.policy_color_style_weight:
            style_error, style_map = color_style_error(generated, style)
            distance = distance + cfg.policy_color_style_weight * style_error
        mass_reward = (1 + distance).reciprocal()
        mass_distance_map = None
        if return_credit_maps:
            mass_distance_map = _regional_mass_distance_map(
                predicted_amounts, target_amounts, valid, thresholds, cfg.reward_region,
                estimated.shape[-2:], cfg.policy_mass_balance, cfg.policy_underestimate_weight,
            )
        if not components:
            if return_credit_maps:
                result = {"reward": mass_reward, "dab_mass_distance_map": mass_distance_map}
                if spatial is not None:
                    result["dab_spatial_error_map"] = local_error_map
                if style_map is not None:
                    result["color_style_error"] = style_error
                    result["color_style_error_map"] = style_map
                return result
            return mass_reward
    support_scores = _support_scores(estimated, prepared)
    scores, amount_scores = [], []
    for support_score, predicted_amount, target_amount, active, area in zip(
        support_scores, predicted_amounts, target_amounts, active_windows, valid
    ):
        amount_error = _balanced_error((predicted_amount - target_amount).abs(), active, area)
        amount_score = torch.exp(-amount_error / thresholds.flatten(1)[:, 0].clamp_min(1e-6))
        weight = cfg.intensity_weight
        scores.append(((1 - weight) * support_score + weight * amount_score).clamp(0, 1))
        if components:
            amount_scores.append(amount_score)
    reward = torch.stack(scores).mean(0)
    if not components:
        return reward
    result = {"reward": reward,
              "support_score": torch.stack(support_scores).mean(0),
              "amount_score": torch.stack(amount_scores).mean(0)}
    if mass_mode:
        result["reward"] = mass_reward
        result["dab_mean_signed_error"] = mass_bias
        result["dab_mass_distance"] = mass_distance
        if style_error is not None:
            result["color_style_error"] = style_error
            if return_credit_maps:
                result["color_style_error_map"] = style_map
        if return_credit_maps:
            result["dab_mass_distance_map"] = mass_distance_map
        if spatial is not None:
            result["dab_spatial_error"] = local_error
            if return_credit_maps:
                result["dab_spatial_error_map"] = local_error_map
    return result


def paired_expression_reward(model, generated, reference, marker, *, prepared=None, he=None,
                             estimated_dab=None):
    """Configured regional DAB reward from paired IHC.

    Coarse regional pooling reduces sensitivity to local serial-section shifts;
    it does not establish exact cell-wise correspondence or correct large warps.
    """
    return _paired_expression_reward(model, generated, reference, marker, prepared=prepared, he=he,
                                     estimated_dab=estimated_dab)


def paired_expression_reward_with_credit(model, generated, reference, marker, *, prepared=None, he=None,
                                          estimated_dab=None):
    """Return the regional-mass reward and its additive endpoint error maps."""
    if model.cfg.policy_reward_mode != "regional_mass":
        raise ValueError("Spatial endpoint credit maps require regional_mass reward")
    return _paired_expression_reward(model, generated, reference, marker, prepared=prepared, he=he,
                                     estimated_dab=estimated_dab, return_credit_maps=True)


def paired_expression_reward_components(model, generated, reference, marker, *, prepared=None, he=None,
                                        estimated_dab=None, return_credit_maps=False):
    """Return the training reward and regional support/amount diagnostics."""
    return _paired_expression_reward(model, generated, reference, marker, prepared=prepared, he=he,
                                     estimated_dab=estimated_dab, components=True,
                                     return_credit_maps=return_credit_maps)


def reference_tissue_mask(reference, cfg):
    """Compute the paired reference tissue mask once for reuse across rollouts."""
    if reference.ndim != 4 or reference.shape[1] != 3:
        raise ValueError("Tissue mask expects BCHW RGB reference images")
    with torch.autocast(reference.device.type, enabled=False):
        ref_rgb = ((reference.float() + 1) / 2).clamp(0, 1)
        ref_od = -torch.log((ref_rgb * 255 + 1) / 256)
        return ref_od.amax(dim=1, keepdim=True) >= cfg.tissue_od


def paired_tissue_white_fraction(generated, reference, cfg, *, tissue_mask=None):
    """Measure the inference PNG white boundary on reference-tissue pixels."""
    if generated.shape != reference.shape or generated.ndim != 4 or generated.shape[1] != 3:
        raise ValueError("White-clipping gate expects paired BCHW RGB images")
    if tissue_mask is None:
        tissue_mask = reference_tissue_mask(reference, cfg)
    elif tissue_mask.shape != generated[:, :1].shape or tissue_mask.device != generated.device:
        raise ValueError("Precomputed tissue mask must match the paired image batch and device")
    with torch.autocast(generated.device.type, enabled=False):
        pred_u8 = ((generated.float().clamp(-1, 1) + 1) * 127.5).round()
        white = (pred_u8 >= 255).any(dim=1, keepdim=True)
        numerator = (white & tissue_mask).flatten(1).sum(1).float()
        denominator = tissue_mask.flatten(1).sum(1).clamp_min(1).float()
        return numerator / denominator


def soft_quality_weight(support, white, baseline_support, baseline_white):
    """Continuously downweight localization/clipping regressions without rejecting actions."""
    support_regression = (baseline_support - support).clamp_min(0)
    white_regression = (white - baseline_white).clamp_min(0)
    # Both terms are dimensionless fractions in [0, 1]. Use their per-sample
    # absolute sum so the weight does not depend on batch composition (or
    # collapse to exp(-1) for every positive penalty at batch size one).
    penalty = (support_regression + white_regression).detach()
    # Keep every action in the objective, including severe regressions.
    return torch.exp(-penalty).clamp_min(1e-3)


@torch.no_grad()
def policy_mean_diagnostics(model, policy, he, reference, marker, noise, *, paired_targets=None):
    """Compare deployment and zero actions at the same state on the same batch."""
    if model.cfg.policy_trajectory_mode in {"counterfactual_time", "full_path_counterfactual"}:
        guided, baseline = sample_policy_pair(model, he, marker, noise, policy)
    else:
        times = grid(model, noise)
        state, base, observation = policy_state(model, policy, he, marker, noise, times)
        action = policy_mean_action(policy, observation, model.cfg)
        guided = finish_action(model, he, marker, times, state, base, action)
        baseline = finish_action(model, he, marker, times, state, base, torch.zeros_like(action))

    cfg = model.cfg
    if paired_targets is None:
        paired_targets = prepare_paired_dab_targets(
            reference, he, marker, cfg, need_spatial=bool(cfg.policy_dab_spatial_weight)
        )
    prepared = reward_reference(reference, cfg, marker, he=he, paired_targets=paired_targets)
    guided_dab, baseline_dab = rgb_to_dab(guided, cfg), rgb_to_dab(baseline, cfg)
    guided_stats = paired_expression_reward_components(
        model, guided, reference, marker, prepared=prepared, estimated_dab=guided_dab
    )
    baseline_stats = paired_expression_reward_components(
        model, baseline, reference, marker, prepared=prepared, estimated_dab=baseline_dab
    )
    if cfg.policy_reward_mode == "local_depth":
        guided_support = guided_stats["support_score"]
        baseline_support = baseline_stats["support_score"]
    else:
        fine = reward_reference(reference, cfg, marker, window=cfg.region,
                                paired_targets=paired_targets)
        guided_support = torch.stack(_support_scores(guided_dab, fine)).mean(0)
        baseline_support = torch.stack(_support_scores(baseline_dab, fine)).mean(0)
    diagnostics = {
        "mean_action_reward": guided_stats["reward"].mean().item(),
        "zero_action_reward": baseline_stats["reward"].mean().item(),
        "mean_minus_zero_reward": (
            guided_stats["reward"] - baseline_stats["reward"]
        ).mean().item(),
        "mean_minus_zero_fine_support_score": (guided_support - baseline_support).mean().item(),
        "mean_vs_zero_rgb01_mae": ((guided.float() - baseline.float()).abs().mean() / 2).item(),
    }
    if cfg.policy_reward_mode == "regional_mass":
        guided_bias = guided_stats["dab_mean_signed_error"]
        baseline_bias = baseline_stats["dab_mean_signed_error"]
        diagnostics.update({
            "mean_action_dab_mean_signed_error": guided_bias.mean().item(),
            "zero_action_dab_mean_signed_error": baseline_bias.mean().item(),
            "mean_action_dab_mean_abs_error": guided_bias.abs().mean().item(),
            "zero_action_dab_mean_abs_error": baseline_bias.abs().mean().item(),
        })
        if cfg.policy_dab_spatial_weight:
            diagnostics.update({
                "mean_action_dab_spatial_error": guided_stats["dab_spatial_error"].mean().item(),
                "zero_action_dab_spatial_error": baseline_stats["dab_spatial_error"].mean().item(),
            })
    if cfg.policy_reward_mode == "local_depth":
        for key in ("depth_distance", "quality_reward", "white_fraction", "contour_error",
                    "color_style_error"):
            diagnostics["mean_action_" + key] = guided_stats[key].mean().item()
            diagnostics["zero_action_" + key] = baseline_stats[key].mean().item()
        for name, dab in (("mean", guided_dab), ("zero", baseline_dab)):
            bias = (dab - paired_targets.reference_dab).flatten(1).mean(1)
            diagnostics[name + "_action_dab_mean_signed_error"] = bias.mean().item()
            diagnostics[name + "_action_dab_mean_abs_error"] = bias.abs().mean().item()
    return diagnostics


def collect(model, policy, he, reference, marker, *, direct=False, paired_targets=None):
    if model.cfg.policy_trajectory_mode == "full_path_counterfactual":
        if direct:
            raise ValueError("full_path_counterfactual currently uses the PPO objective")
        return sample_full_path_counterfactual(
            model, policy, he, marker, torch.randn_like(he), reference,
            paired_targets=paired_targets,
        )
    if model.cfg.policy_trajectory_mode == "counterfactual_time":
        if direct:
            raise ValueError("counterfactual_time currently uses the PPO objective")
        return sample_counterfactual_step(model, policy, he, marker, torch.randn_like(he), reference,
                                          paired_targets=paired_targets)
    cfg = model.cfg
    noise = torch.randn_like(he)
    times = grid(model, noise)
    state, base, observation = policy_state(model, policy, he, marker, noise, times)
    mean = policy_mean_action(policy, observation, cfg)
    dist = action_distribution(mean, cfg.action_std)
    actions = dist.rsample((cfg.trajectory_candidates,)) if direct else dist.sample((cfg.trajectory_candidates,))
    log_prob = dist.log_prob(actions)
    prepared = reward_reference(reference, cfg, marker, he=he, paired_targets=paired_targets)
    rewards = []
    for action in actions:
        rgb = finish_action(model, he, marker, times, state, base, action)
        rewards.append(paired_expression_reward(model, rgb, reference, marker, prepared=prepared))
    return observation, mean, actions, log_prob, torch.stack(rewards)


def action_kl(policy, observation, old_mean, cfg):
    with torch.no_grad():
        delta = policy_mean_action(policy, observation, cfg).float() - old_mean
        joint = (delta.square() / (2 * cfg.action_std ** 2)).flatten(1).sum(1)
        return joint.amax() if cfg.policy_kl_scope == "rollout_max" else joint.mean()


def _bounded_policy_step(policy, optimizer, observation, old_mean, cfg, *, accept=None, redirect=None):
    """Limit the configured joint Gaussian KL statistic to the rollout policy when configured.

    Adam proposes one update. Backtracking scales that parameter displacement
    and keeps the proposed Adam moments for an accepted step. A failed search
    restores both parameters and optimizer state.
    """
    target = cfg.policy_target_kl
    if target is None:
        if accept is not None or redirect is not None:
            raise ValueError("A constrained proposal requires a KL target")
        optimizer.step()
        kl = action_kl(policy, observation, old_mean, cfg)
        if not torch.isfinite(kl):
            raise FloatingPointError("Nonfinite policy KL after PPO update")
        return kl, float(kl), 1.0, True

    parameters = list(policy.parameters())
    before = [p.detach().clone() for p in parameters]
    # Lightweight state snapshot avoids slow Python copy.deepcopy on every pass.
    optimizer_state_before = {
        param: {
            k: (v.detach().clone() if isinstance(v, torch.Tensor) else copy.copy(v))
            for k, v in state.items()
        }
        for param, state in optimizer.state.items()
    }

    @torch.no_grad()
    def restore():
        for p, old in zip(parameters, before):
            p.copy_(old)
        optimizer.state.clear()
        for param, state in optimizer_state_before.items():
            optimizer.state[param] = {
                k: (v.detach().clone() if isinstance(v, torch.Tensor) else copy.copy(v))
                for k, v in state.items()
            }

    try:
        optimizer.step()
        if redirect is not None:
            redirect(parameters, before)
        proposal = action_kl(policy, observation, old_mean, cfg)
        if not torch.isfinite(proposal):
            raise FloatingPointError("Nonfinite proposed policy KL")
        proposed_kl = float(proposal)
        if proposed_kl <= target and (accept is None or accept()):
            return proposal, proposed_kl, 1.0, True
        delta = [p.detach().clone() - old for p, old in zip(parameters, before)]
        scale = min(0.8, 0.9 * math.sqrt(target / proposed_kl)) if proposed_kl else 0.8
        with torch.no_grad():
            for _ in range(12):
                for p, old, change in zip(parameters, before, delta):
                    p.copy_(old + scale * change)
                kl = action_kl(policy, observation, old_mean, cfg)
                if torch.isfinite(kl) and float(kl) <= target and (accept is None or accept()):
                    return kl, proposed_kl, scale, True
                scale *= 0.5
        restore()
        return action_kl(policy, observation, old_mean, cfg), proposed_kl, 0.0, False
    except Exception:
        restore()
        raise


def _record_kl_step(stats, kl, proposed_kl, scale, accepted, *, surrogate_rejected=False):
    stats["kl"] = float(kl)
    stats["policy_proposed_kl"] = max(stats.get("policy_proposed_kl", 0.0), proposed_kl)
    stats["policy_step_scale"] = min(stats.get("policy_step_scale", 1.0), scale)
    stats["kl_rejected_passes"] += int(not accepted and not surrogate_rejected)
    stats["accepted"] += int(accepted)


def reward_group_stats(rewards, cfg, baseline_reward=None):
    """Summarize within-state candidate rewards and flag near-ties."""
    if rewards.ndim != 2 or rewards.shape[0] < 2:
        raise ValueError("Policy updates require at least two candidate rewards per sample")
    if not torch.isfinite(rewards).all():
        raise FloatingPointError("Nonfinite trajectory reward")
    comparison = rewards if baseline_reward is None else torch.cat((rewards, baseline_reward.unsqueeze(0)), dim=0)
    if baseline_reward is not None and baseline_reward.shape != rewards.shape[1:]:
        raise ValueError("Counterfactual baseline reward must have one value per image")
    if not torch.isfinite(comparison).all():
        raise FloatingPointError("Nonfinite counterfactual baseline reward")
    spread = comparison.amax(dim=0) - comparison.amin(dim=0)
    informative = spread >= cfg.min_reward_spread
    best = comparison == comparison.amax(dim=0, keepdim=True)
    wins = best.float() / best.sum(dim=0, keepdim=True).clamp_min(1)
    stats = {
        "reward": rewards.mean().item(),
        "spread": spread.mean().item(),
        "spread_median": spread.median().item(),
        "signal_fraction": informative.float().mean().item(),
        "candidate0_win_rate": wins[0].mean().item(),
    }
    if baseline_reward is not None:
        stats["zero_action_reward"] = baseline_reward.mean().item()
        stats["candidate_beats_zero_fraction"] = (rewards > baseline_reward.unsqueeze(0)).float().mean().item()
    return informative, stats


def direct_policy_update(policy, optimizer, experience, cfg, scaler=None):
    observation, old_mean, _, _, rewards = experience
    _, stats = reward_group_stats(rewards, cfg)
    stats.update({"accepted": 0, "policy_loss": 0.0, "kl": 0.0})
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
    accepted = bool(not overflow and torch.isfinite(kl))
    if not torch.isfinite(kl):
        raise FloatingPointError("Nonfinite policy KL after direct policy update")
    stats.update({"accepted": int(accepted), "policy_loss": loss.item(), "kl": kl.item(),
                  "policy_amp_overflow": int(overflow)})
    return stats


def policy_update(policy, optimizer, experience, cfg, passes=2):
    if cfg.policy_reward_mode == "local_depth":
        return _depth_policy_update(policy, optimizer, experience, cfg, passes)
    if cfg.policy_trajectory_mode == "full_path_counterfactual":
        return _full_path_counterfactual_policy_update(policy, optimizer, experience, cfg, passes)
    observation, old_mean, actions, old_log_prob, rewards = experience[:5]
    baseline_reward = experience[5] if len(experience) > 5 else None
    sampled_step = experience[6] if len(experience) > 6 else None
    quality_weights = experience[7] if len(experience) > 7 else None
    informative, stats = reward_group_stats(rewards, cfg, baseline_reward)
    stats.update({"accepted": 0, "policy_loss": 0.0, "kl": 0.0, "kl_rejected_passes": 0})
    stats["groups_with_any_signal"] = int(informative.sum().item())
    if sampled_step is not None:
        stats["sampled_action_step"] = int(sampled_step)
    if quality_weights is not None:
        if quality_weights.shape != rewards.shape or not torch.isfinite(quality_weights).all():
            raise ValueError("Soft PPO quality weights must match the reward shape and be finite")
        if (quality_weights <= 0).any() or (quality_weights > 1).any():
            raise ValueError("Soft PPO quality weights must lie in (0, 1]")
        stats["mean_soft_quality_weight"] = float(quality_weights.mean())
    # Group-standardize candidate returns and use a continuous signal weight.
    # No group is removed: near-ties contribute proportionally less.
    comparison = rewards if baseline_reward is None else torch.cat((rewards, baseline_reward.unsqueeze(0)), dim=0)
    spread = comparison.amax(dim=0) - comparison.amin(dim=0)
    # Rank candidates against one another. The no-op contributes to confidence
    # that the batch differs, but cannot make uniformly tied actions look
    # directionally distinct.
    advantage = rewards - rewards.mean(dim=0, keepdim=True)
    group_std = comparison.std(dim=0, unbiased=False).clamp_min(cfg.min_reward_spread)
    advantage = (advantage / group_std.unsqueeze(0)).clamp(-1, 1)
    signal_weight = spread / (spread + cfg.min_reward_spread)
    sample_weights = signal_weight.unsqueeze(0).expand_as(advantage)
    if quality_weights is not None:
        sample_weights = sample_weights * quality_weights
    for _ in range(passes):
        optimizer.zero_grad(set_to_none=True)
        dist = action_distribution(policy_mean_action(policy, observation, cfg), cfg.action_std)
        ratio = (dist.log_prob(actions) - old_log_prob).clamp(-30, 30).exp()
        surrogate = torch.minimum(
            ratio * advantage,
            ratio.clamp(1 - cfg.ppo_clip, 1 + cfg.ppo_clip) * advantage,
        )
        loss = -(surrogate * sample_weights).mean()
        if not torch.isfinite(loss):
            raise FloatingPointError("Nonfinite trajectory policy loss")
        loss.backward()
        torch.nn.utils.clip_grad_norm_(policy.parameters(), 1.0, error_if_nonfinite=True)
        kl, proposed, scale, accepted = _bounded_policy_step(
            policy, optimizer, observation, old_mean.detach(), cfg
        )
        stats["policy_loss"] = loss.item()
        _record_kl_step(stats, kl, proposed, scale, accepted)
    return stats


def _depth_policy_update(policy, optimizer, rollout, cfg, passes):
    """Improve depth subject to a sampled quality surrogate and all-state KL."""
    if not isinstance(rollout, DepthRollout):
        raise ValueError("Expected a joint local depth rollout")
    steps = rollout.steps
    da, qa = rollout.depth_advantage.detach(), rollout.quality_advantage.detach()
    obs, means = rollout.observations.detach(), rollout.means.detach()
    paired = cfg.policy_counterfactual_sampling == "paired_last"
    count = {"all": cfg.ode_steps, "paired_last": 2, "uniform": 1}[cfg.policy_counterfactual_sampling]
    if (len(steps) != count or len(set(steps)) != count or not set(steps) <= set(range(cfg.ode_steps))
            or obs.ndim != 5 or obs.shape[0] != cfg.ode_steps or means.ndim != 5
            or means.shape[:3] != (cfg.ode_steps, obs.shape[1], 1)
            or rollout.actions.shape != (count, *means.shape[1:])
            or da.shape != (count, obs.shape[1]) or qa.shape != da.shape
            or rollout.reward.shape != (obs.shape[1],)):
        raise ValueError("Inconsistent local depth rollout geometry")
    if not all(torch.isfinite(x).all() for x in (da, qa, rollout.reward, rollout.actions, obs, means)):
        raise FloatingPointError("Nonfinite local depth rollout")
    kl_obs, kl_means = obs.flatten(0, 1), means.flatten(0, 1)
    selected = obs[list(steps)].flatten(0, 1)
    previous = means[list(steps)].flatten(0, 1)
    actions = rollout.actions.flatten(0, 1)
    informative = da.abs() >= cfg.min_reward_spread
    stats = {
        "reward": rollout.reward.mean().item(), "counterfactual_loo_advantage": da.mean().item(),
        "counterfactual_loo_advantage_abs": da.abs().mean().item(),
        "signal_fraction": informative.float().mean().item(),
        "groups_with_any_signal": int(informative.any(0).sum()),
        "kl_observation_count": len(kl_obs), "kl": 0., "kl_rejected_passes": 0,
        "accepted": 0, "surrogate_rejected_passes": 0, "quality_conflict": 0,
        "policy_loss": -da.mean().item(), "policy_quality_surrogate_loss": -qa.mean().item(),
    }
    if paired:
        stats.update({"sampled_counterfactual_step": steps[0], "paired_final_step": steps[1],
                      "paired_sign_conflicts": int(((da * qa) < 0).sum()),
                      "redirected_proposals": 0})
        da, qa = pair_credit(da, steps), pair_credit(qa, steps)
        stats["counterfactual_loo_advantage"] = da.mean().item()
        stats["counterfactual_loo_advantage_abs"] = da.abs().mean().item()
        stats["policy_loss"] = stats["depth_loss_before"] = -stats["counterfactual_loo_advantage"]
        stats["policy_quality_surrogate_loss"] = stats["quality_loss_before"] = -qa.mean().item()
    elif count == 1:
        stats["sampled_counterfactual_step"] = steps[0]
    optimizer.zero_grad(set_to_none=True)
    # A single ratio cannot strictly improve one score while preserving an
    # opposing one. Avoid moving Adam moments or doing a futile line search.
    if da.numel() == 1 and ((da > 0) & (qa < 0) | (da < 0) & (qa > 0)).item():
        stats["quality_conflict"] = 1
        return stats
    if not da.any():
        return stats

    def losses():
        mean = policy_mean_action(policy, selected, cfg)
        return joint_surrogates(mean, previous, actions, da, qa, cfg)

    quality_limit = -qa.mean()
    quality_slack = cfg.policy_quality_tolerance * (1.0 + qa.abs().mean().detach()) if cfg.policy_quality_tolerance > 0 else 0.0
    for _ in range(passes):
        optimizer.zero_grad(set_to_none=True)
        loss, quality_loss = losses()
        if not (torch.isfinite(loss) & torch.isfinite(quality_loss)):
            raise FloatingPointError("Nonfinite depth or quality surrogate")
        redirect = None
        use_pre_step = cfg.policy_projection_mode == "pre_step"
        if paired or use_pre_step:
            params = tuple(policy.parameters())
            quality_grad = torch.autograd.grad(quality_loss, params, retain_graph=True)
        loss.backward()
        if use_pre_step:
            margin = 0.05 if cfg.policy_quality_tolerance > 0 else 0.0
            projected = project_conflicting_gradient(params, quality_grad, margin=margin)
            if paired:
                stats["redirected_proposals"] += int(projected)
        norm = torch.nn.utils.clip_grad_norm_(policy.parameters(), 1., error_if_nonfinite=True)
        if not norm:
            break
        if paired and not use_pre_step:
            depth_grad = tuple(p.grad.detach().clone() for p in params)

            def redirect(parameters, before):
                changed = redirect_policy_proposal(parameters, before, depth_grad, quality_grad)
                stats["redirected_proposals"] += int(changed)
        checked = False

        @torch.no_grad()
        def acceptable():
            nonlocal checked
            checked = True
            depth, quality = losses()
            if (torch.isfinite(depth) & torch.isfinite(quality)
                    & (depth < loss.detach()) & (quality <= quality_limit + quality_slack)).item():
                stats["policy_loss"] = depth.item()
                stats["policy_quality_surrogate_loss"] = quality.item()
                return True
            return False

        kl, proposed, scale, accepted = _bounded_policy_step(
            policy, optimizer, kl_obs, kl_means, cfg, accept=acceptable, redirect=redirect
        )
        _record_kl_step(stats, kl, proposed, scale, accepted, surrogate_rejected=checked and not accepted)
        if not accepted:
            stats["surrogate_rejected_passes"] += int(checked)
            break
    return stats


def _full_path_counterfactual_policy_update(policy, optimizer, experience, cfg, passes):
    observations, old_means, actions, old_log_prob, advantages, baselines, quality_weights = experience[:7]
    sample = experience[7] if len(experience) == 8 else None
    if len(experience) not in (7, 8):
        raise ValueError("Invalid full-path PPO experience")
    if sample is not None:
        if (not isinstance(sample, CounterfactualSample)
                or cfg.policy_counterfactual_sampling == "all"
                or sample.steps != cfg.ode_steps or not 0 <= sample.step < sample.steps
                or not math.isfinite(sample.probability) or not 0 < sample.probability <= 1):
            raise ValueError("Invalid counterfactual sampling metadata")
    elif cfg.policy_counterfactual_sampling != "all":
        raise ValueError("Sampled PPO requires sampling metadata")
    if sample is not None and sample.approximate:
        if (cfg.policy_counterfactual_estimator != "frozen_flow_cv"
                or not math.isfinite(sample.exact_probability)
                or not 0 < sample.exact_probability < 1
                or (sample.exact_advantage is None) != (sample.exact_quality is None)):
            raise ValueError("Invalid sensitivity correction metadata")
    expected_steps = cfg.ode_steps if sample is None else 1
    if (observations.ndim != 5 or observations.shape[0] != expected_steps
            or old_means.shape[:2] != observations.shape[:2]
            or actions.shape[:2] != observations.shape[:2]
            or old_log_prob.shape != actions.shape
            or advantages.ndim != 5
            or advantages.shape[:2] != observations.shape[:2]
            or advantages.shape[2] != 1
            or advantages.shape[-2:] != actions.shape[-2:]
            or baselines.shape != observations.shape[:2]
            or quality_weights.shape != observations.shape[:2]):
        raise ValueError("Full-path PPO experience must have matching [steps, batch, ...] tensors")
    if not torch.isfinite(advantages).all() or not torch.isfinite(baselines).all():
        raise FloatingPointError("Nonfinite leave-one-step-out return")
    if (not torch.isfinite(quality_weights).all()
            or (quality_weights <= 0).any() or (quality_weights > 1).any()):
        raise ValueError("Full-path soft quality weights must match advantages and lie in (0, 1]")
    signal_weights = advantages.abs() / (advantages.abs() + cfg.min_reward_spread)
    if cfg.policy_reward_mode == "regional_mass":
        # Regional-mass maps are additive and their mean equals the scalar
        # reward difference; preserve that scale rather than normalizing each
        # image's strongest cell to unit magnitude.
        weighted_advantages = advantages
    else:
        scale = advantages.abs().amax(dim=(0, 2, 3, 4), keepdim=True).clamp_min(1e-8)
        weighted_advantages = (advantages / scale).clamp(-1, 1)
    sample_weights = signal_weights * quality_weights[:, :, None, None, None]
    absolute_advantages = advantages.abs()
    informative = absolute_advantages >= cfg.min_reward_spread
    informative_by_image = informative.flatten(2).any(-1)
    # Fetch logging-only scalars together to avoid a CUDA synchronization per
    # field. These reductions do not participate in the PPO objective.
    summaries = torch.stack((
        baselines.mean(), absolute_advantages.mean(), absolute_advantages.median(),
        informative.float().mean(), informative_by_image.any(dim=0).sum().float(),
        (advantages.mean(dim=(2, 3, 4)) > 0).float().mean(),
        advantages.mean(dim=(2, 3, 4)).mean(), absolute_advantages.mean(),
        (advantages > 0).float().mean(), absolute_advantages.mean(),
        quality_weights.mean(),
    )).detach().cpu().tolist()
    names = ("reward", "spread", "spread_median", "signal_fraction",
             "groups_with_any_signal", "candidate0_win_rate",
             "counterfactual_loo_advantage", "counterfactual_loo_advantage_abs",
             "spatial_advantage_positive_fraction", "spatial_advantage_abs_mean",
             "mean_soft_quality_weight")
    stats = dict(zip(names, summaries))
    stats["groups_with_any_signal"] = int(stats["groups_with_any_signal"])
    stats.update({"accepted": 0, "policy_loss": 0.0, "kl": 0.0, "kl_rejected_passes": 0})
    importance = 1.0 if sample is None else 1.0 / (sample.steps * sample.probability)
    if sample is not None:
        stats.update({"sampled_counterfactual_step": sample.step,
                      "counterfactual_sampling_probability": sample.probability,
                      "counterfactual_importance_weight": importance})
    flat_obs = observations.reshape(-1, *observations.shape[2:])
    flat_means = old_means.reshape(-1, *old_means.shape[2:]).detach()
    kl_obs, kl_means = flat_obs, flat_means
    if cfg.policy_kl_scope == "rollout_max":
        if sample is not None:
            kl_obs, kl_means = sample.kl_observations, sample.kl_means
            count = cfg.ode_steps * observations.shape[1]
            if (kl_obs is None or kl_means is None
                    or kl_obs.shape != (count, *flat_obs.shape[1:])
                    or kl_means.shape != (count, *flat_means.shape[1:])):
                raise ValueError("Missing full rollout KL observations or means")
        stats["kl_observation_count"] = kl_obs.shape[0]
    flat_actions = actions.reshape(-1, *actions.shape[2:])
    flat_log_prob = old_log_prob.reshape(-1, *old_log_prob.shape[2:])
    flat_advantages = weighted_advantages.reshape(-1, *weighted_advantages.shape[2:])
    flat_weights = sample_weights.reshape(-1, *sample_weights.shape[2:])
    exact_advantages, exact_weights = None, None
    if sample is not None and sample.approximate:
        stats["sensitivity_approximate"] = 1
        stats["sensitivity_exact_sampled"] = int(sample.exact_advantage is not None)
        if sample.exact_advantage is not None:
            exact_advantages = sample.exact_advantage
            quality = sample.exact_quality
            if (exact_advantages.shape != flat_advantages.shape
                    or quality.shape != quality_weights.shape[1:]
                    or not torch.isfinite(exact_advantages).all()
                    or not torch.isfinite(quality).all()
                    or (quality <= 0).any() or (quality > 1).any()):
                raise ValueError("Invalid exact sensitivity correction tensors")
            exact_weights = (exact_advantages.abs() / (exact_advantages.abs() + cfg.min_reward_spread)
                             * quality[:, None, None, None])
            stats["sensitivity_advantage_mae"] = (exact_advantages - flat_advantages).abs().mean().item()

    def surrogate_loss(ratio, advantage, weights):
        surrogate = torch.minimum(
            ratio * advantage,
            ratio.clamp(1 - cfg.ppo_clip, 1 + cfg.ppo_clip) * advantage,
        )
        return -(surrogate * weights).mean()

    for _ in range(passes):
        optimizer.zero_grad(set_to_none=True)
        mean = policy_mean_action(policy, flat_obs, cfg)
        dist = Normal(mean.float(), cfg.action_std)
        ratio = (dist.log_prob(flat_actions) - flat_log_prob).clamp(-30, 30).exp()
        loss = surrogate_loss(ratio, flat_advantages, flat_weights)
        if sample is not None and sample.approximate and exact_advantages is not None:
            # Correct the clipped surrogate, including its own sign-dependent
            # clipping and quality weights. Correcting raw advantages first
            # would generally change the expected PPO objective.
            exact_loss = surrogate_loss(ratio, exact_advantages, exact_weights)
            loss = loss + (exact_loss - loss) / sample.exact_probability
        loss = loss * importance
        if not torch.isfinite(loss):
            raise FloatingPointError("Nonfinite leave-one-step-out PPO loss")
        loss.backward()
        torch.nn.utils.clip_grad_norm_(policy.parameters(), 1.0, error_if_nonfinite=True)
        kl, proposed, scale, accepted = _bounded_policy_step(
            policy, optimizer, kl_obs, kl_means, cfg
        )
        stats["policy_loss"] = loss.item()
        _record_kl_step(stats, kl, proposed, scale, accepted)
    if sample is not None:
        _record_counterfactual_moment(policy, sample, actions, old_means, weighted_advantages,
                                      sample_weights, cfg)
    return stats


def rgb_to_dab(image, cfg, *, inward_gradient=False):
    with torch.autocast(image.device.type, enabled=False):
        return _rgb_to_dab_fp32(image, cfg, inward_gradient=inward_gradient)


def _rgb_to_dab_fp32(image, cfg, *, inward_gradient=False):
    rgb = ((image.float()+1)/2).clamp(0, 1)
    od = -torch.log((rgb * 255 + 1) / 256)
    h = F.normalize(fixed_like(od, cfg.stain_h), dim=0)
    d = F.normalize(fixed_like(od, cfg.stain_d), dim=0)
    vectors = torch.stack((h, d), dim=1)
    projections = torch.einsum("ji,bjhw->bihw", vectors, od)
    cosine = torch.dot(h, d)
    concentrations = (projections - cosine * projections.flip(1)) / (1 - cosine.square())
    boundary = (concentrations < 0).any(1, keepdim=True)
    candidates = projections.clamp_min(0)
    edge = candidates.argmax(1, keepdim=True)
    signed_dab = concentrations[:, 1:2]
    zero_dab = 0.0
    if inward_gradient and signed_dab.requires_grad:
        # Preserve the NNLS forward result on the H-only edge but allow the
        # endpoint loss to increase a negative DAB coefficient toward zero.
        proxy = clamp_optical_density(signed_dab, math.inf, inward_gradient=True)
        zero_dab = proxy - proxy.detach()
    edge_dab = torch.where(edge == 1, candidates[:, 1:2], zero_dab)
    return torch.where(boundary, edge_dab, signed_dab)

