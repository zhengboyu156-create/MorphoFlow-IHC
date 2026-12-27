"""Paired RGB flow rollouts, counterfactual trajectory collection, and expression rewards."""

from dataclasses import replace
import math

import torch
from torch.distributions import Normal
import torch.nn.functional as F
from torchdiffeq import odeint

from .color_style import prepare_color_style, color_style_error
from .depth_ppo import EARLY_PROBABILITIES, DepthRollout, endpoint_errors, prepare_depth
from .fixed import fixed_like
from .morphology import morphology_channels, morphology_weights
from .ppo_update import (
    CounterfactualSample,
    _bounded_policy_step,
    _depth_policy_update,
    _full_path_counterfactual_policy_update,
    _record_counterfactual_moment,
    _record_kl_step,
    action_distribution,
    action_kl,
    counterfactual_probabilities,
    direct_policy_update,
    policy_action_channels,
    policy_mean_action,
    policy_update,
    reward_group_stats,
)
from .spatial_dab import (
    SpatialDABTarget,
    _STRIDE,
    prepare_spatial_dab_target,
    spatial_dab_error,
    spatial_dab_error_map,
)
from .targets import (
    PairedDABTargets,
    _rgb_to_dab_fp32,
    paired_tissue_white_fraction,
    prepare_paired_dab_targets,
    reference_tissue_mask,
    regional_average,
    rgb_to_dab,
)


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
    use_soft_quality = cfg.policy_reward_mode != "calibration"
    if use_soft_quality:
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
        if use_soft_quality:
            baseline_support = torch.stack(_support_scores(counterfactual_dab, fine_prepared)).mean(0)
            baseline_white = paired_tissue_white_fraction(
                counterfactual_rgb, reference, cfg, tissue_mask=tissue_mask
            )
            quality_weight = soft_quality_weight(
                full_support, full_white, baseline_support, baseline_white
            )
        else:
            # calibration already embeds hard positivity, color consistency, and
            # white-clipping inside the scalar reward; avoid double-counting.
            quality_weight = torch.ones_like(full_reward)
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
    if window is None and cfg.policy_reward_mode == "calibration":
        window = cfg.reward_region
        thresholds = fixed_like(target, cfg.markers.values())[marker].view(-1, 1, 1, 1)
        valid = overlapping_average(torch.ones_like(target[:1]), window)
        area = valid[0]
        bins = []
        for mult in (0.5, 1.0, 1.5):
            cut = thresholds * mult
            ref_frac = overlapping_average((target > cut).float(), window)[0] / area
            bins.append((cut, ref_frac, ref_frac > 0.01))
        style = prepare_color_style(reference, cfg.tissue_od, window)
        tissue_mask = (paired_targets.reference_tissue
                       if paired_targets is not None and paired_targets.reference_tissue is not None
                       else reference_tissue_mask(reference, cfg))
        return ("calibration", window, area, bins, style, tissue_mask)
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


def _calibration_scores(generated, reference, dab, prepared, cfg):
    """Non-differentiable multi-threshold H-score, Lab color consistency, and PNG white guard."""
    _, window, area, bins, style, tissue_mask = prepared
    bin_scores = []
    for cut, ref_frac, active in bins:
        pred_frac = overlapping_average((dab > cut).float(), window)[0] / area
        err = _balanced_error((pred_frac - ref_frac).abs(), active, area)
        bin_scores.append((1.0 - err).clamp(0, 1))
    pos_score = torch.stack(bin_scores).mean(0)
    color_err, _ = color_style_error(generated, style)
    color_score = (1.0 + cfg.policy_color_style_weight * color_err).reciprocal()
    white = paired_tissue_white_fraction(generated, reference, cfg, tissue_mask=tissue_mask)
    reward = 0.5 * pos_score + 0.3 * color_score + 0.2 * (1.0 - white)
    return {
        "reward": reward,
        "pos_score": pos_score,
        "color_score": color_score,
        "color_style_error": color_err,
        "white_fraction": white,
        "support_score": pos_score,
    }


def _paired_expression_reward(model, generated, reference, marker, *, prepared=None, he=None,
                              estimated_dab=None, components=False, return_credit_maps=False):
    cfg = model.cfg
    estimated = rgb_to_dab(generated, cfg) if estimated_dab is None else estimated_dab
    if prepared is None:
        prepared = reward_reference(reference, cfg, marker, he=he)
    if cfg.policy_reward_mode == "calibration":
        if return_credit_maps:
            raise ValueError("calibration reward uses low-dimensional scalar credit, not cell maps")
        scores = _calibration_scores(generated, reference, estimated, prepared, cfg)
        return scores if components else scores["reward"]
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
    if cfg.policy_reward_mode in {"local_depth", "calibration"}:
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
    if cfg.policy_reward_mode == "calibration":
        for key in ("pos_score", "color_score", "color_style_error", "white_fraction"):
            diagnostics["mean_action_" + key] = guided_stats[key].mean().item()
            diagnostics["zero_action_" + key] = baseline_stats[key].mean().item()
        for name, dab in (("mean", guided_dab), ("zero", baseline_dab)):
            bias = (dab - paired_targets.reference_dab).flatten(1).mean(1)
            diagnostics[name + "_action_dab_mean_signed_error"] = bias.mean().item()
            diagnostics[name + "_action_dab_mean_abs_error"] = bias.abs().mean().item()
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

