"""PPO policy optimization, KL-bounded backtracking, and counterfactual step sampling metadata."""

import copy
from dataclasses import dataclass
import math
import sys

import torch
from torch.distributions import Independent, Normal

from .depth_ppo import (
    DepthRollout,
    joint_surrogates,
    pair_credit,
    project_conflicting_gradient,
    redirect_policy_proposal,
)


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


def policy_mean_action(policy, observation, cfg):
    """Return the policy distribution mean in the configured control subspace."""
    mean = policy(observation)
    if cfg.policy_control_space == "dab_only":
        return mean[:, 1:2]
    return mean


def policy_action_channels(cfg):
    """Number of stochastic action channels used by rollout and PPO."""
    return 1 if cfg.policy_control_space == "dab_only" else 3


def action_distribution(mean, std):
    return Independent(Normal(mean.float(), std), reinterpreted_batch_ndims=3)


def counterfactual_probabilities(cfg, second_moments=None):
    """Choose from history only, before observing the current trajectory."""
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
    score = (actions - means) / (cfg.action_std ** 2)
    moment = ((score * advantages * weights).square().mean()).detach().item()
    if not math.isfinite(moment):
        raise FloatingPointError("Nonfinite counterfactual sampling moment")
    history = list(getattr(policy, "counterfactual_second_moments", [1.0] * sample.steps))
    decay = cfg.policy_sampling_ema_decay
    history[sample.step] = decay * history[sample.step] + (1 - decay) * moment
    policy.counterfactual_second_moments = history


def action_kl(policy, observation, old_mean, cfg):
    with torch.no_grad():
        delta = policy_mean_action(policy, observation, cfg).float() - old_mean
        joint = (delta.square() / (2 * cfg.action_std ** 2)).flatten(1).sum(1)
        return joint.amax() if cfg.policy_kl_scope == "rollout_max" else joint.mean()


def _resolve_action_kl():
    # Honor monkeypatching of morphoflow_ihc.trajectory.action_kl in legacy tests.
    traj = sys.modules.get(f"{__package__}.trajectory")
    return getattr(traj, "action_kl", action_kl) if traj is not None else action_kl


def _bounded_policy_step(policy, optimizer, observation, old_mean, cfg, *, accept=None, redirect=None):
    """Limit the configured joint Gaussian KL statistic to the rollout policy when configured."""
    kl_fn = _resolve_action_kl()
    target = cfg.policy_target_kl
    if target is None:
        if accept is not None or redirect is not None:
            raise ValueError("A constrained proposal requires a KL target")
        optimizer.step()
        kl = kl_fn(policy, observation, old_mean, cfg)
        if not torch.isfinite(kl):
            raise FloatingPointError("Nonfinite policy KL after PPO update")
        return kl, float(kl), 1.0, True

    parameters = list(policy.parameters())
    before = [p.detach().clone() for p in parameters]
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
        proposal = kl_fn(policy, observation, old_mean, cfg)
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
                kl = kl_fn(policy, observation, old_mean, cfg)
                if torch.isfinite(kl) and float(kl) <= target and (accept is None or accept()):
                    return kl, proposed_kl, scale, True
                scale *= 0.5
        restore()
        return kl_fn(policy, observation, old_mean, cfg), proposed_kl, 0.0, False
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
    kl_fn = _resolve_action_kl()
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
    kl = kl_fn(policy, observation, old_mean.detach(), cfg)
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
    comparison = rewards if baseline_reward is None else torch.cat((rewards, baseline_reward.unsqueeze(0)), dim=0)
    spread = comparison.amax(dim=0) - comparison.amin(dim=0)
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
    if da.numel() == 1 and ((da > 0) & (qa < 0) | (da < 0) & (qa > 0)).item():
        stats["quality_conflict"] = 1
        return stats
    if not da.any():
        return stats

    def losses():
        mean = policy_mean_action(policy, selected, cfg)
        return joint_surrogates(mean, previous, actions, da, qa, cfg)

    quality_limit = -qa.mean()
    # Strictly relative to the current batch's quality surrogate scale so small
    # advantages never get swallowed by a constant additive slack.
    quality_slack = (
        cfg.policy_quality_tolerance * qa.abs().mean().detach()
        if cfg.policy_quality_tolerance > 0 else 0.0
    )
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
    if cfg.policy_reward_mode in {"regional_mass", "calibration"}:
        weighted_advantages = advantages
    else:
        scale = advantages.abs().amax(dim=(0, 2, 3, 4), keepdim=True).clamp_min(1e-8)
        weighted_advantages = (advantages / scale).clamp(-1, 1)
    sample_weights = signal_weights * quality_weights[:, :, None, None, None]
    absolute_advantages = advantages.abs()
    informative = absolute_advantages >= cfg.min_reward_spread
    informative_by_image = informative.flatten(2).any(-1)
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
