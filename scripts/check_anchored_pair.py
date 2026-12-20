"""Compare gradient handling and all possible step draws on fixed training crops."""
import argparse
from copy import deepcopy
from dataclasses import replace
import json
from pathlib import Path

import torch

from morphoflow_ihc.anchored import anchored_update
from morphoflow_ihc.config import read_config
from morphoflow_ihc.data import IHCCrops
from morphoflow_ihc.depth_ppo import EARLY_PROBABILITIES, joint_surrogates, pair_credit
from morphoflow_ihc.model import StainFlow, VelocityPolicy
from morphoflow_ihc.trajectory import (
    action_kl, paired_expression_reward_components, policy_mean_action, policy_update,
    reward_reference, sample_full_path_counterfactual, sample_rgb,
)


def gradients(model, policy, ref, he, marker):
    params = tuple(model.net.parameters())
    def gradient(loss, retain=False):
        grads = torch.autograd.grad(loss, params, retain_graph=retain)
        return torch.cat([g.flatten() for g in grads]).double()

    cfm, target, diag = model.bridge_loss(ref, he, marker)
    c = gradient(cfm)
    flow, nce, fake = model.losses(ref, he, marker, policy, bridge=(cfm.detach(), target, diag))
    d = gradient(flow, True)
    adv = torch.nn.functional.softplus(-model.critic(fake, marker)).mean()
    a = gradient(nce + adv)
    _, info = anchored_update(c, d, a)
    return {k: float(v) for k, v in info.items()}


def select(full, steps):
    return replace(full, steps=steps, actions=full.actions[list(steps)],
                   depth_advantage=full.depth_advantage[list(steps)],
                   quality_advantage=full.quality_advantage[list(steps)])


def compare(policy, full, cfg, mode, deploy):
    probs = EARLY_PROBABILITIES if mode == "paired_last" else (0.25,) * 4
    rows = []
    for i, probability in enumerate(probs):
        selected = select(full, (i, 3) if mode == "paired_last" else (i,))
        clone = deepcopy(policy)
        opt = torch.optim.AdamW(clone.parameters(), lr=cfg.rl_lr, weight_decay=0)
        stats = policy_update(clone, opt, selected, replace(cfg, policy_counterfactual_sampling=mode))
        with torch.no_grad():
            kl = action_kl(clone, full.observations.flatten(0, 1), full.means.flatten(0, 1), cfg)
            def changes(r):
                means = policy_mean_action(clone, r.observations[list(r.steps)].flatten(0, 1), cfg)
                da, qa = r.depth_advantage, r.quality_advantage
                if len(r.steps) == 2:
                    da, qa = pair_credit(da, r.steps), pair_credit(qa, r.steps)
                losses = joint_surrogates(means, r.means[list(r.steps)].flatten(0, 1),
                                          r.actions.flatten(0, 1), da, qa, cfg)
                return [float(new + a.mean()) for new, a in zip(losses, (da, qa))]
            depth, quality = changes(selected)
            if stats["accepted"] and not (depth < 0 and quality <= 0 and kl <= cfg.policy_target_kl):
                raise AssertionError("Accepted proposal failed sampled constraints")
            rows.append(dict(steps=selected.steps, probability=probability, kl=float(kl),
                             mean_action_reward_delta=deploy(clone),
                             accepted=stats["accepted"], redirected=stats.get("redirected_proposals", 0),
                             sampled_loss_delta=[depth, quality], all_steps_loss_delta=changes(full)))
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", type=Path, required=True)
    parser.add_argument("--count", type=int, default=4)
    args = parser.parse_args()
    cfg = read_config(Path(__file__).parents[1] / "configs/mist_her2_local_depth_balanced_pilot.json")
    data = IHCCrops(args.cache, cfg)
    if not 1 <= args.count <= len(data):
        parser.error("Expected a nonempty subset of the training cache")
    torch.manual_seed(1234)
    model = StainFlow(cfg).eval().requires_grad_(False)
    model.net.requires_grad_(True)
    policy = VelocityPolicy(cfg).eval()
    rows = []
    for i in range(args.count):
        m, ref, he = data[(i, 1234 + i)]
        ref, he = (x[None, :, 192:320, 192:320] for x in (ref, he))
        marker = torch.tensor([m])
        torch.manual_seed(1234 + i)
        row = gradients(model, policy, ref, he, marker)
        torch.manual_seed(1234 + i)
        model.cfg = replace(cfg, policy_counterfactual_sampling="all")
        noise = torch.randn_like(he)
        full = sample_full_path_counterfactual(model, policy, he, marker, noise, ref)
        model.cfg = cfg
        target = reward_reference(ref, cfg, marker, he=he)

        @torch.no_grad()
        def deployment_scores(current):
            rgb = sample_rgb(model, he, marker, noise, current)
            scores = paired_expression_reward_components(model, rgb, ref, marker, prepared=target)
            return torch.stack((scores["reward"], scores["quality_reward"])).flatten()

        base = deployment_scores(policy)
        def deploy(current):
            return (deployment_scores(current) - base).tolist()

        for mode in ("uniform", "paired_last"):
            row[mode] = compare(policy, full, cfg, mode, deploy)
        rows.append(row)
    report = {"cache_sha256": data.fingerprint, "crops": rows}
    for mode in ("uniform", "paired_last"):
        def expectation(fn):
            return sum(r["probability"] * fn(r) for row in rows for r in row[mode]) / len(rows)
        report[mode] = dict(
            mean_action_depth_reward_change=expectation(lambda r: r["mean_action_reward_delta"][0]),
            mean_action_quality_reward_change=expectation(lambda r: r["mean_action_reward_delta"][1]),
            any_accepted=expectation(lambda r: r["accepted"] > 0),
            accepted_passes=expectation(lambda r: r["accepted"]),
            all_steps_depth_improved=expectation(lambda r: r["all_steps_loss_delta"][0] < 0),
            all_steps_quality_worse=expectation(lambda r: r["all_steps_loss_delta"][1] > 0),
        )
    print(json.dumps(report, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
