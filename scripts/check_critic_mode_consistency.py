"""Check PatchGAN train/eval logits on one paired cached sample."""

import argparse
import json
from pathlib import Path
import sys

import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from morphoflow_ihc.data import IHCCrops
from morphoflow_ihc.engine import critic_logistic_loss, open_checkpoint
from morphoflow_ihc.trajectory import sample_rgb


def describe(logits):
    logits = logits.float()
    return {
        "mean": logits.mean().item(),
        "std": logits.std(unbiased=False).item(),
        "min": logits.min().item(),
        "max": logits.max().item(),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--cache", type=Path, required=True)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--index", type=int, default=0)
    parser.add_argument("--crop-seed", type=int, default=20261204)
    parser.add_argument("--noise-seed", type=int, default=24680)
    args = parser.parse_args()

    device = torch.device(args.device)
    model, policy, checkpoint = open_checkpoint(args.checkpoint, device)
    if policy is None:
        parser.error("Checkpoint must include a trained policy")
    dataset = IHCCrops(args.cache, model.cfg, maps_native_size=(1024, 1024))
    marker, reference, he = dataset[(args.index, args.crop_seed)]
    marker = torch.tensor([marker], dtype=torch.long, device=device)
    reference, he = reference.unsqueeze(0).to(device), he.unsqueeze(0).to(device)
    generator = torch.Generator(device=device).manual_seed(args.noise_seed)
    noise = torch.randn(he.shape, generator=generator, device=device)

    model.eval()
    policy.eval()
    with torch.inference_mode():
        generated = sample_rgb(model, he, marker, noise, policy)
        reference = model.critic_reference(reference)

    critic = model.critic
    critic.eval()
    with torch.inference_mode():
        real_eval = critic(reference, marker)
        fake_eval = critic(generated, marker)
    critic.train()
    with torch.inference_mode():
        real_train = critic(reference, marker)
        fake_train = critic(generated, marker)

    mode_gap = max((real_eval - real_train).abs().max().item(),
                   (fake_eval - fake_train).abs().max().item())
    running_buffers = [key for key in critic.state_dict()
                       if key.endswith(("running_mean", "running_var", "num_batches_tracked"))]
    report = {
        "checkpoint_step": checkpoint.get("step"),
        "sample_index": args.index,
        "crop_seed": args.crop_seed,
        "noise_seed": args.noise_seed,
        "real_eval_logits": describe(real_eval),
        "real_train_logits": describe(real_train),
        "fake_eval_logits": describe(fake_eval),
        "fake_train_logits": describe(fake_train),
        "critic_label_smoothing": model.cfg.critic_label_smoothing,
        "critic_train_loss": critic_logistic_loss(
            real_train, fake_train, model.cfg.critic_label_smoothing
        ).item(),
        "generator_adversarial_eval": F.softplus(-fake_eval).mean().item(),
        "generator_adversarial_train": F.softplus(-fake_train).mean().item(),
        "max_train_eval_logit_gap": mode_gap,
        "running_stat_buffers": running_buffers,
    }
    print(json.dumps(report, indent=2))
    if not torch.isfinite(torch.tensor(mode_gap)) or mode_gap > 1e-5:
        raise SystemExit("PatchGAN train/eval logit consistency check failed")


if __name__ == "__main__":
    main()
