"""Command line interface."""

import argparse
from dataclasses import replace
import math
from pathlib import Path

from .config import FLOW_OBJECTIVES, read_config


def positive_int(value):
    result = int(value)
    if result < 1:
        raise argparse.ArgumentTypeError("Must be positive")
    return result


def duration(value):
    result = float(value)
    if not math.isfinite(result) or result <= 0:
        raise argparse.ArgumentTypeError("Hours must be finite and positive")
    return result


def positive_float(value):
    result = float(value)
    if not math.isfinite(result) or result <= 0:
        raise argparse.ArgumentTypeError("Must be finite and positive")
    return result


def training_options(command, default_hours, default_batch):
    command.add_argument("--cache", type=Path, required=True)
    command.add_argument("--output", type=Path, required=True)
    command.add_argument("--batch", type=positive_int, default=default_batch)
    command.add_argument("--workers", type=int, default=0)
    command.add_argument("--device", default="auto")
    command.add_argument("--seed", type=int, default=1234)
    command.add_argument("--hours", type=duration, default=default_hours)
    command.add_argument(
        "--no-time-limit", action="store_true",
        help="Run to the configured epoch or group target without an hours cap",
    )
    command.add_argument("--save-every", type=positive_int, default=500)
    command.add_argument("--amp", choices=("auto", "fp32", "fp16", "bf16"), default="auto",
                         help="Precision mode; auto uses BF16 when supported, otherwise FP32")


def main(argv=None):
    parser = argparse.ArgumentParser(prog="morphoflow-ihc")
    sub = parser.add_subparsers(dest="command", required=True)

    preparation = sub.add_parser("prepare", help="Build a cache from paired H&E/IHC rows")
    preparation.add_argument("--manifest", type=Path, required=True)
    preparation.add_argument("--config", type=Path, required=True)
    preparation.add_argument("--output", type=Path, required=True)

    flow = sub.add_parser("train", help="Train paired conditional RGB flow and morphology objectives")
    training_options(flow, 20.0, 1)
    flow.add_argument("--config", type=Path, required=True)
    flow.add_argument("--epochs", type=positive_int, default=40)
    flow.add_argument("--steps", type=positive_int)
    flow.add_argument("--resume", type=Path)
    flow.add_argument("--flow-objective", choices=FLOW_OBJECTIVES)

    joint = sub.add_parser("train-joint", help="Train the flow generator and PPO policy together from initialization")
    training_options(joint, None, 1)
    joint.set_defaults(amp=None)
    joint.add_argument("--config", type=Path, required=True)
    joint.add_argument("--epochs", type=positive_int, default=50)
    joint.add_argument("--groups", type=positive_int)
    joint.add_argument("--resume", type=Path)
    joint.add_argument("--zero-action", action="store_true",
                       help="Matched control with Flow/critic updates and no PPO or policy guidance")
    joint.add_argument("--maps-protocol", action="store_true",
                       help="Use the fixed MAPS MIST HER2 comparison settings")

    policy = sub.add_parser("train-rl", help="Optimize the bounded velocity policy at one time step")
    training_options(policy, 6.0, 1)
    policy.add_argument("--checkpoint", type=Path, required=True)
    policy.add_argument("--objective", choices=("ppo", "direct"), default="ppo")
    policy.add_argument("--epochs", type=positive_int, default=10)
    policy.add_argument("--groups", type=positive_int)
    policy.add_argument("--policy-lr", type=duration, help="Explicit policy learning rate")
    policy.add_argument("--policy-velocity-limit", type=positive_float,
                        help="Override the bounded action scale; use a fresh Flow checkpoint for a new treatment")
    policy.add_argument("--zero-action", action="store_true",
                        help="Continue Flow/critic updates with no PPO rollout or policy-guided generator action")

    prediction = sub.add_parser("infer", help="Generate native-size IHC from H&E and a marker")
    prediction.add_argument("--checkpoint", type=Path, required=True)
    prediction.add_argument("--image", type=Path, required=True)
    prediction.add_argument("--marker", required=True)
    prediction.add_argument("--output", type=Path, required=True)
    prediction.add_argument("--maps", type=Path)
    prediction.add_argument("--mpp", type=float)
    prediction.add_argument("--device", default="auto")
    prediction.add_argument("--seed", type=int, default=1234)
    prediction.add_argument("--disable-policy", action="store_true",
                            help="Run the same joint checkpoint with a zero velocity correction")

    assessment = sub.add_parser("evaluate", help="Evaluate a saved prediction against held-out IHC")
    assessment.add_argument("--prediction", type=Path, required=True)
    assessment.add_argument("--reference", type=Path, required=True)
    assessment.add_argument("--marker", required=True)
    assessment.add_argument("--config", type=Path, required=True)
    assessment.add_argument("--output", type=Path)
    assessment.add_argument("--same-section", action="store_true", help="Enable pixel scoring for verified aligned same-section data")

    args = parser.parse_args(argv)
    if getattr(args, "workers", 0) < 0:
        parser.error("--workers must be nonnegative")
    if args.command == "infer" and args.output.suffix.lower() != ".png":
        parser.error("Inference output must have a .png extension")
    if args.command == "infer" and args.maps and args.maps.resolve() == args.output.resolve():
        parser.error("Inference maps and image must have different output paths")

    try:
        if args.command == "prepare":
            from .data import prepare
            count = prepare(args.manifest, args.output, read_config(args.config))
            print(f"Prepared {count} paired H&E/IHC training examples in {args.output}")
        else:
            from . import engine
            if args.command == "train":
                cfg = read_config(args.config)
                if args.flow_objective is not None:
                    cfg = replace(cfg, flow_objective=args.flow_objective)
                engine.train_flow(args, cfg)
            elif args.command == "train-joint":
                args.amp = args.amp or ("fp32" if args.maps_protocol else "auto")
                if args.hours is None:
                    args.no_time_limit |= args.maps_protocol
                    args.hours = 30.0
                engine.train_joint(args, read_config(args.config))
            elif args.command == "train-rl":
                engine.train_policy(args)
            elif args.command == "infer":
                engine.infer(args)
            else:
                engine.evaluate(args, read_config(args.config))
    except (ValueError, OSError) as error:
        parser.exit(2, f"{error}\n")


if __name__ == "__main__":
    main()
