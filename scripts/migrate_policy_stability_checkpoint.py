"""Create an explicit, separate joint checkpoint for the stability profile."""

import argparse
from dataclasses import asdict
import hashlib
import json
from pathlib import Path

import torch

from morphoflow_ihc.config import Config, read_config
from morphoflow_ihc.engine import CHECKPOINT_FORMAT


def sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def migrate(source, destination, config_path):
    source, destination = Path(source).resolve(), Path(destination).resolve()
    sidecar = destination.with_name(destination.name + ".migration.json")
    if source == destination or destination.exists() or sidecar.exists():
        raise ValueError("Destination and migration record must be new files")
    state = torch.load(source, map_location="cpu", weights_only=True)
    if (state.get("format") != CHECKPOINT_FORMAT or state.get("stage") != "rl"
            or not all(key in state for key in ("model", "policy", "optimizer",
                                                "flow_optimizer", "critic_optimizer"))):
        raise ValueError("Expected a complete current-format joint checkpoint")
    original = asdict(Config(**state["config"]))
    updated = asdict(read_config(Path(config_path)))
    allowed = {"dab_alignment_confidence_mode", "policy_target_kl"}
    changed = {key for key in original if original[key] != updated[key]}
    if changed != allowed or updated["dab_alignment_confidence_mode"] != "separated_peak" or updated["policy_target_kl"] is None:
        raise ValueError("Only the two stability settings may change")
    if original["dab_alignment_confidence_mode"] != "adjacent_peak" or original["policy_target_kl"] is not None:
        raise ValueError("Source already has a stability setting")
    state["config"] = updated
    # Preserve Flow and critic optimizer history. Reset only PPO momentum.
    state["optimizer"] = {**state["optimizer"], "state": {}}
    record = {
        "source_sha256": sha256(source), "step": state["step"],
        "changed": sorted(changed), "policy_optimizer_reset": True,
        "flow_and_critic_optimizer_preserved": True,
    }
    destination.parent.mkdir(parents=True, exist_ok=True)
    created = False
    try:
        with destination.open("xb") as stream:
            created = True
            torch.save(state, stream)
        record["destination_sha256"] = sha256(destination)
        with sidecar.open("x", encoding="utf-8") as stream:
            json.dump(record, stream, indent=2)
            stream.write("\n")
    except Exception:
        if created:
            destination.unlink(missing_ok=True)
        raise
    return record


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", required=True)
    parser.add_argument("--destination", required=True)
    parser.add_argument("--config", required=True)
    args = parser.parse_args()
    print(json.dumps(migrate(args.source, args.destination, args.config), indent=2))
