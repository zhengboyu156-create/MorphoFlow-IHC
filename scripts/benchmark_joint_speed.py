"""Time identical short FP32 updates against the preflight commit, without inference data."""

import argparse
from contextlib import redirect_stdout
from io import BytesIO
import json
import math
import multiprocessing
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
import time
from zipfile import ZipFile

ROOT = Path(__file__).resolve().parents[1]
BASE = "bbb1c9653410f3cdd9e4e3ef7c77e7087062c387"
WARMUP = 2


def finite_tree(value):
    """Reject non-finite numeric fields without rejecting strings or booleans."""
    if isinstance(value, dict):
        return all(finite_tree(item) for item in value.values())
    if isinstance(value, (tuple, list)):
        return all(finite_tree(item) for item in value)
    if isinstance(value, bool):
        return True
    if isinstance(value, (int, float)):
        return math.isfinite(value)
    return True


def changed_fields(left, right):
    """Count scalar differences while preserving exact comparison as a report."""
    if isinstance(left, dict) and isinstance(right, dict):
        shared = left.keys() & right.keys()
        missing = left.keys() ^ right.keys()
        return len(missing) + sum(changed_fields(left[key], right[key]) for key in shared)
    if isinstance(left, (tuple, list)) and isinstance(right, type(left)):
        if len(left) != len(right):
            return 1
        return sum(changed_fields(a, b) for a, b in zip(left, right))
    return int(left != right)


def measure(source, args, name):
    """Use a fresh interpreter and CUDA allocator for each implementation."""
    sys.path.insert(0, str(source))
    import torch
    from morphoflow_ihc import engine
    from morphoflow_ihc.cli import main as train
    from morphoflow_ihc.data import sha256

    if Path(engine.__file__).resolve().parents[1] != source.resolve():
        raise RuntimeError("Wrong training package loaded")
    device = engine.choose_device(args.device)
    cuda = device.type == "cuda"
    if cuda:
        torch.cuda.set_device(device.index or 0)
        torch.cuda.reset_peak_memory_stats(device)
    stamp = []
    original = engine.batches

    def timed_batches(loader):
        # Start after warmup. Stop *before* the last update, which runs
        # extra deployment diagnostics and serializes the checkpoint.
        for index, pack in enumerate(original(loader)):
            if index in (WARMUP, WARMUP + args.steps):
                if cuda:
                    torch.cuda.synchronize(device)
                stamp.append(time.perf_counter())
            yield pack

    engine.batches = timed_batches
    groups = WARMUP + args.steps + 1
    prefix = args.output / name
    command = [
        "train-joint", "--cache", str(args.cache), "--config", str(args.config),
        "--output", str(prefix.with_suffix(".pt")), "--epochs", "50", "--groups", str(groups),
        "--seed", "1234", "--device", str(device), "--batch", "1", "--amp", "fp32",
        "--no-time-limit", "--save-every", str(groups + 1),
    ]
    if args.maps_protocol:
        command.append("--maps-protocol")
    if name == "candidate":
        command.extend(["--retain-flow-activations", str(args.retain_flow_activations)])
    log = prefix.with_suffix(".log")
    with log.open("x", encoding="utf-8") as stream, redirect_stdout(stream):
        train(command)
    rows = [json.loads(line) for line in log.read_text(encoding="utf-8").splitlines()
            if line.startswith("{")]
    if (len(stamp) != 2 or rows[-1].get("stop_reason") != "target_reached"
            or rows[-1]["groups"] != groups or any(r.get("event") == "gradient_safety" for r in rows)):
        raise RuntimeError(f"Training incomplete or safety event in {log}")
    if not all(finite_tree(row) for row in rows):
        raise RuntimeError(f"Non-finite training statistic in {log}")
    result = {
        "seconds_per_update": (stamp[1] - stamp[0]) / args.steps,
        "timed_updates": args.steps, "total_updates": groups,
        "device": torch.cuda.get_device_name(device) if cuda else "cpu",
        "torch": str(torch.__version__), "cuda": torch.version.cuda,
        "peak_allocated_bytes": torch.cuda.max_memory_allocated(device) if cuda else None,
        "peak_reserved_bytes": torch.cuda.max_memory_reserved(device) if cuda else None,
        "config_sha256": sha256(args.config),
        "run": rows[0]["run"], "retained": rows[0].get("retain_flow_activations", 0),
    }
    prefix.with_suffix(".json").write_text(json.dumps(result, indent=2), encoding="utf-8")


def compare(reference, candidate):
    """Require identical metadata and finite tensor values, including Adam moments."""
    import torch

    counts = {"tensors": 0, "different_tensors": 0, "max_abs_difference": 0.0}

    def visit(a, b):
        if isinstance(a, torch.Tensor):
            if a.shape != b.shape or a.dtype != b.dtype:
                raise ValueError("Checkpoint tensor shape or dtype differs")
            if not torch.isfinite(a).all() or not torch.isfinite(b).all():
                raise ValueError("Nonfinite tensor in benchmark checkpoint")
            counts["tensors"] += 1
            if not torch.equal(a, b):
                counts["different_tensors"] += 1
                counts["max_abs_difference"] = max(
                    counts["max_abs_difference"], (a.double() - b.double()).abs().max().item()
                )
        elif isinstance(a, dict) and a.keys() == b.keys():
            for key in a:
                visit(a[key], b[key])
        elif isinstance(a, (tuple, list)) and type(a) is type(b) and len(a) == len(b):
            for left, right in zip(a, b):
                visit(left, right)
        elif type(a) is not type(b) or a != b:
            raise ValueError("Checkpoint metadata differs")

    visit(reference, candidate)
    return counts


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--config", type=Path, default=ROOT / "configs/mist_her2_spatial_dab.json")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--maps-protocol", action="store_true")
    parser.add_argument("--retain-flow-activations", type=int, default=3)
    parser.add_argument("--steps", type=int, default=8)
    args = parser.parse_args()
    if args.steps < 1 or args.retain_flow_activations < 0:
        parser.error("Steps must be positive and retention must be nonnegative")
    archive = subprocess.check_output(
        ["git", "archive", "--format=zip", BASE, "morphoflow_ihc", "datasets/MIST_HER2/manifest.csv"],
        cwd=ROOT,
    )
    args.output.mkdir(parents=True, exist_ok=False)
    results = {}
    with TemporaryDirectory() as temp:
        with ZipFile(BytesIO(archive)) as zipped:
            zipped.extractall(temp)
        for name, source in (("baseline", Path(temp)), ("candidate", ROOT),
                             ("baseline_repeat", Path(temp))):
            worker = multiprocessing.get_context("spawn").Process(target=measure, args=(source, args, name))
            worker.start()
            worker.join()
            if worker.exitcode:
                raise SystemExit(f"{name} failed. See the console and {args.output}")
            results[name] = json.loads((args.output / f"{name}.json").read_text(encoding="utf-8"))

    import torch
    torch.set_num_threads(1)
    old, new, repeat = (results[name] for name in ("baseline", "candidate", "baseline_repeat"))
    if (old["run"] != new["run"] or old["run"] != repeat["run"]
            or old["config_sha256"] != new["config_sha256"]
            or old["config_sha256"] != repeat["config_sha256"]):
        raise ValueError("Different training settings or cache")
    if new["retained"] != args.retain_flow_activations:
        raise ValueError("Candidate did not use the requested activation budget")
    if old["retained"] != 0 or repeat["retained"] != 0:
        raise ValueError("Baseline control unexpectedly retained flow activations")
    results["baseline_commit"] = BASE
    results["candidate_commit"] = subprocess.check_output(
        ["git", "rev-parse", "HEAD"], cwd=ROOT, text=True
    ).strip()
    results["candidate_dirty"] = bool(subprocess.check_output(["git", "status", "--porcelain"], cwd=ROOT))
    if results["candidate_dirty"]:
        raise ValueError("Candidate worktree is dirty; rerun from the recorded commit")
    results["speedup"] = old["seconds_per_update"] / new["seconds_per_update"]
    results["time_saved_percent"] = 100 * (1 - 1 / results["speedup"])

    def logged_updates(name):
        lines = (args.output / f"{name}.log").read_text(encoding="utf-8").splitlines()
        return [json.loads(line) for line in lines if line.startswith("{") and '"flow_loss"' in line]

    def update_comparison(left_name, right_name):
        left, right = logged_updates(left_name), logged_updates(right_name)
        if len(left) != len(right):
            return {"records_match": False, "left_records": len(left), "right_records": len(right),
                    "updates": []}
        return {
            "records_match": True,
            "left_records": len(left),
            "right_records": len(right),
            "updates": [
                {"update": a.get("groups"), "bitwise_equal": a == b,
                 "different_fields": changed_fields(a, b)}
                for a, b in zip(left, right)
            ],
        }

    results["logged_update_comparison"] = {
        "baseline_vs_candidate": update_comparison("baseline", "candidate"),
        "baseline_vs_repeat": update_comparison("baseline", "baseline_repeat"),
    }
    results["checkpoint"] = compare(*(
        torch.load(args.output / f"{name}.pt", map_location="cpu", weights_only=True)
        for name in ("baseline", "candidate")
    ))
    results["baseline_repeat_checkpoint"] = compare(*(
        torch.load(args.output / f"{name}.pt", map_location="cpu", weights_only=True)
        for name in ("baseline", "baseline_repeat")
    ))
    ab_log_result = results["logged_update_comparison"]["baseline_vs_candidate"]
    aa_log_result = results["logged_update_comparison"]["baseline_vs_repeat"]
    ab_logs_equal = (ab_log_result["records_match"] and len(ab_log_result["updates"]) == 2
                     and all(item["bitwise_equal"] for item in ab_log_result["updates"]))
    aa_logs_equal = (aa_log_result["records_match"] and len(aa_log_result["updates"]) == 2
                     and all(item["bitwise_equal"] for item in aa_log_result["updates"]))
    results["bitwise_equivalent"] = results["checkpoint"]["different_tensors"] == 0 and ab_logs_equal
    results["baseline_repeat_bitwise_equal"] = (
        results["baseline_repeat_checkpoint"]["different_tensors"] == 0 and aa_logs_equal
    )
    results["comparison_status"] = (
        "bitwise_equal" if results["bitwise_equivalent"]
        else "completed_with_numeric_drift; inspect baseline repeat control"
    )
    text = json.dumps(results, indent=2, allow_nan=False)
    (args.output / "summary.json").write_text(text, encoding="utf-8")
    print(text)
    if not results["bitwise_equivalent"]:
        print("WARNING: bitwise equivalence was not established; compare A/B drift with the baseline repeat control.")


if __name__ == "__main__":
    main()
