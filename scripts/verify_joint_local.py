"""Run and record the joint Flow/PPO verification on the local experiment machine."""

import argparse
from contextlib import redirect_stderr, redirect_stdout
from dataclasses import asdict
import hashlib
import json
import math
from pathlib import Path
import statistics
import subprocess
import time
from unittest.mock import patch

import numpy as np
from PIL import Image
from scipy.ndimage import distance_transform_edt
import torch

from morphoflow_ihc import engine, trajectory
from morphoflow_ihc.cli import main as morphoflow_cli
from morphoflow_ihc.config import read_config
from morphoflow_ihc.data import atomic_write, sha256
from morphoflow_ihc.morphology import hematoxylin_map
from morphoflow_ihc.quality import antialias_unet
from morphoflow_ihc.stains import decompose


ROOT = Path(__file__).resolve().parents[1]
ARMS = ("rgb", "phase", "antialias", "stain", "quality", "zero")
# Dense around the observed 7–9 px artifact and the broader 24–40 px band,
# while retaining octave-scale checks and explicit edge measurements.
PERIODS = (2, 4, 7, 8, 9, 16, 24, 28, 32, 36, 40, 64)


def json_file(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def write_json(path, value):
    data = json.dumps(value, indent=2, allow_nan=False, ensure_ascii=False) + "\n"
    atomic_write(path, lambda stream: stream.write(data.encode("utf-8")))


def reserve(path):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x", encoding="utf-8"):
        pass


def git_text(*args):
    return subprocess.check_output(["git", *args], cwd=ROOT, text=True).strip()


def driver_version():
    try:
        return subprocess.check_output(
            ["nvidia-smi", "--query-gpu=driver_version", "--format=csv,noheader"],
            text=True, timeout=10, stderr=subprocess.DEVNULL,
        ).splitlines()[0]
    except (OSError, subprocess.SubprocessError, IndexError):
        return None


def train_configs(args):
    baseline = read_config(ROOT / "configs/mist_her2_formal_ppo1.json")
    quality = read_config(ROOT / "configs/mist_her2_quality.json")
    variants = [asdict(baseline)]
    target = asdict(quality)
    for key in ("flow_objective", "antialias_resampling", "flow_space", "edge_aware_patchnce"):
        variants.append(variants[-1] | {key: target[key]})
    if variants[-1] != target:
        raise ValueError("Baseline and quality differ beyond the four declared interventions")
    args.output.mkdir(parents=True, exist_ok=False)
    for arm, settings in zip(ARMS, variants):
        write_json(args.output / f"{arm}.json", settings)


def option(command, flag):
    for index, token in enumerate(command):
        if token == flag:
            return command[index + 1]
        if token.startswith(flag + "="):
            return token.split("=", 1)[1]
    return None


def profile(args):
    command = args.command
    if command[:1] == ["--"]:
        command = command[1:]
    if not command or command[0] not in {"train-joint", "infer"}:
        raise ValueError("Pass train-joint or infer after --")
    if any(part == "--device" or part.startswith("--device=") for part in command):
        raise ValueError("Set --device on the profiler, before --")
    command = [*command, "--device", args.device]
    if args.expected_size is not None and (command[0] != "infer" or option(command, "--mpp") is not None):
        raise ValueError("A native-size profile requires infer with the canonical input MPP")
    if args.report.suffix.lower() != ".json":
        raise ValueError("The profile report must use a .json path")
    reserve(args.report)
    report = {"commit": git_text("rev-parse", "HEAD"), "dirty": bool(git_text("status", "--porcelain")),
              "command": command,
              "torch": str(torch.__version__), "torch_cuda": torch.version.cuda, "status": "failed"}
    logfile = args.report.with_suffix(".log")
    started = time.monotonic()
    cuda = None
    try:
        checkpoint = option(command, "--checkpoint") or option(command, "--resume")
        config = option(command, "--config")
        cache = option(command, "--cache")
        for name, file in (("checkpoint", checkpoint), ("config", config),
                           ("input", option(command, "--image")),
                           ("cache_index", Path(cache) / "index.json" if cache else None)):
            if file:
                report[f"{name}_sha256"] = sha256(Path(file))
        device = engine.choose_device(args.device)
        report["device"] = str(device)
        if device.type == "cuda":
            index = torch.cuda.current_device() if device.index is None else device.index
            cuda = torch.device("cuda", index)
            torch.cuda.set_device(cuda)
            torch.cuda.synchronize(cuda)
            props = torch.cuda.get_device_properties(cuda)
            free, total = torch.cuda.mem_get_info(cuda)
            report.update(device=str(cuda), gpu=props.name, driver=driver_version(),
                          memory_total_bytes=total, free_before_bytes=free,
                          allocated_before_bytes=torch.cuda.memory_allocated(cuda),
                          reserved_before_bytes=torch.cuda.memory_reserved(cuda))
            torch.cuda.reset_peak_memory_stats(cuda)
        with logfile.open("x", encoding="utf-8") as log, redirect_stdout(log), redirect_stderr(log):
            morphoflow_cli(command)
        records = [json.loads(line) for line in logfile.read_text(encoding="utf-8").splitlines()
                   if line.startswith("{")]
        if not records:
            raise ValueError("Command did not emit run records")
        if command[0] == "train-joint":
            updates = [row for row in records if "flow_loss" in row]
            report.update(run=records[0].get("run"), terminal=records[-1], logged_updates=len(updates))
            if not updates or records[-1].get("stop_reason") != "target_reached":
                raise ValueError("Training did not reach its requested target with logged updates")
            if any(not math.isfinite(value) for row in updates for value in row.values()
                   if isinstance(value, (int, float))):
                raise ValueError("Nonfinite logged training statistics")
            report["logged_amp_overflows"] = sum(row.get("amp_overflow", 0) for row in updates)
            report["saved_checkpoint_sha256"] = sha256(Path(records[-1]["file"]))
        else:
            image = Path(records[-1]["file"])
            with Image.open(image) as raw:
                report["native_size"] = list(raw.size)
                raw.verify()
            if args.expected_size is not None and report["native_size"] != [args.expected_size] * 2:
                raise ValueError("Inference did not return the expected native image size")
            report.update(policy_enabled=records[-1]["rl"], output_sha256=sha256(image),
                          effective_precision="torch.float32")
            maps = option(command, "--maps")
            if maps is not None:
                with np.load(maps, allow_pickle=False) as raw:
                    dab = raw["dab"]
                    if list(dab.shape[::-1]) != report["native_size"] or not np.isfinite(dab).all():
                        raise ValueError("DAB map shape or values do not match the native prediction")
                report["maps_sha256"] = sha256(Path(maps))
        report["status"] = "completed"
    except (Exception, SystemExit) as error:
        report["error"] = f"{type(error).__name__}: {error}"
        raise
    finally:
        if cuda is not None:
            try:
                torch.cuda.synchronize(cuda)
                report.update(peak_allocated_bytes=torch.cuda.max_memory_allocated(cuda),
                              peak_reserved_bytes=torch.cuda.max_memory_reserved(cuda))
            except RuntimeError as error:
                report.update(status="failed", cuda_measurement_error=str(error))
        report["seconds"] = time.monotonic() - started
        report["log"] = logfile.name
        write_json(args.report, report)
    if report["status"] != "completed":
        raise RuntimeError("CUDA synchronization failed, see the profile")
    print(json.dumps(report, ensure_ascii=False))


def read_rgb(path):
    with Image.open(path) as image:
        return np.array(image.convert("RGB"))


def normalize(rgb):
    return torch.from_numpy(rgb).permute(2, 0, 1)[None].float() / 127.5 - 1


def stripe_modes(image):
    """Measure periodic row/column energy in the interior and at image edges."""
    image = np.asarray(image, dtype=np.float64)
    result = {}
    for axis, name in ((0, "rows"), (1, "columns")):
        traces = image.mean(axis=1 - axis)
        for period in PERIODS:
            if len(traces) < period * 2:
                continue
            padded = np.pad(traces, ((1, 1), (0, 0)), mode="edge")
            high = traces - (padded[:-2] + padded[2:]) / 2
            edge_width = min(period * 2, len(high) // 4)
            interior = high[edge_width:-edge_width]
            interior = interior[:(len(interior) // period) * period]
            if len(interior) >= period:
                phases = interior.reshape(-1, period, traces.shape[-1]).mean(axis=0)
                result[f"{name}_{period}"] = float(np.sqrt(np.mean((phases - phases.mean(0)) ** 2)))
            else:
                result[f"{name}_{period}"] = 0.0
            edge = np.concatenate((high[:edge_width], high[-edge_width:]), axis=0)
            result[f"{name}_{period}_edge"] = float(np.sqrt(np.mean(edge ** 2)))
    if not result:
        raise ValueError("Image is too small for a stripe comparison")
    return result


def tensor_stripes(value):
    return stripe_modes(value[0].detach().float().cpu().permute(1, 2, 0).numpy())


def traced_corrector(original, trace):
    """Wrap the live velocity correction while preserving current keyword arguments."""
    def corrected(model, base, action, *, state=None, dt=None):
        value = original(model, base, action, state=state, dt=dt)
        trace[-1]["ppo_velocity_correction"] = tensor_stripes(value - base)
        return value
    return corrected


def membrane_scores(estimated, membrane, roi, tolerance):
    if estimated.shape != membrane.shape or estimated.shape != roi.shape:
        raise ValueError("DAB and both masks must have the native H&E shape")
    if not membrane.any() or np.any(membrane & ~roi):
        raise ValueError("The independently annotated positive membrane must lie within the scored ROI")
    estimated = estimated & roi
    positives = int(estimated.sum())
    within_membrane = distance_transform_edt(~membrane) <= tolerance
    within_prediction = (distance_transform_edt(~estimated) <= tolerance
                         if positives else np.zeros_like(estimated))
    intersection = int((estimated & membrane).sum())
    return {"membrane_precision": float((estimated & within_membrane).sum() / max(1, positives)),
            "membrane_recall": float((membrane & within_prediction).sum() / membrane.sum()),
            "membrane_dice_exact": float(2 * intersection / (positives + membrane.sum()))}


def binary_mask(path):
    with Image.open(path) as image:
        if image.mode not in {"1", "L"}:
            raise ValueError(f"Expected a binary grayscale mask: {path}")
        mask = np.array(image)
    if not np.isin(mask, (0, 1, 255)).all():
        raise ValueError(f"Expected only binary values: {path}")
    return mask != 0


def expression_metrics(rgb, he, reference, cfg, reference_modes, label, label_root, tolerance):
    _, estimated, _ = decompose(rgb, cfg, "IHC")
    _, actual, tissue = decompose(reference, cfg, "IHC")
    if not tissue.any():
        raise ValueError("Reference IHC has no evaluable tissue")
    tau = cfg.markers["HER2"]
    errors = {}
    values = np.stack(((estimated > tau).astype(np.float32) - (actual > tau), estimated - actual))
    selection = torch.from_numpy(tissue)[None, None]
    for window in (32, 128):
        counts = trajectory.regional_average(selection, window)
        pooled = trajectory.regional_average(torch.from_numpy(values)[None] * selection, window)
        phases = [(value / count.clamp_min(1e-8)).abs().sum(dim=(0, 2, 3)) / (count > 0).sum()
                  for count, value in zip(counts, pooled)]
        errors[f"support_mae_{window}"], errors[f"amount_mae_{window}"] = torch.stack(phases).mean(0).tolist()
    modes = stripe_modes(rgb / 255)
    quantiles = np.linspace(0, 1, 21)
    lum_distance = np.abs(np.quantile(rgb, quantiles, axis=(0, 1))
                          - np.quantile(reference, quantiles, axis=(0, 1))).mean() / 255
    edges = []
    for image, domain in ((rgb, "IHC"), (he, "HE")):
        h = torch.nn.functional.avg_pool2d(hematoxylin_map(normalize(image), cfg, domain), 8)[0, 0]
        edges.append(torch.cat((h.diff(dim=0).flatten(), h.diff(dim=1).flatten())))
    errors.update(
        stripe_excess=statistics.fmean(abs(value - reference_modes[key]) for key, value in modes.items()),
        stripe_modes=modes, rgb_marginal_distance=float(lum_distance),
        white_channel_fraction=float((rgb == 255).mean()),
        black_channel_fraction=float((rgb == 0).mean()),
        he_edge_cosine=torch.nn.functional.cosine_similarity(*edges, dim=0).item(),
    )
    if label:
        if hashlib.sha256(he.tobytes()).hexdigest() != label["he_pixels_sha256"]:
            raise ValueError("The membrane annotation is not bound to these native H&E pixels")
        errors.update(membrane_scores(estimated > tau, binary_mask(label_root / label["membrane"]),
                                      binary_mask(label_root / label["roi"]), tolerance))
    return errors


def ordered_pairs(cache, split_path):
    split = json_file(split_path)
    if not split.get("reserved_dev_prefixes"):
        raise ValueError("Use the source-prefix-disjoint development split")
    index = cache / "index.json"
    if sha256(index) != split["pilot_dev_cache_index_sha256"]:
        raise ValueError("Development cache hash differs from the frozen split")
    rows = sorted(json_file(index)["entries"], key=lambda e: e["pair_id"])
    ids = [row["pair_id"] for row in rows]
    if not ids or len(ids) != len(set(ids)) or ids != split["pilot_dev_pair_ids"]:
        raise ValueError("Development cache IDs differ from the frozen split")
    reserved = set(split["reserved_dev_prefixes"])
    for row in rows:
        if row["pair_id"].split("/", 1)[0] not in reserved or row["source_cohort"] != "official_train":
            raise ValueError("Development cases must belong to reserved official-train prefixes")
    return split, rows


def compare_rows(results, left, right, seed, group_names):
    paired = list(zip(results[left], results[right], group_names, strict=True))
    if any(a["pair_id"] != b["pair_id"] for a, b, _ in paired):
        raise ValueError("Paired comparisons require aligned case IDs")
    keys = set().union(*(a.keys() & b.keys() for a, b, _ in paired)) - {"pair_id", "stripe_modes"}
    out = {}
    rng = np.random.default_rng(seed)
    prefixes = sorted(set(group_names))
    draws = rng.integers(0, len(prefixes), size=(4000, len(prefixes)))
    for key in sorted(keys):
        groups = {prefix: [] for prefix in prefixes}
        for a, b, group in paired:
            if key in a and key in b:
                groups[group].append(a[key] - b[key])
        values = [statistics.fmean(values) for values in groups.values() if values]
        if values:
            means = np.array(values)
            use_draws = draws if len(values) == len(prefixes) else rng.integers(
                0, len(values), size=(4000, len(values)))
            out[key] = {"mean_delta": float(means.mean()), "prefixes": len(values),
                        "descriptive_95pct_interval": np.quantile(means[use_draws].mean(1),
                                                                   (0.025, 0.975)).tolist()}
    return out


@torch.no_grad()
def evaluate(args):
    split, pairs = ordered_pairs(args.dev_cache, args.split)
    label_data = json_file(args.labels) if args.labels else {}
    labels = label_data.get("cases", {})
    tolerance = label_data.get("tolerance_px", 0)
    if args.labels and (label_data.get("coordinate_space") != "native-he"
                        or not label_data.get("annotation_source") or not labels
                        or type(tolerance) is not int or tolerance < 0):
        raise ValueError("Mask scoring needs independently sourced native-H&E labels and a fixed tolerance")
    if labels.keys() - set(split["pilot_dev_pair_ids"]):
        raise ValueError("Annotation IDs must be members of the frozen development split")
    device = engine.choose_device(args.device)
    args.output.mkdir(parents=True, exist_ok=False)
    results = {}
    checkpoints = {}
    reference_run = None
    for arm in ARMS:
        path = args.checkpoints / f"{arm}.pt"
        model, policy, state = engine.open_checkpoint(path, device)
        run = state.get("run") or {}
        del state["model"], state["optimizer"]
        if state["step"] != args.groups or run.get("seed") != args.training_seed:
            raise ValueError(f"Unexpected training step or seed for {arm}")
        if (run.get("cache_index_sha256") != split["pilot_train_cache_index_sha256"]
                or run.get("schedule") != "joint_flow_ppo_each_batch_v1"
                or bool(run.get("zero_action")) != (arm == "zero") or run.get("batch") != 1):
            raise ValueError(f"{arm} is not a matching joint training arm")
        if model.cfg != read_config(args.configs / f"{'quality' if arm == 'zero' else arm}.json"):
            raise ValueError(f"{arm} has the wrong configuration")
        matched_run = {key: value for key, value in run.items() if key != "zero_action"}
        if reference_run is None:
            reference_run = matched_run
        elif matched_run != reference_run:
            raise ValueError(f"{arm} differs in training schedule or precision")
        if (model.cfg.crop != 512 or (arm != "zero" and policy is None)):
            raise ValueError("Expected 512-crop checkpoints with on-policy and zero-action controls")
        del state
        checkpoints[arm] = sha256(path)
        variants = [(arm, policy.eval() if arm != "zero" else None)]
        if arm == "quality":
            variants.append(("quality_off", None))
        for name, _ in variants:
            results[name] = []
        model.eval()
        marker = torch.tensor([model.cfg.marker_id("HER2")], device=device)
        for row in pairs:
            with np.load(args.dev_cache / row["he_file"], allow_pickle=False) as rgb:
                he = rgb["rgb"]
            with np.load(args.dev_cache / row["ihc_file"], allow_pickle=False) as rgb:
                reference = rgb["rgb"]
            if he.shape != (1024, 1024, 3) or reference.shape != he.shape:
                raise ValueError(f"Expected a native 1024 paired image: {row['pair_id']}")
            modes = stripe_modes(reference / 255)
            h = normalize(he).to(device)
            noise = torch.randn(h.shape[1:], generator=torch.Generator().manual_seed(args.inference_seed))[None].to(device)
            for name, active in variants:
                rgb = trajectory.sample_rgb(model, h, marker, noise, active)
                if not torch.isfinite(rgb).all():
                    raise FloatingPointError(f"Nonfinite prediction from {name}")
                rgb = np.rint((rgb[0].float().cpu().permute(1, 2, 0).clamp(-1, 1).numpy() + 1) * 127.5).astype(np.uint8)
                scores = expression_metrics(rgb, he, reference, model.cfg, modes, labels.get(row["pair_id"]),
                                            args.labels.parent if args.labels else None, tolerance)
                results[name].append(dict(pair_id=row["pair_id"], **scores))
        write_json(args.output / f"{arm}.json", {name: results[name] for name, _ in variants})
        del model, policy, variants
        print(f"{arm}: {len(pairs)} native pairs", flush=True)
    comparisons = [(name, ARMS[i-1]) for i, name in enumerate(ARMS[1:5], 1)]
    comparisons += [("quality", "rgb"), ("quality", "quality_off"), ("quality", "zero")]
    groups = [row["pair_id"].split("/", 1)[0] for row in pairs]
    write_json(args.output / "summary.json", {
        "commit": git_text("rev-parse", "HEAD"), "checkpoints_sha256": checkpoints,
        "split_sha256": sha256(args.split), "training_run": reference_run, "groups": args.groups,
        "inference_seed": args.inference_seed, "device": str(device), "n_pairs": len(pairs),
        "annotation_sha256": sha256(args.labels) if args.labels else None,
        "annotation_cases": len(labels), "tolerance_px": tolerance if labels else None,
        "unit": "source prefix; patient identity is unverified",
        "comparisons": {f"{left}_minus_{right}": compare_rows(results, left, right, args.inference_seed, groups)
                        for left, right in comparisons},
    })


def replay(args):
    # Observe the same native CLI and solver without replacing any integration step.
    args.output.mkdir(parents=True, exist_ok=False)
    output = args.output / "replay.png"
    trace = []
    original_velocity = engine.StainFlow.velocity
    original_render = engine.StainFlow.render_state
    original_open = engine.open_checkpoint
    original_corrected = trajectory.corrected_velocity

    def velocity(model, t, state, image, marker):
        value = original_velocity(model, t, state, image, marker)
        trace.append({"t": float(t.item()), "state": tensor_stripes(state),
                      "base_velocity": tensor_stripes(value)})
        return value

    def render(model, state):
        value = original_render(model, state)
        trace.append({"t": 1.0, "endpoint_state": tensor_stripes(state),
                      "rendered_rgb": tensor_stripes(value / 2)})
        return value

    corrected = traced_corrector(original_corrected, trace)

    def checkpoint(*values, **kwargs):
        model, policy, state = original_open(*values, **kwargs)
        if args.antialias_intervention:
            if model.cfg.antialias_resampling:
                raise ValueError("The checkpoint already uses antialiased resampling")
            antialias_unet(model.net)
        return model, policy, state

    command = ["infer", "--checkpoint", str(args.checkpoint), "--image", str(args.image),
               "--output", str(output), "--marker", "HER2", "--device", args.device,
               "--seed", str(args.seed)]
    if args.disable_policy:
        command.append("--disable-policy")
    if args.mpp is not None:
        command += ["--mpp", str(args.mpp)]
    with patch.object(engine.StainFlow, "velocity", velocity), patch.object(engine.StainFlow, "render_state", render), \
            patch.object(engine, "open_checkpoint", checkpoint), patch.object(trajectory, "corrected_velocity", corrected):
        morphoflow_cli(command)
    actual, historical = read_rgb(output), read_rgb(args.historical_png)
    if actual.shape != historical.shape:
        raise ValueError("Replayed RGB shape differs from the historical image")
    delta = np.abs(actual.astype(np.int16) - historical)
    write_json(args.output / "replay.json", {
        "commit": git_text("rev-parse", "HEAD"), "checkpoint_sha256": sha256(args.checkpoint),
        "input_sha256": sha256(args.image), "historical_sha256": sha256(args.historical_png),
        "command": command, "antialias_intervention": args.antialias_intervention,
        "historical_pixels_equal": not delta.any(), "rgb01_mae": float(delta.mean() / 255),
        "max_channel_difference": int(delta.max()), "historical_modes": stripe_modes(historical / 255),
        "replayed_modes": stripe_modes(actual / 255), "trace": trace,
    })


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="action", required=True)
    plan = sub.add_parser("configs")
    plan.add_argument("--output", type=Path, required=True)
    bench = sub.add_parser("profile")
    bench.add_argument("--device", default="cuda")
    bench.add_argument("--report", type=Path, required=True)
    bench.add_argument("--expected-size", type=int)
    bench.add_argument("command", nargs=argparse.REMAINDER)
    scoring = sub.add_parser("evaluate")
    for flag in ("checkpoints", "configs", "dev-cache", "split", "output"):
        scoring.add_argument(f"--{flag}", type=Path, required=True)
    scoring.add_argument("--labels", type=Path)
    scoring.add_argument("--device", default="cuda")
    scoring.add_argument("--groups", type=int, required=True)
    scoring.add_argument("--training-seed", type=int, required=True)
    scoring.add_argument("--inference-seed", type=int, default=1234)
    history = sub.add_parser("replay")
    for flag in ("checkpoint", "image", "historical-png", "output"):
        history.add_argument(f"--{flag}", type=Path, required=True)
    history.add_argument("--device", default="cuda")
    history.add_argument("--seed", type=int, required=True)
    history.add_argument("--mpp", type=float)
    history.add_argument("--disable-policy", action="store_true")
    history.add_argument("--antialias-intervention", action="store_true")
    args = parser.parse_args(argv)
    action = {"configs": train_configs, "profile": profile, "evaluate": evaluate, "replay": replay}[args.action]
    action(args)


if __name__ == "__main__":
    main()
