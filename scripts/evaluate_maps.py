"""Measure SSIM, PSNR, FID and calibrated Fiji Rave on paired MIST HER2."""

import argparse
from collections import defaultdict
import csv
import hashlib
from importlib.metadata import version
from inspect import signature
import json
import math
from pathlib import Path
import shutil
import subprocess
from tempfile import TemporaryDirectory

import numpy as np
from PIL import Image
import torch

from morphoflow_ihc import maps_protocol
from morphoflow_ihc.data import _manifest_rows, atomic_write, cache_settings, sha256, verify_manifest_image
from morphoflow_ihc.engine import choose_device, open_checkpoint, render_prediction_rgb8
from morphoflow_ihc.stains import optical_density
from morphoflow_ihc.stain_metrics import aggregate_stain_metrics, stain_distribution_metrics
from scripts.verify_joint_local import ordered_pairs


ROOT = Path(__file__).resolve().parents[1]
MANIFEST = maps_protocol.MANIFEST
MACRO = Path(__file__).with_name("maps_fiji_intden.ijm")
SIZE = maps_protocol.NATIVE_SIZE
FID_WEIGHTS_SHA256 = "6726825d0af5f729cebd5821db510b11b1cfad8faad88a03f1befd49fb9129b2"


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def write_json(path, data):
    payload = json.dumps(data, indent=2, allow_nan=False) + "\n"
    atomic_write(path, lambda stream: stream.write(payload.encode("utf-8")))


def write_png(path, rgb):
    atomic_write(path, lambda stream: Image.fromarray(rgb).save(stream, format="PNG"))


def cohort(args, cfg, run=None, source_holdout=None):
    if args.dev_cache:
        if not args.split or args.exclude_pairs:
            raise ValueError("Development evaluation needs --split; exclusions apply to official test evaluation")
        split, pairs = ordered_pairs(args.dev_cache, args.split)
        train_hash = (run or {}).get("cache_index_sha256")
        if not train_hash or train_hash != split.get("pilot_train_cache_index_sha256"):
            raise ValueError("The checkpoint training cache does not match the frozen development split")
        index = args.dev_cache / "index.json"
        if read_json(index)["settings"] != cache_settings(cfg):
            raise ValueError("Development cache settings do not match the checkpoint")
        rows = [(row["pair_id"], args.dev_cache / row["he_file"], args.dev_cache / row["ihc_file"], None)
                for row in pairs]
        return rows, {"cohort": "development", "split_sha256": sha256(args.split),
                      "cache_index_sha256": sha256(index), "excluded_pairs": []}

    if args.split:
        raise ValueError("--split is for development evaluation")
    expected_holdout = source_holdout.digest if source_holdout else None
    if (run or {}).get("maps_source_holdout_sha256") != expected_holdout:
        raise ValueError("The checkpoint and official evaluation require the same source holdout")
    pairs = defaultdict(dict)
    for row in _manifest_rows(MANIFEST, cfg):
        if row["source_cohort"] == "official_test":
            domains = pairs[row["pair_id"]]
            if row["domain"] in domains:
                raise ValueError("Duplicate official modality")
            domains[row["domain"]] = row
    if len(pairs) != maps_protocol.TEST_PAIRS or any(set(pair) != {"HE", "IHC"} for pair in pairs.values()):
        raise ValueError("Repository manifest does not contain the 1,000 complete official test pairs")
    excluded = read_json(args.exclude_pairs) if args.exclude_pairs else []
    if (not isinstance(excluded, list) or any(not isinstance(key, str) for key in excluded)
            or len(set(excluded)) != len(excluded) or set(excluded) - pairs.keys()):
        raise ValueError("Exclusions must be a JSON list of unique official pair IDs")
    selection = sorted(source_holdout.test_ids if source_holdout else pairs.keys() - set(excluded))
    stems = sorted(Path(key).stem for key in selection)
    stem_hash = hashlib.sha256("\n".join(stems).encode()).hexdigest()
    if not source_holdout and not excluded and stem_hash != maps_protocol.TEST_STEM_SHA256:
        raise ValueError("Official test stems differ from the published MAPS list")
    rows = [(key, args.official_root / pairs[key]["HE"]["path"],
             args.official_root / pairs[key]["IHC"]["path"], pairs[key]) for key in selection]
    cohort_name = "maps_source_holdout" if source_holdout else "official_test"
    provenance = {"cohort": cohort_name, "manifest_sha256": sha256(MANIFEST),
                  "matched_stem_sha256": stem_hash, "excluded_pairs": sorted(excluded)}
    if source_holdout:
        provenance.update(maps_source_holdout_sha256=source_holdout.digest,
                          heldout_prefix_count=len(source_holdout.prefixes))
    return rows, provenance


def native_rgb(path, record, mpp):
    if record is None:
        with np.load(path, allow_pickle=False) as cache:
            rgb = cache["rgb"]
    else:
        verify_manifest_image(path, record)
        if float(record["mpp"]) != mpp:
            raise ValueError(f"Native inference requires canonical pixel spacing: {path}")
        with Image.open(path) as image:
            rgb = np.array(image.convert("RGB"))
    if rgb.dtype != np.uint8 or rgb.shape != (*SIZE, 3):
        raise ValueError(f"Expected a native 1024x1024 uint8 RGB image: {path}")
    return rgb


def image_seed(base_seed, pair_id, official):
    if not official:
        return base_seed
    token = f"{base_seed}:{pair_id}".encode("utf-8")
    return int.from_bytes(hashlib.sha256(token).digest()[:8], "big") & ((1 << 63) - 1)


@torch.inference_mode()
def predict_rgb(model, policy, rgb, marker, seed, *, protect_policy_white=False):
    he = torch.from_numpy(np.array(rgb, copy=True)).permute(2, 0, 1)[None].float().div(127.5).sub(1).to(marker.device)
    noise = torch.randn(he.shape[1:], generator=torch.Generator().manual_seed(seed))[None].to(marker.device)
    with torch.autocast(marker.device.type, enabled=False):
        return render_prediction_rgb8(model, he, marker, noise, policy, protect_policy_white=protect_policy_white)


def pearson(x, y):
    x = np.array(x, dtype=np.float64).ravel()
    y = np.array(y, dtype=np.float64).ravel()
    x -= x.mean()
    y -= y.mean()
    denom = np.linalg.norm(x) * np.linalg.norm(y)
    if denom == 0:
        raise ValueError("Pearson correlation is undefined for a constant input")
    return float(np.dot(x, y) / denom)


def image_scores(he, reference, prediction):
    import cv2
    from skimage.metrics import peak_signal_noise_ratio, structural_similarity

    return {
        "SSIM": float(structural_similarity(reference, prediction, channel_axis=2, data_range=255)),
        "PSNR": (math.inf if np.array_equal(reference, prediction)
                 else float(peak_signal_noise_ratio(reference, prediction, data_range=255))),
        "Rc_gray_Pearson": pearson(cv2.cvtColor(he, cv2.COLOR_RGB2GRAY),
                                   cv2.cvtColor(prediction, cv2.COLOR_RGB2GRAY)),
    }


def tissue_white_fraction(reference, prediction, tissue_od):
    tissue = optical_density(reference).max(axis=-1) >= tissue_od
    return float((prediction[tissue] == 255).any(axis=-1).mean()) if tissue.any() else None


def fiji_intden(source, expected, executable, stage, log):
    table = stage / f"{log.stem}.csv"
    done = table.with_suffix(".csv.done")
    macro = stage / "batch.ijm"
    shutil.copyfile(MACRO, macro)
    # Pass a trailing slash for both Unix and Windows paths.
    command = [str(executable.resolve()), "--jaunch-skip-console-check", "--allow-multiple",
               "-macro", str(macro), f"{source.as_posix()}/,{table.as_posix()}"]
    with log.open("w", encoding="utf-8") as stream:
        run = subprocess.run(command, stdout=stream, stderr=subprocess.STDOUT, timeout=3 * 3600)
    if not done.is_file() or done.read_text(encoding="utf-8").strip() != str(len(expected)):
        raise RuntimeError(f"Incomplete Fiji batch, exit {run.returncode}, see {log}")
    values = {}
    with table.open(encoding="utf-8-sig", newline="") as stream:
        for row in csv.DictReader(stream):
            stem = Path(row["filename"]).stem
            if stem in values:
                raise ValueError(f"Duplicate Fiji row: {stem}")
            if ((int(row["width"]), int(row["height"])) != SIZE or int(row["bit_depth"]) != 8
                    or float(row["area"]) != SIZE[0] * SIZE[1]):
                raise ValueError(f"Invalid Fiji image geometry or area: {stem}")
            value = float(row["IntDen"])
            if not 0 <= value <= 255 * SIZE[0] * SIZE[1]:
                raise ValueError(f"Invalid Fiji intensity: {stem}")
            values[stem] = value
    if set(values) != expected:
        raise ValueError("Fiji result IDs differ from the evaluation pairs")
    shutil.copyfile(table, log.with_suffix(".csv"))
    shutil.copyfile(done, log.with_suffix(".csv.done"))
    return values, run.returncode


def fid_backend():
    from scipy.linalg import sqrtm
    if "disp" not in signature(sqrtm).parameters:
        raise RuntimeError("pytorch-fid 0.3.0 requires SciPy below 1.18; install the maps dependencies")
    from pytorch_fid.fid_score import calculate_fid_given_paths
    from pytorch_fid.inception import FID_WEIGHTS_URL

    path = Path(torch.hub.get_dir()) / "checkpoints" / FID_WEIGHTS_URL.rsplit("/", 1)[-1]
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        torch.hub.download_url_to_file(FID_WEIGHTS_URL, str(path), hash_prefix=FID_WEIGHTS_SHA256)
    if sha256(path) != FID_WEIGHTS_SHA256:
        raise ValueError("Cached FID Inception weights do not match the reference weights")
    return calculate_fid_given_paths


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_mutually_exclusive_group(required=True)
    modes.add_argument("--dev-cache", type=Path)
    modes.add_argument("--official-root", type=Path, help="Local MIST root for a locked official test")
    for flag in ("checkpoint", "output", "fiji", "fiji-work-root"):
        parser.add_argument(f"--{flag}", type=Path, required=True)
    parser.add_argument("--split", type=Path)
    parser.add_argument("--exclude-pairs", type=Path, help="JSON array of official pair IDs, e.g. after debug exposure")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--seed", type=int, default=1234)
    parser.add_argument("--marker", default="HER2",
                        help="Configured marker to evaluate (e.g. HER2, KI67, ER, PR)")
    policy_mode = parser.add_mutually_exclusive_group()
    policy_mode.add_argument("--disable-policy", action="store_true")
    policy_mode.add_argument("--protect-policy-white", action="store_true",
                             help="Evaluate the inference pilot that rejects newly white pixels")
    parser.add_argument("--reuse-predictions", action="store_true", help="Retry metrics on hash-verified predictions")
    parser.add_argument("--use-ema", action="store_true",
                        help="Evaluate saved EMA generator U-Net weights (model_ema) instead of raw weights")
    parser.add_argument("--maps-protocol", action="store_true",
                        help="Require the completed MAPS epoch-50 checkpoint for the selected cohort")
    parser.add_argument("--maps-source-split", type=Path,
                        help="Evaluate the frozen source holdout instead of the full official cohort")
    args = parser.parse_args(argv)

    if args.maps_protocol and (not args.official_root or args.exclude_pairs or args.seed != maps_protocol.SEED):
        parser.error("--maps-protocol requires --official-root, seed 1234 and no per-case exclusions")
    if args.maps_source_split and not args.maps_protocol:
        parser.error("--maps-source-split requires --maps-protocol")
    with maps_protocol.fp32_no_tf32():
        evaluate(args)


def evaluate(args):
    if not args.fiji.is_file():
        raise FileNotFoundError(args.fiji)
    work = args.fiji_work_root.resolve()
    if not str(work).isascii() or "," in str(work):
        raise ValueError("The Fiji work directory must use ASCII and contain no commas")
    device = choose_device(args.device)
    model, policy, state = open_checkpoint(args.checkpoint, "cpu" if args.reuse_predictions else device)
    if args.use_ema:
        from morphoflow_ihc.engine import apply_model_ema
        apply_model_ema(model, state)
    if args.disable_policy and policy is None:
        raise ValueError("--disable-policy requires a policy checkpoint")
    run = state.get("run") or {}
    if args.disable_policy or run.get("zero_action"):
        policy = None
    if args.protect_policy_white and policy is None:
        raise ValueError("--protect-policy-white requires an active policy checkpoint")
    cfg = model.cfg
    model.eval()
    if policy is not None:
        policy.eval()
    holdout = maps_protocol.read_source_holdout(args.maps_source_split, cfg, MANIFEST) if args.maps_source_split else None
    if args.maps_protocol:
        maps_protocol.require_final_checkpoint(state, cfg, MANIFEST, holdout)
    rows, source = cohort(args, cfg, run, holdout)
    if len(rows) < 2:
        raise ValueError("FID and Rp require at least two paired images")
    # Official-root evaluations must preserve the source basename even for
    # interim checkpoints that cannot use the epoch-50 MAPS completion gate.
    # The MAPS protocol flag controls admission, not image identity/naming.
    stems = [Path(row[0]).stem if args.official_root else f"{index:04d}"
             for index, row in enumerate(rows)]
    if len(set(stems)) != len(stems):
        raise ValueError("Prediction names must be unique")
    source.update(checkpoint_sha256=sha256(args.checkpoint), checkpoint_stage=state["stage"],
                  checkpoint_step=state["step"], training_run=run, policy_enabled=policy is not None,
                  use_ema=bool(args.use_ema),
                  protect_policy_white=args.protect_policy_white,
                  comparison_protocol=maps_protocol.PROTOCOL if args.maps_protocol else None,
                  maps_source_commit=maps_protocol.SOURCE_COMMIT, inference_precision="FP32_no_TF32",
                  seed=args.seed, noise_seed_policy="per-pair SHA-256" if args.official_root else "shared development seed",
                  torch=str(torch.__version__), cuda=torch.version.cuda,
                  device=torch.cuda.get_device_name(device) if device.type == "cuda" else str(device),
                  inference_code_sha256={str(path.relative_to(ROOT)): sha256(path) for path in (
                      Path(__file__).resolve(), *sorted((ROOT / "morphoflow_ihc").glob("*.py")))})
    del state

    calculate_fid_given_paths = fid_backend()

    args.output.mkdir(parents=True, exist_ok=True)
    summary = args.output / "summary.json"
    if summary.exists():
        raise FileExistsError("Use a fresh output directory for a completed evaluation")
    prediction_dir = args.output / "predictions"
    meta_path = args.output / "prediction_provenance.json"
    marker_name = args.marker.upper()
    markers = torch.tensor([cfg.marker_id(marker_name)], device=device)
    if args.reuse_predictions:
        saved = read_json(meta_path)
        if saved["source"] != source:
            raise ValueError("Prediction provenance differs from this evaluation")
        expected_files = {f"{stem}.png" for stem in stems}
        if {p.name for p in prediction_dir.iterdir()} != expected_files or len(saved["pairs"]) != len(rows):
            raise ValueError("Prediction directory differs from the original case list")
    else:
        prediction_dir.mkdir(exist_ok=False)

    work.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix="maps-", dir=work) as temporary:
        stage = Path(temporary)
        reference_dir = stage / "references"
        reference_dir.mkdir()
        pairs, scores, stain_scores = [], [], []
        for index, (stem, (pair_id, he_path, reference_path, manifest_rows)) in enumerate(zip(stems, rows)):
            filename = f"{stem}.png"
            prediction_path = prediction_dir / filename
            seed = image_seed(args.seed, pair_id, bool(args.official_root))
            he = native_rgb(he_path, None if manifest_rows is None else manifest_rows["HE"], cfg.pixel_size_um)
            reference = native_rgb(reference_path, None if manifest_rows is None else manifest_rows["IHC"], cfg.pixel_size_um)
            metadata = {"pair_id": pair_id, "image_seed": seed, "prediction_file": filename,
                        "he_sha256": sha256(he_path) if manifest_rows is None else manifest_rows["HE"]["sha256"],
                        "ihc_sha256": sha256(reference_path) if manifest_rows is None else manifest_rows["IHC"]["sha256"]}
            if args.reuse_predictions:
                metadata["prediction_sha256"] = sha256(prediction_path)
                if metadata != saved["pairs"][index]:
                    raise ValueError(f"Input or prediction hashes differ for {pair_id}")
                with Image.open(prediction_path) as raw:
                    if raw.size != SIZE or raw.mode != "RGB" or raw.format != "PNG":
                        raise ValueError(f"Prediction is not a native RGB PNG: {pair_id}")
                    prediction = np.array(raw)
            else:
                prediction = predict_rgb(model, policy, he, markers, seed,
                                         protect_policy_white=args.protect_policy_white)
                write_png(prediction_path, prediction)
                metadata["prediction_sha256"] = sha256(prediction_path)
            pairs.append(metadata)
            if manifest_rows is None:
                write_png(reference_dir / filename, reference)
            else:
                shutil.copyfile(reference_path, reference_dir / (stem + reference_path.suffix.lower()))
            stain_score = stain_distribution_metrics(reference, prediction, cfg, marker=marker_name)
            stain_scores.append(stain_score)
            scores.append({"pair_id": pair_id, **image_scores(he, reference, prediction),
                           "tissue_white_fraction": tissue_white_fraction(reference, prediction, cfg.tissue_od),
                           **stain_score})
            if (index + 1) % 25 == 0 or index + 1 == len(rows):
                print(f"Processed {index + 1}/{len(rows)} pairs", flush=True)
        if not args.reuse_predictions:
            write_json(meta_path, {"source": source, "pairs": pairs})
        del model, policy
        fid = float(calculate_fid_given_paths([str(prediction_dir), str(reference_dir)],
                                             batch_size=4, device=device, dims=2048, num_workers=0))
        expected = set(stems)
        real, real_exit = fiji_intden(reference_dir, expected, args.fiji, stage, args.output / "reference_fiji.log")
        generated_stage = stage / "generated"
        generated_stage.mkdir()
        for stem in expected:
            src = prediction_dir / f"{stem}.png"
            shutil.copyfile(src, generated_stage / src.name)
        generated, generated_exit = fiji_intden(generated_stage, expected, args.fiji, stage,
                                               args.output / "generated_fiji.log")

    for stem, score in zip(stems, scores):
        score.update(real_IHC_Fiji_IntDen=real[stem], generated_IHC_Fiji_IntDen=generated[stem])
    rc = float(np.mean([row["Rc_gray_Pearson"] for row in scores]))
    rp = pearson([row["real_IHC_Fiji_IntDen"] for row in scores],
                 [row["generated_IHC_Fiji_IntDen"] for row in scores])
    psnr = float(np.mean([row["PSNR"] for row in scores]))
    ssim = float(np.mean([row["SSIM"] for row in scores]))
    tissue_white = [row["tissue_white_fraction"] for row in scores if row["tissue_white_fraction"] is not None]
    if not all(math.isfinite(value) for value in (fid, rc, rp, ssim)) or math.isnan(psnr):
        raise ValueError("Evaluation produced a nonfinite metric")
    csv_path = args.output / "per_image_metrics.csv"
    with csv_path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(scores[0]))
        writer.writeheader()
        writer.writerows(scores)
    write_json(summary, {
        **source, "n_pairs": len(rows), "native_size_px": list(SIZE),
        "metrics": {"SSIM": ssim, "PSNR": "Infinity" if math.isinf(psnr) else psnr,
                    "FID": fid, "Rave": (rc + rp) / 2},
        "stain_distribution_metrics": aggregate_stain_metrics(stain_scores),
        "stain_metric_scope": (
            "Paired-image diagnostics: DAB amount/histogram and coarse blocks; "
            "not cell-level or membrane localization. Serial-section registration can affect scores."
        ),
        "Rave_components": {"Rc": rc, "Rp": rp},
        "diagnostics": {"tissue_white_fraction": float(np.mean(tissue_white)) if tissue_white else None,
                        "tissue_white_evaluable_pairs": len(tissue_white), "tissue_od": cfg.tissue_od},
        "backend": {"pytorch-fid": version("pytorch-fid"), "FID_dimensions": 2048,
                    "torchvision": version("torchvision"), "scikit-image": version("scikit-image"),
                    "scipy": version("scipy"), "fid_weights_sha256": FID_WEIGHTS_SHA256,
                    "opencv": __import__("cv2").__version__, "fiji_calibration": "Uncalibrated OD",
                    "fiji_launcher_sha256": sha256(args.fiji),
                    "fiji_macro_sha256": sha256(MACRO), "fiji_exit_codes": [real_exit, generated_exit]},
        "prediction_provenance_sha256": sha256(meta_path), "per_image_metrics_sha256": sha256(csv_path),
    })
    for tag, code in (("reference", real_exit), ("generated", generated_exit)):
        if code:
            print(f"Fiji {tag} exited {code} after valid completion and CSV checks", flush=True)
    print(summary)


if __name__ == "__main__":
    main()
