"""Fixed MAPS comparison settings for the MIST HER2 experiment."""

from contextlib import contextmanager
from dataclasses import dataclass
import hashlib
import json
from pathlib import Path
import random

import torch

from .config import Config
from .data import _manifest_rows, sha256


MANIFEST = Path(__file__).resolve().parents[1] / "datasets/MIST_HER2/manifest.csv"
PROTOCOL = "maps-mist-her2-v1"
SOURCE_COMMIT = "38074ab423a69401a4f4aa8885b01d6250b1a054"
NATIVE_SIZE = (1024, 1024)
TRAIN_PAIRS = 4642
TEST_PAIRS = 1000
TEST_STEM_SHA256 = "a47a9ac7f92f668788afc9110d85c67cff02df068181f6e43b8e57446d5e11f5"
CROP_SIZE = 512
SEED = 1234
CONSTANT_EPOCHS = 40
DECAY_EPOCHS = 10
EPOCHS = CONSTANT_EPOCHS + DECAY_EPOCHS
POLICY_TRAJECTORY_MODE = "full_path_counterfactual"


def manifest_content_sha256(path):
    """Hash manifest content independently of LF versus CRLF checkout conversion."""
    raw = Path(path).read_bytes()
    canonical = raw.replace(b"\r\n", b"\n").replace(b"\r", b"\n")
    return hashlib.sha256(canonical).hexdigest()


def manifest_sha256_variants(path):
    """Return raw, LF, and CRLF hashes for a manifest with identical CSV content."""
    raw = Path(path).read_bytes()
    canonical = raw.replace(b"\r\n", b"\n").replace(b"\r", b"\n")
    crlf = canonical.replace(b"\n", b"\r\n")
    return {hashlib.sha256(content).hexdigest() for content in (raw, canonical, crlf)}


@dataclass(frozen=True)
class SourceHoldout:
    digest: str
    prefixes: tuple[str, ...]
    train_ids: frozenset[str]
    test_ids: frozenset[str]


def source_prefix(pair_id):
    return pair_id.split("/", 1)[0]


def official_ids(cfg, manifest):
    train, test = set(), set()
    for row in _manifest_rows(manifest, cfg):
        (train if row["source_cohort"] == "official_train" else test).add(row["pair_id"])
    return train, test


def write_source_holdout(path, count, seed, excluded=()):
    train, test = official_ids(Config(markers={"HER2": 0.35}), MANIFEST)
    shared = {source_prefix(key) for key in train} & {source_prefix(key) for key in test}
    excluded = set(excluded)
    if excluded - shared or not 1 <= count <= len(shared - excluded) or count >= len(shared):
        raise ValueError("Use valid shared source prefixes and leave sources for training")
    prefixes = sorted(random.Random(seed).sample(sorted(shared - excluded), count))
    if sum(source_prefix(key) in prefixes for key in test) < 2:
        raise ValueError("The selected sources have fewer than two test pairs; choose more prefixes")
    record = {
        "protocol": PROTOCOL,
        "training_manifest_sha256": manifest_content_sha256(MANIFEST),
        "seed": seed,
        "heldout_prefixes": prefixes,
        "excluded_prefixes": sorted(excluded),
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x", encoding="utf-8") as stream:
        stream.write(json.dumps(record, indent=2) + "\n")


def read_source_holdout(path, cfg, manifest=None):
    manifest = MANIFEST if manifest is None else manifest
    if manifest_content_sha256(manifest) != manifest_content_sha256(MANIFEST):
        raise ValueError("The source holdout requires the bundled MIST HER2 manifest")
    record = json.loads(path.read_text(encoding="utf-8"))
    if (not isinstance(record, dict) or record.get("protocol") != PROTOCOL
            or record.get("training_manifest_sha256") not in manifest_sha256_variants(manifest)):
        raise ValueError("The source holdout belongs to a different MAPS protocol or manifest")
    prefixes = record.get("heldout_prefixes")
    if (not isinstance(prefixes, list) or not prefixes or any(not isinstance(p, str) for p in prefixes)
            or prefixes != sorted(set(prefixes))):
        raise ValueError("The source holdout requires a sorted list of unique prefixes")
    train, test = official_ids(cfg, manifest)
    shared = {source_prefix(key) for key in train} & {source_prefix(key) for key in test}
    reserved = set(prefixes)
    if reserved - shared or reserved == shared:
        raise ValueError("Use valid shared source prefixes and leave sources for training")
    train_ids = frozenset(key for key in train if source_prefix(key) not in reserved)
    test_ids = frozenset(key for key in test if source_prefix(key) in reserved)
    if len(test_ids) < 2:
        raise ValueError("The source holdout needs at least two test pairs for FID and Rp")
    return SourceHoldout(sha256(path), tuple(prefixes), train_ids, test_ids)


@contextmanager
def fp32_no_tf32():
    matmul_mode = torch.get_float32_matmul_precision()
    cudnn_tf32 = torch.backends.cudnn.allow_tf32
    try:
        torch.set_float32_matmul_precision("highest")
        torch.backends.cudnn.allow_tf32 = False
        yield
    finally:
        torch.set_float32_matmul_precision(matmul_mode)
        torch.backends.cudnn.allow_tf32 = cudnn_tf32


def training_provenance(args, cfg, dataset, source_holdout=None):
    if (set(cfg.markers) != {"HER2"} or cfg.crop != CROP_SIZE or args.batch != 1
            or args.seed != SEED or args.epochs != EPOCHS or args.amp != "fp32"
            or cfg.policy_trajectory_mode != POLICY_TRAJECTORY_MODE):
        raise ValueError(
            "MAPS MIST HER2 formal training locks a 512px crop, batch 1, seed 1234, "
            "50 epochs, FP32 and full_path_counterfactual PPO"
        )
    manifest_digest = manifest_content_sha256(MANIFEST)
    if dataset.manifest_sha256 not in manifest_sha256_variants(MANIFEST):
        raise ValueError("The MAPS cache manifest differs from the bundled manifest content")
    expected = source_holdout.train_ids if source_holdout else official_ids(cfg, MANIFEST)[0]
    split_digest = source_holdout.digest if source_holdout else None
    if ((not source_holdout and len(expected) != TRAIN_PAIRS)
            or getattr(dataset, "maps_source_holdout_sha256", None) != split_digest
            or {row["pair_id"] for row in dataset.entries} != expected
            or any(row.get("source_cohort") != "official_train" for row in dataset.entries)):
        raise ValueError("MAPS training requires the cache prepared for this source holdout" if source_holdout else
                         "MAPS training requires all 4,642 official trainA/trainB pairs from the bundled manifest")
    return {
        "comparison_protocol": PROTOCOL,
        "policy_trajectory_mode": POLICY_TRAJECTORY_MODE,
        "training_manifest_sha256": manifest_digest,
        "cache_manifest_sha256": dataset.manifest_sha256,
        "train_pairs": len(expected),
        "training_augmentation": "paired-native-random-crop-horizontal-flip",
        "tf32": False,
        **({"maps_source_holdout_sha256": split_digest} if source_holdout else {}),
    }


def require_final_checkpoint(state, cfg, manifest=MANIFEST, source_holdout=None):
    run = state.get("run") or {}
    train_pairs = len(source_holdout.train_ids) if source_holdout else TRAIN_PAIRS
    expected = {
        "comparison_protocol": PROTOCOL,
        "schedule": "joint_flow_ppo_each_batch_v1",
        "training_manifest_sha256": manifest_content_sha256(manifest),
        "train_pairs": train_pairs,
        "maps_source_holdout_sha256": source_holdout.digest if source_holdout else None,
        "epochs": EPOCHS,
        "decay_epochs": DECAY_EPOCHS,
        "seed": SEED,
        "batch": 1,
        "amp": "torch.float32",
        "tf32": False,
        "policy_trajectory_mode": POLICY_TRAJECTORY_MODE,
    }
    if run.get("cache_manifest_sha256") not in manifest_sha256_variants(manifest):
        raise ValueError("The checkpoint cache manifest differs from the official manifest content")
    if (state["stage"] != "rl" or state["step"] != EPOCHS * train_pairs
            or set(cfg.markers) != {"HER2"} or cfg.crop != CROP_SIZE
            or cfg.policy_trajectory_mode != POLICY_TRAJECTORY_MODE
            or any(run.get(key) != value for key, value in expected.items())):
        raise ValueError("The MAPS comparison requires a completed epoch-50 MAPS-protocol checkpoint")
