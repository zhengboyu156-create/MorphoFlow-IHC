"""Fixed MAPS comparison settings for the MIST HER2 experiment."""

from contextlib import contextmanager
from pathlib import Path

import torch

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


def training_provenance(args, cfg, dataset):
    if (set(cfg.markers) != {"HER2"} or cfg.crop != CROP_SIZE or args.batch != 1
            or args.seed != SEED or args.epochs != EPOCHS or args.amp != "fp32"):
        raise ValueError("MAPS MIST HER2 requires a 512px crop, batch 1, seed 1234, 50 epochs and FP32")
    manifest_digest = sha256(MANIFEST)
    expected = {row["pair_id"] for row in _manifest_rows(MANIFEST, cfg)
                if row["source_cohort"] == "official_train"}
    if (dataset.manifest_sha256 != manifest_digest or len(expected) != TRAIN_PAIRS
            or {row["pair_id"] for row in dataset.entries} != expected
            or any(row.get("source_cohort") != "official_train" for row in dataset.entries)):
        raise ValueError("MAPS training requires all 4,642 official trainA/trainB pairs from the bundled manifest")
    return {
        "comparison_protocol": PROTOCOL,
        "training_manifest_sha256": manifest_digest,
        "train_pairs": TRAIN_PAIRS,
        "training_augmentation": "paired-native-random-crop-horizontal-flip",
        "tf32": False,
    }


def require_final_checkpoint(state, cfg, manifest=MANIFEST):
    run = state.get("run") or {}
    expected = {
        "comparison_protocol": PROTOCOL,
        "schedule": "joint_flow_ppo_each_batch_v1",
        "training_manifest_sha256": sha256(manifest),
        "train_pairs": TRAIN_PAIRS,
        "epochs": EPOCHS,
        "decay_epochs": DECAY_EPOCHS,
        "seed": SEED,
        "batch": 1,
        "amp": "torch.float32",
        "tf32": False,
    }
    if (state["stage"] != "rl" or state["step"] != EPOCHS * TRAIN_PAIRS
            or set(cfg.markers) != {"HER2"} or cfg.crop != CROP_SIZE
            or any(run.get(key) != value for key, value in expected.items())):
        raise ValueError("The MAPS comparison requires a completed epoch-50 MAPS-protocol checkpoint")
