"""Validate the combined, color-constrained spatial-DAB formal profile."""

from argparse import ArgumentParser
from dataclasses import asdict
import hashlib
import json
from pathlib import Path
import sys

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from morphoflow_ihc.config import read_config


REQUIRED = {
    "markers": {"HER2": 0.35},
    "crop": 512,
    "region": 32,
    "reward_region": 128,
    "flow_region": 16,
    "flow_objective": "phase_regional_od_expression",
    "flow_space": "stain",
    "stain_source_noise": 0.05,
    "stain_inward_gradient": True,
    "stain_palette_constraint": True,
    "align_auxiliary_gradients": True,
    "policy_control_space": "dab_only",
    "policy_reward_mode": "regional_mass",
    "policy_trajectory_mode": "full_path_counterfactual",
    "policy_total_correction_budget": True,
    "policy_stain_gamut_guard": False,
    "flow_dab_mass_weight": 0.0,
    "flow_dab_spatial_weight": 0.125,
    "policy_dab_spatial_weight": 0.25,
    "dab_alignment_max_shift": 16,
    "dab_alignment_tile_size": 128,
    "nce_weight": 1.0,
    "adversarial_weight": 1.0,
    "critic_label_smoothing": 0.1,
    "ode_steps": 4,
    "edge_aware_patchnce": True,
    "antialias_resampling": True,
    "antialias_filter": "binomial3",
}


def validate_config(path: Path) -> dict:
    path = Path(path)
    raw = json.loads(path.read_text(encoding="utf-8"))
    cfg = read_config(path)
    missing = sorted(set(REQUIRED) - set(raw))
    mismatches = [
        f"{name}={getattr(cfg, name)!r} (expected {expected!r})"
        for name, expected in REQUIRED.items()
        if getattr(cfg, name) != expected
    ]
    if missing or mismatches:
        details = []
        if missing:
            details.append("missing explicit fields: " + ", ".join(missing))
        details.extend(mismatches)
        raise ValueError("Formal spatial-DAB/palette profile mismatch: " + "; ".join(details))
    return {
        "profile": "mist_her2_formal_spatial_dab_palette_v1",
        "quality_status": "unverified",
        "known_palette_projection_risk": (
            "A prior direct MIST-HER2 audit measured a mean Lab a* increase of 6.24 "
            "from this fixed H/DAB projection alone. This validator checks config "
            "identity only; it does not establish color fidelity or image quality."
        ),
        "config_path": str(path.resolve()),
        "config_sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
        "effective_config": asdict(cfg),
    }


def main(argv=None) -> int:
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("config", type=Path)
    args = parser.parse_args(argv)
    try:
        result = validate_config(args.config)
    except (OSError, ValueError, TypeError) as exc:
        parser.error(str(exc))
    print(json.dumps(result, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
