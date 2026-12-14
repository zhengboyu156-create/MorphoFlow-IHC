"""Validate the spatial-DAB profile without fixed H/DAB palette projection."""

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
from scripts.validate_formal_spatial_dab_palette_config import REQUIRED as PALETTE_REQUIRED


REQUIRED = {**PALETTE_REQUIRED, "stain_palette_constraint": False}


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
        raise ValueError("Formal spatial-DAB profile mismatch: " + "; ".join(details))
    return {
        "profile": "mist_her2_formal_spatial_dab_unprojected_v1",
        "quality_status": "unverified",
        "known_palette_projection_risk": (
            "Fixed H/DAB projection is disabled because a prior MIST-HER2 audit measured "
            "a mean Lab a* increase of 6.24 on projected reference tiles. This profile "
            "avoids that deterministic projection path; it does not guarantee color fidelity."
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
