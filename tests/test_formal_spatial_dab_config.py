import json
from pathlib import Path

import pytest

from scripts.validate_formal_spatial_dab_config import validate_config


def test_spatial_dab_profile_disables_known_fixed_palette_projection():
    root = Path(__file__).resolve().parents[1]
    path = root / "configs" / "mist_her2_spatial_dab.json"
    result = validate_config(path)
    cfg = result["effective_config"]
    assert cfg["stain_palette_constraint"] is False
    assert cfg["flow_dab_spatial_weight"] == 0.125
    assert cfg["policy_dab_spatial_weight"] == 0.25
    assert cfg["flow_objective"] == "phase_regional_od_expression"
    assert result["quality_status"] == "unverified"
    assert "6.24" in result["known_palette_projection_risk"]
    assert len(result["config_sha256"]) == 64


def test_spatial_dab_profile_rejects_reenabled_palette_projection(tmp_path):
    root = Path(__file__).resolve().parents[1]
    source = root / "configs" / "mist_her2_spatial_dab.json"
    config = json.loads(source.read_text(encoding="utf-8"))
    config["stain_palette_constraint"] = True
    path = tmp_path / "config.json"
    path.write_text(json.dumps(config), encoding="utf-8")
    with pytest.raises(ValueError, match="Formal spatial-DAB profile mismatch"):
        validate_config(path)
