import json
from pathlib import Path

import pytest

from scripts.validate_formal_spatial_dab_palette_config import validate_config


def test_combined_formal_spatial_dab_palette_config_is_explicit_and_validated():
    root = Path(__file__).resolve().parents[1]
    path = root / "configs" / "mist_her2_formal_spatial_dab_palette.json"
    result = validate_config(path)
    cfg = result["effective_config"]
    assert cfg["stain_palette_constraint"] is True
    assert cfg["flow_dab_spatial_weight"] == 0.125
    assert cfg["policy_dab_spatial_weight"] == 0.25
    assert cfg["flow_objective"] == "phase_regional_od_expression"
    assert result["quality_status"] == "unverified"
    assert "6.24" in result["known_palette_projection_risk"]
    assert len(result["config_sha256"]) == 64


@pytest.mark.parametrize("key,value", [
    ("stain_palette_constraint", False),
    ("flow_dab_spatial_weight", 0.0),
    ("policy_dab_spatial_weight", 0.0),
    ("flow_objective", "phase_regional_od_detail"),
])
def test_combined_formal_config_rejects_silent_objective_drift(tmp_path, key, value):
    root = Path(__file__).resolve().parents[1]
    source = root / "configs" / "mist_her2_formal_spatial_dab_palette.json"
    config = json.loads(source.read_text(encoding="utf-8"))
    config[key] = value
    path = tmp_path / "config.json"
    path.write_text(json.dumps(config), encoding="utf-8")
    with pytest.raises(ValueError, match="Formal spatial-DAB/palette profile mismatch"):
        validate_config(path)
