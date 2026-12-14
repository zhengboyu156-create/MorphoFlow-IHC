from pathlib import Path

import pytest

from scripts.validate_formal_stain_config import validate_config


def test_formal_stain_palette_profile_is_explicit_and_validated():
    root = Path(__file__).resolve().parents[1]
    path = root / "configs" / "mist_her2_formal_ppo1_stain_palette.json"
    result = validate_config(path)
    cfg = result["effective_config"]
    assert cfg["stain_palette_constraint"] is True
    assert cfg["stain_source_noise"] == 0.05
    assert cfg["flow_objective"] == "phase_regional_od_detail"
    assert cfg["policy_control_space"] == "dab_only"
    assert cfg["flow_dab_mass_weight"] == 0.0
    assert result["quality_status"] == "unverified"
    assert "6.24" in result["known_palette_projection_risk"]
    assert len(result["config_sha256"]) == 64


def test_old_all_channel_formal_config_is_rejected_by_stain_profile_guard():
    root = Path(__file__).resolve().parents[1]
    old = root / "configs" / "mist_her2_formal_ppo1.json"
    with pytest.raises(ValueError, match="stain_palette_constraint"):
        validate_config(old)
