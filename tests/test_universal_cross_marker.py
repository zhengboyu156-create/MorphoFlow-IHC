from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest
import torch

from morphoflow_ihc.config import read_config
from morphoflow_ihc.data import _jitter_he_stain
from morphoflow_ihc.engine import flow_optimizers, flow_update
from morphoflow_ihc.model import StainFlow, VelocityPolicy
from morphoflow_ihc.morphology import morphology_channels
from morphoflow_ihc.spatial_dab import prepare_spatial_dab_target, spatial_dab_error
from morphoflow_ihc.stain_metrics import stain_distribution_metrics
from morphoflow_ihc.trajectory import (
    collect,
    policy_update,
    prepare_paired_dab_targets,
    rgb_to_dab,
    sample_rgb,
)


def _synth_tissue_rgb(cfg, h_map, dab_map=None, e_map=None):
    h = torch.tensor(cfg.stain_h, dtype=torch.float32)
    h = h / h.norm()
    od = h_map * h.view(1, 3, 1, 1)
    if dab_map is not None:
        d = torch.tensor(cfg.stain_d, dtype=torch.float32)
        d = d / d.norm()
        od = od + dab_map * d.view(1, 3, 1, 1)
    if e_map is not None:
        e = torch.tensor(cfg.stain_e, dtype=torch.float32)
        e = e / e.norm()
        od = od + e_map * e.view(1, 3, 1, 1)
    rgb01 = ((256.0 * torch.exp(-od) - 1.0) / 255.0).clamp(0.0, 1.0)
    return rgb01 * 2.0 - 1.0


def test_tissue_quantile_morphology_is_background_and_center_gain_invariant():
    cfg_quant = read_config(Path(__file__).resolve().parents[1] / "configs/universal_ihc_v2.json")
    cfg_legacy = replace(cfg_quant, morphology_norm_mode="image_mean")

    # Tissue block (32x32) with nuclei (H=1.2) and cytoplasm (H=0.3).
    h_small = torch.full((1, 1, 32, 32), 0.3)
    h_small[:, :, 8:24, 8:24] = 1.2
    img_small = _synth_tissue_rgb(cfg_quant, h_small)

    # Pad with 3x white glass background (64x64) -> simulates 512 vs 1024 background ratio shift.
    img_padded = torch.ones((1, 3, 64, 64))
    img_padded[:, :, :32, :32] = img_small

    feat_q_small = morphology_channels(img_small, cfg_quant, "HE")
    feat_q_pad = morphology_channels(img_padded, cfg_quant, "HE")[:, :, :32, :32]
    torch.testing.assert_close(feat_q_small[:, 0, 4:28, 4:28], feat_q_pad[:, 0, 4:28, 4:28], atol=1e-4, rtol=1e-4)

    # Legacy image_mean shifts drastically (~4x) when background fraction changes!
    feat_l_small = morphology_channels(img_small, cfg_legacy, "HE")
    feat_l_pad = morphology_channels(img_padded, cfg_legacy, "HE")[:, :, :32, :32]
    assert (feat_l_small[:, 0, 8:24, 8:24] - feat_l_pad[:, 0, 8:24, 8:24]).abs().mean().item() > 1.0

    # External-center H stain gain shift (1.8x stronger H): tissue_quantile stays invariant.
    img_shifted = _synth_tissue_rgb(cfg_quant, h_small * 1.8)
    feat_q_shifted = morphology_channels(img_shifted, cfg_quant, "HE")
    torch.testing.assert_close(feat_q_small[:, 0], feat_q_shifted[:, 0], atol=2e-2, rtol=2e-2)


def test_he_stain_jitter_is_deterministic_and_bounded():
    cfg = read_config(Path(__file__).resolve().parents[1] / "configs/universal_ihc_v2.json")
    he = torch.rand(3, 64, 64) * 1.4 - 0.7
    g1 = torch.Generator().manual_seed(77)
    g2 = torch.Generator().manual_seed(77)
    j1 = _jitter_he_stain(he, cfg, g1)
    j2 = _jitter_he_stain(he, cfg, g2)
    torch.testing.assert_close(j1, j2)
    assert j1.min().item() >= -1.0 and j1.max().item() <= 1.0
    assert (j1 - he).abs().mean().item() > 1e-3


def test_od_universal_penalizes_nuclear_vs_extranuclear_compartment_swap():
    cfg = replace(
        read_config(Path(__file__).resolve().parents[1] / "configs/universal_ihc_v2.json"),
        crop=64, region=8, reward_region=32, context=16, overlap=8,
        channel_mult=(1, 1), flow_region=8, dab_alignment_max_shift=4, dab_alignment_tile_size=32,
        dab_alignment_confidence_mode="reciprocal_peak",
    )
    # Create synthetic tissue with nuclear H-rich half (left) and stroma H-low half (right).
    h_map = torch.full((1, 1, 64, 64), 0.25)
    h_map[:, :, :, :32] = 1.4
    e_map = torch.full((1, 1, 64, 64), 0.2)
    # Nuclear marker (e.g. Ki67/ER/PR): DAB strictly inside H-rich nuclei (left half).
    dab_nuclear = torch.zeros_like(h_map)
    dab_nuclear[:, :, :, :32] = 0.8
    # Wrong prediction: identical total DAB mass placed in extranuclear stroma (right half).
    dab_stromal = torch.zeros_like(h_map)
    dab_stromal[:, :, :, 32:] = 0.8

    he = _synth_tissue_rgb(cfg, h_map, e_map=e_map)
    ref_ihc = _synth_tissue_rgb(cfg, h_map, dab_map=dab_nuclear)
    ref_dab = rgb_to_dab(ref_ihc, cfg)
    target = prepare_spatial_dab_target(he, ref_ihc, ref_dab, cfg, torch.tensor([cfg.marker_id("KI67")]))
    assert target.compartment_targets is not None and target.he_compartments is not None
    err_correct = spatial_dab_error(dab_nuclear, target).item()
    err_swapped = spatial_dab_error(dab_stromal, target).item()
    assert err_swapped > err_correct + 0.1


def test_universal_multimarker_joint_training_and_inference():
    cfg = replace(
        read_config(Path(__file__).resolve().parents[1] / "configs/universal_ihc_v2.json"),
        crop=64, region=8, reward_region=32, context=16, overlap=8,
        channel_mult=(1, 1), flow_region=8, dab_alignment_max_shift=4, dab_alignment_tile_size=32,
        dab_alignment_confidence_mode="reciprocal_peak",
    )
    torch.manual_seed(42)
    model = StainFlow(cfg)
    policy = VelocityPolicy(cfg)
    opt, critic_opt = flow_optimizers(model)
    p_opt = torch.optim.AdamW(policy.parameters(), lr=cfg.rl_lr, weight_decay=0.0)

    # Cycle through membrane (HER2) and nuclear (KI67, ER, PR) markers in one shared model.
    for marker_name in ("HER2", "KI67", "ER", "PR"):
        marker = torch.tensor([cfg.marker_id(marker_name)])
        he = torch.rand(1, 3, 64, 64) * 1.4 - 0.7
        ref = torch.rand_like(he) * 1.4 - 0.7
        targets = prepare_paired_dab_targets(ref, he, marker, cfg, need_spatial=True, need_tissue_masks=True)
        model.eval().requires_grad_(False)
        with torch.no_grad():
            exp = collect(model, policy, he, ref, marker, paired_targets=targets)
        p_stats = policy_update(policy, p_opt, exp, cfg)
        model.train().requires_grad_(True)
        f_stats = flow_update(model, opt, critic_opt, ref, he, marker, policy=policy, amp="fp32", paired_targets=targets)
        assert f_stats["generator_update_skipped"] == 0
        assert f_stats["critic_update_skipped"] == 0
        assert torch.isfinite(torch.tensor(p_stats["reward"]))
        with torch.no_grad():
            out = sample_rgb(model.eval(), he, marker, torch.randn_like(he), policy.eval())
            assert out.shape == he.shape and torch.isfinite(out).all()
        model.train()


def test_stain_distribution_metrics_respects_explicit_marker_threshold():
    cfg = replace(
        read_config(Path(__file__).resolve().parents[1] / "configs/universal_ihc_v2.json"),
        markers={"HER2": 0.35, "KI67": 0.80},
    )
    ref = np.full((32, 32, 3), 120, dtype=np.uint8)
    pred = np.full((32, 32, 3), 140, dtype=np.uint8)
    m_her2 = stain_distribution_metrics(ref, pred, cfg, marker="HER2")
    m_ki67 = stain_distribution_metrics(ref, pred, cfg, marker="KI67")
    assert set(m_her2) == set(m_ki67)
    assert m_her2["dab_expression_weighted_mae_4x4"] >= 0
    assert m_ki67["dab_expression_weighted_mae_4x4"] >= 0
    with pytest.raises(ValueError, match="Unknown marker"):
        stain_distribution_metrics(ref, pred, cfg, marker="UNKNOWN")
