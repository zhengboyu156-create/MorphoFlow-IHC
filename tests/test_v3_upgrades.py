"""CPU unit tests for v3 upgrades: free adversarial anchor, sqrt_tail DAB, EMA-Rp, larger critic."""
from dataclasses import replace
from pathlib import Path

import pytest
import torch

from morphoflow_ihc.anchored import anchored_update
from morphoflow_ihc.config import read_config
from morphoflow_ihc.engine import flow_optimizers, flow_update
from morphoflow_ihc.flow_losses import EMAPearsonRpLoss, endpoint_tissue_dab_mass_loss
from morphoflow_ihc.model import IHCCritic, StainFlow

ROOT = Path(__file__).resolve().parents[1]


def test_anchored_update_free_adv_admits_realism_gradient_without_dab_projection():
    torch.manual_seed(0)
    cfm = torch.tensor([1.0, 0.0, 0.0], dtype=torch.float64)
    dab = torch.tensor([0.0, 5.0, 0.0], dtype=torch.float64)
    nce = torch.tensor([0.0, 0.0, 0.5], dtype=torch.float64)
    # Adversarial gradient opposes DAB direction (e.g. sharpening blurry averages).
    adv = torch.tensor([0.0, -3.0, 0.0], dtype=torch.float64)

    blocked, _ = anchored_update(cfm, dab, nce + adv)
    # In legacy cfm_anchor, adv opposing dab is completely removed -> y >= 0.
    assert blocked[1].item() >= 0.0

    freed, stats = anchored_update(cfm, dab, nce, adv=adv, free_adv_max_ratio=2.0)
    assert stats["adv_grad_norm"].item() == pytest.approx(3.0)
    assert stats["adv_retained_grad_norm"].item() == pytest.approx(2.0)
    # safe=(0,1,0), other=(0,0,0.5) -> residual norm sqrt(1.25), scaled to 1.0:
    # y_safe = 1/sqrt(1.25) = 0.894427..., plus free adv -2.0 -> -1.1055728...
    assert freed[1].item() == pytest.approx(1.0 / (1.25 ** 0.5) - 2.0, abs=1e-6)

    # Critical safety invariant: free_adv MUST NEVER oppose the primary CFM anchor.
    adv_opposing_cfm = torch.tensor([-10.0, -3.0, 0.0], dtype=torch.float64)
    freed2, _ = anchored_update(cfm, dab, nce, adv=adv_opposing_cfm, free_adv_max_ratio=0.5)
    assert torch.dot(freed2 - cfm, cfm).item() >= -1e-12
    assert freed2[0].item() == pytest.approx(1.0, abs=1e-6)


def test_sqrt_tail_emphasizes_strong_positive_q4_more_than_asinh():
    scale = torch.tensor([0.35])
    mask = torch.ones(1, 1, 8, 8, dtype=torch.bool)
    # Reference: low stroma + strong 3+ positive tail
    ref = torch.linspace(0.05, 1.8, 64).view(1, 1, 8, 8)
    pred_asinh = (ref * 0.5).clone().requires_grad_(True)
    pred_sqrt = (ref * 0.5).clone().requires_grad_(True)

    loss_a = endpoint_tissue_dab_mass_loss(pred_asinh, ref, mask, mask, scale, loss_mode="asinh")
    loss_s = endpoint_tissue_dab_mass_loss(pred_sqrt, ref, mask, mask, scale, loss_mode="sqrt_tail")
    g_a, = torch.autograd.grad(loss_a, pred_asinh)
    g_s, = torch.autograd.grad(loss_sqrt := loss_s, pred_sqrt)
    # Compare ratio of high-tail gradient magnitude to low-tail gradient magnitude.
    ratio_a = g_a.flatten()[-16:].abs().mean() / g_a.flatten()[:16].abs().mean()
    ratio_s = g_s.flatten()[-16:].abs().mean() / g_s.flatten()[:16].abs().mean()
    assert ratio_s > ratio_a * 2.0


def test_ema_pearson_rp_loss_is_per_marker_finite_and_improves_correlation():
    rp = EMAPearsonRpLoss(num_markers=2, queue_size=32, min_samples=8, std_weight=0.25)
    # Warmup marker 0 with strong linear values; marker 1 stays cold.
    for val in torch.linspace(0.05, 0.9, 10):
        pred = torch.full((1, 1, 8, 8), float(val))
        ref = torch.full((1, 1, 8, 8), float(val))
        _ = rp(pred, ref, torch.tensor([0]))
    # Marker 1 has < min_samples -> clean zero loss, no NaN.
    cold = rp(torch.full((1, 1, 8, 8), 0.2), torch.full((1, 1, 8, 8), 0.8), torch.tensor([1]))
    assert cold.item() == 0.0 and torch.isfinite(cold)

    # Marker 0: matching high ref with low pred must push pred UP (negative grad).
    p_low = torch.full((1, 1, 8, 8), 0.1, requires_grad=True)
    loss = rp(p_low, torch.full((1, 1, 8, 8), 0.9), torch.tensor([0]))
    assert loss.item() > 0.0 and torch.isfinite(loss)
    grad, = torch.autograd.grad(loss, p_low)
    assert grad.mean().item() < 0.0

    # Flat reference batch must never produce NaNs.
    rp_flat = EMAPearsonRpLoss(num_markers=1, queue_size=16, min_samples=4)
    for _ in range(6):
        out = rp_flat(torch.full((1, 1, 4, 4), 0.2), torch.full((1, 1, 4, 4), 0.2), torch.tensor([0]))
        assert torch.isfinite(out)


def test_v3_critic_capacity_and_spectral_norm_and_configs():
    # Default critic matches legacy parameter count exactly.
    old_c = IHCCritic(markers=1)
    big_c = IHCCritic(markers=1, base_channels=64, layers=3, spectral_norm=True)
    assert sum(p.numel() for p in big_c.parameters()) > sum(p.numel() for p in old_c.parameters()) * 3.5
    x = torch.randn(1, 3, 64, 64)
    out = big_c(x, torch.tensor([0]))
    assert torch.isfinite(out).all()

    ft_cfg = read_config(ROOT / "configs/mist_her2_v3_finetune_ep50.json")
    lg_cfg = read_config(ROOT / "configs/mist_her2_v3_large.json")
    un_cfg = read_config(ROOT / "configs/universal_ihc_v3_large.json")
    assert ft_cfg.channels == 32 and ft_cfg.critic_channels == 32 and not ft_cfg.critic_spectral_norm
    assert ft_cfg.he_hematoxylin_mode == "fixed" and ft_cfg.he_stain_jitter == pytest.approx(0.30)
    assert ft_cfg.free_adv_max_ratio == pytest.approx(0.5)
    assert lg_cfg.channels == 32 and lg_cfg.channel_mult == (1, 2, 4, 8)
    assert lg_cfg.critic_channels == 64 and lg_cfg.critic_spectral_norm
    assert lg_cfg.critic_lr == pytest.approx(0.0001) and lg_cfg.flow_lr == pytest.approx(0.0001)
    assert lg_cfg.critic_label_smoothing == pytest.approx(0.1)
    assert lg_cfg.auxiliary_gradient_mode == "cfm_anchor"
    assert lg_cfg.he_hematoxylin_mode == "fixed" and lg_cfg.he_stain_jitter == pytest.approx(0.25)
    assert un_cfg.channels == 32 and un_cfg.channel_mult == (1, 2, 4, 8)
    assert un_cfg.critic_lr == pytest.approx(0.0001) and un_cfg.flow_lr == pytest.approx(0.0001)
    assert un_cfg.critic_label_smoothing == pytest.approx(0.1)
    assert un_cfg.auxiliary_gradient_mode == "cfm_anchor"
    assert un_cfg.he_hematoxylin_mode == "fixed" and set(un_cfg.markers) == {"ER", "HER2", "KI67", "PR"}


def test_v3_end_to_end_cpu_flow_update_free_adv_and_rp():
    cfg = replace(
        read_config(ROOT / "configs/mist_her2_v3_finetune_ep50.json"),
        he_hematoxylin_mode="macenko",
        crop=64, region=8, reward_region=32, context=16, overlap=8,
        channel_mult=(1, 1), flow_region=8,
    )
    torch.manual_seed(11)
    model = StainFlow(cfg)
    flow_opt, critic_opt = flow_optimizers(model)
    he = torch.rand(1, 3, 64, 64) * 1.4 - 0.7
    ref = torch.rand_like(he) * 1.4 - 0.7
    marker = torch.tensor([0])
    stats = flow_update(model, flow_opt, critic_opt, ref, he, marker, amp="fp32")
    assert stats["generator_update_skipped"] == 0
    assert stats["critic_update_skipped"] == 0
    assert "adv_grad_norm" in stats and "adv_retained_grad_norm" in stats
    assert "flow_rp_loss" in stats


def test_init_weights_and_ema_shadow_weights(tmp_path):
    from morphoflow_ihc.engine import (
        _init_weights_from_checkpoint,
        _update_model_ema,
        apply_model_ema,
        save_checkpoint,
    )
    from morphoflow_ihc.model import VelocityPolicy

    base_cfg = replace(
        read_config(ROOT / "configs/mist_her2_formal_v2.json"),
        crop=64, region=8, reward_region=32, context=16, overlap=8,
        channel_mult=(1, 1), flow_region=8,
    )
    v3_cfg = replace(
        read_config(ROOT / "configs/mist_her2_v3a_free_adv.json"),
        crop=64, region=8, reward_region=32, context=16, overlap=8,
        channel_mult=(1, 1), flow_region=8,
    )
    torch.manual_seed(1)
    src_model = StainFlow(base_cfg)
    src_policy = VelocityPolicy(base_cfg)
    opt = torch.optim.AdamW(src_policy.parameters(), lr=1e-5)
    ckpt = tmp_path / "src.pt"
    save_checkpoint(ckpt, src_model, opt, 50, "rl", src_policy)

    # Warm-start v3 model with different loss/anchor config cleanly.
    dst_model = StainFlow(v3_cfg)
    dst_policy = VelocityPolicy(v3_cfg)
    info = _init_weights_from_checkpoint(ckpt, dst_model, dst_policy, torch.device("cpu"))
    assert info["source_step"] == 50 and info["model_tensors_loaded"] > 0
    for k, v in src_model.net.state_dict().items():
        torch.testing.assert_close(dst_model.net.state_dict()[k], v)

    # Verify EMA keeps a separate shadow copy and never overwrites model.
    ema = {k: v.detach().float().clone() for k, v in dst_model.net.state_dict().items()}
    with torch.no_grad():
        for p in dst_model.net.parameters():
            p.add_(1.0)
    _update_model_ema(ema, dst_model, decay=0.5)
    first_key = next(k for k, v in dst_model.net.state_dict().items() if v.is_floating_point())
    expected = 0.5 * src_model.net.state_dict()[first_key] + 0.5 * dst_model.net.state_dict()[first_key]
    torch.testing.assert_close(ema[first_key], expected, atol=1e-6, rtol=1e-6)
    apply_model_ema(dst_model, {"model_ema": ema})
    torch.testing.assert_close(dst_model.net.state_dict()[first_key], expected, atol=1e-6, rtol=1e-6)

    # Experiment A config strictly isolates free_adv + smoothing=0.0 from rp/sqrt_tail.
    a_cfg = read_config(ROOT / "configs/mist_her2_v3a_free_adv.json")
    assert a_cfg.auxiliary_gradient_mode == "cfm_anchor_free_adv"
    assert a_cfg.critic_label_smoothing == 0.0
    assert a_cfg.global_dab_loss_mode == "asinh"
    assert a_cfg.flow_rp_weight == 0.0
    assert a_cfg.adversarial_objective == "non_saturating"


def test_macenko_he_cancels_shifted_eosin_and_handles_edge_cases():
    from morphoflow_ihc.morphology import hematoxylin_map

    cfg_fixed = read_config(ROOT / "configs/mist_her2_formal_v2.json")
    cfg_mac = replace(cfg_fixed, he_hematoxylin_mode="macenko")

    # Build a synthetic H&E tile with realistic purplish-pink eosin (~28 deg off Ruifrok)
    # on half the image (stroma) and dark blue nuclei on the other half.
    h_true = torch.tensor([0.65, 0.68, 0.34], dtype=torch.float32)
    h_true = h_true / h_true.norm()
    e_shifted = torch.tensor([0.42, 0.84, 0.34], dtype=torch.float32)
    e_shifted = e_shifted / e_shifted.norm()
    od = torch.zeros(1, 3, 64, 64)
    od[:, :, :, :32] = 0.8 * e_shifted.view(1, 3, 1, 1)  # pure pink collagen stroma
    od[:, :, :, 32:] = 1.0 * h_true.view(1, 3, 1, 1) + 0.2 * e_shifted.view(1, 3, 1, 1)  # nuclei
    rgb01 = ((256.0 * torch.exp(-od) - 1.0) / 255.0).clamp(0, 1)
    he = rgb01 * 2.0 - 1.0

    h_old = hematoxylin_map(he, cfg_fixed, "HE")
    h_new = hematoxylin_map(he, cfg_mac, "HE")
    # Fixed Ruifrok leaks substantial fake H (>0.25) onto shifted pink stroma.
    assert h_old[:, :, :, :32].mean().item() > 0.25
    # Macenko cleanly cancels shifted pink stroma (<0.02) while preserving nuclei (>0.8).
    assert h_new[:, :, :, :32].mean().item() < 0.02
    assert h_new[:, :, :, 32:].mean().item() > 0.8

    # Edge case 1: 100% pure pink stroma crop must cancel cleanly without numerical blowup.
    od_pink = torch.full((1, 3, 32, 32), 0.0) + 0.7 * e_shifted.view(1, 3, 1, 1)
    he_pink = (((256.0 * torch.exp(-od_pink) - 1.0) / 255.0).clamp(0, 1)) * 2.0 - 1.0
    h_pink = hematoxylin_map(he_pink, cfg_mac, "HE")
    assert torch.isfinite(h_pink).all() and h_pink.mean().item() < 0.02

    # Edge case 2: pure white blank glass crop stays zero & finite.
    white = torch.ones(1, 3, 32, 32)
    h_white = hematoxylin_map(white, cfg_mac, "HE")
    assert torch.isfinite(h_white).all() and h_white.abs().max().item() < 1e-4

    # Edge case 3: domain="IHC" ignores he_hematoxylin_mode and stays differentiable.
    ihc = he.detach().clone().requires_grad_(True)
    h_ihc = hematoxylin_map(ihc, cfg_mac, "IHC")
    h_ihc.mean().backward()
    assert ihc.grad is not None and torch.isfinite(ihc.grad).all()


def test_od_universal_shared_tissue_mask_eliminates_stroma_overstain_bias():
    from morphoflow_ihc.spatial_dab import _compartment_means, prepare_spatial_dab_target
    from morphoflow_ihc.targets import rgb_to_dab
    import torch.nn.functional as F

    cfg = replace(
        read_config(ROOT / "configs/mist_her2_v3_finetune_ep50.json"),
        he_hematoxylin_mode="macenko",
        crop=64, region=8, reward_region=32, context=16, overlap=8,
        channel_mult=(1, 1), flow_region=8,
    )
    # 75% pink H&E stroma (OD>=0.1 in H&E, white OD=0 in IHC), 25% stained tumor nest.
    e_shifted = torch.tensor([0.42, 0.84, 0.34])
    e_shifted = e_shifted / e_shifted.norm()
    h_vec = torch.tensor(cfg.stain_h)
    h_vec = h_vec / h_vec.norm()
    d_vec = torch.tensor(cfg.stain_d)
    d_vec = d_vec / d_vec.norm()

    od_he = torch.zeros(1, 3, 64, 64)
    od_he[:, :, :48, :] = 0.7 * e_shifted.view(1, 3, 1, 1)  # pink stroma
    od_he[:, :, 48:, :] = 0.9 * h_vec.view(1, 3, 1, 1) + 0.3 * e_shifted.view(1, 3, 1, 1)
    he = (((256.0 * torch.exp(-od_he) - 1.0) / 255.0).clamp(0, 1)) * 2.0 - 1.0

    od_ihc = torch.zeros(1, 3, 64, 64)
    # Stroma is pure white in IHC; tumor nest has H + DAB.
    od_ihc[:, :, 48:, :] = 0.4 * h_vec.view(1, 3, 1, 1) + 0.6 * d_vec.view(1, 3, 1, 1)
    ref = (((256.0 * torch.exp(-od_ihc) - 1.0) / 255.0).clamp(0, 1)) * 2.0 - 1.0

    ref_dab = rgb_to_dab(ref, cfg)
    target = prepare_spatial_dab_target(he, ref, ref_dab, cfg, torch.tensor([0]))
    # Evaluating the ground-truth IHC under he_comp must closely match comp_targets
    # (no massive phantom over-staining force from dropping white IHC stroma).
    level = F.avg_pool2d(ref_dab, 2) / target.scale
    gt_comp, _ = _compartment_means(level, target.he_compartments)
    ref_comp, _ = target.compartment_targets
    assert (gt_comp - ref_comp).abs().max().item() < 0.25
