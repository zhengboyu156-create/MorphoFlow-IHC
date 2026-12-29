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
    assert lg_cfg.channels == 64 and lg_cfg.critic_channels == 64 and lg_cfg.critic_spectral_norm
    assert set(un_cfg.markers) == {"ER", "HER2", "KI67", "PR"}


def test_v3_end_to_end_cpu_flow_update_free_adv_and_rp():
    cfg = replace(
        read_config(ROOT / "configs/mist_her2_v3_finetune_ep50.json"),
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
