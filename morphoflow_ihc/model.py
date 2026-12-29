"""Label-free RGB flow and IHC distribution critic."""

from contextlib import contextmanager
import math

import torch
from torch import nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint
from torchcfm import ConditionalFlowMatcher
from torchcfm.models.unet.unet import UNetModel

from .config import CONTOUR_METRICS, Config
from .fixed import fixed_like
from .flow_losses import (
    EMAPearsonRpLoss,
    _phase_regional_od_stain_detail,
    balanced_dab_weights,
    endpoint_dab_mass_mse,
    endpoint_tissue_dab_mass_loss,
    expression_balance_weights,
    phase_regional_centered_detail_mse,
    phase_regional_od_centered_expression_mse,
    phase_regional_od_detail_mse,
    phase_regional_od_expression_mse,
    phase_regional_od_stain_detail_mse,
    phase_regional_od_state_detail_mse,
    phase_regional_od_unit_sum_mse,
    phase_regional_velocity_mse,
    pixel_velocity_mse,
    regional_od_state_detail_mse,
    regional_velocity_mse,
    single_step_endpoint,
    white_grouped_velocity_mse,
)
from .morphology import LocalMorphologyFPN, hematoxylin_map, morphology_channels
from .patchnce import PatchSampleF, paired_patchnce
from .spatial_dab import prepare_spatial_dab_target, spatial_dab_error
from .targets import reference_tissue_mask, rgb_to_dab
from .quality import (
    BoundedInferenceAttention,
    antialias_unet,
    decode_stain_state,
    encode_stain_state,
    hematoxylin_edges,
    project_stain_palette,
    reflect_pad_3x3,
    stain_basis,
)

_CHECKPOINT_PIXELS = 512 ** 2


class StainFlow(nn.Module):
    def __init__(self, cfg: Config):
        super().__init__()
        self.cfg = cfg
        self._retain_remaining = 0
        self.net = UNetModel(
            image_size=cfg.crop,
            in_channels=6,
            out_channels=3,
            model_channels=cfg.channels,
            channel_mult=cfg.channel_mult,
            num_res_blocks=cfg.residual_blocks,
            attention_resolutions=(),
            num_classes=len(cfg.markers),
            # TorchCFM's custom backward does not restore autocast. Recompute
            # via PyTorch's non-reentrant checkpoint instead.
            use_checkpoint=False,
        )
        middle_attention = self.net.middle_block[1]
        middle_attention.attention = BoundedInferenceAttention(middle_attention.num_heads)
        reflect_pad_3x3(self.net)
        if cfg.antialias_resampling:
            antialias_unet(self.net, cfg.antialias_filter)
        self.patch_encoder = LocalMorphologyFPN(cfg.morphology_width, cfg.morphology_channels)
        reflect_pad_3x3(self.patch_encoder)
        self.patch_sampler = PatchSampleF(cfg.morphology_channels, cfg.patch_projection_dim)
        self.critic = IHCCritic(
            len(cfg.markers),
            base_channels=cfg.critic_channels,
            layers=cfg.critic_layers,
            spectral_norm=cfg.critic_spectral_norm,
        )
        self.rp_loss = (
            EMAPearsonRpLoss(len(cfg.markers), queue_size=cfg.flow_rp_queue_size)
            if cfg.flow_rp_weight > 0 else None
        )
        self.matcher = ConditionalFlowMatcher(sigma=cfg.flow_bridge_sigma)
        if cfg.flow_space == "stain":
            basis = stain_basis(cfg)
            self.register_buffer("stain_basis", basis, persistent=False)
            self.register_buffer("inverse_stain_basis", torch.linalg.inv(basis), persistent=False)

    def flow_target(self, rgb):
        if self.cfg.flow_space == "stain":
            return self.project_stain_state(encode_stain_state(rgb, self.inverse_stain_basis))
        return rgb

    def project_stain_state(self, state):
        if self.cfg.stain_palette_constraint:
            return project_stain_palette(state, self.stain_basis)
        return state

    def initial_state(self, he, noise):
        """Map base noise to a sample from the flow's source distribution."""
        strength = self.cfg.stain_source_noise
        if strength is None:
            return self.project_stain_state(noise)
        with torch.autocast(he.device.type, enabled=False):
            rgb = ((he.float() + 1) / 2).clamp(0, 1)
            he_density = -torch.log((rgb * 255 + 1) / 256)
            h = hematoxylin_map(he, self.cfg, "HE")
            # A weak neutral optical-density component retains structures
            # that have little hematoxylin but are still visible in H&E.
            density = h * self.stain_basis[:, 0].float().view(1, 3, 1, 1)
            density = density + 0.10 * he_density.mean(dim=1, keepdim=True)
            headroom = (math.log(256) - 0.01) * math.exp(-strength)
            peak = density.amax(dim=1, keepdim=True).clamp_min(1e-6)
            density = density * (headroom / peak).clamp(max=1)
            density = density * torch.exp(strength * noise.float().tanh())
            state = torch.einsum("ij,bjhw->bihw", self.inverse_stain_basis.float(), density)
            return self.project_stain_state(state)

    def render_state(self, state):
        if self.cfg.flow_space == "stain":
            return decode_stain_state(self.project_stain_state(state), self.stain_basis,
                                      inward_gradient=self.cfg.stain_inward_gradient)
        return state.clamp(-1, 1)

    def critic_reference(self, rgb):
        if self.cfg.stain_palette_constraint:
            return self.render_state(encode_stain_state(rgb, self.inverse_stain_basis))
        return rgb

    def state_gamut_clip_fraction(self, state):
        with torch.autocast(state.device.type, enabled=False):
            if self.cfg.flow_space == "stain":
                state = self.project_stain_state(state)
                density = torch.einsum("ij,bjhw->bihw", self.stain_basis.float(), state.float())
                return ((density < 0) | (density > math.log(256))).float().mean()
            return ((state < -1) | (state > 1)).float().mean()

    @contextmanager
    def retain_flow_activations(self, count):
        """Spend a per-update activation budget. No tensors survive the graph."""
        previous = self._retain_remaining
        self._retain_remaining = count
        try:
            yield
        finally:
            self._retain_remaining = previous

    def velocity(self, t, z, image, marker):
        def predict(time, state, he, labels):
            return self.net(time, torch.cat((state, he), 1), y=labels).float()

        if torch.is_grad_enabled() and (
            torch.is_autocast_enabled(z.device.type) or z.shape[-2] * z.shape[-1] >= _CHECKPOINT_PIXELS
        ):
            # Native crops normally replay this U-Net during each backward.
            # Retaining a call lets both gradient passes use its original graph.
            if self._retain_remaining == 0:
                return checkpoint(predict, t, z, image, marker, use_reentrant=False)
            self._retain_remaining -= 1
        return predict(t, z, image, marker)

    def morphology(self, image, domain):
        return self.patch_encoder(morphology_channels(image, self.cfg, domain))

    def morphology_loss(self, he, generated, reference=None):
        with torch.no_grad():
            source, _ = self.morphology(he, "HE")
        output, _ = self.morphology(generated, "IHC")
        edges = None
        if self.cfg.edge_aware_patchnce:
            edges = hematoxylin_edges(he, generated, reference, self.cfg, source.shape[-2:])
        return paired_patchnce(source, output, self.patch_sampler,
                               patches=self.cfg.nce_patches,
                               temperature=self.cfg.nce_temperature,
                               edges=edges, negative_weighting=self.cfg.nce_negative_weighting)

    def bridge_loss(self, image, he, marker, *, defer_diagnostics=False):
        """Compute just the supervised velocity branch, independent of the rollout."""
        def diagnostic(value):
            value = value.detach()
            return value if defer_diagnostics else value.item()

        target = self.flow_target(image)
        flow_diagnostics = {}
        t, z, target_velocity = self.matcher.sample_location_and_conditional_flow(
            self.initial_state(he, torch.randn_like(target)), target
        )
        prediction = self.velocity(t, z, he, marker)
        # Pair crops can be locally misregistered. Supervise conditional
        # velocity at regional scale over four grid phases. This preserves
        # coarse spatial expression but does not imply cell-level matching.
        if self.cfg.flow_objective == "pixel":
            flow_loss = pixel_velocity_mse(prediction, target_velocity)
        elif self.cfg.flow_objective == "phase_regional":
            stride = 2 ** (len(self.cfg.channel_mult) - 1)
            flow_loss = phase_regional_velocity_mse(prediction, target_velocity, self.cfg.flow_region, stride)
        elif self.cfg.flow_objective == "phase_regional_od_detail":
            stride = 2 ** (len(self.cfg.channel_mult) - 1)
            flow_loss = phase_regional_od_detail_mse(
                prediction, target_velocity, self.stain_basis, self.cfg.flow_region, stride,
            )
        elif self.cfg.flow_objective == "phase_regional_od_unit_sum":
            stride = 2 ** (len(self.cfg.channel_mult) - 1)
            flow_loss = phase_regional_od_unit_sum_mse(
                prediction, target_velocity, self.stain_basis, self.cfg.flow_region, stride,
            )
        elif self.cfg.flow_objective == "phase_regional_od_state_detail":
            stride = 2 ** (len(self.cfg.channel_mult) - 1)
            scales = fixed_like(target, self.cfg.markers.values())[marker]
            flow_loss, expression_weights = phase_regional_od_state_detail_mse(
                prediction, target_velocity, z, t, self.stain_basis,
                self.cfg.flow_region, stride, scales, return_weights=True,
            )
            flow_diagnostics = {
                "flow_expression_weight_max": diagnostic(expression_weights.amax(dim=(-2, -1)).mean()),
                "flow_expression_weight_above_one_fraction": diagnostic(
                    (expression_weights > 1).float().mean()
                ),
            }
        elif self.cfg.flow_objective == "regional_od_state_detail":
            scales = fixed_like(target, self.cfg.markers.values())[marker]
            flow_loss, expression_weights = regional_od_state_detail_mse(
                prediction, target_velocity, z, t, self.stain_basis,
                self.cfg.flow_region, scales, return_weights=True,
            )
            flow_diagnostics = {
                "flow_expression_weight_max": diagnostic(expression_weights.amax(dim=(-2, -1)).mean()),
                "flow_expression_weight_above_one_fraction": diagnostic(
                    (expression_weights > 1).float().mean()
                ),
            }
        elif self.cfg.flow_objective in {
                "phase_regional_od_expression", "phase_regional_od_centered_expression",
                "phase_regional_od_stain_detail"}:
            stride = 2 ** (len(self.cfg.channel_mult) - 1)
            scales = fixed_like(target, self.cfg.markers.values())[marker]
            objective = {
                "phase_regional_od_expression": phase_regional_od_expression_mse,
                "phase_regional_od_centered_expression": phase_regional_od_centered_expression_mse,
                "phase_regional_od_stain_detail": phase_regional_od_stain_detail_mse,
            }[self.cfg.flow_objective]
            flow_loss, expression_weights = objective(
                prediction, target_velocity, target, self.stain_basis,
                self.cfg.flow_region, stride, scales, return_weights=True,
            )
            flow_diagnostics = {
                "flow_expression_weight_max": diagnostic(expression_weights.amax(dim=(-2, -1)).mean()),
                "flow_expression_weight_above_one_fraction": diagnostic(
                    (expression_weights > 1).float().mean()
                ),
            }
        elif self.cfg.flow_objective == "phase_regional_white":
            stride = 2 ** (len(self.cfg.channel_mult) - 1)
            flow_loss = white_grouped_velocity_mse(prediction, target_velocity, target, t, self.stain_basis,
                                                   self.cfg.tissue_od, self.cfg.flow_region, stride)
        else:
            flow_loss = regional_velocity_mse(prediction, target_velocity, self.cfg.flow_region)
        return flow_loss, target, flow_diagnostics

    def losses(self, image, he, marker, policy=None, *, return_diagnostics=False,
               paired_targets=None, bridge=None, defer_diagnostics=False, separate_global_gradient=False):
        if bridge is None:
            bridge = self.bridge_loss(image, he, marker, defer_diagnostics=defer_diagnostics)
        flow_loss, target, flow_diagnostics = bridge
        # Use the same source-to-endpoint solver path for auxiliary generator
        # losses that is used at inference. A CFM bridge state z contains part
        # of the paired IHC target; using it as the auxiliary fake would make
        # PatchNCE/PatchGAN see a different distribution from deployment.
        from .trajectory import sample_rgb
        cached_structure = None if paired_targets is None else paired_targets.he_morphology
        noise = torch.randn_like(he)
        if policy is not None and cached_structure is not None:
            generated = sample_rgb(self, he, marker, noise, policy, structure=cached_structure)
        else:
            generated = sample_rgb(self, he, marker, noise, policy)
        diagnostics = flow_diagnostics
        def diagnostic(value):
            value = value.detach() if isinstance(value, torch.Tensor) else value
            return value if defer_diagnostics or not isinstance(value, torch.Tensor) else value.item()

        estimated_dab = None
        reference_dab = None
        if self.cfg.flow_dab_spatial_weight or self.cfg.flow_dab_global_weight or self.cfg.flow_rp_weight:
            if paired_targets is not None:
                reference_dab = paired_targets.reference_dab
            if reference_dab is None:
                with torch.no_grad():
                    reference_dab = rgb_to_dab(image, self.cfg)
            estimated_dab = rgb_to_dab(
                generated, self.cfg, inward_gradient=self.cfg.stain_inward_gradient,
            )
        if self.cfg.flow_dab_spatial_weight:
            local_target = None if paired_targets is None else paired_targets.spatial_target
            if local_target is None:
                local_target = prepare_spatial_dab_target(he, image, reference_dab, self.cfg, marker)
            local_error = spatial_dab_error(estimated_dab, local_target).mean()
            # Training can transfer these detached scalars together after the
            # update instead of synchronizing CUDA for every .item().
            if self.cfg.spatial_dab_metric in CONTOUR_METRICS:
                # Keep the stochastic bridge visible separately from endpoint DAB.
                diagnostics = diagnostics | {"flow_bridge_loss": diagnostic(flow_loss)}
            flow_loss = flow_loss + self.cfg.flow_dab_spatial_weight * local_error
            diagnostics = diagnostics | {
                "flow_local_dab_loss": diagnostic(local_error),
                "dab_alignment_confidence_mean": diagnostic(local_target.confidence.mean()),
                "dab_alignment_confident_fraction": diagnostic((local_target.confidence >= 0.5).float().mean()),
                "dab_alignment_similarity_mean": (
                    diagnostic(local_target.tile_similarity.mean())
                    if local_target.tile_similarity.numel() else 1.0
                ),
                "dab_alignment_margin_mean": (
                    diagnostic(local_target.tile_margin.mean())
                    if local_target.tile_margin.numel() else 1.0
                ),
                "dab_alignment_boundary_mass_mean": (
                    diagnostic(local_target.tile_boundary_mass.mean())
                    if local_target.tile_boundary_mass.numel() else 0.0
                ),
            }
        if self.cfg.flow_dab_global_weight:
            he_tissue = (None if paired_targets is None else paired_targets.he_tissue_mask)
            reference_tissue = (None if paired_targets is None else paired_targets.reference_tissue)
            if he_tissue is None:
                he_tissue = reference_tissue_mask(he, self.cfg)
            if reference_tissue is None:
                reference_tissue = reference_tissue_mask(image, self.cfg)
            dab_scale = fixed_like(image, self.cfg.markers.values())[marker]
            if self.cfg.global_dab_mask_mode == "union":
                # Use one shared support mask across predicted and reference
                # images so pale unstained IHC stroma (OD < tissue_od) inside
                # H&E-stained tissue is never dropped from the reference CDF.
                common_tissue = he_tissue | reference_tissue
                pred_mask = ref_mask = common_tissue
            elif self.cfg.global_dab_mask_mode == "full":
                pred_mask = ref_mask = torch.ones_like(he_tissue, dtype=torch.bool)
            else:
                pred_mask, ref_mask = he_tissue, reference_tissue
            global_mass_loss = endpoint_tissue_dab_mass_loss(
                estimated_dab, reference_dab, pred_mask, ref_mask, dab_scale,
                loss_mode=self.cfg.global_dab_loss_mode,
            )
            if separate_global_gradient:
                diagnostics = diagnostics | {"_flow_without_global": flow_loss,
                                             "_weighted_global": self.cfg.flow_dab_global_weight * global_mass_loss}
            flow_loss = flow_loss + self.cfg.flow_dab_global_weight * global_mass_loss
            diagnostics = diagnostics | {
                "flow_global_dab_mass_loss": diagnostic(global_mass_loss),
                "dab_he_tissue_fraction": diagnostic(he_tissue.float().mean()),
                "dab_ihc_tissue_fraction": diagnostic(reference_tissue.float().mean()),
                "dab_tissue_fraction_abs_diff": diagnostic(
                    (he_tissue.float().mean() - reference_tissue.float().mean()).abs()),
                "dab_global_valid_fraction": diagnostic(
                    (pred_mask.flatten(1).any(1) & ref_mask.flatten(1).any(1)).float().mean()),
            }
        if self.cfg.flow_rp_weight and self.rp_loss is not None:
            rp_term = self.rp_loss(estimated_dab, reference_dab, marker)
            flow_loss = flow_loss + self.cfg.flow_rp_weight * rp_term
            diagnostics = diagnostics | {"flow_rp_loss": diagnostic(rp_term)}
        if self.cfg.flow_dab_mass_weight:
            # Preserve the historical unmasked stain-state endpoint objective
            # for existing configurations and checkpoints.
            generated_state = self.flow_target(generated)
            dab_scale = fixed_like(image, self.cfg.markers.values())[marker]
            legacy_mass_loss = endpoint_dab_mass_mse(generated_state, target, dab_scale)
            flow_loss = flow_loss + self.cfg.flow_dab_mass_weight * legacy_mass_loss
            diagnostics = diagnostics | {"flow_legacy_dab_mass_loss": diagnostic(legacy_mass_loss)}
        nce_loss = (self.morphology_loss(he, generated, reference=image) if self.cfg.nce_weight
                    else flow_loss.new_zeros(()))
        if return_diagnostics:
            return flow_loss, nce_loss, generated, diagnostics
        return flow_loss, nce_loss, generated


class IHCCritic(nn.Module):
    """Marker-conditioned IHC-only PatchGAN for stain realism."""

    def __init__(self, markers: int, base_channels: int = 32, layers: int = 3,
                 spectral_norm: bool = False):
        super().__init__()
        self.markers = markers
        def make_conv(in_c, out_c, k, stride=1, padding=1, bias=True):
            conv = nn.Conv2d(in_c, out_c, k, stride=stride, padding=padding, bias=bias)
            return nn.utils.spectral_norm(conv) if spectral_norm else conv

        input_channels = 3 + markers  # IHC RGB plus marker indicator map
        sequence = [make_conv(input_channels, base_channels, 4, stride=2, padding=1),
                    nn.LeakyReLU(0.2, inplace=True)]
        nf_mult = 1
        for layer in range(1, layers):
            nf_mult_previous = nf_mult
            nf_mult = min(2 ** layer, 8)
            sequence.extend((make_conv(base_channels * nf_mult_previous, base_channels * nf_mult,
                                       4, stride=2, padding=1, bias=False),
                             # GroupNorm has no train/eval running-statistics split.
                             # The discriminator is used in train mode for its update
                             # and eval mode for the generator loss; BatchNorm made
                             # those two fake-image logits disagree at batch size 1.
                             nn.GroupNorm(_group_count(base_channels * nf_mult), base_channels * nf_mult),
                             nn.LeakyReLU(0.2, inplace=True)))
        nf_mult_previous = nf_mult
        nf_mult = min(2 ** layers, 8)
        sequence.extend((make_conv(base_channels * nf_mult_previous, base_channels * nf_mult,
                                   4, stride=1, padding=1, bias=False),
                          nn.GroupNorm(_group_count(base_channels * nf_mult), base_channels * nf_mult),
                         nn.LeakyReLU(0.2, inplace=True),
                         make_conv(base_channels * nf_mult, 1, 4, stride=1, padding=1)))
        self.model = nn.Sequential(*sequence)

    def forward(self, image, marker):
        marker_map = F.one_hot(marker, num_classes=self.markers).to(image.dtype)
        marker_map = marker_map[:, :, None, None].expand(-1, -1, *image.shape[-2:])
        return self.model(torch.cat((image.float(), marker_map.float()), dim=1))


def _group_count(channels: int, maximum: int = 32) -> int:
    groups = min(channels, maximum)
    while channels % groups:
        groups -= 1
    return groups


class VelocityPolicy(nn.Module):
    """Diagonal Gaussian actions conditioned on regional or dense flow fields."""

    def __init__(self, cfg: Config):
        super().__init__()
        self.region = cfg.region
        self.policy_field_mode = cfg.policy_field_mode
        self.net = nn.Sequential(
            # 9 flow/condition channels + 3 morphology weights + 1 flow-time map.
            nn.Conv2d(13, 24, 3, padding=1), nn.SiLU(),
            nn.Conv2d(24, 24, 3, padding=1), nn.SiLU(),
            nn.Conv2d(24, 3, 1),
        )
        reflect_pad_3x3(self.net)
        nn.init.zeros_(self.net[-1].weight)
        nn.init.zeros_(self.net[-1].bias)

    def observation(self, h, z, velocity, compartments, time=0.0):
        if h.shape != z.shape or h.shape != velocity.shape or h.ndim != 4:
            raise ValueError("Policy image, state and velocity must have matching BCHW shapes")
        if compartments.ndim != 4 or compartments.shape[:2] != (h.shape[0], 3):
            raise ValueError("Policy morphology weights must have three channels and match the batch")
        source = torch.cat((h, z, velocity), 1)
        if self.policy_field_mode == "dense_smoothed":
            # A dense, translation-equivariant observation removes the fixed
            # region lattice. The action field is smoothed when applied to the
            # flow, so PPO noise does not become pixel-grain texture.
            spatial_size = source.shape[-2:]
            compartments = F.interpolate(
                compartments.float(), size=spatial_size,
                mode="bilinear", align_corners=False,
            )
            coarse = source
        elif self.policy_field_mode == "coarse_4x4":
            # Resolution-invariant 4x4 grid (16 action dims vs 256 at 512px)
            # raises counterfactual SNR by 4x and transfers identically to 1024px.
            coarse = F.adaptive_avg_pool2d(source, (4, 4))
            compartments = F.adaptive_avg_pool2d(compartments, (4, 4))
        else:
            if min(h.shape[-2:]) < self.region:
                raise ValueError("Regional policy inference needs an image at least as wide and tall as its region")
            if self.policy_field_mode == "overlapping":
                # Overlapping windows soften boundaries while keeping a
                # compact action lattice for intermediate legacy experiments.
                window = min(2 * self.region, min(source.shape[-2:]))
                stride = max(1, window // 2)
                padding = window // 4
                if padding:
                    source = F.pad(source, (padding, padding, padding, padding), mode="reflect")
                coarse = F.avg_pool2d(source, kernel_size=window, stride=stride)
            else:
                # Preserve the observation semantics of checkpoints created
                # before `policy_field_mode` was serialized in the config.
                coarse = F.avg_pool2d(source, self.region)
            compartments = F.adaptive_avg_pool2d(compartments, coarse.shape[-2:])
        time = torch.as_tensor(time, device=coarse.device, dtype=torch.float32).reshape(-1)
        if time.numel() == 1:
            time = time.expand(coarse.shape[0])
        if time.numel() != coarse.shape[0]:
            raise ValueError("Policy flow time must be scalar or have one value per image")
        time_map = time[:, None, None, None].expand(-1, 1, *coarse.shape[-2:])
        return torch.cat((coarse, compartments, time_map), 1).float()

    def forward(self, state):
        # Rollout, likelihood recomputation and deployment share FP32 policy means.
        with torch.autocast(state.device.type, enabled=False):
            return self.net(state.float()).clamp(-5, 5)
