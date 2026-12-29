"""Configuration shared by preparation, training, and inference."""

from dataclasses import dataclass, field
import json
import math
from pathlib import Path


CONTOUR_METRICS = ("od_contour", "od_contour_area", "od_universal")

FLOW_OBJECTIVES = (
    "regional", "phase_regional", "phase_regional_white",
    "phase_regional_od_detail", "phase_regional_od_unit_sum",
    "phase_regional_od_expression", "phase_regional_od_centered_expression",
    "phase_regional_od_stain_detail", "phase_regional_od_state_detail",
    "regional_od_state_detail", "pixel",
)


@dataclass
class Config:
    markers: dict[str, float] = field(default_factory=lambda: {"HER2": 0.35, "KI67": 0.35})
    pixel_size_um: float = 0.4661
    # Match the MAPS-GAN training crop geometry. Native 1024px evaluation is
    # performed as one full image by `infer`, without crop tiling.
    crop: int = 512
    region: int = 32
    reward_region: int | None = None
    flow_region: int | None = None
    flow_objective: str = "regional"
    flow_bridge_sigma: float = 0.0
    flow_dab_mass_weight: float = 0.0
    flow_dab_global_weight: float = 0.0
    global_dab_mask_mode: str = "per_domain"
    global_dab_loss_mode: str = "asinh"
    flow_rp_weight: float = 0.0
    flow_rp_queue_size: int = 64
    flow_dab_spatial_weight: float = 0.0
    # Keep the historical metric for existing configurations/checkpoints.
    spatial_dab_metric: str = "linear"
    align_auxiliary_gradients: bool = False
    auxiliary_gradient_mode: str = "combined"
    anchor_budget_scale: float = 1.0
    anchor_budget_floor: float = 0.0
    free_adv_max_ratio: float = 2.0
    merge_dab_endpoint_gradients: bool = False
    antialias_resampling: bool = False
    antialias_filter: str = "box"
    flow_space: str = "rgb"
    stain_inward_gradient: bool = False
    stain_source_noise: float | None = None
    stain_palette_constraint: bool = False
    edge_aware_patchnce: bool = False
    context: int = 128
    overlap: int = 64
    channels: int = 32
    channel_mult: tuple[int, ...] = (1, 2, 2, 4)
    residual_blocks: int = 1
    ode_steps: int = 4
    action_step: int = 2
    policy_trajectory_mode: str = "single_step"
    # Historical full-path PPO remains the default.
    policy_counterfactual_sampling: str = "all"
    policy_counterfactual_baseline: str = "zero"
    policy_projection_mode: str = "post_step"
    policy_quality_tolerance: float = 0.0
    policy_update_every: int = 1
    policy_sampling_uniform_mix: float = 0.1
    policy_sampling_ema_decay: float = 0.95
    policy_counterfactual_estimator: str = "exact"
    policy_sensitivity_exact_probability: float = 0.25
    policy_control_space: str = "all"
    policy_field_mode: str = "regional"
    policy_reward_mode: str = "support_amount"
    policy_dab_spatial_weight: float = 0.0
    # Reference-balanced regional error is opt-in for existing checkpoints.
    policy_mass_balance: float = 0.0
    policy_underestimate_weight: float = 1.0
    # Opt-in endpoint Lab style distance; zero preserves historical rewards.
    policy_color_style_weight: float = 0.0
    dab_alignment_max_shift: int = 4
    dab_alignment_tile_size: int = 128
    dab_alignment_stride: int = 2
    # Legacy checkpoints retain the original adjacent-peak confidence.
    dab_alignment_confidence_mode: str = "adjacent_peak"
    dab_alignment_batch_directions: bool = False
    morphology_norm_mode: str = "image_mean"
    he_hematoxylin_mode: str = "fixed"
    he_stain_jitter: float = 0.0
    policy_total_correction_budget: bool = False
    policy_stain_gamut_guard: bool = False
    nce_weight: float = 0.1
    morphology_width: int = 32
    morphology_channels: int = 64
    patch_projection_dim: int = 128
    nce_patches: int = 64
    nce_temperature: float = 0.07
    nce_negative_weighting: str = "uniform"
    adversarial_weight: float = 0.1
    adversarial_objective: str = "non_saturating"
    critic_channels: int = 32
    critic_layers: int = 3
    critic_spectral_norm: bool = False
    critic_lr: float = 0.0002
    critic_label_smoothing: float = 0.0
    tissue_od: float = 0.10
    stain_h: tuple[float, ...] = (0.650, 0.704, 0.286)
    stain_e: tuple[float, ...] = (0.072, 0.990, 0.105)
    stain_d: tuple[float, ...] = (0.268, 0.570, 0.776)
    intensity_weight: float = 0.20
    action_std: float = 0.20
    velocity_limit: float = 0.10
    velocity_rms_floor: float = 0.05
    min_reward_spread: float = 1e-5
    trajectory_candidates: int = 4
    ppo_clip: float = 0.15
    # Mean joint Gaussian KL against the rollout policy. None preserves legacy updates.
    policy_target_kl: float | None = None
    policy_kl_scope: str = "sample_mean"
    flow_lr: float = 0.0002
    rl_lr: float = 0.00001

    def __post_init__(self):
        canonical = {key.upper(): float(value) for key, value in self.markers.items()}
        if not canonical or len(canonical) != len(self.markers):
            raise ValueError("Provide nonempty unique marker names")
        self.markers = dict(sorted(canonical.items()))
        self.channel_mult = tuple(self.channel_mult)
        if not self.channel_mult or min(self.channel_mult) < 1 or self.channels % 32:
            raise ValueError("U-Net channels must be divisible by 32 and its widths must be positive")
        if self.channels < 32 or self.residual_blocks < 1:
            raise ValueError("Invalid U-Net width or depth")
        if self.region < 4 or self.crop < 16 or self.crop % self.region:
            raise ValueError("crop must be divisible by region (at least 4 pixels)")
        if self.reward_region is None:
            self.reward_region = min(128, self.crop)
        if (self.reward_region < self.region or self.reward_region > self.crop
                or self.crop % self.reward_region or self.reward_region % self.region):
            raise ValueError("reward_region must be a region-aligned divisor of crop, at least region")
        flow_stride = 2 ** (len(self.channel_mult) - 1)
        if self.flow_region is None:
            flow_regions = [size for size in range(flow_stride, min(64, self.crop) + 1, flow_stride)
                            if self.crop % size == 0]
            self.flow_region = max(flow_regions)
        if self.flow_objective not in FLOW_OBJECTIVES:
            raise ValueError(f"flow_objective must be one of: {', '.join(FLOW_OBJECTIVES)}")
        if not math.isfinite(self.flow_bridge_sigma) or self.flow_bridge_sigma < 0:
            raise ValueError("flow_bridge_sigma must be finite and nonnegative")
        if not math.isfinite(self.flow_dab_mass_weight) or self.flow_dab_mass_weight < 0:
            raise ValueError("flow_dab_mass_weight must be finite and nonnegative")
        if self.flow_dab_mass_weight and self.flow_space != "stain":
            raise ValueError("flow_dab_mass_weight requires stain-space generation")
        spatial_weights = (self.flow_dab_global_weight, self.flow_dab_spatial_weight,
                           self.policy_dab_spatial_weight)
        if any(not math.isfinite(weight) or weight < 0 for weight in spatial_weights):
            raise ValueError("Spatial DAB weights must be finite and nonnegative")
        if self.flow_dab_mass_weight and (self.flow_dab_spatial_weight or self.flow_dab_global_weight):
            raise ValueError("Legacy DAB mass cannot be combined with spatial or tissue-global DAB")
        if any(spatial_weights) and self.flow_space != "stain":
            raise ValueError("Spatial DAB supervision requires stain-space generation")
        if self.global_dab_mask_mode not in {"per_domain", "union", "full"}:
            raise ValueError("global_dab_mask_mode must be per_domain, union, or full")
        if self.global_dab_loss_mode not in {"asinh", "sqrt_tail"}:
            raise ValueError("global_dab_loss_mode must be asinh or sqrt_tail")
        if not math.isfinite(self.flow_rp_weight) or self.flow_rp_weight < 0:
            raise ValueError("flow_rp_weight must be finite and nonnegative")
        if type(self.flow_rp_queue_size) is not int or self.flow_rp_queue_size < 8:
            raise ValueError("flow_rp_queue_size must be an integer >= 8")
        if self.flow_rp_weight and self.flow_space != "stain":
            raise ValueError("flow_rp_weight requires stain-space flow")
        if self.spatial_dab_metric not in {"linear", "log_relative", "od_structure", "od_local_shift", "od_ridge", "od_ridge_mass", *CONTOUR_METRICS}:
            raise ValueError("Unknown spatial_dab_metric")
        if self.spatial_dab_metric != "linear" and self.flow_space != "stain":
            raise ValueError("Relative spatial DAB supervision requires stain-space flow")
        if (type(self.dab_alignment_stride) is not int
                or self.dab_alignment_stride not in {2, 4}):
            raise ValueError("dab_alignment_stride must be 2 or 4")
        max_shift_limit = 8 * self.dab_alignment_stride
        if (type(self.dab_alignment_max_shift) is not int
                or self.dab_alignment_max_shift % self.dab_alignment_stride
                or not 0 <= self.dab_alignment_max_shift <= max_shift_limit):
            raise ValueError(
                f"dab_alignment_max_shift must be a multiple of dab_alignment_stride between 0 and {max_shift_limit}"
            )
        if (type(self.dab_alignment_tile_size) is not int or self.dab_alignment_tile_size < 16
                or self.dab_alignment_tile_size % 8):
            raise ValueError("dab_alignment_tile_size must be a multiple of 8 and at least 16 pixels")
        if type(self.dab_alignment_batch_directions) is not bool:
            raise ValueError("dab_alignment_batch_directions must be a boolean")
        if self.dab_alignment_confidence_mode not in {"adjacent_peak", "separated_peak", "reciprocal_peak", "unregistered"}:
            raise ValueError("Unknown DAB alignment confidence mode")
        if self.dab_alignment_confidence_mode == "unregistered" and self.dab_alignment_max_shift != 0:
            raise ValueError("unregistered alignment mode requires dab_alignment_max_shift=0")
        if self.morphology_norm_mode not in {"image_mean", "tissue_quantile"}:
            raise ValueError("morphology_norm_mode must be image_mean or tissue_quantile")
        if self.he_hematoxylin_mode not in {"fixed", "macenko"}:
            raise ValueError("he_hematoxylin_mode must be fixed or macenko")
        if (not math.isfinite(self.he_stain_jitter)
                or not 0.0 <= self.he_stain_jitter <= 0.5):
            raise ValueError("he_stain_jitter must be finite and in [0, 0.5]")
        if (self.flow_region < flow_stride or self.flow_region > self.crop
                or self.crop % self.flow_region or self.flow_region % flow_stride):
            raise ValueError("flow_region must be a U-Net-stride-aligned divisor of crop")
        if self.crop < 24 or self.crop % (2 ** (len(self.channel_mult) - 1)):
            raise ValueError("crop is too small for PatchGAN or incompatible with U-Net downsampling")
        alignment_tile = min(max(8, self.dab_alignment_tile_size // self.dab_alignment_stride),
                             self.crop // self.dab_alignment_stride)
        alignment_margin = self.dab_alignment_max_shift // self.dab_alignment_stride
        min_inner = 4 if self.dab_alignment_stride == 4 else 8
        if alignment_tile - 2 * alignment_margin < min_inner:
            raise ValueError(
                f"DAB alignment crop/tile must leave at least {min_inner} pooled pixels after both shift borders"
            )
        if self.context <= self.region or self.context % self.region:
            raise ValueError("context must span multiple region cells")
        if not 0 <= self.overlap < self.crop:
            raise ValueError("overlap must be smaller than crop")
        if self.flow_space not in {"rgb", "stain"}:
            raise ValueError("flow_space must be rgb or stain")
        if type(self.stain_inward_gradient) is not bool or (self.stain_inward_gradient and self.flow_space != "stain"):
            raise ValueError("stain_inward_gradient is a boolean available only for stain-space flow when enabled")
        if self.stain_source_noise is not None and (
                self.flow_space != "stain" or not 0 <= self.stain_source_noise <= 1):
            raise ValueError("stain_source_noise must be in [0, 1] and requires stain-space flow")
        if type(self.stain_palette_constraint) is not bool or (
                self.stain_palette_constraint and self.flow_space != "stain"):
            raise ValueError("stain_palette_constraint is a boolean and requires stain-space flow when enabled")
        if self.flow_objective in {
            "phase_regional_white", "phase_regional_od_detail", "phase_regional_od_unit_sum",
            "phase_regional_od_expression", "phase_regional_od_centered_expression",
            "phase_regional_od_stain_detail", "phase_regional_od_state_detail",
            "regional_od_state_detail",
        } and self.flow_space != "stain":
            raise ValueError(f"{self.flow_objective} requires stain-space flow")
        if type(self.align_auxiliary_gradients) is not bool:
            raise ValueError("align_auxiliary_gradients must be a boolean")
        if not math.isfinite(self.anchor_budget_scale) or self.anchor_budget_scale <= 0:
            raise ValueError("anchor_budget_scale must be finite and positive")
        if not math.isfinite(self.anchor_budget_floor) or self.anchor_budget_floor < 0:
            raise ValueError("anchor_budget_floor must be finite and nonnegative")
        if not math.isfinite(self.free_adv_max_ratio) or self.free_adv_max_ratio <= 0:
            raise ValueError("free_adv_max_ratio must be finite and positive")
        if type(self.merge_dab_endpoint_gradients) is not bool:
            raise ValueError("merge_dab_endpoint_gradients must be a boolean")
        if self.auxiliary_gradient_mode not in {"combined", "separate", "independent", "cfm_anchor", "cfm_anchor_free_adv"}:
            raise ValueError("auxiliary_gradient_mode must be combined, separate, independent, cfm_anchor or cfm_anchor_free_adv")
        if self.auxiliary_gradient_mode != "combined" and not self.align_auxiliary_gradients:
            raise ValueError("Separate and independent auxiliary gradients require gradient alignment")
        if self.auxiliary_gradient_mode in {"cfm_anchor", "cfm_anchor_free_adv"} and (
                not self.flow_dab_spatial_weight or not (self.nce_weight or self.adversarial_weight)):
            raise ValueError("cfm_anchor modes require spatial DAB and at least one auxiliary objective")
        if self.auxiliary_gradient_mode == "cfm_anchor_free_adv" and not self.adversarial_weight:
            raise ValueError("cfm_anchor_free_adv requires positive adversarial_weight")
        if (not isinstance(self.antialias_filter, str)
                or self.antialias_filter not in {"box", "binomial3"}
                or (self.antialias_filter != "box" and not self.antialias_resampling)):
            raise ValueError("antialias_filter must be box or binomial3 and requires antialias_resampling")
        if not math.isfinite(self.nce_weight) or self.nce_weight < 0:
            raise ValueError("PatchNCE weight must be finite and nonnegative")
        if self.nce_negative_weighting not in {"uniform", "source_similarity"}:
            raise ValueError("nce_negative_weighting must be uniform or source_similarity")
        if self.adversarial_objective not in {"non_saturating", "relativistic_average"}:
            raise ValueError("adversarial_objective must be non_saturating or relativistic_average")
        if type(self.critic_channels) is not int or self.critic_channels < 16 or self.critic_channels % 8:
            raise ValueError("critic_channels must be a multiple of 8 and at least 16")
        if type(self.critic_layers) is not int or self.critic_layers < 2:
            raise ValueError("critic_layers must be an integer >= 2")
        if type(self.critic_spectral_norm) is not bool:
            raise ValueError("critic_spectral_norm must be a boolean")
        if self.morphology_width < 8 or self.morphology_channels < 8:
            raise ValueError("Morphology FPN widths must be at least 8")
        if self.patch_projection_dim < 8 or self.nce_patches < 2:
            raise ValueError("Patch projection and sample count must be at least 8 and 2")
        if not math.isfinite(self.nce_temperature) or self.nce_temperature <= 0:
            raise ValueError("PatchNCE temperature must be finite and positive")
        if self.policy_trajectory_mode not in {
                "single_step", "counterfactual_time", "full_path_counterfactual"}:
            raise ValueError(
                "policy_trajectory_mode must be single_step, counterfactual_time, "
                "or full_path_counterfactual"
            )
        if self.policy_counterfactual_sampling not in {"all", "uniform", "cost_adaptive", "paired_last"}:
            raise ValueError("policy_counterfactual_sampling must be all, uniform, cost_adaptive or paired_last")
        if self.policy_counterfactual_baseline not in {"zero", "mean"}:
            raise ValueError("policy_counterfactual_baseline must be zero or mean")
        if self.policy_projection_mode not in {"post_step", "pre_step"}:
            raise ValueError("policy_projection_mode must be post_step or pre_step")
        if not math.isfinite(self.policy_quality_tolerance) or self.policy_quality_tolerance < 0:
            raise ValueError("policy_quality_tolerance must be finite and nonnegative")
        if (type(self.policy_update_every) is not int or self.policy_update_every < 1):
            raise ValueError("policy_update_every must be a positive integer")
        if self.policy_counterfactual_sampling == "paired_last" and (
                self.ode_steps != 4 or self.policy_reward_mode != "local_depth"):
            raise ValueError("paired_last requires four-step local_depth")
        if self.policy_counterfactual_sampling != "all" and (
                self.policy_trajectory_mode != "full_path_counterfactual"
                or self.policy_reward_mode not in {"regional_mass", "local_depth", "calibration"}):
            raise ValueError("Sampled counterfactuals require full_path_counterfactual and regional_mass, local_depth or calibration")
        if not 0 < self.policy_sampling_uniform_mix <= 1:
            raise ValueError("policy_sampling_uniform_mix must lie in (0, 1]")
        if not 0 <= self.policy_sampling_ema_decay < 1:
            raise ValueError("policy_sampling_ema_decay must lie in [0, 1)")
        if self.policy_counterfactual_estimator not in {"exact", "frozen_flow_cv"}:
            raise ValueError("policy_counterfactual_estimator must be exact or frozen_flow_cv")
        if self.policy_counterfactual_estimator != "exact" and self.policy_counterfactual_sampling == "all":
            raise ValueError("frozen_flow_cv requires sampled counterfactuals")
        if not 0 < self.policy_sensitivity_exact_probability <= 1:
            raise ValueError("policy_sensitivity_exact_probability must lie in (0, 1]")
        if self.policy_control_space not in {"all", "dab_only"}:
            raise ValueError("policy_control_space must be all or dab_only")
        if self.policy_field_mode not in {"regional", "overlapping", "dense_smoothed", "coarse_4x4"}:
            raise ValueError("policy_field_mode must be regional, overlapping, dense_smoothed, or coarse_4x4")
        if self.policy_control_space == "dab_only" and self.flow_space != "stain":
            raise ValueError("dab_only policy control requires stain-space flow")
        if self.policy_reward_mode not in {"support_amount", "regional_mass", "local_depth", "calibration"}:
            raise ValueError("policy_reward_mode must be support_amount, regional_mass, local_depth or calibration")
        if (not math.isfinite(self.policy_mass_balance) or not 0 <= self.policy_mass_balance <= 1
                or not math.isfinite(self.policy_underestimate_weight)
                or self.policy_underestimate_weight < 1):
            raise ValueError("Invalid policy mass balance or underestimation weight")
        if (self.policy_mass_balance or self.policy_underestimate_weight != 1) and self.policy_reward_mode != "regional_mass":
            raise ValueError("Balanced mass requires regional_mass reward")
        if self.policy_reward_mode in {"regional_mass", "local_depth", "calibration"} and self.policy_trajectory_mode != "full_path_counterfactual":
            raise ValueError(f"{self.policy_reward_mode} reward requires full_path_counterfactual")
        if (not math.isfinite(self.policy_color_style_weight) or self.policy_color_style_weight < 0
                or (self.policy_color_style_weight and self.policy_reward_mode == "support_amount")):
            raise ValueError("Policy color style weight must be finite, nonnegative and requires regional_mass, local_depth or calibration")
        if self.policy_dab_spatial_weight and self.policy_reward_mode == "support_amount":
            raise ValueError("policy_dab_spatial_weight requires regional_mass or local_depth reward")
        if any(type(value) is not bool for value in (
                self.policy_total_correction_budget, self.policy_stain_gamut_guard)):
            raise ValueError("Policy correction controls must be booleans")
        if self.policy_stain_gamut_guard and self.flow_space != "stain":
            raise ValueError("policy_stain_gamut_guard requires stain-space flow")
        temporal_policy = self.policy_trajectory_mode in {
            "counterfactual_time", "full_path_counterfactual"
        }
        if self.policy_total_correction_budget and not temporal_policy:
            raise ValueError("policy_total_correction_budget requires a temporal policy mode")
        if self.ode_steps < 2:
            raise ValueError("ode_steps must define at least one Euler interval")
        if self.policy_trajectory_mode == "single_step" and not 0 <= self.action_step < self.ode_steps:
            raise ValueError("action_step is zero-based and must index the Euler grid")
        positive = (self.pixel_size_um, self.tissue_od,
                    self.action_std, self.velocity_limit, self.velocity_rms_floor,
                    self.min_reward_spread,
                    self.flow_lr, self.rl_lr, self.critic_lr,
                    *self.markers.values())
        if any(not math.isfinite(value) or value <= 0 for value in positive):
            raise ValueError("Physical and optimization scales must be finite and positive")
        if not math.isfinite(self.adversarial_weight) or self.adversarial_weight < 0:
            raise ValueError("Adversarial weight must be finite and nonnegative")
        if not 0 <= self.critic_label_smoothing < 0.5:
            raise ValueError("critic_label_smoothing must be in [0, 0.5)")
        if (not isinstance(self.trajectory_candidates, int)
                or isinstance(self.trajectory_candidates, bool)
                or self.trajectory_candidates < 2):
            raise ValueError("trajectory_candidates must be an integer of at least two")
        if not 0 <= self.intensity_weight <= 1 or not 0 < self.ppo_clip < 1:
            raise ValueError("Invalid reward or PPO weight")
        if self.policy_target_kl is not None and (
                isinstance(self.policy_target_kl, bool) or not math.isfinite(self.policy_target_kl)
                or self.policy_target_kl <= 0):
            raise ValueError("policy_target_kl must be finite and positive or null")
        if self.policy_kl_scope not in {"sample_mean", "rollout_max"}:
            raise ValueError("Unknown policy KL scope")
        if self.policy_kl_scope == "rollout_max" and (
                self.policy_target_kl is None or self.policy_trajectory_mode != "full_path_counterfactual"):
            raise ValueError("rollout_max requires full-path PPO with a KL target")
        if self.policy_reward_mode == "calibration":
            if (self.policy_control_space != "dab_only"
                    or self.policy_kl_scope != "rollout_max"
                    or self.policy_color_style_weight <= 0
                    or self.policy_counterfactual_estimator != "exact"
                    or self.policy_counterfactual_sampling not in {"uniform", "all"}):
                raise ValueError("calibration requires dab_only, rollout_max KL, positive policy_color_style_weight, "
                                 "and exact uniform/all counterfactual sampling")
        if self.policy_reward_mode == "local_depth":
            if (self.policy_control_space != "dab_only" or self.spatial_dab_metric not in CONTOUR_METRICS
                    or not self.policy_dab_spatial_weight or not self.policy_color_style_weight
                    or self.policy_kl_scope != "rollout_max" or self.region % 4
                    or self.policy_counterfactual_estimator != "exact"
                    or self.policy_counterfactual_sampling not in {"uniform", "all", "paired_last"}):
                raise ValueError("local_depth requires DAB-only contour and color supervision, "
                                 "rollout_max KL, region divisible by four and exact uniform/all/paired_last steps")
        for name in ("stain_h", "stain_e", "stain_d"):
            vector = tuple(getattr(self, name))
            if len(vector) != 3 or any(not math.isfinite(v) or v < 0 for v in vector) or not sum(vector):
                raise ValueError(f"Invalid optical-density vector: {name}")
            setattr(self, name, vector)
        for vector in (self.stain_e, self.stain_d):
            cosine = sum(h * v for h, v in zip(self.stain_h, vector)) / (math.hypot(*self.stain_h) * math.hypot(*vector))
            if 1 - cosine ** 2 <= 1e-5:
                raise ValueError("Stain vectors are nearly collinear")

    def marker_id(self, name: str) -> int:
        key = name.upper()
        if key not in self.markers:
            raise ValueError(f"Unknown marker {name!r}. Configured markers: {', '.join(self.markers)}")
        return tuple(self.markers).index(key)


def read_config(path: Path) -> Config:
    values = json.loads(path.read_text(encoding="utf-8"))
    # Older configs exposed fixed PPO advantage scaling; current updates use
    # within-group normalization and continuous signal-confidence weights.
    values.pop("advantage_scale", None)
    # Legacy hard feasibility gating has been replaced by continuous PPO weights.
    values.pop("policy_counterfactual_feasibility_gate", None)
    values.pop("kl_limit", None)
    return Config(**values)

