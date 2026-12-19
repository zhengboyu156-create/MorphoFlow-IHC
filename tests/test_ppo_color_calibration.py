import pytest
import torch

from morphoflow_ihc.config import Config
from scripts.calibrate_ppo_color_style import coefficient, measure


def test_coefficient_from_paired_changes():
    weight, base, color = coefficient([1., -3., 2.], [.5, -1.5, 1.])
    assert (weight, base, color) == (2., 2., 1.)
    with pytest.raises(ValueError):
        coefficient([1., 2.], [0., 0.])
    with pytest.raises(ValueError):
        coefficient([float("nan")], [1.])


def test_measure_uses_same_pair_and_no_active_color_weight():
    cfg = Config(markers={"HER2": .35}, crop=64, region=8, reward_region=32,
                 context=16, overlap=8, channel_mult=(1, 1), flow_space="stain",
                 policy_trajectory_mode="full_path_counterfactual",
                 policy_reward_mode="regional_mass")
    reference = torch.full((1, 3, 64, 64), -.2)
    wrong = reference.clone()
    wrong[:, 0] += .3
    mass, color = measure(cfg, reference, reference, reference, wrong, torch.zeros(1, dtype=torch.long))
    assert mass <= 0 and color < 0
