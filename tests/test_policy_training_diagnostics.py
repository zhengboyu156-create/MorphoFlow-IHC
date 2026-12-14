import pytest

from morphoflow_ihc.engine import PPOTrainingDiagnostics


def test_ppo_training_diagnostics_aggregate_signal_and_soft_weights_by_batch_size():
    summary = PPOTrainingDiagnostics()
    summary.add({
        "signal_fraction": 0.0,
        "accepted": 2,
        "kl_rejected_passes": 0,
        "mean_soft_quality_weight": 0.8,
    }, batch_size=1)
    summary.add({
        "signal_fraction": 0.5,
        "groups_with_any_signal": 1,
        "accepted": 2,
        "kl_rejected_passes": 0,
        "kl": 0.01,
        "mean_soft_quality_weight": 0.4,
        "counterfactual_loo_advantage_abs": 0.002,
    }, batch_size=2)

    result = summary.as_dict()
    assert result["scope"] == "since_process_start"
    assert result["groups_observed"] == 3
    assert result["groups_with_any_signal"] == 1
    assert result["fraction_groups_with_any_signal"] == pytest.approx(1 / 3)
    assert result["mean_informative_fraction"] == pytest.approx(1 / 3)
    assert result["groups_with_accepted_pass"] == 3
    assert result["accepted_optimizer_passes"] == 4
    assert result["kl_rollback_passes"] == 0
    assert result["mean_soft_quality_weight"] == pytest.approx(0.5333333333)
    assert result["mean_abs_loo_advantage"] == pytest.approx(0.002)


def test_ppo_training_diagnostics_leave_zero_action_arm_unmarked():
    result = PPOTrainingDiagnostics().as_dict()
    assert result["groups_observed"] == 0
    assert result["groups_with_any_signal"] == 0
    assert result["accepted_optimizer_passes"] == 0
    assert result["mean_soft_quality_weight"] is None


def test_ppo_training_diagnostics_reject_invalid_fractions():
    summary = PPOTrainingDiagnostics()
    with pytest.raises(ValueError, match="signal_fraction"):
        summary.add({"signal_fraction": 1.1}, batch_size=1)
    with pytest.raises(ValueError, match="batch size"):
        summary.add({"signal_fraction": 0.0}, batch_size=0)


def test_ppo_training_diagnostics_defer_tensor_transfer_until_summary():
    import torch

    summary = PPOTrainingDiagnostics()
    summary.add({
        "signal_fraction": torch.tensor(0.25),
        "groups_with_any_signal": torch.tensor(1),
        "accepted": 2,
        "kl_rejected_passes": 0,
        "kl": torch.tensor(0.012),
        "mean_soft_quality_weight": torch.tensor(0.75),
        "counterfactual_loo_advantage_abs": torch.tensor(0.002),
    }, batch_size=2)
    assert summary.signal_fraction_sum == 0.0
    assert len(summary._pending["signal_fraction_sum"]) == 1
    summary.add({
        "signal_fraction": torch.tensor(0.5),
        "groups_with_any_signal": torch.tensor(1),
        "accepted": 2,
        "kl_rejected_passes": 0,
        "kl": torch.tensor(0.006),
        "mean_soft_quality_weight": torch.tensor(0.5),
        "counterfactual_loo_advantage_abs": torch.tensor(0.001),
    }, batch_size=1)
    result = summary.as_dict()
    assert result["groups_with_any_signal"] == 2
    assert result["fraction_groups_with_any_signal"] == pytest.approx(2 / 3)
    assert result["mean_informative_fraction"] == pytest.approx(1 / 3)
    assert result["mean_reported_kl_on_signal_groups"] == pytest.approx(0.009)
    assert result["mean_soft_quality_weight"] == pytest.approx(2 / 3)
    assert result["mean_abs_loo_advantage"] == pytest.approx(1 / 600)
    assert not summary._pending["signal_fraction_sum"]
