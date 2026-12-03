import pytest

from morphoflow_ihc.engine import PPOTrainingDiagnostics


def test_ppo_training_diagnostics_aggregate_signal_and_gates_by_batch_size():
    summary = PPOTrainingDiagnostics()
    summary.add({
        "signal_fraction": 0.0,
        "accepted": 0,
        "kl_rejected_passes": 0,
        "feasibility_rejection_fraction": 1.0,
    }, batch_size=1)
    summary.add({
        "signal_fraction": 0.5,
        "groups_with_any_signal": 1,
        "accepted": 2,
        "kl_rejected_passes": 1,
        "kl": 0.01,
        "feasibility_rejection_fraction": 0.25,
        "counterfactual_loo_advantage_abs": 0.002,
    }, batch_size=2)

    result = summary.as_dict()
    assert result["scope"] == "since_process_start"
    assert result["groups_observed"] == 3
    assert result["groups_with_any_signal"] == 1
    assert result["fraction_groups_with_any_signal"] == pytest.approx(1 / 3)
    assert result["mean_informative_fraction"] == pytest.approx(1 / 3)
    assert result["groups_with_accepted_pass"] == 1
    assert result["accepted_optimizer_passes"] == 2
    assert result["kl_rollback_passes"] == 1
    assert result["mean_feasibility_rejection_fraction"] == pytest.approx(0.5)
    assert result["mean_abs_loo_advantage"] == pytest.approx(0.002)


def test_ppo_training_diagnostics_leave_zero_action_arm_unmarked():
    result = PPOTrainingDiagnostics().as_dict()
    assert result["groups_observed"] == 0
    assert result["groups_with_any_signal"] == 0
    assert result["accepted_optimizer_passes"] == 0
    assert result["mean_feasibility_rejection_fraction"] is None


def test_ppo_training_diagnostics_reject_invalid_fractions():
    summary = PPOTrainingDiagnostics()
    with pytest.raises(ValueError, match="signal_fraction"):
        summary.add({"signal_fraction": 1.1}, batch_size=1)
    with pytest.raises(ValueError, match="batch size"):
        summary.add({"signal_fraction": 0.0}, batch_size=0)
