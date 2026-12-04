import torch

from morphoflow_ihc.config import Config
from morphoflow_ihc.engine import (
    flow_optimizers,
    open_checkpoint,
    restore_critic_optimizer,
    save_checkpoint,
)
from morphoflow_ihc.model import IHCCritic, StainFlow, VelocityPolicy


def test_patchgan_logits_are_identical_in_train_and_eval_modes():
    torch.manual_seed(101)
    critic = IHCCritic(markers=2)
    image = torch.randn(1, 3, 64, 64)
    marker = torch.tensor([1])

    critic.eval()
    with torch.no_grad():
        eval_logits = critic(image, marker)
    critic.train()
    with torch.no_grad():
        train_logits = critic(image, marker)

    torch.testing.assert_close(train_logits, eval_logits, rtol=0, atol=1e-6)
    assert not any("running_mean" in key or "running_var" in key
                   for key in critic.state_dict())


def test_open_checkpoint_migrates_legacy_critic_batchnorm_buffers(tmp_path):
    torch.manual_seed(102)
    cfg = Config(crop=32, region=8, context=16, overlap=8,
                 channel_mult=(1, 1), morphology_width=8,
                 morphology_channels=8, patch_projection_dim=8,
                 nce_patches=4)
    model, policy = StainFlow(cfg), VelocityPolicy(cfg)
    flow_optimizer, critic_optimizer = flow_optimizers(model)
    policy_optimizer = torch.optim.AdamW(policy.parameters(), lr=cfg.rl_lr,
                                         weight_decay=0.0)

    # Populate critic Adam state to ensure it remains loadable after the
    # normalization buffers are migrated away.
    image = torch.randn(1, 3, 32, 32)
    marker = torch.tensor([0])
    critic_optimizer.zero_grad(set_to_none=True)
    model.critic(image, marker).square().mean().backward()
    critic_optimizer.step()

    path = tmp_path / "joint.pt"
    save_checkpoint(path, model, policy_optimizer, 1, "rl", policy,
                    critic_optimizer=critic_optimizer,
                    policy_objective="ppo", flow_optimizer=flow_optimizer,
                    run={"cache_index_sha256": "test", "seed": 1,
                         "batch": 1, "amp": "torch.float32"})
    legacy = torch.load(path, map_location="cpu", weights_only=False)
    for index, channels in ((3, 64), (6, 128), (9, 256)):
        prefix = f"critic.model.{index}"
        legacy["model"][f"{prefix}.running_mean"] = torch.randn(channels)
        legacy["model"][f"{prefix}.running_var"] = torch.rand(channels) + 0.5
        legacy["model"][f"{prefix}.num_batches_tracked"] = torch.tensor(10)
    torch.save(legacy, path)

    loaded_model, loaded_policy, state = open_checkpoint(path, torch.device("cpu"))
    assert loaded_policy is not None
    assert state["_critic_norm_migrated"] is True
    new_flow_optimizer, new_critic_optimizer = flow_optimizers(loaded_model)
    assert restore_critic_optimizer(new_critic_optimizer, state) is False
    assert len(new_critic_optimizer.state) == 0
    new_flow_optimizer.load_state_dict(state["flow_optimizer"])
    assert not any("running_mean" in key or "running_var" in key
                   for key in loaded_model.state_dict())
