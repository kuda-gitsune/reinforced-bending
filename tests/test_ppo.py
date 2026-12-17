"""Tests for ActorCritic masking, log-prob consistency, exact GAE, and PPO updates."""

from __future__ import annotations

import numpy as np
import torch

from reinforced_bending.config import PPOConfig
from reinforced_bending.env.observations import OBS_DIM
from reinforced_bending.rl.buffer import RolloutBuffer
from reinforced_bending.rl.network import ActorCritic
from reinforced_bending.rl.ppo import PPOUpdater


def test_actor_critic_masking_and_logprob_consistency() -> None:
    torch.manual_seed(0)
    model = ActorCritic(OBS_DIM, 4, 5, hidden_dim=64)
    obs = torch.randn(8, OBS_DIM)
    mask = torch.tensor(
        [[True, True, False, False, False]] * 8,
        dtype=torch.bool,
    )

    raw_cont, env_cont, disc, logp, entropy, value = model.get_action_and_value(obs, mask)
    assert env_cont.min() >= -1.0 and env_cont.max() <= 1.0
    assert torch.all((disc == 0) | (disc == 1))
    assert value.shape == (8,)

    # Re-evaluating exact stored raw_cont & disc MUST give ratio == 1.0
    eval_logp, eval_ent, eval_val = model.evaluate_actions(obs, raw_cont, disc, mask)
    assert torch.allclose(logp, eval_logp, atol=1e-5)
    assert torch.allclose(entropy, eval_ent, atol=1e-5)
    assert torch.allclose(value, eval_val, atol=1e-5)


def test_gae_matches_hand_computed_values() -> None:
    device = torch.device("cpu")
    buf = RolloutBuffer(num_steps=3, num_trajs=1, obs_dim=4, cont_dim=4, disc_dim=5, device=device)

    rewards = [1.0, 2.0, 3.0]
    values = [0.5, 0.8, 1.2]
    dones = [0.0, 1.0, 0.0]
    for t in range(3):
        buf.add(
            obs=torch.zeros((1, 4)),
            raw_cont=torch.zeros((1, 4)),
            disc=torch.zeros((1,), dtype=torch.long),
            masks=torch.ones((1, 5), dtype=torch.bool),
            log_probs=torch.zeros((1,)),
            rewards=torch.tensor([rewards[t]]),
            dones=torch.tensor([dones[t]]),
            values=torch.tensor([values[t]]),
        )

    gamma, lam = 0.9, 0.5
    last_val = torch.tensor([2.0])
    last_done = torch.tensor([0.0])
    buf.compute_returns_and_advantages(last_val, last_done, gamma, lam)

    # Hand-compute backward:
    # t=2: delta2 = 3.0 + 0.9*1*2.0 - 1.2 = 3.6; adv2 = 3.6
    # t=1 (done=1): delta1 = 2.0 + 0 - 0.8 = 1.2; adv1 = 1.2
    # t=0 (done=0): delta0 = 1.0 + 0.9*0.8 - 0.5 = 1.22; adv0 = 1.22 + 0.9*0.5*1.2 = 1.76
    expected_adv = np.array([1.76, 1.2, 3.6], dtype=np.float32)
    got_adv = buf.advantages[:, 0].numpy()
    assert np.allclose(got_adv, expected_adv, atol=1e-5)


def test_ppo_update_changes_weights_with_finite_loss() -> None:
    torch.manual_seed(1)
    device = torch.device("cpu")
    model = ActorCritic(OBS_DIM, 4, 5, hidden_dim=64).to(device)
    cfg = PPOConfig(hidden_dim=64, minibatch_size=16, update_epochs=2, rollout_steps=16)
    updater = PPOUpdater(model, cfg)
    buf = RolloutBuffer(16, 2, OBS_DIM, 4, 5, device)

    for _ in range(16):
        obs = torch.randn(2, OBS_DIM)
        mask = torch.ones(2, 5, dtype=torch.bool)
        with torch.no_grad():
            raw_c, _, d, lp, _, v = model.get_action_and_value(obs, mask)
        buf.add(obs, raw_c, d, mask, lp, torch.ones(2), torch.zeros(2), v)

    buf.compute_returns_and_advantages(torch.zeros(2), torch.zeros(2), cfg.gamma, cfg.gae_lambda)
    before = [p.clone() for p in model.parameters()]
    stats = updater.update(buf)
    after = list(model.parameters())

    assert all(np.isfinite(val) for val in stats.values())
    assert any(not torch.equal(b, a) for b, a in zip(before, after, strict=True))
