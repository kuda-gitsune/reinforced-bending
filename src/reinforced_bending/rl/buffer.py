"""On-policy rollout buffer with Generalized Advantage Estimation (GAE)."""

from __future__ import annotations

from collections.abc import Iterator

import numpy as np
import torch


class RolloutBuffer:
    """Fixed-horizon rollout storage for vectorized trajectories."""

    def __init__(
        self,
        num_steps: int,
        num_trajs: int,
        obs_dim: int,
        cont_dim: int,
        disc_dim: int,
        device: torch.device,
    ) -> None:
        self.num_steps = num_steps
        self.num_trajs = num_trajs
        self.device = device
        self.ptr = 0

        self.obs = torch.zeros((num_steps, num_trajs, obs_dim), dtype=torch.float32, device=device)
        self.raw_cont = torch.zeros(
            (num_steps, num_trajs, cont_dim), dtype=torch.float32, device=device
        )
        self.disc = torch.zeros((num_steps, num_trajs), dtype=torch.long, device=device)
        self.masks = torch.zeros((num_steps, num_trajs, disc_dim), dtype=torch.bool, device=device)
        self.log_probs = torch.zeros((num_steps, num_trajs), dtype=torch.float32, device=device)
        self.rewards = torch.zeros((num_steps, num_trajs), dtype=torch.float32, device=device)
        self.dones = torch.zeros((num_steps, num_trajs), dtype=torch.float32, device=device)
        self.values = torch.zeros((num_steps, num_trajs), dtype=torch.float32, device=device)

        self.advantages = torch.zeros((num_steps, num_trajs), dtype=torch.float32, device=device)
        self.returns = torch.zeros((num_steps, num_trajs), dtype=torch.float32, device=device)

    def reset(self) -> None:
        """Reset write pointer for the next rollout."""
        self.ptr = 0

    def add(
        self,
        obs: torch.Tensor,
        raw_cont: torch.Tensor,
        disc: torch.Tensor,
        masks: torch.Tensor,
        log_probs: torch.Tensor,
        rewards: torch.Tensor,
        dones: torch.Tensor,
        values: torch.Tensor,
    ) -> None:
        """Store one step across all parallel trajectories."""
        assert self.ptr < self.num_steps, "RolloutBuffer overflow"
        t = self.ptr
        self.obs[t] = obs
        self.raw_cont[t] = raw_cont
        self.disc[t] = disc
        self.masks[t] = masks
        self.log_probs[t] = log_probs
        self.rewards[t] = rewards
        self.dones[t] = dones
        self.values[t] = values
        self.ptr += 1

    def compute_returns_and_advantages(
        self,
        last_values: torch.Tensor,
        last_dones: torch.Tensor,
        gamma: float,
        gae_lambda: float,
    ) -> None:
        """Compute backward GAE(gamma, lambda) advantages and lambda-returns."""
        last_gae = torch.zeros(self.num_trajs, dtype=torch.float32, device=self.device)
        for t in reversed(range(self.num_steps)):
            if t == self.num_steps - 1:
                next_nonterminal = 1.0 - last_dones
                next_values = last_values
            else:
                next_nonterminal = 1.0 - self.dones[t]
                next_values = self.values[t + 1]
            delta = self.rewards[t] + gamma * next_values * next_nonterminal - self.values[t]
            last_gae = delta + gamma * gae_lambda * next_nonterminal * last_gae
            self.advantages[t] = last_gae
        self.returns = self.advantages + self.values

    def iter_minibatches(
        self,
        minibatch_size: int,
        rng: np.random.Generator | None = None,
    ) -> Iterator[tuple[torch.Tensor, ...]]:
        """Yield shuffled flattened minibatches over (num_steps * num_trajs)."""
        total = self.num_steps * self.num_trajs
        b_obs = self.obs.reshape(total, -1)
        b_raw_cont = self.raw_cont.reshape(total, -1)
        b_disc = self.disc.reshape(total)
        b_masks = self.masks.reshape(total, -1)
        b_log_probs = self.log_probs.reshape(total)
        b_advantages = self.advantages.reshape(total)
        b_returns = self.returns.reshape(total)
        b_values = self.values.reshape(total)

        if rng is not None:
            perm = torch.from_numpy(rng.permutation(total)).to(self.device)
        else:
            perm = torch.randperm(total, device=self.device)

        for start in range(0, total, minibatch_size):
            idx = perm[start : start + minibatch_size]
            yield (
                b_obs[idx],
                b_raw_cont[idx],
                b_disc[idx],
                b_masks[idx],
                b_log_probs[idx],
                b_advantages[idx],
                b_returns[idx],
                b_values[idx],
            )
