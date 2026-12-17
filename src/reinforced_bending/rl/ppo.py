"""Proximal Policy Optimization (PPO-Clip) updater."""

from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn

from reinforced_bending.config import PPOConfig
from reinforced_bending.rl.buffer import RolloutBuffer
from reinforced_bending.rl.network import ActorCritic


class PPOUpdater:
    """Performs clipped surrogate PPO updates with clipped value loss and KL guard."""

    def __init__(self, model: ActorCritic, cfg: PPOConfig) -> None:
        self.model = model
        self.cfg = cfg
        self.optimizer = torch.optim.Adam(model.parameters(), lr=cfg.learning_rate, eps=1e-5)

    def update(
        self, buffer: RolloutBuffer, rng: np.random.Generator | None = None
    ) -> dict[str, float]:
        """Run update_epochs over minibatches in buffer and return scalar training metrics."""
        self.model.train()
        policy_losses: list[float] = []
        value_losses: list[float] = []
        entropies: list[float] = []
        approx_kls: list[float] = []
        clip_fracs: list[float] = []

        stop_early = False
        for _ in range(self.cfg.update_epochs):
            for (
                b_obs,
                b_raw_cont,
                b_disc,
                b_masks,
                b_old_logp,
                b_adv,
                b_ret,
                b_old_val,
            ) in buffer.iter_minibatches(self.cfg.minibatch_size, rng=rng):
                if b_adv.numel() > 1:
                    b_adv = (b_adv - b_adv.mean()) / (b_adv.std() + 1e-8)

                new_logp, entropy, new_val = self.model.evaluate_actions(
                    b_obs, b_raw_cont, b_disc, b_masks
                )
                log_ratio = new_logp - b_old_logp
                ratio = torch.exp(log_ratio)

                with torch.no_grad():
                    approx_kl = ((ratio - 1.0) - log_ratio).mean().item()
                    clip_frac = ((ratio - 1.0).abs() > self.cfg.clip_coef).float().mean().item()

                pg_loss1 = -b_adv * ratio
                pg_loss2 = -b_adv * torch.clamp(
                    ratio, 1.0 - self.cfg.clip_coef, 1.0 + self.cfg.clip_coef
                )
                pg_loss = torch.max(pg_loss1, pg_loss2).mean()

                # Clipped value loss
                v_loss_unclipped = (new_val - b_ret) ** 2
                v_clipped = b_old_val + torch.clamp(
                    new_val - b_old_val, -self.cfg.clip_coef, self.cfg.clip_coef
                )
                v_loss_clipped = (v_clipped - b_ret) ** 2
                v_loss = 0.5 * torch.max(v_loss_unclipped, v_loss_clipped).mean()

                ent_loss = entropy.mean()
                loss = pg_loss - self.cfg.ent_coef * ent_loss + self.cfg.vf_coef * v_loss

                self.optimizer.zero_grad(set_to_none=True)
                loss.backward()
                nn.utils.clip_grad_norm_(self.model.parameters(), self.cfg.max_grad_norm)
                self.optimizer.step()

                policy_losses.append(float(pg_loss.item()))
                value_losses.append(float(v_loss.item()))
                entropies.append(float(ent_loss.item()))
                approx_kls.append(float(approx_kl))
                clip_fracs.append(float(clip_frac))

                if self.cfg.target_kl > 0.0 and approx_kl > self.cfg.target_kl * 1.5:
                    stop_early = True
                    break
            if stop_early:
                break

        with torch.no_grad():
            y_pred = buffer.values.reshape(-1)
            y_true = buffer.returns.reshape(-1)
            var_y = torch.var(y_true)
            explained_var = 0.0 if var_y < 1e-8 else float(1.0 - torch.var(y_true - y_pred) / var_y)

        return {
            "policy_loss": float(np.mean(policy_losses)) if policy_losses else 0.0,
            "value_loss": float(np.mean(value_losses)) if value_losses else 0.0,
            "entropy": float(np.mean(entropies)) if entropies else 0.0,
            "approx_kl": float(np.mean(approx_kls)) if approx_kls else 0.0,
            "clip_frac": float(np.mean(clip_fracs)) if clip_fracs else 0.0,
            "explained_variance": explained_var,
        }
