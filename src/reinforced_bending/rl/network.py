"""Hybrid continuous+discrete Actor-Critic neural network and checkpoint I/O."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
from torch.distributions import Categorical, Normal

from reinforced_bending.env.observations import OBS_DIM


def _ortho_init(layer: nn.Linear, std: float = np.sqrt(2.0), bias_const: float = 0.0) -> nn.Linear:
    nn.init.orthogonal_(layer.weight, std)
    nn.init.constant_(layer.bias, bias_const)
    return layer


class ActorCritic(nn.Module):
    """Separate-trunk Actor-Critic: 4D continuous controls + 5-way masked discrete ability."""

    def __init__(
        self,
        obs_dim: int = OBS_DIM,
        cont_dim: int = 4,
        disc_dim: int = 5,
        hidden_dim: int = 256,
    ) -> None:
        super().__init__()
        self.obs_dim = obs_dim
        self.cont_dim = cont_dim
        self.disc_dim = disc_dim
        self.hidden_dim = hidden_dim

        self.actor_net = nn.Sequential(
            _ortho_init(nn.Linear(obs_dim, hidden_dim)),
            nn.LayerNorm(hidden_dim),
            nn.Tanh(),
            _ortho_init(nn.Linear(hidden_dim, hidden_dim)),
            nn.LayerNorm(hidden_dim),
            nn.Tanh(),
        )
        self.critic_net = nn.Sequential(
            _ortho_init(nn.Linear(obs_dim, hidden_dim)),
            nn.LayerNorm(hidden_dim),
            nn.Tanh(),
            _ortho_init(nn.Linear(hidden_dim, hidden_dim)),
            nn.LayerNorm(hidden_dim),
            nn.Tanh(),
        )

        self.actor_mean = _ortho_init(nn.Linear(hidden_dim, cont_dim), std=0.01)
        self.actor_logstd = nn.Parameter(torch.full((1, cont_dim), -0.3))
        self.actor_disc = _ortho_init(nn.Linear(hidden_dim, disc_dim), std=0.01)
        self.critic_head = _ortho_init(nn.Linear(hidden_dim, 1), std=1.0)

    def _actor_dists(
        self, obs: torch.Tensor, action_mask: torch.Tensor
    ) -> tuple[Normal, Categorical]:
        h = self.actor_net(obs)
        mean = torch.tanh(self.actor_mean(h))
        logstd = torch.clamp(self.actor_logstd, -2.0, 0.5).expand_as(mean)
        cont_dist = Normal(mean, torch.exp(logstd))

        logits = self.actor_disc(h)
        # Ensure at least slot 0 is valid to avoid all-masked NaNs
        safe_mask = action_mask.bool()
        masked_logits = logits.masked_fill(~safe_mask, -1e8)
        disc_dist = Categorical(logits=masked_logits)
        return cont_dist, disc_dist

    def get_value(self, obs: torch.Tensor) -> torch.Tensor:
        """Compute state value V(s) of shape (B,)."""
        return self.critic_head(self.critic_net(obs)).squeeze(-1)

    def get_action_and_value(
        self,
        obs: torch.Tensor,
        action_mask: torch.Tensor,
        *,
        deterministic: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Sample or take mode actions -> (raw_cont, env_cont, disc, log_prob, entropy, value)."""
        cont_dist, disc_dist = self._actor_dists(obs, action_mask)
        if deterministic:
            raw_cont = cont_dist.mean
            disc = torch.argmax(disc_dist.probs, dim=-1)
        else:
            raw_cont = cont_dist.sample()
            disc = disc_dist.sample()

        env_cont = torch.clamp(raw_cont, -1.0, 1.0)
        log_prob = cont_dist.log_prob(raw_cont).sum(dim=-1) + disc_dist.log_prob(disc)
        entropy = cont_dist.entropy().sum(dim=-1) + disc_dist.entropy()
        value = self.get_value(obs)
        return raw_cont, env_cont, disc, log_prob, entropy, value

    def evaluate_actions(
        self,
        obs: torch.Tensor,
        raw_cont: torch.Tensor,
        disc: torch.Tensor,
        action_mask: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Re-evaluate stored (raw_cont, disc) actions for PPO ratio & value loss."""
        cont_dist, disc_dist = self._actor_dists(obs, action_mask)
        log_prob = cont_dist.log_prob(raw_cont).sum(dim=-1) + disc_dist.log_prob(disc)
        entropy = cont_dist.entropy().sum(dim=-1) + disc_dist.entropy()
        value = self.get_value(obs)
        return log_prob, entropy, value


def save_checkpoint(
    path: str | Path,
    model: ActorCritic,
    *,
    element: str,
    step: int,
    elo: float = 1000.0,
    extra: dict[str, Any] | None = None,
    optimizer_state_dict: dict[str, Any] | None = None,
) -> Path:
    """Save model weights and metadata cleanly (compatible with weights_only=True)."""
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    payload: dict[str, Any] = {
        "state_dict": model.state_dict(),
        "obs_dim": int(model.obs_dim),
        "cont_dim": int(model.cont_dim),
        "disc_dim": int(model.disc_dim),
        "hidden_dim": int(model.hidden_dim),
        "element": str(element),
        "step": int(step),
        "elo": float(elo),
    }
    if extra:
        payload["extra"] = dict(extra)
    if optimizer_state_dict is not None:
        payload["optimizer_state_dict"] = optimizer_state_dict
    torch.save(payload, out)
    return out


def load_checkpoint(
    path: str | Path,
    device: str | torch.device = "cpu",
) -> tuple[ActorCritic, dict[str, Any]]:
    """Load an ActorCritic model and metadata dict from disk."""
    ckpt = torch.load(Path(path), map_location=device, weights_only=True)
    model = ActorCritic(
        obs_dim=int(ckpt.get("obs_dim", OBS_DIM)),
        cont_dim=int(ckpt.get("cont_dim", 4)),
        disc_dim=int(ckpt.get("disc_dim", 5)),
        hidden_dim=int(ckpt.get("hidden_dim", 256)),
    ).to(device)
    model.load_state_dict(ckpt["state_dict"])
    model.eval()
    meta = {
        "element": str(ckpt.get("element", "water")),
        "step": int(ckpt.get("step", 0)),
        "elo": float(ckpt.get("elo", 1000.0)),
        "extra": ckpt.get("extra", {}),
        "optimizer_state_dict": ckpt.get("optimizer_state_dict"),
    }
    return model, meta
