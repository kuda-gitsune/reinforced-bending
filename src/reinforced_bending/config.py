"""Typed configuration dataclasses and training presets for Reinforced Bending."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path


@dataclass
class ArenaConfig:
    """Physics, timing, and geometry parameters for the circular bending arena."""

    arena_radius: float = 10.0
    min_arena_radius: float = 2.8
    shrink_start_time: float = 18.0
    max_match_time: float = 30.0
    decision_dt: float = 0.05  # 20 Hz agent decision rate (600 steps max)
    physics_substeps: int = 2
    ringout_grace: float = 0.15
    fighter_radius: float = 0.55
    linear_drag: float = 6.5
    hitstun_drag_scale: float = 0.45
    max_turn_rate: float = 18.0  # rad/s
    chi_max: float = 100.0
    chi_regen_per_sec: float = 14.0
    avatar_cooldown_scale: float = 0.92
    avatar_state_hp_frac: float = 0.35
    avatar_state_duration: float = 5.0

    @property
    def sub_dt(self) -> float:
        """Duration of a single physics integration substep."""
        return self.decision_dt / float(self.physics_substeps)

    @property
    def max_steps(self) -> int:
        """Maximum decision steps per match."""
        return int(round(self.max_match_time / self.decision_dt))


@dataclass
class RewardConfig:
    """Reward shaping and terminal outcome weights."""

    ko_win: float = 5.0
    ko_loss: float = -5.0
    ringout_win: float = 5.5
    ringout_loss: float = -5.5
    double_ko: float = -1.0
    timeout_base: float = -2.0
    timeout_hp_diff_scale: float = 0.5
    damage_scale: float = 0.03
    outward_kb_scale: float = 0.015
    block_deflect_bonus: float = 0.08
    edge_danger_penalty: float = 0.008
    edge_danger_threshold: float = 0.78
    time_penalty_per_step: float = 0.002


@dataclass
class PPOConfig:
    """Hyperparameters for Proximal Policy Optimization with GAE."""

    hidden_dim: int = 256
    learning_rate: float = 3e-4
    gamma: float = 0.99
    gae_lambda: float = 0.95
    clip_coef: float = 0.2
    vf_coef: float = 0.5
    ent_coef: float = 0.01
    max_grad_norm: float = 0.5
    target_kl: float = 0.03
    update_epochs: int = 4
    minibatch_size: int = 256
    rollout_steps: int = 256


@dataclass
class TrainConfig:
    """End-to-end training configuration for single, league, or avatar training."""

    preset: str = "standard"
    mode: str = "league"  # "league" | "single" | "avatar"
    element: str = "water"
    total_steps_per_bender: int = 250_000
    num_envs: int = 16
    seed: int = 42
    device: str = "auto"
    output_dir: Path = field(default_factory=lambda: Path("outputs"))
    eval_interval_rounds: int = 5
    eval_episodes: int = 12
    snapshot_interval_rounds: int = 4
    league_round_updates: int = 2
    warmup_fraction: float = 0.25
    pfsp_power: float = 1.5
    resume: bool = False
    arena: ArenaConfig = field(default_factory=ArenaConfig)
    reward: RewardConfig = field(default_factory=RewardConfig)
    ppo: PPOConfig = field(default_factory=PPOConfig)


@dataclass
class TournamentConfig:
    """Configuration for Round-Robin, Knockout, and Ango Challenger tournament."""

    matches_per_pair: int = 10
    best_of: int = 5
    seed: int = 101
    deterministic: bool = False
    record_gifs: bool = False
    output_dir: Path = field(default_factory=lambda: Path("outputs"))
    arena: ArenaConfig = field(default_factory=ArenaConfig)


def make_train_config(
    preset: str = "standard",
    *,
    mode: str = "league",
    element: str = "water",
    steps: int | None = None,
    num_envs: int | None = None,
    seed: int = 42,
    device: str = "auto",
    output_dir: str | Path = "outputs",
    resume: bool = False,
) -> TrainConfig:
    """Build a TrainConfig from a named preset ('quick', 'standard', 'full')."""
    preset_key = preset.lower()
    if preset_key == "quick":
        total_steps = 32_768
        envs = 16
        rollout_steps = 128
        minibatch_size = 256
        eval_interval = 4
        eval_episodes = 8
        snap_interval = 2
        round_updates = 2
    elif preset_key == "standard":
        total_steps = 262_144
        envs = 16
        rollout_steps = 256
        minibatch_size = 256
        eval_interval = 4
        eval_episodes = 12
        snap_interval = 4
        round_updates = 2
    elif preset_key == "full":
        total_steps = 1_048_576
        envs = 32
        rollout_steps = 256
        minibatch_size = 512
        eval_interval = 8
        eval_episodes = 12
        snap_interval = 6
        round_updates = 3
    else:
        raise ValueError(f"Unknown preset '{preset}'. Choose from: quick, standard, full.")

    ppo_cfg = PPOConfig(rollout_steps=rollout_steps, minibatch_size=minibatch_size)
    return TrainConfig(
        preset=preset_key,
        mode=mode,
        element=element,
        total_steps_per_bender=steps if steps is not None else total_steps,
        num_envs=num_envs if num_envs is not None else envs,
        seed=seed,
        device=device,
        output_dir=Path(output_dir),
        eval_interval_rounds=eval_interval,
        eval_episodes=eval_episodes,
        snapshot_interval_rounds=snap_interval,
        league_round_updates=round_updates,
        resume=resume,
        ppo=ppo_cfg,
    )
