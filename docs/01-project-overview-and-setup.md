# 01 — Project Overview & `uv` Setup

## 1. Inspiration & Goal

In EmergentIntelligence's video *"AI Learns to Fight using Bending (deep reinforcement learning)"*, four elemental agents—**Kitara (Water)**, **Tofu (Earth)**, **Zoku (Fire)**, and **Tenzo (Air)**—start with randomly initialized neural networks that immediately stumble off the platform. Through hours of **Proximal Policy Optimization (PPO)** self-play inside a physics-based arena, they independently learn spacing, projectile dodging, wall shielding, ring-outs, and elemental combos, culminating in a tournament and a showdown against **Ango (the Avatar)** who wields all four elements.

**Reinforced Bending** recreates that entire pipeline cleanly in **Python 3.12** managed by **`uv`**.

## 2. Why `uv` + `src/` Layout?

- **Deterministic Python & Lockfile**: `.python-version` pins `3.12`, and `pyproject.toml` + `uv.lock` ensure reproducible dependencies (`torch`, `numpy`, `pygame`, `matplotlib`, `pillow`, `typer`, `rich`, `pytest`, `ruff`).
- **Editable Package Entry Point**: Using the `src/reinforced_bending/` layout with `[project.scripts] bending = "reinforced_bending.cli:app"` lets you run any subcommand directly via `uv run bending <subcommand>`.

## 3. Repository Map

```text
Reinforced Bending/
├── .python-version
├── pyproject.toml
├── README.md
├── docs/                                # Concept-by-concept Markdown guides (01–13)
├── src/reinforced_bending/
│   ├── config.py                        # ArenaConfig, RewardConfig, PPOConfig, presets
│   ├── cli.py                           # Typer + Rich CLI (`bending ...`)
│   ├── env/
│   │   ├── elements.py                  # Element enum, BenderProfile, ability specs
│   │   ├── entities.py                  # FighterState, Projectile, EarthWall, HazardZone
│   │   ├── physics.py                   # 2D substep physics, collisions, clashes, ring-outs
│   │   ├── observations.py              # 88-dim normalized egocentric state encoder
│   │   ├── rewards.py                   # Dense + terminal + anti-stalling rewards
│   │   └── arena.py                     # BendingArenaEnv & VectorizedArenaEnv
│   ├── rl/
│   │   ├── network.py                   # Hybrid ActorCritic + checkpoint I/O
│   │   ├── buffer.py                    # RolloutBuffer + backward GAE
│   │   ├── ppo.py                       # PPO-Clip updater
│   │   ├── baselines.py                 # RandomBot, ChaserBot, TacticalBot
│   │   ├── self_play.py                 # OpponentPool + PFSP sampling
│   │   └── trainer.py                   # train_single, train_league, train_avatar
│   ├── tournament/
│   │   ├── elo.py                       # Elo rating calculation & EloRecord
│   │   ├── plotting.py                  # Dark-themed Matplotlib analytics
│   │   └── runner.py                    # Round-robin, knockout, Ango challenge
│   └── render/
│       ├── renderer.py                  # Pygame 2D arena, particles, HUD
│       ├── recorder.py                  # Headless GIF match & progression recorder
│       └── human_play.py                # Live watch & WASD+Mouse play mode
└── tests/                               # Unit & integration test suite
```

## 4. Training Presets (`src/reinforced_bending/config.py`)

`make_train_config(preset=...)` provides three calibrated presets:

| Preset | Steps / Bender | Parallel Arenas | Rollout Steps | Minibatch Size | Typical Use |
|---|---:|---:|---:|---:|---|
| `quick` | 32,768 | 16 | 128 | 256 | Fast pipeline verification & smoke demos |
| `standard` | 262,144 | 16 | 256 | 256 | Strong tactical policies in minutes |
| `full` | 1,048,576 | 32 | 256 | 512 | High-skill league play & subtle counter-play |

## 5. CLI Reference (`src/reinforced_bending/cli.py`)

- `uv run bending demo` — Trains all 4 benders (`quick` league) + Ango, runs the tournament, generates Matplotlib charts, and exports animated GIFs.
- `uv run bending train --mode league --preset standard` — Runs full 4-element alternating league training (add `--resume` to continue from existing `*_latest.pt` checkpoints, or `--output-dir <path>` to save into a separate folder).
- `uv run bending train --mode single --element fire --preset standard` — Trains a single elemental specialist (supports `--resume`).
- `uv run bending train --mode avatar --preset standard` — Trains Ango against the trained elemental champions (supports `--resume`).
- `uv run bending tournament --record-gifs` — Evaluates checkpoints via Round-Robin, Knockout Bracket, and Ango Boss Match.
- `uv run bending watch` — Opens a live Pygame window to spectate any two checkpoints or bots.
- `uv run bending play` — Control a bender manually with `WASD` + Mouse + `Space` + `Q`.
- `uv run bending record` — Exports any matchup headlessly to an animated `.gif`.

## 6. GPU / CUDA Support (`cu128`)

`pyproject.toml` configures `uv` to pull PyTorch from the official **`pytorch-cu128`** index (`https://download.pytorch.org/whl/cu128`) on Windows and Linux.

- By default, `bending train` uses `--device auto`, which automatically selects `cuda` when an NVIDIA GPU is available and falls back to `cpu` otherwise.
- You can force either backend explicitly via `--device cuda` or `--device cpu`.
- Single-match tournament evaluation and live Pygame rendering run on CPU to avoid unnecessary host-to-device transfer overhead on batch-size-1 inference.
