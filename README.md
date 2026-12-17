# Reinforced Bending

A complete **Deep Reinforcement Learning (Deep RL)** recreation of EmergentIntelligence's *"AI Learns to Fight using Bending"* (`https://youtu.be/863RiE3EwVM`), built from scratch in **Python** and **`uv`** using **PyTorch PPO Self-Play**, a deterministic **2D physics combat engine**, **Pygame** visualization, **Matplotlib** analytics, and a full concept-by-concept Markdown textbook in [`docs/`](docs/INDEX.md).

## The Five Benders

| Fighter | Element | Archetype | Slot 1 (Primary) | Slot 2 (Defense / Mobility) | Slot 3 (Special) |
|---|---|---|---|---|---|
| **Kitara** | Water | Balanced / Control | Water Whip | Water Vortex (shield + deflect) | Ice Shards (3-fan + Chill) |
| **Tofu** | Earth | Tank / Bruiser | Boulder (crushes light projectiles) | Earth Wall (destructible barrier) | Seismic Slam (AoE + wall shatter) |
| **Zoku** | Fire | Aggro / Burn | Fireball (splash + Burn DoT) | Flame Dash (fire trail hazard) | Fire Nova (55° cone burst) |
| **Tenzo** | Air | High-Mobility / Knockback | Air Gust (deflects projectiles) | Cyclone Dash (KB-immune dash) | Tornado (traveling vortex) |
| **Ango** | Avatar | Stance-Switcher | Channels active element | Channels active element | Channels active element (+ Slot 4 Switch & Avatar State) |

## Quickstart (`uv`)

```powershell
# 1. Sync environment (Python 3.12 + PyTorch, Pygame, Matplotlib, Typer, Rich)
uv sync

# 2. Run the full automated demo (4-element league + Ango + tournament + plots + GIFs)
uv run bending demo

# 3. Run longer standard league training (or continue an existing run with --resume)
uv run bending train --mode league --preset standard
uv run bending train --mode league --preset standard --resume

# 4. Train Ango (the Avatar) against the trained elemental champions (use --output-dir to keep runs separate)
uv run bending train --mode avatar --preset standard

# 5. Run Round-Robin + Knockout + Ango Boss Challenge tournament
uv run bending tournament --record-gifs

# 6. Watch two trained benders fight live
uv run bending watch --p1 outputs/checkpoints/fire_latest.pt --p2 outputs/checkpoints/water_latest.pt --p1-element fire --p2-element water

# 7. Play yourself (WASD + Mouse + LMB / Space / RMB / Q) against an AI
uv run bending play --element fire --opponent outputs/checkpoints/water_latest.pt --opponent-element water
```

## Project Architecture

```mermaid
flowchart LR
    ENV["2D Physics Arena<br/>(VectorizedArenaEnv)"] -->|88-dim obs + mask| AC["PyTorch Actor-Critic<br/>(4D Cont + 5-way Masked Disc)"]
    AC -->|Actions| ENV
    ENV -->|Rewards + Transitions| BUF["RolloutBuffer + GAE"]
    BUF --> PPO["PPO-Clip Updater"]
    PPO -->|Weights| AC
    AC -->|Snapshots| POOL["PFSP OpponentPool"]
    POOL -->|Curriculum & Self-Play| ENV
    AC --> TOURN["Tournament + Elo + Plots + GIFs"]
```

## Concept Documentation (`docs/`)

Every mathematical, algorithmic, and engineering concept in this project is documented in detail in [`docs/INDEX.md`](docs/INDEX.md):

1. [Project Overview & `uv` Setup](docs/01-project-overview-and-setup.md)
2. [RL Foundations & Markov Decision Processes](docs/02-rl-foundations-mdp.md)
3. [2D Physics Engine & Arena Design](docs/03-physics-and-arena-design.md)
4. [Elements, Benders & Asymmetric Kits](docs/04-elements-and-benders.md)
5. [Observation & Hybrid Action Spaces](docs/05-observation-and-action-spaces.md)
6. [Reward Shaping & Anti-Stalling](docs/06-reward-shaping-and-anti-stalling.md)
7. [Neural Network Architecture (Actor-Critic)](docs/07-neural-network-architecture.md)
8. [PPO-Clip & Generalized Advantage Estimation](docs/08-ppo-and-gae.md)
9. [Self-Play, PFSP & League Training](docs/09-self-play-and-league-training.md)
10. [Training Milestones & Curriculum](docs/10-training-milestones-and-curriculum.md)
11. [Tournament Format, Elo & Evaluation](docs/11-tournament-elo-and-evaluation.md)
12. [Pygame Visualization, Headless GIFs & Human Play](docs/12-visualization-and-replays.md)
13. [Emergent Behaviors & Experiments](docs/13-emergent-behaviors-and-experiments.md)

## Running Tests & Linting

```powershell
uv run pytest -v
uv run ruff check src tests
```
