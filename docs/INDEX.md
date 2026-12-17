# Reinforced Bending — Concept Documentation Index

This directory documents **every single concept** required to understand, modify, and extend the **Reinforced Bending** simulation — from Markov Decision Processes and continuous-time 2D physics integration to hybrid continuous/discrete PPO, Prioritized Fictitious Self-Play (PFSP), Elo tournament statistics, and headless Pygame rendering.

## Reading Map

| # | Document | Core Concepts Covered | Primary Code Files |
|---:|---|---|---|
| 01 | [Project Overview & `uv` Setup](01-project-overview-and-setup.md) | `uv` workspace, `pyproject.toml`, presets, CLI entry points | `pyproject.toml`, `src/reinforced_bending/config.py`, `src/reinforced_bending/cli.py` |
| 02 | [RL Foundations & MDP](02-rl-foundations-mdp.md) | States, actions, transitions, returns, discounting, stochastic games | `src/reinforced_bending/env/arena.py` |
| 03 | [Physics & Arena Design](03-physics-and-arena-design.md) | Substep integration, exponential drag, capsule collision, projectile clashes, sudden death | `src/reinforced_bending/env/physics.py`, `src/reinforced_bending/env/entities.py` |
| 04 | [Elements & Benders](04-elements-and-benders.md) | Asymmetric stats, Kitara, Tofu, Zoku, Tenzo, Ango, Avatar State | `src/reinforced_bending/env/elements.py` |
| 05 | [Observation & Action Spaces](05-observation-and-action-spaces.md) | 88-dim egocentric features, normalization, hybrid 4D+5D action masking | `src/reinforced_bending/env/observations.py`, `src/reinforced_bending/env/physics.py` |
| 06 | [Reward Shaping & Anti-Stalling](06-reward-shaping-and-anti-stalling.md) | Sparse vs. dense rewards, zero-sum combat, ring-out potential, anti-timeout penalties | `src/reinforced_bending/env/rewards.py` |
| 07 | [Neural Network Architecture](07-neural-network-architecture.md) | Separate Actor/Critic trunks, LayerNorm, Tanh, orthogonal init, masked logits | `src/reinforced_bending/rl/network.py` |
| 08 | [PPO & GAE](08-ppo-and-gae.md) | Generalized Advantage Estimation, importance ratios, clipped surrogate, KL early stop | `src/reinforced_bending/rl/buffer.py`, `src/reinforced_bending/rl/ppo.py` |
| 09 | [Self-Play & League Training](09-self-play-and-league-training.md) | Non-transitivity, mirror play, PFSP opponent sampling, alternating league rounds | `src/reinforced_bending/rl/self_play.py`, `src/reinforced_bending/rl/trainer.py` |
| 10 | [Training Milestones & Curriculum](10-training-milestones-and-curriculum.md) | Heuristic bots, warmup schedule, milestone snapshots, Ango boss training | `src/reinforced_bending/rl/baselines.py`, `src/reinforced_bending/rl/trainer.py` |
| 11 | [Tournament, Elo & Evaluation](11-tournament-elo-and-evaluation.md) | Round-robin matrix, Elo equations, knockout bracket, Matplotlib analytics | `src/reinforced_bending/tournament/elo.py`, `runner.py`, `plotting.py` |
| 12 | [Visualization & Replays](12-visualization-and-replays.md) | World-to-screen projection, particle bursts, headless Surface-to-GIF, human play | `src/reinforced_bending/render/renderer.py`, `recorder.py`, `human_play.py` |
| 13 | [Emergent Behaviors & Experiments](13-emergent-behaviors-and-experiments.md) | Emergent tactics at 0h–12h, failure modes, tuning experiments | `src/reinforced_bending/config.py` |

## End-to-End Dataflow

```mermaid
flowchart TD
    CFG["TrainConfig / ArenaConfig"] --> VEC["VectorizedArenaEnv (N parallel arenas)"]
    VEC -->|"obs (N, 88), mask (N, 5)"| NET["ActorCritic (PyTorch)"]
    VEC -->|"opp obs, opp mask"| POOL["OpponentPool (Mirror + PFSP + Bots)"]
    NET -->|"raw_cont, env_cont, disc, logp, val"| BUF["RolloutBuffer"]
    POOL -->|"opp cont, opp disc"| VEC
    NET -->|"env_cont, disc"| VEC
    VEC -->|"rewards, dones"| BUF
    BUF -->|"backward GAE"| PPO["PPOUpdater (Clip + Value + Entropy)"]
    PPO -->|"updated parameters"| NET
    NET -->|"m0..m4 + latest checkpoints"| TOURN["Tournament & GIF Recorder"]
```
