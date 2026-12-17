# 10 — Training Milestones, Curriculum & Avatar Training

## 1. Curriculum Warmup (`baselines.py` + `trainer.py`)

When an agent starts with random weights, fighting a master policy yields almost zero positive feedback. During the first $25\%$ of training (`warmup_fraction = 0.25`), `trainer.py` mixes progressive heuristic opponents from `src/reinforced_bending/rl/baselines.py`:

1. **`RandomBot`**: Moves smoothly in random directions and triggers random valid abilities — easy target for learning basic aiming and arena awareness.
2. **`ChaserBot`**: Moves toward the opponent, avoids the edge, aims directly, and fires attacks on cooldown — teaches spacing and dodging.
3. **`TacticalBot`**: Strafes, leads shots with opponent velocity, dodges incoming projectiles perpendicularly, and uses defensive/mobility abilities under threat — provides a crisp, non-stationary-free objective benchmark (`eval_win_rate` in logs).

After `warmup_fraction`, training smoothly shifts into full PFSP + mirror + cross-element league play.

## 2. Five Video-Inspired Milestones

Matching the progression chapters of the original video (*0h -> 30m -> 2h -> 6h -> 12h*), `train_single`, `train_league`, and `train_avatar` save checkpoints at fixed progress fractions:

| Tag | Training Progress | Video Analog | Typical Observed Behavior |
|---|---:|---|---|
| `m0_untrained.pt` | 0% | 0 hours | Random flailing; frequent self ring-outs within seconds |
| `m1_novice.pt` | 20% | 30 minutes | Stays on platform; aims roughly toward opponent |
| `m2_apprentice.pt` | 45% | 2 hours | Uses mobility/defenses; consistent projectile hits |
| `m3_warrior.pt` | 75% | 6 hours | Elemental combos (Wall+Slam, Dash+Nova); intentional ring-outs |
| `m4_master.pt` | 100% | 12 hours | Adapts to opponent element; baits Sudden Death edges |

You can animate `m0_untrained.pt` vs `latest.pt` back-to-back using `record_milestone_comparison_gif(...)`!

## 3. Training Ango, the Avatar (`train_avatar`)

Just like the *"A New Challenger"* chapter in the video, **Ango** is trained *after* the four elemental champions via `train_avatar(cfg)`:
- Loads `water_latest.pt`, `earth_latest.pt`, `fire_latest.pt`, and `air_latest.pt` into `peer_models` and `OpponentPool`.
- Practices against all four trained champions plus Ango's own mirror/PFSP snapshots.
- Discovers when to stay in **Air** for speed/deflection, switch to **Earth** for defense/knockback, switch to **Fire** for Burn/burst, or switch to **Water** for Vortex/Chill!

## 4. Continuous Training (`--resume`) & Interrupt Safety

By default, starting a new `bending train` run initializes fresh networks and overwrites checkpoints in `--output-dir`. To keep separate experiments, pass a distinct `--output-dir`; to **continue training** existing agents from where they left off, pass `--resume`:

- **Model & Optimizer Continuity**: `*_latest.pt` stores both `state_dict` and Adam's `optimizer_state_dict`, plus cumulative `step`. When `--resume` is active, `trainer.py` restores both and continues incrementing `steps`.
- **Self-Play Pool Reload**: Existing `<element>_snap_*.pt` files are lazily re-registered in `OpponentPool` so resumed agents still practice against their past selves.
- **Warmup Skip & Milestone Preservation**: Resumed runs skip the `RandomBot` warmup phase (jumping straight to self-play/PFSP) and leave `m0_untrained.pt` intact for before/after comparisons.
- **Ctrl+C Safe Saving**: Interrupting training with `KeyboardInterrupt` catches the signal cleanly, writes `*_latest.pt` (including optimizer state), and flushes `training_metrics.json` / `training_metrics.csv`.
