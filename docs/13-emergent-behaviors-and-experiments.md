# 13 — Emergent Behaviors & Tuning Experiments

## 1. Emergent Progression You Should Expect

When running `uv run bending train --mode league --preset standard` (or `full`), agents typically pass through distinct behavioral phases mirroring the original video:

1. **0% (`m0_untrained`) — Chaos & Ring-Outs**: Near-zero `actor_mean` gain produces isotropic random movement; fighters frequently wander off the boundary and lose to `ringout` within 5–8 seconds.
2. **~20% (`m1_novice`) — Platform Survival & Aiming**: `train_self_ringout_rate` drops sharply as agents learn to correlate `dist_safe_edge` and `to_center` with staying alive and facing the opponent.
3. **~45% (`m2_apprentice`) — Kit Discovery**:
   - **Kitara** pops `Water Vortex` when enemy projectiles approach (`closing_speed > 0`).
   - **Tofu** places `Earth Wall` between itself and Zoku, then casts `Seismic Slam` when Zoku dashes in.
   - **Zoku** chains `Flame Dash` into close-range `Fire Nova`.
   - **Tenzo** uses `Air Gust` near the edge to score fast Ring-Outs.
4. **75%–100% (`m3_warrior` -> `m4_master`) — Sudden Death & Counter-Play**: Agents respect the shrinking crimson ring after $t = 18\text{ s}$, bait opponents near the edge, and **Ango** switches to **Air** when pressured near the rim or **Earth** when needing heavy knockback/shields.

## 2. Common Failure Modes & How Our Design Addresses Them

| Failure Mode | Symptom | Built-In Fix |
|---|---|---|
| **Stalling / Kiting** | Fighters circle endlessly for 30s | Negative timeout reward (`timeout_base = -2.0`), step cost (`-0.002`), Sudden Death shrink ($10\text{ m} \to 2.8\text{ m}$) |
| **Policy Cycling** | Element A beats B, forgets how to beat C | `OpponentPool` PFSP sampling + `TacticalBot` anchor |
| **Log-Prob Ratio Drift** | `approx_kl` spikes or NaNs | Storing `raw_cont` (pre-clamp), masked logits `-1e8`, gradient norm clip `0.5`, KL early stop |
| **Ability Spam** | Always pressing Slot 1 | Chi resource pool (`100` max, `14/s` regen) + per-slot cooldowns + invalid action masking |

## 3. Suggested Experiments

Try tweaking `src/reinforced_bending/config.py` or `env/elements.py` and re-running `uv run bending tournament`:
- **Disable Sudden Death**: Set `shrink_start_time = 999.0` and observe whether average match duration increases and Tenzo's Ring-Out rate shifts.
- **Zero-Shaping Ablation**: Set `damage_scale = 0.0` and `outward_kb_scale = 0.0` to measure how much slower sparse-only PPO learns vs. shaped PPO.
- **Element Balance Tuning**: Adjust `BENDER_PROFILES[Element.EARTH].mass` or `Zoku`'s `Fire Nova` damage and re-run the Round-Robin Elo heatmap to watch the meta shift!
