# 05 — Observation & Hybrid Action Spaces

## 1. Egocentric 88-Dimensional Observation Space (`observations.py`)

Both Fighter 0 and Fighter 1 share the exact same observation schema (`OBS_DIM = 88`, `float32`, clamped to $[-5.0, 5.0]$) from their own point of view:

| Slice | Dim | Contents | Normalization / Encoding |
|---|---:|---|---|
| `[0:17]` | 17 | **Self State** | Position $(x,y)/R_0$, safe-edge distance $(R(t)-\|\mathbf{p}\|)/R_0$, unit vector to center, velocity $/v_{\max}$, $(\cos\theta, \sin\theta)$, $\text{HP}/\text{HP}_{\max}$, $\text{Chi}/\text{Chi}_{\max}$, 3 cooldowns $/3.0$, burn, chill, vortex/stun flag |
| `[17:22]` | 5 | **Self Element** | Active element one-hot (4) + `is_avatar` flag (1) |
| `[22:37]` | 15 | **Opponent Relative** | $(\Delta x, \Delta y)/R_0$, distance $/R_0$, $(\cos\Delta\alpha, \sin\Delta\alpha)$ aim alignment, opponent safe-edge distance, opponent velocity, opponent facing, opponent HP/Chi, shield/stun/status flags |
| `[37:42]` | 5 | **Opponent Element** | Opponent active element one-hot (4) + `opp_is_avatar` flag (1) |
| `[42:46]` | 4 | **Match Context** | Remaining time fraction, $R(t)/R_0$, `sudden_death` flag, `avatar_state` flag |
| `[46:70]` | 24 | **Nearest 4 Projectiles** | Per projectile (6): relative $(dx, dy)/R_0$, velocity $/20$, `is_enemy` ($\pm 1$), radial closing speed $/20$ |
| `[70:80]` | 10 | **Nearest 2 Earth Walls** | Per wall (5): relative $(dx, dy)/R_0$, wall normal $(n_x, n_y)$, `is_enemy` ($\pm 1$) |
| `[80:88]` | 8 | **Nearest 2 Hazards** | Per hazard (4): relative $(dx, dy)/R_0$, `is_enemy` ($\pm 1$), `is_tornado` flag |

### Why These Representation Choices Matter
- **Zero-Padded Fixed Slots**: Sorting dynamic entities by squared distance to the observing fighter lets a fixed-width MLP process variable numbers of projectiles, walls, and hazards without graph networks or attention layers.
- **Explicit Closing Speed**: Giving the network $-\frac{\Delta \mathbf{p} \cdot \mathbf{v}_p}{\|\Delta \mathbf{p}\|}$ lets it immediately distinguish an incoming projectile from one flying away.
- **Safe-Edge Distance & Center Vector**: Feeding $(R(t) - \|\mathbf{p}\|)/R_0$ and the inward unit vector directly exposes Ring-Out danger even as the arena shrinks during Sudden Death.
- **Universal Schema Across All 5 Benders**: Including active element one-hots allows **Ango** to understand which kit is currently active and allows single-element fighters to adapt to any opponent element.

## 2. Hybrid Continuous + Masked Discrete Action Space

At every decision step, the agent outputs two coordinated heads:

1. **Continuous Control ($\mathbf{a}_{\text{cont}} \in [-1, 1]^4$)**:
   - `(move_x, move_y)`: Directional thrust intent (normalized if $\|\mathbf{m}\| > 1$).
   - `(aim_x, aim_y)`: Desired facing vector. When $\|\mathbf{a}\| \le 0.12$, facing gently aligns with movement.
2. **Discrete Ability Slot ($a_{\text{disc}} \in \{0, 1, 2, 3, 4\}$)**:
   - `0`: Hold / movement only (always valid).
   - `1`: Primary attack (`Water Whip` / `Boulder` / `Fireball` / `Air Gust`).
   - `2`: Defense or mobility (`Water Vortex` / `Earth Wall` / `Flame Dash` / `Cyclone Dash`).
   - `3`: Heavy special (`Ice Shards` / `Seismic Slam` / `Fire Nova` / `Tornado`).
   - `4`: `Element Switch` (valid **only** for Ango when switch cooldown is 0 and Chi $\ge 4$).

### Invalid Action Masking (`get_action_mask`)
Before sampling $a_{\text{disc}}$, logits for unavailable abilities (on cooldown, insufficient Chi, stunned, or slot 4 on non-Avatar benders) are replaced with $-10^8$:

$$\tilde{\ell}_k = \begin{cases} \ell_k & \text{if } \text{mask}_k = \text{True} \\ -10^8 & \text{if } \text{mask}_k = \text{False} \end{cases}$$

This assigns $\approx 0$ probability to illegal moves, guarantees clean gradients only on legal choices, and prevents wasting exploration steps on dead buttons.
