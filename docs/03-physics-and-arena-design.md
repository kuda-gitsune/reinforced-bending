# 03 — 2D Physics Engine & Arena Design

All physics live in `src/reinforced_bending/env/physics.py` and `entities.py`. Keeping the physics engine pure Python + `math` floats (with zero external physics engine overhead) makes each environment step deterministic, fast, and easy to inspect.

## 1. Substepped Semi-Implicit Integration

Agents decide at $20\text{ Hz}$ ($\Delta t_{\text{dec}} = 0.05\text{ s}$, `max_steps = 600` for a 30-second match). Inside each decision step, `step_physics` executes `physics_substeps = 2` integration substeps of $\Delta t = 0.025\text{ s}$ (`sub_dt`). Substepping prevents fast projectiles (like `Air Gust` at $19.0\text{ m/s}$, moving $0.475\text{ m}$ per substep) from tunneling through fighters ($r = 0.55\text{ m}$) or thin `EarthWall` barriers.

## 2. Movement, Hitstun & Exponential Drag

Rather than linear `v *= (1 - k * dt)` damping (which depends on step size), fighter velocity uses exact exponential decay:

$$\mathbf{v}_{t+\Delta t} = \left(\mathbf{v}_t + \mathbf{a}_{\text{thrust}} \cdot \Delta t\right) \cdot \exp\left(-c_{\text{drag}} \cdot \Delta t\right)$$

- `linear_drag = 6.5` during normal movement (`max_speed` capped smoothly when not dashing or in hitstun).
- When struck by knockback $> 2.5\text{ m/s}$, `hitstun_timer` is set to $0.18\text{ s}$:
  - Drag drops to $0.45 \times c_{\text{drag}}$ (`hitstun_drag_scale`), letting knockback carry the victim across the stone platform!
  - Voluntary movement traction drops to $0.45\times$ during hitstun so heavy hits genuinely threaten Ring-Outs.
- Facing turns smoothly toward the agent's aim vector `(aim_x, aim_y)` at up to `max_turn_rate = 18.0 rad/s`.

## 3. Capsule Collisions for Earth Walls

An `EarthWall` is modeled as a **line segment with thickness** (a 2D capsule) centered at $(w_x, w_y)$ with unit tangent $\mathbf{t}$, half-length $L = 1.0\text{ m}$, and radius $\tau = 0.22\text{ m}$. `_point_to_segment` projects any circle center $\mathbf{p}$ onto the segment $[A, B]$:

$$u = \operatorname{clamp}\!\left(\frac{(\mathbf{p} - A)\cdot (B - A)}{\|B - A\|^2},\; 0,\; 1\right), \quad \mathbf{c} = A + u(B - A)$$

Collision occurs whenever $\|\mathbf{p} - \mathbf{c}\| < r_{\text{entity}} + \tau$:
- **Fighters** are pushed outward along $(\mathbf{p} - \mathbf{c})/\|\mathbf{p} - \mathbf{c}\|$ and their inward normal velocity is removed.
- **Enemy Projectiles** deal their `damage` to the wall's HP (`40.0`) and are destroyed (`wall_block` event).

## 4. Elemental Projectile Clashes

Projectile-vs-projectile interactions create genuine elemental counterplay:

| Interaction | Outcome |
|---|---|
| **Air Gust** vs. non-Boulder projectile | **Deflection!** Reverses projectile velocity ($\times 1.05$) and flips `owner_id` to the Airbender! |
| **Water Whip** (HP 10) vs. **Fireball** (HP 10) | Mutual annihilation (`clash` event). |
| **Boulder** (HP 25) vs. light projectile (HP 8–10) | **Crush-through!** Boulder loses HP equal to the opponent projectile's HP and continues rolling at reduced proportional speed ($\ge 0.45\times$). |
| **Water Vortex** ($r = 1.35\text{ m}$) vs. light projectile ($\text{HP} \le 15$) | Intercepted and destroyed (`shield_block` event). |
| **Tornado** ($r = 1.5\text{ m}$) vs. enemy projectile | Swirls and deflects projectile away (`deflect` event). |

## 5. Sudden Death & Ring-Out Mechanics

```mermaid
stateDiagram-v2
    [*] --> NormalArena: "t <= 18.0s (R = 10.0m)"
    NormalArena --> SuddenDeath: "t > 18.0s"
    SuddenDeath --> Shrinking: "R(t) shrinks linearly down to 2.8m at t = 30.0s"
    NormalArena --> RingOutCheck: "dist(0, fighter) > R(t)"
    Shrinking --> RingOutCheck: "dist(0, fighter) > R(t)"
    RingOutCheck --> Victory: "outside_timer >= 0.15s (ringout_grace)"
```

- **Ring-Out**: Stepping outside `current_radius` starts `outside_timer`. Remaining outside for `ringout_grace = 0.15s` eliminates the fighter (`win_reason = "ringout"`).
- **Knockout (KO)**: Dropping to `hp <= 0.0` eliminates the fighter (`win_reason = "ko"`).
- **Double KO**: If both fighters are eliminated in the same substep, `winner = -1` (`"double_ko"`).
- **Sudden Death**: After `shrink_start_time = 18.0s`, the safe radius shrinks linearly from $10.0\text{ m}$ down to $2.8\text{ m}$ at $30.0\text{ s}$, forcing close-quarters resolution and preventing endless kiting.
