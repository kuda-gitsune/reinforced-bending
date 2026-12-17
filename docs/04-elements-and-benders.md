# 04 — Elements, Benders & Asymmetric Kits

Defined in `src/reinforced_bending/env/elements.py`, each bender has distinct base kinematics (`max_hp`, `max_speed`, `accel`, `mass`) and a three-slot tactical kit sharing a regenerating **Chi** pool (`chi_max = 100`, `chi_regen_per_sec = 14`).

## 1. Base Fighter Attributes

| Fighter | Element | Max HP | Max Speed (m/s) | Accel ($\text{m/s}^2$) | Mass | Combat Identity |
|---|---|---:|---:|---:|---:|---|
| **Kitara** | Water | 100 | 5.6 | 26.0 | 1.00 | Mid-range control, projectile negation, Chill slows |
| **Tofu** | Earth | 120 | 4.8 | 23.0 | 1.35 | High mass (resists knockback), heavy boulders, barriers & combo shatter |
| **Zoku** | Fire | 95 | 6.0 | 28.5 | 0.95 | High burst DPS, Burn DoT, aggressive dashes & fire trails |
| **Tenzo** | Air | 90 | 6.8 | 32.0 | 0.82 | Fastest mobility, projectile deflection, highest Ring-Out threat |
| **Ango** | Avatar | 105 | 5.8 | 27.5 | 1.00 | Switches across all 4 elements ($0.92\times$ CDs) + Avatar State |

Notice the physics trade-off: **Tofu** has $1.35\times$ mass, meaning an identical knockback impulse imparts $1/1.35 \approx 74\%$ velocity compared to **Kitara**, whereas **Tenzo** ($m = 0.82$) is launched $1/0.82 \approx 1.22\times$ farther if caught—compensating for Tenzo's superior speed and knockback-immune `Cyclone Dash`.

## 2. Elemental Ability Kits

### Kitara (Water)
1. **Water Whip** (CD $0.55\text{ s}$, Chi 14): Fast bolt ($14\text{ m/s}$, dmg 12, KB $6.5$, HP 10).
2. **Water Vortex** (CD $2.40\text{ s}$, Chi 24): $0.85\text{ s}$ swirling shield ($r = 1.35\text{ m}$); destroys light projectiles ($\text{HP} \le 15$), halves heavy projectile/hit damage & knockback, and pushes adjacent enemies away ($r \le 1.9\text{ m}$, dmg 4, KB $8.5$).
3. **Ice Shards** (CD $1.80\text{ s}$, Chi 26): Three-shard fan ($\pm 14^\circ$, $16\text{ m/s}$, dmg 7 each) applying $2.0\text{ s}$ **Chill** ($-35\%$ movement speed).

### Tofu (Earth)
1. **Boulder** (CD $0.90\text{ s}$, Chi 20): Heavy projectile ($10.5\text{ m/s}$, $r = 0.50\text{ m}$, dmg 18, KB $9.5$, HP 25). Crushes weaker projectiles on contact and keeps rolling.
2. **Earth Wall** (CD $2.20\text{ s}$, Chi 22): Raises a solid barrier $1.65\text{ m}$ ahead (HP 40, $6.0\text{ s}$ lifetime, max 2 active walls). Blocks fighters and absorbs incoming projectiles.
3. **Seismic Slam** (CD $2.80\text{ s}$, Chi 30): Shockwave ($r = 3.2\text{ m}$, dmg 16, KB $11.5$, $0.35\text{ s}$ **Stun**) that also **shatters nearby Earth Walls** into 3 flying rock shards ($14.5\text{ m/s}$, dmg 9 each).

### Zoku (Fire)
1. **Fireball** (CD $0.60\text{ s}$, Chi 16): Fast projectile ($15.5\text{ m/s}$, dmg 15, splash $r = 1.1\text{ m}$, KB $6.0$) applying $2.0\text{ s}$ **Burn** ($6\text{ DPS}$).
2. **Flame Dash** (CD $1.90\text{ s}$, Chi 22): $13.5\text{ m/s}$ burst dash ($0.25\text{ s}$) leaving 3 **Fire Trail** zones ($2.5\text{ s}$, $14\text{ DPS}$).
3. **Fire Nova** (CD $2.50\text{ s}$, Chi 28): $55^\circ$ frontal cone ($3.8\text{ m}$ range, dmg 22, KB $8.0$, $2.0\text{ s}$ Burn).

### Tenzo (Air)
1. **Air Gust** (CD $0.45\text{ s}$, Chi 12): Ultra-fast wide crescent ($19\text{ m/s}$, $r = 0.55\text{ m}$, dmg 6, huge KB $10.5$) that **deflects** non-boulder enemy projectiles back at the caster.
2. **Cyclone Dash** (CD $1.35\text{ s}$, Chi 16): $14.5\text{ m/s}$ dash ($0.22\text{ s}$) granting near-complete knockback immunity ($0.15\times$).
3. **Tornado** (CD $3.00\text{ s}$, Chi 28): Slow traveling vortex ($6.5\text{ m/s}$, $r = 1.5\text{ m}$, $2.6\text{ s}$) that pulls & swirls enemies violently and deflects enemy projectiles.

### Ango (Avatar)
- Starts channeling **Air** and uses **Slot 4 (`Element Switch`, CD $0.25\text{ s}$, Chi 4)** to cycle `Water -> Earth -> Fire -> Air`.
- Enjoys a $0.92\times$ cooldown multiplier on all elemental abilities.
- **Avatar State**: Triggers automatically once per match when HP falls to $\le 35\%$ (`avatar_state_hp_frac`), lasting $5.0\text{ s}$ with $+25\%$ Chi regeneration, $+15\%$ knockback, and $+10\%$ speed.
