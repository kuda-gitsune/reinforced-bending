# 06 — Reward Shaping & Anti-Stalling

Implemented in `src/reinforced_bending/env/rewards.py` via `compute_step_rewards(...)`.

## 1. Why Pure Sparse Rewards Are Too Slow

If an agent only receives $+5$ at victory and $-5$ at defeat after 400–600 steps, early random exploration produces almost purely negative edge-fallouts and timeouts. **Dense shaping** bridges the credit-assignment gap without distorting the true objective (winning).

## 2. Exact Reward Decomposition

For fighter $i$ with opponent $j = 1 - i$:

### A. Terminal Outcome Rewards
- **KO Win / Loss**: $+5.0$ / $-5.0$.
- **Ring-Out Win / Loss**: $+5.5$ / $-5.5$ (slightly higher magnitude to reinforce positional edge-awareness and Ring-Out finishes).
- **Double KO**: $-1.0$ each.
- **Timeout Draw (Anti-Stalling)**:
  $$r_{\text{timeout}}^{(i)} = -2.0 + 0.5 \cdot \frac{\text{HP}_i - \text{HP}_j}{100}$$
  Notice that **even the fighter ahead on HP gets a net negative reward ($-1.5$ to $-2.0$)** on timeout! As highlighted in the follow-up video (*"100 Hours Without Stalling"*), making timeouts strictly worse than fighting prevents passive kiting strategies.

### B. Dense Combat & Positional Shaping
1. **Zero-Sum Damage Delta**:
   $$r_{\text{dmg}}^{(i)} = 0.03 \cdot (\Delta\text{HP}_j^{\text{lost}} - \Delta\text{HP}_i^{\text{lost}})$$
   Using `StepSnapshot` (`prev.hp0, prev.hp1`) captures *all* damage sources uniformly, including Burn DoT and Fire Trail hazards. Zero-sum damage prevents agents from trading blows passively just to farm damage.
2. **Outward Knockback Bonus**:
   $$r_{\text{kb}}^{(i)} = 0.015 \cdot \max\!\left(0,\; \frac{\mathbf{u}_{\text{hit}} \cdot \mathbf{p}_j}{\|\mathbf{p}_j\|}\right) \cdot \frac{\text{kb}}{m_j}$$
   Rewards knocking opponents *toward the abyss*, teaching Tenzo and Tofu to angle attacks toward the edge.
3. **Defensive Block / Deflect Bonus**: $+0.08$ whenever `Water Vortex`, `Earth Wall`, `Air Gust`, or `Tornado` blocks or reflects an enemy projectile.
4. **Edge Danger Micro-Penalty**: When $\|\mathbf{p}_i\| / R(t) > 0.78$, a small penalty up to $-0.012/\text{step}$ encourages staying safely inside the arena without overpowering offensive chases.
5. **Step Time Cost**: $-0.002/\text{step}$ ($-1.2$ over a full 600-step match), encouraging decisive aggression.

## 3. Scale Alignment

A single clean KO typically yields:
- $+3.0$ from dealing ~100 damage ($100 \times 0.03$)
- $+0.5$ to $+1.0$ from outward knockback & blocks
- $+5.0$ terminal KO bonus
- $\approx +8.0$ to $+9.0$ total return, clearly dominating timeouts ($-2.0$) and passive play.
