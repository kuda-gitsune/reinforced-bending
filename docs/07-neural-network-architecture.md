# 07 — Neural Network Architecture (`ActorCritic`)

Defined in `src/reinforced_bending/rl/network.py`.

## 1. Separate Actor and Critic Trunks

`ActorCritic` uses **two independent 2-layer MLPs** rather than a single shared backbone:
- **Actor Trunk**: `Linear(88 -> 256) -> LayerNorm -> Tanh -> Linear(256 -> 256) -> LayerNorm -> Tanh`
- **Critic Trunk**: `Linear(88 -> 256) -> LayerNorm -> Tanh -> Linear(256 -> 256) -> LayerNorm -> Tanh`

### Why Separate Trunks + `LayerNorm` + `Tanh`?
- **No Gradient Interference**: The value function $V(s)$ undergoes large swings early in training; separating trunks prevents critic gradient spikes from destabilizing delicate continuous aiming weights.
- **Bounded Activations (`Tanh`) + `LayerNorm`**: Keeps hidden activations smooth and bounded across all 88 heterogeneous observation features (positions, cooldowns, closing speeds).
- **Orthogonal Initialization**:
  - Hidden layers initialized with gain $\sqrt{2}$.
  - Policy heads (`actor_mean`, `actor_disc`) initialized with small gain $0.01$ so the untrained agent starts near-uniform (maximum exploration entropy, walking randomly off the edge at 0h just like in the video!).
  - Value head (`critic_head`) initialized with gain $1.0$.

```mermaid
flowchart TD
    OBS["Observation (B, 88)"] --> AT["Actor Trunk<br/>256 -> LN -> Tanh -> 256 -> LN -> Tanh"]
    OBS --> CT["Critic Trunk<br/>256 -> LN -> Tanh -> 256 -> LN -> Tanh"]
    AT --> MEAN["Linear -> tanh (mean in -1..1, dim 4)"]
    LOGSTD["Learnable logstd (1, 4) clamped [-2.0, 0.5]"] --> NORM["Normal(mean, exp(logstd))"]
    MEAN --> NORM
    AT --> DISC["Linear (logits, dim 5)"]
    MASK["Action Mask (B, 5)"] -->|"masked_fill(-1e8)"| CAT["Categorical(masked_logits)"]
    DISC --> CAT
    CT --> VAL["Linear -> V(s) (B, 1)"]
```

## 3. Critical Detail: Raw vs. Clamped Continuous Actions

The continuous policy outputs a diagonal Gaussian $\mathcal{N}(\mu_\theta(s), \sigma_\theta^2)$:
- `raw_cont` is sampled directly from `Normal(mean, std)` and **stored in `RolloutBuffer`**.
- `env_cont = torch.clamp(raw_cont, -1.0, 1.0)` is sent to `BendingArenaEnv`.

**Why never clamp before computing `log_prob`?** If `env_cont` were stored instead of `raw_cont`, then during `PPOUpdater.update(...)`, `cont_dist.log_prob(env_cont)` would evaluate the density at a clipped boundary point rather than the true sampled point, corrupting the importance ratio $r_t(\theta) = \frac{\pi_\theta(a_t \mid s_t)}{\pi_{\theta_{\text{old}}}(a_t \mid s_t)}$ so it wouldn't even equal $1.0$ before the first gradient step! Storing `raw_cont` guarantees exact importance sampling.

## 4. Joint Log-Probability & Entropy

Assuming conditional independence between the continuous controls and discrete ability slot given state $s$:

$$\log \pi_\theta(a_{\text{cont}}, a_{\text{disc}} \mid s) = \sum_{d=1}^{4} \log \mathcal{N}(a_{\text{cont}, d} \mid \mu_d(s), \sigma_d) + \log \operatorname{Cat}(a_{\text{disc}} \mid \tilde{\ell}(s))$$

$$\mathcal{H}[\pi_\theta(\cdot \mid s)] = \sum_{d=1}^{4} \mathcal{H}\!\left(\mathcal{N}(\mu_d(s), \sigma_d)\right) + \mathcal{H}\!\left(\operatorname{Cat}(\tilde{\ell}(s))\right)$$
