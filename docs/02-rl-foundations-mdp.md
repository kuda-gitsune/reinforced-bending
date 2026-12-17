# 02 — Reinforcement Learning Foundations & MDP Formulation

## 1. What Makes Elemental Combat a Reinforcement Learning Problem?

In supervised learning, a dataset supplies labeled ground-truth actions for every situation. In bending combat, nobody knows the optimal move sequence in advance—especially against an adapting opponent. Instead, an agent interacts with an environment, observes outcomes, and improves a parameterized **policy** $\pi_\theta(a \mid s)$ solely from scalar **reward** signals.

## 2. The Markov Decision Process (MDP) & Two-Player Stochastic Game

A single-agent MDP is a 5-tuple $(\mathcal{S}, \mathcal{A}, \mathcal{P}, \mathcal{R}, \gamma)$. Because two benders act simultaneously in `BendingArenaEnv`, the arena is strictly a **two-player symmetric Markov (stochastic) game**:

- **State ($s_t \in \mathcal{S}$)**: The full physical `ArenaState` at decision step $t$ (both fighters' positions, velocities, facings, HP, Chi, cooldowns, status timers, plus all projectiles, Earth Walls, Hazard Zones, and current safe radius).
- **Partial / Egocentric Observation ($o_t^{(i)} = \phi(s_t, i) \in \mathbb{R}^{88}$)**: Each fighter $i \in \{0, 1\}$ receives its own 88-dimensional view of $s_t$.
- **Joint Action ($a_t^{(0)}, a_t^{(1)} \in \mathcal{A}$)**: Simultaneously chosen movement, aim, and discrete ability slot (see [05 — Observation & Action Spaces](05-observation-and-action-spaces.md)).
- **Transition Kernel ($\mathcal{P}(s_{t+1} \mid s_t, a_t^{(0)}, a_t^{(1)})$)**: Implemented deterministically by `step_physics(...)` over $\Delta t_{\text{dec}} = 0.05\text{ s}$ (`decision_dt`, subdivided into 2 substeps of $0.025\text{ s}$).
- **Reward Function ($r_t^{(i)} = R(s_t, a_t^{(0)}, a_t^{(1)}, s_{t+1}, i)$)**: Returned by `compute_step_rewards(...)`.
- **Discount Factor ($\gamma \in [0, 1)$)**: Set to $\gamma = 0.99$ in `PPOConfig`, balancing immediate damage/safety against winning the match up to 600 steps (30 seconds) later.

```mermaid
sequenceDiagram
    participant Env as BendingArenaEnv
    participant P0 as Fighter 0 Policy
    participant P1 as Fighter 1 Policy
    Env->>P0: obs0 (88-d), mask0 (5-d)
    Env->>P1: obs1 (88-d), mask1 (5-d)
    P0->>Env: action0 = (move, aim, slot)
    P1->>Env: action1 = (move, aim, slot)
    Note over Env: step_physics (2 x 0.025s substeps)
    Env->>P0: next_obs0, r0, done
    Env->>P1: next_obs1, r1, done
```

## 3. Trajectories, Discounted Returns, and Value Functions

A match produces a trajectory $\tau = (s_0, a_0, r_0, s_1, a_1, r_1, \dots, s_T)$. The **discounted return** from step $t$ is:

$$G_t = \sum_{k=0}^{T - t - 1} \gamma^k r_{t+k}$$

Two fundamental expectation functions guide policy improvement:

1. **State-Value Function ($V^\pi(s)$)**: Expected return starting from state $s$ when following policy $\pi$:
   $$V^\pi(s) = \mathbb{E}_\pi\left[G_t \mid S_t = s\right]$$
2. **Action-Value Function ($Q^\pi(s, a)$)** and **Advantage ($A^\pi(s, a)$)**:
   $$A^\pi(s, a) = Q^\pi(s, a) - V^\pi(s)$$
   The advantage measures *how much better or worse* action $a$ turned out compared to what the policy expected on average in state $s$.

## 4. Why Self-Play Induces Non-Stationarity

From Fighter 0's perspective, Fighter 1 is part of the environment transition kernel $\mathcal{P}$. When Fighter 1 also learns and changes its strategy, the MDP becomes **non-stationary**. If Fighter 0 only fights the latest version of itself, both agents can drift in circles or forget how to beat simpler strategies. That is why **Reinforced Bending** freezes historical checkpoints in `OpponentPool` and trains across a diverse league (detailed in [09 — Self-Play & League Training](09-self-play-and-league-training.md)).
