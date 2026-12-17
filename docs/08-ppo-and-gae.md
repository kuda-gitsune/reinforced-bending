# 08 — Proximal Policy Optimization (PPO) & GAE

Implemented in `src/reinforced_bending/rl/buffer.py` and `src/reinforced_bending/rl/ppo.py`.

## 1. Generalized Advantage Estimation (`RolloutBuffer`)

Plain Monte Carlo returns $G_t - V(s_t)$ have zero bias but high variance; 1-step TD errors $\delta_t = r_t + \gamma V(s_{t+1}) - V(s_t)$ have low variance but rely heavily on critic accuracy. **GAE($\gamma, \lambda$)** smoothly interpolates between them using an exponentially weighted sum of TD residuals:

$$\delta_t = r_t + \gamma (1 - d_t) V(s_{t+1}) - V(s_t)$$

$$\hat{A}_t^{\text{GAE}(\gamma,\lambda)} = \delta_t + (\gamma \lambda)(1 - d_t)\hat{A}_{t+1}^{\text{GAE}(\gamma,\lambda)}$$

In `RolloutBuffer.compute_returns_and_advantages`, we iterate backward from $t = T - 1$ down to $0$ across all parallel trajectories simultaneously, with $\gamma = 0.99$ and $\lambda = 0.95$. The value target is then $\hat{R}_t = \hat{A}_t + V(s_t)$.

## 2. PPO-Clip Objective (`PPOUpdater`)

Standard policy gradients can collapse if a single noisy batch makes too large a policy step. **PPO-Clip** constrains the probability ratio:

$$r_t(\theta) = \exp\!\left(\log \pi_\theta(a_t \mid s_t) - \log \pi_{\theta_{\text{old}}}(a_t \mid s_t)\right)$$

For normalized minibatch advantages $\tilde{A}_t = \frac{\hat{A}_t - \mu_{\hat{A}}}{\sigma_{\hat{A}} + 10^{-8}}$, the clipped surrogate objective is:

$$L^{\text{CLIP}}(\theta) = \mathbb{E}_t\Big[\min\!\big(r_t(\theta)\tilde{A}_t,\; \operatorname{clip}(r_t(\theta), 1-\epsilon, 1+\epsilon)\tilde{A}_t\big)\Big], \quad \epsilon = 0.2$$

## 3. Clipped Value Loss, Entropy Bonus & KL Guard

The total minimized loss combines three terms:

$$\mathcal{L}(\theta) = -L^{\text{CLIP}}(\theta) + c_v L^{\text{VF}}(\theta) - c_e \mathcal{H}[\pi_\theta]$$

- **Clipped Value Loss** ($c_v = 0.5$): Prevents $V_\theta(s)$ from jumping wildly outside $[V_{\text{old}} - \epsilon, V_{\text{old}} + \epsilon]$ within one epoch.
- **Entropy Bonus** ($c_e = 0.01$): Encourages exploration of both movement angles and abilities early on.
- **Global Gradient Norm Clipping**: `max_grad_norm = 0.5`.
- **Approximate KL Early Stopping**: After each minibatch, `PPOUpdater` checks:
  $$\widehat{\text{KL}} = \mathbb{E}\left[(r_t(\theta) - 1) - \log r_t(\theta)\right]$$
  If $\widehat{\text{KL}} > 1.5 \times \text{target\_kl}$ (`0.045`), the remaining update epochs for that rollout stop early to protect policy stability.
