# 09 — Self-Play, PFSP & League Training

Implemented in `src/reinforced_bending/rl/self_play.py` and `src/reinforced_bending/rl/trainer.py`.

## 1. The Cycle / Non-Transitivity Problem

Competitive games like Rock-Paper-Scissors—and elemental combat—are **non-transitive**:
- A pure aggressive Zoku beats a passive Kitara;
- A wall-countering Tofu beats an over-aggressive Zoku;
- A hyper-mobile Tenzo out-spaces Tofu.

If each agent only trains against its current self (naive mirror self-play), policies can **cycle endlessly** or catastrophically forget how to beat older styles.

## 2. Prioritized Fictitious Self-Play (`OpponentPool`)

`OpponentPool` stores frozen historical checkpoints from all elements and samples opponents using **PFSP (Prioritized Fictitious Self-Play)** weights:

$$w_k = \max\!\Big(0.05,\; (1 - p_{\text{win}}(\text{learner vs } k))^{\alpha}\Big), \qquad P(k) = \frac{w_k}{\sum_j w_j}$$

with $\alpha = 1.5$ (`pfsp_power`).
- Opponents that the learner already crushes ($p_{\text{win}} \to 1$) receive low sampling probability ($0.05$).
- Tough opponents or counter-elements ($p_{\text{win}} \ll 0.5$) are sampled much more often until the learner patches its weakness!

## 3. Alternating 4-Element League Training (`train_league`)

In `train_league(cfg)`, all four base benders (**Kitara**, **Tofu**, **Zoku**, **Tenzo**) train in alternating rounds (`league_round_updates` PPO updates per element per round):

```mermaid
flowchart LR
    M["Mirror Self-Play (32%)<br/>Current Policy"] --> ENV["VectorizedArenaEnv"]
    P["PFSP Snapshots (36%)<br/>Historical Pool"] --> ENV
    L["Live League Peers (20%)<br/>Other 3 Elements"] --> ENV
    B["TacticalBot Anchor (12%)<br/>Anti-Regression"] --> ENV
    ENV --> PPO["PPO Update for Active Element"]
    PPO -->|"Every N rounds"| P
```

Keeping a small **TacticalBot anchor** alongside mirror play, PFSP history, and live cross-element peers prevents forgetting basic dodging/aiming while driving emergent inter-element counterplay.
