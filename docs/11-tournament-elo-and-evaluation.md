# 11 — Tournament Format, Elo Ratings & Evaluation

Implemented in `src/reinforced_bending/tournament/elo.py`, `runner.py`, and `plotting.py`.

## 1. Elo Rating Mathematics (`elo.py`)

Each bender enters the Round-Robin phase with initial rating $R_0 = 1000$. Before a bout between $A$ and $B$, the expected score of $A$ is:

$$E_A = \frac{1}{1 + 10^{(R_B - R_A)/400}}, \qquad E_B = 1 - E_A$$

After observing outcome $S_A \in \{1.0\text{ (win)},\; 0.5\text{ (draw)},\; 0.0\text{ (loss)}\}$, ratings update with $K = 24$:

$$R_A' = R_A + K (S_A - E_A), \qquad R_B' = R_B + K (S_B - E_B)$$

Beating a higher-rated opponent yields more Elo than beating a lower-rated one, and rating changes are strictly zero-sum.

## 2. Four-Stage Tournament Pipeline (`runner.py`)

```mermaid
flowchart LR
    RR["1. Round-Robin<br/>All 6 pairs x N games<br/>(Side-balanced)"] --> KO["2. Knockout Bracket<br/>SF1 (#1 vs #4), SF2 (#2 vs #3)<br/>3rd Place & Grand Final"]
    KO --> ANGO["3. New Challenger<br/>Ango vs Champion (Best-of-N)<br/>+ 4-Element Gauntlet"]
    ANGO --> OUT["4. Reports & Plots<br/>JSON, Markdown, Heatmaps, GIFs"]
```

1. **Side-Balanced Round-Robin**: Every pair plays `matches_per_pair` matches, alternating starting Fighter 0 vs Fighter 1 sides to eliminate any tiny spawn or tie-break bias.
2. **Knockout Bracket**: Seeds `#1` through `#4` by Elo then win rate into Semifinals (`#1 vs #4`, `#2 vs #3`), 3rd Place Match, and **Grand Final** (`best_of` series).
3. **A New Challenger (Ango)**: If `avatar_latest.pt` or `avatar_m4_master.pt` exists, Ango challenges the Grand Final Champion in a Best-of-$N$ showdown and runs a 4-element gauntlet.
4. **Outputs**:
   - `outputs/logs/tournament_results.json`
   - `outputs/logs/tournament_report.md`
   - `outputs/plots/tournament_heatmap.png` (4×4 annotated matchup matrix)
   - `outputs/plots/elo_podium.png` (Elo bars + KO vs Ring-Out stacked bars)
   - `outputs/plots/training_curves.png` (4-panel learning progression)
