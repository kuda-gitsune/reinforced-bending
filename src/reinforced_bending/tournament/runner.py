"""Round-robin, knockout bracket, and Ango Challenger tournament runner."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
from rich.console import Console
from rich.panel import Panel
from rich.table import Table

from reinforced_bending.config import ArenaConfig, TournamentConfig
from reinforced_bending.env.arena import BendingArenaEnv
from reinforced_bending.env.elements import BASE_ELEMENTS, BENDER_PROFILES, ELEMENT_NAMES, Element
from reinforced_bending.render.recorder import (
    PolicyLike,
    _policy_step,
    record_match_gif,
    record_milestone_comparison_gif,
)
from reinforced_bending.rl.baselines import make_bot
from reinforced_bending.rl.network import load_checkpoint
from reinforced_bending.tournament.elo import EloRecord, update_elo
from reinforced_bending.tournament.plotting import (
    plot_elo_podium,
    plot_tournament_heatmap,
    plot_training_curves,
)

console = Console()


@dataclass
class MatchResult:
    """Outcome summary for a single arena bout."""

    elem0: Element
    elem1: Element
    winner: int  # 0, 1, or -1 for draw
    win_reason: str
    duration_s: float
    hp0: float
    hp1: float


def play_match(
    policy0: PolicyLike,
    elem0: Element,
    policy1: PolicyLike,
    elem1: Element,
    arena_cfg: ArenaConfig,
    seed: int,
    *,
    deterministic: bool = False,
) -> MatchResult:
    """Run one complete match between two policies and return MatchResult."""
    env = BendingArenaEnv(arena_cfg, seed=seed)
    (obs0, obs1), info = env.reset(seed=seed, elem0=elem0, elem1=elem1)
    mask0, mask1 = info["mask0"], info["mask1"]
    done = False
    while not done:
        a0 = _policy_step(policy0, obs0, mask0, deterministic=deterministic)
        a1 = _policy_step(policy1, obs1, mask1, deterministic=deterministic)
        (obs0, obs1), _, term, trunc, step_info = env.step(a0, a1)
        mask0, mask1 = step_info["mask0"], step_info["mask1"]
        done = term or trunc

    assert env.state is not None
    return MatchResult(
        elem0=elem0,
        elem1=elem1,
        winner=int(step_info["winner"]),
        win_reason=str(step_info["win_reason"]),
        duration_s=float(env.state.time),
        hp0=float(env.state.fighters[0].hp),
        hp1=float(env.state.fighters[1].hp),
    )


def _load_bender_policy(ckpt_dir: Path, elem: Element, seed: int) -> tuple[PolicyLike, str]:
    en = ELEMENT_NAMES[elem]
    for suffix in ("latest", "m4_master"):
        cand = ckpt_dir / f"{en}_{suffix}.pt"
        if cand.exists():
            model, meta = load_checkpoint(cand, device="cpu")
            return model, f"{cand.name} (step {meta['step']:,})"
    console.print(
        f"[yellow]Warning:[/] No checkpoint for '{en}' in {ckpt_dir}; using TacticalBot fallback."
    )
    return make_bot("tactical", seed=seed), "TacticalBot (fallback)"


def _play_series(
    elem_a: Element,
    pol_a: PolicyLike,
    elem_b: Element,
    pol_b: PolicyLike,
    best_of: int,
    arena_cfg: ArenaConfig,
    seed_base: int,
    deterministic: bool,
) -> dict[str, Any]:
    needed = best_of // 2 + 1
    wins_a = 0
    wins_b = 0
    draws = 0
    games: list[dict[str, Any]] = []
    g = 0
    max_games = best_of * 2
    while wins_a < needed and wins_b < needed and g < max_games:
        swap = g % 2 == 1
        if not swap:
            res = play_match(
                pol_a, elem_a, pol_b, elem_b, arena_cfg, seed_base + g, deterministic=deterministic
            )
            winner_side = "A" if res.winner == 0 else ("B" if res.winner == 1 else "draw")
        else:
            res = play_match(
                pol_b, elem_b, pol_a, elem_a, arena_cfg, seed_base + g, deterministic=deterministic
            )
            winner_side = "B" if res.winner == 0 else ("A" if res.winner == 1 else "draw")

        if winner_side == "A":
            wins_a += 1
        elif winner_side == "B":
            wins_b += 1
        else:
            draws += 1
        games.append(
            {
                "game": g + 1,
                "winner": winner_side,
                "reason": res.win_reason,
                "duration_s": round(res.duration_s, 2),
            }
        )
        g += 1

    series_winner = elem_a if wins_a > wins_b else (elem_b if wins_b > wins_a else elem_a)
    return {
        "a": ELEMENT_NAMES[elem_a],
        "b": ELEMENT_NAMES[elem_b],
        "wins_a": wins_a,
        "wins_b": wins_b,
        "draws": draws,
        "winner": ELEMENT_NAMES[series_winner],
        "games": games,
    }


def run_full_tournament(
    checkpoint_dir: str | Path,
    cfg: TournamentConfig,
) -> dict[str, Any]:
    """Execute Round-Robin + Knockout Bracket + Ango Boss Challenge + Reports & Plots."""
    ckpt_dir = Path(checkpoint_dir)
    logs_dir = cfg.output_dir / "logs"
    plots_dir = cfg.output_dir / "plots"
    replays_dir = cfg.output_dir / "replays"
    logs_dir.mkdir(parents=True, exist_ok=True)
    plots_dir.mkdir(parents=True, exist_ok=True)
    replays_dir.mkdir(parents=True, exist_ok=True)

    policies: dict[Element, PolicyLike] = {}
    sources: dict[Element, str] = {}
    records: dict[Element, EloRecord] = {}
    for idx, elem in enumerate(BASE_ELEMENTS):
        pol, src = _load_bender_policy(ckpt_dir, elem, cfg.seed + idx)
        policies[elem] = pol
        sources[elem] = src
        prof = BENDER_PROFILES[elem]
        records[elem] = EloRecord(
            name=f"{prof.fighter_name} ({ELEMENT_NAMES[elem].title()})", element=ELEMENT_NAMES[elem]
        )

    # 1. Round-Robin Phase
    n_base = len(BASE_ELEMENTS)
    win_matrix = np.zeros((n_base, n_base), dtype=np.float64)
    game_counts = np.zeros((n_base, n_base), dtype=np.int32)
    seed_cursor = cfg.seed

    for i in range(n_base):
        for j in range(i + 1, n_base):
            ei, ej = BASE_ELEMENTS[i], BASE_ELEMENTS[j]
            for m in range(cfg.matches_per_pair):
                seed_cursor += 1
                if m % 2 == 0:
                    res = play_match(
                        policies[ei],
                        ei,
                        policies[ej],
                        ej,
                        cfg.arena,
                        seed_cursor,
                        deterministic=cfg.deterministic,
                    )
                    w = res.winner
                else:
                    res = play_match(
                        policies[ej],
                        ej,
                        policies[ei],
                        ei,
                        cfg.arena,
                        seed_cursor,
                        deterministic=cfg.deterministic,
                    )
                    w = 1 if res.winner == 0 else (0 if res.winner == 1 else -1)

                ri, rj = records[ei], records[ej]
                game_counts[i, j] += 1
                game_counts[j, i] += 1
                if w == 0:
                    ri.wins += 1
                    rj.losses += 1
                    win_matrix[i, j] += 1.0
                    if res.win_reason == "ko":
                        ri.ko_wins += 1
                    elif res.win_reason == "ringout":
                        ri.ringout_wins += 1
                    ri.elo, rj.elo = update_elo(ri.elo, rj.elo, 1.0)
                elif w == 1:
                    rj.wins += 1
                    ri.losses += 1
                    win_matrix[j, i] += 1.0
                    if res.win_reason == "ko":
                        rj.ko_wins += 1
                    elif res.win_reason == "ringout":
                        rj.ringout_wins += 1
                    ri.elo, rj.elo = update_elo(ri.elo, rj.elo, 0.0)
                else:
                    ri.draws += 1
                    rj.draws += 1
                    ri.timeout_draws += 1
                    rj.timeout_draws += 1
                    win_matrix[i, j] += 0.5
                    win_matrix[j, i] += 0.5
                    ri.elo, rj.elo = update_elo(ri.elo, rj.elo, 0.5)

    for i in range(n_base):
        for j in range(n_base):
            if i != j and game_counts[i, j] > 0:
                win_matrix[i, j] /= float(game_counts[i, j])

    # Sort seeds #1..#4 by Elo then win rate
    seeded = sorted(
        BASE_ELEMENTS, key=lambda e: (records[e].elo, records[e].win_rate), reverse=True
    )

    # 2. Knockout Bracket
    sf1 = _play_series(
        seeded[0],
        policies[seeded[0]],
        seeded[3],
        policies[seeded[3]],
        cfg.best_of,
        cfg.arena,
        seed_cursor + 100,
        cfg.deterministic,
    )
    sf2 = _play_series(
        seeded[1],
        policies[seeded[1]],
        seeded[2],
        policies[seeded[2]],
        cfg.best_of,
        cfg.arena,
        seed_cursor + 200,
        cfg.deterministic,
    )

    sf1_win = seeded[0] if sf1["winner"] == ELEMENT_NAMES[seeded[0]] else seeded[3]
    sf1_lose = seeded[3] if sf1_win == seeded[0] else seeded[0]
    sf2_win = seeded[1] if sf2["winner"] == ELEMENT_NAMES[seeded[1]] else seeded[2]
    sf2_lose = seeded[2] if sf2_win == seeded[1] else seeded[1]

    third_place = _play_series(
        sf1_lose,
        policies[sf1_lose],
        sf2_lose,
        policies[sf2_lose],
        cfg.best_of,
        cfg.arena,
        seed_cursor + 300,
        cfg.deterministic,
    )
    grand_final = _play_series(
        sf1_win,
        policies[sf1_win],
        sf2_win,
        policies[sf2_win],
        cfg.best_of,
        cfg.arena,
        seed_cursor + 400,
        cfg.deterministic,
    )

    champion = sf1_win if grand_final["winner"] == ELEMENT_NAMES[sf1_win] else sf2_win
    runner_up = sf2_win if champion == sf1_win else sf1_win
    third_elem = sf1_lose if third_place["winner"] == ELEMENT_NAMES[sf1_lose] else sf2_lose

    # 3. A New Challenger: Ango (Avatar)
    ango_report: dict[str, Any] | None = None
    avatar_cand = None
    for suffix in ("latest", "m4_master"):
        p = ckpt_dir / f"avatar_{suffix}.pt"
        if p.exists():
            avatar_cand = p
            break

    if avatar_cand is not None:
        ango_pol, _ = load_checkpoint(avatar_cand, device="cpu")
        boss_series = _play_series(
            Element.AVATAR,
            ango_pol,
            champion,
            policies[champion],
            cfg.best_of,
            cfg.arena,
            seed_cursor + 600,
            cfg.deterministic,
        )
        gauntlet: dict[str, float] = {}
        for idx, elem in enumerate(BASE_ELEMENTS):
            wins_vs = 0
            n_gauntlet = max(4, cfg.matches_per_pair // 2)
            for g in range(n_gauntlet):
                res = play_match(
                    ango_pol,
                    Element.AVATAR,
                    policies[elem],
                    elem,
                    cfg.arena,
                    seed_cursor + 800 + idx * 50 + g,
                    deterministic=cfg.deterministic,
                )
                if res.winner == 0:
                    wins_vs += 1
            gauntlet[ELEMENT_NAMES[elem]] = wins_vs / float(n_gauntlet)
        ango_report = {
            "champion_challenge": boss_series,
            "gauntlet_win_rates": gauntlet,
            "ango_won_boss_match": boss_series["winner"] == "avatar",
        }

    standings_list = [
        {
            "name": records[e].name,
            "element": records[e].element,
            "source": sources[e],
            "elo": round(records[e].elo, 1),
            "wins": records[e].wins,
            "losses": records[e].losses,
            "draws": records[e].draws,
            "win_rate": round(records[e].win_rate, 3),
            "ko_wins": records[e].ko_wins,
            "ringout_wins": records[e].ringout_wins,
        }
        for e in seeded
    ]

    # 4. Plots
    names_ordered = [records[e].name for e in BASE_ELEMENTS]
    heatmap_path = plot_tournament_heatmap(
        win_matrix, names_ordered, plots_dir / "tournament_heatmap.png"
    )
    podium_plot_path = plot_elo_podium(standings_list, plots_dir / "elo_podium.png")
    curves_plot_path: Path | None = None
    metrics_json = logs_dir / "training_metrics.json"
    if metrics_json.exists():
        curves_plot_path = plot_training_curves(metrics_json, plots_dir / "training_curves.png")

    # 5. Optional GIF Replays
    gif_paths: list[str] = []
    if cfg.record_gifs:
        gf_title = (
            f"GRAND FINAL: {BENDER_PROFILES[sf1_win].fighter_name} "
            f"vs {BENDER_PROFILES[sf2_win].fighter_name}"
        )
        gf_gif = record_match_gif(
            policies[sf1_win],
            sf1_win,
            policies[sf2_win],
            sf2_win,
            replays_dir / "grand_final.gif",
            arena_cfg=cfg.arena,
            seed=cfg.seed + 555,
            banner=gf_title,
        )
        gif_paths.append(str(gf_gif))
        if avatar_cand is not None:
            ango_pol, _ = load_checkpoint(avatar_cand, device="cpu")
            ango_gif = record_match_gif(
                ango_pol,
                Element.AVATAR,
                policies[champion],
                champion,
                replays_dir / "challenger_ango.gif",
                arena_cfg=cfg.arena,
                seed=cfg.seed + 777,
                banner=f"NEW CHALLENGER: Ango vs {BENDER_PROFILES[champion].fighter_name}",
            )
            gif_paths.append(str(ango_gif))
        # Milestone progression comparison GIF for champion
        champ_en = ELEMENT_NAMES[champion]
        u_path = ckpt_dir / f"{champ_en}_m0_untrained.pt"
        t_path = ckpt_dir / f"{champ_en}_latest.pt"
        if u_path.exists() and t_path.exists():
            prog_gif = record_milestone_comparison_gif(
                u_path,
                t_path,
                champion,
                replays_dir / f"{champ_en}_progression.gif",
                seed=cfg.seed + 99,
            )
            gif_paths.append(str(prog_gif))

    results = {
        "standings": standings_list,
        "win_matrix": win_matrix.round(4).tolist(),
        "matrix_labels": names_ordered,
        "knockout": {
            "semifinal_1": sf1,
            "semifinal_2": sf2,
            "third_place": third_place,
            "grand_final": grand_final,
            "podium": {
                "1st": BENDER_PROFILES[champion].fighter_name,
                "2nd": BENDER_PROFILES[runner_up].fighter_name,
                "3rd": BENDER_PROFILES[third_elem].fighter_name,
            },
        },
        "ango_challenger": ango_report,
        "plots": {
            "heatmap": str(heatmap_path),
            "elo_podium": str(podium_plot_path),
            "training_curves": str(curves_plot_path) if curves_plot_path else None,
        },
        "replays": gif_paths,
    }

    (logs_dir / "tournament_results.json").write_text(
        json.dumps(results, indent=2), encoding="utf-8"
    )
    _write_markdown_report(results, logs_dir / "tournament_report.md")
    _print_tournament_summary(results)
    return results


def _write_markdown_report(results: dict[str, Any], out_path: Path) -> None:
    lines: list[str] = [
        "# Elemental Bending Tournament Report",
        "",
        "## 1. Round-Robin Standings & Elo",
        "",
        "| Rank | Bender | Elo | Record (W-L-D) | Win Rate | KO Wins | Ring-Out Wins |",
        "|---:|---|---:|---:|---:|---:|---:|",
    ]
    for rank, s in enumerate(results["standings"], start=1):
        rec = f"{s['wins']}-{s['losses']}-{s['draws']}"
        lines.append(
            f"| {rank} | {s['name']} | {s['elo']:.1f} | {rec} "
            f"| {s['win_rate']:.1%} | {s['ko_wins']} | {s['ringout_wins']} |"
        )

    ko = results["knockout"]

    def _fmt_series(label: str, s: dict[str, Any]) -> str:
        return (
            f"- **{label}**: {s['a']} vs {s['b']} -> "
            f"**{s['winner']}** ({s['wins_a']}-{s['wins_b']})"
        )

    lines.extend(
        [
            "",
            "## 2. Knockout Bracket",
            "",
            _fmt_series("Semifinal 1", ko["semifinal_1"]),
            _fmt_series("Semifinal 2", ko["semifinal_2"]),
            _fmt_series("3rd Place", ko["third_place"]),
            _fmt_series("Grand Final", ko["grand_final"]),
            "",
            "## 3. Podium",
            "",
            f"1. **Champion**: {ko['podium']['1st']}",
            f"2. **Runner-Up**: {ko['podium']['2nd']}",
            f"3. **3rd Place**: {ko['podium']['3rd']}",
        ]
    )

    ango = results.get("ango_challenger")
    if ango:
        bc = ango["champion_challenge"]
        lines.extend(
            [
                "",
                "## 4. A New Challenger: Ango (Avatar)",
                "",
                f"- **Boss Match vs Champion**: {bc['a']} vs {bc['b']} "
                f"-> **{bc['winner']}** ({bc['wins_a']}-{bc['wins_b']})",
                "- **Gauntlet Win Rates vs Elements**:",
            ]
        )
        for el, wr in ango["gauntlet_win_rates"].items():
            lines.append(f"  - vs `{el}`: {wr:.1%}")

    out_path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def _print_tournament_summary(results: dict[str, Any]) -> None:
    table = Table(title="Elemental Bending Tournament — Standings")
    table.add_column("Rank", justify="right")
    table.add_column("Bender")
    table.add_column("Elo", justify="right")
    table.add_column("W-L-D", justify="right")
    table.add_column("Win Rate", justify="right")
    table.add_column("KO / RO", justify="right")

    for rank, s in enumerate(results["standings"], start=1):
        table.add_row(
            str(rank),
            s["name"],
            f"{s['elo']:.1f}",
            f"{s['wins']}-{s['losses']}-{s['draws']}",
            f"{s['win_rate']:.1%}",
            f"{s['ko_wins']} / {s['ringout_wins']}",
        )
    console.print(table)

    podium = results["knockout"]["podium"]
    gf = results["knockout"]["grand_final"]
    podium_text = (
        f"[bold yellow]1st:[/] {podium['1st']}\n"
        f"[bold white]2nd:[/] {podium['2nd']}\n"
        f"[bold cyan]3rd:[/] {podium['3rd']}\n"
        f"Grand Final ({gf['a']} vs {gf['b']}): {gf['wins_a']}-{gf['wins_b']}"
    )
    ango = results.get("ango_challenger")
    if ango:
        bc = ango["champion_challenge"]
        podium_text += (
            f"\n[bold magenta]New Challenger (Ango vs {bc['b']}):[/] "
            f"{bc['winner'].upper()} ({bc['wins_a']}-{bc['wins_b']})"
        )

    console.print(Panel(podium_text, title="Podium & Finale", expand=False))
