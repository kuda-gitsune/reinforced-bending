"""Typer + Rich command-line interface for Reinforced Bending."""

from __future__ import annotations

from pathlib import Path
from typing import Annotated

import typer
from rich.console import Console

from reinforced_bending.config import TournamentConfig, make_train_config
from reinforced_bending.render.human_play import play_human_vs_ai, watch_match
from reinforced_bending.render.recorder import load_policy_or_bot, record_match_gif
from reinforced_bending.rl.trainer import train_avatar, train_league, train_single
from reinforced_bending.tournament.runner import run_full_tournament

app = typer.Typer(
    name="bending",
    help="Reinforced Bending: Deep RL Elemental Combat Simulation (PPO Self-Play + Tournament).",
    add_completion=False,
)
console = Console()


@app.command()
def train(
    mode: Annotated[str, typer.Option(help="Training mode: league | single | avatar")] = "league",
    element: Annotated[
        str, typer.Option(help="Element for single mode: water|earth|fire|air|avatar")
    ] = "water",
    preset: Annotated[str, typer.Option(help="Preset: quick | standard | full")] = "standard",
    steps: Annotated[int | None, typer.Option(help="Override target steps per bender")] = None,
    num_envs: Annotated[int | None, typer.Option(help="Override parallel arena count")] = None,
    seed: Annotated[int, typer.Option(help="Random seed")] = 42,
    device: Annotated[str, typer.Option(help="PyTorch device: auto | cpu | cuda")] = "auto",
    output_dir: Annotated[Path, typer.Option(help="Directory for checkpoints and logs")] = Path(
        "outputs"
    ),
    resume: Annotated[
        bool,
        typer.Option("--resume", help="Continue training from existing *_latest.pt checkpoints"),
    ] = False,
) -> None:
    """Train elemental bending AI agents via PPO self-play."""
    cfg = make_train_config(
        preset=preset,
        mode=mode,
        element=element,
        steps=steps,
        num_envs=num_envs,
        seed=seed,
        device=device,
        output_dir=output_dir,
        resume=resume,
    )
    m = mode.strip().lower()
    if m == "league":
        train_league(cfg)
    elif m == "single":
        train_single(cfg)
    elif m == "avatar":
        train_avatar(cfg)
    else:
        raise typer.BadParameter(f"Unknown mode '{mode}'. Choose from: league, single, avatar.")


@app.command()
def tournament(
    checkpoint_dir: Annotated[Path, typer.Option(help="Checkpoint directory")] = Path(
        "outputs/checkpoints"
    ),
    matches: Annotated[int, typer.Option(help="Round-robin games per pair")] = 10,
    best_of: Annotated[int, typer.Option(help="Knockout & challenger series Best-Of")] = 5,
    record_gifs: Annotated[
        bool, typer.Option(help="Record animated GIF replays of key matches")
    ] = False,
    seed: Annotated[int, typer.Option(help="Tournament seed")] = 101,
    output_dir: Annotated[
        Path, typer.Option(help="Directory for reports, plots, and replays")
    ] = Path("outputs"),
) -> None:
    """Run the 4-element Round-Robin + Knockout + Ango Challenger tournament."""
    t_cfg = TournamentConfig(
        matches_per_pair=matches,
        best_of=best_of,
        seed=seed,
        record_gifs=record_gifs,
        output_dir=output_dir,
    )
    run_full_tournament(checkpoint_dir, t_cfg)


@app.command()
def watch(
    p1: Annotated[
        str, typer.Option(help="Player 1 checkpoint .pt or bot (random|chaser|tactical)")
    ] = "tactical",
    p2: Annotated[
        str, typer.Option(help="Player 2 checkpoint .pt or bot (random|chaser|tactical)")
    ] = "tactical",
    p1_element: Annotated[str, typer.Option(help="Player 1 element")] = "water",
    p2_element: Annotated[str, typer.Option(help="Player 2 element")] = "fire",
    fps: Annotated[int, typer.Option(help="Playback FPS (20 = real-time)")] = 20,
    seed: Annotated[int, typer.Option(help="Match seed")] = 42,
    deterministic: Annotated[bool, typer.Option(help="Use mean/argmax policy actions")] = False,
) -> None:
    """Watch two AI benders fight live in a Pygame window."""
    pol1 = load_policy_or_bot(p1)
    pol2 = load_policy_or_bot(p2)
    watch_match(pol1, p1_element, pol2, p2_element, fps=fps, seed=seed, deterministic=deterministic)


@app.command()
def play(
    element: Annotated[
        str, typer.Option(help="Your element: water|earth|fire|air|avatar")
    ] = "fire",
    opponent: Annotated[str, typer.Option(help="AI opponent .pt path or bot name")] = "tactical",
    opponent_element: Annotated[str, typer.Option(help="Opponent element")] = "water",
    seed: Annotated[int, typer.Option(help="Match seed")] = 42,
) -> None:
    """Play live against a trained AI bender (WASD + Mouse + Space + Q)."""
    opp = load_policy_or_bot(opponent)
    play_human_vs_ai(element, opp, opponent_element, seed=seed)


@app.command()
def record(
    p1: Annotated[str, typer.Option(help="Player 1 checkpoint .pt or bot")] = "tactical",
    p2: Annotated[str, typer.Option(help="Player 2 checkpoint .pt or bot")] = "tactical",
    p1_element: Annotated[str, typer.Option(help="Player 1 element")] = "water",
    p2_element: Annotated[str, typer.Option(help="Player 2 element")] = "fire",
    out: Annotated[Path, typer.Option(help="Output GIF path")] = Path("outputs/replays/match.gif"),
    seed: Annotated[int, typer.Option(help="Match seed")] = 42,
) -> None:
    """Record a headless match as an animated GIF replay."""
    pol1 = load_policy_or_bot(p1)
    pol2 = load_policy_or_bot(p2)
    saved = record_match_gif(pol1, p1_element, pol2, p2_element, out, seed=seed)
    console.print(f"[green]Saved animated GIF replay:[/] {saved}")


@app.command()
def demo(
    output_dir: Annotated[Path, typer.Option(help="Output directory for demo run")] = Path(
        "outputs"
    ),
    seed: Annotated[int, typer.Option(help="Random seed")] = 42,
    steps: Annotated[int, typer.Option(help="Steps per bender for quick demo")] = 16_384,
) -> None:
    """Run an end-to-end quick pipeline: league + Avatar + tournament + plots + GIFs."""
    console.print("[bold cyan]=== Reinforced Bending: End-to-End Demo ===[/]")
    league_cfg = make_train_config(
        preset="quick",
        mode="league",
        steps=steps,
        seed=seed,
        output_dir=output_dir,
    )
    train_league(league_cfg)

    avatar_cfg = make_train_config(
        preset="quick",
        mode="avatar",
        steps=steps,
        seed=seed + 100,
        output_dir=output_dir,
    )
    train_avatar(avatar_cfg, league_dir=output_dir / "checkpoints")

    t_cfg = TournamentConfig(
        matches_per_pair=6,
        best_of=3,
        seed=seed + 200,
        record_gifs=True,
        output_dir=output_dir,
    )
    run_full_tournament(output_dir / "checkpoints", t_cfg)
    console.print(
        f"[bold green]Demo complete![/] Check [underline]{output_dir}[/] "
        "for checkpoints, plots, reports, and GIFs."
    )


if __name__ == "__main__":
    app()
