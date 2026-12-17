"""Headless Matplotlib visualization for training curves, win-rate heatmaps, and Elo podiums."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np

ELEMENT_HEX: dict[str, str] = {
    "water": "#29B6F6",
    "earth": "#66BB6A",
    "fire": "#FF5722",
    "air": "#B2EBF2",
    "avatar": "#FFD54F",
}

ELEMENT_DISPLAY: dict[str, str] = {
    "water": "Kitara (Water)",
    "earth": "Tofu (Earth)",
    "fire": "Zoku (Fire)",
    "air": "Tenzo (Air)",
    "avatar": "Ango (Avatar)",
}


def plot_training_curves(metrics_path: str | Path, out_path: str | Path) -> Path:
    """Plot dark-themed 4-panel training curves from training_metrics.json."""
    src = Path(metrics_path)
    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    records: list[dict[str, Any]] = json.loads(src.read_text(encoding="utf-8"))

    by_elem: dict[str, list[dict[str, Any]]] = {}
    for rec in records:
        by_elem.setdefault(rec["element"], []).append(rec)

    plt.style.use("dark_background")
    fig, axes = plt.subplots(2, 2, figsize=(13, 8.5), facecolor="#0F141B")
    fig.suptitle(
        "Reinforced Bending — PPO Self-Play Training Progression",
        fontsize=15,
        fontweight="bold",
        color="#F1F5F9",
    )

    panels = [
        (axes[0, 0], "train_avg_return", "Mean Episode Return", "Return"),
        (axes[0, 1], "eval_win_rate", "Eval Win Rate vs TacticalBot", "Win Rate"),
        (axes[1, 0], "train_self_ringout_rate", "Self Ring-Out Rate (Edge Mistakes)", "Rate"),
        (axes[1, 1], "entropy", "Policy Entropy", "Entropy"),
    ]

    for ax, key, title, ylabel in panels:
        ax.set_facecolor("#161D26")
        ax.set_title(title, fontsize=11, fontweight="bold", color="#E2E8F0")
        ax.set_xlabel("Training Steps", fontsize=9, color="#94A3B8")
        ax.set_ylabel(ylabel, fontsize=9, color="#94A3B8")
        ax.grid(True, alpha=0.18, linestyle="--")

        for elem, rows in by_elem.items():
            rows_sorted = sorted(rows, key=lambda r: r["steps"])
            xs = [r["steps"] for r in rows_sorted]
            ys = [r.get(key, float("nan")) for r in rows_sorted]
            valid = [
                (x, y) for x, y in zip(xs, ys, strict=False) if y is not None and not np.isnan(y)
            ]
            if not valid:
                continue
            vx, vy = zip(*valid, strict=False)
            color = ELEMENT_HEX.get(elem, "#CBD5E1")
            label = ELEMENT_DISPLAY.get(elem, elem.title())
            ax.plot(
                vx,
                vy,
                color=color,
                linewidth=2.1,
                label=label,
                marker="o" if len(vx) < 12 else None,
                markersize=3.5,
            )

        if key == "eval_win_rate":
            ax.set_ylim(-0.05, 1.05)
        ax.legend(loc="best", fontsize=8, framealpha=0.35)

    fig.tight_layout(rect=(0, 0, 1, 0.95))
    fig.savefig(out, dpi=150)
    plt.close(fig)
    return out


def plot_tournament_heatmap(
    win_matrix: np.ndarray,
    names: list[str],
    out_path: str | Path,
) -> Path:
    """Plot an annotated elemental matchup win-rate matrix heatmap."""
    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)

    plt.style.use("dark_background")
    fig, ax = plt.subplots(figsize=(7.5, 6.5), facecolor="#0F141B")
    ax.set_facecolor("#161D26")

    im = ax.imshow(win_matrix * 100.0, cmap="RdYlGn", vmin=0.0, vmax=100.0)
    cbar = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    cbar.set_label("Row Win Rate (%)", color="#E2E8F0")

    ax.set_xticks(range(len(names)))
    ax.set_yticks(range(len(names)))
    ax.set_xticklabels(names, rotation=20, ha="right", fontsize=10, color="#E2E8F0")
    ax.set_yticklabels(names, fontsize=10, color="#E2E8F0")
    ax.set_title(
        "Round-Robin Elemental Matchup Win Rates (%)",
        fontsize=13,
        fontweight="bold",
        color="#F8FAFC",
        pad=12,
    )

    for i in range(len(names)):
        for j in range(len(names)):
            val = win_matrix[i, j] * 100.0
            txt = "—" if i == j else f"{val:.1f}%"
            txt_color = "#0F172A" if (i != j and 28.0 < val < 72.0) else "#F8FAFC"
            ax.text(
                j,
                i,
                txt,
                ha="center",
                va="center",
                fontsize=10.5,
                fontweight="bold",
                color=txt_color,
            )

    fig.tight_layout()
    fig.savefig(out, dpi=150)
    plt.close(fig)
    return out


def plot_elo_podium(
    standings: list[dict[str, Any]],
    out_path: str | Path,
) -> Path:
    """Plot final Elo ratings & KO vs Ring-Out finish distribution."""
    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)

    ordered = sorted(standings, key=lambda s: s["elo"])
    labels = [s["name"] for s in ordered]
    elos = [s["elo"] for s in ordered]
    colors = [ELEMENT_HEX.get(s["element"], "#94A3B8") for s in ordered]
    kos = [s.get("ko_wins", 0) for s in ordered]
    ros = [s.get("ringout_wins", 0) for s in ordered]

    plt.style.use("dark_background")
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.5, 5.2), facecolor="#0F141B")

    ax1.set_facecolor("#161D26")
    bars = ax1.barh(labels, elos, color=colors, edgecolor="#0F172A", height=0.58)
    ax1.axvline(1000.0, color="#64748B", linestyle="--", linewidth=1.2, label="Initial Elo (1000)")
    ax1.set_title("Final Tournament Elo Ratings", fontsize=12, fontweight="bold", color="#F8FAFC")
    ax1.set_xlabel("Elo Rating", color="#94A3B8")
    ax1.grid(True, axis="x", alpha=0.18)
    for bar, val in zip(bars, elos, strict=False):
        ax1.text(
            val + 4.0,
            bar.get_y() + bar.get_height() / 2.0,
            f"{val:.0f}",
            va="center",
            fontsize=10,
            fontweight="bold",
            color="#F8FAFC",
        )
    ax1.set_xlim(min(900.0, min(elos) - 40.0), max(1120.0, max(elos) + 45.0))
    ax1.legend(loc="lower right", fontsize=8.5)

    ax2.set_facecolor("#161D26")
    y_pos = np.arange(len(labels))
    ax2.barh(y_pos, kos, color="#EF4444", height=0.55, label="KO Wins")
    ax2.barh(y_pos, ros, left=kos, color="#38BDF8", height=0.55, label="Ring-Out Wins")
    ax2.set_yticks(y_pos)
    ax2.set_yticklabels(labels)
    ax2.set_title(
        "Victory Breakdown (KO vs Ring-Out)", fontsize=12, fontweight="bold", color="#F8FAFC"
    )
    ax2.set_xlabel("Total Wins", color="#94A3B8")
    ax2.grid(True, axis="x", alpha=0.18)
    ax2.legend(loc="lower right", fontsize=8.5)

    fig.tight_layout()
    fig.savefig(out, dpi=150)
    plt.close(fig)
    return out
