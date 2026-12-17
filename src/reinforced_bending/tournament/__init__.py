"""Tournament evaluation, Elo ratings, and Matplotlib plotting."""

from reinforced_bending.tournament.elo import EloRecord, expected_score, update_elo
from reinforced_bending.tournament.plotting import (
    plot_elo_podium,
    plot_tournament_heatmap,
    plot_training_curves,
)
from reinforced_bending.tournament.runner import MatchResult, play_match, run_full_tournament

__all__ = [
    "EloRecord",
    "MatchResult",
    "expected_score",
    "play_match",
    "plot_elo_podium",
    "plot_tournament_heatmap",
    "plot_training_curves",
    "run_full_tournament",
    "update_elo",
]
