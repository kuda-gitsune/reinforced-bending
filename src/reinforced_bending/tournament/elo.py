"""Standard Elo rating helpers for elemental bending tournaments."""

from __future__ import annotations

from dataclasses import dataclass


def expected_score(rating_a: float, rating_b: float) -> float:
    """Compute expected score for player A against player B."""
    return 1.0 / (1.0 + 10.0 ** ((rating_b - rating_a) / 400.0))


def update_elo(
    rating_a: float,
    rating_b: float,
    score_a: float,
    *,
    k: float = 24.0,
) -> tuple[float, float]:
    """Update Elo ratings for A and B given A's actual score in {0.0, 0.5, 1.0}."""
    exp_a = expected_score(rating_a, rating_b)
    exp_b = 1.0 - exp_a
    score_b = 1.0 - score_a
    new_a = rating_a + k * (score_a - exp_a)
    new_b = rating_b + k * (score_b - exp_b)
    return new_a, new_b


@dataclass
class EloRecord:
    """Tournament standing record for a single bender."""

    name: str
    element: str
    elo: float = 1000.0
    wins: int = 0
    losses: int = 0
    draws: int = 0
    ko_wins: int = 0
    ringout_wins: int = 0
    timeout_draws: int = 0

    @property
    def games(self) -> int:
        return self.wins + self.losses + self.draws

    @property
    def win_rate(self) -> float:
        return (self.wins + 0.5 * self.draws) / float(max(1, self.games))
