"""Prioritized Fictitious Self-Play (PFSP) opponent pool."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch

from reinforced_bending.env.elements import Element
from reinforced_bending.rl.baselines import BaseHeuristicBot, make_bot
from reinforced_bending.rl.network import ActorCritic, load_checkpoint


@dataclass
class OpponentEntry:
    """An opponent snapshot or heuristic bot tracked in the self-play pool."""

    opponent_id: str
    element: Element
    step: int
    kind: str  # "model" | "bot"
    elo: float = 1000.0
    checkpoint_path: Path | None = None
    model: ActorCritic | None = None
    bot: BaseHeuristicBot | None = None
    wins_by_learner: int = 0
    games_played: int = 0

    @property
    def learner_win_rate(self) -> float:
        """Empirical win rate of the active learner against this opponent."""
        if self.games_played == 0:
            return 0.5
        return self.wins_by_learner / float(self.games_played)


class OpponentPool:
    """Manages historical snapshots, cross-element league policies, and PFSP sampling."""

    def __init__(self, device: torch.device, pfsp_power: float = 1.5, seed: int = 42) -> None:
        self.device = device
        self.pfsp_power = pfsp_power
        self.rng = np.random.default_rng(seed)
        self.entries: dict[str, OpponentEntry] = {}

    def add_bot(self, bot_name: str, element: Element) -> OpponentEntry:
        """Register a heuristic baseline bot for a given element."""
        oid = f"bot:{bot_name}:{element.name.lower()}"
        if oid not in self.entries:
            self.entries[oid] = OpponentEntry(
                opponent_id=oid,
                element=element,
                step=0,
                kind="bot",
                bot=make_bot(bot_name, seed=int(self.rng.integers(0, 100_000))),
            )
        return self.entries[oid]

    def add_snapshot(
        self,
        opponent_id: str,
        element: Element,
        step: int,
        checkpoint_path: Path,
        elo: float = 1000.0,
        cache_model: bool = True,
    ) -> OpponentEntry:
        """Register or update a frozen neural checkpoint in the opponent pool."""
        model: ActorCritic | None = None
        if cache_model:
            model, _ = load_checkpoint(checkpoint_path, device=self.device)
        entry = OpponentEntry(
            opponent_id=opponent_id,
            element=element,
            step=step,
            kind="model",
            elo=elo,
            checkpoint_path=checkpoint_path,
            model=model,
        )
        self.entries[opponent_id] = entry
        return entry

    def record_outcome(self, opponent_id: str, learner_won: bool) -> None:
        """Update empirical learner win-rate statistics for PFSP weighting."""
        entry = self.entries.get(opponent_id)
        if entry is None:
            return
        entry.games_played += 1
        if learner_won:
            entry.wins_by_learner += 1

    def get_model(self, entry: OpponentEntry) -> ActorCritic:
        """Return cached or freshly loaded ActorCritic for a model opponent."""
        if entry.model is None:
            assert entry.checkpoint_path is not None
            entry.model, _ = load_checkpoint(entry.checkpoint_path, device=self.device)
        return entry.model

    def sample(
        self,
        k: int,
        *,
        allowed_elements: tuple[Element, ...] | None = None,
        prefer_models: bool = True,
    ) -> list[OpponentEntry]:
        """Sample k opponents using Prioritized Fictitious Self-Play (PFSP) weights."""
        candidates = list(self.entries.values())
        if allowed_elements is not None:
            elem_set = set(allowed_elements)
            filtered = [e for e in candidates if e.element in elem_set]
            if filtered:
                candidates = filtered

        if prefer_models:
            model_cands = [e for e in candidates if e.kind == "model"]
            if model_cands:
                candidates = model_cands

        if not candidates:
            raise RuntimeError("OpponentPool is empty; add at least one bot or snapshot.")

        weights = np.array(
            [max(0.05, (1.0 - e.learner_win_rate) ** self.pfsp_power) for e in candidates],
            dtype=np.float64,
        )
        probs = weights / weights.sum()
        chosen_idx = self.rng.choice(len(candidates), size=k, replace=True, p=probs)
        return [candidates[int(idx)] for idx in chosen_idx]
