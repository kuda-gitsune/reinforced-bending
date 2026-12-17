"""Pygame visualization, headless GIF recording, and human-vs-AI play."""

from reinforced_bending.render.human_play import play_human_vs_ai, watch_match
from reinforced_bending.render.recorder import (
    load_policy_or_bot,
    record_match_gif,
    record_milestone_comparison_gif,
)
from reinforced_bending.render.renderer import ArenaRenderer

__all__ = [
    "ArenaRenderer",
    "load_policy_or_bot",
    "play_human_vs_ai",
    "record_match_gif",
    "record_milestone_comparison_gif",
    "watch_match",
]
