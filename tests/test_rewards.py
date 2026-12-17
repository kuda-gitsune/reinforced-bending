"""Tests for dense and terminal reward shaping."""

from __future__ import annotations

from reinforced_bending.config import ArenaConfig, RewardConfig
from reinforced_bending.env.elements import Element
from reinforced_bending.env.entities import CombatEvent
from reinforced_bending.env.physics import create_initial_state
from reinforced_bending.env.rewards import compute_step_rewards, take_snapshot


def test_zero_sum_damage_and_terminal_ko() -> None:
    acfg = ArenaConfig()
    rcfg = RewardConfig()
    state = create_initial_state(Element.FIRE, Element.WATER, acfg)
    snap = take_snapshot(state)

    state.fighters[1].hp -= 20.0
    events = [CombatEvent("hit", 0, 1, 0.0, 0.0, 20.0, "0.0")]
    r0, r1 = compute_step_rewards(snap, state, events, rcfg, acfg)
    assert r0 > 0.0
    assert r1 < 0.0
    assert abs((r0 + rcfg.time_penalty_per_step) + (r1 + rcfg.time_penalty_per_step)) < 1e-6

    # Terminal KO win
    state.winner = 0
    state.win_reason = "ko"
    r0_ko, r1_ko = compute_step_rewards(snap, state, events, rcfg, acfg)
    assert r0_ko > rcfg.ko_win - 0.5
    assert r1_ko < rcfg.ko_loss + 0.5


def test_anti_stalling_timeout_is_negative_for_both() -> None:
    acfg = ArenaConfig()
    rcfg = RewardConfig()
    state = create_initial_state(Element.WATER, Element.EARTH, acfg)
    snap = take_snapshot(state)
    state.fighters[0].hp = 90.0
    state.fighters[1].hp = 60.0
    state.winner = -1
    state.win_reason = "timeout"

    r0, r1 = compute_step_rewards(snap, state, [], rcfg, acfg)
    assert r0 < 0.0
    assert r1 < 0.0
    assert r0 > r1  # HP leader loses slightly less, but both penalized
