"""Dense + terminal reward shaping with anti-stalling and ring-out incentives."""

from __future__ import annotations

import math
from dataclasses import dataclass

from reinforced_bending.config import ArenaConfig, RewardConfig
from reinforced_bending.env.entities import CombatEvent
from reinforced_bending.env.physics import ArenaState


@dataclass(slots=True)
class StepSnapshot:
    """Lightweight pre-step HP snapshot used to compute exact damage deltas (including DoT)."""

    hp0: float
    hp1: float


def take_snapshot(state: ArenaState) -> StepSnapshot:
    """Capture fighter HPs before stepping physics."""
    return StepSnapshot(hp0=state.fighters[0].hp, hp1=state.fighters[1].hp)


def compute_step_rewards(
    prev: StepSnapshot,
    state: ArenaState,
    events: list[CombatEvent],
    reward_cfg: RewardConfig,
    arena_cfg: ArenaConfig,
) -> tuple[float, float]:
    """Compute (reward_fighter0, reward_fighter1) for the latest decision step."""
    r0 = -reward_cfg.time_penalty_per_step
    r1 = -reward_cfg.time_penalty_per_step

    # 1. Zero-sum damage dealt (captures direct hits, burn DoT, and fire trails)
    dmg_to_1 = max(0.0, prev.hp1 - state.fighters[1].hp)
    dmg_to_0 = max(0.0, prev.hp0 - state.fighters[0].hp)
    r0 += reward_cfg.damage_scale * (dmg_to_1 - dmg_to_0)
    r1 += reward_cfg.damage_scale * (dmg_to_0 - dmg_to_1)

    # 2. Event bonuses: outward knockback & active blocks/deflections
    for ev in events:
        if ev.kind == "hit" and ev.extra:
            outward_kb = float(ev.extra)
            bonus = reward_cfg.outward_kb_scale * outward_kb
            if ev.source_id == 0:
                r0 += bonus
            elif ev.source_id == 1:
                r1 += bonus
        elif ev.kind in ("shield_block", "wall_block", "deflect"):
            if ev.source_id == 0:
                r0 += reward_cfg.block_deflect_bonus
            elif ev.source_id == 1:
                r1 += reward_cfg.block_deflect_bonus

    # 3. Near-edge danger penalty (teaches novice agents to stay on the platform)
    cur_r = max(1.0, state.current_radius)
    for idx, fighter in enumerate(state.fighters):
        dist = math.hypot(fighter.x, fighter.y)
        frac = dist / cur_r
        if frac > reward_cfg.edge_danger_threshold:
            excess = min(
                1.5,
                (frac - reward_cfg.edge_danger_threshold)
                / (1.0 - reward_cfg.edge_danger_threshold),
            )
            pen = reward_cfg.edge_danger_penalty * excess
            if idx == 0:
                r0 -= pen
            else:
                r1 -= pen

    # 4. Terminal rewards
    if state.winner is not None:
        if state.win_reason == "ko":
            if state.winner == 0:
                r0 += reward_cfg.ko_win
                r1 += reward_cfg.ko_loss
            else:
                r0 += reward_cfg.ko_loss
                r1 += reward_cfg.ko_win
        elif state.win_reason == "ringout":
            if state.winner == 0:
                r0 += reward_cfg.ringout_win
                r1 += reward_cfg.ringout_loss
            else:
                r0 += reward_cfg.ringout_loss
                r1 += reward_cfg.ringout_win
        elif state.win_reason == "double_ko":
            r0 += reward_cfg.double_ko
            r1 += reward_cfg.double_ko
        elif state.win_reason == "timeout":
            hp0 = state.fighters[0].hp
            hp1 = state.fighters[1].hp
            hp_diff = (hp0 - hp1) / 100.0
            r0 += reward_cfg.timeout_base + reward_cfg.timeout_hp_diff_scale * hp_diff
            r1 += reward_cfg.timeout_base - reward_cfg.timeout_hp_diff_scale * hp_diff

    return float(r0), float(r1)
