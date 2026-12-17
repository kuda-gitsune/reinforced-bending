"""Physics tests covering all 5 benders, clashes, barriers, ring-outs, and Avatar State."""

from __future__ import annotations

import math

from reinforced_bending.config import ArenaConfig
from reinforced_bending.env.elements import Element
from reinforced_bending.env.physics import (
    create_initial_state,
    get_action_mask,
    step_physics,
)


def _step_n(state, a0, a1, cfg, n=1):
    all_events = []
    for _ in range(n):
        all_events.extend(step_physics(state, a0, a1, cfg))
    return all_events


def test_water_fire_projectile_mutual_clash() -> None:
    cfg = ArenaConfig()
    state = create_initial_state(Element.WATER, Element.FIRE, cfg)
    state.fighters[0].x, state.fighters[0].y, state.fighters[0].facing = -3.0, 0.0, 0.0
    state.fighters[1].x, state.fighters[1].y, state.fighters[1].facing = 3.0, 0.0, math.pi

    events = _step_n(state, (0.0, 0.0, 1.0, 0.0, 1), (0.0, 0.0, -1.0, 0.0, 1), cfg, n=8)
    assert any(ev.kind == "clash" for ev in events)
    assert len(state.projectiles) == 0


def test_earth_boulder_crushes_lighter_projectile() -> None:
    cfg = ArenaConfig()
    state = create_initial_state(Element.EARTH, Element.WATER, cfg)
    state.fighters[0].x, state.fighters[0].y, state.fighters[0].facing = -3.0, 0.0, 0.0
    state.fighters[1].x, state.fighters[1].y, state.fighters[1].facing = 3.0, 0.0, math.pi

    events = _step_n(state, (0.0, 0.0, 1.0, 0.0, 1), (0.0, 0.0, -1.0, 0.0, 1), cfg, n=8)
    assert any(ev.kind == "clash" for ev in events)
    # Boulder (HP 25) survives Water Whip (HP 10) with 15 HP left
    boulders = [p for p in state.projectiles if p.kind == "boulder"]
    assert len(boulders) == 1
    assert boulders[0].hp == 15.0


def test_air_gust_deflects_enemy_projectile() -> None:
    cfg = ArenaConfig()
    state = create_initial_state(Element.AIR, Element.FIRE, cfg)
    state.fighters[0].x, state.fighters[0].y, state.fighters[0].facing = -3.0, 0.0, 0.0
    state.fighters[1].x, state.fighters[1].y, state.fighters[1].facing = 3.0, 0.0, math.pi

    events = _step_n(state, (0.0, 0.0, 1.0, 0.0, 1), (0.0, 0.0, -1.0, 0.0, 1), cfg, n=3)
    assert any(ev.kind == "deflect" for ev in events)
    fireballs = [p for p in state.projectiles if p.kind == "fireball"]
    assert len(fireballs) == 1
    assert fireballs[0].owner_id == 0
    assert fireballs[0].vx > 0.0


def test_earth_wall_blocks_and_seismic_slam_shatters() -> None:
    cfg = ArenaConfig()
    state = create_initial_state(Element.EARTH, Element.FIRE, cfg)
    state.fighters[0].x, state.fighters[0].y, state.fighters[0].facing = -2.0, 0.0, 0.0
    state.fighters[1].x, state.fighters[1].y, state.fighters[1].facing = 4.0, 0.0, math.pi

    # Cast Earth Wall (slot 2)
    step_physics(state, (0.0, 0.0, 1.0, 0.0, 2), (0.0, 0.0, -1.0, 0.0, 1), cfg)
    assert len(state.walls) == 1
    events = _step_n(state, (0.0, 0.0, 1.0, 0.0, 0), (0.0, 0.0, -1.0, 0.0, 0), cfg, n=8)
    assert any(ev.kind == "wall_block" for ev in events)

    # Cast Seismic Slam (slot 3) to shatter the wall into 3 rock shards
    events_slam = step_physics(state, (0.0, 0.0, 1.0, 0.0, 3), (0.0, 0.0, -1.0, 0.0, 0), cfg)
    assert any(ev.kind == "wall_shatter" for ev in events_slam)
    assert len(state.walls) == 0
    shards = [p for p in state.projectiles if p.kind == "rock_shard"]
    assert len(shards) == 3


def test_water_vortex_blocks_light_projectile() -> None:
    cfg = ArenaConfig()
    state = create_initial_state(Element.WATER, Element.FIRE, cfg)
    state.fighters[0].x, state.fighters[0].y, state.fighters[0].facing = -1.2, 0.0, 0.0
    state.fighters[1].x, state.fighters[1].y, state.fighters[1].facing = 1.2, 0.0, math.pi

    events = _step_n(state, (0.0, 0.0, 1.0, 0.0, 2), (0.0, 0.0, -1.0, 0.0, 1), cfg, n=5)
    assert any(ev.kind == "shield_block" for ev in events)
    assert state.fighters[0].hp == state.fighters[0].max_hp


def test_fire_abilities_and_tornado_hazard() -> None:
    cfg = ArenaConfig()
    state = create_initial_state(Element.FIRE, Element.AIR, cfg)
    state.fighters[0].x, state.fighters[0].y, state.fighters[0].facing = -1.5, 0.0, 0.0
    state.fighters[1].x, state.fighters[1].y, state.fighters[1].facing = 1.5, 0.0, math.pi

    # Zoku Flame Dash (slot 2) + Tenzo Tornado (slot 3)
    step_physics(state, (1.0, 0.0, 1.0, 0.0, 2), (0.0, 0.0, -1.0, 0.0, 3), cfg)
    assert any(h.kind == "fire_trail" for h in state.hazards)
    assert any(h.kind == "tornado" for h in state.hazards)

    # Zoku Fire Nova (slot 3) at close range
    state.fighters[0].x, state.fighters[0].y, state.fighters[0].facing = 0.0, 0.0, 0.0
    state.fighters[1].x, state.fighters[1].y = 2.0, 0.0
    state.fighters[0].cooldowns[2] = 0.0
    state.fighters[0].chi = 100.0
    events = step_physics(state, (0.0, 0.0, 1.0, 0.0, 3), (0.0, 0.0, -1.0, 0.0, 0), cfg)
    assert any(ev.kind == "nova" for ev in events)
    assert state.fighters[1].burn_timer > 0.0


def test_sudden_death_shrink_and_ringout() -> None:
    cfg = ArenaConfig()
    state = create_initial_state(Element.AIR, Element.EARTH, cfg)
    state.time = cfg.shrink_start_time + 6.0
    step_physics(state, (0.0, 0.0, 1.0, 0.0, 0), (0.0, 0.0, -1.0, 0.0, 0), cfg)
    assert state.current_radius < cfg.arena_radius

    # Push fighter 0 outside arena past grace period
    state.fighters[0].x = state.current_radius + 1.5
    state.fighters[0].y = 0.0
    _step_n(state, (1.0, 0.0, 1.0, 0.0, 0), (0.0, 0.0, -1.0, 0.0, 0), cfg, n=5)
    assert state.winner == 1
    assert state.win_reason == "ringout"


def test_ango_element_switch_and_avatar_state() -> None:
    cfg = ArenaConfig()
    state = create_initial_state(Element.AVATAR, Element.FIRE, cfg)
    ango = state.fighters[0]
    assert ango.active_element == Element.AIR
    mask = get_action_mask(ango)
    assert mask[4]

    # Switch element AIR -> WATER
    events = step_physics(state, (0.0, 0.0, 1.0, 0.0, 4), (0.0, 0.0, -1.0, 0.0, 0), cfg)
    assert ango.active_element == Element.WATER
    assert any(ev.kind == "switch" for ev in events)

    # Trigger Avatar State when dropped below 35% HP
    ango.hp = 40.0
    state.fighters[1].x, state.fighters[1].y, state.fighters[1].facing = (
        ango.x + 1.2,
        ango.y,
        math.pi,
    )
    events2 = step_physics(state, (0.0, 0.0, 1.0, 0.0, 0), (0.0, 0.0, -1.0, 0.0, 3), cfg)
    assert ango.avatar_state_used
    assert ango.avatar_state_timer > 0.0
    assert any(ev.kind == "avatar_state" for ev in events2)
