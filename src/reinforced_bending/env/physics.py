"""Pure-Python deterministic 2D physics engine for elemental bending combat."""

from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np

from reinforced_bending.config import ArenaConfig
from reinforced_bending.env.elements import (
    AVATAR_SWITCH_CHI_COST,
    AVATAR_SWITCH_COOLDOWN,
    BENDER_PROFILES,
    Element,
    get_ability_spec,
)
from reinforced_bending.env.entities import (
    CombatEvent,
    EarthWall,
    FighterState,
    HazardZone,
    Projectile,
)

# Element cycle order for Ango (Avatar)
_AVATAR_CYCLE: tuple[Element, ...] = (
    Element.WATER,
    Element.EARTH,
    Element.FIRE,
    Element.AIR,
)


@dataclass
class ArenaState:
    """Complete simulation snapshot of a bending match."""

    fighters: list[FighterState]
    projectiles: list[Projectile] = field(default_factory=list)
    walls: list[EarthWall] = field(default_factory=list)
    hazards: list[HazardZone] = field(default_factory=list)
    time: float = 0.0
    step_count: int = 0
    current_radius: float = 10.0
    winner: int | None = None  # 0, 1, or -1 for draw/double-KO
    win_reason: str = ""  # "ko" | "ringout" | "double_ko" | "timeout"


def _wrap_angle(angle: float) -> float:
    return (angle + math.pi) % (2.0 * math.pi) - math.pi


def _clamp(val: float, lo: float, hi: float) -> float:
    return lo if val < lo else (hi if val > hi else val)


def _point_to_segment(
    px: float,
    py: float,
    ax: float,
    ay: float,
    bx: float,
    by: float,
) -> tuple[float, float, float]:
    """Return (dist, closest_x, closest_y) from point (px, py) to segment AB."""
    abx = bx - ax
    aby = by - ay
    ab_len_sq = abx * abx + aby * aby
    if ab_len_sq < 1e-12:
        dx = px - ax
        dy = py - ay
        return math.hypot(dx, dy), ax, ay
    t = ((px - ax) * abx + (py - ay) * aby) / ab_len_sq
    if t < 0.0:
        t = 0.0
    elif t > 1.0:
        t = 1.0
    cx = ax + t * abx
    cy = ay + t * aby
    return math.hypot(px - cx, py - cy), cx, cy


def create_fighter(
    fighter_id: int, element: Element, x: float, y: float, facing: float, cfg: ArenaConfig
) -> FighterState:
    """Instantiate a FighterState from its BenderProfile."""
    prof = BENDER_PROFILES[element]
    initial_active = Element.AIR if element == Element.AVATAR else element
    return FighterState(
        fighter_id=fighter_id,
        element=element,
        active_element=initial_active,
        x=x,
        y=y,
        vx=0.0,
        vy=0.0,
        facing=facing,
        hp=prof.max_hp,
        max_hp=prof.max_hp,
        chi=cfg.chi_max,
        max_chi=cfg.chi_max,
        max_speed=prof.max_speed,
        accel=prof.accel,
        mass=prof.mass,
    )


def create_initial_state(
    elem0: Element,
    elem1: Element,
    cfg: ArenaConfig,
    rng: np.random.Generator | None = None,
) -> ArenaState:
    """Create a symmetric initial match state with optional slight angle jitter."""
    base_angle = float(rng.uniform(0.0, 2.0 * math.pi)) if rng is not None else 0.0
    spawn_dist = cfg.arena_radius * 0.45
    x0 = -spawn_dist * math.cos(base_angle)
    y0 = -spawn_dist * math.sin(base_angle)
    x1 = spawn_dist * math.cos(base_angle)
    y1 = spawn_dist * math.sin(base_angle)
    f0 = create_fighter(0, elem0, x0, y0, base_angle, cfg)
    f1 = create_fighter(1, elem1, x1, y1, _wrap_angle(base_angle + math.pi), cfg)
    return ArenaState(fighters=[f0, f1], current_radius=cfg.arena_radius)


def get_action_mask(fighter: FighterState) -> np.ndarray:
    """Compute boolean validity mask of shape (5,) for discrete ability selection."""
    mask = np.zeros(5, dtype=bool)
    mask[0] = True  # No-op / basic movement is always valid
    if not fighter.alive or fighter.stun_timer > 0.0:
        return mask
    for slot in (1, 2, 3):
        spec = get_ability_spec(fighter.active_element, slot)
        if fighter.cooldowns[slot - 1] <= 0.0 and fighter.chi >= spec.chi_cost:
            mask[slot] = True
    if (
        fighter.element == Element.AVATAR
        and fighter.switch_cooldown <= 0.0
        and fighter.chi >= AVATAR_SWITCH_CHI_COST
    ):
        mask[4] = True
    return mask


def _apply_damage_and_knockback(
    target: FighterState,
    attacker_id: int,
    damage: float,
    kb_speed: float,
    dir_x: float,
    dir_y: float,
    events: list[CombatEvent],
    cfg: ArenaConfig,
    kind: str = "hit",
) -> None:
    """Apply damage and impulse knockback, accounting for Water Vortex, mass, and Avatar State."""
    if not target.alive:
        return

    norm = math.hypot(dir_x, dir_y)
    if norm > 1e-8:
        ux, uy = dir_x / norm, dir_y / norm
    else:
        ux, uy = 1.0, 0.0

    # Water Vortex halves incoming heavy damage and knockback
    actual_dmg = damage
    actual_kb = kb_speed
    if target.vortex_timer > 0.0:
        actual_dmg *= 0.5
        actual_kb *= 0.5
        events.append(
            CombatEvent(
                "shield_block",
                target.fighter_id,
                attacker_id,
                target.x,
                target.y,
                damage - actual_dmg,
            )
        )

    if target.dash_immune_kb:
        actual_kb *= 0.15

    target.hp = max(0.0, target.hp - actual_dmg)
    impulse = actual_kb / target.mass
    target.vx += ux * impulse
    target.vy += uy * impulse
    if actual_kb > 2.5 and not target.dash_immune_kb:
        target.hitstun_timer = max(target.hitstun_timer, 0.18)

    # Check outward knockback component relative to arena center
    rad = math.hypot(target.x, target.y)
    outward_kb = 0.0
    if rad > 1e-6:
        outward_kb = max(0.0, (ux * target.x + uy * target.y) / rad) * impulse

    events.append(
        CombatEvent(
            kind=kind,
            source_id=attacker_id,
            target_id=target.fighter_id,
            x=target.x,
            y=target.y,
            value=actual_dmg,
            extra=f"{outward_kb:.4f}",
        )
    )

    # Trigger Avatar State automatically once below HP threshold
    if (
        target.element == Element.AVATAR
        and not target.avatar_state_used
        and 0.0 < target.hp <= target.max_hp * cfg.avatar_state_hp_frac
    ):
        target.avatar_state_used = True
        target.avatar_state_timer = cfg.avatar_state_duration
        events.append(
            CombatEvent(
                "avatar_state", target.fighter_id, target.fighter_id, target.x, target.y, 1.0
            )
        )


def _cast_ability(
    state: ArenaState,
    fighter: FighterState,
    opponent: FighterState,
    slot: int,
    move_x: float,
    move_y: float,
    cfg: ArenaConfig,
    events: list[CombatEvent],
) -> None:
    """Execute ability slot 1..4 if valid."""
    if slot <= 0 or fighter.stun_timer > 0.0 or not fighter.alive:
        return

    if slot == 4:
        if (
            fighter.element == Element.AVATAR
            and fighter.switch_cooldown <= 0.0
            and fighter.chi >= AVATAR_SWITCH_CHI_COST
        ):
            idx = _AVATAR_CYCLE.index(fighter.active_element)
            fighter.active_element = _AVATAR_CYCLE[(idx + 1) % len(_AVATAR_CYCLE)]
            fighter.switch_cooldown = AVATAR_SWITCH_COOLDOWN
            fighter.chi -= AVATAR_SWITCH_CHI_COST
            events.append(
                CombatEvent(
                    "switch",
                    fighter.fighter_id,
                    fighter.fighter_id,
                    fighter.x,
                    fighter.y,
                    float(fighter.active_element),
                )
            )
        return

    if slot not in (1, 2, 3):
        return

    spec = get_ability_spec(fighter.active_element, slot)
    if fighter.cooldowns[slot - 1] > 0.0 or fighter.chi < spec.chi_cost:
        return

    cd_scale = cfg.avatar_cooldown_scale if fighter.element == Element.AVATAR else 1.0
    fighter.cooldowns[slot - 1] = spec.cooldown * cd_scale
    fighter.chi -= spec.chi_cost

    kb_mult = 1.15 if fighter.avatar_state_timer > 0.0 else 1.0
    fx = math.cos(fighter.facing)
    fy = math.sin(fighter.facing)
    elem = fighter.active_element
    spawn_dist = cfg.fighter_radius + 0.35

    if elem == Element.WATER:
        if slot == 1:  # Water Whip
            spd = 14.0
            state.projectiles.append(
                Projectile(
                    owner_id=fighter.fighter_id,
                    element=Element.WATER,
                    kind="water_whip",
                    x=fighter.x + fx * spawn_dist,
                    y=fighter.y + fy * spawn_dist,
                    vx=fx * spd,
                    vy=fy * spd,
                    radius=0.32,
                    damage=12.0,
                    knockback=6.5 * kb_mult,
                    hp=10.0,
                    max_hp=10.0,
                    ttl=1.35,
                )
            )
        elif slot == 2:  # Water Vortex
            fighter.vortex_timer = 0.85
            dx = opponent.x - fighter.x
            dy = opponent.y - fighter.y
            dist = math.hypot(dx, dy)
            if 1e-6 < dist <= 1.9:
                _apply_damage_and_knockback(
                    opponent, fighter.fighter_id, 4.0, 8.5 * kb_mult, dx, dy, events, cfg
                )
        elif slot == 3:  # Ice Shards (3-shard fan +-14 deg)
            spd = 16.0
            for offset_deg in (-14.0, 0.0, 14.0):
                ang = fighter.facing + math.radians(offset_deg)
                ax, ay = math.cos(ang), math.sin(ang)
                state.projectiles.append(
                    Projectile(
                        owner_id=fighter.fighter_id,
                        element=Element.WATER,
                        kind="ice_shard",
                        x=fighter.x + ax * spawn_dist,
                        y=fighter.y + ay * spawn_dist,
                        vx=ax * spd,
                        vy=ay * spd,
                        radius=0.22,
                        damage=7.0,
                        knockback=3.2 * kb_mult,
                        hp=8.0,
                        max_hp=8.0,
                        ttl=1.15,
                        chill_duration=2.0,
                    )
                )

    elif elem == Element.EARTH:
        if slot == 1:  # Boulder
            spd = 10.5
            state.projectiles.append(
                Projectile(
                    owner_id=fighter.fighter_id,
                    element=Element.EARTH,
                    kind="boulder",
                    x=fighter.x + fx * (cfg.fighter_radius + 0.52),
                    y=fighter.y + fy * (cfg.fighter_radius + 0.52),
                    vx=fx * spd,
                    vy=fy * spd,
                    radius=0.50,
                    damage=18.0,
                    knockback=9.5 * kb_mult,
                    hp=25.0,
                    max_hp=25.0,
                    ttl=1.70,
                )
            )
        elif slot == 2:  # Earth Wall
            owned_walls = [w for w in state.walls if w.owner_id == fighter.fighter_id]
            if len(owned_walls) >= 2:
                # Replace oldest wall belonging to this fighter
                oldest = min(owned_walls, key=lambda w: w.ttl)
                state.walls.remove(oldest)
            wx = fighter.x + fx * 1.65
            wy = fighter.y + fy * 1.65
            tx, ty = -fy, fx
            state.walls.append(
                EarthWall(
                    owner_id=fighter.fighter_id,
                    x=wx,
                    y=wy,
                    nx=fx,
                    ny=fy,
                    tx=tx,
                    ty=ty,
                    half_length=1.0,
                    thickness=0.22,
                    hp=40.0,
                    max_hp=40.0,
                    ttl=6.0,
                )
            )
        elif slot == 3:  # Seismic Slam
            slam_radius = 3.2
            events.append(
                CombatEvent(
                    "slam",
                    fighter.fighter_id,
                    opponent.fighter_id,
                    fighter.x,
                    fighter.y,
                    slam_radius,
                )
            )
            dx = opponent.x - fighter.x
            dy = opponent.y - fighter.y
            dist = math.hypot(dx, dy)
            if dist <= slam_radius + cfg.fighter_radius:
                if dist < 1e-6:
                    dx, dy = fx, fy
                _apply_damage_and_knockback(
                    opponent, fighter.fighter_id, 16.0, 11.5 * kb_mult, dx, dy, events, cfg
                )
                opponent.stun_timer = max(opponent.stun_timer, 0.35)

            # Shatter nearby Earth Walls into 3 flying rock shards
            remaining_walls: list[EarthWall] = []
            for wall in state.walls:
                if math.hypot(wall.x - fighter.x, wall.y - fighter.y) <= slam_radius + 1.0:
                    w_dx = wall.x - fighter.x
                    w_dy = wall.y - fighter.y
                    base_ang = (
                        math.atan2(w_dy, w_dx) if math.hypot(w_dx, w_dy) > 1e-6 else fighter.facing
                    )
                    for spread in (-0.35, 0.0, 0.35):
                        ang = base_ang + spread
                        sx, sy = math.cos(ang), math.sin(ang)
                        state.projectiles.append(
                            Projectile(
                                owner_id=fighter.fighter_id,
                                element=Element.EARTH,
                                kind="rock_shard",
                                x=wall.x + sx * 0.3,
                                y=wall.y + sy * 0.3,
                                vx=sx * 14.5,
                                vy=sy * 14.5,
                                radius=0.24,
                                damage=9.0,
                                knockback=5.0 * kb_mult,
                                hp=9.0,
                                max_hp=9.0,
                                ttl=1.1,
                            )
                        )
                    events.append(
                        CombatEvent("wall_shatter", fighter.fighter_id, -1, wall.x, wall.y, 1.0)
                    )
                else:
                    remaining_walls.append(wall)
            state.walls = remaining_walls

    elif elem == Element.FIRE:
        if slot == 1:  # Fireball
            spd = 15.5
            state.projectiles.append(
                Projectile(
                    owner_id=fighter.fighter_id,
                    element=Element.FIRE,
                    kind="fireball",
                    x=fighter.x + fx * spawn_dist,
                    y=fighter.y + fy * spawn_dist,
                    vx=fx * spd,
                    vy=fy * spd,
                    radius=0.34,
                    damage=15.0,
                    knockback=6.0 * kb_mult,
                    hp=10.0,
                    max_hp=10.0,
                    ttl=1.30,
                    splash_radius=1.1,
                    burn_duration=2.0,
                    burn_dps=6.0,
                )
            )
        elif slot == 2:  # Flame Dash
            mv_norm = math.hypot(move_x, move_y)
            dx, dy = (move_x / mv_norm, move_y / mv_norm) if mv_norm > 0.25 else (fx, fy)
            fighter.vx = dx * 13.5
            fighter.vy = dy * 13.5
            fighter.dash_timer = 0.25
            for step_back in (0.0, 0.75, 1.5):
                state.hazards.append(
                    HazardZone(
                        owner_id=fighter.fighter_id,
                        kind="fire_trail",
                        x=fighter.x - dx * step_back * 0.4,
                        y=fighter.y - dy * step_back * 0.4,
                        vx=0.0,
                        vy=0.0,
                        radius=0.68,
                        ttl=2.5,
                        dps=14.0,
                    )
                )
        elif slot == 3:  # Fire Nova (55 deg cone, range 3.8)
            cone_range = 3.8
            half_cone_rad = math.radians(55.0 * 0.5)
            events.append(
                CombatEvent(
                    "nova",
                    fighter.fighter_id,
                    opponent.fighter_id,
                    fighter.x,
                    fighter.y,
                    fighter.facing,
                )
            )
            dx = opponent.x - fighter.x
            dy = opponent.y - fighter.y
            dist = math.hypot(dx, dy)
            if dist <= cone_range + cfg.fighter_radius:
                ang_to_opp = math.atan2(dy, dx) if dist > 1e-6 else fighter.facing
                if abs(_wrap_angle(ang_to_opp - fighter.facing)) <= half_cone_rad:
                    _apply_damage_and_knockback(
                        opponent, fighter.fighter_id, 22.0, 8.0 * kb_mult, dx, dy, events, cfg
                    )
                    opponent.burn_timer = max(opponent.burn_timer, 2.0)
                    opponent.burn_dps = max(opponent.burn_dps, 6.0)

    elif elem == Element.AIR:
        if slot == 1:  # Air Gust
            spd = 19.0
            state.projectiles.append(
                Projectile(
                    owner_id=fighter.fighter_id,
                    element=Element.AIR,
                    kind="air_gust",
                    x=fighter.x + fx * (cfg.fighter_radius + 0.55),
                    y=fighter.y + fy * (cfg.fighter_radius + 0.55),
                    vx=fx * spd,
                    vy=fy * spd,
                    radius=0.55,
                    damage=6.0,
                    knockback=10.5 * kb_mult,
                    hp=12.0,
                    max_hp=12.0,
                    ttl=0.95,
                    deflects_projectiles=True,
                )
            )
        elif slot == 2:  # Cyclone Dash
            mv_norm = math.hypot(move_x, move_y)
            dx, dy = (move_x / mv_norm, move_y / mv_norm) if mv_norm > 0.25 else (fx, fy)
            fighter.vx = dx * 14.5
            fighter.vy = dy * 14.5
            fighter.dash_timer = 0.22
            fighter.dash_immune_kb = True
        elif slot == 3:  # Tornado
            spd = 6.5
            state.hazards.append(
                HazardZone(
                    owner_id=fighter.fighter_id,
                    kind="tornado",
                    x=fighter.x + fx * 1.4,
                    y=fighter.y + fy * 1.4,
                    vx=fx * spd,
                    vy=fy * spd,
                    radius=1.5,
                    ttl=2.6,
                    dps=5.0,
                    pull_strength=14.0,
                    swirl_strength=18.0 * kb_mult,
                    deflects_projectiles=True,
                )
            )


def _resolve_fighter_wall_collision(
    fighter: FighterState, wall: EarthWall, cfg: ArenaConfig
) -> None:
    """Push fighter out of an Earth Wall capsule."""
    ax = wall.x - wall.tx * wall.half_length
    ay = wall.y - wall.ty * wall.half_length
    bx = wall.x + wall.tx * wall.half_length
    by = wall.y + wall.ty * wall.half_length
    dist, cx, cy = _point_to_segment(fighter.x, fighter.y, ax, ay, bx, by)
    min_dist = cfg.fighter_radius + wall.thickness
    if dist < min_dist:
        if dist > 1e-6:
            nx, ny = (fighter.x - cx) / dist, (fighter.y - cy) / dist
        else:
            nx, ny = wall.nx, wall.ny
        overlap = min_dist - dist
        fighter.x += nx * overlap
        fighter.y += ny * overlap
        vn = fighter.vx * nx + fighter.vy * ny
        if vn < 0.0:
            fighter.vx -= vn * nx
            fighter.vy -= vn * ny


def _resolve_fighter_fighter_collision(
    f0: FighterState, f1: FighterState, cfg: ArenaConfig
) -> None:
    """Elastic separation when two fighters overlap."""
    dx = f1.x - f0.x
    dy = f1.y - f0.y
    dist = math.hypot(dx, dy)
    min_dist = 2.0 * cfg.fighter_radius
    if dist < min_dist:
        if dist > 1e-6:
            nx, ny = dx / dist, dy / dist
        else:
            nx, ny = 1.0, 0.0
        overlap = min_dist - dist
        inv_m0 = 1.0 / f0.mass
        inv_m1 = 1.0 / f1.mass
        tot_inv = inv_m0 + inv_m1
        f0.x -= nx * overlap * (inv_m0 / tot_inv)
        f0.y -= ny * overlap * (inv_m0 / tot_inv)
        f1.x += nx * overlap * (inv_m1 / tot_inv)
        f1.y += ny * overlap * (inv_m1 / tot_inv)
        rvx = f1.vx - f0.vx
        rvy = f1.vy - f0.vy
        vel_along_normal = rvx * nx + rvy * ny
        if vel_along_normal < 0.0:
            impulse = -(1.25 * vel_along_normal) / tot_inv
            f0.vx -= impulse * inv_m0 * nx
            f0.vy -= impulse * inv_m0 * ny
            f1.vx += impulse * inv_m1 * nx
            f1.vy += impulse * inv_m1 * ny


def step_physics(
    state: ArenaState,
    action0: tuple[float, float, float, float, int],
    action1: tuple[float, float, float, float, int],
    cfg: ArenaConfig,
) -> list[CombatEvent]:
    """Advance the simulation by one decision step (decision_dt) and return emitted events."""
    events: list[CombatEvent] = []
    if state.winner is not None:
        return events

    actions = [action0, action1]
    dt_dec = cfg.decision_dt

    # 1. Process agent controls (facing + movement intent + discrete ability cast)
    move_cmds: list[tuple[float, float]] = []
    for idx, fighter in enumerate(state.fighters):
        mx, my, ax, ay, slot = actions[idx]
        mx = _clamp(float(mx), -1.0, 1.0)
        my = _clamp(float(my), -1.0, 1.0)
        m_norm = math.hypot(mx, my)
        if m_norm > 1.0:
            mx /= m_norm
            my /= m_norm
        move_cmds.append((mx, my))

        if fighter.stun_timer <= 0.0 and fighter.alive:
            a_norm = math.hypot(ax, ay)
            if a_norm > 0.12:
                desired = math.atan2(ay, ax)
                delta = _wrap_angle(desired - fighter.facing)
                max_turn = cfg.max_turn_rate * dt_dec
                fighter.facing = _wrap_angle(fighter.facing + _clamp(delta, -max_turn, max_turn))
            elif m_norm > 0.25:
                desired = math.atan2(my, mx)
                delta = _wrap_angle(desired - fighter.facing)
                max_turn = cfg.max_turn_rate * 0.7 * dt_dec
                fighter.facing = _wrap_angle(fighter.facing + _clamp(delta, -max_turn, max_turn))

    # Cast abilities after both fighters update facing for symmetry
    for idx, fighter in enumerate(state.fighters):
        opp = state.fighters[1 - idx]
        mx, my = move_cmds[idx]
        slot = int(actions[idx][4])
        _cast_ability(state, fighter, opp, slot, mx, my, cfg, events)

    # 2. Substep integration
    sub_dt = cfg.sub_dt
    for _ in range(cfg.physics_substeps):
        state.time += sub_dt

        # Sudden death shrinking
        if state.time > cfg.shrink_start_time:
            frac = min(
                1.0,
                (state.time - cfg.shrink_start_time)
                / max(0.1, cfg.max_match_time - cfg.shrink_start_time),
            )
            state.current_radius = cfg.arena_radius - frac * (
                cfg.arena_radius - cfg.min_arena_radius
            )
        else:
            state.current_radius = cfg.arena_radius

        # Update fighter timers, chi, burn DoT, movement & drag
        for idx, fighter in enumerate(state.fighters):
            if not fighter.alive:
                continue
            for c_idx in range(3):
                if fighter.cooldowns[c_idx] > 0.0:
                    fighter.cooldowns[c_idx] = max(0.0, fighter.cooldowns[c_idx] - sub_dt)
            if fighter.switch_cooldown > 0.0:
                fighter.switch_cooldown = max(0.0, fighter.switch_cooldown - sub_dt)
            if fighter.vortex_timer > 0.0:
                fighter.vortex_timer = max(0.0, fighter.vortex_timer - sub_dt)
            if fighter.dash_timer > 0.0:
                fighter.dash_timer = max(0.0, fighter.dash_timer - sub_dt)
                if fighter.dash_timer <= 0.0:
                    fighter.dash_immune_kb = False
            if fighter.stun_timer > 0.0:
                fighter.stun_timer = max(0.0, fighter.stun_timer - sub_dt)
            if fighter.hitstun_timer > 0.0:
                fighter.hitstun_timer = max(0.0, fighter.hitstun_timer - sub_dt)
            if fighter.chill_timer > 0.0:
                fighter.chill_timer = max(0.0, fighter.chill_timer - sub_dt)
            if fighter.avatar_state_timer > 0.0:
                fighter.avatar_state_timer = max(0.0, fighter.avatar_state_timer - sub_dt)

            if fighter.burn_timer > 0.0:
                fighter.burn_timer = max(0.0, fighter.burn_timer - sub_dt)
                burn_dmg = fighter.burn_dps * sub_dt
                fighter.hp = max(0.0, fighter.hp - burn_dmg)

            regen = cfg.chi_regen_per_sec * (1.25 if fighter.avatar_state_timer > 0.0 else 1.0)
            fighter.chi = min(fighter.max_chi, fighter.chi + regen * sub_dt)

            # Movement acceleration & damping
            mx, my = move_cmds[idx]
            if fighter.stun_timer <= 0.0 and fighter.dash_timer <= 0.0:
                speed_mult = 0.65 if fighter.chill_timer > 0.0 else 1.0
                if fighter.avatar_state_timer > 0.0:
                    speed_mult *= 1.10
                traction = 0.45 if fighter.hitstun_timer > 0.0 else 1.0
                fighter.vx += mx * fighter.accel * traction * speed_mult * sub_dt
                fighter.vy += my * fighter.accel * traction * speed_mult * sub_dt

            if fighter.dash_timer <= 0.0:
                drag = cfg.linear_drag * (
                    cfg.hitstun_drag_scale if fighter.hitstun_timer > 0.0 else 1.0
                )
                damp = math.exp(-drag * sub_dt)
                fighter.vx *= damp
                fighter.vy *= damp

            if fighter.dash_timer <= 0.0 and fighter.hitstun_timer <= 0.0:
                max_spd = fighter.max_speed * (0.65 if fighter.chill_timer > 0.0 else 1.0)
                if fighter.avatar_state_timer > 0.0:
                    max_spd *= 1.10
                spd = math.hypot(fighter.vx, fighter.vy)
                if spd > max_spd:
                    scale = max_spd / spd
                    fighter.vx *= scale
                    fighter.vy *= scale

            fighter.x += fighter.vx * sub_dt
            fighter.y += fighter.vy * sub_dt

        # Fighter-fighter and fighter-wall collisions
        _resolve_fighter_fighter_collision(state.fighters[0], state.fighters[1], cfg)
        for wall in state.walls:
            wall.ttl -= sub_dt
            for fighter in state.fighters:
                _resolve_fighter_wall_collision(fighter, wall, cfg)
        state.walls = [w for w in state.walls if w.ttl > 0.0 and w.hp > 0.0]

        # Move hazards & apply effects
        for haz in state.hazards:
            haz.ttl -= sub_dt
            haz.x += haz.vx * sub_dt
            haz.y += haz.vy * sub_dt
            for fighter in state.fighters:
                if fighter.fighter_id == haz.owner_id or not fighter.alive:
                    continue
                dx = fighter.x - haz.x
                dy = fighter.y - haz.y
                dist = math.hypot(dx, dy)
                if dist <= haz.radius + cfg.fighter_radius:
                    if haz.dps > 0.0:
                        dmg = haz.dps * sub_dt
                        fighter.hp = max(0.0, fighter.hp - dmg)
                        events.append(
                            CombatEvent(
                                "hazard_dot",
                                haz.owner_id,
                                fighter.fighter_id,
                                fighter.x,
                                fighter.y,
                                dmg,
                            )
                        )
                    if haz.kind == "tornado" and dist > 1e-5:
                        # Pull inward slightly + strong tangential swirl + outward hurl
                        rx, ry = dx / dist, dy / dist
                        tx, ty = -ry, rx
                        fighter.vx += (
                            (-rx * haz.pull_strength * 0.35 + tx * haz.swirl_strength)
                            * sub_dt
                            / fighter.mass
                        )
                        fighter.vy += (
                            (-ry * haz.pull_strength * 0.35 + ty * haz.swirl_strength)
                            * sub_dt
                            / fighter.mass
                        )
        state.hazards = [h for h in state.hazards if h.ttl > 0.0]

        # Move projectiles & check Tornado/Vortex/Wall/Clash/Fighter interactions
        for proj in state.projectiles:
            proj.ttl -= sub_dt
            proj.x += proj.vx * sub_dt
            proj.y += proj.vy * sub_dt

        # Hazard-projectile interactions (Tornado deflects enemy projectiles)
        for haz in state.hazards:
            if not haz.deflects_projectiles:
                continue
            for proj in state.projectiles:
                if proj.ttl <= 0.0 or proj.owner_id == haz.owner_id:
                    continue
                if math.hypot(proj.x - haz.x, proj.y - haz.y) <= haz.radius + proj.radius:
                    proj.owner_id = haz.owner_id
                    proj.vx = -proj.vx * 0.85 + haz.vx * 0.5
                    proj.vy = -proj.vy * 0.85 + haz.vy * 0.5
                    events.append(
                        CombatEvent("deflect", haz.owner_id, proj.owner_id, proj.x, proj.y, 1.0)
                    )

        # Water Vortex shield interception
        for fighter in state.fighters:
            if fighter.vortex_timer <= 0.0 or not fighter.alive:
                continue
            shield_r = 1.35
            for proj in state.projectiles:
                if proj.ttl <= 0.0 or proj.owner_id == fighter.fighter_id:
                    continue
                if math.hypot(proj.x - fighter.x, proj.y - fighter.y) <= shield_r + proj.radius:
                    if proj.hp <= 15.0:
                        proj.ttl = 0.0
                        events.append(
                            CombatEvent(
                                "shield_block",
                                fighter.fighter_id,
                                proj.owner_id,
                                proj.x,
                                proj.y,
                                proj.damage,
                            )
                        )

        # Projectile vs Projectile clashes
        n_proj = len(state.projectiles)
        for i in range(n_proj):
            pi = state.projectiles[i]
            if pi.ttl <= 0.0:
                continue
            for j in range(i + 1, n_proj):
                pj = state.projectiles[j]
                if pj.ttl <= 0.0 or pi.owner_id == pj.owner_id:
                    continue
                if math.hypot(pi.x - pj.x, pi.y - pj.y) <= pi.radius + pj.radius:
                    # Air Gust deflects non-boulder projectiles
                    if pi.deflects_projectiles and pj.kind != "boulder":
                        pj.owner_id = pi.owner_id
                        pj.vx = -pj.vx * 1.05
                        pj.vy = -pj.vy * 1.05
                        pi.ttl = 0.0
                        events.append(
                            CombatEvent("deflect", pi.owner_id, pj.owner_id, pj.x, pj.y, 1.0)
                        )
                        break
                    if pj.deflects_projectiles and pi.kind != "boulder":
                        pi.owner_id = pj.owner_id
                        pi.vx = -pi.vx * 1.05
                        pi.vy = -pi.vy * 1.05
                        pj.ttl = 0.0
                        events.append(
                            CombatEvent("deflect", pj.owner_id, pi.owner_id, pi.x, pi.y, 1.0)
                        )
                        continue

                    # Standard HP clash (e.g. Water Whip vs Fireball; Boulder crushes smaller)
                    dmg_i = pi.hp
                    dmg_j = pj.hp
                    pi.hp -= dmg_j
                    pj.hp -= dmg_i
                    if pi.hp <= 0.0:
                        pi.ttl = 0.0
                    else:
                        ratio = max(0.45, pi.hp / pi.max_hp)
                        spd_cur = math.hypot(pi.vx, pi.vy)
                        if spd_cur > 1e-6:
                            base_spd = 10.5 if pi.kind == "boulder" else spd_cur
                            new_spd = base_spd * ratio
                            pi.vx = (pi.vx / spd_cur) * new_spd
                            pi.vy = (pi.vy / spd_cur) * new_spd
                    if pj.hp <= 0.0:
                        pj.ttl = 0.0
                    else:
                        ratio = max(0.45, pj.hp / pj.max_hp)
                        spd_cur = math.hypot(pj.vx, pj.vy)
                        if spd_cur > 1e-6:
                            base_spd = 10.5 if pj.kind == "boulder" else spd_cur
                            new_spd = base_spd * ratio
                            pj.vx = (pj.vx / spd_cur) * new_spd
                            pj.vy = (pj.vy / spd_cur) * new_spd
                    events.append(
                        CombatEvent(
                            "clash",
                            pi.owner_id,
                            pj.owner_id,
                            0.5 * (pi.x + pj.x),
                            0.5 * (pi.y + pj.y),
                            1.0,
                        )
                    )
                    if pi.ttl <= 0.0:
                        break

        # Projectile vs Earth Wall
        for proj in state.projectiles:
            if proj.ttl <= 0.0:
                continue
            for wall in state.walls:
                if wall.hp <= 0.0 or wall.ttl <= 0.0:
                    continue
                if proj.owner_id == wall.owner_id:
                    continue
                ax = wall.x - wall.tx * wall.half_length
                ay = wall.y - wall.ty * wall.half_length
                bx = wall.x + wall.tx * wall.half_length
                by = wall.y + wall.ty * wall.half_length
                dist, _, _ = _point_to_segment(proj.x, proj.y, ax, ay, bx, by)
                if dist <= proj.radius + wall.thickness:
                    wall.hp -= proj.damage
                    proj.ttl = 0.0
                    events.append(
                        CombatEvent(
                            "wall_block", wall.owner_id, proj.owner_id, proj.x, proj.y, proj.damage
                        )
                    )
                    break
        state.walls = [w for w in state.walls if w.ttl > 0.0 and w.hp > 0.0]

        # Projectile vs Fighter
        for proj in state.projectiles:
            if proj.ttl <= 0.0:
                continue
            target = state.fighters[1 - proj.owner_id]
            if not target.alive:
                continue
            if math.hypot(proj.x - target.x, proj.y - target.y) <= proj.radius + cfg.fighter_radius:
                _apply_damage_and_knockback(
                    target,
                    proj.owner_id,
                    proj.damage,
                    proj.knockback,
                    proj.vx,
                    proj.vy,
                    events,
                    cfg,
                )
                if proj.burn_duration > 0.0:
                    target.burn_timer = max(target.burn_timer, proj.burn_duration)
                    target.burn_dps = max(target.burn_dps, proj.burn_dps)
                if proj.chill_duration > 0.0:
                    target.chill_timer = max(target.chill_timer, proj.chill_duration)
                proj.ttl = 0.0
            elif proj.splash_radius > 0.0 and proj.ttl - sub_dt <= 0.0:
                # Fireball splash at end of range if close to target
                dx = target.x - proj.x
                dy = target.y - proj.y
                if math.hypot(dx, dy) <= proj.splash_radius + cfg.fighter_radius:
                    _apply_damage_and_knockback(
                        target,
                        proj.owner_id,
                        proj.damage * 0.55,
                        proj.knockback * 0.65,
                        dx,
                        dy,
                        events,
                        cfg,
                    )
                    target.burn_timer = max(target.burn_timer, proj.burn_duration * 0.5)
                    target.burn_dps = max(target.burn_dps, proj.burn_dps)

        state.projectiles = [
            p
            for p in state.projectiles
            if p.ttl > 0.0 and math.hypot(p.x, p.y) < cfg.arena_radius + 4.0
        ]

        # Ring-out & KO checks
        ringout_flags = [False, False]
        ko_flags = [False, False]
        for idx, fighter in enumerate(state.fighters):
            dist_center = math.hypot(fighter.x, fighter.y)
            if dist_center > state.current_radius:
                fighter.outside_timer += sub_dt
            else:
                fighter.outside_timer = 0.0

            if fighter.outside_timer >= cfg.ringout_grace:
                ringout_flags[idx] = True
                fighter.alive = False
                events.append(CombatEvent("ringout", 1 - idx, idx, fighter.x, fighter.y, 1.0))
            elif fighter.hp <= 0.0:
                ko_flags[idx] = True
                fighter.alive = False
                events.append(CombatEvent("ko", 1 - idx, idx, fighter.x, fighter.y, 1.0))

        dead0 = ringout_flags[0] or ko_flags[0]
        dead1 = ringout_flags[1] or ko_flags[1]
        if dead0 and dead1:
            state.winner = -1
            state.win_reason = "double_ko"
            break
        if dead0:
            state.winner = 1
            state.win_reason = "ringout" if ringout_flags[0] else "ko"
            break
        if dead1:
            state.winner = 0
            state.win_reason = "ringout" if ringout_flags[1] else "ko"
            break

    state.step_count += 1
    if state.winner is None and state.step_count >= cfg.max_steps:
        state.winner = -1
        state.win_reason = "timeout"

    return events
