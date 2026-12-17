"""Mutable entity dataclasses for the 2D bending physics simulation."""

from __future__ import annotations

from dataclasses import dataclass, field

from reinforced_bending.env.elements import Element


@dataclass(slots=True)
class FighterState:
    """Complete dynamic state of one bender in the arena."""

    fighter_id: int
    element: Element
    active_element: Element
    x: float
    y: float
    vx: float
    vy: float
    facing: float
    hp: float
    max_hp: float
    chi: float
    max_chi: float
    max_speed: float
    accel: float
    mass: float
    cooldowns: list[float] = field(default_factory=lambda: [0.0, 0.0, 0.0])
    switch_cooldown: float = 0.0
    vortex_timer: float = 0.0
    dash_timer: float = 0.0
    dash_immune_kb: bool = False
    stun_timer: float = 0.0
    hitstun_timer: float = 0.0
    burn_timer: float = 0.0
    burn_dps: float = 0.0
    chill_timer: float = 0.0
    outside_timer: float = 0.0
    avatar_state_used: bool = False
    avatar_state_timer: float = 0.0
    alive: bool = True


@dataclass(slots=True)
class Projectile:
    """Elemental projectile traveling across the arena."""

    owner_id: int
    element: Element
    kind: str  # "water_whip", "ice_shard", "boulder", "rock_shard", "fireball", "air_gust"
    x: float
    y: float
    vx: float
    vy: float
    radius: float
    damage: float
    knockback: float
    hp: float
    max_hp: float
    ttl: float
    splash_radius: float = 0.0
    burn_duration: float = 0.0
    burn_dps: float = 0.0
    chill_duration: float = 0.0
    deflects_projectiles: bool = False


@dataclass(slots=True)
class EarthWall:
    """Solid capsule barrier raised by Earthbending."""

    owner_id: int
    x: float
    y: float
    nx: float  # unit normal perpendicular to wall surface
    ny: float
    tx: float  # unit tangent along wall segment
    ty: float
    half_length: float
    thickness: float
    hp: float
    max_hp: float
    ttl: float


@dataclass(slots=True)
class HazardZone:
    """Persistent area hazard (Flame Dash trail or traveling Tornado vortex)."""

    owner_id: int
    kind: str  # "fire_trail" | "tornado"
    x: float
    y: float
    vx: float
    vy: float
    radius: float
    ttl: float
    dps: float = 0.0
    pull_strength: float = 0.0
    swirl_strength: float = 0.0
    deflects_projectiles: bool = False


@dataclass(slots=True)
class CombatEvent:
    """Discrete simulation event emitted for reward calculation and VFX particles."""

    kind: str
    source_id: int
    target_id: int
    x: float
    y: float
    value: float = 0.0
    extra: str = ""
