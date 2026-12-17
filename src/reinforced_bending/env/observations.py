"""Fixed-size 88-dimensional egocentric observation builder."""

from __future__ import annotations

import math

import numpy as np

from reinforced_bending.config import ArenaConfig
from reinforced_bending.env.elements import Element
from reinforced_bending.env.physics import ArenaState

OBS_DIM = 88


def _clamp(v: float, lo: float = -5.0, hi: float = 5.0) -> float:
    return lo if v < lo else (hi if v > hi else v)


def build_observation(state: ArenaState, fighter_idx: int, cfg: ArenaConfig) -> np.ndarray:
    """Build an 88-dim float32 observation vector from fighter_idx's perspective.

    Layout (total = 88 floats):
      [0:17]   Self kinematic & resource state (17)
      [17:22]  Self active element one-hot (4) + is_avatar flag (1)
      [22:37]  Opponent relative state (15)
      [37:42]  Opponent active element one-hot (4) + opp is_avatar (1)
      [42:46]  Match context (4)
      [46:70]  Nearest 4 active projectiles x 6 features (24)
      [70:80]  Nearest 2 Earth Walls x 5 features (10)
      [80:88]  Nearest 2 Hazard Zones x 4 features (8)
    """
    obs = np.zeros(OBS_DIM, dtype=np.float32)
    me = state.fighters[fighter_idx]
    opp = state.fighters[1 - fighter_idx]

    inv_r = 1.0 / max(1.0, cfg.arena_radius)
    inv_spd = 1.0 / max(1.0, me.max_speed)
    dist_center = math.hypot(me.x, me.y)
    dist_safe_edge = (state.current_radius - dist_center) * inv_r
    if dist_center > 1e-6:
        to_center_x = -me.x / dist_center
        to_center_y = -me.y / dist_center
    else:
        to_center_x, to_center_y = 0.0, 0.0

    # [0:17] Self state
    obs[0] = _clamp(me.x * inv_r)
    obs[1] = _clamp(me.y * inv_r)
    obs[2] = _clamp(dist_safe_edge)
    obs[3] = to_center_x
    obs[4] = to_center_y
    obs[5] = _clamp(me.vx * inv_spd)
    obs[6] = _clamp(me.vy * inv_spd)
    obs[7] = math.cos(me.facing)
    obs[8] = math.sin(me.facing)
    obs[9] = _clamp(me.hp / max(1.0, me.max_hp))
    obs[10] = _clamp(me.chi / max(1.0, me.max_chi))
    obs[11] = _clamp(me.cooldowns[0] / 3.0)
    obs[12] = _clamp(me.cooldowns[1] / 3.0)
    obs[13] = _clamp(me.cooldowns[2] / 3.0)
    obs[14] = _clamp(me.burn_timer / 2.5)
    obs[15] = _clamp(me.chill_timer / 2.5)
    obs[16] = 1.0 if me.vortex_timer > 0.0 else (-1.0 if me.stun_timer > 0.0 else 0.0)

    # [17:22] Self active element one-hot (4) + is_avatar (1)
    obs[17 + int(me.active_element)] = 1.0
    obs[21] = 1.0 if me.element == Element.AVATAR else 0.0

    # [22:37] Opponent relative state
    dx = opp.x - me.x
    dy = opp.y - me.y
    dist_opp = math.hypot(dx, dy)
    ang_to_opp = math.atan2(dy, dx) if dist_opp > 1e-6 else me.facing
    rel_ang = ang_to_opp - me.facing
    opp_center_dist = math.hypot(opp.x, opp.y)
    opp_safe_edge = (state.current_radius - opp_center_dist) * inv_r
    opp_inv_spd = 1.0 / max(1.0, opp.max_speed)

    obs[22] = _clamp(dx * inv_r)
    obs[23] = _clamp(dy * inv_r)
    obs[24] = _clamp(dist_opp * inv_r)
    obs[25] = math.cos(rel_ang)
    obs[26] = math.sin(rel_ang)
    obs[27] = _clamp(opp_safe_edge)
    obs[28] = _clamp(opp.vx * opp_inv_spd)
    obs[29] = _clamp(opp.vy * opp_inv_spd)
    obs[30] = math.cos(opp.facing)
    obs[31] = math.sin(opp.facing)
    obs[32] = _clamp(opp.hp / max(1.0, opp.max_hp))
    obs[33] = _clamp(opp.chi / max(1.0, opp.max_chi))
    obs[34] = 1.0 if opp.vortex_timer > 0.0 else 0.0
    obs[35] = 1.0 if opp.stun_timer > 0.0 else 0.0
    obs[36] = 1.0 if (opp.burn_timer > 0.0 or opp.chill_timer > 0.0) else 0.0

    # [37:42] Opponent active element one-hot (4) + is_avatar (1)
    obs[37 + int(opp.active_element)] = 1.0
    obs[41] = 1.0 if opp.element == Element.AVATAR else 0.0

    # [42:46] Match context
    obs[42] = _clamp(max(0.0, cfg.max_match_time - state.time) / max(1.0, cfg.max_match_time))
    obs[43] = _clamp(state.current_radius * inv_r)
    obs[44] = 1.0 if state.time > cfg.shrink_start_time else 0.0
    obs[45] = 1.0 if me.avatar_state_timer > 0.0 else 0.0

    # [46:70] Nearest 4 projectiles (each 6 floats)
    if state.projectiles:
        sorted_projs = sorted(
            state.projectiles,
            key=lambda p: (p.x - me.x) ** 2 + (p.y - me.y) ** 2,
        )[:4]
        for slot_i, p in enumerate(sorted_projs):
            base = 46 + slot_i * 6
            pdx = p.x - me.x
            pdy = p.y - me.y
            pdist = math.hypot(pdx, pdy)
            closing = 0.0
            if pdist > 1e-6:
                closing = (-(pdx * p.vx + pdy * p.vy) / pdist) / 20.0
            obs[base] = _clamp(pdx * inv_r)
            obs[base + 1] = _clamp(pdy * inv_r)
            obs[base + 2] = _clamp(p.vx / 20.0)
            obs[base + 3] = _clamp(p.vy / 20.0)
            obs[base + 4] = 1.0 if p.owner_id != fighter_idx else -1.0
            obs[base + 5] = _clamp(closing)

    # [70:80] Nearest 2 Earth Walls (each 5 floats)
    if state.walls:
        sorted_walls = sorted(
            state.walls,
            key=lambda w: (w.x - me.x) ** 2 + (w.y - me.y) ** 2,
        )[:2]
        for slot_i, w in enumerate(sorted_walls):
            base = 70 + slot_i * 5
            obs[base] = _clamp((w.x - me.x) * inv_r)
            obs[base + 1] = _clamp((w.y - me.y) * inv_r)
            obs[base + 2] = w.nx
            obs[base + 3] = w.ny
            obs[base + 4] = 1.0 if w.owner_id != fighter_idx else -1.0

    # [80:88] Nearest 2 Hazard Zones (each 4 floats)
    if state.hazards:
        sorted_haz = sorted(
            state.hazards,
            key=lambda h: (h.x - me.x) ** 2 + (h.y - me.y) ** 2,
        )[:2]
        for slot_i, h in enumerate(sorted_haz):
            base = 80 + slot_i * 4
            obs[base] = _clamp((h.x - me.x) * inv_r)
            obs[base + 1] = _clamp((h.y - me.y) * inv_r)
            obs[base + 2] = 1.0 if h.owner_id != fighter_idx else -1.0
            obs[base + 3] = 1.0 if h.kind == "tornado" else 0.0

    return obs
