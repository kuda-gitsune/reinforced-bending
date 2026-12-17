"""Pygame 2D top-down arena renderer with elemental VFX, particles, and HUD."""

from __future__ import annotations

import math
from dataclasses import dataclass

import pygame

from reinforced_bending.config import ArenaConfig
from reinforced_bending.env.elements import BENDER_PROFILES, ELEMENT_NAMES, Element
from reinforced_bending.env.entities import CombatEvent, FighterState
from reinforced_bending.env.physics import ArenaState


@dataclass
class _Particle:
    x: float
    y: float
    vx: float
    vy: float
    radius: float
    ttl: float
    max_ttl: float
    color: tuple[int, int, int]


_EVENT_COLORS: dict[str, tuple[int, int, int]] = {
    "hit": (255, 190, 90),
    "clash": (235, 248, 255),
    "wall_block": (160, 130, 100),
    "wall_shatter": (140, 115, 85),
    "shield_block": (120, 220, 255),
    "deflect": (210, 250, 255),
    "slam": (120, 200, 110),
    "nova": (255, 120, 40),
    "ringout": (70, 190, 255),
    "ko": (255, 80, 80),
    "switch": (255, 235, 130),
    "avatar_state": (255, 245, 160),
}


class ArenaRenderer:
    """Renders ArenaState to a Pygame window or offscreen Surface."""

    def __init__(
        self,
        width: int = 960,
        height: int = 720,
        *,
        headless: bool = False,
        title: str = "Reinforced Bending — AI Elemental Combat",
    ) -> None:
        self.width = width
        self.height = height
        self.headless = headless
        self.particles: list[_Particle] = []

        if not pygame.get_init():
            pygame.init()
        if not pygame.font.get_init():
            pygame.font.init()

        if headless:
            self.screen = pygame.Surface((width, height))
        else:
            self.screen = pygame.display.set_mode((width, height))
            pygame.display.set_caption(title)

        self.font_lg = pygame.font.SysFont("segoeui", 26, bold=True)
        self.font_md = pygame.font.SysFont("segoeui", 18, bold=True)
        self.font_sm = pygame.font.SysFont("segoeui", 14)

        self.cx = width // 2
        self.cy = height // 2 + 26
        self.scale = min(width, height - 90) / 24.5

    def world_to_screen(self, wx: float, wy: float) -> tuple[int, int]:
        """Convert arena meters (x, y) to screen pixel coordinates."""
        return int(self.cx + wx * self.scale), int(self.cy - wy * self.scale)

    def screen_to_world(self, sx: int, sy: int) -> tuple[float, float]:
        """Convert screen pixel coordinates back to arena meters."""
        return (sx - self.cx) / self.scale, (self.cy - sy) / self.scale

    def ingest_events(self, events: list[CombatEvent]) -> None:
        """Spawn visual particles from combat events."""
        for idx, ev in enumerate(events):
            col = _EVENT_COLORS.get(ev.kind, (220, 220, 220))
            count = 10 if ev.kind in ("ko", "ringout", "slam", "nova", "avatar_state") else 5
            for k in range(count):
                ang = (2.0 * math.pi * k / count) + idx * 0.4
                spd = 2.2 + (k % 3) * 1.1
                self.particles.append(
                    _Particle(
                        x=ev.x,
                        y=ev.y,
                        vx=math.cos(ang) * spd,
                        vy=math.sin(ang) * spd,
                        radius=0.14 if ev.kind != "clash" else 0.20,
                        ttl=0.35,
                        max_ttl=0.35,
                        color=col,
                    )
                )

    def _update_particles(self, dt: float) -> None:
        alive: list[_Particle] = []
        for p in self.particles:
            p.ttl -= dt
            if p.ttl > 0.0:
                p.x += p.vx * dt
                p.y += p.vy * dt
                alive.append(p)
        self.particles = alive

    def render(
        self,
        state: ArenaState,
        cfg: ArenaConfig,
        *,
        events: list[CombatEvent] | None = None,
        banner: str = "",
        flip_display: bool = True,
    ) -> pygame.Surface:
        """Draw full frame onto self.screen and optionally update the display."""
        if events:
            self.ingest_events(events)
        self._update_particles(cfg.decision_dt)

        surf = self.screen
        surf.fill((11, 17, 26))  # Deep abyss water

        # Concentric abyss rings
        for ring_r in (13.0, 11.4):
            px_r = int(ring_r * self.scale)
            pygame.draw.circle(surf, (18, 30, 46), (self.cx, self.cy), px_r, 2)

        # Base outer stone platform outline (dim) & active safe arena platform
        base_px = int(cfg.arena_radius * self.scale)
        pygame.draw.circle(surf, (22, 32, 44), (self.cx, self.cy), base_px)
        pygame.draw.circle(surf, (45, 62, 82), (self.cx, self.cy), base_px, 2)

        cur_px = max(12, int(state.current_radius * self.scale))
        pygame.draw.circle(surf, (36, 44, 56), (self.cx, self.cy), cur_px)
        pygame.draw.circle(surf, (44, 53, 66), (self.cx, self.cy), max(8, int(cur_px * 0.55)), 1)

        # Center elemental emblem
        pygame.draw.circle(surf, (56, 68, 84), (self.cx, self.cy), int(0.9 * self.scale), 2)

        # Safe boundary ring (cyan normal -> pulsing crimson during Sudden Death)
        is_sd = state.time > cfg.shrink_start_time
        if is_sd:
            pulse = int(170 + 80 * abs(math.sin(state.time * 6.0)))
            ring_col = (pulse, 55, 65)
            ring_w = 4
        else:
            ring_col = (72, 165, 220)
            ring_w = 3
        pygame.draw.circle(surf, ring_col, (self.cx, self.cy), cur_px, ring_w)

        # Hazard zones
        for haz in state.hazards:
            hx, hy = self.world_to_screen(haz.x, haz.y)
            hr = max(6, int(haz.radius * self.scale))
            overlay = pygame.Surface((hr * 2 + 4, hr * 2 + 4), pygame.SRCALPHA)
            if haz.kind == "fire_trail":
                alpha = int(min(180, 70 + 110 * (haz.ttl / 2.5)))
                pygame.draw.circle(overlay, (255, 95, 25, alpha), (hr + 2, hr + 2), hr)
                pygame.draw.circle(
                    overlay, (255, 210, 80, alpha), (hr + 2, hr + 2), max(3, hr // 2)
                )
            else:  # tornado
                alpha = int(min(170, 60 + 110 * (haz.ttl / 2.6)))
                pygame.draw.circle(overlay, (175, 240, 250, alpha // 2), (hr + 2, hr + 2), hr)
                for arm in range(3):
                    ang = state.time * 8.0 + arm * (2.0 * math.pi / 3.0)
                    ex = int(hr + 2 + math.cos(ang) * hr * 0.85)
                    ey = int(hr + 2 - math.sin(ang) * hr * 0.85)
                    pygame.draw.line(overlay, (235, 252, 255, 210), (hr + 2, hr + 2), (ex, ey), 3)
            surf.blit(overlay, (hx - hr - 2, hy - hr - 2))

        # Earth walls
        for wall in state.walls:
            ax, ay = self.world_to_screen(
                wall.x - wall.tx * wall.half_length, wall.y - wall.ty * wall.half_length
            )
            bx, by = self.world_to_screen(
                wall.x + wall.tx * wall.half_length, wall.y + wall.ty * wall.half_length
            )
            hp_frac = max(0.2, wall.hp / max(1.0, wall.max_hp))
            thickness_px = max(6, int(wall.thickness * 2.0 * self.scale))
            base_col = (int(95 + 45 * hp_frac), int(145 * hp_frac + 40), int(75 * hp_frac + 35))
            pygame.draw.line(surf, (45, 35, 25), (ax, ay), (bx, by), thickness_px + 4)
            pygame.draw.line(surf, base_col, (ax, ay), (bx, by), thickness_px)

        # Projectiles
        for proj in state.projectiles:
            px, py = self.world_to_screen(proj.x, proj.y)
            pr = max(4, int(proj.radius * self.scale))
            prof = BENDER_PROFILES[proj.element]
            if proj.kind == "boulder":
                pygame.draw.circle(surf, (110, 92, 74), (px, py), pr)
                pygame.draw.circle(surf, (150, 185, 130), (px, py), pr, 2)
            elif proj.kind == "air_gust":
                pygame.draw.circle(surf, (220, 250, 255), (px, py), pr, 3)
                pygame.draw.circle(surf, (170, 230, 240), (px, py), max(2, pr // 2), 2)
            else:
                pygame.draw.circle(surf, prof.glow_color, (px, py), pr + 2)
                pygame.draw.circle(surf, prof.primary_color, (px, py), pr)

        # Fighters
        for fighter in state.fighters:
            if not fighter.alive:
                continue
            self._draw_fighter(surf, fighter, state.time, cfg)

        # Particles
        for p in self.particles:
            px, py = self.world_to_screen(p.x, p.y)
            pr = max(2, int(p.radius * self.scale * (p.ttl / p.max_ttl)))
            pygame.draw.circle(surf, p.color, (px, py), pr)

        # Top HUD
        self._draw_hud(surf, state, cfg, banner)

        if not self.headless and flip_display:
            pygame.display.flip()
        return surf

    def _draw_fighter(
        self,
        surf: pygame.Surface,
        fighter: FighterState,
        sim_time: float,
        cfg: ArenaConfig,
    ) -> None:
        fx, fy = self.world_to_screen(fighter.x, fighter.y)
        fr = max(10, int(cfg.fighter_radius * self.scale))
        prof = BENDER_PROFILES[fighter.element]
        active_prof = BENDER_PROFILES[fighter.active_element]

        # Avatar State glowing ring
        if fighter.avatar_state_timer > 0.0:
            pulse_r = fr + int(8 + 4 * math.sin(sim_time * 12.0))
            pygame.draw.circle(surf, (255, 240, 120), (fx, fy), pulse_r, 3)

        # Water Vortex translucent shield
        if fighter.vortex_timer > 0.0:
            vr = int(1.35 * self.scale)
            vsurf = pygame.Surface((vr * 2 + 4, vr * 2 + 4), pygame.SRCALPHA)
            pygame.draw.circle(vsurf, (60, 190, 255, 75), (vr + 2, vr + 2), vr)
            pygame.draw.circle(vsurf, (170, 235, 255, 210), (vr + 2, vr + 2), vr, 3)
            surf.blit(vsurf, (fx - vr - 2, fy - vr - 2))

        # Body & outline
        pygame.draw.circle(surf, (15, 20, 28), (fx, fy), fr + 3)
        body_col = (
            active_prof.primary_color if fighter.element == Element.AVATAR else prof.primary_color
        )
        pygame.draw.circle(surf, body_col, (fx, fy), fr)
        pygame.draw.circle(surf, prof.secondary_color, (fx, fy), fr, 3)

        # Status indicators
        if fighter.burn_timer > 0.0:
            pygame.draw.circle(surf, (255, 110, 30), (fx, fy), fr + 5, 2)
        if fighter.chill_timer > 0.0:
            pygame.draw.circle(surf, (140, 230, 255), (fx, fy), fr + 5, 2)
        if fighter.stun_timer > 0.0:
            pygame.draw.circle(surf, (255, 235, 60), (fx, fy), fr + 7, 2)

        # Facing pointer
        aim_x = fx + int(math.cos(fighter.facing) * (fr + 8))
        aim_y = fy - int(math.sin(fighter.facing) * (fr + 8))
        pygame.draw.line(surf, (250, 250, 255), (fx, fy), (aim_x, aim_y), 3)
        pygame.draw.circle(surf, (255, 255, 255), (aim_x, aim_y), 4)

        # Ango orbiting 4-element mini-orbs
        if fighter.element == Element.AVATAR:
            orb_colors = [
                (41, 182, 246),
                (102, 187, 106),
                (255, 87, 34),
                (224, 247, 250),
            ]
            for idx, ocol in enumerate(orb_colors):
                ang = sim_time * 3.5 + idx * (math.pi * 0.5)
                ox = fx + int(math.cos(ang) * (fr + 11))
                oy = fy - int(math.sin(ang) * (fr + 11))
                rad = 5 if idx == int(fighter.active_element) else 3
                pygame.draw.circle(surf, ocol, (ox, oy), rad)

        # Name tag
        tag = self.font_sm.render(prof.fighter_name, True, (235, 242, 250))
        surf.blit(tag, (fx - tag.get_width() // 2, fy + fr + 6))

    def _draw_hud(
        self,
        surf: pygame.Surface,
        state: ArenaState,
        cfg: ArenaConfig,
        banner: str,
    ) -> None:
        pygame.draw.rect(surf, (15, 22, 33), pygame.Rect(0, 0, self.width, 78))
        pygame.draw.line(surf, (45, 62, 84), (0, 78), (self.width, 78), 2)

        for idx, fighter in enumerate(state.fighters):
            prof = BENDER_PROFILES[fighter.element]
            active_name = ELEMENT_NAMES[fighter.active_element].upper()
            x_left = 20 if idx == 0 else self.width - 330
            bar_w = 310

            # Label
            label_str = f"{prof.fighter_name} [{active_name}]"
            if fighter.avatar_state_timer > 0.0:
                label_str += " ★"
            lbl = self.font_md.render(label_str, True, prof.primary_color)
            surf.blit(lbl, (x_left, 8))

            # HP Bar
            hp_frac = max(0.0, min(1.0, fighter.hp / max(1.0, fighter.max_hp)))
            pygame.draw.rect(
                surf, (35, 42, 54), pygame.Rect(x_left, 32, bar_w, 16), border_radius=4
            )
            pygame.draw.rect(
                surf,
                prof.primary_color,
                pygame.Rect(x_left, 32, int(bar_w * hp_frac), 16),
                border_radius=4,
            )
            hp_txt = self.font_sm.render(
                f"{fighter.hp:.0f}/{fighter.max_hp:.0f} HP", True, (245, 248, 252)
            )
            surf.blit(hp_txt, (x_left + 8, 31))

            # Chi Bar
            chi_frac = max(0.0, min(1.0, fighter.chi / max(1.0, fighter.max_chi)))
            pygame.draw.rect(surf, (30, 38, 50), pygame.Rect(x_left, 52, bar_w, 9), border_radius=3)
            pygame.draw.rect(
                surf,
                (95, 215, 255),
                pygame.Rect(x_left, 52, int(bar_w * chi_frac), 9),
                border_radius=3,
            )

            # 3 Cooldown pips
            for slot in range(3):
                ready = fighter.cooldowns[slot] <= 0.0
                pip_col = (120, 240, 160) if ready else (90, 100, 115)
                px = x_left + slot * 22
                pygame.draw.circle(surf, pip_col, (px + 6, 69), 5)

        # Center timer + Sudden Death badge
        rem = max(0.0, cfg.max_match_time - state.time)
        is_sd = state.time > cfg.shrink_start_time
        timer_col = (255, 105, 105) if is_sd else (240, 245, 250)
        timer_txt = self.font_lg.render(f"{rem:04.1f}s", True, timer_col)
        surf.blit(timer_txt, (self.width // 2 - timer_txt.get_width() // 2, 10))
        sub_str = "SUDDEN DEATH" if is_sd else (banner or "ARENA BENDING")
        sub_txt = self.font_sm.render(sub_str, True, (255, 150, 150) if is_sd else (148, 163, 184))
        surf.blit(sub_txt, (self.width // 2 - sub_txt.get_width() // 2, 44))

        # Victory overlay
        if state.winner is not None:
            overlay = pygame.Surface((self.width, 96), pygame.SRCALPHA)
            overlay.fill((10, 15, 24, 195))
            surf.blit(overlay, (0, self.cy - 48))
            if state.winner in (0, 1):
                w_prof = BENDER_PROFILES[state.fighters[state.winner].element]
                win_msg = f"{w_prof.fighter_name.upper()} WINS BY {state.win_reason.upper()}!"
                col = w_prof.primary_color
            else:
                win_msg = f"DRAW ({state.win_reason.upper()})"
                col = (226, 232, 240)
            msg_surf = self.font_lg.render(win_msg, True, col)
            surf.blit(msg_surf, (self.width // 2 - msg_surf.get_width() // 2, self.cy - 18))
