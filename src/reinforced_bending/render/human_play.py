"""Interactive live Pygame viewer and Human-vs-AI playable arena."""

from __future__ import annotations

import math

import pygame

from reinforced_bending.config import ArenaConfig
from reinforced_bending.env.arena import BendingArenaEnv
from reinforced_bending.env.elements import BENDER_PROFILES, Element, parse_element
from reinforced_bending.render.recorder import PolicyLike, _policy_step
from reinforced_bending.render.renderer import ArenaRenderer


def watch_match(
    policy0: PolicyLike,
    elem0: Element | str,
    policy1: PolicyLike,
    elem1: Element | str,
    *,
    fps: int = 20,
    seed: int = 42,
    deterministic: bool = False,
) -> None:
    """Open an interactive Pygame window and watch two AI benders fight."""
    cfg = ArenaConfig()
    e0 = parse_element(elem0)
    e1 = parse_element(elem1)
    env = BendingArenaEnv(cfg, seed=seed)
    renderer = ArenaRenderer(
        headless=False,
        title=f"Watch: {BENDER_PROFILES[e0].fighter_name} vs {BENDER_PROFILES[e1].fighter_name}",
    )
    clock = pygame.time.Clock()

    (obs0, obs1), info = env.reset(seed=seed, elem0=e0, elem1=e1)
    mask0, mask1 = info["mask0"], info["mask1"]
    done = False
    running = True
    while running:
        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                running = False
            elif event.type == pygame.KEYDOWN:
                if event.key == pygame.K_ESCAPE:
                    running = False
                elif event.key == pygame.K_r:
                    seed += 1
                    (obs0, obs1), info = env.reset(seed=seed, elem0=e0, elem1=e1)
                    mask0, mask1 = info["mask0"], info["mask1"]
                    renderer.particles.clear()
                    done = False

        events = []
        if not done:
            a0 = _policy_step(policy0, obs0, mask0, deterministic=deterministic)
            a1 = _policy_step(policy1, obs1, mask1, deterministic=deterministic)
            (obs0, obs1), _, term, trunc, step_info = env.step(a0, a1)
            mask0, mask1 = step_info["mask0"], info["mask1"]
            events = step_info["events"]
            done = term or trunc

        assert env.state is not None
        renderer.render(
            env.state,
            cfg,
            events=events,
            banner="PRESS [R] REMATCH  |  [ESC] QUIT",
            flip_display=True,
        )
        clock.tick(fps)

    pygame.quit()


def play_human_vs_ai(
    human_elem: Element | str,
    opponent: PolicyLike,
    opp_elem: Element | str,
    *,
    fps: int = 20,
    seed: int = 42,
) -> None:
    """Play live with WASD + Mouse + Space + Q against any AI bender."""
    cfg = ArenaConfig()
    e0 = parse_element(human_elem)
    e1 = parse_element(opp_elem)
    env = BendingArenaEnv(cfg, seed=seed)
    p0_name = BENDER_PROFILES[e0].fighter_name
    p1_name = BENDER_PROFILES[e1].fighter_name
    renderer = ArenaRenderer(
        headless=False,
        title=f"Play: {p0_name} (You) vs {p1_name} (AI)",
    )
    clock = pygame.time.Clock()

    (obs0, obs1), info = env.reset(seed=seed, elem0=e0, elem1=e1)
    mask0, mask1 = info["mask0"], info["mask1"]
    done = False
    running = True
    queued_slot = 0

    while running:
        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                running = False
            elif event.type == pygame.KEYDOWN:
                if event.key == pygame.K_ESCAPE:
                    running = False
                elif event.key == pygame.K_r:
                    seed += 1
                    (obs0, obs1), info = env.reset(seed=seed, elem0=e0, elem1=e1)
                    mask0, mask1 = info["mask0"], info["mask1"]
                    renderer.particles.clear()
                    done = False
                    queued_slot = 0
                elif event.key == pygame.K_SPACE:
                    queued_slot = 2
                elif event.key == pygame.K_q:
                    queued_slot = 4
                elif event.key == pygame.K_1:
                    queued_slot = 1
                elif event.key == pygame.K_2:
                    queued_slot = 2
                elif event.key == pygame.K_3:
                    queued_slot = 3
            elif event.type == pygame.MOUSEBUTTONDOWN:
                if event.button == 1:
                    queued_slot = 1
                elif event.button == 3:
                    queued_slot = 3

        events = []
        if not done:
            assert env.state is not None
            keys = pygame.key.get_pressed()
            mx = (1.0 if keys[pygame.K_d] else 0.0) - (1.0 if keys[pygame.K_a] else 0.0)
            my = (1.0 if keys[pygame.K_w] else 0.0) - (1.0 if keys[pygame.K_s] else 0.0)

            sx, sy = pygame.mouse.get_pos()
            wx, wy = renderer.screen_to_world(sx, sy)
            me = env.state.fighters[0]
            adx = wx - me.x
            ady = wy - me.y
            anorm = max(1e-6, math.hypot(adx, ady))
            ax, ay = adx / anorm, ady / anorm

            slot = queued_slot if (0 <= queued_slot < 5 and mask0[queued_slot]) else 0
            queued_slot = 0

            a0 = (mx, my, ax, ay, slot)
            a1 = _policy_step(opponent, obs1, mask1, deterministic=False)
            (obs0, obs1), _, term, trunc, step_info = env.step(a0, a1)
            mask0, mask1 = step_info["mask0"], info["mask1"]
            events = step_info["events"]
            done = term or trunc

        assert env.state is not None
        renderer.render(
            env.state,
            cfg,
            events=events,
            banner="WASD Move | LMB/RMB/Space Abilities | Q Switch | R Reset",
            flip_display=True,
        )
        clock.tick(fps)

    pygame.quit()
