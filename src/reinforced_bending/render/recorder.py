"""Headless animated GIF match recorder and milestone comparison recorder."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pygame
import torch
from PIL import Image

from reinforced_bending.config import ArenaConfig
from reinforced_bending.env.arena import BendingArenaEnv
from reinforced_bending.env.elements import BENDER_PROFILES, Element, parse_element
from reinforced_bending.render.renderer import ArenaRenderer
from reinforced_bending.rl.baselines import BaseHeuristicBot, make_bot
from reinforced_bending.rl.network import ActorCritic, load_checkpoint

PolicyLike = ActorCritic | BaseHeuristicBot


def load_policy_or_bot(spec: str | Path, device: str | torch.device = "cpu") -> PolicyLike:
    """Load an ActorCritic checkpoint path or instantiate a named heuristic bot."""
    s = str(spec).strip()
    if s.lower() in ("random", "chaser", "tactical"):
        return make_bot(s.lower())
    model, _ = load_checkpoint(s, device=device)
    return model


def _policy_step(
    policy: PolicyLike,
    obs: np.ndarray,
    mask: np.ndarray,
    deterministic: bool = False,
) -> tuple[float, float, float, float, int]:
    if isinstance(policy, BaseHeuristicBot):
        c, d = policy.select_action(obs[None, :], mask[None, :])
        return (float(c[0, 0]), float(c[0, 1]), float(c[0, 2]), float(c[0, 3]), int(d[0]))
    device = next(policy.parameters()).device
    with torch.no_grad():
        t_o = torch.from_numpy(obs).unsqueeze(0).to(device)
        t_m = torch.from_numpy(mask).unsqueeze(0).to(device)
        _, env_c, d, _, _, _ = policy.get_action_and_value(t_o, t_m, deterministic=deterministic)
    c = env_c[0].cpu().numpy()
    return (float(c[0]), float(c[1]), float(c[2]), float(c[3]), int(d[0]))


def _surface_to_pil(surface: pygame.Surface) -> Image.Image:
    raw = pygame.image.tobytes(surface, "RGB")
    return Image.frombytes("RGB", surface.get_size(), raw)


def record_match_gif(
    policy0: PolicyLike,
    elem0: Element | str,
    policy1: PolicyLike,
    elem1: Element | str,
    out_path: str | Path,
    *,
    arena_cfg: ArenaConfig | None = None,
    seed: int = 42,
    deterministic: bool = False,
    banner: str = "",
    frame_stride: int = 2,
    width: int = 720,
    height: int = 540,
) -> Path:
    """Simulate a match headlessly and save an animated GIF replay."""
    cfg = arena_cfg or ArenaConfig()
    e0 = parse_element(elem0)
    e1 = parse_element(elem1)
    env = BendingArenaEnv(cfg, seed=seed)
    renderer = ArenaRenderer(width=width, height=height, headless=True)

    (obs0, obs1), info = env.reset(seed=seed, elem0=e0, elem1=e1)
    mask0, mask1 = info["mask0"], info["mask1"]
    frames: list[Image.Image] = []
    assert env.state is not None

    if not banner:
        banner = f"{BENDER_PROFILES[e0].fighter_name} vs {BENDER_PROFILES[e1].fighter_name}"

    surf = renderer.render(env.state, cfg, banner=banner, flip_display=False)
    frames.append(_surface_to_pil(surf))

    done = False
    step_idx = 0
    while not done:
        a0 = _policy_step(policy0, obs0, mask0, deterministic=deterministic)
        a1 = _policy_step(policy1, obs1, mask1, deterministic=deterministic)
        (obs0, obs1), _, term, trunc, step_info = env.step(a0, a1)
        mask0, mask1 = step_info["mask0"], step_info["mask1"]
        done = term or trunc
        step_idx += 1
        if step_idx % frame_stride == 0 or done:
            surf = renderer.render(
                env.state,
                cfg,
                events=step_info["events"],
                banner=banner,
                flip_display=False,
            )
            frames.append(_surface_to_pil(surf))

    # Hold the victory banner for ~1 second at the end
    for _ in range(10):
        frames.append(frames[-1])

    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    duration_ms = int(cfg.decision_dt * frame_stride * 1000)
    frames[0].save(
        out,
        save_all=True,
        append_images=frames[1:],
        duration=duration_ms,
        loop=0,
        optimize=True,
    )
    return out


def record_milestone_comparison_gif(
    untrained_path: str | Path,
    trained_path: str | Path,
    elem: Element | str,
    out_path: str | Path,
    *,
    seed: int = 7,
) -> Path:
    """Create a GIF showing Untrained (0h) followed by Trained Master vs TacticalBot."""
    e = parse_element(elem)
    opp_e = Element.FIRE if e != Element.FIRE else Element.WATER
    p_untrained = load_policy_or_bot(untrained_path)
    p_trained = load_policy_or_bot(trained_path)
    bot = make_bot("tactical", seed=seed + 5)

    cfg = ArenaConfig()
    renderer = ArenaRenderer(width=720, height=540, headless=True)
    frames: list[Image.Image] = []

    for label, pol in (
        ("STAGE 1: UNTRAINED (0 STEPS)", p_untrained),
        ("STAGE 2: TRAINED MASTER", p_trained),
    ):
        env = BendingArenaEnv(cfg, seed=seed)
        (obs0, obs1), info = env.reset(seed=seed, elem0=e, elem1=opp_e)
        mask0, mask1 = info["mask0"], info["mask1"]
        done = False
        step_idx = 0
        max_clip_steps = 240  # up to 12s per clip for crisp comparison GIF
        while not done and step_idx < max_clip_steps:
            a0 = _policy_step(pol, obs0, mask0, deterministic=False)
            a1 = _policy_step(bot, obs1, mask1, deterministic=False)
            (obs0, obs1), _, term, trunc, step_info = env.step(a0, a1)
            mask0, mask1 = step_info["mask0"], step_info["mask1"]
            done = term or trunc
            step_idx += 1
            if step_idx % 2 == 0 or done:
                assert env.state is not None
                surf = renderer.render(
                    env.state,
                    cfg,
                    events=step_info["events"],
                    banner=label,
                    flip_display=False,
                )
                frames.append(_surface_to_pil(surf))
        for _ in range(8):
            frames.append(frames[-1])

    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    frames[0].save(
        out,
        save_all=True,
        append_images=frames[1:],
        duration=100,
        loop=0,
        optimize=True,
    )
    return out
