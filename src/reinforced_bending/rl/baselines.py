"""Scripted heuristic baseline bots for curriculum warmup and objective evaluation."""

from __future__ import annotations

import numpy as np


class BaseHeuristicBot:
    """Common interface for scripted policies operating on batched observations."""

    name: str = "bot"

    def __init__(self, seed: int = 0) -> None:
        self.rng = np.random.default_rng(seed)

    def select_action(self, obs: np.ndarray, mask: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Return (cont_actions[N,4], disc_actions[N]) from batched obs[N,88] & mask[N,5]."""
        raise NotImplementedError


class RandomBot(BaseHeuristicBot):
    """Uniformly samples smooth movement and valid abilities."""

    name = "random"

    def select_action(self, obs: np.ndarray, mask: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        n = obs.shape[0]
        cont = self.rng.uniform(-1.0, 1.0, size=(n, 4)).astype(np.float32)
        disc = np.zeros(n, dtype=np.int64)
        for i in range(n):
            valid = np.flatnonzero(mask[i])
            if len(valid) > 1 and self.rng.random() < 0.25:
                disc[i] = int(self.rng.choice(valid[1:]))
        return cont, disc


class ChaserBot(BaseHeuristicBot):
    """Moves toward opponent, avoids edge, aims at opponent, and casts attacks on cooldown."""

    name = "chaser"

    def select_action(self, obs: np.ndarray, mask: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        n = obs.shape[0]
        cont = np.zeros((n, 4), dtype=np.float32)
        disc = np.zeros(n, dtype=np.int64)

        for i in range(n):
            dist_edge = float(obs[i, 2])
            to_cx, to_cy = float(obs[i, 3]), float(obs[i, 4])
            dx, dy = float(obs[i, 22]), float(obs[i, 23])
            dist_opp = float(obs[i, 24])

            # Aim directly at opponent
            aim_norm = max(1e-6, float(np.hypot(dx, dy)))
            ax, ay = dx / aim_norm, dy / aim_norm
            cont[i, 2] = ax
            cont[i, 3] = ay

            # Stay on platform if close to edge; otherwise close distance to ~0.35 arena radii
            if dist_edge < 0.22:
                mx, my = to_cx, to_cy
            elif dist_opp > 0.35:
                mx, my = ax, ay
            else:
                mx, my = -ay * 0.5, ax * 0.5

            cont[i, 0] = np.clip(mx, -1.0, 1.0)
            cont[i, 1] = np.clip(my, -1.0, 1.0)

            # Prefer Slot 1 / Slot 3 attacks when aimed
            if mask[i, 3] and dist_opp < 0.55 and self.rng.random() < 0.45:
                disc[i] = 3
            elif mask[i, 1] and self.rng.random() < 0.65:
                disc[i] = 1
            elif mask[i, 2] and dist_edge < 0.25:
                disc[i] = 2
            elif mask[i, 4] and self.rng.random() < 0.08:
                disc[i] = 4

        return cont, disc


class TacticalBot(BaseHeuristicBot):
    """Strafes, retreats from edges, dodges incoming projectiles, and times abilities."""

    name = "tactical"

    def __init__(self, seed: int = 0) -> None:
        super().__init__(seed)
        self._strafe_sign = 1.0

    def select_action(self, obs: np.ndarray, mask: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        n = obs.shape[0]
        cont = np.zeros((n, 4), dtype=np.float32)
        disc = np.zeros(n, dtype=np.int64)
        if self.rng.random() < 0.04:
            self._strafe_sign *= -1.0

        for i in range(n):
            dist_edge = float(obs[i, 2])
            to_cx, to_cy = float(obs[i, 3]), float(obs[i, 4])
            dx, dy = float(obs[i, 22]), float(obs[i, 23])
            dist_opp = float(obs[i, 24])
            opp_edge = float(obs[i, 27])
            opp_vx, opp_vy = float(obs[i, 28]), float(obs[i, 29])

            # Slight lead aim based on opponent velocity
            lead_x = dx + opp_vx * 0.12
            lead_y = dy + opp_vy * 0.12
            aim_norm = max(1e-6, float(np.hypot(lead_x, lead_y)))
            ax, ay = lead_x / aim_norm, lead_y / aim_norm
            cont[i, 2] = ax
            cont[i, 3] = ay

            # Movement blend: edge safety + optimal spacing + strafe + projectile dodge
            mx, my = 0.0, 0.0
            if dist_edge < 0.28:
                mx += to_cx * 1.4
                my += to_cy * 1.4

            # Desired spacing ~ 0.35..0.55 arena radii
            opp_norm = max(1e-6, float(np.hypot(dx, dy)))
            ux, uy = dx / opp_norm, dy / opp_norm
            if dist_opp > 0.55:
                mx += ux * 0.85
                my += uy * 0.85
            elif dist_opp < 0.25:
                mx -= ux * 0.6
                my -= uy * 0.6

            # Perpendicular strafe
            mx += -uy * 0.65 * self._strafe_sign
            my += ux * 0.65 * self._strafe_sign

            # Dodge nearest incoming enemy projectile (obs[i, 46:52])
            p_is_enemy = float(obs[i, 50])
            p_closing = float(obs[i, 51])
            p_dist = float(np.hypot(obs[i, 46], obs[i, 47]))
            if p_is_enemy > 0.5 and p_closing > 0.1 and p_dist < 0.45:
                pvx, pvy = float(obs[i, 48]), float(obs[i, 49])
                p_spd = max(1e-6, float(np.hypot(pvx, pvy)))
                dodge_x, dodge_y = -pvy / p_spd, pvx / p_spd
                if dodge_x * to_cx + dodge_y * to_cy < 0.0:
                    dodge_x, dodge_y = -dodge_x, -dodge_y
                mx += dodge_x * 1.3
                my += dodge_y * 1.3

            mv_norm = max(1e-6, float(np.hypot(mx, my)))
            cont[i, 0] = np.clip(mx / mv_norm, -1.0, 1.0)
            cont[i, 1] = np.clip(my / mv_norm, -1.0, 1.0)

            # Ability selection
            is_avatar = float(obs[i, 21]) > 0.5
            threat_close = p_is_enemy > 0.5 and p_closing > 0.15 and p_dist < 0.26
            if threat_close and mask[i, 2]:
                disc[i] = 2  # Defensive vortex / wall / dash
            elif mask[i, 3] and (dist_opp < 0.42 or opp_edge < 0.25):
                disc[i] = 3
            elif mask[i, 1] and dist_opp < 0.90 and self.rng.random() < 0.7:
                disc[i] = 1
            elif mask[i, 2] and dist_edge < 0.20:
                disc[i] = 2
            elif is_avatar and mask[i, 4] and self.rng.random() < 0.08:
                disc[i] = 4

        return cont, disc


def make_bot(name: str, seed: int = 0) -> BaseHeuristicBot:
    """Factory for heuristic bots ('random', 'chaser', 'tactical')."""
    key = name.strip().lower()
    if key == "random":
        return RandomBot(seed=seed)
    if key == "chaser":
        return ChaserBot(seed=seed)
    if key == "tactical":
        return TacticalBot(seed=seed)
    raise ValueError(f"Unknown bot '{name}'. Choose from: random, chaser, tactical.")
