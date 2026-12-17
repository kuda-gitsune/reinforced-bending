"""Single and vectorized two-player bending arena environments."""

from __future__ import annotations

from typing import Any

import numpy as np

from reinforced_bending.config import ArenaConfig, RewardConfig
from reinforced_bending.env.elements import Element, parse_element
from reinforced_bending.env.observations import OBS_DIM, build_observation
from reinforced_bending.env.physics import (
    ArenaState,
    create_initial_state,
    get_action_mask,
    step_physics,
)
from reinforced_bending.env.rewards import compute_step_rewards, take_snapshot


class BendingArenaEnv:
    """Symmetric 2-agent bending arena environment."""

    def __init__(
        self,
        arena_cfg: ArenaConfig | None = None,
        reward_cfg: RewardConfig | None = None,
        seed: int = 0,
    ) -> None:
        self.arena_cfg = arena_cfg or ArenaConfig()
        self.reward_cfg = reward_cfg or RewardConfig()
        self.rng = np.random.default_rng(seed)
        self.state: ArenaState | None = None
        self.ep_return0 = 0.0
        self.ep_return1 = 0.0

    def reset(
        self,
        *,
        seed: int | None = None,
        elem0: Element | str = Element.WATER,
        elem1: Element | str = Element.FIRE,
    ) -> tuple[tuple[np.ndarray, np.ndarray], dict[str, Any]]:
        """Reset match to symmetric starting positions and return observations + masks."""
        if seed is not None:
            self.rng = np.random.default_rng(seed)
        e0 = parse_element(elem0)
        e1 = parse_element(elem1)
        self.state = create_initial_state(e0, e1, self.arena_cfg, self.rng)
        self.ep_return0 = 0.0
        self.ep_return1 = 0.0
        obs0 = build_observation(self.state, 0, self.arena_cfg)
        obs1 = build_observation(self.state, 1, self.arena_cfg)
        info = {
            "mask0": get_action_mask(self.state.fighters[0]),
            "mask1": get_action_mask(self.state.fighters[1]),
        }
        return (obs0, obs1), info

    def step(
        self,
        action0: tuple[float, float, float, float, int],
        action1: tuple[float, float, float, float, int],
    ) -> tuple[
        tuple[np.ndarray, np.ndarray],
        tuple[float, float],
        bool,
        bool,
        dict[str, Any],
    ]:
        """Advance one decision step and return ((obs0, obs1), (r0, r1), term, trunc, info)."""
        assert self.state is not None, "Call reset() before step()."
        snap = take_snapshot(self.state)
        events = step_physics(self.state, action0, action1, self.arena_cfg)
        r0, r1 = compute_step_rewards(snap, self.state, events, self.reward_cfg, self.arena_cfg)
        self.ep_return0 += r0
        self.ep_return1 += r1

        obs0 = build_observation(self.state, 0, self.arena_cfg)
        obs1 = build_observation(self.state, 1, self.arena_cfg)
        terminated = self.state.winner is not None and self.state.win_reason != "timeout"
        truncated = self.state.winner is not None and self.state.win_reason == "timeout"
        info: dict[str, Any] = {
            "mask0": get_action_mask(self.state.fighters[0]),
            "mask1": get_action_mask(self.state.fighters[1]),
            "winner": self.state.winner,
            "win_reason": self.state.win_reason,
            "events": events,
            "time": self.state.time,
            "ep_return0": self.ep_return0,
            "ep_return1": self.ep_return1,
        }
        return (obs0, obs1), (r0, r1), terminated, truncated, info


class VectorizedArenaEnv:
    """Synchronous vectorized wrapper holding N independent BendingArenaEnv arenas."""

    def __init__(
        self,
        num_envs: int,
        arena_cfg: ArenaConfig | None = None,
        reward_cfg: RewardConfig | None = None,
        seed: int = 0,
    ) -> None:
        self.num_envs = num_envs
        self.arena_cfg = arena_cfg or ArenaConfig()
        self.reward_cfg = reward_cfg or RewardConfig()
        self.envs = [
            BendingArenaEnv(self.arena_cfg, self.reward_cfg, seed=seed + i * 101)
            for i in range(num_envs)
        ]
        self.elem0_list = [Element.WATER] * num_envs
        self.elem1_list = [Element.FIRE] * num_envs
        self.obs0 = np.zeros((num_envs, OBS_DIM), dtype=np.float32)
        self.obs1 = np.zeros((num_envs, OBS_DIM), dtype=np.float32)
        self.mask0 = np.zeros((num_envs, 5), dtype=bool)
        self.mask1 = np.zeros((num_envs, 5), dtype=bool)

    def reset(
        self,
        elem0_list: list[Element] | None = None,
        elem1_list: list[Element] | None = None,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """Reset all sub-environments and return stacked (obs0, obs1, mask0, mask1)."""
        if elem0_list is not None:
            self.elem0_list = list(elem0_list)
        if elem1_list is not None:
            self.elem1_list = list(elem1_list)

        for i, env in enumerate(self.envs):
            (o0, o1), info = env.reset(elem0=self.elem0_list[i], elem1=self.elem1_list[i])
            self.obs0[i] = o0
            self.obs1[i] = o1
            self.mask0[i] = info["mask0"]
            self.mask1[i] = info["mask1"]
        return self.obs0.copy(), self.obs1.copy(), self.mask0.copy(), self.mask1.copy()

    def set_next_matchups(self, elem0_list: list[Element], elem1_list: list[Element]) -> None:
        """Update element pairs used whenever an environment auto-resets."""
        self.elem0_list = list(elem0_list)
        self.elem1_list = list(elem1_list)

    def step(
        self,
        cont0: np.ndarray,
        disc0: np.ndarray,
        cont1: np.ndarray,
        disc1: np.ndarray,
    ) -> tuple[
        np.ndarray,
        np.ndarray,
        np.ndarray,
        np.ndarray,
        np.ndarray,
        np.ndarray,
        np.ndarray,
        list[dict[str, Any]],
    ]:
        """Step all arenas, auto-resetting completed episodes and returning final_info."""
        r0 = np.zeros(self.num_envs, dtype=np.float32)
        r1 = np.zeros(self.num_envs, dtype=np.float32)
        dones = np.zeros(self.num_envs, dtype=bool)
        final_infos: list[dict[str, Any]] = []

        for i, env in enumerate(self.envs):
            a0 = (
                float(cont0[i, 0]),
                float(cont0[i, 1]),
                float(cont0[i, 2]),
                float(cont0[i, 3]),
                int(disc0[i]),
            )
            a1 = (
                float(cont1[i, 0]),
                float(cont1[i, 1]),
                float(cont1[i, 2]),
                float(cont1[i, 3]),
                int(disc1[i]),
            )
            (o0, o1), (rew0, rew1), term, trunc, info = env.step(a0, a1)
            r0[i] = rew0
            r1[i] = rew1
            done = term or trunc
            dones[i] = done
            if done:
                final_infos.append(
                    {
                        "env_idx": i,
                        "winner": info["winner"],
                        "win_reason": info["win_reason"],
                        "time": info["time"],
                        "ep_return0": info["ep_return0"],
                        "ep_return1": info["ep_return1"],
                        "elem0": self.elem0_list[i],
                        "elem1": self.elem1_list[i],
                    }
                )
                (ro0, ro1), rinfo = env.reset(elem0=self.elem0_list[i], elem1=self.elem1_list[i])
                self.obs0[i] = ro0
                self.obs1[i] = ro1
                self.mask0[i] = rinfo["mask0"]
                self.mask1[i] = rinfo["mask1"]
            else:
                self.obs0[i] = o0
                self.obs1[i] = o1
                self.mask0[i] = info["mask0"]
                self.mask1[i] = info["mask1"]

        return (
            self.obs0.copy(),
            self.obs1.copy(),
            self.mask0.copy(),
            self.mask1.copy(),
            r0,
            r1,
            dones,
            final_infos,
        )
