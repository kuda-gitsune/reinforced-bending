"""Tests for observation shape, finiteness, bounds, and action mask invariants."""

from __future__ import annotations

import numpy as np

from reinforced_bending.config import ArenaConfig
from reinforced_bending.env.arena import BendingArenaEnv
from reinforced_bending.env.elements import Element
from reinforced_bending.env.observations import OBS_DIM
from reinforced_bending.env.physics import get_action_mask


def test_observation_shape_and_bounds() -> None:
    env = BendingArenaEnv(ArenaConfig(), seed=7)
    (obs0, obs1), info = env.reset(elem0=Element.AVATAR, elem1=Element.EARTH)

    assert obs0.shape == (OBS_DIM,)
    assert obs1.shape == (OBS_DIM,)
    assert obs0.dtype == np.float32
    assert np.all(np.isfinite(obs0))
    assert np.all(np.isfinite(obs1))
    assert np.all(obs0 >= -5.0) and np.all(obs0 <= 5.0)
    assert obs0[21] == 1.0  # Avatar flag
    assert obs1[21] == 0.0  # Earth is not Avatar
    assert info["mask0"][4]  # Avatar can switch elements
    assert not info["mask1"][4]  # Earth cannot switch elements


def test_action_mask_respects_chi_cooldown_and_stun() -> None:
    env = BendingArenaEnv(ArenaConfig(), seed=11)
    _, _ = env.reset(elem0=Element.WATER, elem1=Element.FIRE)
    assert env.state is not None
    f0 = env.state.fighters[0]

    # Always slot 0 valid
    f0.stun_timer = 1.0
    m_stun = get_action_mask(f0)
    assert m_stun[0]
    assert not np.any(m_stun[1:])

    f0.stun_timer = 0.0
    f0.chi = 0.0
    m_no_chi = get_action_mask(f0)
    assert m_no_chi[0]
    assert not np.any(m_no_chi[1:])
