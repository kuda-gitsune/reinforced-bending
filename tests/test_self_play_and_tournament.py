"""Integration tests for PFSP pool, Elo ratings, mini training, tournament, and GIF export."""

from __future__ import annotations

import json
from pathlib import Path

import torch

from reinforced_bending.config import PPOConfig, TournamentConfig, make_train_config
from reinforced_bending.env.elements import Element
from reinforced_bending.render.recorder import record_match_gif
from reinforced_bending.rl.baselines import make_bot
from reinforced_bending.rl.network import ActorCritic, load_checkpoint, save_checkpoint
from reinforced_bending.rl.ppo import PPOUpdater
from reinforced_bending.rl.self_play import OpponentPool
from reinforced_bending.rl.trainer import train_avatar, train_league, train_single
from reinforced_bending.tournament.elo import expected_score, update_elo
from reinforced_bending.tournament.runner import run_full_tournament


def test_elo_symmetry_and_zero_sum() -> None:
    assert abs(expected_score(1000.0, 1000.0) - 0.5) < 1e-8
    ra, rb = update_elo(1000.0, 1000.0, 1.0, k=24.0)
    assert abs((ra + rb) - 2000.0) < 1e-6
    assert ra > 1000.0 and rb < 1000.0


def test_opponent_pool_pfsp_prioritizes_hard_opponents(tmp_path: Path) -> None:
    device = torch.device("cpu")
    pool = OpponentPool(device=device, pfsp_power=2.0, seed=123)
    m = ActorCritic(hidden_dim=32)
    p_easy = save_checkpoint(tmp_path / "easy.pt", m, element="fire", step=100)
    p_hard = save_checkpoint(tmp_path / "hard.pt", m, element="water", step=100)

    e_easy = pool.add_snapshot("easy", Element.FIRE, 100, p_easy)
    e_hard = pool.add_snapshot("hard", Element.WATER, 100, p_hard)
    e_easy.games_played, e_easy.wins_by_learner = 20, 19  # 95% win rate
    e_hard.games_played, e_hard.wins_by_learner = 20, 1  # 5% win rate

    picks = pool.sample(200, prefer_models=True)
    hard_count = sum(1 for p in picks if p.opponent_id == "hard")
    assert hard_count > 160


def test_mini_training_tournament_and_headless_gif(tmp_path: Path) -> None:
    cfg = make_train_config(
        preset="quick",
        mode="single",
        element="fire",
        steps=512,
        num_envs=4,
        seed=5,
        output_dir=tmp_path,
    )
    cfg.ppo.rollout_steps = 64
    cfg.ppo.minibatch_size = 64
    res = train_single(cfg)
    ckpt = Path(res["latest_checkpoint"])
    assert ckpt.exists()
    loaded, meta = load_checkpoint(ckpt)
    assert meta["element"] == "fire"
    assert isinstance(loaded, ActorCritic)

    # Tournament using the trained fire checkpoint + TacticalBot fallbacks for missing elements
    t_cfg = TournamentConfig(
        matches_per_pair=2, best_of=1, seed=10, record_gifs=False, output_dir=tmp_path
    )
    t_res = run_full_tournament(tmp_path / "checkpoints", t_cfg)
    assert len(t_res["standings"]) == 4
    assert (tmp_path / "logs" / "tournament_results.json").exists()
    assert (tmp_path / "plots" / "tournament_heatmap.png").exists()

    # Headless GIF export
    gif_path = record_match_gif(
        loaded,
        Element.FIRE,
        make_bot("tactical", seed=1),
        Element.WATER,
        tmp_path / "replays" / "test.gif",
        seed=1,
    )
    assert gif_path.exists()
    assert gif_path.stat().st_size > 1000


def test_checkpoint_saves_and_loads_optimizer_state(tmp_path: Path) -> None:
    model = ActorCritic(hidden_dim=32)
    updater = PPOUpdater(model, PPOConfig(hidden_dim=32))
    loss = model.get_value(torch.randn(4, 88)).sum()
    updater.optimizer.zero_grad()
    loss.backward()
    updater.optimizer.step()

    with_opt = save_checkpoint(
        tmp_path / "with_opt.pt",
        model,
        element="water",
        step=512,
        optimizer_state_dict=updater.optimizer.state_dict(),
    )
    without_opt = save_checkpoint(tmp_path / "without_opt.pt", model, element="water", step=128)

    loaded_m, meta_with = load_checkpoint(with_opt)
    assert meta_with["step"] == 512
    assert meta_with["optimizer_state_dict"] is not None
    restored_updater = PPOUpdater(loaded_m, PPOConfig(hidden_dim=32))
    restored_updater.optimizer.load_state_dict(meta_with["optimizer_state_dict"])

    _, meta_without = load_checkpoint(without_opt)
    assert meta_without["optimizer_state_dict"] is None


def test_resume_training_single_league_and_avatar(tmp_path: Path) -> None:
    # 1. Single-element train + resume
    single_dir = tmp_path / "single"
    cfg1 = make_train_config(
        preset="quick",
        mode="single",
        element="fire",
        steps=256,
        num_envs=4,
        seed=7,
        output_dir=single_dir,
        resume=False,
    )
    cfg1.ppo.rollout_steps = 64
    cfg1.ppo.minibatch_size = 64
    res1 = train_single(cfg1)
    assert res1["final_step"] == 256
    m0_path = single_dir / "checkpoints" / "fire_m0_untrained.pt"
    m0_bytes_before = m0_path.read_bytes()

    cfg2 = make_train_config(
        preset="quick",
        mode="single",
        element="fire",
        steps=256,
        num_envs=4,
        seed=8,
        output_dir=single_dir,
        resume=True,
    )
    cfg2.ppo.rollout_steps = 64
    cfg2.ppo.minibatch_size = 64
    res2 = train_single(cfg2)
    assert res2["start_step"] == 256
    assert res2["final_step"] == 512
    assert m0_path.read_bytes() == m0_bytes_before
    metrics = json.loads(
        (single_dir / "logs" / "training_metrics.json").read_text(encoding="utf-8")
    )
    assert len(metrics) == 2
    assert [m["steps"] for m in metrics] == [256, 512]
    _, fire_meta = load_checkpoint(single_dir / "checkpoints" / "fire_latest.pt")
    assert fire_meta["step"] == 512
    assert fire_meta["optimizer_state_dict"] is not None

    # 2. League train + resume
    league_dir = tmp_path / "league"
    l_cfg1 = make_train_config(
        preset="quick",
        mode="league",
        steps=256,
        num_envs=4,
        seed=11,
        output_dir=league_dir,
        resume=False,
    )
    l_cfg1.ppo.rollout_steps = 64
    l_cfg1.ppo.minibatch_size = 64
    l_cfg1.league_round_updates = 1
    l_res1 = train_league(l_cfg1)
    assert all(v == 256 for v in l_res1["steps_done"].values())

    l_cfg2 = make_train_config(
        preset="quick",
        mode="league",
        steps=256,
        num_envs=4,
        seed=12,
        output_dir=league_dir,
        resume=True,
    )
    l_cfg2.ppo.rollout_steps = 64
    l_cfg2.ppo.minibatch_size = 64
    l_cfg2.league_round_updates = 1
    l_res2 = train_league(l_cfg2)
    assert all(v == 512 for v in l_res2["steps_done"].values())

    # 3. Avatar train + resume
    a_cfg1 = make_train_config(
        preset="quick",
        mode="avatar",
        steps=256,
        num_envs=4,
        seed=21,
        output_dir=league_dir,
        resume=False,
    )
    a_cfg1.ppo.rollout_steps = 64
    a_cfg1.ppo.minibatch_size = 64
    a_res1 = train_avatar(a_cfg1, league_dir=league_dir / "checkpoints")
    assert a_res1["final_step"] == 256

    a_cfg2 = make_train_config(
        preset="quick",
        mode="avatar",
        steps=256,
        num_envs=4,
        seed=22,
        output_dir=league_dir,
        resume=True,
    )
    a_cfg2.ppo.rollout_steps = 64
    a_cfg2.ppo.minibatch_size = 64
    a_res2 = train_avatar(a_cfg2, league_dir=league_dir / "checkpoints")
    assert a_res2["start_step"] == 256
    assert a_res2["final_step"] == 512
