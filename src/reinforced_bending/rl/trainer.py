"""League, single-bender, and Avatar PPO self-play training loops."""

from __future__ import annotations

import csv
import json
import time
from dataclasses import asdict
from pathlib import Path
from typing import Any

import numpy as np
import torch
from rich.console import Console
from rich.progress import (
    BarColumn,
    Progress,
    ProgressColumn,
    SpinnerColumn,
    Task,
    TaskProgressColumn,
    TextColumn,
    TimeElapsedColumn,
    TimeRemainingColumn,
)
from rich.table import Column, Table
from rich.text import Text

from reinforced_bending.config import TrainConfig
from reinforced_bending.env.arena import VectorizedArenaEnv
from reinforced_bending.env.elements import (
    BASE_ELEMENTS,
    BENDER_PROFILES,
    ELEMENT_NAMES,
    Element,
    parse_element,
)
from reinforced_bending.env.observations import OBS_DIM
from reinforced_bending.rl.baselines import BaseHeuristicBot, make_bot
from reinforced_bending.rl.buffer import RolloutBuffer
from reinforced_bending.rl.network import ActorCritic, load_checkpoint, save_checkpoint
from reinforced_bending.rl.ppo import PPOUpdater
from reinforced_bending.rl.self_play import OpponentEntry, OpponentPool

console = Console()

MILESTONE_FRACTIONS: tuple[tuple[float, str], ...] = (
    (0.00, "m0_untrained"),
    (0.20, "m1_novice"),
    (0.45, "m2_apprentice"),
    (0.75, "m3_warrior"),
    (1.00, "m4_master"),
)


def resolve_device(device_arg: str) -> torch.device:
    """Resolve 'auto', 'cpu', or 'cuda' into a torch.device."""
    dev = (
        torch.device("cuda" if torch.cuda.is_available() else "cpu")
        if device_arg == "auto"
        else torch.device(device_arg)
    )
    if dev.type == "cpu":
        torch.set_num_threads(min(2, torch.get_num_threads()))
    return dev


def _milestone_path(ckpt_dir: Path, elem_name: str, tag: str) -> Path:
    return ckpt_dir / f"{elem_name}_{tag}.pt"


def evaluate_vs_bot(
    model: ActorCritic,
    learner_elem: Element,
    bot_name: str,
    opp_elem: Element,
    cfg: TrainConfig,
    device: torch.device,
    episodes: int = 12,
    seed: int = 999,
) -> dict[str, float]:
    """Evaluate policy in parallel against a fixed heuristic bot using VectorizedArenaEnv."""
    n_eps = max(1, episodes)
    vec_env = VectorizedArenaEnv(n_eps, cfg.arena, cfg.reward, seed=seed)
    obs0, obs1, mask0, mask1 = vec_env.reset(
        elem0_list=[learner_elem] * n_eps,
        elem1_list=[opp_elem] * n_eps,
    )
    bot = make_bot(bot_name, seed=seed + 17)
    completed = [False] * n_eps
    wins = 0
    ringout_wins = 0
    ko_wins = 0
    self_ringouts = 0
    returns: list[float] = []

    model.eval()
    while not all(completed):
        with torch.no_grad():
            t_obs = torch.from_numpy(obs0).to(device)
            t_mask = torch.from_numpy(mask0).to(device)
            _, env_cont, disc, _, _, _ = model.get_action_and_value(
                t_obs, t_mask, deterministic=False
            )
        c0 = env_cont.cpu().numpy()
        d0 = disc.cpu().numpy()
        c1, d1 = bot.select_action(obs1, mask1)
        obs0, obs1, mask0, mask1, _, _, _, final_infos = vec_env.step(c0, d0, c1, d1)
        for finfo in final_infos:
            idx = int(finfo["env_idx"])
            if completed[idx]:
                continue
            completed[idx] = True
            returns.append(float(finfo["ep_return0"]))
            w = int(finfo["winner"])
            reason = str(finfo["win_reason"])
            if w == 0:
                wins += 1
                if reason == "ringout":
                    ringout_wins += 1
                elif reason == "ko":
                    ko_wins += 1
            elif w == 1 and reason == "ringout":
                self_ringouts += 1

    return {
        "eval_win_rate": wins / float(n_eps),
        "eval_ringout_win_rate": ringout_wins / float(n_eps),
        "eval_ko_win_rate": ko_wins / float(n_eps),
        "eval_self_ringout_rate": self_ringouts / float(n_eps),
        "eval_avg_return": float(np.mean(returns)) if returns else 0.0,
    }


def _select_opponent_actions(
    obs1: np.ndarray,
    mask1: np.ndarray,
    assignments: list[tuple[str, Any, Element]],
    learner_model: ActorCritic,
    pool: OpponentPool,
    device: torch.device,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute batched opponent actions grouped by assignment kind ('mirror', 'model', 'bot')."""
    n = obs1.shape[0]
    cont1 = np.zeros((n, 4), dtype=np.float32)
    disc1 = np.zeros(n, dtype=np.int64)

    groups: dict[str, list[int]] = {}
    refs: dict[str, tuple[str, Any]] = {}
    for idx, (kind, ref, _) in enumerate(assignments):
        if kind == "mirror":
            key = "mirror"
        elif kind == "model":
            key = f"model:{ref.opponent_id if isinstance(ref, OpponentEntry) else id(ref)}"
        else:
            key = f"bot:{id(ref)}"
        groups.setdefault(key, []).append(idx)
        refs[key] = (kind, ref)

    with torch.no_grad():
        for key, indices in groups.items():
            kind, ref = refs[key]
            idx_arr = np.asarray(indices, dtype=np.int64)
            sub_obs = obs1[idx_arr]
            sub_mask = mask1[idx_arr]
            if kind == "mirror":
                t_o = torch.from_numpy(sub_obs).to(device)
                t_m = torch.from_numpy(sub_mask).to(device)
                _, env_c, d, _, _, _ = learner_model.get_action_and_value(t_o, t_m)
                cont1[idx_arr] = env_c.cpu().numpy()
                disc1[idx_arr] = d.cpu().numpy()
            elif kind == "model":
                opp_model = pool.get_model(ref) if isinstance(ref, OpponentEntry) else ref
                opp_model.eval()
                t_o = torch.from_numpy(sub_obs).to(device)
                t_m = torch.from_numpy(sub_mask).to(device)
                _, env_c, d, _, _, _ = opp_model.get_action_and_value(t_o, t_m)
                cont1[idx_arr] = env_c.cpu().numpy()
                disc1[idx_arr] = d.cpu().numpy()
            else:
                bot: BaseHeuristicBot = ref
                c, d = bot.select_action(sub_obs, sub_mask)
                cont1[idx_arr] = c
                disc1[idx_arr] = d

    return cont1, disc1


def _build_env_assignments(
    num_envs: int,
    learner_elem: Element,
    progress: float,
    warmup_fraction: float,
    pool: OpponentPool,
    peer_models: dict[Element, ActorCritic] | None,
    rng: np.random.Generator,
    allowed_opp_elements: tuple[Element, ...],
    warmup_bots: dict[str, BaseHeuristicBot],
) -> list[tuple[str, Any, Element]]:
    """Assign up to 4 batched opponent blocks across parallel arenas for fast inference."""
    block_specs: list[tuple[str, Any, Element | None]] = []
    if progress < warmup_fraction:
        third_bot = (
            warmup_bots["random"] if progress < warmup_fraction * 0.5 else warmup_bots["tactical"]
        )
        block_specs = [
            ("bot", warmup_bots["chaser"], None),
            ("bot", warmup_bots["tactical"], None),
            ("mirror", None, learner_elem),
            ("bot", third_bot, None),
        ]
    else:
        has_models = any(e.kind == "model" for e in pool.entries.values())
        block0: tuple[str, Any, Element | None] = ("mirror", None, learner_elem)
        if has_models:
            snap1 = pool.sample(1, allowed_elements=allowed_opp_elements, prefer_models=True)[0]
            block1: tuple[str, Any, Element | None] = ("model", snap1, snap1.element)
        else:
            block1 = ("bot", warmup_bots["tactical"], None)

        peers = [el for el in peer_models if el != learner_elem] if peer_models else []
        if peers and peer_models is not None:
            p_el = peers[int(rng.integers(0, len(peers)))]
            block2: tuple[str, Any, Element | None] = ("model", peer_models[p_el], p_el)
        elif has_models:
            snap2 = pool.sample(1, allowed_elements=allowed_opp_elements, prefer_models=True)[0]
            block2 = ("model", snap2, snap2.element)
        else:
            block2 = ("bot", warmup_bots["chaser"], None)

        block3: tuple[str, Any, Element | None] = ("bot", warmup_bots["tactical"], None)
        block_specs = [block0, block1, block2, block3]

    assignments: list[tuple[str, Any, Element]] = []
    for i in range(num_envs):
        kind, ref, fixed_el = block_specs[i % len(block_specs)]
        opp_elem = (
            fixed_el
            if fixed_el is not None
            else allowed_opp_elements[int(rng.integers(0, len(allowed_opp_elements)))]
        )
        assignments.append((kind, ref, opp_elem))
    return assignments


def _run_ppo_rollout_and_update(
    *,
    learner_elem: Element,
    learner_model: ActorCritic,
    updater: PPOUpdater,
    vec_env: VectorizedArenaEnv,
    buffer: RolloutBuffer,
    pool: OpponentPool,
    peer_models: dict[Element, ActorCritic] | None,
    allowed_opp_elements: tuple[Element, ...],
    warmup_bots: dict[str, BaseHeuristicBot],
    progress: float,
    cfg: TrainConfig,
    device: torch.device,
    rng: np.random.Generator,
) -> dict[str, float]:
    """Collect one rollout across vec_env and execute one PPO update."""
    assignments = _build_env_assignments(
        cfg.num_envs,
        learner_elem,
        progress,
        cfg.warmup_fraction,
        pool,
        peer_models,
        rng,
        allowed_opp_elements,
        warmup_bots,
    )
    elem0_list = [learner_elem] * cfg.num_envs
    elem1_list = [a[2] for a in assignments]
    obs0, obs1, mask0, mask1 = vec_env.reset(elem0_list=elem0_list, elem1_list=elem1_list)

    buffer.reset()
    ep_returns: list[float] = []
    ep_wins = 0
    ep_total = 0
    ep_self_ringouts = 0
    ep_win_ringouts = 0

    learner_model.eval()
    for _step in range(cfg.ppo.rollout_steps):
        t_obs0 = torch.from_numpy(obs0).to(device)
        t_mask0 = torch.from_numpy(mask0).to(device)
        with torch.no_grad():
            raw_cont0, env_cont0, disc0, logp0, _, val0 = learner_model.get_action_and_value(
                t_obs0, t_mask0, deterministic=False
            )

        c0_np = env_cont0.cpu().numpy()
        d0_np = disc0.cpu().numpy()
        c1_np, d1_np = _select_opponent_actions(
            obs1, mask1, assignments, learner_model, pool, device
        )

        next_obs0, next_obs1, next_mask0, next_mask1, r0, _, dones, final_infos = vec_env.step(
            c0_np, d0_np, c1_np, d1_np
        )

        buffer.add(
            obs=t_obs0,
            raw_cont=raw_cont0,
            disc=disc0,
            masks=t_mask0,
            log_probs=logp0,
            rewards=torch.from_numpy(r0).to(device),
            dones=torch.from_numpy(dones.astype(np.float32)).to(device),
            values=val0,
        )

        for finfo in final_infos:
            ep_total += 1
            ep_returns.append(float(finfo["ep_return0"]))
            w = finfo["winner"]
            reason = finfo["win_reason"]
            if w == 0:
                ep_wins += 1
                if reason == "ringout":
                    ep_win_ringouts += 1
            elif w == 1 and reason == "ringout":
                ep_self_ringouts += 1
            kind, ref, _ = assignments[finfo["env_idx"]]
            if kind == "model" and isinstance(ref, OpponentEntry):
                pool.record_outcome(ref.opponent_id, learner_won=(w == 0))

        obs0, obs1 = next_obs0, next_obs1
        mask0, mask1 = next_mask0, next_mask1

    with torch.no_grad():
        last_val = learner_model.get_value(torch.from_numpy(obs0).to(device))
        last_done = torch.from_numpy(dones.astype(np.float32)).to(device)
    buffer.compute_returns_and_advantages(last_val, last_done, cfg.ppo.gamma, cfg.ppo.gae_lambda)

    stats = updater.update(buffer, rng=rng)
    stats["train_avg_return"] = float(np.mean(ep_returns)) if ep_returns else 0.0
    stats["train_win_rate"] = ep_wins / float(max(1, ep_total))
    stats["train_self_ringout_rate"] = ep_self_ringouts / float(max(1, ep_total))
    stats["train_win_ringout_rate"] = ep_win_ringouts / float(max(1, ep_total))
    stats["episodes_finished"] = float(ep_total)
    return stats


def _empty_eval_stats() -> dict[str, float]:
    return {
        "eval_win_rate": float("nan"),
        "eval_ringout_win_rate": float("nan"),
        "eval_ko_win_rate": float("nan"),
        "eval_self_ringout_rate": float("nan"),
        "eval_avg_return": float("nan"),
    }


class _StepsPerSecondColumn(ProgressColumn):
    """Render live environment steps per second for Rich Progress."""

    def render(self, task: Task) -> Text:
        speed = task.finished_speed or task.speed
        if speed is None and task.elapsed and task.completed > 0:
            speed = task.completed / task.elapsed
        if speed is None:
            return Text("-- steps/s", style="dim")
        return Text(f"{speed:,.0f} steps/s", style="green")


def _make_training_progress() -> Progress:
    """Create a Rich progress bar with steps/sec, elapsed time, and ETA."""
    return Progress(
        SpinnerColumn(),
        TextColumn("[bold]{task.description}", table_column=Column(no_wrap=True)),
        BarColumn(bar_width=None),
        TaskProgressColumn(),
        TextColumn(
            "[cyan]{task.completed:,.0f}/{task.total:,.0f}", table_column=Column(no_wrap=True)
        ),
        _StepsPerSecondColumn(table_column=Column(no_wrap=True)),
        TimeElapsedColumn(),
        TextColumn("[dim]ETA[/]", table_column=Column(no_wrap=True)),
        TimeRemainingColumn(),
        console=console,
        refresh_per_second=6,
    )


def _try_load_resumed_model(
    ckpt_dir: Path,
    elem_name: str,
    cfg: TrainConfig,
    device: torch.device,
) -> tuple[ActorCritic, PPOUpdater, int, bool]:
    """Load latest/master checkpoint + Adam optimizer state if cfg.resume is enabled."""
    if cfg.resume:
        for suffix in ("latest", "m4_master"):
            cand = ckpt_dir / f"{elem_name}_{suffix}.pt"
            if cand.exists():
                model, meta = load_checkpoint(cand, device=device)
                updater = PPOUpdater(model, cfg.ppo)
                opt_state = meta.get("optimizer_state_dict")
                if opt_state is not None:
                    updater.optimizer.load_state_dict(opt_state)
                console.print(
                    f"  [green]Resumed {elem_name}[/] from {cand.name} "
                    f"(step {meta['step']:,}, opt={'yes' if opt_state is not None else 'no'})"
                )
                return model, updater, int(meta["step"]), True
        console.print(
            f"  [yellow]Resume requested for '{elem_name}', but no checkpoint found; "
            f"starting fresh.[/]"
        )
    model = ActorCritic(OBS_DIM, 4, 5, cfg.ppo.hidden_dim).to(device)
    updater = PPOUpdater(model, cfg.ppo)
    return model, updater, 0, False


def _load_existing_metrics(logs_dir: Path, resume: bool) -> list[dict[str, Any]]:
    """Load prior training_metrics.json records when resuming."""
    if not resume:
        return []
    existing_json = logs_dir / "training_metrics.json"
    if not existing_json.exists():
        return []
    try:
        data = json.loads(existing_json.read_text(encoding="utf-8"))
        return data if isinstance(data, list) else []
    except json.JSONDecodeError:
        return []


def _seed_pool_from_checkpoints(
    pool: OpponentPool,
    ckpt_dir: Path,
    elements: tuple[Element, ...],
    max_per_elem: int = 8,
) -> int:
    """Register existing *_snap_*.pt checkpoints lazily into OpponentPool."""
    added = 0
    for elem in elements:
        en = ELEMENT_NAMES[elem]
        snaps: list[tuple[int, Path]] = []
        for path in ckpt_dir.glob(f"{en}_snap_*.pt"):
            stem_parts = path.stem.rsplit("_", 1)
            step_val = int(stem_parts[1]) if len(stem_parts) == 2 and stem_parts[1].isdigit() else 0
            snaps.append((step_val, path))
        snaps.sort(key=lambda pair: pair[0], reverse=True)
        for step_val, path in snaps[:max_per_elem]:
            pool.add_snapshot(
                f"{en}:{step_val}",
                elem,
                step_val,
                path,
                cache_model=False,
            )
            added += 1
    return added


def _write_metrics_logs(records: list[dict[str, Any]], logs_dir: Path) -> None:
    logs_dir.mkdir(parents=True, exist_ok=True)
    json_path = logs_dir / "training_metrics.json"
    json_path.write_text(json.dumps(records, indent=2), encoding="utf-8")
    if not records:
        return
    csv_path = logs_dir / "training_metrics.csv"
    fieldnames = list(dict.fromkeys(k for r in records for k in r))
    with csv_path.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=fieldnames)
        writer.writeheader()
        for row in records:
            writer.writerow(row)


def train_single(cfg: TrainConfig) -> dict[str, Any]:
    """Train a single elemental bender with warmup bots + historical self-play."""
    elem = parse_element(cfg.element)
    elem_name = ELEMENT_NAMES[elem]
    device = resolve_device(cfg.device)
    torch.manual_seed(cfg.seed)
    rng = np.random.default_rng(cfg.seed)

    ckpt_dir = cfg.output_dir / "checkpoints"
    logs_dir = cfg.output_dir / "logs"
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    logs_dir.mkdir(parents=True, exist_ok=True)

    model, updater, start_step, resumed = _try_load_resumed_model(ckpt_dir, elem_name, cfg, device)
    vec_env = VectorizedArenaEnv(cfg.num_envs, cfg.arena, cfg.reward, seed=cfg.seed)
    buffer = RolloutBuffer(cfg.ppo.rollout_steps, cfg.num_envs, OBS_DIM, 4, 5, device)
    pool = OpponentPool(device=device, pfsp_power=cfg.pfsp_power, seed=cfg.seed + 5)
    warmup_bots = {
        "random": make_bot("random", seed=cfg.seed + 1),
        "chaser": make_bot("chaser", seed=cfg.seed + 2),
        "tactical": make_bot("tactical", seed=cfg.seed + 3),
    }

    steps_per_update = cfg.num_envs * cfg.ppo.rollout_steps
    total_updates = max(1, int(np.ceil(cfg.total_steps_per_bender / steps_per_update)))
    allowed_opps = BASE_ELEMENTS

    if resumed:
        _seed_pool_from_checkpoints(pool, ckpt_dir, allowed_opps)

    saved_milestones: set[str] = set()
    m0_path = _milestone_path(ckpt_dir, elem_name, "m0_untrained")
    if not (resumed and m0_path.exists()):
        save_checkpoint(m0_path, model, element=elem_name, step=start_step)
    saved_milestones.add("m0_untrained")

    records = _load_existing_metrics(logs_dir, cfg.resume)
    t_start = time.perf_counter()
    cur_steps = start_step
    console.print(
        f"[bold cyan]Training {BENDER_PROFILES[elem].fighter_name} ({elem_name})[/] "
        f"| preset={cfg.preset} | updates={total_updates} "
        f"| steps/update={steps_per_update} | device={device} | resume={resumed}"
    )

    total_session_steps = total_updates * steps_per_update
    try:
        with _make_training_progress() as pbar:
            task_id = pbar.add_task(
                f"{BENDER_PROFILES[elem].fighter_name} ({elem_name})",
                total=total_session_steps,
            )
            for upd in range(1, total_updates + 1):
                progress = upd / float(total_updates)
                effective_progress = 1.0 if resumed else progress
                session_steps = upd * steps_per_update
                cur_steps = start_step + session_steps
                stats = _run_ppo_rollout_and_update(
                    learner_elem=elem,
                    learner_model=model,
                    updater=updater,
                    vec_env=vec_env,
                    buffer=buffer,
                    pool=pool,
                    peer_models=None,
                    allowed_opp_elements=allowed_opps,
                    warmup_bots=warmup_bots,
                    progress=effective_progress,
                    cfg=cfg,
                    device=device,
                    rng=rng,
                )
                pbar.update(task_id, advance=steps_per_update)

                if upd % cfg.snapshot_interval_rounds == 0 or upd == total_updates:
                    snap_path = ckpt_dir / f"{elem_name}_snap_{cur_steps}.pt"
                    save_checkpoint(snap_path, model, element=elem_name, step=cur_steps)
                    pool.add_snapshot(f"{elem_name}:{cur_steps}", elem, cur_steps, snap_path)
                    save_checkpoint(
                        ckpt_dir / f"{elem_name}_latest.pt",
                        model,
                        element=elem_name,
                        step=cur_steps,
                        optimizer_state_dict=updater.optimizer.state_dict(),
                    )

                if not resumed:
                    for frac, tag in MILESTONE_FRACTIONS:
                        if tag not in saved_milestones and progress >= frac:
                            save_checkpoint(
                                _milestone_path(ckpt_dir, elem_name, tag),
                                model,
                                element=elem_name,
                                step=cur_steps,
                            )
                            saved_milestones.add(tag)

                eval_stats = _empty_eval_stats()
                if upd % cfg.eval_interval_rounds == 0 or upd == total_updates:
                    eval_opp = Element.FIRE if elem != Element.FIRE else Element.WATER
                    eval_stats = evaluate_vs_bot(
                        model,
                        elem,
                        "tactical",
                        eval_opp,
                        cfg,
                        device,
                        episodes=cfg.eval_episodes,
                        seed=cfg.seed + upd,
                    )

                elapsed = max(1e-6, time.perf_counter() - t_start)
                rec = {
                    "element": elem_name,
                    "update": upd,
                    "steps": cur_steps,
                    "progress": round(progress, 4),
                    "sps": round(session_steps / elapsed, 1),
                    **stats,
                    **eval_stats,
                }
                records.append(rec)

                if upd == 1 or upd % max(1, total_updates // 6) == 0 or upd == total_updates:
                    ev_wr = eval_stats["eval_win_rate"]
                    ev_str = f"{ev_wr:.0%}" if not np.isnan(ev_wr) else "—"
                    pbar.console.print(
                        f"  [{elem_name}] upd {upd}/{total_updates} ({cur_steps:,} steps, "
                        f"{rec['sps']:.0f} sps) | ret={stats['train_avg_return']:+.2f} "
                        f"| kl={stats['approx_kl']:.4f} | ent={stats['entropy']:.2f} "
                        f"| eval_wr={ev_str}"
                    )
    except KeyboardInterrupt:
        console.print(f"[yellow]Interrupted '{elem_name}' — saving latest checkpoint & logs.[/]")

    latest_path = ckpt_dir / f"{elem_name}_latest.pt"
    save_checkpoint(
        latest_path,
        model,
        element=elem_name,
        step=cur_steps,
        optimizer_state_dict=updater.optimizer.state_dict(),
    )
    _write_metrics_logs(records, logs_dir)
    return {
        "element": elem_name,
        "latest_checkpoint": str(latest_path),
        "start_step": start_step,
        "final_step": cur_steps,
        "records": len(records),
    }


def train_league(cfg: TrainConfig) -> dict[str, Any]:
    """Train Kitara (Water), Tofu (Earth), Zoku (Fire), and Tenzo (Air) in an alternating league."""
    device = resolve_device(cfg.device)
    torch.manual_seed(cfg.seed)
    rng = np.random.default_rng(cfg.seed)

    ckpt_dir = cfg.output_dir / "checkpoints"
    logs_dir = cfg.output_dir / "logs"
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    logs_dir.mkdir(parents=True, exist_ok=True)

    vec_env = VectorizedArenaEnv(cfg.num_envs, cfg.arena, cfg.reward, seed=cfg.seed)
    buffer = RolloutBuffer(cfg.ppo.rollout_steps, cfg.num_envs, OBS_DIM, 4, 5, device)
    pool = OpponentPool(device=device, pfsp_power=cfg.pfsp_power, seed=cfg.seed + 19)
    warmup_bots = {
        "random": make_bot("random", seed=cfg.seed + 1),
        "chaser": make_bot("chaser", seed=cfg.seed + 2),
        "tactical": make_bot("tactical", seed=cfg.seed + 3),
    }

    models: dict[Element, ActorCritic] = {}
    updaters: dict[Element, PPOUpdater] = {}
    saved_milestones: dict[Element, set[str]] = {}
    start_steps: dict[Element, int] = {}
    steps_done: dict[Element, int] = {}
    resumed_map: dict[Element, bool] = {}

    for elem in BASE_ELEMENTS:
        en = ELEMENT_NAMES[elem]
        m, upd_obj, s_step, res_flag = _try_load_resumed_model(ckpt_dir, en, cfg, device)
        models[elem] = m
        updaters[elem] = upd_obj
        saved_milestones[elem] = {"m0_untrained"}
        start_steps[elem] = s_step
        steps_done[elem] = s_step
        resumed_map[elem] = res_flag
        m0_path = _milestone_path(ckpt_dir, en, "m0_untrained")
        if not (res_flag and m0_path.exists()):
            save_checkpoint(m0_path, m, element=en, step=s_step)

    any_resumed = any(resumed_map.values())
    if any_resumed:
        _seed_pool_from_checkpoints(pool, ckpt_dir, BASE_ELEMENTS)

    steps_per_update = cfg.num_envs * cfg.ppo.rollout_steps
    updates_per_bender = max(1, int(np.ceil(cfg.total_steps_per_bender / steps_per_update)))
    total_rounds = max(1, int(np.ceil(updates_per_bender / cfg.league_round_updates)))

    records = _load_existing_metrics(logs_dir, cfg.resume)
    t_start = time.perf_counter()
    target_steps = updates_per_bender * steps_per_update
    console.print(
        f"[bold magenta]Starting 4-Element League Training[/] | preset={cfg.preset} "
        f"| rounds={total_rounds} | +{target_steps:,} steps/bender "
        f"| device={device} | resume={any_resumed}"
    )

    total_session_steps = (
        total_rounds * len(BASE_ELEMENTS) * cfg.league_round_updates * steps_per_update
    )
    try:
        with _make_training_progress() as pbar:
            task_id = pbar.add_task("League", total=total_session_steps)
            for rnd in range(1, total_rounds + 1):
                progress = rnd / float(total_rounds)
                for elem in BASE_ELEMENTS:
                    elem_name = ELEMENT_NAMES[elem]
                    pbar.update(
                        task_id,
                        description=f"League [{BENDER_PROFILES[elem].fighter_name}]",
                    )
                    effective_progress = 1.0 if resumed_map[elem] else progress
                    for _ in range(cfg.league_round_updates):
                        steps_done[elem] += steps_per_update
                        stats = _run_ppo_rollout_and_update(
                            learner_elem=elem,
                            learner_model=models[elem],
                            updater=updaters[elem],
                            vec_env=vec_env,
                            buffer=buffer,
                            pool=pool,
                            peer_models=models,
                            allowed_opp_elements=BASE_ELEMENTS,
                            warmup_bots=warmup_bots,
                            progress=effective_progress,
                            cfg=cfg,
                            device=device,
                            rng=rng,
                        )
                        pbar.update(task_id, advance=steps_per_update)

                    if rnd % cfg.snapshot_interval_rounds == 0 or rnd == total_rounds:
                        snap_path = ckpt_dir / f"{elem_name}_snap_{steps_done[elem]}.pt"
                        save_checkpoint(
                            snap_path, models[elem], element=elem_name, step=steps_done[elem]
                        )
                        pool.add_snapshot(
                            f"{elem_name}:{steps_done[elem]}", elem, steps_done[elem], snap_path
                        )
                        save_checkpoint(
                            ckpt_dir / f"{elem_name}_latest.pt",
                            models[elem],
                            element=elem_name,
                            step=steps_done[elem],
                            optimizer_state_dict=updaters[elem].optimizer.state_dict(),
                        )

                    if not resumed_map[elem]:
                        for frac, tag in MILESTONE_FRACTIONS:
                            if tag not in saved_milestones[elem] and progress >= frac:
                                save_checkpoint(
                                    _milestone_path(ckpt_dir, elem_name, tag),
                                    models[elem],
                                    element=elem_name,
                                    step=steps_done[elem],
                                )
                                saved_milestones[elem].add(tag)

                    eval_stats = _empty_eval_stats()
                    if rnd % cfg.eval_interval_rounds == 0 or rnd == total_rounds:
                        opp_el = BASE_ELEMENTS[(int(elem) + 2) % 4]
                        eval_stats = evaluate_vs_bot(
                            models[elem],
                            elem,
                            "tactical",
                            opp_el,
                            cfg,
                            device,
                            episodes=cfg.eval_episodes,
                            seed=cfg.seed + rnd * 31 + int(elem),
                        )

                    elapsed = max(1e-6, time.perf_counter() - t_start)
                    session_all_steps = sum(steps_done[e] - start_steps[e] for e in BASE_ELEMENTS)
                    records.append(
                        {
                            "element": elem_name,
                            "round": rnd,
                            "steps": steps_done[elem],
                            "progress": round(progress, 4),
                            "sps": round(session_all_steps / elapsed, 1),
                            **stats,
                            **eval_stats,
                        }
                    )

                if rnd == 1 or rnd % max(1, total_rounds // 5) == 0 or rnd == total_rounds:
                    elapsed = max(1e-6, time.perf_counter() - t_start)
                    session_all_steps = sum(steps_done[e] - start_steps[e] for e in BASE_ELEMENTS)
                    sps_val = session_all_steps / elapsed
                    tbl_title = (
                        f"League Round {rnd}/{total_rounds} "
                        f"(+{session_all_steps:,} steps, {sps_val:.0f} sps)"
                    )
                    table = Table(title=tbl_title)
                    table.add_column("Bender")
                    table.add_column("Steps", justify="right")
                    table.add_column("Return", justify="right")
                    table.add_column("Self-RO", justify="right")
                    table.add_column("KL", justify="right")
                    table.add_column("Eval vs Tactical", justify="right")
                    latest_by_elem = {r["element"]: r for r in records[-4:]}
                    for elem in BASE_ELEMENTS:
                        en = ELEMENT_NAMES[elem]
                        r = latest_by_elem[en]
                        ev = r["eval_win_rate"]
                        ev_str = f"{ev:.0%}" if not np.isnan(ev) else "—"
                        table.add_row(
                            f"{BENDER_PROFILES[elem].fighter_name} ({en})",
                            f"{r['steps']:,}",
                            f"{r['train_avg_return']:+.2f}",
                            f"{r['train_self_ringout_rate']:.1%}",
                            f"{r['approx_kl']:.4f}",
                            ev_str,
                        )
                    pbar.console.print(table)
    except KeyboardInterrupt:
        console.print("[yellow]Interrupted league — saving latest checkpoints & logs.[/]")

    latest_paths: dict[str, str] = {}
    for elem in BASE_ELEMENTS:
        en = ELEMENT_NAMES[elem]
        lp = ckpt_dir / f"{en}_latest.pt"
        save_checkpoint(
            lp,
            models[elem],
            element=en,
            step=steps_done[elem],
            optimizer_state_dict=updaters[elem].optimizer.state_dict(),
        )
        latest_paths[en] = str(lp)

    _write_metrics_logs(records, logs_dir)
    return {
        "checkpoints": latest_paths,
        "steps_done": {ELEMENT_NAMES[e]: steps_done[e] for e in BASE_ELEMENTS},
        "records": len(records),
    }


def train_avatar(cfg: TrainConfig, league_dir: str | Path | None = None) -> dict[str, Any]:
    """Train Ango (Avatar) against all 4 trained elemental champions + self-play."""
    device = resolve_device(cfg.device)
    torch.manual_seed(cfg.seed + 777)
    rng = np.random.default_rng(cfg.seed + 777)

    ckpt_dir = cfg.output_dir / "checkpoints"
    src_ckpt_dir = Path(league_dir) if league_dir is not None else ckpt_dir
    logs_dir = cfg.output_dir / "logs"
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    logs_dir.mkdir(parents=True, exist_ok=True)

    model, updater, start_step, resumed = _try_load_resumed_model(ckpt_dir, "avatar", cfg, device)
    vec_env = VectorizedArenaEnv(cfg.num_envs, cfg.arena, cfg.reward, seed=cfg.seed + 777)
    buffer = RolloutBuffer(cfg.ppo.rollout_steps, cfg.num_envs, OBS_DIM, 4, 5, device)
    pool = OpponentPool(device=device, pfsp_power=cfg.pfsp_power, seed=cfg.seed + 888)
    warmup_bots = {
        "random": make_bot("random", seed=cfg.seed + 11),
        "chaser": make_bot("chaser", seed=cfg.seed + 12),
        "tactical": make_bot("tactical", seed=cfg.seed + 13),
    }

    # Load all 4 elemental masters if present
    peer_models: dict[Element, ActorCritic] = {}
    for elem in BASE_ELEMENTS:
        en = ELEMENT_NAMES[elem]
        cand = src_ckpt_dir / f"{en}_latest.pt"
        if not cand.exists():
            cand = src_ckpt_dir / f"{en}_m4_master.pt"
        if cand.exists():
            loaded, _ = load_checkpoint(cand, device=device)
            peer_models[elem] = loaded
            pool.add_snapshot(f"champion:{en}", elem, 0, cand)
        else:
            pool.add_bot("tactical", elem)

    if resumed:
        _seed_pool_from_checkpoints(pool, ckpt_dir, (Element.AVATAR,))

    steps_per_update = cfg.num_envs * cfg.ppo.rollout_steps
    total_updates = max(1, int(np.ceil(cfg.total_steps_per_bender / steps_per_update)))

    m0_path = _milestone_path(ckpt_dir, "avatar", "m0_untrained")
    if not (resumed and m0_path.exists()):
        save_checkpoint(m0_path, model, element="avatar", step=start_step)
    saved_milestones = {"m0_untrained"}

    # Always append to existing training_metrics.json if present so plots include league + Ango
    records = _load_existing_metrics(logs_dir, resume=True)

    t_start = time.perf_counter()
    cur_steps = start_step
    console.print(
        f"[bold yellow]Training Ango (Avatar - All 4 Elements)[/] | updates={total_updates} "
        f"| champions_loaded={len(peer_models)}/4 | device={device} | resume={resumed}"
    )

    total_session_steps = total_updates * steps_per_update
    try:
        with _make_training_progress() as pbar:
            task_id = pbar.add_task("Ango (avatar)", total=total_session_steps)
            for upd in range(1, total_updates + 1):
                progress = upd / float(total_updates)
                effective_progress = 1.0 if resumed else progress
                session_steps = upd * steps_per_update
                cur_steps = start_step + session_steps
                stats = _run_ppo_rollout_and_update(
                    learner_elem=Element.AVATAR,
                    learner_model=model,
                    updater=updater,
                    vec_env=vec_env,
                    buffer=buffer,
                    pool=pool,
                    peer_models=peer_models if peer_models else None,
                    allowed_opp_elements=BASE_ELEMENTS,
                    warmup_bots=warmup_bots,
                    progress=effective_progress,
                    cfg=cfg,
                    device=device,
                    rng=rng,
                )
                pbar.update(task_id, advance=steps_per_update)

                if upd % cfg.snapshot_interval_rounds == 0 or upd == total_updates:
                    snap_path = ckpt_dir / f"avatar_snap_{cur_steps}.pt"
                    save_checkpoint(snap_path, model, element="avatar", step=cur_steps)
                    pool.add_snapshot(f"avatar:{cur_steps}", Element.AVATAR, cur_steps, snap_path)
                    save_checkpoint(
                        ckpt_dir / "avatar_latest.pt",
                        model,
                        element="avatar",
                        step=cur_steps,
                        optimizer_state_dict=updater.optimizer.state_dict(),
                    )

                if not resumed:
                    for frac, tag in MILESTONE_FRACTIONS:
                        if tag not in saved_milestones and progress >= frac:
                            save_checkpoint(
                                _milestone_path(ckpt_dir, "avatar", tag),
                                model,
                                element="avatar",
                                step=cur_steps,
                            )
                            saved_milestones.add(tag)

                eval_stats = _empty_eval_stats()
                if upd % cfg.eval_interval_rounds == 0 or upd == total_updates:
                    eval_stats = evaluate_vs_bot(
                        model,
                        Element.AVATAR,
                        "tactical",
                        Element.FIRE,
                        cfg,
                        device,
                        episodes=cfg.eval_episodes,
                        seed=cfg.seed + upd,
                    )

                elapsed = max(1e-6, time.perf_counter() - t_start)
                rec = {
                    "element": "avatar",
                    "round": upd,
                    "steps": cur_steps,
                    "progress": round(progress, 4),
                    "sps": round(session_steps / elapsed, 1),
                    **stats,
                    **eval_stats,
                }
                records.append(rec)

                if upd == 1 or upd % max(1, total_updates // 4) == 0 or upd == total_updates:
                    ev_wr = eval_stats["eval_win_rate"]
                    ev_str = f"{ev_wr:.0%}" if not np.isnan(ev_wr) else "—"
                    pbar.console.print(
                        f"  [avatar] upd {upd}/{total_updates} ({cur_steps:,} steps) "
                        f"| ret={stats['train_avg_return']:+.2f} | kl={stats['approx_kl']:.4f} "
                        f"| eval_wr={ev_str}"
                    )
    except KeyboardInterrupt:
        console.print("[yellow]Interrupted Ango — saving latest checkpoint & logs.[/]")

    latest_path = ckpt_dir / "avatar_latest.pt"
    save_checkpoint(
        latest_path,
        model,
        element="avatar",
        step=cur_steps,
        optimizer_state_dict=updater.optimizer.state_dict(),
    )
    _write_metrics_logs(records, logs_dir)
    return {
        "element": "avatar",
        "latest_checkpoint": str(latest_path),
        "start_step": start_step,
        "final_step": cur_steps,
        "cfg_preset": cfg.preset,
        "config": asdict(cfg.ppo),
    }
