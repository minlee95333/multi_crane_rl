from __future__ import annotations

import copy
import csv
import json
import time
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np
import torch

from .env import CraneSchedulingEnv
from .mappo import MAPPOAgent, Transition
from .train import _rows_to_samples, evaluate, summarize

DEFAULT_LEVELS = [
    {"name": "L1_2C12L", "num_cranes": 2, "num_lifts": 12, "max_steps": 140},
    {"name": "L2_3C24L", "num_cranes": 3, "num_lifts": 24, "max_steps": 240},
    {"name": "L3_4C36L", "num_cranes": 4, "num_lifts": 36, "max_steps": 380},
]


def clone_cfg(cfg: Dict[str, Any]) -> Dict[str, Any]:
    return json.loads(json.dumps(cfg))


def apply_level(base_cfg: Dict[str, Any], level: Dict[str, Any], base_seed: int, seed_runs: int, episodes: int) -> Dict[str, Any]:
    cfg = clone_cfg(base_cfg)
    cfg.update({
        "num_cranes": int(level["num_cranes"]),
        "num_lifts": int(level["num_lifts"]),
        "max_steps": int(level.get("max_steps", cfg.get("max_steps", 220))),
        "base_seed": base_seed,
        "seed_runs": seed_runs,
        "train_episodes": episodes,
    })
    return cfg


def checkpoint_state(agent: MAPPOAgent) -> Dict[str, Any]:
    return {
        "actor": copy.deepcopy(agent.actor.state_dict()),
        "critic": copy.deepcopy(agent.critic.state_dict()),
        "stats": copy.deepcopy(agent.stats),
    }


def restore_checkpoint(agent: MAPPOAgent, state: Dict[str, Any]):
    agent.actor.load_state_dict(state["actor"])
    agent.critic.load_state_dict(state["critic"])
    agent.stats = state.get("stats", agent.stats)


def train_one_level(
    env: CraneSchedulingEnv,
    agent: MAPPOAgent,
    cfg: Dict[str, Any],
    episodes: int,
    level_name: str,
    seen_start: int,
    seen_count: int,
    eval_interval: int,
    select_best_checkpoint: bool = True,
) -> tuple[List[Dict[str, Any]], Dict[str, Any], Dict[str, Any] | None]:
    m = cfg.get("mappo", {})
    eps_start = float(m.get("eps_start", 0.35))
    eps_end = float(m.get("eps_end", 0.05))
    seed_runs = int(cfg.get("seed_runs", 10))
    base = int(cfg.get("base_seed", 101))
    train_log: List[Dict[str, Any]] = []
    best_eval: Dict[str, Any] | None = None
    best_state: Dict[str, Any] | None = None
    for ep in range(1, episodes + 1):
        seed = base + ((ep - 1) % max(1, seed_runs))
        obs, masks, glob = env.reset(seed)
        transitions: List[Transition] = []
        ep_reward = 0.0
        done = False
        while not done:
            eps = eps_start + (eps_end - eps_start) * (ep / max(1, episodes))
            actions, logps = agent.act(obs, masks, greedy=False, epsilon=eps)
            values = agent.value(np.stack([glob] * env.nC))
            prev_obs, prev_masks, prev_glob = obs.copy(), masks.copy(), glob.copy()
            obs, masks, glob, rewards, done, info = env.step(actions)
            ep_reward += float(np.sum(rewards))
            for ci in range(env.nC):
                transitions.append(Transition(ci, prev_obs[ci], prev_masks[ci], prev_glob, int(actions[ci]), float(logps[ci]), float(values[ci]), float(rewards[ci]), bool(done)))
        agent.update(transitions)
        s = env.summary()
        row = {
            "level": level_name,
            "ep": ep,
            "seed": seed,
            "makespan": s["makespan"],
            "done": s["done"],
            "total": s["total"],
            "reward": ep_reward,
            "soft": s["softInter"],
            "hardExecuted": s.get("hardExecuted", 0),
            "hardMask": s.get("hardMask", 0),
            "travel": s["travelTotal"],
            "setup": s["setupTotal"],
            "move": s["moveTotal"],
        }
        train_log.append(row)
        if select_best_checkpoint and (ep % max(1, eval_interval) == 0 or ep == episodes):
            probe = evaluate(CraneSchedulingEnv(cfg), agent, seen_start, seen_count)["mappo"]
            probe = dict(probe, ep=ep, level=level_name)
            if best_eval is None or probe["makespan"] < best_eval["makespan"]:
                best_eval = probe
                best_state = checkpoint_state(agent)
        if ep % max(1, episodes // 5) == 0:
            print(f"[{level_name}] ep={ep}/{episodes} makespan={s['makespan']:.1f} done={s['done']}/{s['total']} hardExecuted={s.get('hardExecuted',0)} seenBest={best_eval['makespan'] if best_eval else None} updates={agent.stats['updates']}", flush=True)
    return train_log, (best_eval or {}), best_state


def evaluate_level(agent: MAPPOAgent, cfg: Dict[str, Any], seen_start: int, seen_count: int, unseen_start: int, unseen_count: int) -> Dict[str, Any]:
    env = CraneSchedulingEnv(cfg)
    return {
        "seen": evaluate(env, agent, seen_start, seen_count),
        "unseen": evaluate(env, agent, unseen_start, unseen_count),
        "representative": {
            "mappo": env.run_policy("mappo", model=agent, seed=seen_start, greedy=True),
            "nearest": env.run_policy("nearest", model=agent, seed=seen_start, greedy=True),
        },
    }


def write_curve_csv(path: Path, rows: List[Dict[str, Any]]):
    cols = ["level", "ep", "seed", "makespan", "done", "total", "reward", "soft", "hardExecuted", "hardMask", "travel", "setup", "move"]
    with path.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=cols)
        w.writeheader()
        w.writerows(rows)


def run_curriculum(
    base_cfg: Dict[str, Any],
    episodes_per_level: List[int],
    outdir: str,
    base_seed: int = 101,
    seed_runs: int = 10,
    seen_start: int = 101,
    seen_count: int = 10,
    unseen_start: int = 301,
    unseen_count: int = 20,
    eval_interval: int = 0,
    select_best_checkpoint: bool = True,
    device: str = 'cpu',
) -> Dict[str, Any]:
    """Train 2C/12L -> 3C/24L -> 4C/36L while keeping the actor weights."""
    out = Path(outdir)
    out.mkdir(parents=True, exist_ok=True)
    levels = copy.deepcopy(DEFAULT_LEVELS)
    if len(episodes_per_level) != len(levels):
        raise ValueError(f'episodes_per_level must have {len(levels)} values, got {len(episodes_per_level)}')

    torch.manual_seed(base_seed)
    np.random.seed(base_seed)

    # Initialize on level 1; dimensions are intentionally level-invariant.
    cfg0 = apply_level(base_cfg, levels[0], base_seed, seed_runs, episodes_per_level[0])
    env0 = CraneSchedulingEnv(cfg0)
    obs, masks, glob = env0.reset(base_seed)
    agent = MAPPOAgent(obs_dim=obs.shape[-1], state_dim=glob.shape[-1], cfg=cfg0, device=device)

    t0 = time.time()
    all_curve: List[Dict[str, Any]] = []
    level_results: List[Dict[str, Any]] = []
    for level, episodes in zip(levels, episodes_per_level):
        cfg = apply_level(base_cfg, level, base_seed, seed_runs, episodes)
        # Keep latest cfg on the agent so PPO hyperparameters and saved checkpoint reflect the current stage.
        agent.cfg = cfg
        env = CraneSchedulingEnv(cfg)
        interval = eval_interval or max(1, episodes // 5)
        curve, best_eval, best_state = train_one_level(
            env, agent, cfg, episodes, level["name"],
            seen_start, seen_count, interval,
            select_best_checkpoint=select_best_checkpoint,
        )
        if best_state is not None and select_best_checkpoint:
            restore_checkpoint(agent, best_state)
        all_curve.extend(curve)
        ev = evaluate_level(agent, cfg, seen_start, seen_count, unseen_start, unseen_count)
        level_model_path = out / f"{level['name']}_best_model.pt"
        agent.save(str(level_model_path), extra={"level": level, "episodes": episodes, "bestCheckpointSeen": best_eval})
        item = {
            "level": level,
            "episodes": episodes,
            "config": cfg,
            "levelModelPath": str(level_model_path),
            "trainSummary": {
                "first10": summarize(_rows_to_samples(curve[:10])),
                "last20": summarize(_rows_to_samples(curve[-20:])),
                "best": min(curve, key=lambda r: r["makespan"]),
                "bestCheckpointSeen": best_eval,
            },
            **ev,
        }
        level_results.append(item)
        (out / "curriculum_mappo_result.json").write_text(json.dumps({"levels": level_results, "learningCurve": all_curve, "elapsedSec": time.time() - t0}, ensure_ascii=False, indent=2), encoding="utf-8")
        write_curve_csv(out / "curriculum_learning_curve.csv", all_curve)

    model_path = out / "curriculum_mappo_model.pt"
    agent.save(str(model_path), extra={"curriculumLevels": levels, "episodes": episodes_per_level})
    final = {"levels": level_results, "learningCurve": all_curve, "elapsedSec": time.time() - t0, "modelPath": str(model_path), "modelStats": agent.stats}
    (out / "curriculum_mappo_result.json").write_text(json.dumps(final, ensure_ascii=False, indent=2), encoding="utf-8")
    return final


def main(argv: Optional[List[str]] = None) -> int:
    import sys

    from .cli import main as cli_main
    return cli_main(['curriculum', *(sys.argv[1:] if argv is None else argv)])


if __name__ == "__main__":
    raise SystemExit(main())
