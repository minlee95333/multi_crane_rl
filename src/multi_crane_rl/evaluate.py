"""Evaluate a saved checkpoint with the MAPPO policy and the baselines."""
from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, Optional

from .env import CraneSchedulingEnv
from .mappo import MAPPOAgent
from .train import summarize

POLICIES = ['mappo', 'nearest', 'radiusPriority', 'random']


def evaluate_model(
    cfg: Dict[str, Any],
    model_path: str,
    seed_start: int = 201,
    seed_count: int = 30,
    policies: Optional[list] = None,
    device: str = 'cpu',
    include_representative: bool = True,
) -> Dict[str, Any]:
    """Run every policy on ``seed_count`` consecutive seeds starting at ``seed_start``.

    Returns the same JSON shape the committed artifacts use::

        {"seedStart": 201, "seedCount": 30, "out": {...}, "representative": {...}}
    """
    env = CraneSchedulingEnv(cfg)
    agent = MAPPOAgent.load(model_path, device=device)
    wanted = list(policies or POLICIES)
    out: Dict[str, Dict[str, float]] = {}
    representative: Dict[str, Any] = {}
    for pol in wanted:
        samples = []
        for seed in range(seed_start, seed_start + seed_count):
            sample = env.run_policy(pol, model=agent, seed=seed, greedy=True)
            samples.append(sample)
            if include_representative and seed == seed_start:
                representative[pol] = sample
        out[pol] = summarize(samples)
    result: Dict[str, Any] = {'seedStart': seed_start, 'seedCount': seed_count, 'out': out}
    if include_representative:
        result['representative'] = representative
    return result


def format_result(result: Dict[str, Any]) -> str:
    """Render an :func:`evaluate_model` result as a compact text table."""
    lines = [
        f"seeds {result['seedStart']}..{result['seedStart'] + result['seedCount'] - 1}",
        f"{'policy':<16}{'makespan':>10}{'complete%':>11}{'hardMask':>10}{'soft':>8}{'travel':>9}",
    ]
    for pol, m in result['out'].items():
        lines.append(
            f"{pol:<16}{m['makespan']:>10.2f}{m['completeRate']:>11.1f}"
            f"{m['hardMask']:>10.0f}{m['soft']:>8.2f}{m['travel']:>9.1f}"
        )
    return "\n".join(lines)


def write_result(result: Dict[str, Any], out: str) -> Path:
    """Write the evaluation JSON to ``out`` and return the path."""
    import json
    path = Path(out)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding='utf-8')
    return path
