"""Baseline policies (no training required).

``nearest`` and ``radiusPriority`` are the heuristics the browser dashboard and
the papers compare against; ``random`` is the lower bound. They are useful as a
one-command sanity check and as a reference for new policies.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, Optional, Sequence

from .env import CraneSchedulingEnv
from .train import summarize

BASELINE_POLICIES = ['nearest', 'radiusPriority', 'random']


def run_baselines(
    cfg: Dict[str, Any],
    policies: Sequence[str] = tuple(BASELINE_POLICIES),
    seed_start: int = 201,
    seed_count: int = 10,
    model: Optional[Any] = None,
) -> Dict[str, Dict[str, float]]:
    """Run each baseline policy over ``seed_count`` seeds and summarise the metrics."""
    env = CraneSchedulingEnv(cfg)
    out: Dict[str, Dict[str, float]] = {}
    for policy in policies:
        samples = [env.run_policy(policy, model=model, seed=seed) for seed in range(seed_start, seed_start + seed_count)]
        out[policy] = summarize(samples)
    return out


def save_baselines(result: Dict[str, Dict[str, float]], out: str, seed_start: int, seed_count: int) -> Path:
    path = Path(out)
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {'seedStart': seed_start, 'seedCount': seed_count, 'out': result}
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding='utf-8')
    return path


def demo_episode(cfg: Dict[str, Any], policy: str = 'nearest', seed: int = 101) -> Dict[str, Any]:
    """Run one episode with ``policy`` and return the full summary (events included)."""
    env = CraneSchedulingEnv(cfg)
    return env.run_policy(policy, seed=seed)


__all__ = ['BASELINE_POLICIES', 'run_baselines', 'save_baselines', 'demo_episode']
