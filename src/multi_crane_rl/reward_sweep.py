"""Sweep reward-shaping coefficients (interference / move penalties) and report."""
from __future__ import annotations

import copy
import json
from pathlib import Path
from typing import Any, Dict, List, Sequence, Union

from .train import train


def parse_floats(text: Union[str, Sequence[float]]) -> List[float]:
    """Accept ``"-1,-3,-5"`` (CLI style) or an already-parsed sequence."""
    if isinstance(text, str):
        return [float(x.strip()) for x in text.split(',') if x.strip()]
    return [float(x) for x in text]


def _tag(p_inter: float, p_move: float) -> str:
    def fmt(v: float) -> str:
        return str(v).replace('-', 'm').replace('.', 'p')
    return f"pInter{fmt(p_inter)}_pMove{fmt(p_move)}"


def run_sweep(
    base_cfg: Dict[str, Any],
    episodes: int = 120,
    p_inter_soft: Union[str, Sequence[float]] = '-1,-3,-5',
    p_move: Union[str, Sequence[float]] = '-0.02,-0.05',
    outroot: str = 'outputs_sweep',
    device: str = 'cpu',
) -> List[Dict[str, Any]]:
    """Train one model per (``p_inter_soft``, ``p_move``) pair and collect metrics."""
    root = Path(outroot)
    root.mkdir(parents=True, exist_ok=True)
    rows: List[Dict[str, Any]] = []
    for p_inter in parse_floats(p_inter_soft):
        for p_move_value in parse_floats(p_move):
            cfg = copy.deepcopy(base_cfg)
            cfg.setdefault('reward', {})['p_inter_soft'] = p_inter
            cfg.setdefault('reward', {})['p_move'] = p_move_value
            outdir = root / _tag(p_inter, p_move_value)
            result = train(cfg, episodes=episodes, outdir=str(outdir), device=device)
            seen = result.get('seen', {})
            unseen = result.get('unseen', {})
            m_seen, n_seen = seen.get('mappo', {}), seen.get('nearest', {})
            m_unseen, n_unseen = unseen.get('mappo', {}), unseen.get('nearest', {})
            rows.append({
                'pInterSoft': p_inter,
                'pMove': p_move_value,
                'episodes': episodes,
                'outdir': str(outdir),
                'seenMakespan': m_seen.get('makespan'),
                'seenNearestMakespan': n_seen.get('makespan'),
                'seenImproveVsNearestPct': ((n_seen.get('makespan', 0) - m_seen.get('makespan', 0)) / n_seen.get('makespan', 1) * 100) if n_seen.get('makespan') else None,
                'seenSoft': m_seen.get('soft'),
                'seenHardExecuted': m_seen.get('hardExecuted'),
                'seenHardMask': m_seen.get('hardMask'),
                'seenMove': m_seen.get('move'),
                'unseenMakespan': m_unseen.get('makespan'),
                'unseenNearestMakespan': n_unseen.get('makespan'),
                'unseenImproveVsNearestPct': ((n_unseen.get('makespan', 0) - m_unseen.get('makespan', 0)) / n_unseen.get('makespan', 1) * 100) if n_unseen.get('makespan') else None,
                'unseenSoft': m_unseen.get('soft'),
                'unseenHardExecuted': m_unseen.get('hardExecuted'),
                'unseenHardMask': m_unseen.get('hardMask'),
                'unseenMove': m_unseen.get('move'),
            })
            (root / 'reward_sweep_summary.json').write_text(
                json.dumps(rows, ensure_ascii=False, indent=2), encoding='utf-8'
            )
    return rows
