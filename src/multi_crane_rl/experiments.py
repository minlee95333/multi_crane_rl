"""Repeat training for several episode budgets and keep a summary per budget."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List

from .train import train


def run_experiments(
    cfg: Dict[str, Any],
    episodes_list: List[int],
    outroot: str,
    device: str = 'cpu',
) -> List[Dict[str, Any]]:
    """Train one run per entry of ``episodes_list`` under ``outroot/ep<N>``."""
    root = Path(outroot)
    root.mkdir(parents=True, exist_ok=True)
    summary: List[Dict[str, Any]] = []
    for ep in episodes_list:
        outdir = root / f'ep{ep}'
        result = train(cfg, episodes=ep, outdir=str(outdir), device=device)
        row = {
            'episodes': ep,
            'outdir': str(outdir),
            'modelPath': result.get('modelPath'),
            'seen': result.get('seen', {}).get('mappo', {}),
            'unseen': result.get('unseen', {}).get('mappo', {}),
            'seenNearest': result.get('seen', {}).get('nearest', {}),
            'unseenNearest': result.get('unseen', {}).get('nearest', {}),
            'best': result.get('trainSummary', {}).get('best'),
            'bestCheckpointSeen': result.get('trainSummary', {}).get('bestCheckpointSeen'),
        }
        summary.append(row)
        (root / 'episode_experiment_summary.json').write_text(
            json.dumps(summary, ensure_ascii=False, indent=2), encoding='utf-8'
        )
    return summary
