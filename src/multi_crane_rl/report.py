"""Plain-text reporting helpers (no plotting dependency)."""
from __future__ import annotations

from typing import Any, Dict, Iterable, List, Sequence


def format_table(headers: Sequence[str], rows: Iterable[Sequence[Any]], indent: str = "") -> str:
    """Render a simple fixed-width text table."""
    cells: List[List[str]] = [[str(h) for h in headers]] + [[str(c) for c in row] for row in rows]
    widths = [max(len(row[i]) for row in cells) for i in range(len(headers))]
    out = []
    for idx, row in enumerate(cells):
        line = "  ".join(cell.ljust(widths[i]) for i, cell in enumerate(row))
        out.append(indent + line.rstrip())
        if idx == 0:
            out.append(indent + "  ".join("-" * w for w in widths))
    return "\n".join(out)


def gantt_text(events: List[Dict[str, Any]], width: int = 60) -> str:
    """Draw an ASCII Gantt chart from ``env.summary()['events']``."""
    if not events:
        return "(no scheduled lifts)"
    makespan = max(float(e.get('finish', 0.0)) for e in events) or 1.0
    cranes = sorted({str(e.get('craneId', '?')) for e in events})
    rows = []
    for crane in cranes:
        line = ['.'] * width
        for e in events:
            if str(e.get('craneId')) != crane:
                continue
            start = int(float(e.get('start', 0.0)) / makespan * width)
            finish = max(start + 1, int(round(float(e.get('finish', 0.0)) / makespan * width)))
            for i in range(max(0, start), min(width, finish)):
                line[i] = '#'
        rows.append(f"{crane:>4} |{''.join(line)}|")
    axis = f"    0{' ' * max(0, width - len(str(round(makespan, 1))) - 1)}{round(makespan, 1)} min"
    return "\n".join(rows + [axis])


def schedule_table(events: List[Dict[str, Any]], limit: int = 20) -> str:
    """Render the first ``limit`` scheduled lifts as a table."""
    rows = [
        (
            e.get('craneId', ''),
            e.get('liftId', ''),
            f"{float(e.get('start', 0.0)):.1f}",
            f"{float(e.get('finish', 0.0)):.1f}",
            'yes' if e.get('sameRadius') else 'no',
            int(e.get('softConflict', 0)),
        )
        for e in events[:limit]
    ]
    table = format_table(["crane", "lift", "start", "finish", "sameRadius", "soft"], rows)
    if len(events) > limit:
        table += f"\n... {len(events) - limit} more lifts"
    return table


def summary_table(result: Dict[str, Dict[str, float]]) -> str:
    """Render a ``{policy: summary}`` mapping as a table."""
    rows = [
        (
            policy,
            f"{m.get('makespan', 0):.2f}",
            f"{m.get('completeRate', 0):.1f}",
            f"{m.get('hardMask', 0):.0f}",
            f"{m.get('soft', 0):.2f}",
            f"{m.get('travel', 0):.1f}",
        )
        for policy, m in result.items()
    ]
    return format_table(["policy", "makespan", "complete%", "hardMask", "soft", "travel"], rows)
