"""Tests for the text reporting helpers."""
from __future__ import annotations

from multi_crane_rl.report import format_table, gantt_text, schedule_table, summary_table


def test_format_table_aligns_columns():
    out = format_table(["a", "bb"], [(1, 2), (10, 20)])
    lines = out.splitlines()
    assert lines[0].startswith("a")
    assert set(lines[1]) <= {"-", " "}
    assert lines[2].split()[0] == "1"
    assert lines[3].split()[0] == "10"


def test_gantt_text_marks_busy_buckets():
    events = [
        {"craneId": "C1", "liftId": "L1", "start": 0.0, "finish": 10.0},
        {"craneId": "C2", "liftId": "L2", "start": 10.0, "finish": 20.0},
    ]
    out = gantt_text(events, width=20)
    assert "C1" in out and "C2" in out
    assert "#" in out
    assert "20.0 min" in out


def test_gantt_text_handles_empty_events():
    assert gantt_text([]) == "(no scheduled lifts)"


def test_schedule_table_truncates():
    events = [
        {"craneId": "C1", "liftId": f"L{i}", "start": 0.0, "finish": 25.0, "sameRadius": True, "softConflict": 0}
        for i in range(5)
    ]
    out = schedule_table(events, limit=2)
    assert "L0" in out
    assert "3 more lifts" in out


def test_summary_table_renders_policies():
    out = summary_table({"nearest": {"makespan": 100.0, "completeRate": 100.0, "hardMask": 0, "soft": 1, "travel": 5}})
    assert "nearest" in out
    assert "100.00" in out
