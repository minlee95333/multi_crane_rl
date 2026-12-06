"""Compare the heuristic baselines over several seeds.

    python examples/baselines.py
"""
from __future__ import annotations

from multi_crane_rl import make_env
from multi_crane_rl.baselines import run_baselines
from multi_crane_rl.config import load_config
from multi_crane_rl.report import summary_table

cfg = load_config()
env = make_env()
results = run_baselines(cfg, seed_start=201, seed_count=10)

print(summary_table(results))
print()
print("lower makespan is better; hardMask counts blocked hard overlaps (never executed)")

sample = env.run_policy("radiusPriority", seed=201)
print(f"\nradiusPriority on seed 201: {sample['done']}/{sample['total']} lifts, "
      f"makespan {sample['makespan']:.1f} min")
