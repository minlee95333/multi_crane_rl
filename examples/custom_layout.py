"""Use a different site layout — 4 cranes and 36 lifts — without editing a config file.

    python examples/custom_layout.py
"""
from __future__ import annotations

from multi_crane_rl import make_env
from multi_crane_rl.report import gantt_text

# Keyword overrides are merged into the packaged default config.
env = make_env(num_cranes=4, num_lifts=36, max_steps=380, reward={"p_move": -0.05})
result = env.run_policy("nearest", seed=301)

print(f"{result['done']}/{result['total']} lifts, makespan {result['makespan']:.1f} min, "
      f"hardMask {result['hardMask']}")
print()
print(gantt_text(result["events"], width=70))
