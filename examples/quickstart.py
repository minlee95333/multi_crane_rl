"""Run one episode with a baseline, then train a short MAPPO policy.

    python examples/quickstart.py
"""
from __future__ import annotations

from multi_crane_rl import MAPPOAgent, load_config, make_env, train

cfg = load_config()                      # packaged default: 3 cranes / 24 lifts
env = make_env()

baseline = env.run_policy("nearest", seed=101)
print(f"nearest  : makespan={baseline['makespan']:.1f} min  "
      f"done={baseline['done']}/{baseline['total']}  hardMask={baseline['hardMask']}")

result = train(cfg, episodes=30, outdir="outputs/quickstart", device="cpu")
agent = MAPPOAgent.load(result["modelPath"])
trained = env.run_policy("mappo", model=agent, seed=201, greedy=True)
print(f"mappo    : makespan={trained['makespan']:.1f} min  "
      f"done={trained['done']}/{trained['total']}  hardMask={trained['hardMask']}")
print(f"checkpoint: {result['modelPath']}")
