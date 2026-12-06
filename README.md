# multi-crane-rl

**Multi-crane lift scheduling with MAPPO** — a small, readable PyTorch code base that learns how to schedule several 50-ton mobile cranes on one site so that every lift is completed with the shortest possible makespan, while hard safety-radius overlaps are never executed.

[![tests](https://img.shields.io/badge/tests-pytest%20%2B%20CI-informational?style=flat-square)](.github/workflows/test.yml)
[![python](https://img.shields.io/badge/python-3.10%2B-blue?style=flat-square)](pyproject.toml)
[![license](https://img.shields.io/badge/license-MIT-green?style=flat-square)](LICENSE)

One crane is one agent. The action is not a raw lift id but a **Candidate-K slot**, so a single shared actor keeps working when the number of lifts changes — which is what makes curriculum learning (2 cranes/12 lifts → 3/24 → 4/36) possible. Hard lifting-radius overlap is removed with an **action mask**; soft-radius exposure is priced into the **reward**.

```
협업 환경을 한국어로: [README.ko.md](README.ko.md)
```

## Install

```bash
pip install multi-crane-rl            # pulls CPU PyTorch, enough for everything here
```

> If the package is not on PyPI yet, install from a checkout with `pip install -e .` — everything below is identical.

For CUDA or Apple MPS, install the matching PyTorch build first (see [pytorch.org](https://pytorch.org/get-started/locally/)), then `pip install multi-crane-rl` — the engine picks the device with `--device cuda|mps|auto`.

From a checkout:

```bash
git clone https://github.com/minlee95333/multi_crane_rl.git
cd multi_crane_rl
pip install -e ".[dev]"
```

## Quick start

```bash
# 1. See what an episode looks like (no training, a heuristic policy)
multi-crane-rl demo

# 2. Baselines on 10 seeds — your first sanity check
multi-crane-rl baselines --seed-count 10

# 3. Train MAPPO (150 episodes ≈ 15 s on a laptop CPU)
multi-crane-rl train --episodes 150 --outdir outputs/train

# 4. Evaluate the checkpoint against the baselines on unseen seeds
multi-crane-rl evaluate --model outputs/train/pytorch_mappo_model.pt \
  --seed-start 201 --seed-count 30
```

`demo` prints an ASCII Gantt chart:

```
policy=nearest seed=101 done=24/24 makespan=337.8 min hardMask=11

  C1 |###############################################.............|
  C2 |############################################################|
  C3 |########################....................................|
    0                                                      337.8 min
```

Subcommands: `train`, `evaluate`, `baselines`, `demo`, `curriculum`, `repeat`, `sweep`, `compare`, `config`. `multi-crane-rl <command> --help` for options, and any config value can be overridden without editing a file:

```bash
multi-crane-rl baselines --set num_cranes=4 --set num_lifts=36 --set reward.p_move=-0.05
```

## Python API

```python
from multi_crane_rl import load_config, make_env, MAPPOAgent, train

cfg = load_config(num_cranes=3, num_lifts=24)      # packaged default, overridden
env = make_env(num_cranes=3, num_lifts=24)

obs, masks, state = env.reset(seed=101)            # obs: [cranes, K, 17]
result = env.run_policy("nearest", seed=101)
print(result["makespan"], result["hardMask"], result["done"], result["total"])

# train a policy, then evaluate it
out = train(cfg, episodes=150, outdir="outputs/train")
agent = MAPPOAgent.load(out["modelPath"])
print(env.run_policy("mappo", model=agent, seed=201)["makespan"])
```

The environment is deliberately plain Python (no Gymnasium dependency): `reset()` returns `(obs, masks, global_state)`, `step(actions)` returns `(obs, masks, global_state, rewards, done, info)`, and `summary()` returns the episode metrics (makespan, completion, travel/setup/move, soft exposure, `hardMask`, per-event schedule).

## Reference results

Stage-1, 3 cranes / 24 lifts, 150 training episodes, greedy evaluation. Lower makespan is better; `hardMask` counts hard overlaps that were blocked (never executed).

Seen seeds 101–110:

| policy | makespan | vs nearest | complete | hardMask | travel | setup |
|---|---:|---:|---:|---:|---:|---:|
| MAPPO | **305.6** | **−13.4 %** | 100 % | 9.9 | 16.4 | 119.0 |
| nearest | 353.1 | — | 100 % | 17.9 | 16.5 | 145.0 |
| radiusPriority | 348.7 | −1.2 % | 100 % | 17.8 | 17.7 | 141.0 |
| random | 345.2 | +2.2 % | 100 % | 15.3 | 21.6 | 142.0 |

Unseen seeds 201–230, same checkpoint:

| policy | makespan | vs nearest | complete | hardMask |
|---|---:|---:|---:|---:|
| MAPPO | 329.6 | −3.0 % | 100 % | 15.0 |
| nearest | 339.8 | — | 100 % | 14.5 |
| radiusPriority | 329.9 | −0.01 % | 100 % | 14.0 |

> **Honest status.** The 3-group repeated validation in [`artifacts/outputs_repeated/report_summary.md`](artifacts/outputs_repeated/report_summary.md) shows the seen-split gain is stable (+12.1 % vs nearest) but the unseen-split gain is **not** (−0.2 %, i.e. on par with nearest). Improving generalization is the most valuable open problem in this repo — see [issue label `good first issue`](https://github.com/minlee95333/multi_crane_rl/labels/good%20first%20issue) and [`docs/good-first-issues.md`](docs/good-first-issues.md). Numbers were produced on CPU and vary by a few percent between runs; the committed artifacts are the source of truth.

## How it works

- **Environment** (`env.py`) — a discrete-event site: cranes are points with a setup radius, lifts are points, one lift takes `fixed_duration` minutes, moving to a lift that is outside the setup radius costs `setup_time`. The scenario generator is a 32-bit LCG that is bit-identical to the browser dashboard, so Python and JS runs are seed-comparable.
- **Action space** — per crane, the K=5 most promising remaining lifts (`candidate_k`), scored by same-radius continuity, earliest finish, travel and soft risk. The actor outputs one of K logits, so its input dimension never depends on the number of lifts.
- **Hard safety constraint** — a lift whose actual lifting radius would overlap another crane's radius during an overlapping time window is masked out. If the chosen slot turns out infeasible, the env re-plans to another feasible lift before idling, so `hardExecuted` is always 0 and `hardMask` only counts blocked plans.
- **Soft constraint** — exposure inside `actual radius + soft_buffer` is allowed but penalized (`p_inter_soft`), which is what makes `sweep` interesting.
- **Learner** (`mappo.py`) — parameter-shared actor, centralized critic, GAE(λ), PPO clipped objective, ε-greedy exploration decay, best-checkpoint selection by seen-seed makespan.
- **Curriculum** (`curriculum.py`) — the same weights are re-used across 2C/12L → 3C/24L → 4C/36L because the observation and action shapes are level-invariant.

## Repository layout

```
multi_crane_rl/
├─ src/multi_crane_rl/     # the installable package (pip install multi-crane-rl)
│  ├─ env.py               # CraneSchedulingEnv, Crane, Lift
│  ├─ networks.py          # CandidateActor, CentralCritic
│  ├─ mappo.py             # MAPPOAgent (rollout, GAE-λ, PPO clip, save/load)
│  ├─ train.py             # train(), evaluate(), summarize()
│  ├─ evaluate.py          # evaluate a checkpoint on unseen seeds
│  ├─ baselines.py         # nearest / radiusPriority / random, demo episodes
│  ├─ curriculum.py        # 2C/12L → 3C/24L → 4C/36L
│  ├─ experiments.py       # repeated training for several episode budgets
│  ├─ repeated_validation.py  # 3 seed groups, aggregate report
│  ├─ reward_sweep.py      # reward coefficient grid
│  ├─ fair_compare.py      # browser-light vs PyTorch comparison
│  ├─ config.py            # load_config / make_env / packaged default
│  ├─ report.py            # text tables, ASCII Gantt
│  ├─ cli.py               # `multi-crane-rl` entry point
│  └─ data/config.yaml     # packaged default configuration
├─ tests/                  # pytest (env invariants, actor masking, CLI, config)
├─ examples/               # small runnable scripts
├─ docs/                   # packaging plan, good first issues, architecture notes
├─ dashboard/              # browser dashboard + headless JS runners
├─ artifacts/              # committed experiment outputs (models, curves, reports)
└─ pyproject.toml
```

## Browser dashboard

The original prototype still lives in [`dashboard/`](dashboard/) and is the visual reference for the Python engine (same LCG scenario generator, Q-learning baseline, in-browser light MAPPO):

```bash
cd dashboard
python app.py            # → http://localhost:8000/index.html
npm test                 # headless JS smoke test (needs Node 18+)
```

To publish a temporary URL: `python dashboard/deploy_temp.py` (localtunnel) or `python dashboard/deploy_ssh.py`. These tunnels are unauthenticated — do not leave them running with private data on the port.

## Development

```bash
pip install -e ".[dev]"
pytest -q                 # ~20 s on CPU
ruff check src tests examples
python -m build           # wheel + sdist in dist/
twine check dist/*
```

CI runs the test matrix (Python 3.10/3.11/3.12), `ruff`, a wheel build + install check, and the dashboard JS syntax/smoke tests.

Roadmap for the packaging work and the community plan: [`docs/packaging-roadmap.md`](docs/packaging-roadmap.md).

## Contributing

Contributions are welcome — issues labelled [`good first issue`](https://github.com/minlee95333/multi_crane_rl/labels/good%20first%20issue) are scoped to be mergeable in one sitting. Start with [CONTRIBUTING.md](CONTRIBUTING.md) and [`docs/good-first-issues.md`](docs/good-first-issues.md).

## Citation

If you use this code in academic work, cite it via [CITATION.cff](CITATION.cff) (`cite this repository` on GitHub) or:

```bibtex
@software{lee_multi_crane_rl,
  author  = {Lee, Seungmin},
  title   = {multi-crane-rl: Multi-crane lift scheduling with MAPPO},
  version = {0.1.0},
  year    = {2026},
  url     = {https://github.com/minlee95333/multi_crane_rl}
}
```

## License

MIT — see [LICENSE](LICENSE).
