# Browser dashboard (prototype)

The interactive prototype that the PyTorch engine is modelled on: a live 2D site simulation,
Gantt and replay, a Q-learning baseline, and a light in-browser MAPPO used to validate the design
before it was ported to Python.

```bash
cd dashboard
python app.py                 # → http://localhost:8000/index.html
npm test                      # headless JS syntax + smoke test (Node 18+)
python deploy_temp.py         # temporary public URL via localtunnel (unauthenticated!)
python deploy_ssh.py          # temporary public URL via an SSH reverse tunnel
```

## How it relates to the package

| | Dashboard (`dashboard/`) | Package (`src/multi_crane_rl/`) |
|---|---|---|
| Purpose | visual reference, fast iteration on the UI | research training engine |
| Learner | in-browser light MAPPO + Q-learning | PyTorch MAPPO (GAE-λ, PPO clip) |
| Scenario | same 32-bit LCG as `env.py`, so seeds match | same LCG |
| Comparison | `curriculum_runs/current_rl_validation_result.json` | `multi-crane-rl compare` reads both |

The two implementations are kept comparable on purpose: `multi-crane-rl compare` reads the
dashboard's `curriculum_runs/current_rl_validation_result.json` and the PyTorch summaries, and
writes `fair_comparison_report.md`. If you change a metric name or a scenario detail in one, change
it in the other in the same PR.

## Files

- `index.html` — the whole app (UI + inlined learning loop).
- `curriculum_runs/crane_script.js` — the same logic extracted for Node `vm`, used by the headless
  runners and by `npm test`.
- `curriculum_runs/run_stage.js`, `run_eval.js`, `current_rl_validation.js` — headless training and
  seen/unseen evaluation; results land in `curriculum_runs/*.json`.
- `curriculum_runs/pytorch_bundled_result.json` — a snapshot of
  `artifacts/outputs/pytorch_mappo_validation_result.json`, so the "load bundled PyTorch result"
  button works without a server root above `dashboard/`.
- `deploy_temp.py`, `deploy_ssh.py`, `run_deploy.sh`, `tunnel.js` — throwaway public hosting. No
  authentication: never expose anything private on the same port.
