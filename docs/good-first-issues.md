# Good first issues

Scoped work that a new contributor can finish in one sitting (roughly 1–3 hours, including
reading the code). Each one lists the files to touch and what "done" means, so a PR can be
reviewed without back-and-forth.

If you pick one up, comment on the issue (or open the issue with the title below if it does not
exist yet) so two people do not do the same work. `CONTRIBUTING.md` has the setup steps.

| # | Title | Label | Size |
|---|---|---|---|
| 1 | Add `multi-crane-rl schedule` to export a schedule as CSV | `good first issue`, `cli` | S |
| 2 | Add `multi-crane-rl inspect` to print checkpoint metadata | `good first issue`, `cli` | S |
| 3 | Property-based tests for the Candidate-K masks | `good first issue`, `testing` | M |
| 4 | Build an API reference with mkdocs-material | `good first issue`, `docs` | M |
| 5 | Add pre-commit + `ruff format` across the package | `good first issue`, `tooling` | M |

---

## 1. `multi-crane-rl schedule` — export a schedule as CSV

**Why.** `demo` prints the Gantt and the first 20 lifts, but anyone who wants to use the
schedule (a spreadsheet, a report, a plot) has to write Python. A one-command export is the most
requested kind of convenience.

**Where.**
- `src/multi_crane_rl/cli.py` — add a `schedule` subcommand next to `demo`.
- `src/multi_crane_rl/baselines.py` — reuse `demo_episode()` for the episode.
- `src/multi_crane_rl/report.py` — add a `write_schedule_csv(events, path)` helper.

**Definition of done.**
- `multi-crane-rl schedule --policy nearest --seed 101 --out schedule.csv` writes one row per
  lift event with: `craneId, liftId, start, finish, duration, travel, setup, move,
  sameRadius, softConflict, hardMask`.
- `--out -` prints the CSV to stdout.
- A test in `tests/test_cli.py` asserts the header row and that the row count equals the number
  of lifts.
- `multi-crane-rl schedule --help` explains the columns.

**Hint.** `env.summary()["events"]` already carries every column; the work is mostly argument
parsing and `csv.DictWriter`.

## 2. `multi-crane-rl inspect` — print checkpoint metadata

**Why.** Every experiment produces `.pt` files, and today the only way to know what is inside
one (config, episode count, seen/unseen makespan, "best checkpoint" info) is to load it in
Python. A small `inspect` command makes the `artifacts/` folder browsable.

**Where.**
- `src/multi_crane_rl/cli.py` — new subcommand.
- `src/multi_crane_rl/mappo.py` — reuse the `torch.load(..., weights_only=True)` path from
  `MAPPOAgent.load`; add a module-level `checkpoint_metadata(path) -> dict` if that keeps the
  CLI thin.

**Definition of done.**
- `multi-crane-rl inspect --model artifacts/outputs/pytorch_mappo_model.pt` prints version,
  `stats` (actor dim, critic dim, updates, crane type), the config summary
  (`num_cranes`, `num_lifts`, `candidate_k`, `train_episodes`), and `extra` keys if present.
- `--json` prints the same as machine-readable JSON.
- Loading still uses `weights_only=True`; the command must not execute pickled code.
- A test builds a tiny checkpoint with `MAPPOAgent.save` in `tmp_path` and asserts the printed
  fields.

**Hint.** `MAPPOAgent.load` reports the shapes from `ckpt["stats"]["actorDim"]`; the checkpoint
dict is `{actor, critic, cfg, stats, extra}`.

## 3. Property-based tests for the Candidate-K masks

**Why.** The safety guarantee ("a hard overlap is never executed") is the core claim of the
project and is currently tested on ten fixed seeds. Hypothesis finds the edge cases: a crane on
top of a lift, a single remaining lift, `K` larger than the number of lifts.

**Where.**
- `tests/test_env_properties.py` (new).
- `pyproject.toml` — add `hypothesis>=6` to the `dev` extra.

**Definition of done.**
- Given random but valid configs (cranes 1–5, lifts 1–40, `candidate_k` 1–8) and seeds:
  - every action mask row has at least one `True` while an unassigned lift exists;
  - `step()` never records an event with `hardMask > 0`;
  - every recorded `liftId` is assigned exactly once per episode;
  - `done_count()` never decreases.
- Each property has a `@given` test with a bounded `max_examples` (≤ 50) so the suite stays
  under ~30 s.
- `README`'s "Development" section mentions how to run property tests only, e.g.
  `pytest -q -k property`.

**Hint.** Build the strategy around `st.builds(CraneSchedulingEnv)` with `st.integers` for
`num_cranes`/`num_lifts`; the generator is deterministic given the seed, so failures shrink
well.

## 4. API reference with mkdocs-material

**Why.** The package is now installable, so the next step for outside users is browsable
documentation instead of reading `src/`. `pyproject.toml` already declares a `docs` extra
(`mkdocs-material`, `mkdocstrings[python]`).

**Where.**
- `mkdocs.yml` (new), `docs/api.md`, `docs/index.md`.
- `.github/workflows/docs.yml` (build on PR, deploy to GitHub Pages on `main`).

**Definition of done.**
- `mkdocs serve` renders: landing page (what it does + the quick-start commands), API page with
  `multi_crane_rl.env`, `.mappo`, `.train`, `.config`, `.baselines`, `.report`, and a CLI page.
- The nav links back to `README.md`, `CONTRIBUTING.md` and `docs/good-first-issues.md`.
- The docs build passes in CI on a PR (deploy on `main` only).
- At least the public functions have docstrings good enough to render without empty entries —
  open small PRs to fill missing ones if you like.

**Hint.** `mkdocstrings` needs `pip install -e ".[docs]"`; a minimal `mkdocs.yml` with
`theme: material` and the `mkdocstrings` plugin is enough.

## 5. pre-commit + `ruff format`

**Why.** Contributors currently run lint by hand, and formatting style is inconsistent between
files written at different times. One mechanical reformat plus a hook keeps future diffs clean.

**Where.**
- `.pre-commit-config.yaml` (new), `pyproject.toml` (`[tool.ruff.format]` if needed), all files
  under `src/`, `tests/`, `examples/`.

**Definition of done.**
- `.pre-commit-config.yaml` runs `ruff check --fix` and `ruff format` on commit, and
  `end-of-file-fixer` / `trailing-whitespace` from `pre-commit-hooks`.
- One commit contains only the mechanical `ruff format` output (keep it separate from logic, so
  reviewers can skip it with "hide whitespace").
- CI has a `ruff format --check` step.
- `CONTRIBUTING.md` mentions `pre-commit install`.

**Hint.** Agree with the maintainer first (open an issue): the reformat touches ~15 files and
should not be mixed with behaviour changes.

---

## Not a first issue (but help is very welcome)

- **Improve generalization to unseen seeds.** In the 3-group repeated validation MAPPO is on par
  with `nearest` on unseen layouts (see `artifacts/outputs_repeated/report_summary.md`).
  Ideas: domain randomisation of site size, entropy bonus scheduling, evaluation on more seeds,
  a graph or attention encoder for candidate features. This is a research task — expect to run
  several experiments (`multi-crane-rl repeat`, `sweep`) before a conclusion.
- **Gymnasium wrapper** (`multi_crane_rl/wrappers.py`, optional extra) so the env can be used
  with standard RL libraries. Needs a decision on how to expose the Candidate-K action space.
- **ONNX export** for checkpoints, so the browser dashboard and other runtimes can reuse a
  trained policy without PyTorch.
