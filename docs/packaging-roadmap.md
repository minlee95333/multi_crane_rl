# Packaging and community roadmap

Maintainer notes on how `multi_crane_rl` became the installable package `multi-crane-rl`, what is
still open, and the checklist for the first PyPI release. Written for whoever picks this up next
(including future me).

## 1. Starting point (audit, 2026-12-06)

| Item | Before |
|---|---|
| Distribution | none — no `pyproject.toml`, no `setup.py`; only `requirements.txt` (`torch`, `numpy`, `pyyaml`, `pytest`, unpinned, `--extra-index-url` for CPU wheels) |
| Import package | `python_mappo/` (flat, no `__init__` content, modules imported both as `env` and `.env` through `try/except ImportError`) |
| Tests | `python_mappo/tests` with a `sys.path` hack in `conftest.py` that only works from the repo root |
| Weights | `~5 MB` of `.pt` files committed inside the package directory (`outputs*`, `archive`) |
| Dashboard | `index.html` (118 KB), `curriculum_runs/`, `app.py`, deploy scripts at the repo root |
| Node deps | `node_modules/` committed: 238 of the 382 tracked files |
| README | Korean only, 173 lines, no install section, no version, no CI badge |
| CI | pytest on 3.11/3.12 + JS syntax — no lint, no build check |
| Version | no `__version__`, no entry points, no CHANGELOG, no CONTRIBUTING |

Root causes that blocked `pip install`: no build backend, import-time path assumptions, config
loaded with `Path(__file__).with_name("config.yaml")` from the source tree, and no package data.

## 2. What this branch does (P0)

```
pyproject.toml            hatchling, dynamic version from __version__, CLI entry point
src/multi_crane_rl/       the package (env, networks, mappo, train, evaluate, baselines,
                          curriculum, experiments, repeated_validation, reward_sweep,
                          fair_compare, config, report, cli, data/config.yaml, py.typed)
tests/                    imports the installed package — no sys.path hack
examples/                 quickstart, baselines, custom layout
docs/                     this file + good-first-issues
dashboard/                the browser prototype and headless JS runners (not in the wheel)
artifacts/                the committed experiment outputs the README quotes
.github/                  CI (test matrix, ruff, build+install check, dashboard), release workflow,
                          issue forms, PR template
CONTRIBUTING.md, CODE_OF_CONDUCT.md, CHANGELOG.md, CITATION.cff, README.md (EN), README.ko.md
```

Design decisions and why:

1. **Distribution `multi-crane-rl`, import `multi_crane_rl`.** `python_mappo` described the
   folder, not the project; PyPI normalises `-` and `_`, so the name is claimed once. The name was
   unregistered on PyPI at the time of writing (HTTP 404 for `multi-crane-rl`, `multicrane-rl`,
   `crane-sched`) — publishing early keeps it that way.
2. **`src/` layout.** It makes "the tests pass only because the repo is on `sys.path`" impossible,
   which is the class of bug that breaks a first release.
3. **hatchling, static `__version__` read by regex.** No build-time import of torch, so `python
   -m build` works in an isolated environment without a 200 MB dependency.
4. **Config as package data** (`data/config.yaml`) read with `importlib.resources`, so an
   installed package needs no checkout.
5. **Model weights are not package data.** They live in `artifacts/` and are quoted by the README;
   the wheel is 38 KB. A future `multi-crane-rl download-artifacts` could fetch them from a GitHub
   release instead of git.
6. **The dashboard stays a separate JS app** under `dashboard/`. It is the visual reference and the
   source of the second implementation for `fair_compare`; bundling it in the Python wheel would
   double the maintenance surface. The npm scripts no longer wrap the Python engine — the CLI does
   that better.
7. **No `python_mappo` compatibility shim.** There are no external users of the old import path
   yet; a shim would be permanent scaffolding for a one-time rename. `CHANGELOG.md` records the
   break.
8. **Library functions first, CLI second.** Every CLI command is a thin wrapper, so contributors
   can test behaviour without subprocesses (`tests/test_cli.py` does both).

## 3. Verification done on this branch

Environment: Python 3.12.16, torch 2.15.0+cpu, numpy 2.5.4, PyYAML 6.0.3, hatchling 1.33.0.

| Check | Result |
|---|---|
| `pip install -e .` | OK |
| `pytest -q` | 30 passed in ~9 s |
| `ruff check src tests examples` | All checks passed |
| `python -m build` | wheel 38 KB + sdist 46 KB |
| `twine check dist/*` | PASSED (both) |
| Wheel contents | 23 entries; `multi_crane_rl/data/config.yaml` and `py.typed` present; no `.pt`, no `artifacts/` |
| Install the wheel (no deps), run from outside the repo | `multi-crane-rl --version`, `demo`, and the full pytest suite pass |
| `multi-crane-rl train --episodes 150` | 17 s CPU; seen makespan 299.3 vs `nearest` 353.1 (same ordering as the committed artifacts) |
| `evaluate`, `baselines`, `curriculum`, `repeat`, `sweep`, `compare` | all run end to end (tiny budgets) |
| Dashboard JS smoke test | **not run here** — no `node` in the build environment; CI covers it |

`python_mappo` → `multi_crane_rl` renames are mechanical (`git mv`), so `git log --follow` still
traces each module.

## 4. First PyPI release (P1)

Done in this branch: metadata, entry point, LICENSE, README with install section, release workflow
with PyPI **trusted publishing** (no long-lived token).

Still to do by the maintainer:

1. Merge `feat/pypi-packaging` to `main` (CI must be green).
2. On PyPI: *Your projects → Publishing → Add a new pending publisher* →
   owner `minlee95333`, repository `multi_crane_rl`, workflow `release.yml`, environment `pypi`.
   Create the `pypi` environment in GitHub → Settings → Environments.
3. Dry run on TestPyPI (`python -m build && twine upload -r testpypi dist/*`, then
   `pip install -i https://test.pypi.org/simple/ multi-crane-rl`), or push a pre-release tag
   `v0.1.0rc1` to exercise the workflow.
4. `git tag v0.1.0 && git push origin v0.1.0` → build job, PyPI publish job, GitHub release.
5. After the first publish:
   - add the PyPI badge to `README.md` (left out on purpose so it is not broken before release);
   - archive the release on Zenodo from the GitHub release and add the DOI to `CITATION.cff`;
   - `pip install multi-crane-rl` in a clean venv as an outside user would, then run
     `multi-crane-rl demo`.
6. Versioning: stay on `0.x` while the API can move. Each release: bump `__version__` in
   `src/multi_crane_rl/__init__.py`, add a `CHANGELOG.md` section, tag `vX.Y.Z`.

Release cadence suggestion: one release per merged milestone, not per PR.

## 5. Contributor funnel (P2 — the 20-contributor goal)

What is already in place: issue forms (bug/feature), PR template with a checklist, CODE_OF_CONDUCT,
CONTRIBUTING with a 5-minute setup, five scoped good first issues in
[`good-first-issues.md`](good-first-issues.md), and an honest "current status" note in the README
(a known generalization gap is a better invitation than a perfect-looking result).

Next steps, in order of return on effort:

1. **Turn the five items into GitHub issues** with the labels below and the "good first issue"
   text verbatim, plus `help wanted` on the research items. A labelled issue is what an outsider
   actually filters for.
2. **Labels**: `good first issue`, `help wanted`, `bug`, `docs`, `testing`, `cli`, `env`,
   `research`, `needs triage`, `needs design`.
3. **Response discipline**: first reply within 3 days, review within a week. Time-to-first-review
   is the single number that decides whether a first-time contributor comes back.
4. **A "start here" path**: one issue that touches only docs, one that touches only tests, one that
   touches only the CLI, so the first PR does not require understanding MAPPO.
5. **Show the API**: two or three extra examples (custom site layout exists; add ONNX export and a
   policy-comparison notebook) so people can build something without reading `env.py`.
6. **Monthly first-timers window**: reserve one week per month for first-time PRs only, and thank
   contributors in the release notes.
7. **Track**: issues opened/closed, unique first-time contributors, PRs merged per month,
   time-to-first-review, CI flake rate. Adjust which issues get seeded based on what people pick.

## 6. Quality and research backlog (P3)

- **Generalization gap**: unseen makespan is on par with `nearest` (`artifacts/outputs_repeated`).
  Candidates: site-size randomisation, entropy schedule, more evaluation seeds, attention over
  candidate features. Needs `repeat`/`sweep` runs, not just code.
- **Gymnasium wrapper** so the env can be used with standard RL tooling (decide how to expose the
  Candidate-K action space).
- **ONNX export** so a trained policy can run in the dashboard without PyTorch.
- **Docs site** (mkdocs-material + mkdocstrings) and a `docs/architecture.md` that walks one
  episode step by step.
- **CI split**: keep the fast suite on every PR, move training-length benchmarks to a nightly job.

## 7. Risks and open questions

- **RMS of torch**: `torch>=2.0` is a hard dependency (~200 MB CPU). Documented, not solvable with
  an extra because pip cannot pick an index per extra. If it becomes a problem, publish a
  `multi-crane-rl-lite` env-only distribution.
- **Binary artifacts in git**: 5.5 MB today. If it grows past ~50 MB, move to Git LFS or release
  assets and add a download command.
- **Python/JS drift**: two implementations of the same environment. Guardrails: same LCG,
  `fair_compare`, CI smoke test. Rule in `CONTRIBUTING.md`: a metric rename touches both.
- **Name squatting**: mitigate by publishing 0.1.0 promptly.
- **Maintainer bandwidth**: keep every issue one-review sized; prefer closing an issue with a note
  over leaving it open for months.
