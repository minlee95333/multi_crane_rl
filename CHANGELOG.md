# Changelog

All notable changes to this project are documented here.
The format follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/) and the project
uses [Semantic Versioning](https://semver.org/).

## [Unreleased]

### Planned

- Gymnasium-compatible wrapper (`multi_crane_rl.wrappers`) behind an optional extra.
- ONNX export for trained checkpoints.
- API reference built with mkdocs-material and docstrings.
- Improve MAPPO generalization on unseen seeds (currently on par with `nearest`).

## [0.1.0] - 2026-12-06

First public packaging of the PyTorch MAPPO engine. The research code is unchanged in
behaviour; it now ships as an installable package with a stable import name and a CLI.

### Added

- `pyproject.toml` (hatchling) — `pip install multi-crane-rl`, `pip install -e ".[dev]"`.
- `src/multi_crane_rl/` package with the environment, networks, MAPPO agent, training and
  evaluation pipelines, curriculum learning, repeated validation, reward sweep and the
  browser-vs-PyTorch comparison.
- `multi_crane_rl.config` — `load_config()`, `make_env()`, `deep_merge()`, plus a packaged
  `data/config.yaml` so an installed package works without the repository.
- `multi-crane-rl` CLI with `train`, `evaluate`, `baselines`, `demo`, `curriculum`, `repeat`,
  `sweep`, `compare` and `config`; `--set key=value` overrides any config value.
- `multi_crane_rl.report` — dependency-free text tables and an ASCII Gantt chart.
- `tests/` for CLI, config, reporting and package metadata, alongside the existing env and
  actor-mask regression tests.
- `examples/`, `docs/`, CONTRIBUTING, CODE_OF_CONDUCT, CITATION.cff, issue/PR templates and a
  release workflow (PyPI trusted publishing).

### Changed

- **Breaking:** the import package is now `multi_crane_rl`; `python_mappo/` no longer exists.
  `python -m multi_crane_rl.train` keeps working, and `python -m python_mappo.train` becomes
  `python -m multi_crane_rl.train`.
- Committed experiment outputs moved from `python_mappo/outputs*` to `artifacts/`.
- The browser dashboard moved from the repository root to `dashboard/` (`app.py`, `index.html`,
  `curriculum_runs/`, deploy scripts, `package.json`).
- npm scripts no longer wrap the Python engine; use the `multi-crane-rl` CLI instead.
- `requirements.txt` now just points at `pip install -e ".[dev]"` with the CPU PyTorch index.
- CI installs the package instead of individual requirements, and adds a lint job and a
  build/install check.

### Removed

- `node_modules/` from version control (it was committed; `dashboard/node_modules` is
  gitignored and installed with `npm install`).
- `python_mappo/README.md`; its content is merged into `README.ko.md` and `README.md`.
