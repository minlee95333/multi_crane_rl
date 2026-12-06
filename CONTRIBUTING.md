# Contributing to multi-crane-rl

Thanks for being here. This project is a research code base in active development — small,
self-contained PRs are the easiest to review and the fastest to merge.

- **New here?** Pick an issue labelled [`good first issue`](https://github.com/minlee95333/multi_crane_rl/labels/good%20first%20issue). Each one lists the files it touches and a definition of done.
- **Found a bug?** Open an issue with the seed, config, and the command you ran. The scenario generator is deterministic, so a seed reproduces almost everything.
- **Have an idea?** Open an issue first for anything larger than a bug fix; it saves you from rewriting a PR.

## Set up a development environment

```bash
git clone https://github.com/minlee95333/multi_crane_rl.git
cd multi_crane_rl
python -m venv .venv && source .venv/bin/activate    # Windows: .venv\Scripts\activate
pip install -e ".[dev]"
pytest -q
```

CPU-only PyTorch is enough for every test and for the reference numbers.

## Layout

| Path | What lives there |
|---|---|
| `src/multi_crane_rl/` | the installable package (env, networks, learner, pipelines, CLI) |
| `tests/` | pytest suite; it imports the installed package, not `src/` by path |
| `examples/` | short scripts that show the public API |
| `dashboard/` | browser prototype + headless JS runners (Node 18+) |
| `artifacts/` | committed experiment outputs used by the README tables |
| `docs/` | packaging plan, good first issues, notes |

## Before you open a PR

```bash
pytest -q                       # must be green
ruff check src tests examples   # must be clean
ruff format --check src tests   # optional, but keep new files formatted
python -m build                 # optional; needs `pip install build`
```

Checklist:

- [ ] The change is described in the PR body, with the seed/command that shows the behaviour.
- [ ] New behaviour has a test in `tests/` (or an issue explaining why it cannot be tested).
- [ ] Public functions have a short docstring; the CLI has `--help` text for new options.
- [ ] No new runtime dependency unless it is discussed in the issue first (numpy/torch/PyYAML are the only ones shipped).
- [ ] No data or model files committed outside `artifacts/`, and no `.pt` files in `src/`.

## Coding conventions

- Python 3.10+, `from __future__ import annotations`, type hints on public functions.
- Keep the package importable without the repository: read defaults through `multi_crane_rl.config.load_config()`, never with paths relative to the repo root.
- Determinism matters: anything that consumes randomness must take a `seed` and route it through the environment or `torch.manual_seed`.
- The environment API (`reset`, `step`, `summary`) mirrors the browser implementation. If you change a metric name or a scenario detail, update `dashboard/curriculum_runs/crane_script.js` in the same PR, or open an issue explaining why the engines may diverge.

## Commit messages

Conventional-commit style prefixes are welcome, not required:

```
feat: add ONNX export for trained checkpoints
fix: keep soft exposure out of the completion reward
docs: explain the Candidate-K action space
test: cover radiusPriority determinism
```

## Reviewing and merging

One maintainer approval is enough for a `good first issue` PR. Expect a first reply within a
few days; if a PR goes quiet, a polite ping in the thread is fine.

## Code of conduct

Be kind and assume good faith. Harassment or personal attacks are not tolerated; see
[CODE_OF_CONDUCT.md](CODE_OF_CONDUCT.md).
