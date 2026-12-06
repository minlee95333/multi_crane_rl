# Getting started

multi-crane-rl is a Python research simulator for evaluating multi-agent lift
scheduling policies. It provides a deterministic environment, heuristic
baselines, and a PyTorch MAPPO training pipeline. Results are simulator
outputs, not guidance for operating equipment or certifying a real job site.

## Install from a checkout

Use Python 3.10 or later. From an activated virtual environment:

```sh
git clone https://github.com/minlee95333/multi_crane_rl.git
cd multi_crane_rl
python -m pip install -e .
```

## Try a heuristic before training

```sh
multi-crane-rl demo --policy nearest --seed 101
multi-crane-rl baselines --seed-start 101 --seed-count 3
```

The demo prints one episode and a text schedule. The baselines command
compares heuristic policies across seeds without training a model. Keep the
scenario configuration and seed range the same when comparing policies.

For a training-and-evaluation example, see the [project README](https://github.com/minlee95333/multi_crane_rl/blob/main/README.md).
For API signatures and CLI options, see the [Python API](api.md) and
[command line](cli.md).

## Preview this documentation

```sh
python -m pip install -e ".[docs]"
python -m mkdocs serve
```

Run `python -m mkdocs build --strict` before opening a documentation PR. The
[contributor guide](https://github.com/minlee95333/multi_crane_rl/blob/main/CONTRIBUTING.md)
and [good first issues](good-first-issues.md) explain how to get involved.
