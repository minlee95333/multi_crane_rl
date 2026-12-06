# Python API

The package root exports `load_config`, `make_env`, `MAPPOAgent`, and
`train`; use these names for the common path from configuration to training.
Use the modules below for the related evaluation and reporting helpers.

## Configuration

`load_config` reads the packaged defaults or a supplied config file, then
applies overrides. `make_env` creates an environment from that configuration.

::: multi_crane_rl.config
    options:
      members: [load_config, make_env, dump_config]

## Environment

`CraneSchedulingEnv.reset` produces observations, action masks, and global
state. `step` accepts an action per agent and returns the next observation,
mask, state, rewards, done flag, and info. `summary` returns episode metrics
and event records. Use the reset seed for reproducible scenarios.

::: multi_crane_rl.env.CraneSchedulingEnv
    options:
      members: [reset, step, run_policy, summary]

## Learning agent

`MAPPOAgent` combines a shared actor with a centralized critic. The
`save` and `load` methods persist and restore the model checkpoint; use only
checkpoints from sources you trust.

::: multi_crane_rl.mappo.MAPPOAgent
    options:
      members: [save, load]

## Training and evaluation

`train` runs the training loop and returns checkpoint and metric metadata.
`evaluate` compares the learner and heuristic policies over the supplied seeds. `summarize` aggregates
episode results rather than rerunning a policy.

::: multi_crane_rl.train
    options:
      members: [train, evaluate, summarize]

## Heuristic baselines

`run_baselines` evaluates heuristic policies without fitting a model.
`demo_episode` runs one policy on one seed; `save_baselines` writes the
comparison result as JSON.

::: multi_crane_rl.baselines
    options:
      members: [run_baselines, demo_episode, save_baselines]

## Reports

Text formatters accept result or event data without requiring a plotting
dependency. `summary_table` compares policy metrics; `gantt_text` and
`schedule_table` present events from a completed run.

::: multi_crane_rl.report
    options:
      members: [summary_table, gantt_text, schedule_table]
