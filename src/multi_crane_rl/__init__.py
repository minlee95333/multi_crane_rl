"""Multi-crane lift scheduling with MAPPO.

A small, readable research code base for scheduling 50-ton mobile cranes with
multi-agent PPO: one crane is one agent, the action space is a Candidate-K slot
so the actor stays valid while the number of lifts changes, hard safety
overlaps are removed with an action mask and soft overlaps are priced into the
reward.

Quick start
-----------
>>> from multi_crane_rl import make_env, load_config, MAPPOAgent
>>> env = make_env()
>>> baseline = env.run_policy("nearest", seed=101)
>>> round(baseline["makespan"], 2)  # doctest: +SKIP

Command line
------------
``multi-crane-rl --help`` lists the training, evaluation and reporting commands.
"""
from __future__ import annotations

__version__ = "0.1.0"

from .config import (  # noqa: E402
    CONFIG_RESOURCE,
    deep_merge,
    default_config,
    default_config_text,
    dump_config,
    load_config,
    make_env,
)
from .env import Crane, CraneSchedulingEnv, Lift  # noqa: E402
from .mappo import MAPPOAgent, Transition  # noqa: E402
from .networks import CandidateActor, CentralCritic  # noqa: E402
from .train import evaluate, summarize, train  # noqa: E402

__all__ = [
    "__version__",
    "CONFIG_RESOURCE",
    "CandidateActor",
    "CentralCritic",
    "Crane",
    "CraneSchedulingEnv",
    "Lift",
    "MAPPOAgent",
    "Transition",
    "deep_merge",
    "default_config",
    "default_config_text",
    "dump_config",
    "evaluate",
    "load_config",
    "make_env",
    "summarize",
    "train",
]
