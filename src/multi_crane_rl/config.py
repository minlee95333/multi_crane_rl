"""Configuration helpers.

The packaged default lives in ``multi_crane_rl/data/config.yaml`` so that
``pip install multi-crane-rl`` gives you a working configuration without the
repository checkout. Pass ``path=`` to load your own file, or keyword
overrides such as ``load_config(num_cranes=4, reward={'p_move': -0.05})``.
"""
from __future__ import annotations

import copy
from importlib import resources
from typing import Any, Dict, Mapping, Optional

import yaml

CONFIG_RESOURCE = 'data/config.yaml'


def default_config_text() -> str:
    """Return the packaged default ``config.yaml`` as text."""
    return resources.files('multi_crane_rl').joinpath(CONFIG_RESOURCE).read_text(encoding='utf-8')


def default_config() -> Dict[str, Any]:
    """Return the packaged default configuration as a fresh dict."""
    return yaml.safe_load(default_config_text())


def deep_merge(base: Mapping[str, Any], overrides: Mapping[str, Any]) -> Dict[str, Any]:
    """Recursively merge ``overrides`` into a copy of ``base``."""
    out: Dict[str, Any] = copy.deepcopy(dict(base))
    for key, value in overrides.items():
        if isinstance(value, Mapping) and isinstance(out.get(key), Mapping):
            out[key] = deep_merge(out[key], value)
        else:
            out[key] = copy.deepcopy(value)
    return out


def load_config(path: Optional[str] = None, **overrides: Any) -> Dict[str, Any]:
    """Load a YAML config, falling back to the packaged default.

    Parameters
    ----------
    path:
        Optional path to a YAML file. ``None`` uses the packaged default.
    **overrides:
        Top-level or nested keys merged on top of the loaded config.
        Nested sections can be given as dicts, e.g. ``reward={'p_move': -0.05}``
        or with dotted keys, e.g. ``**{'mappo.hidden_dim': 128}``.
    """
    if path is None:
        cfg = default_config()
    else:
        with open(path, 'r', encoding='utf-8') as fh:
            cfg = yaml.safe_load(fh) or {}
    if overrides:
        cfg = deep_merge(cfg, _expand_dotted(overrides))
    return cfg


def _expand_dotted(overrides: Mapping[str, Any]) -> Dict[str, Any]:
    """Turn ``{'reward.p_move': -0.05}`` into ``{'reward': {'p_move': -0.05}}``."""
    expanded: Dict[str, Any] = {}
    for key, value in overrides.items():
        if '.' not in key:
            if isinstance(value, Mapping) and isinstance(expanded.get(key), Mapping):
                expanded[key] = deep_merge(expanded[key], value)
            else:
                expanded[key] = value
            continue
        parts = key.split('.')
        cursor = expanded
        for part in parts[:-1]:
            nxt = cursor.get(part)
            if not isinstance(nxt, dict):
                nxt = {}
                cursor[part] = nxt
            cursor = nxt
        cursor[parts[-1]] = value
    return expanded


def make_env(**overrides: Any):
    """Create a :class:`multi_crane_rl.env.CraneSchedulingEnv` from the default config.

    >>> env = make_env(num_cranes=4, num_lifts=36)  # doctest: +SKIP
    """
    from .env import CraneSchedulingEnv

    return CraneSchedulingEnv(load_config(**overrides))


def dump_config(cfg: Optional[Dict[str, Any]] = None) -> str:
    """Serialise a config dict (default: the packaged config) to YAML text."""
    return yaml.safe_dump(cfg if cfg is not None else default_config(), sort_keys=False, allow_unicode=True)
