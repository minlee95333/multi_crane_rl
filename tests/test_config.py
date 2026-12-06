"""Tests for packaged configuration loading and overrides."""
from __future__ import annotations

import yaml

from multi_crane_rl import default_config, dump_config, load_config, make_env
from multi_crane_rl.config import deep_merge


def test_packaged_default_has_expected_sections():
    cfg = default_config()
    for key in ("num_cranes", "num_lifts", "candidate_k", "reward", "mappo"):
        assert key in cfg
    assert cfg["num_cranes"] == 3
    assert cfg["num_lifts"] == 24


def test_default_config_is_a_fresh_copy():
    first = default_config()
    first["num_cranes"] = 99
    assert default_config()["num_cranes"] == 3


def test_load_config_from_path(tmp_path):
    path = tmp_path / "custom.yaml"
    path.write_text("num_cranes: 5\nnum_lifts: 40\nreward:\n  p_move: -0.5\n", encoding="utf-8")
    cfg = load_config(str(path))
    assert cfg["num_cranes"] == 5
    assert cfg["reward"]["p_move"] == -0.5
    # missing keys fall back to nothing; they are simply absent
    assert "mappo" not in cfg


def test_load_config_keyword_overrides_are_recursive():
    cfg = load_config(reward={"p_move": -0.07})
    base = default_config()
    assert cfg["reward"]["p_move"] == -0.07
    assert cfg["reward"]["p_idle"] == base["reward"]["p_idle"]


def test_load_config_dotted_override():
    cfg = load_config(**{"mappo.hidden_dim": 128, "num_cranes": 4})
    assert cfg["mappo"]["hidden_dim"] == 128
    assert cfg["num_cranes"] == 4


def test_deep_merge_does_not_mutate_input():
    base = {"a": {"b": 1}}
    merged = deep_merge(base, {"a": {"c": 2}})
    assert merged == {"a": {"b": 1, "c": 2}}
    assert base == {"a": {"b": 1}}


def test_dump_config_round_trips():
    text = dump_config()
    assert yaml.safe_load(text)["num_lifts"] == 24


def test_make_env_applies_overrides():
    env = make_env(num_cranes=4, num_lifts=36, max_steps=380)
    assert env.nC == 4
    assert env.nL == 36
    assert env.max_steps == 380
