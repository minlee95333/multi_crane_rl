"""Tests for the command line interface and package metadata."""
from __future__ import annotations

import subprocess
import sys

import pytest

from multi_crane_rl import __version__
from multi_crane_rl.cli import main


def test_version_flag_exits_zero(capsys):
    with pytest.raises(SystemExit) as excinfo:
        main(["--version"])
    assert excinfo.value.code == 0
    assert __version__ in capsys.readouterr().out


def test_config_command_prints_packaged_yaml(capsys):
    assert main(["config"]) == 0
    out = capsys.readouterr().out
    assert "num_cranes: 3" in out
    assert "mappo:" in out


def test_config_command_writes_file(tmp_path):
    target = tmp_path / "config.yaml"
    assert main(["config", "--write", str(target)]) == 0
    assert target.exists()
    assert "candidate_k" in target.read_text(encoding="utf-8")


def test_demo_command_prints_gantt(capsys):
    assert main(["demo", "--set", "num_cranes=2", "--set", "num_lifts=6", "--set", "max_steps=60",
                 "--policy", "nearest", "--seed", "101"]) == 0
    out = capsys.readouterr().out
    assert "policy=nearest" in out
    assert "C1" in out


def test_baselines_command_reports_policies(capsys):
    assert main(["baselines", "--set", "num_cranes=2", "--set", "num_lifts=6", "--set", "max_steps=60",
                 "--seed-count", "1", "--policies", "random"]) == 0
    out = capsys.readouterr().out
    assert "random" in out


def test_invalid_set_is_rejected():
    with pytest.raises(SystemExit):
        main(["config", "--set", "num_cranes"])


def test_module_entry_point_runs():
    """`python -m multi_crane_rl --version` must work in a clean interpreter."""
    proc = subprocess.run([sys.executable, "-m", "multi_crane_rl", "--version"],
                          capture_output=True, text=True, check=False)
    assert proc.returncode == 0, proc.stderr
    assert __version__ in proc.stdout


def test_installed_metadata_matches_dunder_version():
    importlib_metadata = pytest.importorskip("importlib.metadata")
    try:
        installed = importlib_metadata.version("multi-crane-rl")
    except importlib_metadata.PackageNotFoundError:
        pytest.skip("package is not installed (running from a checkout)")
    assert installed == __version__
