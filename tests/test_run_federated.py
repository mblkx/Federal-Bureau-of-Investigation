"""CLI ``src.run_federated`` (M3.2 --rounds-log-out)."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import yaml

from tests.fl_fixtures import write_integration_fl_config

PROJECT_ROOT = Path(__file__).resolve().parents[1]


def test_run_federated_help_lists_rounds_log_out() -> None:
    result = subprocess.run(
        [sys.executable, "-m", "src.run_federated", "-h"],
        cwd=PROJECT_ROOT,
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode == 0
    assert "--rounds-log-out" in result.stdout


def test_run_federated_cli_writes_rounds_log(tmp_path: Path) -> None:
    config_path = write_integration_fl_config(tmp_path, num_rounds=2)
    cfg = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    rounds_path = tmp_path / "rounds.json"
    metrics_path = tmp_path / "final.json"
    weights_path = tmp_path / "global.npz"

    result = subprocess.run(
        [
            sys.executable,
            "-m",
            "src.run_federated",
            "--config",
            str(config_path),
            "--rounds-log-out",
            str(rounds_path),
            "--metrics-out",
            str(metrics_path),
            "--weights-out",
            str(weights_path),
        ],
        cwd=PROJECT_ROOT,
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode == 0, result.stderr + result.stdout

    blob = json.loads(rounds_path.read_text(encoding="utf-8"))
    assert len(blob["rounds"]) == cfg["federated"]["num_rounds"]
    assert weights_path.is_file()
    final_disk = json.loads(metrics_path.read_text(encoding="utf-8"))
    assert float(final_disk["f1"]) == float(blob["final"]["f1"])


def test_run_federated_rounds_log_rejects_weights_in(tmp_path: Path) -> None:
    w = tmp_path / "w.npz"
    import numpy as np

    np.savez_compressed(w, p0=np.array([1.0]))
    config_path = write_integration_fl_config(tmp_path, num_rounds=1)
    result = subprocess.run(
        [
            sys.executable,
            "-m",
            "src.run_federated",
            "--config",
            str(config_path),
            "--weights-in",
            str(w),
            "--rounds-log-out",
            str(tmp_path / "r.json"),
        ],
        cwd=PROJECT_ROOT,
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode != 0
    assert "rounds-log-out" in result.stderr or "rounds-log-out" in result.stdout