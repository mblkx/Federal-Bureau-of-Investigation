"""Wykres F1 z logu rund M3.2."""

from __future__ import annotations

import json
from pathlib import Path

from src.plot_federated_curves import (
    default_output_path,
    f1_series_from_rounds_log,
    load_rounds_log,
    plot_f1_vs_round,
    project_f1_threshold,
)


def test_f1_series_from_rounds_log() -> None:
    data = {
        "rounds": [
            {"round": 1, "test": {"f1": 0.7}, "validation_global": {"f1": 0.9}},
            {"round": 2, "test": {"f1": 0.75}, "validation_global": {"f1": 0.91}},
        ],
        "final": {"f1_threshold": 0.89},
    }
    xs, test_f1, val_f1 = f1_series_from_rounds_log(data)
    assert xs == [1, 2]
    assert test_f1 == [0.7, 0.75]
    assert val_f1 == [0.9, 0.91]
    assert project_f1_threshold(data) == 0.89


def test_default_output_path() -> None:
    assert default_output_path(Path("results/federated/iid_mlp_rounds.json")) == Path(
        "results/federated/iid_mlp_f1_curve.png"
    )


def test_plot_f1_vs_round_writes_png(tmp_path: Path) -> None:
    data = {
        "config": {"shard_partition": "iid", "architecture": "mlp"},
        "rounds": [
            {"round": 1, "test": {"f1": 0.5}, "validation_global": {"f1": 0.6}},
        ],
        "final": {"f1_threshold": 0.89},
    }
    log_path = tmp_path / "run_rounds.json"
    log_path.write_text(json.dumps(data), encoding="utf-8")
    loaded = load_rounds_log(log_path)
    out = tmp_path / "curve.png"
    plot_f1_vs_round(loaded, out)
    assert out.is_file()
    assert out.stat().st_size > 0