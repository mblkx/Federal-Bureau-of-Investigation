"""Ewaluacja globalna, FedAvg in-process, zapis/odczyt wag."""

import json
from pathlib import Path

import numpy as np
import pytest
import yaml

from src.federated_eval import (
    aggregate_validation_results,
    evaluate_global_parameters,
    evaluate_parameters_on_test,
    load_global_weights,
    resolve_global_threshold,
    run_inprocess_fedavg,
    save_global_weights,
    write_federated_results,
    write_federated_run,
)
from src.training import LocalModel, TrainingSettings
from tests.fl_fixtures import integration_fl_config_dict, write_processed, write_shards


def _config(tmp_path: Path, processed: Path, shards: Path) -> dict:
    return integration_fl_config_dict(tmp_path, processed, shards, num_rounds=2)


def test_save_load_global_weights(tmp_path: Path) -> None:
    arrays = [np.array([1.0, 2.0]), np.array([[3.0]])]
    path = tmp_path / "w.npz"
    save_global_weights(path, arrays)
    loaded = load_global_weights(path)
    assert len(loaded) == 2
    assert np.allclose(loaded[0], arrays[0])
    assert np.allclose(loaded[1], arrays[1])


def test_resolve_global_threshold_mlp(tmp_path: Path) -> None:
    processed = write_processed(tmp_path)
    cfg = _config(tmp_path, processed, write_shards(tmp_path))
    local = LocalModel(
        input_dim=6,
        hidden_dims=[8],
        num_classes=2,
        settings=TrainingSettings(1, 16, 0.05, 0),
    )
    assert resolve_global_threshold(cfg, local.get_parameters()) == 0.5
    assert resolve_global_threshold(cfg, local.get_parameters(), threshold_override=0.7) == 0.7


def test_aggregate_validation_results() -> None:
    y_a = np.array([0, 1, 1, 0], dtype=int)
    scores_a = np.array([0.1, 0.9, 0.8, 0.2], dtype=float)
    cat_a = np.array(["normal", "DoS", "Probe", "normal"], dtype="U16")
    y_b = np.array([1, 0], dtype=int)
    scores_b = np.array([0.95, 0.05], dtype=float)
    cat_b = np.array(["DoS", "normal"], dtype="U16")

    agg = aggregate_validation_results(
        [(y_a, scores_a, cat_a), (y_b, scores_b, cat_b)],
        threshold=0.5,
    )
    assert agg["n_samples"] == 6
    assert agg["tp"] + agg["tn"] + agg["fp"] + agg["fn"] == 6
    assert "by_category" in agg
    assert "DoS" in agg["by_category"]


def test_evaluate_global_parameters(tmp_path: Path) -> None:
    processed = write_processed(tmp_path)
    cfg = _config(tmp_path, processed, write_shards(tmp_path))
    local = LocalModel(
        input_dim=6,
        hidden_dims=[8],
        num_classes=2,
        settings=TrainingSettings(1, 16, 0.05, 0),
    )
    params = local.get_parameters()
    result = evaluate_global_parameters(cfg, params)
    assert result["split"] == "KDDTest+"
    assert "f1" in result
    assert "meets_project_criterion" in result
    assert result["threshold"] == 0.5


def test_run_inprocess_fedavg_rounds_and_final(tmp_path: Path) -> None:
    processed = write_processed(tmp_path)
    shards = write_shards(tmp_path)
    cfg = _config(tmp_path, processed, shards)
    config_path = tmp_path / "config.yaml"
    config_path.write_text(yaml.dump(cfg), encoding="utf-8")

    run = run_inprocess_fedavg(config_path)
    assert len(run.rounds) == cfg["federated"]["num_rounds"]
    assert run.threshold == 0.5

    for entry in run.rounds:
        assert "test" in entry and "by_category" in entry["test"]
        assert "validation_global" in entry and "validation_local" in entry
        assert len(entry["validation_local"]) == cfg["num_clients"]
        assert entry["validation_global"]["n_samples"] > 0

    last_test_f1 = float(run.rounds[-1]["test"]["f1"])
    final = evaluate_parameters_on_test(
        cfg, run.final_parameters, run.threshold
    )
    assert float(final["f1"]) == pytest.approx(last_test_f1)


def test_run_inprocess_fedavg_and_write_results(tmp_path: Path) -> None:
    processed = write_processed(tmp_path)
    shards = write_shards(tmp_path)
    cfg = _config(tmp_path, processed, shards)
    config_path = tmp_path / "config.yaml"
    config_path.write_text(yaml.dump(cfg), encoding="utf-8")

    run = run_inprocess_fedavg(config_path)
    metrics_path = tmp_path / "metrics.json"
    weights_path = tmp_path / "global.npz"
    write_federated_results(
        cfg, run.final_parameters, metrics_path, weights_path=weights_path
    )

    assert weights_path.is_file()
    saved = json.loads(metrics_path.read_text(encoding="utf-8"))
    assert saved["model"] == "fedavg_global"
    assert "f1" in saved


def test_write_federated_run(tmp_path: Path) -> None:
    processed = write_processed(tmp_path)
    shards = write_shards(tmp_path)
    cfg = _config(tmp_path, processed, shards)
    config_path = tmp_path / "config.yaml"
    config_path.write_text(yaml.dump(cfg), encoding="utf-8")

    run = run_inprocess_fedavg(config_path)
    rounds_path = tmp_path / "rounds.json"
    final = write_federated_run(cfg, run, rounds_path)

    blob = json.loads(rounds_path.read_text(encoding="utf-8"))
    assert blob["schema_version"] == 1
    assert len(blob["rounds"]) == cfg["federated"]["num_rounds"]
    assert float(blob["final"]["f1"]) == pytest.approx(float(final["f1"]))
    assert float(blob["rounds"][-1]["test"]["f1"]) == pytest.approx(float(final["f1"]))