"""M4.2: HPO wybiera po walidacji, nie po KDDTest+."""

from __future__ import annotations

import json
from pathlib import Path

import yaml

from src.hpo_federated import (
    HpoTrialResult,
    HpoTrialSpec,
    apply_hpo_overrides,
    best_validation_round,
    build_frozen_config,
    default_trial_grid,
    run_hpo_grid,
    run_hpo_trial,
    select_winners,
    trial_id_for,
    validation_f1_last_round,
    write_frozen_config,
    write_hpo_summary,
)
from tests.fl_fixtures import write_integration_fl_config


def test_default_trial_grid_cartesian() -> None:
    specs = default_trial_grid(
        ["mlp"],
        local_epochs=[1, 3],
        num_rounds=[5],
        learning_rates=[1e-3, 5e-4],
    )
    assert len(specs) == 4
    assert {s.local_epochs for s in specs} == {1, 3}
    assert {s.learning_rate for s in specs} == {1e-3, 5e-4}


def test_apply_hpo_overrides_sets_fields(tmp_path: Path) -> None:
    config_path = write_integration_fl_config(tmp_path, num_rounds=1)
    base = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    spec = HpoTrialSpec("mlp", local_epochs=3, num_rounds=2, learning_rate=5e-4)
    cfg = apply_hpo_overrides(base, spec, partition="iid")
    assert cfg["model"]["architecture"] == "mlp"
    assert cfg["training"]["local_epochs"] == 3
    assert cfg["training"]["learning_rate"] == 5e-4
    assert cfg["federated"]["num_rounds"] == 2
    assert cfg["data"]["shard_partition"] == "iid"
    # original untouched
    assert base["federated"]["num_rounds"] == 1


def test_select_winners_uses_val_f1_only() -> None:
    low_val_high_test = HpoTrialResult(
        trial_id="a",
        architecture="mlp",
        local_epochs=1,
        num_rounds=5,
        learning_rate=1e-3,
        partition="iid",
        preprocessing="full",
        random_seed=42,
        val_f1=0.50,
        best_round=5,
        test_f1_at_best_val_round=0.99,
        threshold=0.5,
    )
    high_val_low_test = HpoTrialResult(
        trial_id="b",
        architecture="mlp",
        local_epochs=3,
        num_rounds=10,
        learning_rate=5e-4,
        partition="iid",
        preprocessing="full",
        random_seed=42,
        val_f1=0.80,
        best_round=10,
        test_f1_at_best_val_round=0.10,
        threshold=0.5,
    )
    winners = select_winners([low_val_high_test, high_val_low_test])
    assert winners["mlp"].trial_id == "b"
    assert winners["mlp"].val_f1 == 0.80


def test_run_hpo_trial_and_grid_on_synthetic(tmp_path: Path) -> None:
    config_path = write_integration_fl_config(tmp_path, num_rounds=1)
    base = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    # Ensure architecture key exists for overrides
    base.setdefault("model", {})["architecture"] = "mlp"
    config_path.write_text(yaml.dump(base, sort_keys=False), encoding="utf-8")

    spec = HpoTrialSpec("mlp", local_epochs=1, num_rounds=1, learning_rate=0.05)
    trial, run = run_hpo_trial(base, spec, partition="iid")
    assert trial.val_f1 == validation_f1_last_round(run)
    assert 0.0 <= trial.val_f1 <= 1.0
    peak_round, peak_val, _ = best_validation_round(run)
    assert peak_round >= 1
    assert peak_val >= 0.0

    trials_dir = tmp_path / "trials"
    results = run_hpo_grid(
        config_path,
        [
            HpoTrialSpec("mlp", 1, 1, 0.05),
            HpoTrialSpec("mlp", 1, 1, 0.01),
        ],
        partition="iid",
        trials_dir=trials_dir,
    )
    assert len(results) == 2
    assert (trials_dir / f"{trial_id_for(spec)}.json").is_file()

    winners = select_winners(results)
    frozen = build_frozen_config(base, winners["mlp"])
    frozen_path = tmp_path / "frozen_config_mlp.yaml"
    write_frozen_config(frozen_path, frozen)
    disk = yaml.safe_load(frozen_path.read_text(encoding="utf-8"))
    assert disk["training"]["local_epochs"] == winners["mlp"].local_epochs
    assert disk["federated"]["num_rounds"] == winners["mlp"].num_rounds
    assert disk["_hpo"]["selection_metric"] == "validation_global.f1_last_round"
    assert "freeze before KDDTest+" in disk["_hpo"]["protocol"]

    summary_path = tmp_path / "summary.json"
    write_hpo_summary(summary_path, results, winners)
    blob = json.loads(summary_path.read_text(encoding="utf-8"))
    assert blob["selection_metric"] == "validation_global.f1_last_round"
    assert "mlp" in blob["winners"]
