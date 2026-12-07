"""Trening FedAvg w jednym procesie oraz ocena globalna na KDDTest+ (M3.2)."""

from __future__ import annotations

import json
from collections import OrderedDict
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import torch
from flwr.common import Parameters, parameters_to_ndarrays

from src.evaluate import evaluate, save_results, stratified_holdout
from src.fedavg import fed_avg
from src.preprocess import load_prepared_arrays
from src.training import (
    VAL_FRACTION,
    LocalModel,
    client_local_fit_state_dict,
    load_client_holdout,
    load_project_config,
    set_seed,
)

SCHEMA_VERSION = 1

# Tolerancje parity in-process vs Flower (M3.C).
DEFAULT_PARAM_RTOL = 1e-5
DEFAULT_PARAM_ATOL = 1e-6


def parameters_all_close(
    left: Sequence[np.ndarray],
    right: Sequence[np.ndarray],
    *,
    rtol: float = DEFAULT_PARAM_RTOL,
    atol: float = DEFAULT_PARAM_ATOL,
) -> bool:
    """Czy dwie listy wag modelu są zgodne w granicach błędu numerycznego."""
    if len(left) != len(right):
        return False
    return all(
        np.allclose(l, r, rtol=rtol, atol=atol)
        for l, r in zip(left, right, strict=True)
    )


@dataclass
class FederatedRunResult:
    """Wynik symulacji FedAvg in-process z historią metryk po rundach (M3.2)."""

    final_parameters: list[np.ndarray]
    rounds: list[dict[str, Any]]
    threshold: float


def save_global_weights(path: str | Path, parameters: Sequence[np.ndarray]) -> None:
    """Zapisuje wagi modelu globalnego do skompresowanego pliku NPZ."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    arrays = list(parameters)
    payload = {f"p{i}": arr for i, arr in enumerate(arrays)}
    np.savez_compressed(path, **payload)


def load_global_weights(path: str | Path) -> list[np.ndarray]:
    """Odczytuje wagi zapisane przez ``save_global_weights``."""
    with np.load(Path(path)) as archive:
        keys = sorted(archive.files, key=lambda name: int(name[1:]))
        return [archive[key] for key in keys]


def parameters_to_ndarray_list(parameters: Parameters) -> list[np.ndarray]:
    """Konwertuje obiekt Flower ``Parameters`` na listę ``numpy.ndarray``."""
    return parameters_to_ndarrays(parameters)


def resolve_global_threshold(
    cfg: dict[str, Any],
    parameters: Sequence[np.ndarray],
    *,
    threshold_override: float | None = None,
) -> float:
    """Ustal zamrożony próg ``τ`` dla oceny globalnej (test i validation_global).

    MLP: domyślnie ``0,5``. Autoencoder: ``τ`` z holdoutu ``KDDTrain+`` (bez ``KDDTest+``),
    policzony na wagach przekazanych w ``parameters``.
    """
    if threshold_override is not None:
        return float(threshold_override)

    local = LocalModel.from_config(cfg)
    local.set_parameters(parameters)
    if not local.is_autoencoder:
        return 0.5

    processed = load_prepared_arrays(cfg["data"]["processed_dir"])
    cat_train = processed["cat_train"]
    _train_idx, val_idx = stratified_holdout(
        cat_train, VAL_FRACTION, int(cfg["random_seed"])
    )
    local.fit_threshold(
        processed["X_train"][val_idx],
        processed["y_train"][val_idx],
    )
    return float(local.threshold)


def evaluate_parameters_on_test(
    cfg: dict[str, Any],
    parameters: Sequence[np.ndarray],
    threshold: float,
) -> dict[str, object]:
    """Metryki (w tym ``by_category``) na ``KDDTest+`` dla podanych wag i progu."""
    data_cfg = cfg["data"]
    processed = load_prepared_arrays(data_cfg["processed_dir"])
    local = LocalModel.from_config(cfg)
    local.set_parameters(parameters)
    local.threshold = float(threshold)

    scores = local.predict_attack_score(processed["X_test"])
    categories = processed.get("cat_test")
    return evaluate(processed["y_test"], scores, categories, threshold=float(threshold))


def evaluate_parameters_on_client_val(
    cfg: dict[str, Any],
    client_id: int,
    parameters: Sequence[np.ndarray],
    *,
    partition: str | None = None,
) -> tuple[int, dict[str, object], np.ndarray, np.ndarray, np.ndarray]:
    """Ocena wag globalnych na lokalnej walidacji (20% shardu), jak ``NSLKDDClient.evaluate``.

    Zwraca ``(n_val, pełny słownik evaluate, y_val, scores, cat_val)`` — tablice służą
    do złożenia ``validation_global`` z jednym globalnym ``τ``.
    """
    _x_tr, _y_tr, x_va, y_va, cat_va = load_client_holdout(
        cfg, client_id, partition=partition
    )
    local = LocalModel.from_config(cfg)
    local.set_parameters(parameters)
    if local.is_autoencoder:
        local.fit_threshold(x_va, y_va)

    result = local.evaluate_full(x_va, y_va, cat_va)
    scores = local.predict_attack_score(x_va)
    return int(len(y_va)), result, np.asarray(y_va), scores, np.asarray(cat_va)


def aggregate_validation_results(
    parts: Sequence[tuple[np.ndarray, np.ndarray, np.ndarray]],
    threshold: float,
) -> dict[str, object]:
    """Metryki na złączeniu lokalnych zbiorów walidacyjnych (jeden globalny ``τ``)."""
    if not parts:
        raise ValueError("parts must not be empty")

    y_true = np.concatenate([np.asarray(p[0]) for p in parts])
    scores = np.concatenate([np.asarray(p[1]) for p in parts])
    categories = np.concatenate([np.asarray(p[2]) for p in parts])
    out = evaluate(y_true, scores, categories, threshold=float(threshold))
    out["n_samples"] = int(len(y_true))
    return out


def _federated_config_snapshot(cfg: dict[str, Any]) -> dict[str, Any]:
    data_cfg = cfg["data"]
    model_cfg = cfg.get("model") or {}
    training_cfg = cfg.get("training") or {}
    return {
        "shard_partition": data_cfg.get("shard_partition"),
        "preprocessing": data_cfg.get("preprocessing", "full"),
        "architecture": model_cfg.get("architecture", "mlp"),
        "num_rounds": int(cfg["federated"]["num_rounds"]),
        "local_epochs": int(training_cfg.get("local_epochs", 1)),
        "learning_rate": float(training_cfg.get("learning_rate", 0.001)),
        "random_seed": int(cfg["random_seed"]),
        "num_clients": int(cfg["num_clients"]),
    }


def build_final_test_report(
    cfg: dict[str, Any],
    parameters: Sequence[np.ndarray],
    *,
    threshold: float | None = None,
    threshold_override: float | None = None,
) -> dict[str, object]:
    """Końcowy raport testowy (jak dawniej ``evaluate_global_parameters``)."""
    data_cfg = cfg["data"]
    local = LocalModel.from_config(cfg)
    tau = (
        float(threshold)
        if threshold is not None
        else resolve_global_threshold(cfg, parameters, threshold_override=threshold_override)
    )
    metrics = evaluate_parameters_on_test(cfg, parameters, tau)
    eval_cfg = cfg.get("evaluation") or {}
    f1_threshold = float(eval_cfg.get("f1_threshold", 0.89))
    return {
        "model": "fedavg_global",
        "architecture": local.architecture,
        "split": "KDDTest+",
        "shard_partition": data_cfg.get("shard_partition"),
        "num_rounds": int(cfg["federated"]["num_rounds"]),
        "threshold": tau,
        **metrics,
        "f1_threshold": f1_threshold,
        "meets_project_criterion": float(metrics["f1"]) > f1_threshold,
    }


def evaluate_global_parameters(
    cfg: dict[str, Any],
    parameters: Sequence[np.ndarray],
    *,
    threshold: float | None = None,
) -> dict[str, object]:
    """Ocenia model globalny na ``KDDTest+`` (kompatybilność wsteczna API)."""
    return build_final_test_report(cfg, parameters, threshold=threshold)


def run_inprocess_fedavg(config_path: str | Path) -> FederatedRunResult:
    """Symuluje FedAvg lokalnie: trening na 80% shardu, po rundzie test + walidacja (M3.2)."""
    cfg = load_project_config(config_path)
    set_seed(int(cfg["random_seed"]))
    data_cfg = cfg["data"]
    num_clients = int(cfg["num_clients"])
    num_rounds = int(cfg["federated"]["num_rounds"])
    partition = data_cfg["shard_partition"]

    global_model = LocalModel.from_config(cfg)
    global_threshold = resolve_global_threshold(cfg, global_model.get_parameters())
    rounds_history: list[dict[str, Any]] = []

    for round_idx in range(num_rounds):
        server_round = round_idx + 1
        global_params = global_model.get_parameters()
        state_dicts: list[OrderedDict[str, torch.Tensor]] = []
        sample_counts: list[int] = []

        for client_id in range(num_clients):
            state_dict, num_examples = client_local_fit_state_dict(
                cfg,
                client_id,
                global_params,
                server_round,
                partition=partition,
            )
            state_dicts.append(state_dict)
            sample_counts.append(num_examples)

        aggregated = fed_avg(state_dicts, sample_counts)
        global_model.model.load_state_dict(aggregated, strict=True)
        round_params = global_model.get_parameters()

        test_block = evaluate_parameters_on_test(cfg, round_params, global_threshold)
        test_block["split"] = "KDDTest+"

        validation_local: list[dict[str, Any]] = []
        val_parts: list[tuple[np.ndarray, np.ndarray, np.ndarray]] = []
        for client_id in range(num_clients):
            n_val, local_metrics, y_va, scores, cat_va = evaluate_parameters_on_client_val(
                cfg,
                client_id,
                round_params,
                partition=partition,
            )
            validation_local.append(
                {"client_id": client_id, "n_val": n_val, **local_metrics}
            )
            val_parts.append((y_va, scores, cat_va))

        validation_global = aggregate_validation_results(val_parts, global_threshold)

        rounds_history.append(
            {
                "round": server_round,
                "train_samples_per_client": sample_counts,
                "test": test_block,
                "validation_global": validation_global,
                "validation_local": validation_local,
            }
        )

    return FederatedRunResult(
        final_parameters=global_model.get_parameters(),
        rounds=rounds_history,
        threshold=global_threshold,
    )


def write_federated_run(
    cfg: dict[str, Any],
    run: FederatedRunResult,
    rounds_path: str | Path,
    *,
    weights_path: str | Path | None = None,
) -> dict[str, object]:
    """Zapisuje log rund (JSON M3.2), opcjonalnie wagi i zwraca blok ``final``."""
    if weights_path is not None:
        save_global_weights(weights_path, run.final_parameters)

    final = build_final_test_report(
        cfg,
        run.final_parameters,
        threshold=run.threshold,
    )
    payload: dict[str, object] = {
        "schema_version": SCHEMA_VERSION,
        "model": "fedavg_global",
        "config": _federated_config_snapshot(cfg),
        "threshold": run.threshold,
        "rounds": run.rounds,
        "final": final,
    }
    path = Path(rounds_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8", newline="\n")
    return final


def write_federated_results(
    cfg: dict[str, Any],
    parameters: Sequence[np.ndarray],
    metrics_path: str | Path,
    *,
    weights_path: str | Path | None = None,
    threshold: float | None = None,
) -> dict[str, object]:
    """Zapisuje opcjonalnie wagi i JSON z metrykami końcowymi (bez historii rund)."""
    if weights_path is not None:
        save_global_weights(weights_path, parameters)
    result = build_final_test_report(cfg, parameters, threshold=threshold)
    save_results(result, metrics_path)
    return result