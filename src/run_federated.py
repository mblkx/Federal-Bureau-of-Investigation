"""Uruchomienie FedAvg w procesie i zapis ``metrics.json`` / wag globalnych."""

from __future__ import annotations

import argparse
import copy
import logging
import tempfile
from pathlib import Path

import yaml

from src.evaluate import format_report
from src.federated_eval import (
    load_global_weights,
    run_inprocess_fedavg,
    write_federated_results,
    write_federated_run,
)
from src.server import build_fedavg_strategy
from src.training import ARCHITECTURES, load_project_config

logger = logging.getLogger(__name__)


def main() -> None:
    """CLI: trening FedAvg in-process lub ewaluacja wcześniej zapisanych wag.

    Kroki:
    1. Parsuj argumenty (config, ścieżki wag/metryk, opcjonalny ``--weights-in``, próg).
    2. Zweryfikuj, że config da się zmapować na strategię serwera (``build_fedavg_strategy``).
    3. Albo wczytaj wagi z pliku, albo uruchom ``run_inprocess_fedavg``.
    4. Opcjonalnie zapisz log rund (M3.2) przez ``write_federated_run``.
    5. Wywołaj ``write_federated_results``, wypisz raport tekstowy i zaloguj ścieżki plików.
    """
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )
    ap = argparse.ArgumentParser(
        description="Train FedAvg (in-process) or evaluate saved global weights on KDDTest+.",
    )
    ap.add_argument("--config", default="src/config.yaml")
    ap.add_argument(
        "--metrics-out",
        default="results/metrics.json",
        help="Final test metrics (evaluate.save_results JSON)",
    )
    ap.add_argument(
        "--weights-out",
        default="results/global_model.npz",
        help="Compressed global model weights after training",
    )
    ap.add_argument(
        "--weights-in",
        default=None,
        help="Skip training; evaluate existing global_model.npz",
    )
    ap.add_argument(
        "--rounds-log-out",
        default=None,
        help="M3.2: JSON z metrykami po każdej rundzie (test, validation_global, validation_local)",
    )
    ap.add_argument(
        "--threshold",
        type=float,
        default=None,
        help="Próg wyniku ataku; domyślnie MLP=0,5, AE=dobór na walidacji train",
    )
    ap.add_argument(
        "--architecture",
        choices=ARCHITECTURES,
        default=None,
        help="Nadpisz model.architecture (mlp | autoencoder)",
    )
    args = ap.parse_args()

    if args.rounds_log_out and args.weights_in:
        ap.error("--rounds-log-out wymaga treningu in-process (nie używaj --weights-in)")

    cfg = load_project_config(args.config)
    config_path = Path(args.config)
    temp_config: Path | None = None
    if args.architecture is not None:
        cfg = copy.deepcopy(cfg)
        cfg.setdefault("model", {})["architecture"] = args.architecture
        tmp = tempfile.NamedTemporaryFile(
            mode="w",
            suffix=".yaml",
            prefix="fedavg_",
            delete=False,
            encoding="utf-8",
            newline="\n",
        )
        tmp.write(yaml.dump(cfg, sort_keys=False))
        tmp.close()
        temp_config = Path(tmp.name)
        config_path = temp_config

    try:
        _ = build_fedavg_strategy(config_path)
        _run_federated_main_body(args, cfg, config_path)
    finally:
        if temp_config is not None:
            temp_config.unlink(missing_ok=True)


def _run_federated_main_body(
    args: argparse.Namespace,
    cfg: dict,
    config_path: Path,
) -> None:
    fed_run = None
    if args.weights_in:
        parameters = load_global_weights(args.weights_in)
        logger.info("Loaded global weights from %s", args.weights_in)
        weights_out = None
    else:
        arch = (cfg.get("model") or {}).get("architecture", "mlp")
        logger.info(
            "Running in-process FedAvg (%s rounds, %s clients, %s)",
            cfg["federated"]["num_rounds"],
            cfg["num_clients"],
            arch,
        )
        fed_run = run_inprocess_fedavg(config_path)
        parameters = fed_run.final_parameters
        weights_out = args.weights_out

    threshold = args.threshold
    if threshold is None and fed_run is not None:
        threshold = fed_run.threshold

    weights_path_for_results = weights_out
    if args.rounds_log_out:
        write_federated_run(
            cfg,
            fed_run,
            args.rounds_log_out,
            weights_path=weights_out,
        )
        logger.info("Wrote federated rounds log to %s", args.rounds_log_out)
        weights_path_for_results = None

    result = write_federated_results(
        cfg,
        parameters,
        args.metrics_out,
        weights_path=weights_path_for_results,
        threshold=threshold,
    )
    print(format_report(result, title="FedAvg global model (KDDTest+)"))
    logger.info("Wrote metrics to %s", args.metrics_out)
    if weights_out and weights_path_for_results is not None:
        logger.info("Wrote weights to %s", weights_out)
    elif weights_out and args.rounds_log_out:
        logger.info("Wrote weights to %s (via --rounds-log-out)", weights_out)


if __name__ == "__main__":
    main()