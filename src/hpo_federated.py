"""M4.2: strojenie hiperparametrów FedAvg wyłącznie na walidacji federacyjnej.

Protokół ([docs/evaluation_protocol.md](docs/evaluation_protocol.md)):
1. Przeszukaj siatkę ``local_epochs`` × ``num_rounds`` × ``learning_rate``.
2. Wynik próby = F1 z ``validation_global`` **ostatniej** rundy (bez ``KDDTest+``).
3. Zamroź najlepszą konfigurację per architektura.
4. Dopiero potem — opcjonalny jednorazowy pomiar na ``KDDTest+``.
"""

from __future__ import annotations

import argparse
import copy
import json
import logging
import tempfile
from dataclasses import asdict, dataclass
from itertools import product
from pathlib import Path
from typing import Any, Iterable, Sequence

import yaml

from src.federated_eval import (
    FederatedRunResult,
    run_inprocess_fedavg,
    write_federated_results,
)
from src.training import ARCHITECTURES, load_project_config

logger = logging.getLogger(__name__)

# Domyślna siatka ze planu M4 (IID + full).
DEFAULT_LOCAL_EPOCHS: tuple[int, ...] = (1, 3, 5)
DEFAULT_NUM_ROUNDS: tuple[int, ...] = (5, 10, 20)
DEFAULT_LEARNING_RATES: tuple[float, ...] = (1e-3, 5e-4)


@dataclass(frozen=True)
class HpoTrialSpec:
    """Jedna komórka siatki HPO."""

    architecture: str
    local_epochs: int
    num_rounds: int
    learning_rate: float


@dataclass
class HpoTrialResult:
    """Wynik jednej próby — metryka wyboru to wyłącznie ``val_f1``."""

    trial_id: str
    architecture: str
    local_epochs: int
    num_rounds: int
    learning_rate: float
    partition: str
    preprocessing: str
    random_seed: int
    val_f1: float
    best_round: int
    # Zapisane tylko do audytu; NIE używane do wyboru zwycięzcy.
    test_f1_at_best_val_round: float | None
    threshold: float


def default_trial_grid(
    architectures: Sequence[str] = ARCHITECTURES,
    *,
    local_epochs: Sequence[int] = DEFAULT_LOCAL_EPOCHS,
    num_rounds: Sequence[int] = DEFAULT_NUM_ROUNDS,
    learning_rates: Sequence[float] = DEFAULT_LEARNING_RATES,
) -> list[HpoTrialSpec]:
    """Pełny iloczyn kartezjański siatki HPO."""
    specs: list[HpoTrialSpec] = []
    for arch, epochs, rounds, lr in product(
        architectures, local_epochs, num_rounds, learning_rates
    ):
        specs.append(
            HpoTrialSpec(
                architecture=str(arch),
                local_epochs=int(epochs),
                num_rounds=int(rounds),
                learning_rate=float(lr),
            )
        )
    return specs


def trial_id_for(spec: HpoTrialSpec) -> str:
    """Stabilny identyfikator katalogu / pliku dla próby."""
    lr_tag = f"{spec.learning_rate:.0e}".replace("-0", "-")
    return (
        f"{spec.architecture}_e{spec.local_epochs}_r{spec.num_rounds}_lr{lr_tag}"
    )


def apply_hpo_overrides(
    base_cfg: dict[str, Any],
    spec: HpoTrialSpec,
    *,
    partition: str | None = None,
) -> dict[str, Any]:
    """Zwróć głęboką kopię configu z nadpisanymi hiperparametrami próby."""
    cfg = copy.deepcopy(base_cfg)
    cfg.setdefault("model", {})["architecture"] = spec.architecture
    cfg.setdefault("training", {})["local_epochs"] = spec.local_epochs
    cfg.setdefault("training", {})["learning_rate"] = spec.learning_rate
    cfg.setdefault("federated", {})["num_rounds"] = spec.num_rounds
    if partition is not None:
        cfg.setdefault("data", {})["shard_partition"] = partition
    return cfg


def write_temp_config(cfg: dict[str, Any]) -> Path:
    """Zapisz config do pliku tymczasowego (``run_inprocess_fedavg`` czyta YAML z dysku)."""
    tmp = tempfile.NamedTemporaryFile(
        mode="w",
        suffix=".yaml",
        prefix="hpo_",
        delete=False,
        encoding="utf-8",
        newline="\n",
    )
    tmp.write(yaml.dump(cfg, sort_keys=False))
    tmp.close()
    return Path(tmp.name)


def validation_f1_last_round(run: FederatedRunResult) -> float:
    """F1 wyboru: ``validation_global`` po ostatniej rundzie treningu."""
    if not run.rounds:
        raise ValueError("Federated run has no rounds")
    last = run.rounds[-1]
    return float(last["validation_global"]["f1"])


def best_validation_round(run: FederatedRunResult) -> tuple[int, float, float | None]:
    """Runda z najwyższym ``validation_global.f1`` (do logu; wybór próby = last round).

    Zwraca ``(round, val_f1, test_f1_or_None)``. ``test`` jest tylko audytem.
    """
    best_round = 1
    best_val = float("-inf")
    test_at_best: float | None = None
    for entry in run.rounds:
        val_f1 = float(entry["validation_global"]["f1"])
        if val_f1 > best_val:
            best_val = val_f1
            best_round = int(entry["round"])
            test_block = entry.get("test") or {}
            test_at_best = (
                float(test_block["f1"]) if "f1" in test_block else None
            )
    return best_round, best_val, test_at_best


def run_hpo_trial(
    base_cfg: dict[str, Any],
    spec: HpoTrialSpec,
    *,
    partition: str = "iid",
) -> tuple[HpoTrialResult, FederatedRunResult]:
    """Uruchom jedną próbę FedAvg i oceń ją walidacją (nie testem)."""
    cfg = apply_hpo_overrides(base_cfg, spec, partition=partition)
    config_path = write_temp_config(cfg)
    try:
        run = run_inprocess_fedavg(config_path)
    finally:
        config_path.unlink(missing_ok=True)

    val_f1 = validation_f1_last_round(run)
    peak_round, _peak_val, test_at_peak = best_validation_round(run)
    data = cfg.get("data") or {}
    result = HpoTrialResult(
        trial_id=trial_id_for(spec),
        architecture=spec.architecture,
        local_epochs=spec.local_epochs,
        num_rounds=spec.num_rounds,
        learning_rate=spec.learning_rate,
        partition=str(data.get("shard_partition", partition)),
        preprocessing=str(data.get("preprocessing", "full")),
        random_seed=int(cfg["random_seed"]),
        val_f1=val_f1,
        best_round=peak_round,
        test_f1_at_best_val_round=test_at_peak,
        threshold=float(run.threshold),
    )
    return result, run


def select_winners(
    results: Sequence[HpoTrialResult],
) -> dict[str, HpoTrialResult]:
    """Najlepsza próba per architektura wg ``val_f1`` (bez spoglądania na test)."""
    winners: dict[str, HpoTrialResult] = {}
    for row in results:
        prev = winners.get(row.architecture)
        if prev is None or row.val_f1 > prev.val_f1:
            winners[row.architecture] = row
    return winners


def load_raw_config(path: str | Path) -> dict[str, Any]:
    """Wczytaj YAML bez ``resolve_data_config`` (do czytelnych frozen configs)."""
    return yaml.safe_load(Path(path).read_text(encoding="utf-8"))


def build_frozen_config(
    base_cfg: dict[str, Any],
    winner: HpoTrialResult,
) -> dict[str, Any]:
    """Config produkcyjny z zamrożonymi hiperparametrami zwycięzcy.

    Preferuj surowy YAML (z ``preprocessing: full``), nie ścieżki już zresolvowane.
    """
    spec = HpoTrialSpec(
        architecture=winner.architecture,
        local_epochs=winner.local_epochs,
        num_rounds=winner.num_rounds,
        learning_rate=winner.learning_rate,
    )
    cfg = apply_hpo_overrides(base_cfg, spec, partition=winner.partition)
    # Drop resolve bookkeeping if someone passed a resolved dict.
    data = cfg.get("data") or {}
    data.pop("_resolved", None)
    cfg["_hpo"] = {
        "trial_id": winner.trial_id,
        "selection_metric": "validation_global.f1_last_round",
        "val_f1": winner.val_f1,
        "protocol": "evaluation_protocol.md section 6: freeze before KDDTest+",
    }
    return cfg


def write_frozen_config(path: str | Path, cfg: dict[str, Any]) -> Path:
    """Zapisz zamrożony YAML (bez kluczy prywatnych PyYAML)."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    to_dump = copy.deepcopy(cfg)
    path.write_text(yaml.dump(to_dump, sort_keys=False), encoding="utf-8", newline="\n")
    return path


def run_hpo_grid(
    base_config_path: str | Path,
    specs: Iterable[HpoTrialSpec],
    *,
    partition: str = "iid",
    trials_dir: str | Path | None = None,
) -> list[HpoTrialResult]:
    """Przejdź siatkę; opcjonalnie zapisz JSON każdej próby pod ``trials_dir``."""
    base_cfg = load_project_config(base_config_path)
    out_dir = Path(trials_dir) if trials_dir is not None else None
    if out_dir is not None:
        out_dir.mkdir(parents=True, exist_ok=True)

    results: list[HpoTrialResult] = []
    for spec in specs:
        logger.info(
            "HPO trial %s (epochs=%s rounds=%s lr=%s)",
            trial_id_for(spec),
            spec.local_epochs,
            spec.num_rounds,
            spec.learning_rate,
        )
        trial, _run = run_hpo_trial(base_cfg, spec, partition=partition)
        results.append(trial)
        logger.info("  -> val_f1=%.4f (selection metric)", trial.val_f1)
        if out_dir is not None:
            path = out_dir / f"{trial.trial_id}.json"
            path.write_text(
                json.dumps(asdict(trial), indent=2) + "\n",
                encoding="utf-8",
                newline="\n",
            )
    return results


def write_hpo_summary(
    path: str | Path,
    results: Sequence[HpoTrialResult],
    winners: dict[str, HpoTrialResult],
) -> Path:
    """Zbiorczy JSON siatki + zwycięzcy (wybór tylko po ``val_f1``)."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "selection_metric": "validation_global.f1_last_round",
        "note": "test_f1 fields are audit-only and must not drive selection",
        "trials": [asdict(r) for r in results],
        "winners": {arch: asdict(w) for arch, w in winners.items()},
    }
    path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8", newline="\n")
    return path


def evaluate_frozen_on_test(
    frozen_config_path: str | Path,
    *,
    metrics_out: str | Path,
    weights_out: str | Path | None = None,
) -> dict[str, object]:
    """Jednorazowy pomiar ``KDDTest+`` po zamrożeniu (krok 3 protokołu)."""
    cfg = load_project_config(frozen_config_path)
    # Strip bookkeeping key unknown to training if present as non-serial path — keep as-is;
    # load_project_config / resolve_data_config ignore unknown top-level keys.
    run = run_inprocess_fedavg(frozen_config_path)
    return write_federated_results(
        cfg,
        run.final_parameters,
        metrics_out,
        weights_path=weights_out,
        threshold=run.threshold,
    )


def render_hpo_log_markdown(
    results: Sequence[HpoTrialResult],
    winners: dict[str, HpoTrialResult],
) -> str:
    """Krótki log markdown do ``experiments/hpo_log.md``."""
    lines = [
        "# M4.2 HPO log (validation-only)",
        "",
        "Selection metric: **`validation_global.f1` after the last federation round**.",
        "`KDDTest+` is not used to choose hyperparameters (evaluation_protocol §6).",
        "",
        "| trial_id | arch | epochs | rounds | lr | val_f1 |",
        "|---|---|---:|---:|---:|---:|",
    ]
    for row in sorted(results, key=lambda r: (-r.val_f1, r.trial_id)):
        lines.append(
            f"| `{row.trial_id}` | {row.architecture} | {row.local_epochs} | "
            f"{row.num_rounds} | {row.learning_rate:g} | {row.val_f1:.4f} |"
        )
    lines += ["", "## Winners (frozen)", ""]
    for arch, w in sorted(winners.items()):
        lines.append(
            f"- **{arch}**: `{w.trial_id}` → val_f1={w.val_f1:.4f} "
            f"(epochs={w.local_epochs}, rounds={w.num_rounds}, lr={w.learning_rate:g})"
        )
    lines.append("")
    return "\n".join(lines)


def main() -> None:
    """CLI: siatka HPO → frozen YAML → opcjonalny locked test."""
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )
    ap = argparse.ArgumentParser(
        description=(
            "M4.2: FedAvg hyperparameter search on federated validation F1 only; "
            "freeze winners; optional one-shot KDDTest+."
        ),
    )
    ap.add_argument("--config", default="src/config.yaml")
    ap.add_argument("--partition", default="iid", help="Shard partition for HPO (default iid)")
    ap.add_argument(
        "--architectures",
        nargs="+",
        choices=list(ARCHITECTURES),
        default=list(ARCHITECTURES),
    )
    ap.add_argument("--local-epochs", nargs="+", type=int, default=list(DEFAULT_LOCAL_EPOCHS))
    ap.add_argument("--num-rounds", nargs="+", type=int, default=list(DEFAULT_NUM_ROUNDS))
    ap.add_argument(
        "--learning-rates",
        nargs="+",
        type=float,
        default=list(DEFAULT_LEARNING_RATES),
    )
    ap.add_argument("--out-dir", default="experiments/hpo")
    ap.add_argument(
        "--skip-frozen-eval",
        action="store_true",
        help="Only search + freeze; do not run locked KDDTest+ yet",
    )
    args = ap.parse_args()

    out_dir = Path(args.out_dir)
    trials_dir = out_dir / "trials"
    specs = default_trial_grid(
        args.architectures,
        local_epochs=args.local_epochs,
        num_rounds=args.num_rounds,
        learning_rates=args.learning_rates,
    )
    logger.info("Starting HPO: %d trials on partition=%s", len(specs), args.partition)
    results = run_hpo_grid(
        args.config,
        specs,
        partition=args.partition,
        trials_dir=trials_dir,
    )
    winners = select_winners(results)
    write_hpo_summary(out_dir / "summary.json", results, winners)
    (out_dir.parent / "hpo_log.md").write_text(
        render_hpo_log_markdown(results, winners),
        encoding="utf-8",
        newline="\n",
    )

    raw_base = load_raw_config(args.config)
    for arch, winner in winners.items():
        frozen = build_frozen_config(raw_base, winner)
        frozen_path = out_dir.parent / f"frozen_config_{arch}.yaml"
        write_frozen_config(frozen_path, frozen)
        logger.info("Froze %s -> %s (val_f1=%.4f)", arch, frozen_path, winner.val_f1)

        if not args.skip_frozen_eval:
            metrics_out = out_dir / f"frozen_{arch}_test.json"
            weights_out = out_dir / f"frozen_{arch}_global.npz"
            result = evaluate_frozen_on_test(
                frozen_path,
                metrics_out=metrics_out,
                weights_out=weights_out,
            )
            logger.info(
                "Locked KDDTest+ for %s: f1=%.4f (meets_criterion=%s)",
                arch,
                float(result["f1"]),
                result.get("meets_project_criterion"),
            )

    print(render_hpo_log_markdown(results, winners))


if __name__ == "__main__":
    main()
