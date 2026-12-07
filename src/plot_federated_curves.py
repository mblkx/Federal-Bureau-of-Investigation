"""Wykres F1 vs runda z logu JSON M3.2 (``--rounds-log-out``).

CLI::

    py -m src.plot_federated_curves --rounds-log-in results/federated/iid_mlp_rounds.json
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any


def load_rounds_log(path: str | Path) -> dict[str, Any]:
    """Wczytaj plik JSON z ``write_federated_run``."""
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    if "rounds" not in data or not data["rounds"]:
        raise ValueError(f"{path}: missing or empty 'rounds' array")
    return data


def f1_series_from_rounds_log(
    data: dict[str, Any],
) -> tuple[list[int], list[float], list[float]]:
    """Zwróć ``(numery_rund, f1_test, f1_validation_global)``."""
    round_ids: list[int] = []
    test_f1: list[float] = []
    val_f1: list[float] = []
    for entry in data["rounds"]:
        round_ids.append(int(entry["round"]))
        test_f1.append(float(entry["test"]["f1"]))
        val_f1.append(float(entry["validation_global"]["f1"]))
    return round_ids, test_f1, val_f1


def project_f1_threshold(data: dict[str, Any], default: float = 0.89) -> float:
    """Próg F1 z ``final`` lub domyślny 0,89."""
    final = data.get("final") or {}
    if "f1_threshold" in final:
        return float(final["f1_threshold"])
    return default


def default_output_path(rounds_log: Path) -> Path:
    """np. ``iid_mlp_rounds.json`` → ``iid_mlp_f1_curve.png`` w tym samym katalogu."""
    name = rounds_log.name
    if name.endswith("_rounds.json"):
        stem = name[: -len("_rounds.json")]
    else:
        stem = rounds_log.stem
    return rounds_log.parent / f"{stem}_f1_curve.png"


def plot_f1_vs_round(
    data: dict[str, Any],
    out_path: str | Path,
    *,
    show_validation: bool = True,
) -> Path:
    """Rysuje i zapisuje krzywą F1 (KDDTest+ i opcjonalnie walidacja globalna)."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    round_ids, test_f1, val_f1 = f1_series_from_rounds_log(data)
    cfg = data.get("config") or {}
    partition = cfg.get("shard_partition", "?")
    architecture = cfg.get("architecture", "?")
    threshold = project_f1_threshold(data)

    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    fig, ax = plt.subplots(figsize=(7, 4))
    ax.plot(round_ids, test_f1, marker="o", label="F1 (KDDTest+)")
    if show_validation:
        ax.plot(round_ids, val_f1, marker="s", linestyle="--", label="F1 (validation global)")
    ax.axhline(threshold, color="gray", linestyle=":", linewidth=1, label=f"criterion F1={threshold:.2f}")
    ax.set_xlabel("Runda FedAvg")
    ax.set_ylabel("F1")
    ax.set_title(f"FedAvg — {architecture}, partition={partition}")
    ax.set_xticks(round_ids)
    ax.set_ylim(0.0, 1.0)
    ax.legend(loc="lower right")
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    return out_path


def main() -> None:
    ap = argparse.ArgumentParser(
        description="Plot F1 vs federation round from M3.2 rounds JSON.",
    )
    ap.add_argument(
        "--rounds-log-in",
        required=True,
        help="Path to JSON from run_federated --rounds-log-out",
    )
    ap.add_argument(
        "--out",
        default=None,
        help="Output PNG (default: <stem>_f1_curve.png next to input)",
    )
    ap.add_argument(
        "--no-validation-curve",
        action="store_true",
        help="Plot only KDDTest+ F1, skip validation_global",
    )
    args = ap.parse_args()

    log_path = Path(args.rounds_log_in)
    data = load_rounds_log(log_path)
    out = Path(args.out) if args.out else default_output_path(log_path)
    saved = plot_f1_vs_round(
        data,
        out,
        show_validation=not args.no_validation_curve,
    )
    print(f"saved {saved}")


if __name__ == "__main__":
    main()