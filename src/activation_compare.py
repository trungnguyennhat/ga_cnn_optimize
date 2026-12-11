"""Compare residual-block activations on one fixed ResNet architecture."""

import argparse
import json
from pathlib import Path

from src.model import BASELINE_ARCHITECTURE
from src.search_runtime import (
    ACTIVATION_RESULTS,
    HARDWARE_RESULTS,
    SEARCH_EPOCHS,
    SearchEvaluator,
    save_json,
)
from src.search_space import ACTIVATION_CHOICES, validate_architecture
from src.train import PROJECT_ROOT


def compare_activations(args, architecture: dict) -> Path:
    validate_architecture(architecture)
    fixed_architecture = {gene: value for gene, value in architecture.items() if gene != "activation"}
    evaluator = SearchEvaluator(
        args,
        experiment="activation_comparison",
        label="Fixed-architecture activation comparison",
        search_config={"budget": args.budget, "fixed_architecture": fixed_architecture},
        hardware_aware=True,
        activation_aware=True,
        batch_size=args.batch_size,
    )
    evaluated = []
    for activation in ACTIVATION_CHOICES:
        candidate = {**fixed_architecture, "activation": activation}
        auc, parameters, macs = evaluator(candidate, args.seed)
        evaluation = evaluator.records[-1]
        record = json.loads(Path(evaluation["result"]).read_text(encoding="utf-8"))
        evaluated.append({
            **evaluation,
            "architecture": candidate,
            "val_macro_auc_ovr": auc,
            "val_macro_f1": record["metrics"]["val_macro_f1"],
            "parameter_count": parameters,
            "macs": macs,
        })

    relu = evaluated[0]
    for row in evaluated:
        row["delta_val_auc_vs_relu"] = row["val_macro_auc_ovr"] - relu["val_macro_auc_ovr"]
        row["delta_val_macro_f1_vs_relu"] = row["val_macro_f1"] - relu["val_macro_f1"]
    path = evaluator.output / "summary.json"
    save_json(path, {
        "experiment": evaluator.experiment,
        "config": evaluator.run_config,
        "evaluations": len(evaluated),
        "new_trainings": evaluator.trained,
        "cache_hits": evaluator.hits,
        "runtime_seconds": evaluator.runtime_seconds,
        "evaluated": evaluated,
    })
    return path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--architecture-json", type=Path,
                        help="Architecture object or result JSON. Defaults to ResNet-18.")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--epochs", type=int, default=SEARCH_EPOCHS)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--device", default="auto")
    parser.add_argument(
        "--output-dir", type=Path,
        default=PROJECT_ROOT / "results" / HARDWARE_RESULTS / ACTIVATION_RESULTS / "comparison",
    )
    args = parser.parse_args()
    if min(args.epochs, args.batch_size) < 1:
        parser.error("epochs and batch-size must be positive")

    architecture = BASELINE_ARCHITECTURE
    if args.architecture_json is not None:
        try:
            record = json.loads(args.architecture_json.read_text(encoding="utf-8"))
            architecture = record.get("architecture", record) if isinstance(record, dict) else record
            validate_architecture(architecture)
        except (OSError, ValueError) as error:
            parser.error(f"{args.architecture_json}: {error}")
    args.budget = len(ACTIVATION_CHOICES)
    print(f"summary={compare_activations(args, architecture)}", flush=True)


if __name__ == "__main__":
    main()
