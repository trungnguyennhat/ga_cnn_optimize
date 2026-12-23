"""Search ResNet architectures with SPEA2 for AUC, parameters, and MACs."""

import argparse
from pathlib import Path

from src.search_space import architecture_count
from src.spea2_search.spea2 import (
    CROSSOVER_RATE,
    MUTATION_PROBABILITY,
    TOURNAMENT_SIZE,
    run_spea2,
)


def main():
    from src.search_runtime import (
        ACTIVATION_RESULTS,
        HARDWARE_RESULTS,
        SEARCH_EPOCHS,
        SearchEvaluator,
        save_json,
        serialize_evaluated,
        serialize_individual,
    )
    from src.train import PROJECT_ROOT

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--budget", type=int, default=60)
    parser.add_argument("--population-size", type=int, default=10)
    parser.add_argument("--archive-size", type=int, default=10)
    parser.add_argument("--epochs", type=int, default=SEARCH_EPOCHS)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--activation-aware", action="store_true",
                        help="search the activation gene along with the architecture")
    parser.add_argument(
        "--output-dir", type=Path,
    )
    args = parser.parse_args()
    if min(args.population_size, args.archive_size, args.epochs, args.batch_size) < 1:
        parser.error("population-size, archive-size, epochs and batch-size must be positive")
    maximum = architecture_count(args.activation_aware)
    if not 1 <= args.budget <= maximum:
        parser.error(f"budget must be between 1 and {maximum}")
    if args.output_dir is None:
        root = PROJECT_ROOT / "results" / HARDWARE_RESULTS
        if args.activation_aware:
            root /= ACTIVATION_RESULTS
        args.output_dir = root / "spea2_search"

    evaluator = SearchEvaluator(
        args, experiment="spea2_search", label="SPEA2-NAS", hardware_aware=True,
        batch_size=args.batch_size, activation_aware=args.activation_aware,
        search_config={
            "budget": args.budget, "population_size": args.population_size,
            "archive_size": args.archive_size, "tournament_size": TOURNAMENT_SIZE,
            "crossover_rate": CROSSOVER_RATE, "mutation_probability": MUTATION_PROBABILITY,
            "distance_normalization": "min_max_over_population_and_archive",
        },
    )
    result = run_spea2(
        evaluator, seed=args.seed, evaluation_budget=args.budget,
        population_size=args.population_size, archive_size=args.archive_size,
        activation_aware=args.activation_aware,
    )
    evaluated = serialize_evaluated(result["evaluated"], evaluator.records)
    assert len(evaluated) == evaluator.trained + evaluator.hits == args.budget

    parameter_limit = 1_000_000
    mac_limit = 500_000_000
    compact = (
        row for row in evaluated
        if row["parameter_count"] < parameter_limit and row["macs"] < mac_limit
    )
    best_compact = max(
        compact, key=lambda row: (row["val_macro_auc_ovr"], -row["parameter_count"], -row["macs"]),
        default=None,
    )
    output = evaluator.output / "summary.json"
    save_json(output, {
        "experiment": "spea2_search", "config": evaluator.run_config,
        "evaluations": result["evaluations"], "generations": result["generations"],
        "new_trainings": evaluator.trained, "cache_hits": evaluator.hits,
        "runtime_seconds": evaluator.runtime_seconds,
        "selection_archive": [
            {**serialize_individual(item), "spea2_fitness": score}
            for item, score in result["selection_archive"]
        ],
        "pareto_front": [serialize_individual(item) for item in result["pareto_front"]],
        "evaluated": evaluated,
        "compact_limits": {"parameter_count_lt": parameter_limit, "macs_lt": mac_limit},
        "best_compact": best_compact,
    })
    print(f"summary={output}", flush=True)


if __name__ == "__main__":
    main()
