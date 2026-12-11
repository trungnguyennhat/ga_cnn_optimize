"""Run NSGA-II architecture search with measured ResNet validation fitness."""

import argparse
import json
from pathlib import Path

from src.ga_search.nsga2 import run_nsga2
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


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--budget", type=int, default=60)
    parser.add_argument("--population-size", type=int, default=10)
    parser.add_argument("--epochs", type=int, default=SEARCH_EPOCHS)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--hardware-aware", action="store_true", help="Add MACs as a third objective")
    parser.add_argument("--activation-aware", action="store_true", help="Search one activation gene shared by all residual blocks")
    parser.add_argument("--output-dir", type=Path)
    args = parser.parse_args()
    if min(args.budget, args.population_size, args.epochs, args.batch_size) <= 0:
        parser.error("budget, population-size, epochs and batch-size must be positive")
    if args.output_dir is None:
        root = PROJECT_ROOT / "results"
        if args.hardware_aware:
            root /= HARDWARE_RESULTS
        if args.activation_aware:
            root /= ACTIVATION_RESULTS
        args.output_dir = root / "ga_search"
    search_config = {
        "budget": args.budget, "population_size": args.population_size,
        "tournament_size": 3, "crossover_rate": 0.8,
        "mutation_probability": 0.15,
    }
    evaluator = SearchEvaluator(
        args, experiment="ga_search", label="GA-NAS", search_config=search_config,
        hardware_aware=args.hardware_aware,
        activation_aware=args.activation_aware,
        batch_size=args.batch_size,
    )
    result = run_nsga2(
        evaluator,
        seed=args.seed,
        evaluation_budget=args.budget,
        population_size=args.population_size,
        tournament_size=search_config["tournament_size"],
        crossover_rate=search_config["crossover_rate"],
        mutation_probability=search_config["mutation_probability"],
        directions=evaluator.directions,
        activation_aware=args.activation_aware,
    )
    assert result["evaluations"] == len(evaluator.records) == evaluator.trained + evaluator.hits == args.budget

    summary = {
        "experiment": "ga_search", "config": evaluator.run_config,
        "evaluations": result["evaluations"], "generations": result["generations"],
        "new_trainings": evaluator.trained, "cache_hits": evaluator.hits,
        "runtime_seconds": evaluator.runtime_seconds,
        "pareto_front": [serialize_individual(item) for item in result["pareto_front"]],
        "evaluated": serialize_evaluated(result["evaluated"], evaluator.records),
    }
    save_json(evaluator.output / "summary.json", summary)
    print(json.dumps({"evaluations": result["evaluations"],
                      "new_trainings": evaluator.trained,
                      "cache_hits": evaluator.hits,
                      "pareto_front": summary["pareto_front"],
                      "result": str(evaluator.output / "summary.json")}, indent=2), flush=True)


if __name__ == "__main__":
    main()
