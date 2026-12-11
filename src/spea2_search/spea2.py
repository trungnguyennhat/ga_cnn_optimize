"""SPEA2 with a supplied fitness callback and a fixed ReLU search space."""

import math
import random
from copy import deepcopy
from itertools import product

from src.ga_search.nsga2 import (
    HARDWARE_DIRECTIONS,
    Individual,
    crowding_distance,
    dominates,
    nondominated_sort,
)
from src.search_space import (
    DROPOUT_CHOICES,
    KERNEL_CHOICES,
    STAGE_BLOCK_CHOICES,
    STAGE_CHANNEL_CHOICES,
    architecture_count,
    canonical_architecture,
    mutate_architecture,
    random_architecture,
    uniform_crossover,
)


CROSSOVER_RATE = 0.8
MUTATION_PROBABILITY = 0.15
TOURNAMENT_SIZE = 2


def select_archive(candidates: list[Individual], capacity: int) -> list[tuple[Individual, float]]:
    """Return archive members and their SPEA2 fitness for the next tournament."""
    objectives = [item.fitness for item in candidates]
    size = len(candidates)
    dominated = [
        [j for j, right in enumerate(objectives) if dominates(left, right, HARDWARE_DIRECTIONS)]
        for left in objectives
    ]
    raw_fitness = [0] * size
    for losers in dominated:
        for j in losers:
            raw_fitness[j] += len(losers)

    columns = list(zip(*objectives))
    minima = [min(column) for column in columns]
    spans = [max(column) - low for column, low in zip(columns, minima)]
    points = [
        [(value - low) / span if span else 0.0 for value, low, span in zip(row, minima, spans)]
        for row in objectives
    ]
    distances = [[math.dist(left, right) for right in points] for left in points]
    neighbor = min(math.isqrt(size), size - 1)
    scores = []
    for i, raw in enumerate(raw_fitness):
        neighbors = sorted(distance for j, distance in enumerate(distances[i]) if j != i)
        density = 1 / (neighbors[neighbor - 1] + 2) if neighbors else 0.0
        scores.append(raw + density)

    kept = [i for i, raw in enumerate(raw_fitness) if raw == 0]
    if len(kept) < capacity:
        ranked = sorted((i for i, raw in enumerate(raw_fitness) if raw > 0), key=scores.__getitem__)
        kept.extend(ranked[:capacity - len(kept)])
    while len(kept) > capacity:
        # Compare all neighbor distances in order to break truncation ties.
        closest = min(kept, key=lambda i: sorted(distances[i][j] for j in kept if j != i))
        kept.remove(closest)
    return [(candidates[i], scores[i]) for i in kept]


def _enumerate_architectures():
    # Used only when random proposals cannot find an unused architecture.
    for blocks, channels, kernels, dropout in product(
        product(STAGE_BLOCK_CHOICES, repeat=4),
        product(*STAGE_CHANNEL_CHOICES),
        product(KERNEL_CHOICES, repeat=4),
        DROPOUT_CHOICES,
    ):
        yield {
            "stage_blocks": list(blocks), "stage_channels": list(channels),
            "kernel_sizes": list(kernels), "dropout": dropout,
        }


def run_spea2(
    fitness_callback, *, seed: int, evaluation_budget: int,
    population_size: int = 10, archive_size: int = 10,
) -> dict:
    """Evaluate unique chromosomes and return both the mating archive and global front."""
    for name, value in (("evaluation_budget", evaluation_budget),
                        ("population_size", population_size), ("archive_size", archive_size)):
        if type(value) is not int or value < 1:
            raise ValueError(f"{name} must be a positive integer")
    if evaluation_budget > architecture_count():
        raise ValueError("evaluation budget exceeds the number of unique architectures")

    rng = random.Random(seed)
    evaluated = {}
    fallback = _enumerate_architectures()
    archive = []

    def tournament():
        contenders = rng.choices(archive, k=TOURNAMENT_SIZE)
        return min(contenders, key=lambda entry: entry[1])[0].architecture

    def evaluate(candidate, key):
        auc, *costs = fitness_callback(deepcopy(candidate), seed)
        if not math.isfinite(auc) or not 0 <= auc <= 1:
            raise ValueError("fitness AUC must be finite and in [0, 1]")
        if len(costs) != 2 or any(type(cost) is not int or cost <= 0 for cost in costs):
            raise ValueError("fitness must include positive integer parameter and MAC counts")
        individual = Individual(candidate, (float(auc), *costs))
        evaluated[key] = individual
        return individual

    def new_individual():
        for attempt in range(200):
            if archive and attempt < 100:
                first, second = tournament(), tournament()
                child = uniform_crossover(first, second, rng) if rng.random() < CROSSOVER_RATE else first
                candidate = mutate_architecture(child, rng, MUTATION_PROBABILITY)
            else:
                candidate = random_architecture(rng)
            key = canonical_architecture(candidate)
            if key not in evaluated:
                return evaluate(candidate, key)
        for candidate in fallback:
            key = canonical_architecture(candidate)
            if key not in evaluated:
                return evaluate(candidate, key)
        raise RuntimeError("No unseen architectures remain")

    initial = min(population_size, evaluation_budget)
    population = [new_individual() for _ in range(initial)]
    archive = select_archive(population, archive_size)
    generations = 0
    while len(evaluated) < evaluation_budget:
        remaining = min(population_size, evaluation_budget - len(evaluated))
        population = [new_individual() for _ in range(remaining)]
        archive = select_archive(population + [item for item, _ in archive], archive_size)
        generations += 1

    # Pareto ranks and crowding are shared reporting fields, not SPEA2 fitness.
    history = list(evaluated.values())
    fronts = nondominated_sort(history, HARDWARE_DIRECTIONS)
    for front in fronts:
        crowding_distance(front)
    return {
        "evaluations": len(history), "generations": generations, "evaluated": history,
        "selection_archive": archive, "pareto_front": fronts[0],
    }
