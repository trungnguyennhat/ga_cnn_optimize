import unittest
from unittest.mock import patch

from src.ga_search.nsga2 import HARDWARE_DIRECTIONS, Individual, run_nsga2
from src.search_space import canonical_architecture
from src.spea2_search.spea2 import run_spea2, select_archive


def synthetic_fitness(architecture, seed):
    return 0.9, sum(architecture["stage_channels"]), sum(architecture["stage_blocks"])


class SPEA2Tests(unittest.TestCase):
    def test_archive_prefers_nondominated_and_fills_by_dominance_strength(self):
        best = Individual({}, (0.9, 100, 1000))
        middle = Individual({}, (0.8, 200, 2000))
        worst = Individual({}, (0.7, 300, 3000))
        archive = select_archive([worst, middle, best], 2)
        self.assertEqual([item for item, _ in archive], [best, middle])
        self.assertLess(archive[0][1], 1)
        self.assertGreater(archive[1][1], 2)

    def test_archive_truncation_preserves_extremes_of_a_tradeoff(self):
        front = [
            Individual({}, (0.5, 100, 1000)),
            Individual({}, (0.7, 200, 1000)),
            Individual({}, (0.9, 300, 1000)),
        ]
        archive = select_archive(front, 2)
        self.assertEqual([item for item, _ in archive], [front[0], front[2]])

    def test_search_matches_nsga2_initial_population_and_is_reproducible(self):
        options = dict(seed=42, evaluation_budget=11, population_size=4)
        expected = run_nsga2(synthetic_fitness, directions=HARDWARE_DIRECTIONS, **options)
        result = run_spea2(synthetic_fitness, archive_size=3, **options)
        self.assertEqual(result, run_spea2(synthetic_fitness, archive_size=3, **options))
        self.assertEqual(
            [item.architecture for item in result["evaluated"][:4]],
            [item.architecture for item in expected["evaluated"][:4]],
        )
        self.assertEqual((result["evaluations"], result["generations"]), (11, 2))
        self.assertEqual(len(result["selection_archive"]), 3)
        keys = [canonical_architecture(item.architecture) for item in result["evaluated"]]
        self.assertEqual(len(set(keys)), 11)
        self.assertTrue(all("activation" not in item.architecture for item in result["evaluated"]))

    def test_global_front_can_be_larger_than_mating_archive(self):
        result = run_spea2(lambda architecture, seed: (0.9, 100, 1000),
                           seed=42, evaluation_budget=5, population_size=2, archive_size=1)
        self.assertEqual(len(result["selection_archive"]), 1)
        self.assertEqual(len(result["pareto_front"]), 5)

    def test_random_duplicates_fall_back_to_unused_architectures(self):
        architecture = {
            "stage_blocks": [1, 1, 1, 1], "stage_channels": [16, 32, 64, 128],
            "kernel_sizes": [3, 3, 3, 3], "dropout": 0.0,
        }
        with patch("src.spea2_search.spea2.random_architecture", return_value=architecture):
            result = run_spea2(synthetic_fitness, seed=42, evaluation_budget=3, population_size=3)
        self.assertEqual(len({canonical_architecture(x.architecture) for x in result["evaluated"]}), 3)
