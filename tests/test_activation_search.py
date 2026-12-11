import json
import random
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import torch
from torch import nn
from torch.utils.data import TensorDataset

from src.activation_compare import compare_activations
from src.ga_search.nsga2 import HARDWARE_DIRECTIONS, run_nsga2
from src.model import architecture_cost, build_model
from src.random_search.run_search import run_random_search
from src.search_space import (
    ACTIVATION_CHOICES,
    architecture_count,
    canonical_architecture,
    mutate_architecture,
    random_architecture,
    uniform_crossover,
    validate_architecture,
)


ARCHITECTURE = {
    "stage_blocks": [1, 1, 1, 1],
    "stage_channels": [16, 32, 64, 128],
    "kernel_sizes": [3, 3, 3, 3],
    "dropout": 0.0,
}


class ActivationSearchTests(unittest.TestCase):
    def test_legacy_architecture_matches_explicit_relu(self):
        legacy = build_model(ARCHITECTURE)
        explicit = build_model({**ARCHITECTURE, "activation": "relu"})
        explicit.load_state_dict(legacy.state_dict())
        self.assertEqual(
            canonical_architecture(ARCHITECTURE),
            '{"dropout":0.0,"kernel_sizes":[3,3,3,3],"stage_blocks":[1,1,1,1],'
            '"stage_channels":[16,32,64,128]}',
        )
        inputs = torch.randn(2, 3, 64, 64)
        with torch.inference_mode():
            torch.testing.assert_close(legacy.eval()(inputs), explicit.eval()(inputs))

    def test_activation_changes_residual_blocks_but_keeps_costs_and_stem(self):
        expected_costs = architecture_cost(ARCHITECTURE)
        for name, layer in zip(ACTIVATION_CHOICES, (nn.ReLU, nn.LeakyReLU, nn.SiLU, nn.GELU)):
            architecture = {**ARCHITECTURE, "activation": name}
            with self.subTest(activation=name):
                model = build_model(architecture)
                self.assertIsInstance(model.stem[2], nn.ReLU)
                for stage in model.stages:
                    self.assertIsInstance(stage[0].residual[2], layer)
                    self.assertIsInstance(stage[0].activation, layer)
                self.assertEqual(architecture_cost(architecture), expected_costs)

    def test_activation_is_inherited_mutated_and_counted(self):
        rng = random.Random(42)
        first = {**ARCHITECTURE, "activation": "relu"}
        second = {**ARCHITECTURE, "activation": "silu"}
        child = uniform_crossover(first, second, rng)
        self.assertIn(child["activation"], ("relu", "silu"))
        mutated = mutate_architecture(child, rng, probability=1)
        validate_architecture(mutated)
        self.assertNotEqual(mutated["activation"], child["activation"])
        self.assertNotEqual(canonical_architecture(first), canonical_architecture(second))
        self.assertNotIn("activation", random_architecture(rng))
        self.assertEqual(architecture_count(True), architecture_count() * len(ACTIVATION_CHOICES))
        with self.assertRaisesRegex(ValueError, "activation"):
            validate_architecture({**ARCHITECTURE, "activation": "unknown"})

    def test_ga_and_random_evaluate_explicit_activations(self):
        for method, options in ((run_nsga2, {"population_size": 4}), (run_random_search, {})):
            with self.subTest(method=method.__name__):
                def fitness(architecture, seed):
                    self.assertIn(architecture["activation"], ACTIVATION_CHOICES)
                    return 0.8, 1000, 10000

                result = method(
                    fitness, evaluation_budget=10, seed=42, directions=HARDWARE_DIRECTIONS,
                    activation_aware=True, **options,
                )
                self.assertEqual(len(result["evaluated"]), 10)
                self.assertEqual(len({canonical_architecture(x.architecture) for x in result["evaluated"]}), 10)

    def test_fixed_comparison_changes_only_activation_and_reuses_cache(self):
        dummy = TensorDataset(torch.zeros(2, 3, 64, 64), torch.tensor([0, 1]))
        with TemporaryDirectory() as output, \
                patch("src.search_runtime.load_data", return_value=(dummy, dummy)), \
                patch("src.search_runtime.train_model", return_value=(
                    {"val_macro_auc_ovr": 0.8, "val_macro_f1": 0.6}, [], 0.0,
                )) as train:
            args = SimpleNamespace(
                output_dir=Path(output), seed=42, budget=4, epochs=1, batch_size=2, device="cpu",
            )
            path = compare_activations(args, ARCHITECTURE)
            summary = json.loads(path.read_text(encoding="utf-8"))
            rows = summary["evaluated"]
            self.assertEqual([x["architecture"]["activation"] for x in rows], list(ACTIVATION_CHOICES))
            self.assertEqual(summary["new_trainings"], 4)
            self.assertEqual(summary["config"]["fixed_architecture"], ARCHITECTURE)
            self.assertEqual(len({(x["parameter_count"], x["macs"]) for x in rows}), 1)
            self.assertEqual(rows[0]["delta_val_auc_vs_relu"], 0)
            self.assertEqual(rows[0]["val_macro_f1"], 0.6)
            self.assertTrue(all(call.kwargs["batch_size"] == 2 for call in train.call_args_list))

            compare_activations(args, ARCHITECTURE)
            summary = json.loads(path.read_text(encoding="utf-8"))
            self.assertEqual((summary["new_trainings"], summary["cache_hits"]), (0, 4))
            self.assertEqual(train.call_count, 4)
