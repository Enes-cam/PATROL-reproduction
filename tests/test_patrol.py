from pathlib import Path
import unittest

from patrol.core import Circuit, ga, profile_rare_nets, pso


ROOT = Path(__file__).resolve().parents[1]


class CircuitTests(unittest.TestCase):
    def test_c17_shape_and_simulation(self):
        circuit = Circuit.from_bench(ROOT / "c17.bench")
        self.assertEqual(len(circuit.inputs), 5)
        self.assertEqual(len(circuit.outputs), 2)
        self.assertEqual(len(circuit.gates), 6)
        values = circuit.simulate([0, 0, 0, 0, 0])
        self.assertTrue(set(values.values()) <= {0, 1})

    def test_vector_validation(self):
        circuit = Circuit.from_bench(ROOT / "c17.bench")
        with self.assertRaises(ValueError):
            circuit.simulate([0])
        with self.assertRaises(ValueError):
            circuit.simulate([0, 0, 0, 0, 2])

    def test_sequential_bench_is_rejected(self):
        with self.assertRaisesRegex(ValueError, "DFF"):
            Circuit.from_bench(ROOT / "s15850.bench")


class AlgorithmTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.circuit = Circuit.from_bench(ROOT / "c17.bench")
        cls.profile = profile_rare_nets(
            cls.circuit,
            samples=100,
            alpha_low=0.0,
            alpha_high=0.5,
            seed=7,
            target_mode="zero-transition",
        )

    def test_profile_is_reproducible(self):
        other = profile_rare_nets(
            self.circuit,
            samples=100,
            alpha_low=0.0,
            alpha_high=0.5,
            seed=7,
            target_mode="zero-transition",
        )
        self.assertEqual(self.profile, other)

    def test_pso_returns_binary_vectors(self):
        result = pso(
            self.circuit,
            self.profile,
            seed=3,
            particles=6,
            iterations=4,
        )
        self.assertEqual(len(result.best_individuals), 8)
        self.assertTrue(set(result.global_best) <= {0, 1})

    def test_ga_returns_requested_binary_vectors(self):
        result = ga(
            self.circuit,
            self.profile,
            [0] * len(self.circuit.inputs),
            seed=3,
            vector_count=12,
        )
        self.assertEqual(len(result), 12)
        self.assertTrue(all(set(vector) <= {0, 1} for vector in result))


if __name__ == "__main__":
    unittest.main()
