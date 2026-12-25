"""Offline tests: the data, the baselines, the constraint and the circuit."""

import sys
import tempfile
import unittest
from itertools import combinations
from pathlib import Path

import numpy as np
from qiskit import QuantumCircuit
from qiskit.quantum_info import Statevector

PROJECT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT))

from portfolio.benchmark import benchmark, load_config  # noqa: E402
from portfolio.classical import exact, local_search  # noqa: E402
from portfolio.data import make_portfolio  # noqa: E402
from portfolio.qaoa import build_circuit, dicke, probabilities, sample_circuit, samples_for_99  # noqa: E402
from portfolio.quantum import constrained_arm, penalty_arm  # noqa: E402

ANGLES = [0.4, 0.9, -0.6, -0.2]


def circuit_probabilities(arm, params):
    """Probabilities of the arm's states in the Qiskit circuit, and the total outside them."""
    full = Statevector(build_circuit(arm, params)).probabilities()
    numbers = arm.bits.astype(np.int64) @ (1 << np.arange(arm.qubits))
    return full[numbers], 1 - full[numbers].sum()


class DataTests(unittest.TestCase):
    def test_same_seed_same_market(self):
        one, two, other = make_portfolio(6, 2, 1), make_portfolio(6, 2, 1), make_portfolio(6, 2, 2)
        np.testing.assert_array_equal(one.covariance, two.covariance)
        self.assertFalse(np.allclose(one.mean, other.mean))

    def test_cost_matches_the_formula(self):
        problem = make_portfolio(6, 3, 1)
        weights = np.array([1, 0, 1, 0, 0, 1]) / 3
        expected = 3.0 * weights @ problem.covariance @ weights - problem.mean @ weights
        self.assertAlmostEqual(float(problem.cost([0, 2, 5])), expected)

    def test_bad_pick_is_rejected(self):
        with self.assertRaises(ValueError):
            make_portfolio(4, 4, 0)


class ClassicalTests(unittest.TestCase):
    def test_exact_agrees_with_a_plain_loop(self):
        problem = make_portfolio(8, 3, 5)
        chosen, cost, count = exact(problem)
        plain = {choice: float(problem.cost(choice)) for choice in combinations(range(8), 3)}
        self.assertEqual(chosen, min(plain, key=plain.get))
        self.assertAlmostEqual(cost, min(plain.values()))
        self.assertEqual(count, 56)

    def test_local_search_is_allowed_and_not_better_than_exact(self):
        for seed in range(5):
            problem = make_portfolio(9, 4, seed)
            chosen, cost, _ = local_search(problem)
            self.assertEqual(len(set(chosen)), 4)
            self.assertAlmostEqual(cost, float(problem.cost(chosen)))
            self.assertGreaterEqual(cost, exact(problem)[1] - 1e-12)


class QuantumTests(unittest.TestCase):
    def setUp(self):
        self.problem = make_portfolio(6, 3, 3)

    def test_start_state_is_an_equal_mix(self):
        for n, ones in [(3, 1), (5, 1), (6, 3), (5, 4)]:
            circuit = QuantumCircuit(n)
            dicke(circuit, list(range(n)), ones)
            probs = Statevector(circuit).probabilities()
            wanted = np.array([bin(state).count("1") == ones for state in range(2**n)])
            np.testing.assert_allclose(probs, wanted / wanted.sum(), atol=1e-10)

    def test_energy_equals_cost_on_allowed_states(self):
        for arm in (constrained_arm(self.problem), penalty_arm(self.problem, 1.0)):
            np.testing.assert_allclose(arm.energies[arm.feasible], arm.costs[arm.feasible], atol=1e-10)

    def test_qiskit_circuit_matches_the_numpy_simulation(self):
        for arm in (constrained_arm(self.problem), penalty_arm(self.problem, 1.0)):
            inside, outside = circuit_probabilities(arm, ANGLES)
            np.testing.assert_allclose(inside, probabilities(arm, ANGLES), atol=1e-9)
            self.assertAlmostEqual(outside, 0, places=9)

    def test_every_constrained_sample_obeys_the_rule(self):
        counts = sample_circuit(build_circuit(constrained_arm(self.problem), ANGLES), 500, 0)
        self.assertEqual(sum(counts.values()), 500)
        self.assertEqual({bin(state).count("1") for state in counts}, {3})

    def test_samples_for_99(self):
        self.assertEqual(samples_for_99(0.5), 7)
        self.assertEqual(samples_for_99(1.0), 1)
        self.assertEqual(samples_for_99(0.0), float("inf"))


class BenchmarkTests(unittest.TestCase):
    def test_small_benchmark_writes_its_files(self):
        config = {**load_config(), "sizes": [[5, 2]], "seeds": [0], "layers": 1, "restarts": 1, "maxiter": 10,
                  "tuning_seeds": [100], "tuning_size": [5, 2], "tuning_layers": 1}
        with tempfile.TemporaryDirectory() as folder:
            table = benchmark(config, Path(folder), log=lambda text: None)
            names = {path.name for path in Path(folder).iterdir()}
        self.assertEqual(names, {"results.csv", "tuning.csv", "gates.csv", "summary.md"})
        self.assertIn("QAOA, constraint kept", table)

    def test_readme_table_is_the_measured_one(self):
        summary = (PROJECT / "results" / "summary.md").read_text(encoding="utf-8").strip()
        self.assertIn(summary, (PROJECT / "README.md").read_text(encoding="utf-8"))


if __name__ == "__main__":
    unittest.main()
