"""Offline tests: the data, the circuits, the noise model, the vote and the benchmark."""

import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
from qiskit import ClassicalRegister, transpile
from qiskit.quantum_info import Statevector
from qiskit_aer import AerSimulator
from sklearn.neighbors import KNeighborsClassifier

PROJECT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT))

from neighbours.__main__ import benchmark, load_config  # noqa: E402
from neighbours.core import (euclidean, fidelity, load_split, measured_distance, overlap_circuit,  # noqa: E402
                             prepare, swap_test_circuit, tune, vote)


class DataTests(unittest.TestCase):
    def test_prepared_rows_are_four_positive_numbers(self):
        config = load_config()
        for name in config["datasets"]:
            x, x_test, _, _ = load_split(name, config, 0)
            for rows in prepare(x, x_test):
                self.assertEqual(rows.shape[1], 4)
                self.assertTrue((rows >= 0.1 - 1e-9).all() and (rows <= 1 + 1e-9).all())

    def test_only_four_positive_features_are_used_as_measured(self):
        x, x_test, _, _ = load_split("iris", load_config(), 0)
        self.assertIs(prepare(x, x_test, rescale=False)[0], x)
        with self.assertRaises(ValueError):
            prepare(x - 5, x_test, rescale=False)

    def test_unknown_dataset_is_rejected(self):
        with self.assertRaises(ValueError):
            load_split("nothing", load_config(), 0)


class CircuitTests(unittest.TestCase):
    def setUp(self):
        self.a, self.b = np.random.default_rng(1).uniform(0.1, 1, size=(2, 5, 4))

    def test_both_circuits_read_the_fidelity(self):
        table = fidelity(self.a, self.b)
        for i in range(5):
            overlap = Statevector(overlap_circuit(self.a[i], self.b[i])).probabilities()[0]
            zero = Statevector(swap_test_circuit(self.a[i], self.b[i])).probabilities([0])[0]
            self.assertAlmostEqual(overlap, table[i, i])
            self.assertAlmostEqual(2 * zero - 1, table[i, i])

    def test_noise_model_matches_aer_counts(self):
        # A pair with a middling fidelity, so that the check is not trivial
        a, b, shots = np.array([1, 0.1, 0.1, 0.1]), np.array([0.3, 1, 0.1, 0.2]), 20000
        table = fidelity(a[None], b[None])
        simulator = AerSimulator(seed_simulator=0)
        for name, build, key in [("overlap", overlap_circuit, "00"), ("swap test", swap_test_circuit, "0")]:
            circuit = build(a, b)
            if name == "overlap":
                circuit.measure_all()
            else:
                circuit.add_register(ClassicalRegister(1))
                circuit.measure(0, 0)
            counts = simulator.run(transpile(circuit, simulator), shots=shots).result().get_counts()
            share = counts[key] / shots
            from_aer = 1 - share if name == "overlap" else 1 - (2 * share - 1)
            drawn = measured_distance(table, shots, name, np.random.default_rng(0))[0, 0]
            self.assertAlmostEqual(from_aer, 1 - table[0, 0], delta=0.03)
            self.assertAlmostEqual(drawn, 1 - table[0, 0], delta=0.03)


class VoteTests(unittest.TestCase):
    def test_vote_agrees_with_scikit_learn_for_one_neighbour(self):
        x, x_test, y, _ = load_split("iris", load_config(), 0)
        x, x_test = prepare(x, x_test)
        ours = vote(euclidean(x_test, x), y, 1)
        theirs = KNeighborsClassifier(1).fit(x, y).predict(x_test)
        self.assertGreaterEqual(np.mean(ours == theirs), 0.98)      # equal distances may be ordered differently

    def test_tie_goes_to_the_nearest_row(self):
        self.assertEqual(vote(np.array([[0.3, 0.1, 0.2, 0.4]]), np.array([0, 1, 0, 1]), 4)[0], 1)

    def test_settings_are_among_the_choices(self):
        config = load_config()
        for name in config["datasets"]:
            x, _, y, _ = load_split(name, config, 0)
            rescale, k = tune(euclidean, x, y, config, 0)
            self.assertIn(k, config["neighbours"])
            self.assertTrue(rescale or name == "iris")


class BenchmarkTests(unittest.TestCase):
    def test_small_benchmark_writes_its_files(self):
        config = {**load_config(), "datasets": ["iris"], "seeds": [0], "shots": [10], "repeats": 1}
        with tempfile.TemporaryDirectory() as folder:
            self.assertIn("Euclidean", benchmark(config, Path(folder)))
            self.assertEqual({p.name for p in Path(folder).iterdir()}, {"results.csv", "summary.md"})

    def test_readme_shows_the_measured_table(self):
        summary = (PROJECT / "results" / "summary.md").read_text(encoding="utf-8")
        self.assertIn(summary.strip(), (PROJECT / "README.md").read_text(encoding="utf-8"))


if __name__ == "__main__":
    unittest.main()
