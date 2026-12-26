"""Offline tests: the payments, the kernel, the scores and the benchmark."""

import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
from qiskit import QuantumCircuit
from qiskit.quantum_info import Statevector

PROJECT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT))

from fraud_screening.__main__ import benchmark, load_config  # noqa: E402
from fraud_screening.core import QUBITS, caught, encoded, load_split, overlap_circuit, quantum_kernel  # noqa: E402

SMALL = {"seeds": [0], "train_fraud": 15, "train_normal": 45, "valid_rows": 200, "test_rows": 300, "fraud_share": 0.1,
         "C": [1], "gamma": [0.1], "scale": [0.2], "logistic_C": [1], "forest_leaf": [2], "forest_columns": [2]}


class DataTests(unittest.TestCase):
    def test_sizes_shares_and_repeatability(self):
        config = load_config()
        one, two = load_split(config, 4), load_split(config, 4)
        self.assertEqual(one["train"][1].sum(), config["train_fraud"])
        self.assertEqual(one["test"][0].shape, (config["test_rows"], QUBITS))
        self.assertAlmostEqual(one["test"][1].mean(), config["fraud_share"], delta=0.01)
        np.testing.assert_array_equal(one["valid"][0], two["valid"][0])

    def test_every_trained_model_gets_the_same_number_of_settings(self):
        c = load_config()
        self.assertEqual({len(c["C"]) * len(c["gamma"]), len(c["C"]) * len(c["scale"]), len(c["logistic_C"]),
                          len(c["forest_leaf"]) * len(c["forest_columns"])}, {20})


class KernelTests(unittest.TestCase):
    def setUp(self):
        self.x = np.random.default_rng(0).normal(size=(6, QUBITS))

    def test_kernel_is_a_valid_similarity_table(self):
        for entangle in (True, False):
            table = quantum_kernel(entangle)(self.x, self.x, 0.4)
            np.testing.assert_allclose(np.diag(table), 1, atol=1e-10)
            self.assertGreater(np.linalg.eigvalsh(table).min(), -1e-10)

    def test_overlap_circuit_reads_the_same_value(self):
        table = quantum_kernel(True)(self.x, self.x, 1.0)
        self.assertAlmostEqual(float(overlap_circuit(self.x[1], self.x[4])[0]), table[1, 4])

    def test_encoding_agrees_with_qiskit(self):
        x = self.x[0]
        circuit = QuantumCircuit(QUBITS)
        for _ in range(2):
            for q in range(QUBITS):
                circuit.h(q)
                circuit.rz(2 * x[q], q)
            for q in range(QUBITS - 1):
                circuit.rzz(2 * x[q] * x[q + 1], q, q + 1)
        other = Statevector(circuit.reverse_bits()).data        # PennyLane writes wire 0 on the left
        self.assertAlmostEqual(abs(np.vdot(other, encoded(x, True))), 1.0)


class ScoreTests(unittest.TestCase):
    def test_caught_counts_only_the_reviewed_payments(self):
        y, score = np.array([1, 0, 1, 0, 0, 0, 0, 0, 0, 0]), np.arange(10, 0, -1)
        self.assertEqual(caught(y, score, 0.2), 0.5)
        self.assertEqual(caught(y, score, 0.3), 1.0)


class BenchmarkTests(unittest.TestCase):
    def test_small_benchmark_writes_its_files(self):
        with tempfile.TemporaryDirectory() as folder:
            self.assertIn("Random forest", benchmark({**load_config(), **SMALL}, Path(folder)))
            self.assertEqual({p.name for p in Path(folder).iterdir()}, {"results.csv", "summary.md"})

    @unittest.skipUnless((PROJECT / "results" / "summary.md").exists(), "the benchmark has not been run yet")
    def test_readme_shows_the_measured_table(self):
        summary = (PROJECT / "results" / "summary.md").read_text(encoding="utf-8")
        self.assertIn(summary.strip(), (PROJECT / "README.md").read_text(encoding="utf-8"))


if __name__ == "__main__":
    unittest.main()
