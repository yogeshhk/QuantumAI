"""Offline tests: the data, the circuit, its gradient, the training loop and the benchmark."""

import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch
from qiskit import QuantumCircuit
from qiskit.quantum_info import SparsePauliOp, Statevector

PROJECT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT))

from small_network.__main__ import benchmark, load_config  # noqa: E402
from small_network.core import (ClassicalNetwork, QuantumNetwork, circuit, count_weights, device_circuits,  # noqa: E402
                                load_split, train)


def random_inputs():
    rng = np.random.default_rng(0)
    return torch.tensor(rng.normal(size=(2, 2, 3))), torch.tensor(rng.normal(size=(4, 2)))


class DataTests(unittest.TestCase):
    def test_parts_do_not_overlap_and_have_the_right_size(self):
        config = load_config()
        for name in config["datasets"]:
            data = load_split(name, config, 0)
            self.assertEqual([len(data[p][0]) for p in ("train", "valid")], [config["train_rows"], config["valid_rows"]])
            rows = [tuple(row) for part in data.values() for row in part[0].tolist()]
            self.assertEqual(len(rows), len(set(rows)))

    def test_unknown_dataset_is_rejected(self):
        with self.assertRaises(ValueError):
            load_split("nothing", load_config(), 0)


class NetworkTests(unittest.TestCase):
    def test_circuit_agrees_with_qiskit(self):
        weights, x = random_inputs()
        ours = circuit(weights, x)
        for row, value in zip(x.tolist(), ours):
            other = QuantumCircuit(2)
            for layer in weights.tolist():
                for wire in range(2):
                    other.ry(row[wire], wire)
                    phi, theta, omega = layer[wire]
                    other.rz(phi, wire)
                    other.ry(theta, wire)
                    other.rz(omega, wire)
                other.cx(0, 1)
            wanted = Statevector(other).expectation_value(SparsePauliOp("IZ")).real     # Z on qubit 0
            self.assertAlmostEqual(float(value), wanted)

    def test_gradient_matches_the_parameter_shift_rule(self):
        weights, x = random_inputs()
        weights.requires_grad_(True)
        circuit(weights, x[0]).backward()
        shift = torch.zeros_like(weights)
        shift[1, 0, 1] = np.pi / 2
        with torch.no_grad():
            wanted = (circuit(weights + shift, x[0]) - circuit(weights - shift, x[0])) / 2
        self.assertAlmostEqual(float(weights.grad[1, 0, 1]), float(wanted))

    def test_sizes_are_paired(self):
        config = load_config()
        for layers, hidden in zip(config["layers"], config["hidden"]):
            self.assertLessEqual(abs(count_weights(QuantumNetwork(layers)) - count_weights(ClassicalNetwork(hidden))), 1)

    def test_training_lowers_the_loss_and_repeats(self):
        data = load_split("moons", load_config(), 0)["train"]
        for kind in (QuantumNetwork, ClassicalNetwork):
            _, losses = train(kind, 2, 0.1, data, 25, 0)
            _, again = train(kind, 2, 0.1, data, 25, 0)
            self.assertLess(losses[-1], losses[0])
            np.testing.assert_allclose(losses, again)

    def test_circuit_count(self):
        self.assertEqual(device_circuits(layers=1, rows=2, steps=3), 3 * 2 * 13)


class BenchmarkTests(unittest.TestCase):
    def test_small_benchmark_writes_its_files(self):
        config = {**load_config(), "datasets": ["moons"], "seeds": [0], "layers": [1], "hidden": [2],
                  "learning_rates": [0.1], "steps": 3}
        with tempfile.TemporaryDirectory() as folder:
            self.assertIn("Logistic regression", benchmark(config, Path(folder)))
            self.assertEqual({p.name for p in Path(folder).iterdir()}, {"results.csv", "summary.md"})

    @unittest.skipUnless((PROJECT / "results" / "summary.md").exists(), "the benchmark has not been run yet")
    def test_readme_shows_the_measured_table(self):
        summary = (PROJECT / "results" / "summary.md").read_text(encoding="utf-8")
        self.assertIn(summary.strip(), (PROJECT / "README.md").read_text(encoding="utf-8"))


if __name__ == "__main__":
    unittest.main()
