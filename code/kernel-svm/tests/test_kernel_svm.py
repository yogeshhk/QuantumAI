"""Offline tests: the split, the kernel, the circuit and the benchmark."""

import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

PROJECT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT))

from kernel_svm.__main__ import benchmark, load_config  # noqa: E402
from kernel_svm.core import QuantumKernel, finite_shot_accuracy, kernel_grids, load_split, overlap_circuit, tune  # noqa: E402


class DataTests(unittest.TestCase):
    def test_split_sizes_and_repeatability(self):
        config = load_config()
        for name in config["datasets"]:
            one, two = load_split(name, config, 3), load_split(name, config, 3)
            self.assertEqual(len(one[0]), config["train_rows"])
            self.assertEqual(set(one[2]), {0, 1})
            np.testing.assert_array_equal(one[1], two[1])

    def test_unknown_dataset_is_rejected(self):
        with self.assertRaises(ValueError):
            load_split("nothing", load_config(), 0)


class KernelTests(unittest.TestCase):
    def setUp(self):
        self.x = np.random.default_rng(0).normal(size=(12, 2))

    def test_kernel_is_a_valid_similarity_table(self):
        for entangle in (True, False):
            table = QuantumKernel(0.7, entangle)(self.x, self.x)
            np.testing.assert_allclose(np.diag(table), 1, atol=1e-10)
            np.testing.assert_allclose(table, table.T, atol=1e-10)
            self.assertGreater(np.linalg.eigvalsh(table).min(), -1e-10)

    def test_overlap_circuit_reads_the_same_value(self):
        for entangle in (True, False):
            table = QuantumKernel(1.0, entangle)(self.x, self.x)
            for i, j in [(0, 1), (2, 7), (5, 5)]:
                self.assertAlmostEqual(float(overlap_circuit(self.x[i], self.x[j], entangle)[0]), table[i, j])

    def test_without_entangling_the_kernel_is_a_product_of_one_qubit_kernels(self):
        zero = np.zeros(len(self.x))
        kernel = QuantumKernel(1.0, entangle=False)
        first, second = np.c_[self.x[:, 0], zero], np.c_[zero, self.x[:, 1]]
        np.testing.assert_allclose(kernel(self.x, self.x), kernel(first, first) * kernel(second, second), atol=1e-10)


class BenchmarkTests(unittest.TestCase):
    def setUp(self):
        self.config = {**load_config(), "datasets": ["moons"], "seeds": [0], "moons_rows": 120, "train_rows": 60,
                       "folds": 3, "C": [1], "gamma": [1], "scale": [0.4], "shots": [100]}

    def test_many_shots_approach_the_exact_kernel(self):
        split = load_split("moons", self.config, 0)
        search = tune(kernel_grids(self.config)["Quantum kernel SVM"], split[0], split[2], self.config, 0)
        noisy = finite_shot_accuracy(search, split, 10**8, self.config, np.random.default_rng(0))
        self.assertAlmostEqual(noisy, search.score(split[1], split[3]), delta=0.02)

    def test_small_benchmark_writes_its_files(self):
        with tempfile.TemporaryDirectory() as folder:
            summary = benchmark(self.config, Path(folder))
            self.assertIn("RBF SVM", summary)
            self.assertEqual({p.name for p in Path(folder).iterdir()}, {"results.csv", "summary.md"})

    def test_readme_shows_the_measured_table(self):
        summary = (PROJECT / "results" / "summary.md").read_text(encoding="utf-8")
        self.assertIn(summary.strip(), (PROJECT / "README.md").read_text(encoding="utf-8"))


if __name__ == "__main__":
    unittest.main()
