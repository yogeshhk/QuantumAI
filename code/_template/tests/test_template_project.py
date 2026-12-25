"""Offline tests for the stub."""

import sys
import unittest
from pathlib import Path

PROJECT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT))

from template_project.core import load_config, majority_baseline_accuracy  # noqa: E402


class TemplateTests(unittest.TestCase):
    def test_config_has_every_default_key(self):
        config = load_config(PROJECT / "config.yaml")
        self.assertTrue({"seed", "qubits", "shots"} <= set(config))

    def test_majority_baseline(self):
        self.assertEqual(majority_baseline_accuracy([1, 1, 0], [1, 0, 1, 1]), 0.75)

    def test_empty_labels_are_rejected(self):
        with self.assertRaises(ValueError):
            majority_baseline_accuracy([], [1])


if __name__ == "__main__":
    unittest.main()
