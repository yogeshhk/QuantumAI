"""Offline tests: the data, both circuits, the training loop and the benchmark."""

import sys
import tempfile
import unittest
from collections import Counter
from pathlib import Path

import numpy as np
import torch
from qiskit import QuantumCircuit
from qiskit.quantum_info import Statevector

PROJECT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT))

from text_routing.__main__ import benchmark, load_config  # noqa: E402
from text_routing.core import (RoutingCircuit, RoutingNetwork, SentenceCircuit, SentenceTensors,  # noqa: E402
                               grammar_sentences, load_messages, reduce_text, routing_circuit, split, train, word_ids)


class DataTests(unittest.TestCase):
    def test_messages_are_balanced_and_unique(self):
        texts, labels, teams = load_messages()
        self.assertEqual(teams, ["account", "billing", "delivery", "technical"])
        self.assertEqual(set(Counter(labels.tolist()).values()), {30})
        self.assertEqual(len(set(texts)), len(texts))

    def test_every_grammar_sentence_has_its_mirror_with_the_other_label(self):
        texts, labels = grammar_sentences(load_config())
        label = dict(zip(texts, labels))
        for sentence, value in label.items():
            subject, verb, thing = sentence.split()
            self.assertEqual(label[f"{thing} {verb} {subject}"], 1 - value)

    def test_split_parts_do_not_overlap(self):
        texts, labels, _ = load_messages()
        parts = split(texts, labels, 60, 20, 3)
        self.assertEqual([len(parts[p][0]) for p in ("train", "valid", "test")], [60, 20, 40])
        self.assertEqual(len({t for x, _ in parts.values() for t in x}), 120)


class CircuitTests(unittest.TestCase):
    def test_sentence_circuit_agrees_with_qiskit(self):
        torch.manual_seed(1)
        model = SentenceCircuit(2)
        x = torch.tensor([[0, 3, 5], [6, 1, 2]])
        for (a, v, b), wanted in zip(x.tolist(), model.kept(x).detach().numpy()):
            circuit = QuantumCircuit(5)
            for wire, word in ((0, a), (4, b)):
                phi, theta, omega = model.nouns[word].tolist()
                circuit.rz(phi, wire)
                circuit.ry(theta, wire)
                circuit.rz(omega, wire)
            for layer in model.verbs[v].tolist():
                for wire, (ry, rz) in zip((1, 2, 3), layer):
                    circuit.ry(ry, wire)
                    circuit.rz(rz, wire)
                circuit.cx(1, 2)
                circuit.cx(2, 3)
            circuit.cx(0, 1)
            circuit.h(0)
            circuit.cx(4, 3)
            circuit.h(4)
            chances = Statevector(circuit).probabilities_dict()
            for label in (0, 1):                        # Qiskit writes qubit 0 on the right
                self.assertAlmostEqual(chances.get(f"00{label}00", 0.0), wanted[label])

    def test_scores_of_a_sentence_are_log_probabilities(self):
        torch.manual_seed(0)
        scores = SentenceCircuit(1)(torch.tensor([[0, 0, 4]]))
        self.assertAlmostEqual(float(scores.detach().exp().sum()), 1.0)

    def test_without_the_entangling_gate_the_two_qubits_are_independent(self):
        torch.manual_seed(0)
        weights, x = torch.randn(2, 2, 3, dtype=torch.float64), torch.randn(5, 4, dtype=torch.float64)
        first, second, both = routing_circuit(weights, x, False)
        np.testing.assert_allclose(both, first * second, atol=1e-10)


class TrainingTests(unittest.TestCase):
    def test_every_model_lowers_its_loss(self):
        config = load_config()
        texts, labels, _ = load_messages()
        numbers = reduce_text(split(texts, labels, 60, 20, 0), 4, 0)["train"]
        grammar = word_ids(split(*grammar_sentences(config), 80, 40, 0), config)["train"]
        for make, data in [(lambda: RoutingCircuit(1), numbers), (lambda: RoutingNetwork(2), numbers),
                           (lambda: SentenceCircuit(1), grammar), (lambda: SentenceTensors(2), grammar)]:
            _, losses = train(make, 0.05, data, 15, 0)
            self.assertLess(losses[-1], losses[0])


class BenchmarkTests(unittest.TestCase):
    def test_small_benchmark_writes_its_files(self):
        config = {**load_config(), "seeds": [0], "layers": [1], "hidden": [2], "tensor_sizes": [2],
                  "learning_rates": [0.1], "steps": 2, "grammar_steps": 2, "C": [1]}
        with tempfile.TemporaryDirectory() as folder:
            self.assertIn("Word pairs", benchmark(config, Path(folder)))
            self.assertEqual({p.name for p in Path(folder).iterdir()}, {"results.csv", "summary.md"})

    @unittest.skipUnless((PROJECT / "results" / "summary.md").exists(), "the benchmark has not been run yet")
    def test_readme_shows_the_measured_table(self):
        summary = (PROJECT / "results" / "summary.md").read_text(encoding="utf-8")
        self.assertIn(summary.strip(), (PROJECT / "README.md").read_text(encoding="utf-8"))


if __name__ == "__main__":
    unittest.main()
