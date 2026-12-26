"""Data, circuits, classical twins and the shared training loop. Everything runs on the CPU."""

import copy
import csv
from itertools import product
from pathlib import Path

import numpy as np
import pennylane as qml
import torch
from sklearn.decomposition import TruncatedSVD
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

DATA = Path(__file__).resolve().parents[1] / "data" / "messages.csv"
CROSS_ENTROPY = torch.nn.functional.cross_entropy
_two = qml.device("default.qubit", wires=2)
_five = qml.device("default.qubit", wires=5)


# Data ----------------------------------------------------------------------------------------------------------------

def load_messages():
    """The messages, their labels as numbers, and the team names."""
    with open(DATA, newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    teams = sorted({row["team"] for row in rows})
    return [row["message"] for row in rows], np.array([teams.index(row["team"]) for row in rows]), teams


def grammar_sentences(config):
    """Every sentence 'someone verb someone' with one person from each side. Label 1: the customer side acts."""
    pairs = list(product(config["customer_side"], config["verbs"], config["our_side"]))
    sentences = [f"{a} {verb} {b}" for a, verb, b in pairs] + [f"{b} {verb} {a}" for a, verb, b in pairs]
    return sentences, np.array([1] * len(pairs) + [0] * len(pairs))


def split(texts, labels, train, valid, seed):
    """{"train", "valid", "test"}: (list of texts, labels) each."""
    rest, test, y, y_test = train_test_split(texts, labels, train_size=train + valid, stratify=labels, random_state=seed)
    fit, tune, y_fit, y_tune = train_test_split(rest, y, train_size=train, stratify=y, random_state=seed)
    return {"train": (fit, y_fit), "valid": (tune, y_tune), "test": (test, y_test)}


def as_tensors(rows, labels):
    return torch.tensor(np.asarray(rows)), torch.tensor(np.asarray(labels), dtype=torch.int64)


def reduce_text(parts, components, seed):
    """TF-IDF, then a few numbers per message. Fitted on the training messages only."""
    prepare = make_pipeline(TfidfVectorizer(), TruncatedSVD(components, random_state=seed), StandardScaler())
    prepare.fit(parts["train"][0])
    return {name: as_tensors(prepare.transform(x), y) for name, (x, y) in parts.items()}


def word_ids(parts, config):
    """Each sentence as three numbers: subject, verb, object. No parser is needed: the pattern is fixed."""
    people = config["customer_side"] + config["our_side"]

    def ids(sentence):
        subject, verb, thing = sentence.split()
        return [people.index(subject), config["verbs"].index(verb), people.index(thing)]

    return {name: as_tensors([ids(s) for s in x], y) for name, (x, y) in parts.items()}


def with_roles(parts):
    """The same sentences with the role written on each word, so that a classical model knows what the circuit knows."""
    roles = ("subject", "verb", "object")
    return {name: ([" ".join(f"{role}_{word}" for role, word in zip(roles, s.split())) for s in x], y)
            for name, (x, y) in parts.items()}


# Feature route -------------------------------------------------------------------------------------------------------

@qml.qnode(_two, interface="torch", diff_method="backprop")
def routing_circuit(weights, x, entangle):
    """Two qubits, four numbers per message: each layer loads all four and turns both qubits by trained angles."""
    for layer in weights:
        for wire in range(2):
            qml.RY(x[..., 2 * wire], wires=wire)
            qml.RZ(x[..., 2 * wire + 1], wires=wire)
            qml.Rot(*layer[wire], wires=wire)
        if entangle:
            qml.CNOT(wires=[0, 1])
    return [qml.expval(qml.PauliZ(0)), qml.expval(qml.PauliZ(1)), qml.expval(qml.PauliZ(0) @ qml.PauliZ(1))]


class RoutingCircuit(torch.nn.Module):
    """Three averages from the circuit, then a small linear layer that gives one score per team."""

    def __init__(self, layers, entangle=True, teams=4):
        super().__init__()
        self.entangle = entangle
        self.weights = torch.nn.Parameter(0.3 * torch.randn(layers, 2, 3, dtype=torch.float64))
        self.out = torch.nn.Linear(3, teams, dtype=torch.float64)

    def forward(self, x):
        return self.out(torch.stack(tuple(routing_circuit(self.weights, x, self.entangle)), dim=-1))


class RoutingNetwork(torch.nn.Sequential):
    """Classical network with one hidden layer, on the same four numbers."""

    def __init__(self, hidden, inputs=4, teams=4):
        super().__init__(torch.nn.Linear(inputs, hidden), torch.nn.Tanh(), torch.nn.Linear(hidden, teams))
        self.double()


# Grammar route -------------------------------------------------------------------------------------------------------

def _cup(a, b):
    """Joins two wires: a Bell measurement of which only the result 00 is kept."""
    qml.CNOT(wires=[a, b])
    qml.Hadamard(a)


@qml.qnode(_five, interface="torch", diff_method="backprop")
def sentence_circuit(subject, verb, thing):
    """A noun is one qubit, a verb is three (its subject, the sentence, its object). The grammar places the cups."""
    for wire, angles in ((0, subject), (4, thing)):
        qml.Rot(angles[..., 0], angles[..., 1], angles[..., 2], wires=wire)
    for layer in range(verb.shape[-3]):
        for i, wire in enumerate((1, 2, 3)):
            qml.RY(verb[..., layer, i, 0], wires=wire)
            qml.RZ(verb[..., layer, i, 1], wires=wire)
        qml.CNOT(wires=[1, 2])
        qml.CNOT(wires=[2, 3])
    _cup(0, 1)
    _cup(4, 3)
    return qml.probs(wires=[0, 1, 3, 4, 2])


class SentenceCircuit(torch.nn.Module):
    """One set of angles per word. The sentence qubit, read only when the other four give 0, is the label."""

    def __init__(self, layers, people=8, verbs=8):
        super().__init__()
        self.nouns = torch.nn.Parameter(torch.randn(people, 3, dtype=torch.float64))
        self.verbs = torch.nn.Parameter(torch.randn(verbs, layers, 3, 2, dtype=torch.float64))

    def kept(self, x):
        """Chance of (label 0, label 1) together with 0 on the four cup qubits."""
        return sentence_circuit(self.nouns[x[:, 0]], self.verbs[x[:, 1]], self.nouns[x[:, 2]])[..., :2]

    def forward(self, x):
        kept = self.kept(x) + 1e-9
        return torch.log(kept / kept.sum(-1, keepdim=True))


class SentenceTensors(torch.nn.Module):
    """Classical twin: the same wiring with ordinary numbers. A noun is a vector, a verb is a table."""

    def __init__(self, size, people=8, verbs=8):
        super().__init__()
        self.nouns = torch.nn.Parameter(torch.randn(people, size, dtype=torch.float64))
        self.verbs = torch.nn.Parameter(torch.randn(verbs, size, 2, size, dtype=torch.float64))

    def forward(self, x):
        return torch.einsum("bi,bisj,bj->bs", self.nouns[x[:, 0]], self.verbs[x[:, 1]], self.nouns[x[:, 2]])


# Training ------------------------------------------------------------------------------------------------------------

def count_weights(model):
    return sum(p.numel() for p in model.parameters())


def accuracy(model, part):
    with torch.no_grad():
        return float((model(part[0]).argmax(-1) == part[1]).double().mean())


def train(make, rate, part, steps, seed):
    """Full-batch Adam on the cross-entropy. Returns the model and its loss at every step."""
    torch.manual_seed(seed)
    model = make()
    optimiser = torch.optim.Adam(model.parameters(), lr=rate)
    losses = []
    for _ in range(steps):
        optimiser.zero_grad()
        loss = CROSS_ENTROPY(model(part[0]), part[1])
        loss.backward()
        optimiser.step()
        losses.append(float(loss.detach()))
    return model, losses


def tune(make, sizes, rates, data, steps, seed):
    """Best validation accuracy over sizes and learning rates; lower validation loss settles a tie."""
    best = None
    for size, rate in product(sizes, rates):
        model, _ = train(lambda: make(size), rate, data["train"], steps, seed)
        with torch.no_grad():
            loss = float(CROSS_ENTROPY(model(data["valid"][0]), data["valid"][1]))
        key = (accuracy(model, data["valid"]), -loss)
        if best is None or key > best[0]:
            best = (key, size, copy.deepcopy(model))
    return best[1:]
