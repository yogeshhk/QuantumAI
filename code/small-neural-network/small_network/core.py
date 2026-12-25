"""Data, the two networks and their shared training loop. Everything runs on the CPU."""

import copy

import numpy as np
import pennylane as qml
import torch
from sklearn.datasets import load_breast_cancer, make_moons
from sklearn.decomposition import PCA
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

QUBITS = 2
_device = qml.device("default.qubit", wires=QUBITS)


def load_split(name, config, seed):
    """Return {"train", "valid", "test"}: (rows, labels) each. Scaling and PCA are fitted on the training rows."""
    if name == "moons":
        x, y = make_moons(config["moons_rows"], noise=config["moons_noise"], random_state=seed)
    elif name == "breast_cancer":
        x, y = load_breast_cancer(return_X_y=True)
    else:
        raise ValueError(f"unknown dataset: {name}")
    x, x_test, y, y_test = train_test_split(
        x, y, train_size=config["train_rows"] + config["valid_rows"], stratify=y, random_state=seed)
    x, x_valid, y, y_valid = train_test_split(x, y, train_size=config["train_rows"], stratify=y, random_state=seed)
    prepare = make_pipeline(StandardScaler(), PCA(QUBITS, whiten=True)).fit(x)
    return {part: (torch.tensor(prepare.transform(rows)), torch.tensor(labels, dtype=torch.float64))
            for part, rows, labels in [("train", x, y), ("valid", x_valid, y_valid), ("test", x_test, y_test)]}


@qml.qnode(_device, interface="torch", diff_method="backprop")
def circuit(weights, x):
    """Each layer loads the two features again, turns each qubit by three trained angles, then entangles."""
    for layer in weights:
        for wire in range(QUBITS):
            qml.RY(x[..., wire], wires=wire)
            qml.Rot(*layer[wire], wires=wire)
        qml.CNOT(wires=[0, 1])
    return qml.expval(qml.PauliZ(0))


class QuantumNetwork(torch.nn.Module):
    def __init__(self, layers):
        super().__init__()
        self.weights = torch.nn.Parameter(0.3 * torch.randn(layers, QUBITS, 3, dtype=torch.float64))
        self.scale = torch.nn.Parameter(torch.tensor(2.0, dtype=torch.float64))
        self.bias = torch.nn.Parameter(torch.tensor(0.0, dtype=torch.float64))

    def forward(self, x):
        return self.scale * circuit(self.weights, x) + self.bias


class ClassicalNetwork(torch.nn.Module):
    """One hidden layer with tanh."""

    def __init__(self, hidden):
        super().__init__()
        self.net = torch.nn.Sequential(torch.nn.Linear(2, hidden), torch.nn.Tanh(), torch.nn.Linear(hidden, 1)).double()

    def forward(self, x):
        return self.net(x)[:, 0]


NETWORKS = {"Quantum circuit": (QuantumNetwork, "layers"), "Classical network": (ClassicalNetwork, "hidden")}


def count_weights(model):
    return sum(p.numel() for p in model.parameters())


def accuracy(model, part):
    x, y = part
    with torch.no_grad():
        return float(((model(x) > 0) == (y > 0.5)).double().mean())


def train(kind, size, rate, part, steps, seed):
    """Full-batch Adam on the logistic loss. Returns the model and its loss at every step."""
    torch.manual_seed(seed)
    model = kind(size)
    optimiser = torch.optim.Adam(model.parameters(), lr=rate)
    losses = []
    for _ in range(steps):
        optimiser.zero_grad()
        loss = torch.nn.functional.binary_cross_entropy_with_logits(model(part[0]), part[1])
        loss.backward()
        optimiser.step()
        losses.append(float(loss.detach()))
    return model, losses


def tune(kind, sizes, data, config, seed):
    """Best validation accuracy over sizes and learning rates; lower validation loss settles a tie."""
    best = None
    for size in sizes:
        for rate in config["learning_rates"]:
            model, _ = train(kind, size, rate, data["train"], config["steps"], seed)
            with torch.no_grad():
                loss = float(torch.nn.functional.binary_cross_entropy_with_logits(model(data["valid"][0]), data["valid"][1]))
            key = (accuracy(model, data["valid"]), -loss)
            if best is None or key > best[0]:
                best = (key, size, rate, copy.deepcopy(model))
    return best[1:]


def device_circuits(layers, rows, steps):
    """Circuits to train this once on a device with the parameter-shift rule: two per angle and one forward run."""
    return steps * rows * (2 * layers * QUBITS * 3 + 1)


def numpy_labels(part):
    return part[0].numpy(), part[1].numpy().astype(np.int64)
