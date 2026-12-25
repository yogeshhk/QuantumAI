"""Data, distances (classical and quantum) and the nearest-neighbour vote."""

import numpy as np
from qiskit import QuantumCircuit
from qiskit.circuit.library import StatePreparation
from sklearn.datasets import load_iris, load_wine
from sklearn.decomposition import PCA
from sklearn.model_selection import StratifiedKFold, train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import MinMaxScaler, StandardScaler

FEATURES = 4        # four numbers fit in the amplitudes of two qubits


def load_split(name, config, seed):
    """Return train rows, test rows, train labels, test labels."""
    loaders = {"iris": load_iris, "wine": load_wine}
    if name not in loaders:
        raise ValueError(f"unknown dataset: {name}")
    x, y = loaders[name](return_X_y=True)
    return train_test_split(x, y, train_size=config["train_rows"], stratify=y, random_state=seed)


def prepare(train, other, rescale=True):
    """Bring both to four features between 0.1 and 1, fitted on `train` only, or leave four-feature data as measured.

    Amplitudes ignore the sign and length of a row, so the features are kept positive and never all zero.
    """
    if not rescale:
        if train.shape[1] != FEATURES or min(train.min(), other.min()) <= 0:
            raise ValueError("only data with four positive features can be used as measured")
        return train, other
    steps = [MinMaxScaler((0.1, 1), clip=True)]
    if train.shape[1] > FEATURES:
        steps = [StandardScaler(), PCA(FEATURES)] + steps
    model = make_pipeline(*steps).fit(train)
    return model.transform(train), model.transform(other)


def unit(rows):
    return rows / np.linalg.norm(rows, axis=1, keepdims=True)


def euclidean(a, b):
    return np.sqrt(((a[:, None] - b[None]) ** 2).sum(-1))


def cosine(a, b):
    return 1 - unit(a) @ unit(b).T


def fidelity(a, b):
    """Squared overlap of the two-qubit states whose amplitudes are the rows."""
    return (unit(a) @ unit(b).T) ** 2


def quantum(a, b):
    """Infidelity: what the circuits below give with unlimited measurements."""
    return 1 - fidelity(a, b)


DISTANCES = {"Euclidean": euclidean, "Cosine": cosine, "Quantum, exact": quantum}


def overlap_circuit(a, b):
    """Two qubits: prepare one row, undo the other. The chance of reading 00 is the fidelity."""
    circuit = QuantumCircuit(2)
    circuit.append(StatePreparation(unit(a[None])[0]), [0, 1])
    circuit.append(StatePreparation(unit(b[None])[0]).inverse(), [0, 1])
    return circuit


def swap_test_circuit(a, b):
    """Five qubits: the chance of reading 0 on qubit 0 is (1 + fidelity) / 2."""
    circuit = QuantumCircuit(5)
    circuit.append(StatePreparation(unit(a[None])[0]), [1, 2])
    circuit.append(StatePreparation(unit(b[None])[0]), [3, 4])
    circuit.h(0)
    circuit.cswap(0, 1, 3)
    circuit.cswap(0, 2, 4)
    circuit.h(0)
    return circuit


def measured_distance(exact_fidelity, shots, circuit, rng):
    """Infidelity estimated from `shots` runs per pair, drawn from the circuit's exact outcome probability."""
    value = np.clip(exact_fidelity, 0, 1)
    if circuit == "overlap":
        return 1 - rng.binomial(shots, value) / shots
    if circuit == "swap test":
        return 1 - (2 * rng.binomial(shots, (1 + value) / 2) / shots - 1)
    raise ValueError(f"unknown circuit: {circuit}")


def vote(distances, train_labels, k):
    """Majority label of the k nearest training rows. A tied vote goes to the tied label whose row is nearest."""
    order = np.argsort(distances, axis=1, kind="stable")[:, :k]
    result = []
    for labels in train_labels[order]:
        counts = np.bincount(labels)
        result.append(next(label for label in labels if counts[label] == counts.max()))
    return np.array(result)


def tune(distance, x, y, config, seed):
    """Best (rescale, k) by cross-validation on the training rows; rescaling, then the smallest k, wins a tie."""
    folds = StratifiedKFold(config["folds"], shuffle=True, random_state=seed)
    choices = [True, False] if x.shape[1] == FEATURES else [True]
    correct = {(rescale, k): 0 for rescale in choices for k in config["neighbours"]}
    for fit, check in folds.split(x, y):
        for rescale in choices:
            train, held_out = prepare(x[fit], x[check], rescale)
            table = distance(held_out, train)
            for k in config["neighbours"]:
                correct[rescale, k] += int((vote(table, y[fit], k) == y[check]).sum())
    return max(correct, key=correct.get)
