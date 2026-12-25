"""Data, the quantum kernel, and one tuned support vector machine per kernel."""

import numpy as np
import pennylane as qml
from sklearn.datasets import load_breast_cancer, make_moons
from sklearn.decomposition import PCA
from sklearn.model_selection import GridSearchCV, StratifiedKFold, train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

QUBITS = 2
_device = qml.device("default.qubit", wires=QUBITS)


def load_split(name, config, seed):
    """Return train rows, test rows, train labels, test labels."""
    if name == "moons":
        x, y = make_moons(config["moons_rows"], noise=config["moons_noise"], random_state=seed)
    elif name == "breast_cancer":
        x, y = load_breast_cancer(return_X_y=True)
    else:
        raise ValueError(f"unknown dataset: {name}")
    return train_test_split(x, y, train_size=config["train_rows"], stratify=y, random_state=seed)


def feature_map(x, entangle=True):
    """Two rounds of Hadamard, rotation by each feature and, if asked, a rotation by their product."""
    for _ in range(2):
        for wire in range(QUBITS):
            qml.Hadamard(wire)
            qml.RZ(2 * x[..., wire], wires=wire)
        if entangle:
            qml.IsingZZ(2 * x[..., 0] * x[..., 1], wires=[0, 1])


@qml.qnode(_device)
def _state(x, entangle):
    feature_map(x, entangle)
    return qml.state()


@qml.qnode(_device)
def overlap_circuit(a, b, entangle=True):
    """What a device would run for one entry: the chance of reading 00 is the kernel value."""
    feature_map(a, entangle)
    qml.adjoint(feature_map)(b, entangle)
    return qml.probs(wires=range(QUBITS))


class QuantumKernel:
    """Squared overlap of the two encoded states. Callable, so scikit-learn's SVC accepts it."""

    def __init__(self, scale, entangle=True):
        self.scale, self.entangle = scale, entangle

    def __call__(self, a, b):
        left, right = (_state(self.scale * np.asarray(rows), self.entangle) for rows in (a, b))
        return np.abs(left.conj() @ right.T) ** 2

    def __repr__(self):
        return f"scale={self.scale}"


def kernel_grids(config):
    """Settings to try for each kernel."""
    return {
        "Linear SVM": {"svc__kernel": ["linear"]},
        "RBF SVM": {"svc__kernel": ["rbf"], "svc__gamma": config["gamma"]},
        "Quantum kernel SVM": {"svc__kernel": [QuantumKernel(s) for s in config["scale"]]},
        "Quantum kernel SVM, no entangling gate": {
            "svc__kernel": [QuantumKernel(s, entangle=False) for s in config["scale"]]},
    }


def tune(grid, x, y, config, seed):
    """Cross-validate on the training rows only. Scaling and PCA are fitted again inside every fold."""
    model = make_pipeline(StandardScaler(), PCA(QUBITS, whiten=True), SVC())
    folds = StratifiedKFold(config["folds"], shuffle=True, random_state=seed)
    return GridSearchCV(model, {**grid, "svc__C": config["C"]}, cv=folds).fit(x, y)


def finite_shot_accuracy(search, split, shots, config, rng):
    """Score the quantum model when every kernel entry is estimated from `shots` measurements.

    The data scale stays as tuned without noise; C is tuned again on the noisy training table, because the best C
    changes when the table is noisy.
    """
    x, x_test, y, y_test = split
    kernel = search.best_params_["svc__kernel"]
    prepare = search.best_estimator_[:-1]
    x, x_test = prepare.transform(x), prepare.transform(x_test)

    def estimate(table):
        return rng.binomial(shots, np.clip(table, 0, 1)) / shots

    upper = np.triu(estimate(kernel(x, x)), 1)
    train_table = upper + upper.T + np.eye(len(x))      # the diagonal is 1 by definition
    model = GridSearchCV(SVC(kernel="precomputed"), {"C": config["C"]}, cv=search.cv).fit(train_table, y)
    return model.score(estimate(kernel(x_test, x)), y_test)


def circuits_needed(search, train_rows, test_rows):
    """Kernel entries to estimate: every training pair once, then each test row with each support vector."""
    support = int(search.best_estimator_[-1].n_support_.sum())
    return train_rows * (train_rows - 1) // 2, test_rows * support
