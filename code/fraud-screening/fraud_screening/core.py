"""Made-up payments, the quantum kernel, the models to compare and the two scores. Everything runs on the CPU."""

from itertools import product

import numpy as np
import pennylane as qml
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

COLUMNS = ["log amount", "hours from the usual time", "log distance from home", "payments in the last hour", "shop risk"]
QUBITS = len(COLUMNS)
_device = qml.device("default.qubit", wires=QUBITS)


# Data ----------------------------------------------------------------------------------------------------------------

def normal_payments(n, rng):
    return np.c_[rng.normal(3.4, 1.0, n), np.abs(rng.normal(0, 3, n)), rng.normal(1.2, 1.0, n),
                 rng.poisson(0.4, n), rng.beta(2, 6, n)]


def fraud_payments(n, rng):
    """Two patterns, half each: one large, distant, oddly timed payment; or a burst of tiny ones that test a card."""
    rows = normal_payments(n, rng)
    big = rng.random(n) < 0.5
    rows[big, 0] += rng.normal(1.5, 0.6, big.sum())
    rows[big, 1] += np.abs(rng.normal(4, 2, big.sum()))
    rows[big, 2] += rng.normal(1.5, 0.8, big.sum())
    rows[~big, 0] -= rng.normal(1.5, 0.6, (~big).sum())
    rows[~big, 3] += rng.poisson(3, (~big).sum())
    rows[:, 4] = np.clip(rows[:, 4] + rng.normal(0.1, 0.1, n), 0, 1)
    return rows


def payments(fraud, normal, rng):
    """Shuffled rows and labels, 1 for fraud."""
    x = np.r_[fraud_payments(fraud, rng), normal_payments(normal, rng)].astype(float)
    y = np.r_[np.ones(fraud, int), np.zeros(normal, int)]
    order = rng.permutation(len(y))
    return x[order], y[order]


def load_split(config, seed):
    """{"train", "valid", "test"}: (rows, labels) each. The scaling is fitted on the training rows."""
    rng = np.random.default_rng(seed)
    parts = {"train": payments(config["train_fraud"], config["train_normal"], rng)}
    for name in ("valid", "test"):
        fraud = rng.binomial(config[f"{name}_rows"], config["fraud_share"])
        parts[name] = payments(fraud, config[f"{name}_rows"] - fraud, rng)
    scaler = StandardScaler().fit(parts["train"][0])
    return {name: (scaler.transform(x), y) for name, (x, y) in parts.items()}


# Kernels -------------------------------------------------------------------------------------------------------------

def feature_map(x, entangle=True):
    """Two rounds: Hadamard and a rotation by each column, then a rotation by the product of neighbouring columns."""
    for _ in range(2):
        for wire in range(QUBITS):
            qml.Hadamard(wire)
            qml.RZ(2 * x[..., wire], wires=wire)
        if entangle:
            for wire in range(QUBITS - 1):
                qml.IsingZZ(2 * x[..., wire] * x[..., wire + 1], wires=[wire, wire + 1])


@qml.qnode(_device)
def encoded(x, entangle):
    feature_map(x, entangle)
    return qml.state()


@qml.qnode(_device)
def overlap_circuit(a, b, entangle=True):
    """What a device would run for one kernel value: the chance of reading only zeros."""
    feature_map(a, entangle)
    qml.adjoint(feature_map)(b, entangle)
    return qml.probs(wires=range(QUBITS))


def quantum_kernel(entangle):
    """Squared overlap of the encoded states of every row of a with every row of b."""
    return lambda a, b, scale: np.abs(encoded(scale * a, entangle).conj() @ encoded(scale * b, entangle).T) ** 2


def rbf_kernel(a, b, gamma):
    return np.exp(-gamma * ((a[:, None] - b[None]) ** 2).sum(-1))


# Scores --------------------------------------------------------------------------------------------------------------

def caught(y, score, share):
    """Share of all fraud found when only the top `share` of the payments is checked (ties keep the given order)."""
    top = np.argsort(-score, kind="stable")[:round(share * len(y))]
    return y[top].sum() / y.sum()


# Models: each returns (test scores, setting, support vectors or None) ------------------------------------------------

def _keep_better(best, score, *rest):
    return (score, *rest) if best is None or score > best[0] else best


def kernel_svm(kernel, settings, data, config):
    """Support vector machine on a table of kernel values; the validation rows choose the setting and C."""
    (x, y), (x_valid, y_valid), (x_test, _) = data["train"], data["valid"], data["test"]
    best = None
    for value in settings:
        table, valid = kernel(x, x, value), kernel(x_valid, x, value)
        for c in config["C"]:
            svm = SVC(C=c, kernel="precomputed", class_weight="balanced").fit(table, y)
            best = _keep_better(best, average_precision_score(y_valid, svm.decision_function(valid)), value, c, svm)
    _, value, c, svm = best
    return svm.decision_function(kernel(x_test, x, value)), f"{value}; C={c}", int(svm.n_support_.sum())


def finite_shots(kernel, setting, data, config, rng):
    """The same kernel when each value is an estimate from `shots` runs. The setting and C stay as chosen."""
    value, c = float(setting.split(";")[0]), float(setting.split("C=")[1])
    (x, y), (x_test, _) = data["train"], data["test"]

    def estimate(table):
        return rng.binomial(config["shots"], np.clip(table, 0, 1)) / config["shots"]

    upper = np.triu(estimate(kernel(x, x, value)), 1)
    svm = SVC(C=c, kernel="precomputed", class_weight="balanced").fit(upper + upper.T + np.eye(len(x)), y)
    return svm.decision_function(estimate(kernel(x_test, x, value)))


def classical_model(name, data, config, seed):
    """Logistic regression or random forest, 20 settings each."""
    if name == "Logistic regression":
        grid = [{"C": c} for c in config["logistic_C"]]
        make = lambda s: LogisticRegression(class_weight="balanced", max_iter=5000, **s)        # noqa: E731
    else:
        grid = [{"min_samples_leaf": leaf, "max_features": columns}
                for leaf, columns in product(config["forest_leaf"], config["forest_columns"])]
        make = lambda s: RandomForestClassifier(300, class_weight="balanced", random_state=seed, **s)   # noqa: E731
    best = None
    for setting in grid:
        model = make(setting).fit(*data["train"])
        best = _keep_better(best, average_precision_score(data["valid"][1], model.predict_proba(data["valid"][0])[:, 1]),
                            setting, model)
    return best[2].predict_proba(data["test"][0])[:, 1], "; ".join(f"{k}={v}" for k, v in best[1].items()), None
