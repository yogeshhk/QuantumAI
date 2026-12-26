"""Encode a Medical Table. Reduce a real table to a few columns, turn a row into angles, and count the gates.

Data: the breast cancer table that ships with scikit-learn (569 rows, 30 columns). No download.
"""
import numpy as np
import pennylane as qml
from qiskit import QuantumCircuit, transpile
from sklearn.datasets import load_breast_cancer
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import MinMaxScaler, StandardScaler

QUBITS = 4
SPLITS = 20
X, y = load_breast_cancer(return_X_y=True)


def reducer(k):
    """Standardize, keep k principal components, map each to an angle from 0 to pi. Fit on training rows only."""
    return make_pipeline(StandardScaler(), PCA(k), MinMaxScaler((0, np.pi), clip=True))


dev = qml.device("default.qubit", wires=QUBITS)


@qml.qnode(dev)
def encoded_row(angles, weights):
    qml.AngleEmbedding(angles, wires=range(QUBITS), rotation="Y")     # the data
    qml.BasicEntanglerLayers(weights, wires=range(QUBITS))            # a trainable part
    return [qml.expval(qml.PauliZ(q)) for q in range(QUBITS)]


def amplitude_gates(n, seed=0):
    """Gates that load 2^n numbers into n qubits, after translation to CNOT and one-qubit rotations."""
    v = np.random.default_rng(seed).normal(size=2 ** n)
    qc = QuantumCircuit(n)
    qc.prepare_state(v / np.linalg.norm(v))
    ops = transpile(qc, basis_gates=["cx", "u"], optimization_level=1, seed_transpiler=0).count_ops()
    return ops.get("cx", 0), ops.get("u", 0)


if __name__ == "__main__":
    print("rows, columns:", X.shape)
    print("\nkept columns   variance kept   logistic regression test accuracy (mean over", SPLITS, "splits)")
    for k in (2, 4, 8, 30):
        kept, acc = [], []
        for seed in range(SPLITS):
            Xa, Xb, ya, yb = train_test_split(X, y, test_size=0.3, stratify=y, random_state=seed)
            pipe = make_pipeline(StandardScaler(), PCA(k)).fit(Xa)
            kept.append(pipe[-1].explained_variance_ratio_.sum())
            clf = LogisticRegression(max_iter=5000).fit(pipe.transform(Xa), ya)
            acc.append(clf.score(pipe.transform(Xb), yb))
        print(f"{k:8d}        {np.mean(kept):.3f}           {np.mean(acc):.3f} ({np.std(acc):.3f})")

    Xa, Xb, ya, yb = train_test_split(X, y, test_size=0.3, stratify=y, random_state=0)
    pipe = reducer(QUBITS).fit(Xa)
    first = [np.flatnonzero(yb == 0)[0], np.flatnonzero(yb == 1)[0]]    # one row of each kind
    angles = pipe.transform(Xb[first])
    weights = np.full((1, QUBITS), 0.3)                                 # not trained yet: any start values
    for row, label in zip(angles, yb[first]):
        print("\nangles:", np.round(row, 2), " label:", "benign" if label else "malignant")
        print("circuit output:", np.round(np.array(encoded_row(row, weights)), 3))

    print("\nqubits  numbers loaded  CNOT gates  rotations   (amplitude encoding)")
    for n in (2, 4, 5, 6, 8, 10):
        cx, rot = amplitude_gates(n)
        print(f"{n:4d}      {2 ** n:6d}         {cx:5d}       {rot:5d}")
    print("angle encoding of 4 columns: 4 rotations, 0 CNOT gates")
