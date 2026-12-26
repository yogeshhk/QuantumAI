"""Pilot template: a mini proof of concept. Compare a hybrid model with classical ones and print a verdict form.

Run it:            python pilot_template.py digits
Other data sets:   cancer, wine (all three ship with scikit-learn, no download)
Your work:         change load_data() or hybrid_kernel(), then run it again. Keep the rules of the test fixed.
"""
import sys
import time

import numpy as np
import pennylane as qml
from sklearn.datasets import load_breast_cancer, load_digits, load_wine
from sklearn.decomposition import PCA
from sklearn.metrics.pairwise import linear_kernel, rbf_kernel
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

QUBITS = 4
SPLITS = 10
GRID_C = (0.1, 1, 10, 100)
SCALES = (0.05, 0.1, 0.2, 0.4, 0.8)


def load_data(name):
    """Return the columns X and the labels y (0 or 1)."""
    if name == "cancer":
        return load_breast_cancer(return_X_y=True)
    if name == "wine":
        X, y = load_wine(return_X_y=True)
        return X, (y == 1).astype(int)              # the second kind of wine against the rest
    X, y = load_digits(return_X_y=True)
    keep = (y == 3) | (y == 8)                      # the digit 3 against the digit 8
    return X[keep], (y[keep] == 8).astype(int)


@qml.qnode(qml.device("default.qubit", wires=QUBITS))
def encoded(x, entangle):
    for _ in range(2):
        for q in range(QUBITS):
            qml.Hadamard(q)
            qml.RZ(2 * x[:, q], wires=q)
        if entangle:
            for q in range(QUBITS - 1):
                qml.IsingZZ(2 * x[:, q] * x[:, q + 1], wires=[q, q + 1])
    return qml.state()


def hybrid_kernel(entangle):
    """The quantum part. Replace this circuit with your own idea."""
    return lambda A, B, s: np.abs(encoded(s * A, entangle).conj() @ encoded(s * B, entangle).T) ** 2


def rbf(A, B, s):
    return rbf_kernel(A, B, gamma=s)


def linear(A, B, s):
    return linear_kernel(A, B) * s


# name: (kernel, does it see all columns?)
MODELS = {"hybrid, entangled": (hybrid_kernel(True), False),
          "hybrid, no entanglement": (hybrid_kernel(False), False),
          "RBF, same few columns": (rbf, False),
          "RBF, all columns": (rbf, True),
          "linear, all columns": (linear, True)}


def one_split(X, y, seed):
    """Half of the rows train and tune (two equal parts), the other half is the test. 20 settings per model."""
    Xa, Xt, ya, yt = train_test_split(X, y, test_size=0.5, stratify=y, random_state=seed)
    Xa, Xv, ya, yv = train_test_split(Xa, ya, test_size=0.5, stratify=ya, random_state=seed)
    few = make_pipeline(StandardScaler(), PCA(QUBITS, whiten=True)).fit(Xa)
    every = StandardScaler().fit(Xa)
    out = {}
    for name, (kernel, all_columns) in MODELS.items():
        view = every if all_columns else few
        A, V, T = (view.transform(Z) for Z in (Xa, Xv, Xt))
        shrink = X.shape[1] if all_columns else 1               # a fair range of RBF widths for many columns
        best, start = (-1,), time.time()
        for s in SCALES:
            s = s / shrink
            K, Kv = kernel(A, A, s), kernel(V, A, s)
            for C in GRID_C:
                svm = SVC(C=C, kernel="precomputed").fit(K, ya)
                score = svm.score(Kv, yv)
                if score > best[0]:
                    best = (score, s, svm)
        out[name] = (best[2].score(kernel(T, A, best[1]), yt), time.time() - start)
    return out, len(ya), len(yt)


if __name__ == "__main__":
    name = sys.argv[1] if len(sys.argv) > 1 else "digits"
    X, y = load_data(name)
    results = [one_split(X, y, seed) for seed in range(SPLITS)]
    train_rows, test_rows = results[0][1:]
    print(f"DATA      {name}: {X.shape[1]} columns, {train_rows} training and {test_rows} test rows, {SPLITS} splits")
    print("RESULT    mean test accuracy (spread), seconds per split on this computer")
    acc = {m: np.array([r[0][m][0] for r in results]) for m in MODELS}
    for m, a in acc.items():
        print(f"          {m:26s}{a.mean():.3f} ({a.std():.3f})   {np.mean([r[0][m][1] for r in results]):.2f}")
    hybrid = acc["hybrid, entangled"]
    for rival, label in (("RBF, same few columns", "AGAINST   same columns:"), ("RBF, all columns", "AGAINST   all columns: "),
                         ("hybrid, no entanglement", "ABLATION  no entanglement:")):
        gap = hybrid - acc[rival]
        print(f"{label} {gap.mean():+.3f}, hybrid better in {np.sum(gap > 0)}, equal in {np.sum(gap == 0)} of {SPLITS} splits")
    pairs = train_rows * (train_rows - 1) // 2
    print(f"COST      one training kernel on hardware: {pairs:,} circuits, {pairs * 1000:,} shots at 1000 each")
    print("VERDICT   write one honest sentence here")
