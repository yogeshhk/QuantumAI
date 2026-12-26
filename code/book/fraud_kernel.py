"""Fraud Detection. A quantum support vector machine against RBF and simpler baselines, with kernel alignment.

THE DATA IS MADE UP. The function below invents card payments. It is not real, and it copies no real customer data.
"""
import numpy as np
import pennylane as qml
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

QUBITS = 5
SPLITS = 10
FRAUD_SHARE = 0.10
GRID_C = (0.1, 1, 10, 100)


def made_up_payments(n, rng):
    """Columns: log amount, hour of day, log distance from home, payments in the last hour, shop risk score."""
    y = (rng.random(n) < FRAUD_SHARE).astype(int)
    kind = rng.integers(0, 2, n)                               # two kinds of fraud
    amount = rng.normal(3.5, 1.0, n)
    hour = np.clip(rng.normal(14, 4, n), 0, 24)
    distance = rng.normal(1.5, 1.0, n)
    count = rng.poisson(1.0, n).astype(float)
    risk = rng.beta(2, 5, n)
    big, test = (y == 1) & (kind == 0), (y == 1) & (kind == 1)
    amount[big] += rng.normal(1.2, 0.6, big.sum())             # one large payment, late, far away
    hour[big] = np.clip(rng.normal(21, 3, big.sum()), 0, 24)
    distance[big] += rng.normal(1.0, 0.8, big.sum())
    amount[test] -= rng.normal(1.2, 0.6, test.sum())           # many small payments that test a stolen card
    count[test] += rng.poisson(2.0, test.sum())
    risk[y == 1] = np.clip(risk[y == 1] + rng.normal(0.1, 0.1, y.sum()), 0, 1)
    return np.c_[amount, hour, distance, count, risk], y


def encoded(X, entangle):
    dev = qml.device("default.qubit", wires=QUBITS)

    @qml.qnode(dev)
    def circuit(x):
        for _ in range(2):
            for q in range(QUBITS):
                qml.Hadamard(q)
                qml.RZ(2 * x[:, q], wires=q)
            if entangle:
                for q in range(QUBITS - 1):
                    qml.IsingZZ(2 * x[:, q] * x[:, q + 1], wires=[q, q + 1])
        return qml.state()

    return circuit(X)


def quantum(entangle):
    return lambda A, B, s: np.abs(encoded(s * A, entangle).conj() @ encoded(s * B, entangle).T) ** 2


def rbf(A, B, gamma):
    return np.exp(-gamma * ((A[:, None] - B[None]) ** 2).sum(-1))


KERNELS = {"linear": (lambda A, B, s: s * A @ B.T, (1,)),
           "RBF": (rbf, (0.01, 0.03, 0.1, 0.3, 1)),
           "quantum, entangled": (quantum(True), (0.05, 0.1, 0.2, 0.4, 0.8)),
           "quantum, no entanglement": (quantum(False), (0.05, 0.1, 0.2, 0.4, 0.8))}


def alignment(K, y):
    """Centred kernel alignment: 1 means that the kernel groups the classes perfectly, 0 means no relation."""
    centre = np.eye(len(y)) - 1 / len(y)
    Kc, t = centre @ K @ centre, y - y.mean()
    return t @ Kc @ t / (np.linalg.norm(Kc) * (t @ t))


if __name__ == "__main__":
    scores = {k: [] for k in KERNELS} | {"logistic regression": [], "random ranking": []}
    table = {(k, p): [] for k, (_, params) in KERNELS.items() for p in params}
    for seed in range(SPLITS):
        rng = np.random.default_rng(seed)
        (X, y), (Xv, yv), (Xt, yt) = (made_up_payments(n, rng) for n in (300, 300, 2000))
        scale = StandardScaler().fit(X)
        X, Xv, Xt = (scale.transform(Z) for Z in (X, Xv, Xt))
        for name, (kernel, params) in KERNELS.items():
            best = (-1,)
            for p in params:
                K, Kv, Kt = kernel(X, X, p), kernel(Xv, X, p), kernel(Xt, X, p)
                local = (-1,)
                for C in GRID_C:
                    svm = SVC(C=C, kernel="precomputed", class_weight="balanced").fit(K, y)
                    valid = average_precision_score(yv, svm.decision_function(Kv))
                    if valid > local[0]:
                        local = (valid, average_precision_score(yt, svm.decision_function(Kt)))
                table[name, p].append((alignment(K, y), local[1]))
                best = max(best, local, key=lambda pair: pair[0])      # only the validation score decides
            scores[name].append(best[1])
        best = (-1,)
        for C in GRID_C:
            clf = LogisticRegression(C=C, class_weight="balanced", max_iter=2000).fit(X, y)
            best = max(best, (average_precision_score(yv, clf.decision_function(Xv)),
                              average_precision_score(yt, clf.decision_function(Xt))), key=lambda pair: pair[0])
        scores["logistic regression"].append(best[1])
        scores["random ranking"].append(average_precision_score(yt, rng.random(len(yt))))
        print("split", seed, "done", flush=True)

    print("\nmade-up payments: 300 training, 300 validation, 2000 test rows, 10 percent fraud")
    print("average precision on the test rows, mean over", SPLITS, "splits (spread)")
    for name, s in scores.items():
        print(f"  {name:26s}{np.mean(s):.3f} ({np.std(s):.3f})")
    gap = np.array(scores["quantum, entangled"]) - np.array(scores["RBF"])
    print(f"  entangled minus RBF: {gap.mean():+.3f}, better in {np.sum(gap > 0)} of {SPLITS} splits")
    print("\nkernel, setting, alignment on training rows, test average precision")
    for (name, p), rows in table.items():
        a, t = np.mean(rows, axis=0)
        print(f"  {name:26s}{p:<6} {a:.3f}   {t:.3f}")
    print("circuits for one training kernel on hardware:", 300 * 299 // 2, "pairs, each with many shots")
