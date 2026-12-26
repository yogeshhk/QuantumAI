"""Claim Checker. Three data sets, five models, the same tuning budget, twenty splits.

The last data set is labelled by a quantum model, on purpose: it shows how the choice of data decides the winner.
"""
import numpy as np
import pennylane as qml
from scipy.optimize import minimize
from sklearn.svm import SVC

N_FEATURES = 4
SPLITS = 20
GRID_C = (0.1, 1, 10, 100)


# ---------- kernels ----------
def encoded(X, entangle):
    dev = qml.device("default.qubit", wires=N_FEATURES)

    @qml.qnode(dev)
    def circuit(x):
        for _ in range(2):
            for q in range(N_FEATURES):
                qml.Hadamard(q)
                qml.RZ(2 * x[:, q], wires=q)
            if entangle:
                for q in range(N_FEATURES - 1):
                    qml.IsingZZ(2 * x[:, q] * x[:, q + 1], wires=[q, q + 1])
        return qml.state()

    return circuit(X)


def fidelity(A, B, scale, entangle):
    return np.abs(encoded(scale * A, entangle).conj() @ encoded(scale * B, entangle).T) ** 2


def rbf(A, B, gamma):
    return np.exp(-gamma * ((A[:, None] - B[None]) ** 2).sum(-1))


KERNELS = {
    "linear": (lambda A, B, s: s * A @ B.T, (0.1, 0.3, 1, 3, 10)),
    "RBF": (rbf, (0.03, 0.1, 0.3, 1, 3)),
    "quantum, entangled": (lambda A, B, s: fidelity(A, B, s, True), (0.1, 0.2, 0.4, 0.7, 1)),
    "quantum, no entanglement": (lambda A, B, s: fidelity(A, B, s, False), (0.1, 0.2, 0.4, 0.7, 1)),
}


# ---------- learners ----------
def fit_mlp(X, y, hidden, decay, rng):
    """One hidden layer, tanh, logistic loss, trained with L-BFGS."""
    d = X.shape[1]
    cut = np.cumsum([d * hidden, hidden, hidden])

    def split(t):
        return t[:cut[0]].reshape(d, hidden), t[cut[0]:cut[1]], t[cut[1]:cut[2]], t[-1]

    def objective(t):
        W, b, v, c = split(t)
        H = np.tanh(X @ W + b)
        m = y * (H @ v + c)
        g = -y / (1 + np.exp(np.clip(m, -500, 500))) / len(y)
        back = np.outer(g, v) * (1 - H ** 2)
        grad = np.concatenate([(X.T @ back).ravel(), back.sum(0), H.T @ g, [g.sum()]])
        return np.logaddexp(0, -m).mean() + decay * t @ t / 2, grad + decay * t

    t = minimize(objective, rng.normal(0, 0.5, cut[2] + 1), jac=True, method="L-BFGS-B",
                 options={"maxiter": 300}).x
    W, b, v, c = split(t)
    return lambda Z: np.sign(np.tanh(Z @ W + b) @ v + c)


# ---------- data ----------
def linear_data(n, rng):
    X = rng.uniform(-1, 1, (3 * n, N_FEATURES))
    margin = X.sum(1)
    keep = np.abs(margin) > 0.1
    return X[keep][:n], np.sign(margin[keep][:n])


def ring_data(n, rng):
    X = rng.uniform(-1, 1, (n, N_FEATURES))
    y = np.where((X ** 2).sum(1) > N_FEATURES / 3, 1, -1)
    return X, np.where(rng.random(n) < 0.05, -y, y)      # 5 percent label noise


ANCHORS = np.random.default_rng(99).uniform(-1, 1, (30, N_FEATURES))
WEIGHTS = np.random.default_rng(98).normal(0, 1, 30)
REFERENCE = np.random.default_rng(97).uniform(-1, 1, (2000, N_FEATURES))
CENTRE = np.median(fidelity(REFERENCE, ANCHORS, 1, True) @ WEIGHTS)


def quantum_labelled_data(n, rng):
    X = rng.uniform(-1, 1, (n, N_FEATURES))
    return X, np.where(fidelity(X, ANCHORS, 1, True) @ WEIGHTS > CENTRE, 1, -1)


DATASETS = {"linear": linear_data, "ring": ring_data, "quantum-made": quantum_labelled_data}


# ---------- fair comparison ----------
def evaluate(make_data, seed, n_train=100, n_valid=100, n_test=500):
    rng = np.random.default_rng(seed)
    (X, y), (Xv, yv), (Xt, yt) = (make_data(n, rng) for n in (n_train, n_valid, n_test))
    out = {}
    for name, (kernel, params) in KERNELS.items():          # 5 x 4 = 20 settings each
        best = (-1,)
        for p in params:
            K, Kv = kernel(X, X, p), kernel(Xv, X, p)
            for C in GRID_C:
                svm = SVC(C=C, kernel="precomputed").fit(K, y)
                acc = svm.score(Kv, yv)
                if acc > best[0]:
                    best = (acc, p, svm)
        out[name] = best[2].score(kernel(Xt, X, best[1]), yt)
    best = (-1,)
    for hidden in (2, 4, 8, 16, 32):                        # 5 x 4 = 20 settings
        for decay in (1e-4, 1e-3, 1e-2, 1e-1):
            net = fit_mlp(X, y, hidden, decay, rng)
            acc = np.mean(net(Xv) == yv)
            if acc > best[0]:
                best = (acc, net)
    out["small neural network"] = np.mean(best[1](Xt) == yt)
    return out


def full_table():
    return {d: [evaluate(make, seed) for seed in range(SPLITS)] for d, make in DATASETS.items()}


if __name__ == "__main__":
    for data, rows in full_table().items():
        print(f"\n{data}: mean test accuracy over {SPLITS} splits (standard deviation)")
        for name in rows[0]:
            s = np.array([r[name] for r in rows])
            print(f"  {name:26s}{s.mean():.3f} ({s.std():.3f})")
        gap = np.array([r["quantum, entangled"] - r["RBF"] for r in rows])
        print(f"  entangled minus RBF, paired: {gap.mean():+.3f}, better in {np.sum(gap > 0)}, "
              f"equal in {np.sum(gap == 0)} of {SPLITS} splits")
