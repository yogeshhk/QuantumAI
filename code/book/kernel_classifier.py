"""Quantum Kernel Classifier. A quantum kernel and two classical kernels in the same support vector machine.

The support vector machine is the one from scikit-learn, with a kernel table that we compute ourselves.
"""
import numpy as np
import pennylane as qml
from sklearn.svm import SVC

dev = qml.device("default.qubit", wires=2)


@qml.qnode(dev)
def encoded(x):                       # x has shape (points, 2)
    for _ in range(2):
        for q in (0, 1):
            qml.Hadamard(q)
            qml.RZ(2 * x[:, q], wires=q)
        qml.IsingZZ(2 * x[:, 0] * x[:, 1], wires=[0, 1])   # entangles
    return qml.state()


def quantum_kernel(A, B, scale):
    return np.abs(encoded(scale * A).conj() @ encoded(scale * B).T) ** 2


def rbf_kernel(A, B, gamma):
    return np.exp(-gamma * ((A[:, None] - B[None]) ** 2).sum(-1))


def linear_kernel(A, B, _):
    return A @ B.T


def two_moons(n, noise, rng):
    t = rng.uniform(0, np.pi, n)
    y = rng.choice([-1, 1], n)
    X = np.where(y[:, None] == 1, np.c_[np.cos(t), np.sin(t)],
                 np.c_[1 - np.cos(t), 0.5 - np.sin(t)])
    return X + rng.normal(0, noise, X.shape), y


def tuned_test_accuracy(kernel, params, train, valid, test, Cs=(0.1, 1, 10, 100)):
    """Pick the kernel parameter and C on the validation set. Touch the test set once."""
    best = (-1,)
    for p in params:
        K, Kv = kernel(train[0], train[0], p), kernel(valid[0], train[0], p)
        for C in Cs:
            svm = SVC(C=C, kernel="precomputed").fit(K, train[1])
            score = svm.score(Kv, valid[1])
            if score > best[0]:
                best = (score, p, C, svm)
    _, p, C, svm = best
    return svm.score(kernel(test[0], train[0], p), test[1]), p, C


def on_a_device(kernel, p, C, train, shots=1000, seed=0):
    """Count the support vectors, and find the lowest eigenvalue of the table when shots estimate each overlap."""
    K = kernel(train[0], train[0], p)
    vectors = len(SVC(C=C, kernel="precomputed").fit(K, train[1]).support_)
    counts = np.random.default_rng(1000 + seed).binomial(shots, np.clip(K, 0, 1))
    upper = np.triu(counts / shots, 1)
    return vectors, np.linalg.eigvalsh(upper + upper.T + np.eye(len(K))).min()


MODELS = {"linear": (linear_kernel, (1,)),
          "RBF": (rbf_kernel, (0.1, 0.3, 1, 3, 10)),
          "quantum": (quantum_kernel, (0.1, 0.2, 0.4, 0.7, 1))}

if __name__ == "__main__":
    scores = {name: [] for name in MODELS}
    vectors = {name: [] for name in MODELS}
    lowest = []
    for seed in range(20):
        rng = np.random.default_rng(seed)
        train, valid, test = (two_moons(n, 0.2, rng) for n in (80, 80, 400))
        for name, (kernel, params) in MODELS.items():
            accuracy, p, C = tuned_test_accuracy(kernel, params, train, valid, test)
            scores[name].append(accuracy)
            count, eigenvalue = on_a_device(kernel, p, C, train, seed=seed)
            vectors[name].append(count)
            if name == "quantum":             # the other kernels need no shots
                lowest.append(eigenvalue)
    for name, s in scores.items():
        print(f"{name:8s} mean test accuracy {np.mean(s):.3f}, spread {np.std(s):.3f}, "
              f"mean support vectors {np.mean(vectors[name]):.1f}")
    print("circuits for the training kernel on hardware:", 80 * 79 // 2, "pairs, each with many shots")
    print("quantum tables with a negative eigenvalue at 1000 shots:", sum(e < -1e-9 for e in lowest), "of 20")
