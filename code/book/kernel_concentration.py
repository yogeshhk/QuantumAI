"""Watch a Kernel Concentrate. Overlaps of random points shrink as qubits are added."""
import numpy as np
import pennylane as qml


def encoded_states(X):
    n = X.shape[1]
    dev = qml.device("default.qubit", wires=n)

    @qml.qnode(dev)
    def circuit(x):
        for _ in range(2):
            for q in range(n):
                qml.Hadamard(q)
                qml.RZ(2 * x[:, q], wires=q)
            for q in range(n - 1):
                qml.IsingZZ(2 * x[:, q] * x[:, q + 1], wires=[q, q + 1])
        return qml.state()

    return circuit(X)


def off_diagonal(n, scale=1.0, points=60, seed=0):
    X = scale * np.random.default_rng(seed).uniform(-np.pi / 2, np.pi / 2, (points, n))
    S = encoded_states(X)
    K = np.abs(S.conj() @ S.T) ** 2
    return K[np.triu_indices(points, 1)]


if __name__ == "__main__":
    rng = np.random.default_rng(1)
    print("qubits  mean overlap  spread    share read as 0 at 1000 shots")
    for n in (2, 4, 6, 8, 10, 12):
        k = off_diagonal(n)
        zero = np.mean(rng.binomial(1000, np.clip(k, 0, 1)) == 0)
        print(f"{n:4d}    {k.mean():.5f}      {k.std():.5f}   {zero:.2f}")
    print("same circuit, inputs multiplied by 0.1:")
    for n in (2, 12):
        k = off_diagonal(n, scale=0.1)
        print(f"{n:4d}    {k.mean():.5f}      {k.std():.5f}")
