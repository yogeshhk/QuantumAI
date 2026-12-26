"""Measure a Barren Plateau. Gradient variance against qubit count, for depth and for the type of cost."""
import numpy as np
import pennylane as qml


def gradient_variance(n, layers, cost, samples=300, seed=0):
    """Variance, over random weights, of the gradient for one weight in the first layer."""
    dev = qml.device("default.qubit", wires=n)

    @qml.qnode(dev)
    def circuit(w):                               # w has shape (layers, n, 2, samples)
        for layer in w:
            for q in range(n):
                qml.RY(layer[q, 0], wires=q)
                qml.RZ(layer[q, 1], wires=q)
            for q in range(n - 1):
                qml.CZ(wires=[q, q + 1])
        if cost == "global":                      # are all qubits 0?
            return qml.expval(qml.Projector([0] * n, wires=range(n)))
        return [qml.expval(qml.PauliZ(q)) for q in range(n)]   # local: one qubit at a time

    def value(w):
        out = np.array(circuit(w))
        return out if cost == "global" else (1 + out.mean(axis=0)) / 2

    rng = np.random.default_rng(seed)
    w = rng.uniform(0, 2 * np.pi, (layers, n, 2, samples))
    plus, minus = w.copy(), w.copy()
    plus[0, n // 2, 0] += np.pi / 2               # parameter shift for one weight
    minus[0, n // 2, 0] -= np.pi / 2
    return np.var((value(plus) - value(minus)) / 2)


QUBITS = (2, 4, 6, 8, 10)
CASES = {"shallow, local cost": (lambda n: 2, "local"),
         "shallow, global cost": (lambda n: 2, "global"),
         "deep, local cost": (lambda n: 5 * n, "local")}


def table():
    return {name: [gradient_variance(n, depth(n), cost) for n in QUBITS]
            for name, (depth, cost) in CASES.items()}


if __name__ == "__main__":
    print("qubits:              ", *[f"{n:8d}" for n in QUBITS])
    for name, row in table().items():
        print(f"{name:21s}", *[f"{v:.1e} " for v in row])
