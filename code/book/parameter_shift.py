"""A Gradient From Two Runs. Parameter shift against backpropagation, exact and with shots."""
import numpy as onp
import pennylane as qml
from pennylane import numpy as np


def circuit(w, x):
    qml.RY(x, wires=0)            # data
    qml.RX(w[0], wires=0)         # weights
    qml.RY(w[1], wires=1)
    qml.CNOT(wires=[0, 1])
    return qml.expval(qml.PauliZ(1))


exact = qml.QNode(circuit, qml.device("default.qubit", wires=2))
noisy = qml.set_shots(qml.QNode(circuit, qml.device("default.qubit", wires=2, seed=3)), shots=1000)


def shift_gradient(f, w, x):
    grad = []
    for k in range(len(w)):
        step = onp.zeros(len(w))
        step[k] = onp.pi / 2
        grad.append((f(w + step, x) - f(w - step, x)) / 2)   # two circuit runs
    return onp.array(grad, dtype=float)


if __name__ == "__main__":
    w, x = np.array([0.4, 1.1], requires_grad=True), 0.7
    print("backpropagation:      ", onp.round(qml.grad(exact, argnum=0)(w, x), 4))
    print("parameter shift:      ", onp.round(shift_gradient(exact, w, x), 4))
    print("shift with 1000 shots:", onp.round(shift_gradient(noisy, w, x), 4))
