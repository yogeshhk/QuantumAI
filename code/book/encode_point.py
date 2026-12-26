"""Encode a Data Point. Angle and amplitude encoding, and what feature scaling does."""
import numpy as np
import pennylane as qml

dev = qml.device("default.qubit", wires=2)


@qml.qnode(dev)
def angle_state(x):
    qml.AngleEmbedding(x, wires=[0, 1], rotation="Y")   # one feature, one qubit
    return qml.state()


@qml.qnode(dev)
def amplitude_state(x):
    qml.AmplitudeEmbedding(x, wires=[0, 1], normalize=True)  # 4 features, 2 qubits
    return qml.state()


def overlap(a, b):
    return abs(np.vdot(a, b)) ** 2


if __name__ == "__main__":
    a, b = np.array([0.2, 0.9]), np.array([0.6, 0.4])
    print("angle state of a:", np.round(angle_state(a).real, 3))
    for scale in (0.5, 1, 2, np.pi, 2 * np.pi):
        s = overlap(angle_state(scale * a), angle_state(scale * b))
        print(f"scale {scale:.2f}: overlap of a and b = {s:.3f}")

    print("a and a + 2 pi:", round(overlap(angle_state(a), angle_state(a + 2 * np.pi)), 3))

    v = np.array([1.0, 2.0, 3.0, 4.0])
    print("amplitude state of v:  ", np.round(amplitude_state(v).real, 3))
    print("amplitude state of 10v:", np.round(amplitude_state(10 * v).real, 3))
