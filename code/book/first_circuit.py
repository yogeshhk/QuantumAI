"""What a Qubit Does: a rotated qubit and a Bell pair, first exactly and then with a limited number of shots."""
import numpy as np
import pennylane as qml

exact = qml.device("default.qubit", wires=2)


@qml.qnode(exact)
def rotated(angle):
    qml.RY(angle, wires=0)
    return qml.probs(wires=0)


@qml.qnode(exact)
def bell_state():
    qml.Hadamard(0)
    qml.CNOT(wires=[0, 1])
    return qml.state()


def bell_counts(shots, seed=1):
    dev = qml.device("default.qubit", wires=2, seed=seed)

    @qml.qnode(dev)
    def circuit():
        qml.Hadamard(0)
        qml.CNOT(wires=[0, 1])
        return qml.counts()

    return {str(k): int(v) for k, v in qml.set_shots(circuit, shots=shots)().items()}


if __name__ == "__main__":
    for angle in (0, np.pi / 4, np.pi / 2, np.pi):
        print(f"angle {angle:.3f}: chance of 0 and 1 = {np.round(rotated(angle), 3)}")
    print("Bell state:", np.round(bell_state().real, 3))
    for shots in (10, 100, 1000, 10000):
        counts = bell_counts(shots)
        print(f"{shots:6d} shots: {counts}, share of 00 = {counts.get('00', 0) / shots:.3f},"
              f" expected error about {0.5 / np.sqrt(shots):.3f}")
