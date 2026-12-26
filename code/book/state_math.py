"""The Rules in Numbers: the whole of a small circuit in plain NumPy, then the same circuit in PennyLane."""
import numpy as np
import pennylane as qml

ZERO = np.array([1, 0], dtype=complex)
I = np.eye(2)
H = np.array([[1, 1], [1, -1]]) / np.sqrt(2)
Z = np.diag([1, -1])
CNOT = np.array([[1, 0, 0, 0], [0, 1, 0, 0], [0, 0, 0, 1], [0, 0, 1, 0]])


def ry(angle):
    c, s = np.cos(angle / 2), np.sin(angle / 2)
    return np.array([[c, -s], [s, c]])


def average(state, table):
    """Expectation value: row vector times matrix times column vector."""
    return float((state.conj() @ table @ state).real)


def overlap(a, b):
    return float(abs(np.vdot(a, b)) ** 2)


@qml.qnode(qml.device("default.qubit", wires=2))
def same_in_pennylane(angle):
    qml.RY(angle, wires=0)
    qml.CNOT(wires=[0, 1])
    return qml.state(), qml.expval(qml.PauliZ(0))


if __name__ == "__main__":
    print("H undone by H:", np.allclose(H @ H, I))
    bell = CNOT @ np.kron(H, I) @ np.kron(ZERO, ZERO)
    print("Bell state:", np.round(bell.real, 3), " chances:", np.round(abs(bell) ** 2, 3))
    print("rank of the Bell table (1 would mean two separate qubits):", np.linalg.matrix_rank(bell.reshape(2, 2)))
    print("average of Z on one qubit:", round(average(bell, np.kron(Z, I)), 3), " of the product of both:",
          round(average(bell, np.kron(Z, Z)), 3))

    angle = 1.0
    state = CNOT @ np.kron(ry(angle), I) @ np.kron(ZERO, ZERO)
    theirs, z = same_in_pennylane(angle)
    print("RY(1) then CNOT, NumPy:", np.round(state.real, 4), " PennyLane:", np.round(theirs.real, 4))
    print("average of Z on qubit 0:", round(average(state, np.kron(Z, I)), 4), " PennyLane:", round(float(z), 4),
          " cos(1):", round(np.cos(1), 4))

    a, b = ry(0.4) @ ZERO, ry(1.2) @ ZERO
    print("overlap of RY(0.4) and RY(1.2):", round(overlap(a, b), 4), " formula:", round(np.cos(0.4) ** 2, 4))
    ahead, behind = (average(ry(1 + turn) @ ZERO, Z) for turn in (np.pi / 2, -np.pi / 2))
    print("slope at 1.0 from two values:", round((ahead - behind) / 2, 4), " calculus:", round(-np.sin(1), 4))
