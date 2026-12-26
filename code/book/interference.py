"""What a Qubit Does: one qubit shows interference, and a look in the middle destroys it. PennyLane and Qiskit agree."""
import numpy as np
import pennylane as qml
from qiskit import QuantumCircuit
from qiskit.quantum_info import Statevector

dev = qml.device("default.qubit", wires=2)


@qml.qnode(dev)
def two_hadamards(phase=0.0, look=False):
    qml.Hadamard(0)
    qml.PhaseShift(phase, wires=0)       # changes only the phase between |0> and |1>
    if look:
        qml.measure(0)                   # look in the middle
    qml.Hadamard(0)
    return qml.probs(wires=0)


def with_qiskit(phase):
    qc = QuantumCircuit(1)
    qc.h(0)
    qc.p(phase, 0)
    qc.h(0)
    return Statevector(qc).probabilities()


if __name__ == "__main__":
    print("phase   chance of 0  chance of 1   (Qiskit)")
    for name, phase in [("0", 0), ("pi/4", np.pi / 4), ("pi/2", np.pi / 2), ("pi", np.pi)]:
        a, b = two_hadamards(phase), with_qiskit(phase)
        print(f"{name:6s} {a[0]:10.3f} {a[1]:12.3f}   {b[0]:.3f} {b[1]:.3f}")
    print("phase 0, measured in the middle:", np.round(two_hadamards(0.0, True), 3))
