"""The Same Overlap, Measured. Compute-uncompute overlap test in Qiskit, with shots."""
import numpy as np
from qiskit import QuantumCircuit
from qiskit_aer import AerSimulator


def encode(x):
    qc = QuantumCircuit(2)
    qc.ry(x[0], 0)
    qc.ry(x[1], 1)
    return qc


def measured_overlap(a, b, shots, seed=7):
    qc = encode(a).compose(encode(b).inverse())   # encode a, then undo b
    qc.measure_all()
    counts = AerSimulator(seed_simulator=seed).run(qc, shots=shots).result().get_counts()
    return counts.get("00", 0) / shots            # all zeros means "same state"


if __name__ == "__main__":
    a, b = np.array([0.2, 0.9]), np.array([0.6, 0.4])
    exact = np.prod(np.cos((a - b) / 2) ** 2)
    print("exact:", round(exact, 4))
    for shots in (100, 1000, 10000):
        print(shots, "shots:", round(measured_overlap(a, b, shots), 4))
