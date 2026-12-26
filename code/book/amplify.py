"""Circuits and Algorithms: amplitude amplification finds a marked item, and too many rounds lose it again."""
import numpy as np
import pennylane as qml


def search(qubits, marked, rounds):
    """Chance of reading the marked number after the given number of rounds."""
    wires = range(qubits)
    bits = [int(b) for b in format(marked, f"0{qubits}b")]

    @qml.qnode(qml.device("default.qubit", wires=qubits))
    def circuit():
        for q in wires:
            qml.Hadamard(q)                       # all numbers, equal amplitudes
        for _ in range(rounds):
            qml.FlipSign(bits, wires=wires)       # turn the sign of the marked number
            qml.GroverOperator(wires=wires)       # reflect every amplitude about the average
        return qml.probs(wires=wires)

    return float(circuit()[marked])


def formula(qubits, rounds):
    return float(np.sin((2 * rounds + 1) * np.arcsin(2 ** (-qubits / 2))) ** 2)


if __name__ == "__main__":
    print("8 items, rounds 0 to 5:", [round(search(3, 5, r), 3) for r in range(6)])
    print("the formula            :", [round(formula(3, r), 3) for r in range(6)])
    for qubits in (3, 6, 10):
        items = 2 ** qubits
        rounds = int(np.pi / 4 * np.sqrt(items))
        print(f"{items:5d} items: {rounds:2d} rounds give {search(qubits, 5, rounds):.4f};"
              f" one by one takes {(items + 1) / 2:.1f} looks on average")
