"""What a Qubit Does: how long a circuit can be, what a laptop can simulate, and when a quadratic speedup pays.

Needs no quantum package. Change the numbers in the last block to those of a device or a proposal you are reading about.
"""
import math


def survival(gates, error):
    """Chance that no two-qubit gate fails, if each fails independently with the same probability."""
    return (1 - error) ** gates


def longest_circuit(error, chance=0.5):
    """Largest number of gates for which a run without a fault is still at least this likely."""
    return math.floor(math.log(chance) / math.log(1 - error))


def memory_bytes(qubits):
    """Memory of an exact simulation: one complex number of 16 bytes for each amplitude."""
    return 16 * 2 ** qubits


def break_even(classical_step, quantum_step, processors=1):
    """Search size and running time (seconds) at which sqrt(N) quantum steps match N classical steps."""
    root = quantum_step * processors / classical_step
    return root ** 2, root * quantum_step


if __name__ == "__main__":
    print("gates   error 0.009   error 0.001")
    for gates in (10, 100, 500, 1000):
        print(f"{gates:5d}   {survival(gates, 0.009):11.2%}   {survival(gates, 0.001):11.2%}")
    for error in (0.009, 0.001):
        print(f"error {error}: at most {longest_circuit(error)} gates for an even chance")

    for qubits in (20, 30, 32, 40, 50):
        print(f"{qubits} qubits: {memory_bytes(qubits) / 1e9:,.3f} GB")

    # Assumed speeds, not measurements: a classical step of 1 nanosecond, an error-corrected quantum step of 10 milliseconds.
    for processors in (1, 1000):
        size, seconds = break_even(1e-9, 1e-2, processors)
        print(f"{processors} processors: break-even at N = {size:.0e}, after {seconds / 3600:,.0f} hours"
              f" ({seconds / 3600 / 24 / 365:.2f} years)")
