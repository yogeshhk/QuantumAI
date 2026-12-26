"""A Tensor Network on a Laptop. Simulate the shallow circuit of barren_plateau.py with up to 200 qubits.

A matrix product state stores one small tensor per qubit. Its size depends on entanglement, not on the qubit count.
"""
import time

import numpy as np
import pennylane as qml


def one_qubit_gate(a, b):
    ry = np.array([[np.cos(a / 2), -np.sin(a / 2)], [np.sin(a / 2), np.cos(a / 2)]])
    return np.diag([np.exp(-0.5j * b), np.exp(0.5j * b)]) @ ry


CZ = np.diag([1, 1, 1, -1]).reshape(2, 2, 2, 2)


def run_circuit(w, cut=1e-10):
    """w has shape (layers, qubits, 2). Return the tensors (left bond, qubit, right bond)."""
    n = w.shape[1]
    T = [np.array([1, 0], dtype=complex).reshape(1, 2, 1) for _ in range(n)]
    for layer in w:
        for q in range(n):
            T[q] = np.einsum("st,ltr->lsr", one_qubit_gate(*layer[q]), T[q])
        for q in range(n - 1):                                 # sweep to the right, keep the state normalized
            pair = np.einsum("lsm,mtr->lstr", T[q], T[q + 1])
            pair = np.einsum("abst,lstr->labr", CZ, pair)
            l, _, _, r = pair.shape
            U, S, V = np.linalg.svd(pair.reshape(2 * l, 2 * r), full_matrices=False)
            keep = S > cut * S[0]                              # small singular values: little entanglement
            T[q] = U[:, keep].reshape(l, 2, -1)
            T[q + 1] = (S[keep, None] * V[keep]).reshape(-1, 2, r)
        for q in range(n - 1, 0, -1):                          # sweep back
            l, _, r = T[q].shape
            U, S, V = np.linalg.svd(T[q].reshape(l, 2 * r), full_matrices=False)
            keep = S > cut * S[0]
            T[q] = V[keep].reshape(-1, 2, r)
            T[q - 1] = np.einsum("lsm,mk->lsk", T[q - 1], U[:, keep] * S[keep])
    return T


def z_values(T):
    """Average of Z on each qubit."""
    n = len(T)
    right = [np.ones((1, 1), dtype=complex)]
    for q in range(n - 1, 0, -1):
        right.append(np.einsum("lsr,rk,msk->lm", T[q], right[-1], T[q].conj(), optimize=True))
    right = right[::-1]
    left, out = np.ones((1, 1), dtype=complex), []
    for q in range(n):
        both = np.einsum("lm,lsr,msk,rk->s", left, T[q], T[q].conj(), right[q], optimize=True).real
        out.append((both[0] - both[1]) / both.sum())
        left = np.einsum("lm,lsr,msk->rk", left, T[q], T[q].conj(), optimize=True)
    return np.array(out)


def exact_z_values(w):
    n = w.shape[1]

    @qml.qnode(qml.device("default.qubit", wires=n))
    def circuit():
        for layer in w:
            for q in range(n):
                qml.RY(layer[q, 0], wires=q)
                qml.RZ(layer[q, 1], wires=q)
            for q in range(n - 1):
                qml.CZ(wires=[q, q + 1])
        return [qml.expval(qml.PauliZ(q)) for q in range(n)]

    return np.array(circuit())


if __name__ == "__main__":
    rng = np.random.default_rng(0)
    w = rng.uniform(0, 2 * np.pi, (2, 12, 2))
    print("12 qubits, largest difference from the full simulation:",
          f"{np.abs(z_values(run_circuit(w)) - exact_z_values(w)).max():.1e}")

    print("\n2 layers, more qubits")
    print("qubits  largest bond  numbers stored  numbers in a full state  seconds")
    for n in (12, 50, 100, 200):
        w = rng.uniform(0, 2 * np.pi, (2, n, 2))
        start = time.time()
        T = run_circuit(w)
        z_values(T)
        print(f"{n:4d}      {max(t.shape[2] for t in T):4d}         {sum(t.size for t in T):7d}"
              f"            2^{n}               {time.time() - start:.2f}")

    print("\n16 qubits, more layers")
    print("layers  largest bond  numbers stored  (full state: 65536)")
    for layers in (1, 2, 4, 6, 8, 12):
        T = run_circuit(rng.uniform(0, 2 * np.pi, (layers, 16, 2)))
        print(f"{layers:4d}      {max(t.shape[2] for t in T):4d}         {sum(t.size for t in T):7d}")
