"""Two Copies Beat One. Find a hidden Pauli pattern in a noisy quantum state.

The state is (I + s P) / 2^n for one hidden Pauli string P. Compare two ways to spend the same number of copies:
  one at a time: measure each copy in a random Pauli basis (a simple strategy, not the best possible one);
  two at a time: hold two copies and measure them together in the Bell basis.
"""
import itertools

import numpy as np

PAULI = {"I": np.eye(2), "X": np.array([[0, 1], [1, 0]]),
         "Y": np.array([[0, -1j], [1j, 0]]), "Z": np.diag([1, -1])}
SIGNAL = 0.9


def string_matrix(s):
    out = np.eye(1)
    for c in s:
        out = np.kron(out, PAULI[c])
    return out


def setup(n):
    names = ["".join(s) for s in itertools.product("IXYZ", repeat=n)]
    mats = np.array([string_matrix(s) for s in names])
    # Sign of Q tensor Q on Bell outcome b: +1 or -1, from sigma_b Q sigma_b Q^T = sign * identity.
    signs = np.array([[np.trace(b @ q @ b @ q.T).real / 2 ** n for q in mats] for b in mats])
    return names, mats, signs


def two_at_a_time(rho, mats, signs, pairs, rng):
    n_dim = len(rho)
    probs = np.array([np.trace(b @ rho @ b @ rho.T).real for b in mats]) / n_dim
    hits = rng.choice(len(mats), size=pairs, p=np.clip(probs, 0, None) / np.clip(probs, 0, None).sum())
    average = signs[hits].mean(axis=0)            # estimates <Q>^2 for every Q at once
    return 1 + np.argmax(average[1:])             # skip the identity


def one_at_a_time(hidden, names, copies, rng):
    """Each copy: a random basis. The product of results on Q's qubits tells about Q if the basis fits."""
    n = len(hidden)
    H = np.array([list(s) for s in names])
    support = H != "I"
    score = np.zeros(len(names))
    for _ in range(copies):
        basis = rng.choice(list("XYZ"), n)
        bits = rng.choice([-1, 1], n)             # exact sampling of (I + s P) / 2^n in this basis
        p = np.array(list(hidden))
        if np.all((p == "I") | (p == basis)):
            want = 1 if rng.random() < (1 + SIGNAL) / 2 else -1
            on = np.flatnonzero(p != "I")
            if np.prod(bits[on]) != want:
                bits[on[0]] *= -1
        fits = np.all(~support | (H == basis), axis=1)
        parity = np.where(support, bits, 1).prod(axis=1)
        score += np.where(fits, np.log(1 + SIGNAL * parity), 0)   # log likelihood of each Q
    return 1 + np.argmax(score[1:])


def success(n, copies, trials=200, seed=0):
    rng = np.random.default_rng(seed)
    names, mats, signs = setup(n)
    single = double = 0
    for _ in range(trials):
        k = rng.integers(1, len(names))
        rho = (np.eye(2 ** n) + SIGNAL * mats[k]) / 2 ** n
        double += two_at_a_time(rho, mats, signs, copies // 2, rng) == k
        single += one_at_a_time(names[k], names, copies, rng) == k
    return single / trials, double / trials


if __name__ == "__main__":
    print("copies used: 60")
    print("qubits  patterns  one at a time  two at a time")
    for n in (1, 2, 3, 4):
        s, d = success(n, 60)
        print(f"{n:4d}    {4 ** n - 1:5d}       {s:.2f}           {d:.2f}")
