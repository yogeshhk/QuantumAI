"""Portfolio Choice with QAOA. Pick 4 of 8 assets. Compare with brute force, guessing and simulated annealing.

THE MARKET IS MADE UP: returns and risks are random numbers, not real prices. This is not investment advice.
"""
import numpy as np
import pennylane as qml
from scipy.optimize import minimize

N, PICK = 8, 4
RISK_WEIGHT, PENALTY = 0.5, 0.5
INSTANCES = 10
BITS = np.array([[s >> (N - 1 - i) & 1 for i in range(N)] for s in range(2 ** N)])   # wire 0 on the left


def made_up_market(rng):
    factor = rng.normal(0, 1, (N, 3))
    risk = factor @ factor.T / 3 + np.diag(rng.uniform(0.1, 0.3, N))
    return rng.uniform(0, 1, N), risk


def qubo(gain, risk):
    """Energy(x) = sum over i <= j of Q[i, j] x_i x_j + PENALTY * PICK^2. Q is upper triangular."""
    Q = RISK_WEIGHT * risk - np.diag(gain)                     # low risk, high gain
    Q = Q + PENALTY * (np.ones((N, N)) - 2 * PICK * np.eye(N))  # PENALTY * (number picked - PICK)^2
    return np.triu(Q) + np.triu(Q, 1)


def energies(Q):
    return np.einsum("si,ij,sj->s", BITS, Q, BITS) + PENALTY * PICK ** 2


def ising(Q):
    """x = (1 - z) / 2 turns the energy into fields h (one qubit) and couplings J (two qubits)."""
    J = np.triu(Q, 1) / 4
    return -np.diag(Q) / 2 - (J + J.T).sum(1), J


@qml.qnode(qml.device("default.qubit", wires=N))
def qaoa(gammas, betas, h, J):
    for q in range(N):
        qml.Hadamard(q)
    for gamma, beta in zip(gammas, betas):
        for i in range(N):                                     # cost: write the energy into the phases
            qml.RZ(2 * gamma * h[i], wires=i)
            for j in range(i + 1, N):
                qml.IsingZZ(2 * gamma * J[i, j], wires=[i, j])
        for q in range(N):                                     # mixer: move between the choices
            qml.RX(2 * beta, wires=q)
    return qml.probs(wires=range(N))


def fast_probs(gammas, betas, E):
    """The same circuit with plain numpy, for quick training."""
    psi = np.full(2 ** N, 2 ** (-N / 2), dtype=complex)
    for gamma, beta in zip(gammas, betas):
        psi = (psi * np.exp(-1j * gamma * E)).reshape((2,) * N)
        for q in range(N):
            psi = np.cos(beta) * psi - 1j * np.sin(beta) * np.flip(psi, q)
        psi = psi.reshape(-1)
    return np.abs(psi) ** 2


def train_qaoa(E, layers, rng, starts=10):
    scale, best, calls = E.std(), None, 0
    for _ in range(starts):
        ramp = (np.arange(layers) + 0.5) / layers
        size = rng.uniform(0.2, 1.0, 2)
        start = np.r_[size[0] * ramp, size[1] * (1 - ramp)]
        res = minimize(lambda t: fast_probs(t[:layers] / scale, t[layers:], E) @ E, start, method="COBYLA",
                       options={"maxiter": 300, "rhobeg": 0.2})
        calls += res.nfev
        if best is None or res.fun < best.fun:
            best = res
    return best.x[:layers] / scale, best.x[layers:], calls


def anneal(Q, rng, sweeps=30):
    """Simulated annealing on one QUBO: flip bits, accept worse steps less often as the temperature falls."""
    S, d = np.triu(Q, 1) + np.triu(Q, 1).T, np.diag(Q)
    x = rng.integers(0, 2, N)
    low, best = np.inf, x.copy()
    e = x @ np.triu(Q) @ x
    for T in np.geomspace(1.0, 0.02, sweeps):
        for i in rng.permutation(N):
            change = (1 - 2 * x[i]) * (d[i] + S[i] @ x)
            if change < 0 or rng.random() < np.exp(-change / T):
                x[i] ^= 1
                e += change
                if e < low:
                    low, best = e, x.copy()
    return best


def shots_for_99(p):
    return np.log(0.01) / np.log(1 - np.clip(p, 1e-12, 1 - 1e-12))


if __name__ == "__main__":
    feasible = BITS.sum(1) == PICK
    print("choices:", 2 ** N, " that pick exactly", PICK, ":", feasible.sum())
    rows, hits, trained = {p: [] for p in (1, 2, 3, 5)}, [], {p: [] for p in (1, 2, 3, 5)}
    for seed in range(INSTANCES):
        rng = np.random.default_rng(seed)
        gain, risk = made_up_market(rng)
        Q = qubo(gain, risk)
        E = energies(Q)
        best = np.argmin(E)
        assert feasible[best], "the penalty is too small"
        for p in rows:
            g, b, calls = train_qaoa(E, p, rng)
            probs = fast_probs(g, b, E)
            if seed == 0:
                h, J = ising(Q)
                assert np.allclose(probs, qaoa(g, b, h, J), atol=1e-6)     # PennyLane gives the same result
            rows[p].append((probs[best], probs[feasible].sum(), shots_for_99(probs[best])))
            trained[p].append(calls)
        hits.append(np.mean([np.array_equal(anneal(Q, rng), BITS[best]) for _ in range(100)]))
        if seed == 0:
            print("first market: best choice", BITS[best], " energy", round(E[best], 3),
                  " next best", round(np.sort(E)[1], 3))
    print(f"\nmean over {INSTANCES} made-up markets")
    print("method                  chance of best  chance of 4 assets  shots for 99 percent  training circuits")
    uniform = 1 / 2 ** N
    print(f"guess, all choices           {uniform:.4f}          {feasible.mean():.3f}             {shots_for_99(uniform):6.0f}            0")
    inside = 1 / feasible.sum()
    print(f"guess, only 4 assets         {inside:.4f}          1.000             {shots_for_99(inside):6.0f}            0")
    for p, r in rows.items():
        m = np.mean(r, axis=0)
        print(f"QAOA, {p} layers               {m[0]:.4f}          {m[1]:.3f}             {np.median([x[2] for x in r]):6.0f}         {np.mean(trained[p]):6.0f}")
    print("(shots column: median over the markets; every training circuit also needs many shots)")
    print(f"simulated annealing: one run of 240 bit tests finds the best choice in {np.mean(hits):.3f} of the runs")
    print("two-qubit gates per QAOA layer:", N * (N - 1) // 2)
