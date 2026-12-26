"""Train a Neural Decoder. A small network decodes a 5-qubit repetition code with noisy checks.

Reference points: a majority vote on the final readout, and the exact best decoder for this noise.
The noise is simulated bit flips only. A real code must also handle phase errors.
"""
import numpy as np
from scipy.optimize import minimize

D, ROUNDS = 5, 5                 # data qubits, rounds of checks
P_DATA, P_CHECK = 0.06, 0.06     # chance of a flip on each data qubit, on each check result


def sample(n, rng):
    """Return the inputs (checks and final readout) and the label: was the stored bit 1?"""
    label = rng.integers(0, 2, n)
    data = np.repeat(label[:, None], D, axis=1)
    checks = []
    for _ in range(ROUNDS):
        data = data ^ (rng.random((n, D)) < P_DATA)
        parity = data[:, 1:] ^ data[:, :-1]                    # neighbours agree or differ
        checks.append(parity ^ (rng.random((n, D - 1)) < P_CHECK))
    return np.concatenate(checks, axis=1), data, label


def features(checks, data):
    """Changes between rounds are more useful than raw check results. Use -1 and 1."""
    c = checks.reshape(len(data), ROUNDS, D - 1)
    final = data[:, 1:] ^ data[:, :-1]
    c = np.concatenate([np.zeros_like(c[:, :1]), c, final[:, None]], axis=1)
    change = c[:, 1:] ^ c[:, :-1]
    return 1.0 - 2.0 * change.reshape(len(data), -1)


def train_network(X, y, hidden=32, decay=1e-5, seed=0):
    rng = np.random.default_rng(seed)
    d = X.shape[1]
    cut = np.cumsum([d * hidden, hidden, hidden])

    def objective(t):
        W, b, v, c = t[:cut[0]].reshape(d, hidden), t[cut[0]:cut[1]], t[cut[1]:cut[2]], t[-1]
        H = np.tanh(X @ W + b)
        m = y * (H @ v + c)
        g = -y / (1 + np.exp(np.clip(m, -500, 500))) / len(y)
        back = np.outer(g, v) * (1 - H ** 2)
        grad = np.concatenate([(X.T @ back).ravel(), back.sum(0), H.T @ g, [g.sum()]])
        return np.logaddexp(0, -m).mean() + decay * t @ t / 2, grad + decay * t

    t = minimize(objective, rng.normal(0, 0.3, cut[2] + 1), jac=True, method="L-BFGS-B",
                 options={"maxiter": 400}).x
    W, b, v, c = t[:cut[0]].reshape(d, hidden), t[cut[0]:cut[1]], t[cut[1]:cut[2]], t[-1]
    return lambda Z: np.sign(np.tanh(Z @ W + b) @ v + c)


def best_decoder(checks, data):
    """Exact likelihood of the record for stored bit 0 and for stored bit 1 (forward algorithm)."""
    states = np.array([[s >> q & 1 for q in range(D)] for s in range(2 ** D)])
    distance = (states[:, None] ^ states[None]).sum(-1)
    move = P_DATA ** distance * (1 - P_DATA) ** (D - distance)
    parity = states[:, 1:] ^ states[:, :-1]
    c = checks.reshape(len(data), ROUNDS, D - 1)
    index = (data * 2 ** np.arange(D)).sum(1)
    like = []
    for start in (0, 2 ** D - 1):
        alpha = np.zeros((len(data), 2 ** D))
        alpha[:, start] = 1
        for r in range(ROUNDS):
            wrong = (c[:, r, None, :] ^ parity[None]).sum(-1)
            alpha = alpha @ move * P_CHECK ** wrong * (1 - P_CHECK) ** (D - 1 - wrong)
        like.append(alpha[np.arange(len(data)), index])
    return (like[1] > like[0]).astype(int)


def majority(data):
    return (data.sum(1) > D // 2).astype(int)


def network_guess(net, checks, data):
    """The network predicts whether the majority vote is wrong; flip the vote if it says so."""
    return majority(data) ^ (net(features(checks, data)) > 0)


if __name__ == "__main__":
    rng = np.random.default_rng(0)
    test = sample(200000, rng)
    print("no code, one qubit:", round((1 - (1 - 2 * P_DATA) ** ROUNDS) / 2, 4))
    print("majority vote:     ", round(np.mean(majority(test[1]) != test[2]), 4))
    for n in (1000, 10000, 100000):
        checks, data, label = sample(n, rng)
        target = np.where(majority(data) != label, 1, -1)
        net = train_network(features(checks, data), target)
        print(f"network, {n:6d} examples:", round(np.mean(network_guess(net, *test[:2]) != test[2]), 4))
    print("best possible:     ", round(np.mean(best_decoder(*test[:2]) != test[2]), 4))
