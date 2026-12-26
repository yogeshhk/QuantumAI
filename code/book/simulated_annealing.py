"""Simulated Annealing at a Useful Size. The same portfolio problem, larger, on a laptop.

THE MARKET IS MADE UP: returns and risks are random numbers, not real prices.
"""
import itertools
import time

import numpy as np

RISK_WEIGHT = 0.5


def made_up_market(n, rng):
    factor = rng.normal(0, 1, (n, 3))
    return rng.uniform(0, 1, n), factor @ factor.T / 3 + np.diag(rng.uniform(0.1, 0.3, n))


def cost(x, gain, risk):
    return RISK_WEIGHT * x @ risk @ x - gain @ x


def anneal(gain, risk, pick, rng, steps=20000, hot=1.0, cold=0.001):
    """Swap one chosen asset with one that is not chosen. The number picked never changes: no penalty is needed."""
    n = len(gain)
    order = rng.permutation(n)
    inside, outside = order[:pick].copy(), order[pick:].copy()
    x = np.zeros(n)
    x[inside] = 1
    pull = risk @ x                                      # updated after each swap
    value = low = cost(x, gain, risk)
    for T in np.geomspace(hot, cold, steps):
        a, b = rng.integers(pick), rng.integers(n - pick)
        i, j = inside[a], outside[b]
        change = (RISK_WEIGHT * (2 * (pull[j] - pull[i]) + risk[i, i] + risk[j, j] - 2 * risk[i, j])
                  + gain[i] - gain[j])
        if change < 0 or rng.random() < np.exp(-change / T):
            inside[a], outside[b] = j, i
            pull += risk[:, j] - risk[:, i]
            value += change
            low = min(low, value)
    return low


def greedy(gain, risk, pick):
    x = np.zeros(len(gain))
    for _ in range(pick):
        step = RISK_WEIGHT * (2 * risk @ x + np.diag(risk)) - gain
        step[x == 1] = np.inf
        x[np.argmin(step)] = 1
    return cost(x, gain, risk)


def best_guess(gain, risk, pick, rng, tries=20000):
    X = np.zeros((tries, len(gain)))
    chosen = np.argsort(rng.random(X.shape), axis=1)[:, :pick]
    np.put_along_axis(X, chosen, 1, axis=1)
    return (RISK_WEIGHT * np.einsum("ti,ij,tj->t", X, risk, X, optimize=True) - X @ gain).min()


def brute_force(gain, risk, pick):
    sets = np.array(list(itertools.combinations(range(len(gain)), pick)))
    low = np.inf
    for part in np.array_split(sets, 20):
        pairs = risk[part[:, :, None], part[:, None, :]].sum((1, 2))
        low = min(low, (RISK_WEIGHT * pairs - gain[part].sum(1)).min())
    return low, len(sets)


if __name__ == "__main__":
    rng = np.random.default_rng(0)
    gain, risk = made_up_market(20, rng)
    start = time.time()
    exact, count = brute_force(gain, risk, 10)
    print(f"20 assets, pick 10: {count:,} choices, brute force {exact:.4f} in {time.time() - start:.1f} s")
    start = time.time()
    runs = [anneal(gain, risk, 10, rng, steps=5000) for _ in range(20)]
    print(f"simulated annealing: exact optimum in {np.sum(np.array(runs) < exact + 1e-9)} of 20 runs,"
          f" {(time.time() - start) / 20:.2f} s per run, worst run {max(runs):.4f}")
    print(f"greedy {greedy(gain, risk, 10):.4f}, best of 5000 guesses {best_guess(gain, risk, 10, rng, 5000):.4f}")

    gain, risk = made_up_market(200, rng)
    start = time.time()
    runs = [anneal(gain, risk, 50, rng, steps=50000) for _ in range(10)]
    print(f"\n200 assets, pick 50: brute force is impossible")
    print(f"simulated annealing: best {min(runs):.4f}, worst {max(runs):.4f} of 10 runs,"
          f" {(time.time() - start) / 10:.2f} s per run")
    print(f"greedy {greedy(gain, risk, 50):.4f}, best of 20000 guesses {best_guess(gain, risk, 50, rng):.4f}")
    print("lower is better. No run proves that its answer is the optimum.")
