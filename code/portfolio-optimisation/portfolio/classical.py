"""Classical baselines: exact search and a greedy start improved by swaps."""

from itertools import combinations

import numpy as np


def exact(problem):
    """Score every allowed portfolio. Returns the best choice, its cost and the number of portfolios scored."""
    choices = np.array(list(combinations(range(problem.assets), problem.pick)))
    costs = problem.cost(choices)
    best = int(np.argmin(costs))
    return tuple(int(i) for i in choices[best]), float(costs[best]), len(choices)


def local_search(problem):
    """Add the best asset until full, then take the best single swap until none helps. Counts the scores used."""
    scored = 0
    chosen = []
    while len(chosen) < problem.pick:
        options = [chosen + [i] for i in range(problem.assets) if i not in chosen]
        costs = problem.cost(np.array(options))
        scored += len(options)
        chosen = options[int(np.argmin(costs))]
        current = float(costs.min())
    while True:
        outside = [i for i in range(problem.assets) if i not in chosen]
        options = [[i for i in chosen if i != old] + [new] for old in chosen for new in outside]
        costs = problem.cost(np.array(options))
        scored += len(options)
        if costs.min() >= current - 1e-12:
            return tuple(sorted(chosen)), current, scored
        chosen = options[int(np.argmin(costs))]
        current = float(costs.min())
