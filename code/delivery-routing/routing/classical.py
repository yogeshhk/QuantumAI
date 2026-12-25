"""Classical baselines: exact search and nearest neighbour improved by local moves."""

from itertools import permutations

import numpy as np


def exact(problem):
    """Score every order of the stops. Returns the best order, its minutes and the number of orders scored."""
    orders = np.array(list(permutations(range(problem.stops))))
    costs = problem.cost(orders)
    best = int(np.argmin(costs))
    return tuple(int(i) for i in orders[best]), float(costs[best]), len(orders)


def nearest_neighbour(problem):
    """Always drive to the closest stop that is left."""
    order, place, left = [], 0, set(range(problem.stops))
    while left:
        stop = min(left, key=lambda s: problem.minutes[place, s + 1])
        order.append(stop)
        left.remove(stop)
        place = stop + 1
    return order


def neighbours(order):
    """Orders made by moving one stop elsewhere or by reversing a stretch."""
    n = len(order)
    found = set()
    for i in range(n):
        rest = order[:i] + order[i + 1:]
        for j in range(n):
            found.add(tuple(rest[:j] + [order[i]] + rest[j:]))
        for j in range(i + 2, n + 1):
            found.add(tuple(order[:i] + order[i:j][::-1] + order[j:]))
    found.discard(tuple(order))
    return sorted(found)


def local_search(problem):
    """Nearest neighbour, then the best local move until none helps. Counts the orders scored."""
    order = nearest_neighbour(problem)
    current, scored = float(problem.cost(order)), 1
    while True:
        options = neighbours(order)
        costs = problem.cost(np.array(options))
        scored += len(options)
        if costs.min() >= current - 1e-12:
            return tuple(order), current, scored
        order = list(options[int(np.argmin(costs))])
        current = float(costs.min())
