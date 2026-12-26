"""Optimization: a three-project choice as a QUBO, solved by listing every plan. Change the gains, the rule or P."""
from itertools import product

GAINS = {"A": 3, "B": 2, "C": 1}
PICK = 2


def energy(plan, penalty):
    gain = sum(g * x for g, x in zip(GAINS.values(), plan))
    return -gain + penalty * (sum(plan) - PICK) ** 2


def qubo_matrix(penalty):
    """The same energy as numbers on single choices and on pairs. A constant, penalty * PICK ** 2, is left out."""
    names = list(GAINS)
    single = {n: -GAINS[n] + penalty * (1 - 2 * PICK) for n in names}
    pairs = {(a, b): 2 * penalty for i, a in enumerate(names) for b in names[i + 1:]}
    return single, pairs


if __name__ == "__main__":
    plans = sorted(product((0, 1), repeat=len(GAINS)), key=lambda p: (sum(p), tuple(-x for x in p)))
    for penalty in (4, 0.5):
        print(f"P = {penalty}")
        for plan in plans:
            chosen = "".join(n for n, x in zip(GAINS, plan) if x) or "none"
            print(f"  {chosen:5s} energy {energy(plan, penalty):5.1f}")
        best = min(plans, key=lambda p: energy(p, penalty))
        print("  best:", "".join(n for n, x in zip(GAINS, best) if x), " QUBO numbers:", *qubo_matrix(penalty))
        single, pairs = qubo_matrix(penalty)
        for plan in plans:                       # the matrix form must agree with the energy
            x = dict(zip(GAINS, plan))
            value = sum(v * x[n] for n, v in single.items()) + sum(v * x[a] * x[b] for (a, b), v in pairs.items())
            assert abs(value + penalty * PICK ** 2 - energy(plan, penalty)) < 1e-9
