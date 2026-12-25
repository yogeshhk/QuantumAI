"""The portfolio problem as two QAOA variants. One qubit per asset; 1 means chosen."""

import numpy as np

from .qaoa import Arm, add_ring_mixer, add_x_mixer, all_bits, dicke, ring, x_mixer


def cost_matrix(problem):
    """Q such that x'Qx is the cost of every choice of exactly `pick` assets."""
    return problem.risk_aversion * problem.covariance / problem.pick**2 - np.diag(problem.mean) / problem.pick


def _costs(problem, bits):
    """Cost of every row that chooses exactly `pick` assets; infinity elsewhere."""
    feasible = bits.sum(axis=1) == problem.pick
    costs = np.full(len(bits), np.inf)
    costs[feasible] = problem.cost(np.array([np.flatnonzero(row) for row in bits[feasible]]))
    return costs, feasible


def constrained_arm(problem):
    """The start state and the mixer both keep the number of chosen assets, so every sample obeys the rule."""
    n = problem.assets
    bits = all_bits(n)
    bits = bits[bits.sum(axis=1) == problem.pick]
    costs, feasible = _costs(problem, bits)
    row_of = {tuple(row): number for number, row in enumerate(bits)}
    swaps = []
    for a, b in ring(n):
        left = np.flatnonzero((bits[:, a] == 1) & (bits[:, b] == 0))
        moved = bits[left].copy()
        moved[:, a], moved[:, b] = 0, 1
        swaps.append((left, np.array([row_of[tuple(row)] for row in moved])))

    def mixer(state, beta):
        c, s = np.cos(beta), -1j * np.sin(beta)
        state = state.copy()
        for left, right in swaps:
            a, b = state[left], state[right]
            state[left], state[right] = c * a + s * b, s * a + c * b
        return state

    return Arm(
        name="QAOA, constraint kept", bits=bits, quadratic=cost_matrix(problem), constant=0.0,
        costs=costs, feasible=feasible, start=np.full(len(bits), 1 / np.sqrt(len(bits))), mixer=mixer,
        circuit_start=lambda qc: dicke(qc, list(range(n)), problem.pick),
        circuit_mixer=lambda qc, beta: add_ring_mixer(qc, list(range(n)), beta),
    )


def penalty_arm(problem, factor):
    """The usual form: every bit string is allowed and a wrong number of assets costs extra."""
    n = problem.assets
    matrix = cost_matrix(problem)
    penalty = factor * np.abs(matrix).sum(axis=1).max()
    # penalty * (sum(x) - pick)^2, using x_i^2 = x_i
    quadratic = matrix + penalty * (np.ones((n, n)) - 2 * problem.pick * np.eye(n))
    bits = all_bits(n)
    costs, feasible = _costs(problem, bits)
    return Arm(
        name="QAOA, penalty", bits=bits, quadratic=quadratic, constant=penalty * problem.pick**2,
        costs=costs, feasible=feasible, start=np.full(2**n, 2 ** (-n / 2)), mixer=x_mixer,
        circuit_start=lambda qc: qc.h(range(n)), circuit_mixer=add_x_mixer,
    )
