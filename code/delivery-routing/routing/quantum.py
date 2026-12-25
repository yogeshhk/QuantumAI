"""The delivery round as two QAOA variants.

Qubit `position * stops + stop` is 1 when that stop is visited at that position. A valid round has exactly one stop
per position (the position rule) and every stop exactly once (the stop rule).
"""

import numpy as np

from .qaoa import Arm, add_ring_mixer, add_x_mixer, all_bits, dicke, ring, x_mixer


def time_matrix(problem):
    """Q such that x'Qx is the total minutes of a valid round."""
    n = problem.stops
    quadratic = np.zeros((n * n, n * n))
    for stop in range(n):
        first, last = stop, (n - 1) * n + stop
        quadratic[first, first] += problem.minutes[0, stop + 1]
        quadratic[last, last] += problem.minutes[stop + 1, 0]
        for position in range(n - 1):
            for after in range(n):
                if after != stop:
                    a, b = position * n + stop, (position + 1) * n + after
                    quadratic[a, b] += problem.minutes[stop + 1, after + 1] / 2
                    quadratic[b, a] += problem.minutes[stop + 1, after + 1] / 2
    return quadratic


def one_of(quadratic, group, penalty):
    """Add penalty * (sum of the group - 1)^2, without its constant."""
    for a in group:
        quadratic[a, a] -= penalty
        for b in group:
            if a != b:
                quadratic[a, b] += penalty


def _costs(problem, bits):
    n = problem.stops
    grid = bits.reshape(-1, n, n)
    feasible = np.all(grid.sum(axis=1) == 1, axis=1) & np.all(grid.sum(axis=2) == 1, axis=1)
    costs = np.full(len(bits), np.inf)
    costs[feasible] = problem.cost(grid[feasible].argmax(axis=2))
    return costs, feasible


def _with_penalty(problem, factor, position_rule):
    n = problem.stops
    quadratic = time_matrix(problem)
    penalty = factor * problem.minutes.max()
    for stop in range(n):
        one_of(quadratic, [position * n + stop for position in range(n)], penalty)
    if position_rule:
        for position in range(n):
            one_of(quadratic, [position * n + stop for stop in range(n)], penalty)
    return quadratic, penalty * n * (2 if position_rule else 1)


def constrained_arm(problem, factor):
    """The start state and the mixer keep one stop per position. The stop rule still needs a penalty."""
    n = problem.stops
    choices = np.stack(np.meshgrid(*[np.arange(n)] * n, indexing="ij"), axis=-1).reshape(-1, n)
    bits = np.eye(n, dtype=np.uint8)[choices].reshape(-1, n * n)
    costs, feasible = _costs(problem, bits)
    quadratic, constant = _with_penalty(problem, factor, position_rule=False)

    def mixer(state, beta):
        c, s = np.cos(beta), -1j * np.sin(beta)
        step = np.eye(n, dtype=complex)
        for a, b in ring(n):
            step[[a, b]] = c * step[a] + s * step[b], s * step[a] + c * step[b]
        state = state.reshape((n,) * n)
        for _ in range(n):  # each pass treats the first axis and moves it to the end
            state = np.tensordot(state, step, axes=(0, 1))
        return state.reshape(-1)

    positions = [list(range(position * n, (position + 1) * n)) for position in range(n)]

    def circuit_start(circuit):
        for qubits in positions:
            dicke(circuit, qubits, 1)

    def circuit_mixer(circuit, beta):
        for qubits in positions:
            add_ring_mixer(circuit, qubits, beta)

    return Arm(
        name="QAOA, position rule kept", bits=bits, quadratic=quadratic, constant=constant, costs=costs,
        feasible=feasible, start=np.full(len(bits), 1 / np.sqrt(len(bits))), mixer=mixer,
        circuit_start=circuit_start, circuit_mixer=circuit_mixer,
    )


def penalty_arm(problem, factor):
    """The usual form: every bit string is allowed and both rules are penalties."""
    qubits = problem.stops**2
    bits = all_bits(qubits)
    costs, feasible = _costs(problem, bits)
    quadratic, constant = _with_penalty(problem, factor, position_rule=True)
    return Arm(
        name="QAOA, penalties only", bits=bits, quadratic=quadratic, constant=constant, costs=costs,
        feasible=feasible, start=np.full(2**qubits, 2 ** (-qubits / 2)), mixer=x_mixer,
        circuit_start=lambda qc: qc.h(range(qubits)), circuit_mixer=add_x_mixer,
    )
