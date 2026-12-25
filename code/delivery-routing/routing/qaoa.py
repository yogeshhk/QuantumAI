"""Small QAOA engine for problems written as x'Qx + constant over bits.

The angles are tuned on an exact, noiseless state computed with NumPy. The tuned circuit is then built in Qiskit and
sampled on the Aer simulator. Qubit i is bit i of a state number. The same file is kept in portfolio-optimisation and
delivery-routing, so that each folder stands alone; change both together.
"""

import time
from dataclasses import dataclass
from typing import Callable

import numpy as np
from qiskit import QuantumCircuit, transpile
from qiskit.circuit.library import RYGate, XXPlusYYGate
from qiskit_aer import AerSimulator
from scipy.optimize import minimize

TOL = 1e-9
BASIS = ["cx", "rz", "sx", "x"]


@dataclass
class Arm:
    """One QAOA variant on one instance. Arrays hold one entry per state of its search space."""

    name: str
    bits: np.ndarray  # (states, qubits), entries 0 or 1
    quadratic: np.ndarray  # symmetric Q; the diagonal holds the linear terms
    constant: float
    costs: np.ndarray  # cost in the original problem; only meaningful where feasible
    feasible: np.ndarray  # True where the state obeys every constraint
    start: np.ndarray  # starting amplitudes
    mixer: Callable  # (state, beta) -> state
    circuit_start: Callable  # adds the state preparation to a circuit
    circuit_mixer: Callable  # (circuit, beta) adds the mixer to a circuit

    def __post_init__(self):
        self.energies = quadratic_values(self.quadratic, self.constant, self.bits)
        # Spread of the energy in the start state. Shots of the start state would estimate it on a device.
        weights = np.abs(self.start) ** 2
        mean = weights @ self.energies
        self.scale = float(np.sqrt(weights @ (self.energies - mean) ** 2)) or 1.0

    @property
    def qubits(self):
        return self.bits.shape[1]

    def ground_state_is_optimal(self):
        """True if the lowest energy is a feasible state with the best cost, so that the penalty is strong enough."""
        lowest = np.flatnonzero(self.energies <= self.energies.min() + TOL)
        best = self.costs[self.feasible].min()
        return bool(np.all(self.feasible[lowest]) and np.all(self.costs[lowest] <= best + TOL))


def quadratic_values(quadratic, constant, bits):
    bits = bits.astype(float)
    return np.einsum("si,si->s", bits @ quadratic, bits) + constant


def all_bits(qubits):
    """Every bit string, row number = state number."""
    return ((np.arange(2**qubits)[:, None] >> np.arange(qubits)) & 1).astype(np.uint8)


# ---- exact simulation in NumPy ----

def x_mixer(state, beta):
    """exp(-i beta X) on every qubit of a full state."""
    one = np.array([[np.cos(beta), -1j * np.sin(beta)], [-1j * np.sin(beta), np.cos(beta)]])
    left = int(np.log2(state.size))
    while left:  # up to four qubits at a time; each pass moves the lowest qubits to the top
        group = min(4, left)
        block = one
        for _ in range(group - 1):
            block = np.kron(block, one)
        state = (state.reshape(-1, 2**group) @ block).T.reshape(-1)
        left -= group
    return state


def ring(n):
    """Edges of a ring of n positions, in the order in which the mixer is applied."""
    if n < 3:
        raise ValueError("the ring mixer needs at least 3 positions")
    return [(i, (i + 1) % n) for i in range(n)]


def evolve(arm, params):
    gammas, betas = np.split(np.asarray(params, dtype=float), 2)
    state = arm.start.astype(complex)
    for gamma, beta in zip(gammas, betas):
        state = state * np.exp(-1j * gamma / arm.scale * arm.energies)
        state = arm.mixer(state, beta)
    return state


def probabilities(arm, params):
    return np.abs(evolve(arm, params)) ** 2


def optimise(arm, layers, rng, restarts, maxiter, previous=None):
    """Lowest average energy over a ramp start, random starts and, if given, the solution with one layer less."""
    calls = 0

    def objective(params):
        nonlocal calls
        calls += 1
        return float(probabilities(arm, params) @ arm.energies) / arm.scale

    steps = (np.arange(layers) + 0.5) / layers
    starts = [np.concatenate([0.7 * steps, -0.7 * (1 - steps)])]
    for _ in range(restarts - 1):
        starts.append(np.concatenate([rng.uniform(0, 1.5, layers), rng.uniform(-1, 0, layers)]))
    if previous is not None:
        gammas, betas = np.split(previous, 2)
        starts.append(np.concatenate([gammas, [0.0], betas, [0.0]]))
    best = None
    for start in starts:
        found = minimize(objective, start, method="COBYLA", options={"maxiter": maxiter, "rhobeg": 0.2})
        for params in (start, found.x):
            value = objective(params)
            if best is None or value < best[0]:
                best = (value, np.array(params))
    return best[1], calls


# ---- the same circuit in Qiskit ----

def dicke(circuit, qubits, ones):
    """Equal mix of every state with `ones` ones, by the split-and-cyclic-shift construction."""
    n = len(qubits)
    for q in qubits[n - ones:]:
        circuit.x(q)
    for m in range(n, 1, -1):
        last = qubits[m - 1]
        for step in range(1, min(ones, m - 1) + 1):
            target = qubits[m - 1 - step]
            angle = 2 * np.arccos(np.sqrt(step / m))
            controls = [last] if step == 1 else [last, qubits[m - step]]
            circuit.cx(target, last)
            circuit.append(RYGate(angle).control(len(controls), annotated=False), controls + [target])
            circuit.cx(target, last)


def add_ring_mixer(circuit, qubits, beta):
    for a, b in ring(len(qubits)):
        circuit.append(XXPlusYYGate(2 * beta), [qubits[a], qubits[b]])


def add_x_mixer(circuit, beta):
    circuit.rx(2 * beta, range(circuit.num_qubits))


def add_phase(circuit, quadratic, gamma):
    """exp(-i gamma x'Qx), up to a global phase, with x = (1 - Z) / 2."""
    n = len(quadratic)
    linear = np.diag(quadratic).copy()
    for i in range(n):
        for j in range(i + 1, n):
            weight = 2 * quadratic[i, j]
            if abs(weight) > 1e-14:
                circuit.rzz(gamma * weight / 2, i, j)
                linear[i] += weight / 2
                linear[j] += weight / 2
    for i in range(n):
        circuit.rz(-gamma * linear[i], i)


def build_circuit(arm, params):
    gammas, betas = np.split(np.asarray(params, dtype=float), 2)
    circuit = QuantumCircuit(arm.qubits)
    arm.circuit_start(circuit)
    for gamma, beta in zip(gammas, betas):
        add_phase(circuit, arm.quadratic, gamma / arm.scale)
        arm.circuit_mixer(circuit, beta)
    return circuit


def gate_counts(circuit):
    """Two-qubit gates and depth in a common basis, every qubit connected to every other."""
    basic = transpile(circuit, basis_gates=BASIS, optimization_level=1, seed_transpiler=0)
    return basic.count_ops().get("cx", 0), basic.depth()


def sample_circuit(circuit, shots, seed):
    """Measured state numbers and how often each appeared, from Aer."""
    simulator = AerSimulator(method="statevector", seed_simulator=seed)
    measured = circuit.copy()
    measured.measure_all()
    job = simulator.run(transpile(measured, simulator, optimization_level=1, seed_transpiler=0), shots=shots)
    return {int(key, 2): count for key, count in job.result().get_counts().items()}


# ---- scoring ----

def samples_for_99(p):
    """Independent samples needed for a 99 percent chance of at least one success."""
    if p <= 0:
        return float("inf")
    if p >= 1:
        return 1
    return int(np.ceil(np.log(0.01) / np.log1p(-p)))


def score(probs, costs, feasible):
    """Exact figures of merit of a distribution. The gap is 0 at the best feasible cost and 1 at the worst."""
    best, worst = costs[feasible].min(), costs[feasible].max()
    p_feasible = float(probs[feasible].sum())
    p_optimal = float(probs[feasible & (costs <= best + TOL)].sum())
    mean = float(probs[feasible] @ costs[feasible]) / p_feasible
    return {
        "p_feasible": p_feasible,
        "p_optimal": p_optimal,
        "mean_gap": (mean - best) / (worst - best),
        "samples_99": samples_for_99(p_optimal),
    }


def run_arm(arm, config, seed):
    """Tune and sample one arm at every depth. Returns one row per depth and the tuned angles."""
    rng = np.random.default_rng([seed, arm.qubits])
    best = arm.costs[arm.feasible].min()
    number = {int(value): row for row, value in enumerate(arm.bits.astype(np.int64) @ (1 << np.arange(arm.qubits)))}
    rows, angles, previous = [], {}, None
    evaluations, seconds = 0, 0.0  # running totals: each depth starts from the result of the one before
    for layers in range(1, config["layers"] + 1):
        began = time.perf_counter()
        previous, calls = optimise(arm, layers, rng, config["restarts"], config["maxiter"], previous)
        evaluations += calls
        seconds += time.perf_counter() - began
        angles[layers] = previous
        probs = probabilities(arm, previous)
        if arm.qubits <= config["max_circuit_qubits"]:
            counts = sample_circuit(build_circuit(arm, previous), config["shots"], seed)
            seen, sampled_on = [number[state] for state in counts if state in number], "aer"
        else:
            seen, sampled_on = np.flatnonzero(rng.multinomial(config["shots"], probs / probs.sum())), "numpy"
        costs = [arm.costs[row] for row in seen if arm.feasible[row]]
        rows.append({
            "method": arm.name, "layers": layers, "qubits": arm.qubits, **score(probs, arm.costs, arm.feasible),
            "found_optimum": bool(costs and min(costs) <= best + TOL), "evaluations": evaluations, "seconds": seconds,
            "sampled_on": sampled_on, "penalty_ok": arm.ground_state_is_optimal(),
        })
    return rows, angles
