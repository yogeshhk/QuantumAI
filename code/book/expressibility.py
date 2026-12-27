"""How Many States Can a Circuit Reach? Four one-qubit circuits, compared with states drawn at random.

The measure is the one of Sim, Johnson and Aspuru-Guzik (arXiv:1905.10876); the simulation is our own.
"""
import numpy as np

PAIRS, BINS = 5000, 75


def turn(rng, n):
    return rng.uniform(0, 2 * np.pi, n)            # n random angles


def rz(a, s):
    return s * np.exp(np.outer(a, [-0.5j, 0.5j]))


def rx(a, s):
    c, d = np.cos(a / 2)[:, None], np.sin(a / 2)[:, None]
    return c * s - 1j * d * s[:, ::-1]


def idle(rng, n):                                  # no gate: always |0>
    return np.tile([1 + 0j, 0], (n, 1))


def h_rz(rng, n):
    plus = np.full((n, 2), 1 / np.sqrt(2), complex)
    return rz(turn(rng, n), plus)


def h_rz_rx(rng, n):
    return rx(turn(rng, n), h_rz(rng, n))


def random_states(rng, n):                         # every direction equally likely
    v = rng.normal(size=(n, 2)) + 1j * rng.normal(size=(n, 2))
    return v / np.linalg.norm(v, axis=1, keepdims=True)


CIRCUITS = {"idle": idle, "H, RZ": h_rz, "H, RZ, RX": h_rz_rx, "random": random_states}


def divergence(circuit, bins=BINS, seed=0):
    """Distance of the circuit's overlaps from those of random states; 0 means no difference."""
    rng = np.random.default_rng(seed)
    a, b = circuit(rng, PAIRS), circuit(rng, PAIRS)
    overlap = np.abs(np.sum(a.conj() * b, axis=1)) ** 2
    share = np.histogram(overlap.clip(0, 1), bins=bins, range=(0, 1))[0] / PAIRS
    share = share[share > 0]
    return np.sum(share * np.log(share * bins))    # one qubit: random states fill all bins equally


def bloch(states):
    """The point of each state on the sphere: x, y, z."""
    cross = states[:, 0].conj() * states[:, 1]
    return np.stack([2 * cross.real, 2 * cross.imag, np.abs(states[:, 0]) ** 2 - np.abs(states[:, 1]) ** 2], axis=1)


if __name__ == "__main__":
    print("circuit      divergence   lowest and highest of 20 seeds")
    for name, circuit in CIRCUITS.items():
        many = [divergence(circuit, seed=s) for s in range(20)]
        print(f"{name:<11}  {divergence(circuit):.3f}        {min(many):.3f} to {max(many):.3f}")
    print("idle circuit with 20, 75, 200 bins:", *(f"{divergence(idle, b):.2f}" for b in (20, 75, 200)))
    print("ln(bins):                          ", *(f"{np.log(b):.2f}" for b in (20, 75, 200)))
