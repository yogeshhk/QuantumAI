"""Variational Classifier. Train a small circuit, then count what the training would cost on hardware."""
import time

import numpy as onp
import pennylane as qml
from pennylane import numpy as np

LAYERS = 4
dev = qml.device("default.qubit", wires=2)


@qml.qnode(dev)
def circuit(w, x):                            # x has shape (points, 2)
    for layer in w:
        for q in (0, 1):
            qml.RY(np.pi * x[:, q] / 2, wires=q)     # encode the data again in each layer
            qml.Rot(layer[q, 0], layer[q, 1], layer[q, 2], wires=q)
        qml.CNOT(wires=[0, 1])
    return qml.expval(qml.PauliZ(0))


def score(params, x):
    w, scale, bias = params
    return scale * circuit(w, x) + bias


def loss(w, scale, bias, x, y):               # logistic loss
    return np.mean(np.log(1 + np.exp(-score((w, scale, bias), x) * y)))


def two_moons(n, noise, rng):
    t = rng.uniform(0, onp.pi, n)
    y = rng.choice([-1, 1], n)
    X = onp.where(y[:, None] == 1, onp.c_[onp.cos(t), onp.sin(t)],
                  onp.c_[1 - onp.cos(t), 0.5 - onp.sin(t)])
    return X + rng.normal(0, noise, X.shape), y


def train(X, y, steps=150, seed=0):
    rng = onp.random.default_rng(seed)
    params = (np.array(rng.normal(0, 0.3, (LAYERS, 2, 3)), requires_grad=True),
              np.array(2.0, requires_grad=True), np.array(0.0, requires_grad=True))
    opt = qml.AdamOptimizer(0.05)
    history = []
    for _ in range(steps):
        (*params, _, _), value = opt.step_and_cost(
            loss, *params, np.array(X, requires_grad=False), np.array(y, requires_grad=False))
        history.append(float(value))
    return params, history


if __name__ == "__main__":
    test_scores = []
    for seed in range(5):
        rng = onp.random.default_rng(seed)
        (X, y), (Xt, yt) = two_moons(80, 0.2, rng), two_moons(400, 0.2, rng)
        start = time.time()
        params, history = train(X, y, seed=seed)
        seconds = time.time() - start
        acc = onp.mean(onp.sign(score(params, Xt)) == yt)
        test_scores.append(acc)
        print(f"seed {seed}: loss {history[0]:.3f} to {history[-1]:.3f}, test accuracy {acc:.3f}, {seconds:.0f} s")
    print(f"mean test accuracy {onp.mean(test_scores):.3f}")
    weights = LAYERS * 2 * 3
    runs = 150 * 80 * (2 * weights + 1)       # steps x points x (two shifts per weight, one forward run)
    print("weights:", weights, " circuits for this training on hardware:", f"{runs:,}")
    print("at 1000 shots each:", f"{runs * 1000:,}", "shots")
