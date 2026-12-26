"""What Can the Model Express? Repeating the encoding adds Fourier frequencies."""
import numpy as np
import pennylane as qml

dev = qml.device("default.qubit", wires=1)


@qml.qnode(dev)
def model(x, weights):
    qml.Rot(*weights[0], wires=0)
    for w in weights[1:]:
        qml.RX(x, wires=0)          # encode x again
        qml.Rot(*w, wires=0)        # trainable gate
    return qml.expval(qml.PauliZ(0))


def spectrum(repeats, seed=0, points=16):
    rng = np.random.default_rng(seed)
    weights = rng.uniform(0, 2 * np.pi, (repeats + 1, 3))
    xs = 2 * np.pi * np.arange(points) / points
    values = np.array([model(x, weights) for x in xs])
    return np.abs(np.fft.rfft(values)) / points


if __name__ == "__main__":
    for repeats in (1, 2, 3):
        print(repeats, "encodings, size of frequencies 0 to 5:",
              np.round(spectrum(repeats)[:6], 3))
