"""Hybrid Network. A PennyLane circuit as one layer of a PyTorch network, against two classical twins.

Data: the breast cancer table that ships with scikit-learn. Every network gets the same splits, optimizer and epochs.
"""
import time

import numpy as np
import pennylane as qml
import torch
from sklearn.datasets import load_breast_cancer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

torch.set_num_threads(4)
QUBITS, LAYERS = 4, 2
SPLITS, EPOCHS = 10, 40

dev = qml.device("default.qubit", wires=QUBITS)


@qml.qnode(dev, interface="torch", diff_method="backprop")
def circuit(inputs, weights):                       # the name "inputs" is required
    qml.AngleEmbedding(np.pi * inputs, wires=range(QUBITS), rotation="Y")
    qml.StronglyEntanglingLayers(weights, wires=range(QUBITS))
    return [qml.expval(qml.PauliZ(q)) for q in range(QUBITS)]


def middle_layer(kind):
    if kind == "hybrid, quantum layer":
        return [qml.qnn.TorchLayer(circuit, {"weights": (LAYERS, QUBITS, 3)})]
    if kind == "classical twin":
        return [torch.nn.Linear(QUBITS, QUBITS), torch.nn.Tanh()]
    return []                                       # the layer is removed


def build(kind):
    return torch.nn.Sequential(torch.nn.Linear(30, QUBITS), torch.nn.Tanh(),
                               *middle_layer(kind), torch.nn.Linear(QUBITS, 1))


def train(model, X, y, seed):
    torch.manual_seed(seed + 1000)
    opt = torch.optim.Adam(model.parameters(), lr=0.01)
    loss_fn = torch.nn.BCEWithLogitsLoss()
    for _ in range(EPOCHS):
        for batch in torch.randperm(len(X)).split(32):
            opt.zero_grad()
            loss = loss_fn(model(X[batch]).squeeze(1), y[batch])
            loss.backward()                         # gradients flow through the circuit too
            opt.step()
    return model


if __name__ == "__main__":
    X, y = load_breast_cancer(return_X_y=True)
    kinds = ("hybrid, quantum layer", "classical twin", "middle layer removed")
    scores = {k: [] for k in kinds + ("logistic regression",)}
    seconds = {k: [] for k in kinds}
    for seed in range(SPLITS):
        Xa, Xb, ya, yb = train_test_split(X, y, train_size=200, stratify=y, random_state=seed)
        scale = StandardScaler().fit(Xa)
        Xa, Xb = scale.transform(Xa), scale.transform(Xb)
        scores["logistic regression"].append(LogisticRegression(max_iter=5000).fit(Xa, ya).score(Xb, yb))
        Ta, Tb = torch.tensor(Xa, dtype=torch.float32), torch.tensor(Xb, dtype=torch.float32)
        La = torch.tensor(ya, dtype=torch.float32)
        for kind in kinds:
            torch.manual_seed(seed)
            model = build(kind)
            start = time.time()
            train(model, Ta, La, seed)
            seconds[kind].append(time.time() - start)
            with torch.no_grad():
                guess = (model(Tb).squeeze(1) > 0).numpy()
            scores[kind].append(np.mean(guess == yb))
    print(f"200 training rows, {len(Xb)} test rows, {SPLITS} splits, {EPOCHS} epochs")
    for kind, s in scores.items():
        extra = ""
        if kind in seconds:
            n = sum(p.numel() for p in build(kind).parameters())
            extra = f"  weights {n:4d}  training time {np.mean(seconds[kind]):.2f} s"
        print(f"{kind:24s} test accuracy {np.mean(s):.3f} ({np.std(s):.3f}){extra}")
    gap = np.array(scores["hybrid, quantum layer"]) - np.array(scores["classical twin"])
    print(f"hybrid minus twin: {gap.mean():+.3f}, better in {np.sum(gap > 0)}, equal in {np.sum(gap == 0)} of {SPLITS}")
    steps = EPOCHS * int(np.ceil(200 / 32))
    per_row = 2 * (LAYERS * QUBITS * 3 + QUBITS) + 1    # weights, and inputs so that earlier layers can learn
    print(f"optimizer steps {steps}; circuits per row on hardware {per_row}; in total {EPOCHS * 200 * per_row:,}")
