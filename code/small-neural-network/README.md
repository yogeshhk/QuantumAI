# Project: a two-qubit circuit as a small neural network

> Status: built: yes | measured: no, pending | runs on: noiseless simulator (PennyLane `default.qubit`), CPU

Does a small trainable quantum circuit classify better than a classical neural network with about the same number of
trained numbers? **Pending: the full benchmark has not been run.**

## How it works
The circuit loads the two features again in every layer, turns each qubit by trained angles and joins the qubits with
one gate. A trained scale and shift turn the measured value into a score. Beside it, on the same rows:

- a classical network with one hidden layer, paired in size, with the same loss, optimiser, steps and number of
  settings to choose from;
- logistic regression, and always guessing the most common class.

## What is in here
| Path | Holds |
|---|---|
| `config.yaml` | Every choice of a run, including the seeds |
| `small_network/core.py` | Data, both networks, the shared training loop, tuning |
| `small_network/__main__.py` | The demo and the benchmark, which writes `results/` |
| `tests/` | Offline tests; one checks the circuit against Qiskit |

## Run it
From this folder:

```
conda run -n quantum python -m small_network demo
conda run -n quantum python -m small_network benchmark
conda run -n quantum python -m unittest discover -s tests -v
```

The demo runs one split. The benchmark trains every size and learning rate on ten splits of two data sets. `quantum` is
the author's environment. On a fresh machine, run `conda env create -f environment.yml` and use
`quantumai-small-network` in its place.

## Data
Both come with scikit-learn, so nothing is downloaded: generated moons, and the Wisconsin breast-cancer data reduced to
two features by PCA (a learning exercise, not a diagnostic tool).

## Results
Pending. Paste `results/summary.md` here after the benchmark; a test then checks that the two agree.

## Limits
- Two qubits, simulated exactly on a laptop: no speed-up is possible at this size, and none is claimed.
- No gate errors and no shot noise.
