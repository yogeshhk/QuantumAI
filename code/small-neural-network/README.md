# Project: a two-qubit circuit as a small neural network

> Status: built: yes | measured: yes | runs on: noiseless simulator (PennyLane `default.qubit`), CPU

Does a small trainable quantum circuit classify better than a classical neural network with about the same number of
trained numbers? **On these two data sets, no.** It is level with the classical network on the moons data, and behind
it on every split of the breast-cancer data.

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

The demo runs one split. The benchmark trains every size and learning rate on ten splits of two data sets; allow
half an hour on a laptop. `quantum` is the author's environment. On a fresh machine, run
`conda env create -f environment.yml` and use `quantumai-small-network` in its place.

## Data
Both come with scikit-learn, so nothing is downloaded: generated moons, and the Wisconsin breast-cancer data reduced to
two features by PCA (a learning exercise, not a diagnostic tool).

## Evaluation
- Ten random splits: 80 rows to train on, 40 to choose the size and the learning rate, the rest to test on.
- Both networks get eight settings: four sizes times two learning rates. The test rows are used once, for the score.

## Results
Measured 2026-12-26 by `python -m small_network benchmark`, seeds 0 to 9, PennyLane 0.42.3, PyTorch 2.15.0.

| Data | Method | Trained numbers, median | Mean test accuracy | Spread (std) | Min to max | Mean difference from the classical network | Better / equal / worse |
|---|---|---|---|---|---|---|---|
| moons | Majority class |  | 0.500 | 0.000 | 0.500 to 0.500 | -0.451 | 0 / 0 / 10 |
| moons | Logistic regression | 3 | 0.868 | 0.016 | 0.838 to 0.895 | -0.083 | 0 / 0 / 10 |
| moons | Quantum circuit | 26 | 0.949 | 0.015 | 0.917 to 0.968 | -0.002 | 4 / 1 / 5 |
| moons | Classical network | 21 | 0.952 | 0.008 | 0.940 to 0.965 | +0.000 | 0 / 10 / 0 |
| breast_cancer | Majority class |  | 0.628 | 0.000 | 0.628 to 0.628 | -0.305 | 0 / 0 / 10 |
| breast_cancer | Logistic regression | 3 | 0.931 | 0.009 | 0.911 to 0.947 | -0.002 | 3 / 2 / 5 |
| breast_cancer | Quantum circuit | 23 | 0.910 | 0.013 | 0.893 to 0.933 | -0.023 | 0 / 0 / 10 |
| breast_cancer | Classical network | 13 | 0.933 | 0.009 | 0.913 to 0.944 | +0.000 | 0 / 10 / 0 |

- moons: training the chosen circuit once on a device would take 588,000 different circuits (median).
- breast_cancer: training the chosen circuit once on a device would take 516,000 different circuits (median).

What the table says:

- **Moons:** the circuit learns the curved boundary and beats the straight line on every split. The classical network
  does the same with a similar number of trained numbers, so the curve is not a quantum effect.
- **Breast cancer:** a straight line is already enough after PCA. The circuit is worse than the classical network on
  all ten splits, by about two points.
- **Cost:** on a device each trained angle needs two circuit runs per row and step, which gives the counts above.

## Limits
- Two qubits, simulated exactly on a laptop: no speed-up is possible at this size, and none is claimed.
- No gate errors and no shot noise.
- One circuit design was tried. The ten breast-cancer splits reuse the same rows, so the scores are not independent.
