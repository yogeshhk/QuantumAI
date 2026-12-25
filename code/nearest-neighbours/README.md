# Project: nearest neighbours with a quantum similarity

> Status: built: yes | measured: yes | runs on: noiseless simulator (exact outcome probabilities with sampled shots,
> checked against Qiskit Aer), CPU

Nearest neighbours labels a new row by a vote of the most similar known rows. Can a quantum circuit measure that
similarity, and is it worth it? **It can, but it gives exactly the answers of ordinary cosine similarity, and needs
about 100,000 or more measurements per new row to come close to them on iris.**

## How it works
Four numbers fit in the amplitudes of two qubits. Two circuits estimate the similarity of two rows (the squared
overlap of their states, called fidelity):

- **Overlap circuit**, two qubits: prepare one row, undo the other, count how often the result is 00.
- **Swap test**, five qubits: keep both rows side by side and measure one extra qubit.

For positive features the fidelity is the square of the cosine similarity. Squaring does not change the order, so with
unlimited measurements the neighbours are the same. The benchmark confirms this on every test row.

## What is in here
| Path | Holds |
|---|---|
| `config.yaml` | Every choice of a run, including the seeds |
| `neighbours/core.py` | Data, distances, both circuits, the shot noise, the vote, tuning |
| `neighbours/__main__.py` | The demo and the benchmark, which writes `results/` |
| `tests/` | Offline tests; one compares the shot noise with real Aer counts |

## Run it
From this folder:

```
conda run -n quantum python -m neighbours demo
conda run -n quantum python -m neighbours benchmark
conda run -n quantum python -m unittest discover -s tests -v
```

The benchmark took about 20 seconds on a laptop with other jobs running. `quantum` is the author's environment. On a
fresh machine, run `conda env create -f environment.yml` and use `quantumai-neighbours` in its place.

## Data
Both come with scikit-learn, so nothing is downloaded. 100 rows to train on, the rest to test on.

- **iris:** 150 flowers, 4 features, 3 kinds.
- **wine:** 178 wines, 13 features reduced to 4 by PCA, 3 growers.

## Evaluation
- Ten random splits. All methods see the same split.
- Each distance gets the same choices, made by five-fold cross-validation on the training rows: the number of
  neighbours and, for iris, whether to rescale the features. Wine is always rescaled, because PCA gives negative
  values, whose sign the circuit would ignore.
- The choice about rescaling was added after a first run. That run always rescaled, which had pulled cosine and the
  quantum method down to 0.810 on iris.
- Each noisy score is the average of ten fresh draws per split.

## Results
Measured 2026-12-25 by `python -m neighbours benchmark`, seeds 0 to 9, Qiskit 2.5.1, scikit-learn 1.9.1.

| Data | Method | Mean test accuracy | Spread (std) | Min to max | Difference from Euclidean | Measurements to classify one row |
|---|---|---|---|---|---|---|
| iris | Majority class | 0.320 | 0.000 | 0.320 to 0.320 | -0.630 |  |
| iris | Euclidean | 0.950 | 0.031 | 0.880 to 1.000 | +0.000 |  |
| iris | Cosine | 0.970 | 0.018 | 0.940 to 1.000 | +0.020 |  |
| iris | Quantum, exact | 0.970 | 0.018 | 0.940 to 1.000 | +0.020 |  |
| iris | Quantum, overlap, 10 shots | 0.644 | 0.080 | 0.506 to 0.750 | -0.306 | 1,000 |
| iris | Quantum, overlap, 100 shots | 0.842 | 0.076 | 0.720 to 0.956 | -0.108 | 10,000 |
| iris | Quantum, overlap, 1000 shots | 0.957 | 0.009 | 0.938 to 0.970 | +0.007 | 100,000 |
| iris | Quantum, overlap, 10000 shots | 0.966 | 0.013 | 0.938 to 0.988 | +0.016 | 1,000,000 |
| iris | Quantum, swap test, 10 shots | 0.515 | 0.104 | 0.358 to 0.650 | -0.435 | 1,000 |
| iris | Quantum, swap test, 100 shots | 0.790 | 0.081 | 0.674 to 0.926 | -0.160 | 10,000 |
| iris | Quantum, swap test, 1000 shots | 0.943 | 0.023 | 0.894 to 0.966 | -0.007 | 100,000 |
| iris | Quantum, swap test, 10000 shots | 0.966 | 0.012 | 0.946 to 0.988 | +0.016 | 1,000,000 |
| wine | Majority class | 0.397 | 0.000 | 0.397 to 0.397 | -0.549 |  |
| wine | Euclidean | 0.946 | 0.014 | 0.910 to 0.962 | +0.000 |  |
| wine | Cosine | 0.923 | 0.019 | 0.897 to 0.962 | -0.023 |  |
| wine | Quantum, exact | 0.923 | 0.019 | 0.897 to 0.962 | -0.023 |  |
| wine | Quantum, overlap, 10 shots | 0.676 | 0.130 | 0.397 to 0.879 | -0.270 | 1,000 |
| wine | Quantum, overlap, 100 shots | 0.907 | 0.013 | 0.886 to 0.931 | -0.039 | 10,000 |
| wine | Quantum, overlap, 1000 shots | 0.922 | 0.018 | 0.894 to 0.951 | -0.024 | 100,000 |
| wine | Quantum, overlap, 10000 shots | 0.922 | 0.016 | 0.899 to 0.951 | -0.025 | 1,000,000 |
| wine | Quantum, swap test, 10 shots | 0.536 | 0.151 | 0.267 to 0.840 | -0.410 | 1,000 |
| wine | Quantum, swap test, 100 shots | 0.887 | 0.037 | 0.796 to 0.931 | -0.059 | 10,000 |
| wine | Quantum, swap test, 1000 shots | 0.921 | 0.015 | 0.897 to 0.944 | -0.025 | 100,000 |
| wine | Quantum, swap test, 10000 shots | 0.923 | 0.017 | 0.896 to 0.954 | -0.023 | 1,000,000 |

- iris: splits on which the features were used as measured, without rescaling: Euclidean 4, Cosine 10, Quantum, exact 10 (of 10).
- iris: the exact quantum method and cosine give the same answer on 100.0% of test rows.
- wine: splits on which the features were used as measured, without rescaling: Euclidean 0, Cosine 0, Quantum, exact 0 (of 10).
- wine: the exact quantum method and cosine give the same answer on 100.0% of test rows.

What the table says:

- **The quantum similarity is cosine similarity.** It is ahead of Euclidean distance on iris and behind on wine, but
  so is plain cosine, which needs no circuit.
- **Few shots are not enough.** Many rows have nearly equal similarity, and shot noise shuffles their order.
- **The overlap circuit needs fewer qubits and is the more accurate of the two** at 10, 100 and 1,000 shots on iris
  and at 10 and 100 on wine. With more shots the two are level.

## Limits
- Every training row is compared one by one. No faster quantum search is built or claimed.
- Only measurement noise is included. Gate errors would add to it, and more so for the five-qubit circuit.
- The cost of loading each row into the circuit is not counted in the table.
- The splits reuse the same rows, so the ten scores are not independent. No significance test is claimed.
- The noisy runs keep the settings tuned without noise. A larger number of neighbours might resist noise better.
