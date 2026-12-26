# Project: fraud screening with a quantum kernel

> Status: built: yes | measured: yes | runs on: noiseless simulator (PennyLane `default.qubit`), CPU

A payments team can check only 2 percent of the day's payments by hand. Does a five-qubit quantum kernel put more of
the fraud on that list than a classical model? **On this made-up data, no.** Computed exactly, it is level with the
ordinary RBF kernel. Read from 1000 measurements per kernel value, as a device would give it, it is far behind.

## How it works
1. Each payment has five columns: amount, hours from the usual time, distance from home, payments in the last hour and
   shop risk. They are standardised on the training rows.
2. A five-qubit circuit turns a payment into a quantum state. The kernel value of two payments is the squared overlap
   of their states.
3. An ordinary support vector machine (SVM) learns from the table of kernel values and scores new payments. The highest
   scores go to the reviewers.

Beside it: logistic regression, a random forest, an SVM with an RBF kernel, and random order. Two extra checks:

- **No entangling gates:** the same circuit without the gates that join the qubits. If it does as well, those gates are
  not what helps.
- **Finite shots:** each kernel value is estimated from 1000 measurements instead of computed exactly.

## What is in here
| Path | Holds |
|---|---|
| `config.yaml` | Every choice of a run, including the seeds |
| `fraud_screening/core.py` | Payments, the quantum kernel, the models, the two scores |
| `fraud_screening/__main__.py` | The demo and the benchmark, which writes `results/` |
| `tests/` | Offline tests; one checks the circuit against Qiskit |

## Run it
From this folder:

```
conda run -n quantum python -m fraud_screening demo
conda run -n quantum python -m fraud_screening benchmark
conda run -n quantum python -m unittest discover -s tests -v
```

The benchmark took about 10 minutes on a laptop with other jobs running. `quantum` is the author's environment. On a
fresh machine, run `conda env create -f environment.yml` and use `quantumai-fraud-screening` in its place.

## Data
The payments are **made up** by functions in `core.py`. No real customer data is used or copied. Fraud has two patterns:
one large, distant, oddly timed payment, or a burst of tiny payments that test a stolen card.

## Evaluation
- Ten sets of payments, one per seed. Training: 60 fraud and 240 normal payments, picked from past cases. Validation:
  2000 payments and test: 5000 payments, with 2 percent fraud.
- Every trained model gets 20 settings, chosen on the validation payments. The test payments are used once.
- **Average precision** scores the whole ranking; random order gives about the share of fraud, 0.02. **Fraud caught** is
  the share of all fraud among the 2 percent of payments that the team can check.

## Results
Measured 2026-12-26 by `python -m fraud_screening benchmark`, seeds 0 to 9, PennyLane 0.42.3, scikit-learn 1.9.1.

| Method | Average precision | Spread (std) | Fraud caught in the reviewed payments | Mean difference from RBF | Better / equal / worse than RBF |
|---|---|---|---|---|---|
| Random order | 0.022 | 0.002 | 1% | -0.587 | 0 / 0 / 10 |
| Logistic regression | 0.446 | 0.055 | 44% | -0.163 | 0 / 0 / 10 |
| Random forest | 0.522 | 0.037 | 51% | -0.087 | 0 / 0 / 10 |
| RBF kernel SVM | 0.609 | 0.038 | 57% | +0.000 | 0 / 10 / 0 |
| Quantum kernel SVM | 0.613 | 0.031 | 58% | +0.004 | 5 / 0 / 5 |
| Quantum kernel SVM, 1000 shots | 0.420 | 0.077 | 42% | -0.189 | 0 / 0 / 10 |
| Quantum kernel SVM, no entangling gates | 0.614 | 0.032 | 57% | +0.005 | 6 / 0 / 4 |

- Kernel values to measure for one training table: 44,850.
- Support vectors of the quantum model, median: 100. Each payment screened needs that many kernel values.
- At 100,000 payments a day that is 10,050,000 circuits, and 10,050,000,000 runs at 1000 shots each.

What the table says:

- **Curved boundaries matter.** Both kernels beat logistic regression on every set, because the fraud has two patterns.
- **The quantum kernel is a tie with RBF:** better on five sets and worse on five.
- **The entangling gates add nothing measurable.** Without them the kernel is a product of one-qubit terms, which a
  short classical formula gives.
- **Shots are the real obstacle.** The chosen input scale is small, so all overlaps are close together, and the noise
  of 1000 measurements hides the differences. On a device this would need many more shots per value.

## Limits
- Made-up payments. Real fraud changes over time and looks different; nothing here says how a model would do on it.
- Five qubits, simulated exactly on a laptop: no speed-up is possible at this size, and none is claimed.
- One circuit design. The finite-shot row keeps the settings that were tuned without noise, so tuning again with noise
  could recover part of the loss. There are no gate errors.
