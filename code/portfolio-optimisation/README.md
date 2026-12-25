# Project: portfolio optimisation on simulated markets

> Status: built: yes | measured: yes | runs on: noiseless simulator (NumPy state and Qiskit Aer)

Which k of n assets give the best balance of risk and return, and does a small quantum circuit (QAOA) help to find
them? **On these instances, no: exact search and local search find the optimum every time, in under a millisecond
(median).**

This is not financial advice. Every market here is made up; no real prices or companies are used.

## The problem
Choose exactly `k` of `n` assets with equal weights and minimise

`risk_aversion x variance - mean return`

Mean and covariance are estimated from 504 simulated days of a three-factor model (`portfolio/data.py`).

## What is in here
| Path | Holds |
|---|---|
| `config.yaml` | Every choice of a run, including the seeds |
| `portfolio/data.py` | The simulated market |
| `portfolio/classical.py` | Exact search, and a greedy start improved by swaps |
| `portfolio/quantum.py` | The problem as two QAOA variants |
| `portfolio/qaoa.py` | The QAOA engine: tuning, circuits, sampling, scores |
| `portfolio/benchmark.py` | Runs everything and writes `results/` |
| `tests/` | Offline tests |

## Run it
From this folder:

```
conda run -n quantum python -m portfolio demo
conda run -n quantum python -m portfolio benchmark
conda run -n quantum python -m unittest discover -s tests -v
```

The benchmark took about 5 minutes on a 12-thread laptop with another job running.

`quantum` is the author's environment. On a fresh machine, create one from this folder and use its name in place of
`quantum` above:

```
conda env create -f environment.yml
conda run -n quantumai-portfolio python -m portfolio demo
```

A rebuilt environment gets the same conclusions, but the tuned figures (evaluations, and some last digits
and counts) can differ from the table below. The published run used NumPy and SciPy from conda-forge with MKL;
this file installs the PyPI builds, and the optimiser's path depends on those libraries.

## The two quantum variants
One qubit per asset; 1 means chosen.

- **Constraint kept:** the circuit starts in an equal mix of all choices of exactly `k` assets, and its mixer only
  swaps a chosen asset with one that is not chosen. Every sample obeys the rule.
- **Penalty:** the usual form. Any bit string can appear, and a wrong number of assets costs extra. The penalty size
  is picked on five separate markets (`results/tuning.csv`).

The angles are tuned with COBYLA on the exact average energy, then the circuit is sampled on Aer. A test checks that
the Qiskit circuit and the NumPy state give the same probabilities.

## Results
Measured 2026-12-25 by `python -m portfolio benchmark`: ten markets per size (seeds 0 to 9), Qiskit 2.5.1, Aer 0.17.2,
64 samples per circuit. The columns:

- **Mean gap:** average cost of the allowed samples; 0 is the best portfolio and 1 the worst.
- **Samples for 99%:** independent samples needed for a 99 percent chance of seeing the optimum (median).
- **Evaluations:** portfolios scored by a classical method, samples drawn at random, or circuit settings tried while
  tuning QAOA up to that depth (median). On a device each setting would itself need many shots.

| Size | Method | Layers | Obeys the rule | Chance of the optimum per sample (min to max) | Mean gap | Samples for 99% | Optimum found (64 shots) | Evaluations |
|---|---|---|---|---|---|---|---|---|
| 8 choose 3 | Exact search |  |  |  |  |  | 10 of 10 | 56 |
| 8 choose 3 | Local search |  |  |  | 0.000 |  | 10 of 10 | 36 |
| 8 choose 3 | Random allowed choice |  | 1.00 | 0.0179 (0.0179 to 0.0179) | 0.483 | 256 | 6 of 10 | 64 |
| 8 choose 3 | QAOA, constraint kept | 1 | 1.00 | 0.0837 (0.0392 to 0.2131) | 0.244 | 70 | 10 of 10 | 203 |
| 8 choose 3 | QAOA, constraint kept | 2 | 1.00 | 0.1170 (0.0344 to 0.2816) | 0.199 | 57 | 10 of 10 | 1064 |
| 8 choose 3 | QAOA, constraint kept | 3 | 1.00 | 0.1523 (0.0283 to 0.2943) | 0.169 | 26 | 10 of 10 | 1976 |
| 8 choose 3 | QAOA, penalty | 1 | 0.55 | 0.0129 (0.0117 to 0.0144) | 0.449 | 354 | 4 of 10 | 394 |
| 8 choose 3 | QAOA, penalty | 2 | 0.57 | 0.0224 (0.0148 to 0.0332) | 0.382 | 200 | 8 of 10 | 1201 |
| 8 choose 3 | QAOA, penalty | 3 | 0.61 | 0.0315 (0.0242 to 0.0491) | 0.340 | 152 | 10 of 10 | 2113 |
| 10 choose 4 | Exact search |  |  |  |  |  | 10 of 10 | 210 |
| 10 choose 4 | Local search |  |  |  | 0.000 |  | 10 of 10 | 58 |
| 10 choose 4 | Random allowed choice |  | 1.00 | 0.0048 (0.0048 to 0.0048) | 0.488 | 965 | 4 of 10 | 64 |
| 10 choose 4 | QAOA, constraint kept | 1 | 1.00 | 0.0292 (0.0132 to 0.0479) | 0.291 | 148 | 8 of 10 | 218 |
| 10 choose 4 | QAOA, constraint kept | 2 | 1.00 | 0.0461 (0.0013 to 0.1022) | 0.240 | 123 | 8 of 10 | 1128 |
| 10 choose 4 | QAOA, constraint kept | 3 | 1.00 | 0.0701 (0.0061 to 0.1490) | 0.207 | 71 | 9 of 10 | 2040 |
| 10 choose 4 | QAOA, penalty | 1 | 0.52 | 0.0032 (0.0026 to 0.0038) | 0.463 | 1441 | 1 of 10 | 516 |
| 10 choose 4 | QAOA, penalty | 2 | 0.53 | 0.0058 (0.0031 to 0.0112) | 0.409 | 836 | 2 of 10 | 1306 |
| 10 choose 4 | QAOA, penalty | 3 | 0.57 | 0.0076 (0.0045 to 0.0143) | 0.385 | 624 | 3 of 10 | 2218 |
| 12 choose 5 | Exact search |  |  |  |  |  | 10 of 10 | 792 |
| 12 choose 5 | Local search |  |  |  | 0.000 |  | 10 of 10 | 85 |
| 12 choose 5 | Random allowed choice |  | 1.00 | 0.0013 (0.0013 to 0.0013) | 0.483 | 3645 | 1 of 10 | 64 |
| 12 choose 5 | QAOA, constraint kept | 1 | 1.00 | 0.0217 (0.0005 to 0.0756) | 0.251 | 290 | 5 of 10 | 228 |
| 12 choose 5 | QAOA, constraint kept | 2 | 1.00 | 0.0381 (0.0000 to 0.1956) | 0.211 | 208 | 7 of 10 | 1136 |
| 12 choose 5 | QAOA, constraint kept | 3 | 1.00 | 0.0498 (0.0003 to 0.2261) | 0.179 | 166 | 6 of 10 | 2048 |
| 12 choose 5 | QAOA, penalty | 1 | 0.51 | 0.0009 (0.0007 to 0.0010) | 0.460 | 5248 | 0 of 10 | 655 |
| 12 choose 5 | QAOA, penalty | 2 | 0.52 | 0.0018 (0.0009 to 0.0026) | 0.410 | 2769 | 2 of 10 | 1460 |
| 12 choose 5 | QAOA, penalty | 3 | 0.52 | 0.0029 (0.0012 to 0.0068) | 0.372 | 1529 | 3 of 10 | 2372 |

What the table says:

- **The classical baselines win.** At 12 choose 5, local search finds the optimum on all ten markets with a median of
  85 portfolios scored. QAOA with three layers finds it on six of ten with 64 samples, after trying about 2,000
  circuit settings, more than the 792 portfolios that exist.
- **Keeping the constraint in the circuit helps.** It beats the penalty form on average at every size and depth, and
  almost half of the penalty samples break the rule at the largest size.
- **The tuned circuit does learn something.** With the constraint kept, its average chance of the optimum is above
  that of a random allowed choice at every size and depth.
- **It is not reliable.** On one 12-asset market the circuit is worse than a random choice at every depth. Tuning
  lowers the average cost, which does not have to raise the chance of the single best portfolio.

The constraint has a price in gates: at 12 choose 5 and three layers, 850 two-qubit gates against 396 for the penalty
form, if every qubit can reach every other (`results/gates.csv`).

## Limits
- The sizes are tiny and can be solved by listing every portfolio. Nothing here says how the methods compare at sizes
  where that is impossible.
- The simulator has no noise, and the tuning sees exact averages. Both favour the quantum side; hundreds of two-qubit
  gates on a present device would add errors.
- The penalty was tuned at 10 choose 4 only. It is too weak on one of the ten markets at 12 choose 5, where the lowest
  energy is not the best allowed portfolio (`penalty_ok` in `results/results.csv`).
- The "optimum" is the best choice for the estimated mean and covariance, not for the true ones behind the simulation.
  There are no trading costs, no unequal weights and no test on later days.
- The times in `results/results.csv` are for simulation on a busy laptop. They say nothing about quantum hardware.
