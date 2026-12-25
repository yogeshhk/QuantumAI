# Project: delivery routing on simulated stops

> Status: built: yes | measured: yes | runs on: noiseless simulator (NumPy state and Qiskit Aer)

What is the quickest round for one van that leaves the depot, visits every stop once and returns, and does a small
quantum circuit (QAOA) help to find it? **On these instances, no: listing every round is exact and takes a fraction of
a millisecond (median), and from 4 stops on the tuned circuit is on average worse than drawing valid rounds at
random.**

## The problem
The depot and the stops are random points in a 10 km square. Travel time follows the straight-line distance at 25 km
per hour, plus up to 30 percent traffic that differs by direction (`routing/data.py`). Minimise the total minutes.
This is the travelling salesman problem with one-way times. No real addresses or roads are used.

## What is in here
| Path | Holds |
|---|---|
| `config.yaml` | Every choice of a run, including the seeds |
| `routing/data.py` | The simulated delivery area |
| `routing/classical.py` | Exact search, and nearest neighbour improved by local moves |
| `routing/quantum.py` | The problem as two QAOA variants |
| `routing/qaoa.py` | The QAOA engine: tuning, circuits, sampling, scores |
| `routing/benchmark.py` | Runs everything and writes `results/` |
| `tests/` | Offline tests |

## Run it
From this folder:

```
conda run -n quantum python -m routing demo
conda run -n quantum python -m routing benchmark
conda run -n quantum python -m unittest discover -s tests -v
```

The benchmark took about 12 minutes on a 12-thread laptop with other work running.

`quantum` is the author's environment. On a fresh machine, create one from this folder and use its name in place of
`quantum` above:

```
conda env create -f environment.yml
conda run -n quantumai-routing python -m routing demo
```

A rebuilt environment gets the same conclusions, but the tuned figures (evaluations, and some last digits
and counts) can differ from the table below. The published run used NumPy and SciPy from conda-forge with MKL;
this file installs the PyPI builds, and the optimiser's path depends on those libraries.

## The two quantum variants
One qubit for each pair of position and stop, so `n` stops need `n x n` qubits. A valid round has one stop per
position (the position rule) and every stop once (the stop rule).

- **Position rule kept:** the circuit starts with one stop in every position and its mixer keeps it that way. The stop
  rule is still a penalty, so a sample can visit a stop twice and miss another.
- **Penalties only:** the usual form. Any bit string can appear and both rules are penalties.

The penalty size is picked for each variant on three separate areas (`results/tuning.csv`). The angles are tuned with
COBYLA on the exact average energy, then the circuit is sampled on Aer. A test checks that the Qiskit circuit and the
NumPy state give the same probabilities.

## Results
Measured 2026-12-25 by `python -m routing benchmark`: ten areas per size (seeds 0 to 9), Qiskit 2.5.1, Aer 0.17.2,
64 samples per circuit. The columns:

- **Mean gap:** average minutes of the valid samples; 0 is the best round and 1 the worst.
- **Samples for 99%:** independent samples needed for a 99 percent chance of seeing the optimum (median).
- **Evaluations:** rounds scored by a classical method (repeats included), samples drawn at random, or circuit
  settings tried while tuning QAOA up to that depth (median). On a device each setting would itself need many shots.

| Stops | Method | Layers | Valid rounds | Chance of the optimum per sample (min to max) | Mean gap | Samples for 99% | Optimum found (64 shots) | Evaluations |
|---|---|---|---|---|---|---|---|---|
| 3 | Exact search |  |  |  |  |  | 10 of 10 | 6 |
| 3 | Local search |  |  |  | 0.000 |  | 10 of 10 | 8 |
| 3 | Random valid round |  | 1.00 | 0.1667 (0.1667 to 0.1667) | 0.437 | 26 | 10 of 10 | 64 |
| 3 | QAOA, position rule kept | 1 | 0.64 | 0.1087 (0.1071 to 0.1104) | 0.429 | 41 | 10 of 10 | 346 |
| 3 | QAOA, position rule kept | 2 | 0.97 | 0.1649 (0.1607 to 0.1695) | 0.430 | 26 | 10 of 10 | 1240 |
| 3 | QAOA, position rule kept | 3 | 0.97 | 0.1658 (0.1614 to 0.1693) | 0.430 | 26 | 10 of 10 | 2152 |
| 3 | QAOA, penalties only | 1 | 0.12 | 0.0206 (0.0202 to 0.0212) | 0.434 | 222 | 6 of 10 | 335 |
| 3 | QAOA, penalties only | 2 | 0.24 | 0.0411 (0.0351 to 0.0490) | 0.431 | 107 | 10 of 10 | 1121 |
| 3 | QAOA, penalties only | 3 | 0.35 | 0.0596 (0.0511 to 0.0760) | 0.430 | 78 | 10 of 10 | 2033 |
| 4 | Exact search |  |  |  |  |  | 10 of 10 | 24 |
| 4 | Local search |  |  |  | 0.010 |  | 9 of 10 | 25 |
| 4 | Random valid round |  | 1.00 | 0.0417 (0.0417 to 0.0417) | 0.493 | 109 | 8 of 10 | 64 |
| 4 | QAOA, position rule kept | 1 | 0.35 | 0.0155 (0.0150 to 0.0167) | 0.483 | 296 | 8 of 10 | 394 |
| 4 | QAOA, position rule kept | 2 | 0.74 | 0.0330 (0.0313 to 0.0344) | 0.480 | 136 | 9 of 10 | 1306 |
| 4 | QAOA, position rule kept | 3 | 0.83 | 0.0378 (0.0350 to 0.0420) | 0.475 | 124 | 9 of 10 | 2218 |
| 4 | QAOA, penalties only | 1 | 0.03 | 0.0011 (0.0011 to 0.0011) | 0.489 | 4195 | 0 of 10 | 516 |
| 4 | QAOA, penalties only | 2 | 0.04 | 0.0017 (0.0016 to 0.0018) | 0.488 | 2710 | 3 of 10 | 1321 |
| 4 | QAOA, penalties only | 3 | 0.05 | 0.0020 (0.0019 to 0.0022) | 0.487 | 2286 | 1 of 10 | 2233 |
| 5 | Exact search |  |  |  |  |  | 10 of 10 | 120 |
| 5 | Local search |  |  |  | 0.000 |  | 10 of 10 | 45 |
| 5 | Random valid round |  | 1.00 | 0.0083 (0.0083 to 0.0083) | 0.502 | 551 | 6 of 10 | 64 |
| 5 | QAOA, position rule kept | 1 | 0.18 | 0.0016 (0.0016 to 0.0017) | 0.495 | 2808 | 2 of 10 | 454 |
| 5 | QAOA, position rule kept | 2 | 0.45 | 0.0043 (0.0039 to 0.0047) | 0.489 | 1080 | 0 of 10 | 1366 |
| 5 | QAOA, position rule kept | 3 | 0.61 | 0.0059 (0.0050 to 0.0069) | 0.484 | 774 | 2 of 10 | 2278 |

What the table says:

- **The classical baselines win.** Exact search is always right. Local search misses the optimum on one of the thirty
  areas.
- **QAOA mostly learns to make valid rounds, not short ones.** Among its valid samples the mean gap is close to that
  of random valid rounds. At 5 stops its chance of the optimum is below the random one on all ten areas.
- **Keeping one rule in the circuit helps a lot.** At 4 stops and three layers, 83 percent of the samples are valid
  rounds against 5 percent with penalties only.
- **"Optimum found" flatters every sampling method here.** There are only 6, 24 or 120 valid rounds, so 64 samples hit
  the best one often by chance. The chance per sample is the fairer number.

The largest circuit, 5 stops and three layers, needs 25 qubits and 1,010 two-qubit gates, if every qubit can reach
every other (`results/gates.csv`).

## Limits
- The sizes are tiny. Nothing here says how the methods compare at sizes where listing every round is impossible.
- One van, no time windows, no loads. Real routing has all three.
- The simulator has no noise, and the tuning sees exact averages. Both favour the quantum side.
- At 5 stops the samples come from the NumPy state and not from Aer, and the penalties-only variant is not run: it
  would need a state of 2^25 numbers.
- Penalties were tuned at 4 stops only. The penalties-only variant did best at the largest size tried (8 times the
  longest trip), with small gains by then; a larger one might do slightly better.
- A mixer that only moves between valid rounds would remove the penalties. It needs a more complex circuit and is not
  tried here.
- The times in `results/results.csv` are for simulation on a busy laptop. They say nothing about quantum hardware.
