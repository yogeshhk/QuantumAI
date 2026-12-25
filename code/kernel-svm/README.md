# Project: a quantum kernel in a support vector machine

> Status: built: yes | measured: yes | runs on: noiseless simulator (PennyLane `default.qubit`), CPU

Does a two-qubit quantum kernel make a support vector machine (SVM) more accurate than a classical kernel? **On these
two data sets, no.** It is behind the RBF kernel on every split of the moons data, and level with the RBF and linear
kernels on the breast-cancer data.

## How it works
1. Scale the rows and reduce them to two features (PCA). This is fitted on the training rows only.
2. A two-qubit circuit turns each row into a quantum state. The kernel value of two rows is the squared overlap of
   their states.
3. An ordinary SVM from scikit-learn uses that table of values. Only the kernel is quantum.

Two extra checks:

- **No entangling gate:** the same circuit without the gate that joins the qubits. It is then a product of two
  one-qubit kernels. If it does as well, the entangling gate is not what helps.
- **Finite shots:** a device does not give the exact overlap; it estimates it from repeated measurements.

## What is in here
| Path | Holds |
|---|---|
| `config.yaml` | Every choice of a run, including the seeds |
| `kernel_svm/core.py` | Data, the quantum kernel, tuning, the finite-shot check |
| `kernel_svm/__main__.py` | The demo and the benchmark, which writes `results/` |
| `tests/` | Offline tests |

## Run it
From this folder:

```
conda run -n quantum python -m kernel_svm demo
conda run -n quantum python -m kernel_svm benchmark
conda run -n quantum python -m unittest discover -s tests -v
```

The benchmark took about 5 minutes on a laptop with other jobs running. `quantum` is the author's environment. On a
fresh machine, run `conda env create -f environment.yml` and use `quantumai-kernel-svm` in its place.

## Data
Both come with scikit-learn, so nothing is downloaded:

- **moons:** two interleaved half circles, generated with noise 0.2; 120 rows to train on, 400 to test on.
- **breast_cancer:** the Wisconsin diagnostic data, 569 rows and 30 features; 120 rows to train on, 449 to test on.
  This is a learning exercise, not a diagnostic tool.

## Evaluation
- Ten random splits. All methods see the same split.
- Settings are chosen by five-fold cross-validation on the training rows. The RBF and quantum kernels each get 24
  settings. The test rows are used once, for the score.

## Results
Measured 2026-12-25 by `python -m kernel_svm benchmark`, seeds 0 to 9, PennyLane 0.42.3, scikit-learn 1.9.1.

| Data | Method | Mean test accuracy | Spread (std) | Min to max | Mean difference from RBF | Better / equal / worse than RBF |
|---|---|---|---|---|---|---|
| moons | Majority class | 0.500 | 0.000 | 0.500 to 0.500 | -0.453 | 0 / 0 / 10 |
| moons | Linear SVM | 0.865 | 0.016 | 0.835 to 0.892 | -0.088 | 0 / 0 / 10 |
| moons | RBF SVM | 0.953 | 0.008 | 0.935 to 0.965 | +0.000 | 0 / 10 / 0 |
| moons | Quantum kernel SVM | 0.922 | 0.015 | 0.897 to 0.950 | -0.031 | 0 / 0 / 10 |
| moons | Quantum kernel SVM, 100 shots | 0.859 | 0.037 | 0.762 to 0.902 | -0.095 | 0 / 0 / 10 |
| moons | Quantum kernel SVM, 1000 shots | 0.878 | 0.024 | 0.815 to 0.907 | -0.076 | 0 / 0 / 10 |
| moons | Quantum kernel SVM, 10000 shots | 0.905 | 0.024 | 0.845 to 0.932 | -0.048 | 0 / 0 / 10 |
| moons | Quantum kernel SVM, no entangling gate | 0.923 | 0.012 | 0.895 to 0.943 | -0.030 | 0 / 0 / 10 |
| breast_cancer | Majority class | 0.628 | 0.000 | 0.628 to 0.628 | -0.303 | 0 / 0 / 10 |
| breast_cancer | Linear SVM | 0.933 | 0.011 | 0.909 to 0.949 | +0.002 | 5 / 1 / 4 |
| breast_cancer | RBF SVM | 0.931 | 0.008 | 0.915 to 0.944 | +0.000 | 0 / 10 / 0 |
| breast_cancer | Quantum kernel SVM | 0.933 | 0.011 | 0.909 to 0.949 | +0.001 | 5 / 2 / 3 |
| breast_cancer | Quantum kernel SVM, 100 shots | 0.894 | 0.016 | 0.875 to 0.922 | -0.037 | 0 / 0 / 10 |
| breast_cancer | Quantum kernel SVM, 1000 shots | 0.917 | 0.009 | 0.900 to 0.931 | -0.014 | 1 / 0 / 9 |
| breast_cancer | Quantum kernel SVM, 10000 shots | 0.927 | 0.008 | 0.911 to 0.940 | -0.005 | 1 / 0 / 9 |
| breast_cancer | Quantum kernel SVM, no entangling gate | 0.930 | 0.014 | 0.898 to 0.944 | -0.002 | 6 / 1 / 3 |

| Data | Training entries | Test entries, median |
|---|---|---|
| moons | 7140 | 12800 |
| breast_cancer | 7140 | 13919 |

What the tables say:

- **Moons:** the RBF kernel beats the quantum kernel on all ten splits.
- **Breast cancer:** a straight line is already enough after PCA, so this data cannot separate the methods. The
  differences are far smaller than the spread between splits.
- **The entangling gate adds nothing measurable here.** The kernel without it scores about the same on both data sets.
- **Shots cost accuracy.** On moons, even 10,000 measurements per entry give a lower average than the exact kernel.
  The second table counts the entries: each one is a circuit, run once per shot.

## Limits
- Two qubits and two features. A laptop computes this kernel exactly, so no speed-up is possible at this size.
- One feature map was tried. Another could do better or worse.
- The splits reuse the same breast-cancer rows, so the ten scores are not independent. No significance test is claimed.
- The finite-shot check has measurement noise only, no gate errors. It keeps the data scale tuned without noise and
  tunes only `C` again.
