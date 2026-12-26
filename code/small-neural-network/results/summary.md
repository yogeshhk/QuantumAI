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
