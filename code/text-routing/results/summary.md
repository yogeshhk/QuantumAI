| Task | Method | Trained numbers, median | Mean test accuracy | Spread (std) | Min to max | Mean difference from the text baseline | Better / equal / worse |
|---|---|---|---|---|---|---|---|
| messages | Majority class |  | 0.250 | 0.000 | 0.250 to 0.250 | -0.300 | 0 / 0 / 10 |
| messages | TF-IDF, logistic regression | 896 | 0.550 | 0.042 | 0.475 to 0.600 | +0.000 | 0 / 10 / 0 |
| messages | Four numbers, logistic regression | 20 | 0.415 | 0.075 | 0.275 to 0.525 | -0.135 | 0 / 1 / 9 |
| messages | Four numbers, classical network | 26 | 0.408 | 0.050 | 0.350 to 0.500 | -0.143 | 0 / 0 / 10 |
| messages | Four numbers, circuit | 25 | 0.372 | 0.048 | 0.300 to 0.450 | -0.177 | 0 / 0 / 10 |
| messages | Four numbers, circuit, no entangling gate | 28 | 0.380 | 0.055 | 0.325 to 0.475 | -0.170 | 0 / 1 / 9 |
| who acts | Majority class |  | 0.500 | 0.000 | 0.500 to 0.500 | -0.500 | 0 / 0 / 10 |
| who acts | Single words, logistic regression | 17 | 0.419 | 0.032 | 0.358 to 0.483 | -0.581 | 0 / 0 / 10 |
| who acts | Word pairs, logistic regression | 116 | 0.906 | 0.044 | 0.842 to 0.975 | -0.094 | 0 / 0 / 10 |
| who acts | Words with their role, logistic regression | 25 | 1.000 | 0.000 | 1.000 to 1.000 | +0.000 | 0 / 10 / 0 |
| who acts | Grammar wiring, ordinary numbers | 80 | 0.970 | 0.047 | 0.867 to 1.000 | -0.030 | 0 / 6 / 4 |
| who acts | Grammar wiring, circuit | 168 | 1.000 | 0.000 | 1.000 to 1.000 | +0.000 | 0 / 10 / 0 |

- Grammar circuit: 0.093 of the runs pass the check on four qubits and are kept (mean over the splits; 0.074 to 0.102). The other runs are thrown away.
