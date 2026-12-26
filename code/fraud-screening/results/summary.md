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
