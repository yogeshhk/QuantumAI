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
