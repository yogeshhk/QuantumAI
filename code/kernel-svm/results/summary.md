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
