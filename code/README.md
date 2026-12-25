# Code

One self-contained folder per project: code, data, tests and README. More ideas are in
[../docs/ideas.md](../docs/ideas.md).

| Project | Question | Runs on |
|---|---|---|
| [`portfolio-optimisation/`](portfolio-optimisation/) | Which few assets to hold, on simulated markets: QAOA against exact and local search | Simulator |
| [`delivery-routing/`](delivery-routing/) | The quickest round for one van, on simulated stops: QAOA against exact and local search | Simulator |
| [`kernel-svm/`](kernel-svm/) | Two-qubit quantum kernel in an SVM, against RBF and linear kernels | Simulator |
| [`nearest-neighbours/`](nearest-neighbours/) | Similarity read from a circuit, against Euclidean and cosine | Simulator |
| [`small-neural-network/`](small-neural-network/) | Trainable two-qubit circuit, against a classical network of the same size. Built, **not measured yet** | Simulator |

In the first two, the classical methods win. The quantum kernel is behind on one data set and level on the other. The
quantum similarity gives the same answers as classical cosine. The project READMEs give the measured tables and limits.

## Start a project
Copy [`_template/`](_template/) to `code/<short-name>/` and follow its README.

## Environment
Python, run through conda. The commands name the author's environment, `quantum`. On a fresh machine each project has an
`environment.yml`; its README says how to use it.

## Tests
Run from the project folder, so that each project stays independent:

```
conda run -n quantum python -m unittest discover -s tests -v
```
