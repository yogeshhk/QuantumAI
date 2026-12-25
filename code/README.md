# Code

One self-contained folder per project: code, data, tests and README. More ideas are in
[../docs/ideas.md](../docs/ideas.md).

| Project | Question | Runs on |
|---|---|---|
| [`portfolio-optimisation/`](portfolio-optimisation/) | Which few assets to hold, on simulated markets: QAOA against exact and local search | Simulator |
| [`delivery-routing/`](delivery-routing/) | The quickest round for one van, on simulated stops: QAOA against exact and local search | Simulator |

In both, the classical methods win. The project READMEs give the measured tables and the limits.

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
