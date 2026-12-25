# Code

One self-contained folder per project: code, data, tests and README. No projects yet; ideas are in
[../docs/ideas.md](../docs/ideas.md).

## Start a project
Copy [`_template/`](_template/) to `code/<short-name>/` and follow its README.

## Environment
Python, run through conda in the environment `quantum`. A project README lists any package it needs beyond that.

## Tests
Run from the project folder, so that each project stays independent:

```
conda run -n quantum python -m unittest discover -s tests -v
```
