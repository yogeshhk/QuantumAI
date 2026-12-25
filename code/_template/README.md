# Project: <short name>

> Status: built: yes or no | measured: yes, no or partly | runs on: simulator (name it)

This folder is a runnable stub. Copy it to `code/<short-name>/`, rename `template_project/`, and replace the stub.
Delete sections that do not apply.

One sentence: what this does and what question it answers.

## What is in here
| Path | Holds |
|---|---|
| `config.yaml` | Every choice of a run, including the seed |
| `template_project/core.py` | The work. The stub loads the config and scores a majority-class baseline |
| `tests/` | Offline tests |

## Run it
From this folder:

```
conda run -n quantum python -m unittest discover -s tests -v
```

## Data
Source, licence and how to download it. Data files are not committed.

## Evaluation
- A tuned classical baseline on the same data and the same split.
- The test set is not used for training or tuning.
- Several seeds, with the spread and not only the best.
- The failures and their cause.

## Results
Not measured. Add a table only when a script has produced the numbers, with date, seed, simulator and version.
