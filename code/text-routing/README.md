# Project: short text routing with small circuits

> Status: built: yes | measured: yes | runs on: noiseless simulator (PyTorch, checked against Qiskit), CPU

Can a small quantum circuit sort short texts? Two tasks: send a customer message to one of four teams, and say who is
acting in a three-word sentence. **On messages, no:** the circuit is behind plain word counts and behind small classical
models on the same four numbers. **On sentences it is perfect, and so is a small classical model** that is told the same
grammar.

## How it works
**Messages (features first).** Each message becomes word counts (TF-IDF), and these are reduced to four numbers. A
two-qubit trained circuit, a small network of about the same size and logistic regression learn from the four numbers.
Logistic regression on the full word counts is the baseline.

**Who acts (grammar as wiring).** Sentences such as "customer called bank". A noun is one qubit and a verb is three.
The grammar decides which qubits are joined. Each join is checked by a measurement, and a run counts only if every check
gives 0. The angles belong to the words, so new sentences of known words need no new training. The rivals:

- word counts, for single words and for neighbouring pairs;
- the same wiring with ordinary numbers in place of qubits;
- **words with their role** (`subject_customer`), in logistic regression. The circuit is told who is the subject, so a
  fair baseline must be told too. This is the baseline of this task.

## What is in here
| Path | Holds |
|---|---|
| `config.yaml` | Every choice of a run, including the seeds and the words of the sentences |
| `data/messages.csv` | 120 messages, 30 for each team |
| `text_routing/core.py` | Data, both circuits, their classical twins, training |
| `text_routing/__main__.py` | The demo and the benchmark, which writes `results/` |
| `tests/` | Offline tests; one checks the sentence circuit against Qiskit |

## Run it
From this folder:

```
conda run -n quantum python -m text_routing demo
conda run -n quantum python -m text_routing benchmark
conda run -n quantum python -m unittest discover -s tests -v
```

The benchmark took about 15 minutes on a laptop with other jobs running. `quantum` is the author's environment. On a
fresh machine, run `conda env create -f environment.yml` and use `quantumai-text-routing` in its place.

## Data
All texts were **written for this project**. No customer text is used or copied. The 240 sentences are built from the
words in `config.yaml`; each has a mirror sentence with the opposite answer. The sentence pattern is fixed, so the wiring
is written by hand and no grammar parser is needed.

## Evaluation
- Ten random splits. Messages: 60 to train, 20 to choose settings, 40 to test. Sentences: 80, 40 and 120.
- Every trained model gets six settings. The test part is used once.

## Results
Measured 2026-12-26 by `python -m text_routing benchmark`, seeds 0 to 9, PyTorch 2.15.0, scikit-learn 1.9.1. "Text
baseline" is TF-IDF for the messages and words with their role for the sentences.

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

What the table says:

- **Reducing the text to four numbers costs the most.** It is done only so that a small circuit can take the data.
- **The grammar helps, not the qubits.** Against word pairs the circuit wins on every split. Against a classical model
  that knows the roles it is a tie, with 168 trained numbers against 25.
- **Single words do worse than guessing** because each test sentence may have its mirror in the training part.
- **Most runs are thrown away.** About eleven runs give one useful result, and longer sentences need more checks.

## Limits
- Few, short, invented texts. A pretrained language model would do far better on the messages; none is used here.
- The role task is easy by design: the subject alone gives the answer.
- One sentence pattern, sixteen words, one circuit design, and no noise or limited shots in the simulation.
