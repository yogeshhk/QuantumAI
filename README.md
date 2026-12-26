# QuantumAI

**Coding projects in Quantum AI: AI, machine learning, deep learning, NLP and LLMs, run on simulators.**

This is a learning and research repository: build something difficult, measure it honestly, and write down what worked
and what did not.

It is first for the author's own upgrade and R&D. Later, what is learnt here is meant to support niche corporate
advisory.

## Status

Seven projects run and are measured, all on a noiseless simulator. None beats its best classical baseline by a
meaningful margin.

- **Machine learning:** [fraud screening](code/fraud-screening/), a [quantum kernel SVM](code/kernel-svm/) and
  [nearest neighbours](code/nearest-neighbours/).
- **Language:** [short text routing](code/text-routing/).
- **Neural networks:** a [small neural network](code/small-neural-network/).
- **Optimization:** [portfolio optimisation](code/portfolio-optimisation/) and
  [delivery routing](code/delivery-routing/).
- **Book scripts:** short [companion code](code/book/) for a forthcoming book.

What is next is in [`TODO.md`](TODO.md).

## Scope

- **In:** AI, machine learning, deep learning, NLP and LLM projects with a quantum or quantum-inspired part, including
  simulated applications such as portfolio optimisation and logistics.
- **Out:** games and game theory, cryptography, quantum communication.

## Rules of evidence

- Everything runs on a simulator unless a project says otherwise and names the device.
- Every project has a classical baseline beside it.
- No quantum advantage is claimed without a measured result.
- The areas are not equally mature. Quantum work in NLP and LLMs is very early; treat those projects as experiments.

## Layout

| Folder | Holds |
|---|---|
| `code/` | One self-contained folder per project: code, data, tests, README |
| `docs/` | Ideas, concepts, sources and an awesome list |

## Licence

See [`LICENSE`](LICENSE).
