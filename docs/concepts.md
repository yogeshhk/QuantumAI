# Concepts and limits

Short definitions used across the repo. A link points to the entry in [sources.md](sources.md); "to verify" means no
source has been recorded yet.

## Quantum AI
Here: AI, machine learning, deep learning, NLP and LLM work with a quantum or quantum-inspired part.

## Qubit
The basic unit of quantum information. Its state is a weighted combination of 0 and 1; the squared sizes of the two
weights are the probabilities of each result when measured ([S1](sources.md#s1)).

## Simulator
Classical software that computes what a quantum circuit would do. Its memory need grows exponentially with the number
of qubits in the general state-vector method (to verify).

## Feature map and quantum kernel
A feature map is a circuit that turns a data row into a quantum state. A quantum kernel scores two rows by the squared
overlap of their states, and a classical SVM can use that score ([S1](sources.md#s1)).

## Parameterised circuit
A circuit with adjustable rotation angles. A classical optimiser changes the angles to lower a cost computed from
measurements; the combination is called a hybrid model ([S1](sources.md#s1)).

## Quantum-inspired method
A classical algorithm that borrows ideas from quantum computing, for example tensor networks. It runs on ordinary
hardware (to verify).

## Limits to keep in mind
- Present devices are noisy, and results on hardware can be worse than on an ideal simulator ([S1](sources.md#s1)).
- Loading classical data into a quantum state has a cost that must be counted (to verify).
- A comparison means something only against a tuned classical baseline on the same data.
- This repo claims no quantum advantage.
