# Companion code for the book

Short scripts that go with a forthcoming book on Quantum AI. They run on a laptop, without a cloud account.

```bash
conda activate quantum
python first_circuit.py
```

They need NumPy, SciPy, scikit-learn, PennyLane, Qiskit with Aer, PyTorch and Pillow.

All quantum results come from simulators; none was measured on a quantum device. Seeds are fixed, so results should be
close to the ones in the book. Timings depend on your computer. Prices in `bill.py` are list prices read in December
2026: check them before you plan. The data in `fraud_kernel.py` is made up. `claim_checker.py`, `neural_decoder.py` and
`hybrid_pytorch.py` take a minute or two each; the rest take less.

| Script | What it does |
|---|---|
| `interference.py` | one qubit interferes with itself, and a look destroys it |
| `first_circuit.py` | a rotated qubit and a Bell pair, exactly and with shots |
| `error_budget.py` | how gate errors limit a circuit, and when a quadratic speedup pays |
| `state_math.py` | a small circuit in plain NumPy, checked against PennyLane |
| `amplify.py` | raise the chance of a marked item, and lose it again |
| `encode_point.py` | angle and amplitude encoding, and the effect of scale |
| `encoding_frequencies.py` | which waves a model can draw |
| `overlap_qiskit.py` | an overlap from counts, in Qiskit |
| `encode_table.py` | reduce a medical table, and count loading gates |
| `parameter_shift.py` | slopes from two runs, exact and with shots |
| `variational_classifier.py` | train a circuit with two qubits, and count its cost |
| `barren_plateau.py` | slope variance against qubits |
| `kernel_classifier.py` | quantum, RBF and linear kernels on two moons |
| `kernel_concentration.py` | overlaps shrink as qubits are added |
| `fraud_kernel.py` | rare events in made-up payments |
| `claim_checker.py` | several models on several data sets, one claim |
| `hybrid_pytorch.py` | a circuit in a PyTorch network, its twin and its ablation |
| `expressibility.py` | how many states a one-qubit circuit can reach |
| `qubo_by_hand.py` | a small decision as a QUBO, all plans listed |
| `qaoa_portfolio.py` | QAOA against guessing, brute force and annealing |
| `simulated_annealing.py` | small and large portfolios |
| `tensor_network.py` | wide, shallow circuits on a laptop |
| `compress_image.py` | compress a photograph (writes `compressed_*.png`) |
| `majority_vote.py` | how often a vote of copies is wrong |
| `neural_decoder.py` | a neural decoder against a majority vote |
| `two_copies.py` | one copy at a time, or two |
| `bill.py` | the price of a run on a cloud device |
| `pilot_template.py` | a fair pilot; run it with `digits`, `cancer` or `wine` |
