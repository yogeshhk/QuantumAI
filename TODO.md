# Quantum AI TODO

Open actions only, in order. Rules: `CLAUDE.md`. Book and deck actions: `LaTeX/TODO.md` (private).

## Author: now
- [ ] Back up `LaTeX/` to the mirror drive. It is gitignored, so this is its only second copy.
- [ ] Run `git check-ignore LaTeX` (nothing under it may be pushed), then commit and push. Commit
  `TeachingQuantumTech` too: the book folder has left it.

## Checks
- [ ] Author verifies the README purpose lines: own upgrade and R&D first, niche corporate advisory later.
- [ ] Author decides: a fresh build of either `environment.yml` gives the same conclusions but not the same tuned
  figures (PyPI NumPy and SciPy against conda-forge with MKL). Keep the README note, or pin MKL builds.

## Source paper
The author's copy is in `LaTeX/refs/`. Its licence is CC BY-NC-ND 4.0.
- [ ] Carry the comparisons and any conclusion that holds up into the Notes, then the deck, then the book. Get
  permission before reproducing its tables in a sold book or a paid workshop.

## Code projects
All of these are deferred to a later session (author, 2026-12-25). Scale: small data sets, about two qubits, local
simulators only (Qiskit or PennyLane), each beside a classical baseline, with a README.
- [ ] `code/small-neural-network/`: code, tests and README are written and the demo runs, but the full benchmark was
  stopped before it finished. Remaining: run `python -m small_network benchmark` on the CPU (it had not finished after
  about 10 minutes), paste `results/summary.md` into its README, then update its status there, in `code/README.md` and
  in `README.md`.
- [ ] Author reviews `code/kernel-svm/` and `code/nearest-neighbours/` (built, measured, tests pass). Their
  `environment.yml` files, and the one above, are written but not built fresh.
- [ ] Add the three projects to "Already built" in `docs/ideas.md` once the neural network is measured.
- [ ] In order, after those projects work (author, 2026-12-25): (1) include them, preferably with real-life uses on
  academic data, in the Kindle book, as FrugalAI does with its projects; (2) add them to the deck; (3) a thorough
  upgrade and correctness check of the whole book.
Real project code needs Opus or the author's yes.
- [ ] Author picks the next larger project. Proposed, best first; none is started:
  1. Noise study: the kernel and the neural network again with simulated gate errors, with and without error mitigation.
  2. Quantum kernels at two to ten qubits over several data sets: which settings matter, and when the kernel goes flat.
  3. Small quantum convolutional network on the 8 by 8 digits that come with scikit-learn, against a small classical one.
  4. Tensor-network compression of one language-model layer against plain low-rank compression (quantum-inspired; needs
     a model download, so the author's yes first).
  5. Short-text classification with a small circuit on top of classical text features. Very early research.
- [ ] Publish the book's companion code here (from `LaTeX/book/code/`); the book needs its public address.
