# Quantum AI TODO

Open actions only, in order. Rules: `CLAUDE.md`. Book and deck actions: `LaTeX/TODO.md` (private).

## Author: now
- [ ] Back up `LaTeX/` to the mirror drive. It is gitignored, so this is its only second copy.
- [ ] Run `git check-ignore LaTeX`, then commit and push. Commit `TeachingQuantumTech` too: the book folder has left it.

## Checks
- [ ] Author verifies the README purpose lines: own upgrade and R&D first, niche corporate advisory later.
- [ ] Author decides: a fresh build of either `environment.yml` gives the same conclusions but not the same tuned
  figures (PyPI NumPy and SciPy against conda-forge with MKL). Keep the README note, or pin MKL builds.
- [ ] Verify the book and deck are under `LaTeX/` and ignored: `.gitignore` lists `LaTeX/`; confirm with
  `git check-ignore LaTeX` that nothing under it was pushed.

## Source paper
The author's copy is in `LaTeX/refs/`. Its licence is CC BY-NC-ND 4.0.
- [ ] Carry the comparisons and any conclusion that holds up into the Notes, then the deck, then the book. Get
  permission before reproducing its tables in a sold book or a paid workshop.

## Code projects
- [ ] Its own session (author, 2026-12-25): small demonstrable projects such as SVM, nearest neighbours and a small
  neural network. Proof-of-concept and academic scale: small data sets, about two qubits, local simulators only (Qiskit
  or PennyLane), each beside a classical baseline, with READMEs.
- [ ] In order, after those projects work (author, 2026-12-25): (1) include them, preferably with real-life uses on
  academic data, in the Kindle book, as FrugalAI does with its projects; (2) add them to the deck; (3) a thorough
  upgrade and correctness check of the whole book.
Real project code needs Opus or the author's yes.
- [ ] More AI, ML, deep learning, NLP and LLM projects, hard enough to stretch; implement some, list the rest.
- [ ] Publish the book's companion code here (from `LaTeX/book/code/`); the book needs its public address.
