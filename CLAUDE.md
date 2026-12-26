# CLAUDE.md (QuantumAI)

Coding projects in Quantum AI, run on simulators. The `CLAUDE.md` above this repo and the global rules apply.

## Scope
- In: AI, ML, deep learning, NLP, LLM projects, including simulated portfolio optimisation and logistics.
- Out: games, game theory, cryptography, quantum communication.
- "Quantum AI" is the name of the whole: it covers quantum machine learning (QML), quantum natural language
  processing (QNLP) and quantum neural networks (QNN). Use it for the subject, book, workshop, folders and files.
  Write "QML" only for that specific area, never as a name for the whole (author, 2026-12-26).

## Evidence
- Never invent a result. A number exists only if a script produced it; say "pending" otherwise.
- Every project has a classical baseline. Claim no quantum advantage without a measured result.

## Layout
- `code/<project>/`: self-contained (code, data, tests, README). Python via conda, env `quantum`.
- `docs/`: public notes. `LaTeX/`: **private and gitignored**: the book, the workshop deck, their Notes and third-party
  references (rules in `LaTeX/CLAUDE.md`, open actions in `LaTeX/TODO.md`). Never link or quote it in tracked files.
- Keep tracked files public-safe: no names, emails or machine paths.
- Teaching courses stay in `TeachingQuantumTech`; this repo is for the author's own research.
