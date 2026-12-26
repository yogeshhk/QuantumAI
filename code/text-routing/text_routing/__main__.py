"""Command line: python -m text_routing {demo,benchmark}. Run from text-routing/."""

import argparse
import csv
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
import yaml
from sklearn.dummy import DummyClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline

from .core import (RoutingCircuit, RoutingNetwork, SentenceCircuit, SentenceTensors, accuracy, count_weights,
                   grammar_sentences, load_messages, reduce_text, split, tune, with_roles, word_ids)

PROJECT = Path(__file__).resolve().parents[1]
MESSAGES, WHO = "messages", "who acts"
BASELINE = {MESSAGES: "TF-IDF, logistic regression", WHO: "Words with their role, logistic regression"}
GRAMMAR = "Grammar wiring, circuit"


def load_config():
    return yaml.safe_load((PROJECT / "config.yaml").read_text(encoding="utf-8"))


def words(longest):
    """Text to columns: single words, or single words and neighbouring pairs."""
    return lambda last: make_pipeline(TfidfVectorizer(ngram_range=(1, longest)), last)


def best_logistic(make, parts, config):
    """Logistic regression; the validation part picks C, and the smallest C wins a tie. Returns score, C, weights."""
    best = None
    for c in config["C"]:
        model = make(LogisticRegression(C=c, max_iter=5000)).fit(*parts["train"])
        score = model.score(*parts["valid"])
        if best is None or score > best[0]:
            best = (score, c, model)
    _, c, model = best
    return model.score(*parts["test"]), c, model[-1].coef_.size + model[-1].intercept_.size


def row(task, seed, method, score, setting="", weights="", kept=""):
    return {"task": task, "seed": seed, "method": method, "accuracy": round(float(score), 6), "weights": weights,
            "setting": setting, "runs_kept": kept}


def run_messages(config, seed):
    """Four teams, free text: every method on one split."""
    texts, labels, _ = load_messages()
    parts = split(texts, labels, config["messages_train"], config["messages_valid"], seed)
    reduced = reduce_text(parts, config["components"], seed)
    numbers = {name: (x.numpy(), y.numpy()) for name, (x, y) in reduced.items()}
    rows = [row(MESSAGES, seed, "Majority class", DummyClassifier().fit(*parts["train"]).score(*parts["test"])),
            row(MESSAGES, seed, BASELINE[MESSAGES], *best_logistic(words(1), parts, config)),
            row(MESSAGES, seed, "Four numbers, logistic regression", *best_logistic(make_pipeline, numbers, config))]
    for method, make, sizes in [
            ("Four numbers, classical network", RoutingNetwork, config["hidden"]),
            ("Four numbers, circuit", RoutingCircuit, config["layers"]),
            ("Four numbers, circuit, no entangling gate", lambda n: RoutingCircuit(n, False), config["layers"])]:
        size, model = tune(make, sizes, config["learning_rates"], reduced, config["steps"], seed)
        rows.append(row(MESSAGES, seed, method, accuracy(model, reduced["test"]), size, count_weights(model)))
    return rows


def run_grammar(config, seed):
    """Who acts, the customer side or ours? Every method on one split."""
    texts, labels = grammar_sentences(config)
    parts = split(texts, labels, config["grammar_train"], config["grammar_valid"], seed)
    data = word_ids(parts, config)
    rows = [row(WHO, seed, "Majority class", DummyClassifier().fit(*parts["train"]).score(*parts["test"])),
            row(WHO, seed, "Single words, logistic regression", *best_logistic(words(1), parts, config)),
            row(WHO, seed, "Word pairs, logistic regression", *best_logistic(words(2), parts, config)),
            row(WHO, seed, BASELINE[WHO], *best_logistic(words(1), with_roles(parts), config))]
    for method, make, sizes in [("Grammar wiring, ordinary numbers", SentenceTensors, config["tensor_sizes"]),
                                (GRAMMAR, SentenceCircuit, config["layers"])]:
        size, model = tune(make, sizes, config["learning_rates"], data, config["grammar_steps"], seed)
        kept = ""
        if method == GRAMMAR:
            kept = round(float(model.kept(data["test"][0]).detach().sum(-1).mean()), 6)
        rows.append(row(WHO, seed, method, accuracy(model, data["test"]), size, count_weights(model), kept))
    return rows


def summarise(rows):
    """Markdown table: accuracy over the splits, and the difference from the text baseline on the same split."""
    groups = defaultdict(list)
    for item in rows:
        groups[item["task"], item["method"]].append(item)
    lines = ["| Task | Method | Trained numbers, median | Mean test accuracy | Spread (std) | Min to max | Mean difference from the text baseline | Better / equal / worse |",
             "|---|---|---|---|---|---|---|---|"]
    for (task, method), group in groups.items():
        values = np.array([item["accuracy"] for item in group])
        gap = values - np.array([item["accuracy"] for item in groups[task, BASELINE[task]]])
        weights = "" if method == "Majority class" else f"{np.median([item['weights'] for item in group]):.0f}"
        lines.append(f"| {task} | {method} | {weights} | {values.mean():.3f} | {values.std():.3f} | "
                     f"{values.min():.3f} to {values.max():.3f} | {gap.mean():+.3f} | "
                     f"{(gap > 1e-9).sum()} / {(abs(gap) <= 1e-9).sum()} / {(gap < -1e-9).sum()} |")
    kept = [item["runs_kept"] for item in groups[WHO, GRAMMAR]]
    lines += ["", f"- Grammar circuit: {np.mean(kept):.3f} of the runs pass the check on four qubits and are kept (mean over "
                  f"the splits; {min(kept):.3f} to {max(kept):.3f}). The other runs are thrown away."]
    return "\n".join(lines) + "\n"


def benchmark(config, folder=PROJECT / "results"):
    rows = [item for run in (run_messages, run_grammar) for seed in config["seeds"] for item in run(config, seed)]
    folder.mkdir(exist_ok=True)
    with open(folder / "results.csv", "w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, rows[0].keys(), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    summary = summarise(rows)
    (folder / "summary.md").write_text(summary, encoding="utf-8", newline="\n")
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("demo", help="one split of both tasks, printed").add_argument("--seed", type=int, default=0)
    commands.add_parser("benchmark", help="every split; writes results/")
    args = parser.parse_args()
    config = load_config()
    torch.set_num_threads(config["threads"])
    if args.command == "demo":
        for item in run_messages(config, args.seed) + run_grammar(config, args.seed):
            print(f"{item['task']:9s} {item['method']:43s} trained numbers {item['weights']!s:4s} test accuracy {item['accuracy']:.3f}")
    else:
        print(benchmark(config))


if __name__ == "__main__":
    main()
