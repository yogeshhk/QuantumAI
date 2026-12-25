"""Command line: python -m small_network {demo,benchmark}. Run from small-neural-network/."""

import argparse
import csv
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
import yaml
from sklearn.dummy import DummyClassifier
from sklearn.linear_model import LogisticRegression

from .core import NETWORKS, accuracy, count_weights, device_circuits, load_split, numpy_labels, tune

PROJECT = Path(__file__).resolve().parents[1]
BASELINE = "Classical network"


def load_config():
    return yaml.safe_load((PROJECT / "config.yaml").read_text(encoding="utf-8"))


def run_split(name, config, seed):
    """Every method on one split. Returns one dict per row of results.csv."""
    data = load_split(name, config, seed)
    train, test = numpy_labels(data["train"]), numpy_labels(data["test"])

    def row(method, score, weights="", size="", rate="", circuits=""):
        return {"dataset": name, "seed": seed, "method": method, "accuracy": round(float(score), 6), "weights": weights,
                "size": size, "learning_rate": rate, "device_circuits": circuits}

    rows = [row("Majority class", DummyClassifier().fit(*train).score(*test)),
            row("Logistic regression", LogisticRegression().fit(*train).score(*test), 3)]
    for method, (kind, sizes) in NETWORKS.items():
        size, rate, model = tune(kind, config[sizes], data, config, seed)
        circuits = device_circuits(size, len(train[0]), config["steps"]) if method == "Quantum circuit" else ""
        rows.append(row(method, accuracy(model, data["test"]), count_weights(model), size, rate, circuits))
    return rows


def summarise(rows):
    """Markdown table: accuracy over the splits, and the difference from the classical network on the same split."""
    groups = defaultdict(list)
    for row in rows:
        groups[row["dataset"], row["method"]].append(row)
    lines = ["| Data | Method | Trained numbers, median | Mean test accuracy | Spread (std) | Min to max | Mean difference from the classical network | Better / equal / worse |",
             "|---|---|---|---|---|---|---|---|"]
    for (name, method), group in groups.items():
        values = np.array([row["accuracy"] for row in group])
        gap = values - np.array([row["accuracy"] for row in groups[name, BASELINE]])
        weights = "" if method == "Majority class" else f"{np.median([row['weights'] for row in group]):.0f}"
        lines.append(f"| {name} | {method} | {weights} | {values.mean():.3f} | {values.std():.3f} | "
                     f"{values.min():.3f} to {values.max():.3f} | {gap.mean():+.3f} | "
                     f"{(gap > 1e-9).sum()} / {(abs(gap) <= 1e-9).sum()} / {(gap < -1e-9).sum()} |")
    lines.append("")
    for name in dict.fromkeys(row["dataset"] for row in rows):
        circuits = np.median([row["device_circuits"] for row in groups[name, "Quantum circuit"]])
        lines.append(f"- {name}: training the chosen circuit once on a device would take {circuits:,.0f} different circuits (median).")
    return "\n".join(lines) + "\n"


def benchmark(config, folder=PROJECT / "results"):
    rows = [row for name in config["datasets"] for seed in config["seeds"] for row in run_split(name, config, seed)]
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
    commands.add_parser("demo", help="one split of moons, printed").add_argument("--seed", type=int, default=0)
    commands.add_parser("benchmark", help="every split; writes results/")
    args = parser.parse_args()
    config = load_config()
    torch.set_num_threads(config["threads"])
    if args.command == "demo":
        for row in run_split("moons", config, args.seed):
            print(f"{row['method']:20s} trained numbers {row['weights']!s:3s} test accuracy {row['accuracy']:.3f}")
    else:
        print(benchmark(config))


if __name__ == "__main__":
    main()
