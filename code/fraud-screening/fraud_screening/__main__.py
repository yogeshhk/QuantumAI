"""Command line: python -m fraud_screening {demo,benchmark}. Run from fraud-screening/."""

import argparse
import csv
from collections import defaultdict
from pathlib import Path

import numpy as np
import yaml
from sklearn.metrics import average_precision_score

from .core import caught, classical_model, finite_shots, kernel_svm, load_split, quantum_kernel, rbf_kernel

PROJECT = Path(__file__).resolve().parents[1]
BASELINE, QUANTUM = "RBF kernel SVM", "Quantum kernel SVM"


def load_config():
    return yaml.safe_load((PROJECT / "config.yaml").read_text(encoding="utf-8"))


def run_split(config, seed):
    """Every method on one set of payments. Returns one dict per row of results.csv."""
    data = load_split(config, seed)
    y = data["test"][1]
    rng = np.random.default_rng(1000 + seed)

    def row(method, scores, setting="", support=None):
        return {"seed": seed, "method": method, "average_precision": round(float(average_precision_score(y, scores)), 6),
                "caught": round(float(caught(y, scores, config["review_share"])), 6), "setting": setting,
                "support_vectors": "" if support is None else support}

    rows = [row("Random order", rng.random(len(y)))]
    for name in ("Logistic regression", "Random forest"):
        rows.append(row(name, *classical_model(name, data, config, seed)))
    rows.append(row(BASELINE, *kernel_svm(rbf_kernel, config["gamma"], data, config)))
    entangled = kernel_svm(quantum_kernel(True), config["scale"], data, config)
    rows.append(row(QUANTUM, *entangled))
    rows.append(row(f"{QUANTUM}, {config['shots']} shots", finite_shots(quantum_kernel(True), entangled[1], data, config, rng)))
    rows.append(row(f"{QUANTUM}, no entangling gates", *kernel_svm(quantum_kernel(False), config["scale"], data, config)))
    return rows


def summarise(rows, config):
    """Markdown table: both scores over the splits, and average precision against the RBF kernel on the same split."""
    groups = defaultdict(list)
    for item in rows:
        groups[item["method"]].append(item)

    def column(method, key):
        return np.array([item[key] for item in groups[method]], dtype=float)

    lines = ["| Method | Average precision | Spread (std) | Fraud caught in the reviewed payments | Mean difference from RBF | Better / equal / worse than RBF |",
             "|---|---|---|---|---|---|"]
    for method in groups:
        values = column(method, "average_precision")
        gap = values - column(BASELINE, "average_precision")
        lines.append(f"| {method} | {values.mean():.3f} | {values.std():.3f} | {column(method, 'caught').mean():.0%} | "
                     f"{gap.mean():+.3f} | {(gap > 1e-9).sum()} / {(abs(gap) <= 1e-9).sum()} / {(gap < -1e-9).sum()} |")
    train, support = config["train_fraud"] + config["train_normal"], np.median(column(QUANTUM, "support_vectors"))
    daily = config["payments_per_day"] * support
    lines += ["", f"- Kernel values to measure for one training table: {train * (train - 1) // 2:,}.",
              f"- Support vectors of the quantum model, median: {support:.0f}. Each payment screened needs that many kernel values.",
              f"- At {config['payments_per_day']:,} payments a day that is {daily:,.0f} circuits, and "
              f"{daily * config['shots']:,.0f} runs at {config['shots']} shots each."]
    return "\n".join(lines) + "\n"


def benchmark(config, folder=PROJECT / "results"):
    rows = [item for seed in config["seeds"] for item in run_split(config, seed)]
    folder.mkdir(exist_ok=True)
    with open(folder / "results.csv", "w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, rows[0].keys(), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    summary = summarise(rows, config)
    (folder / "summary.md").write_text(summary, encoding="utf-8", newline="\n")
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("demo", help="one set of payments, printed").add_argument("--seed", type=int, default=0)
    commands.add_parser("benchmark", help="every set of payments; writes results/")
    args = parser.parse_args()
    config = load_config()
    if args.command == "demo":
        for item in run_split(config, args.seed):
            print(f"{item['method']:42s} average precision {item['average_precision']:.3f}  "
                  f"fraud caught {item['caught']:.0%}  {item['setting']}")
    else:
        print(benchmark(config))


if __name__ == "__main__":
    main()
