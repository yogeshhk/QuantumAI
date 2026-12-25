"""Command line: python -m kernel_svm {demo,benchmark}. Run from kernel-svm/."""

import argparse
import csv
from collections import defaultdict
from pathlib import Path

import numpy as np
import yaml
from sklearn.dummy import DummyClassifier

from .core import circuits_needed, finite_shot_accuracy, kernel_grids, load_split, tune

PROJECT = Path(__file__).resolve().parents[1]
QUANTUM = "Quantum kernel SVM"


def load_config():
    return yaml.safe_load((PROJECT / "config.yaml").read_text(encoding="utf-8"))


def run_split(name, config, seed):
    """Every method on one split. Returns one dict per row of results.csv."""
    split = load_split(name, config, seed)
    x, x_test, y, y_test = split

    def row(method, accuracy, setting="", train_circuits="", test_circuits=""):
        return {"dataset": name, "seed": seed, "method": method, "accuracy": round(float(accuracy), 6),
                "setting": setting, "train_circuits": train_circuits, "test_circuits": test_circuits}

    rows = [row("Majority class", DummyClassifier().fit(x, y).score(x_test, y_test))]
    for method, grid in kernel_grids(config).items():
        search = tune(grid, x, y, config, seed)
        counts = circuits_needed(search, len(x), len(x_test)) if "Quantum" in method else ("", "")
        setting = "; ".join(f"{key.split('__')[1]}={value}" for key, value in sorted(search.best_params_.items()))
        rows.append(row(method, search.score(x_test, y_test), setting, *counts))
        if method == QUANTUM:
            rng = np.random.default_rng(seed)
            rows += [row(f"{QUANTUM}, {shots} shots", finite_shot_accuracy(search, split, shots, config, rng))
                     for shots in config["shots"]]
    return rows


def summarise(rows):
    """Markdown table: accuracy over the splits, and the difference from the RBF SVM on the same split."""
    groups = defaultdict(list)
    for row in rows:
        groups[row["dataset"], row["method"]].append(row["accuracy"])
    lines = ["| Data | Method | Mean test accuracy | Spread (std) | Min to max | Mean difference from RBF | Better / equal / worse than RBF |",
             "|---|---|---|---|---|---|---|"]
    for (name, method), values in groups.items():
        values, gap = np.array(values), np.array(values) - np.array(groups[name, "RBF SVM"])
        lines.append(f"| {name} | {method} | {values.mean():.3f} | {values.std():.3f} | "
                     f"{values.min():.3f} to {values.max():.3f} | {gap.mean():+.3f} | "
                     f"{(gap > 1e-9).sum()} / {(abs(gap) <= 1e-9).sum()} / {(gap < -1e-9).sum()} |")
    lines += ["", "| Data | Training entries | Test entries, median |", "|---|---|---|"]
    for name in dict.fromkeys(row["dataset"] for row in rows):
        used = [row for row in rows if row["dataset"] == name and row["method"] == QUANTUM]
        lines.append(f"| {name} | {used[0]['train_circuits']} | {np.median([r['test_circuits'] for r in used]):.0f} |")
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
    if args.command == "demo":
        for row in run_split("moons", config, args.seed):
            print(f"{row['method']:42s} test accuracy {row['accuracy']:.3f}  {row['setting']}")
    else:
        print(benchmark(config))


if __name__ == "__main__":
    main()
