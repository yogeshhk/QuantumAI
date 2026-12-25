"""Command line: python -m neighbours {demo,benchmark}. Run from nearest-neighbours/."""

import argparse
import csv
from collections import defaultdict
from pathlib import Path

import numpy as np
import yaml

from .core import DISTANCES, fidelity, load_split, measured_distance, prepare, tune, vote

PROJECT = Path(__file__).resolve().parents[1]
CIRCUITS = ("overlap", "swap test")


def load_config():
    return yaml.safe_load((PROJECT / "config.yaml").read_text(encoding="utf-8"))


def run_split(name, config, seed):
    """Every method on one split. Returns one dict per row of results.csv."""
    x, x_test, y, y_test = load_split(name, config, seed)
    rows, predictions, chosen = [], {}, {}

    def add(method, setting, accuracy, agreement=""):
        rescale, k = setting
        rows.append({"dataset": name, "seed": seed, "method": method, "rescaled": rescale, "k": k,
                     "accuracy": round(float(accuracy), 6), "same_answer_as_cosine": agreement,
                     "train_rows": len(x), "test_rows": len(x_test)})

    add("Majority class", ("", ""), np.mean(y_test == np.bincount(y).argmax()))
    for method, distance in DISTANCES.items():
        rescale, k = chosen[method] = tune(distance, x, y, config, seed)
        train, test = prepare(x, x_test, rescale)
        predictions[method] = vote(distance(test, train), y, k)
        same = "" if method != "Quantum, exact" else round(float(np.mean(predictions[method] == predictions["Cosine"])), 6)
        add(method, chosen[method], np.mean(predictions[method] == y_test), same)

    # The noisy runs keep the settings and the prepared rows of the exact quantum method, the last one in the loop
    exact, rng = fidelity(test, train), np.random.default_rng(seed)
    for circuit in CIRCUITS:
        for shots in config["shots"]:
            scores = [np.mean(vote(measured_distance(exact, shots, circuit, rng), y, k) == y_test)
                      for _ in range(config["repeats"])]
            add(f"Quantum, {circuit}, {shots} shots", (rescale, k), np.mean(scores))
    return rows


def summarise(rows):
    """Markdown table: accuracy over the splits, and the measurements one new row costs."""
    groups = defaultdict(list)
    for row in rows:
        groups[row["dataset"], row["method"]].append(row)
    lines = ["| Data | Method | Mean test accuracy | Spread (std) | Min to max | Difference from Euclidean | Measurements to classify one row |",
             "|---|---|---|---|---|---|---|"]
    for (name, method), group in groups.items():
        values = np.array([row["accuracy"] for row in group])
        base = np.array([row["accuracy"] for row in groups[name, "Euclidean"]])
        cost = f"{int(method.split()[-2]) * group[0]['train_rows']:,}" if method.endswith("shots") else ""
        lines.append(f"| {name} | {method} | {values.mean():.3f} | {values.std():.3f} | "
                     f"{values.min():.3f} to {values.max():.3f} | {(values - base).mean():+.3f} | {cost} |")
    lines.append("")
    for name in dict.fromkeys(row["dataset"] for row in rows):
        same = [row["same_answer_as_cosine"] for row in groups[name, "Quantum, exact"]]
        raw = {method: sum(row["rescaled"] is False for row in groups[name, method]) for method in DISTANCES}
        lines.append(f"- {name}: splits on which the features were used as measured, without rescaling: "
                     + ", ".join(f"{method} {count}" for method, count in raw.items()) + f" (of {len(same)}).")
        lines.append(f"- {name}: the exact quantum method and cosine give the same answer on {np.mean(same):.1%} of test rows.")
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
    commands.add_parser("demo", help="one split of iris, printed").add_argument("--seed", type=int, default=0)
    commands.add_parser("benchmark", help="every split; writes results/")
    args = parser.parse_args()
    config = load_config()
    if args.command == "demo":
        for row in run_split("iris", config, args.seed):
            print(f"{row['method']:34s} k {row['k']!s:3s} test accuracy {row['accuracy']:.3f}")
    else:
        print(benchmark(config))


if __name__ == "__main__":
    main()
