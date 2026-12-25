"""Run every method on the same instances and write the results."""

import csv
import time
from pathlib import Path

import numpy as np
import yaml

from .classical import exact, local_search
from .data import make_portfolio
from .qaoa import TOL, build_circuit, gate_counts, run_arm, samples_for_99
from .quantum import constrained_arm, penalty_arm

ROOT = Path(__file__).resolve().parents[1]
FIELDS = ["size", "seed", "method", "layers", "qubits", "p_feasible", "p_optimal", "mean_gap", "samples_99",
          "found_optimum", "evaluations", "seconds", "sampled_on", "penalty_ok"]


def load_config(path=ROOT / "config.yaml"):
    return yaml.safe_load(Path(path).read_text(encoding="utf-8"))


def write_csv(path, rows, fields):
    path.parent.mkdir(exist_ok=True)
    with open(path, "w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        for row in rows:
            writer.writerow({key: f"{value:.6g}" if isinstance(value, float) else value for key, value in row.items()})


def problem_for(config, size, seed):
    return make_portfolio(size[0], size[1], seed, config["days"], config["risk_aversion"])


def tune_penalty(config, log=print):
    """Pick the penalty factor on instances that are not used in the comparison."""
    rows = []
    for factor in config["penalty_factors"]:
        for seed in config["tuning_seeds"]:
            arm = penalty_arm(problem_for(config, config["tuning_size"], seed), factor)
            row = run_arm(arm, {**config, "layers": config["tuning_layers"]}, seed)[0][-1]
            rows.append({"factor": factor, "seed": seed, "p_optimal": row["p_optimal"], "penalty_ok": row["penalty_ok"]})
    means = {}
    for factor in config["penalty_factors"]:
        mine = [row for row in rows if row["factor"] == factor]
        if all(row["penalty_ok"] for row in mine):
            means[factor] = float(np.mean([row["p_optimal"] for row in mine]))
    if not means:
        raise RuntimeError("no penalty factor is strong enough on the tuning instances")
    chosen = max(means, key=means.get)
    log(f"penalty factor {chosen}, chosen on {len(config['tuning_seeds'])} separate instances")
    return chosen, rows


def run_instance(config, size, seed, factor):
    """Every method on one instance."""
    problem = problem_for(config, size, seed)
    began = time.perf_counter()
    _, best, count = exact(problem)
    exact_seconds = time.perf_counter() - began
    began = time.perf_counter()
    _, local, scored = local_search(problem)
    local_seconds = time.perf_counter() - began
    kept = constrained_arm(problem)
    # Uniform random choice among allowed portfolios, with as many samples as the circuit has shots
    optimal = float(np.mean(kept.costs <= best + TOL))
    draws = np.random.default_rng([seed, 1]).integers(count, size=config["shots"])
    worst = kept.costs.max()
    rows = [
        {"method": "Exact search", "evaluations": count, "seconds": exact_seconds, "found_optimum": True},
        {"method": "Local search", "evaluations": scored, "seconds": local_seconds,
         "found_optimum": local <= best + TOL, "mean_gap": max(0.0, (local - best) / (worst - best))},
        {"method": "Random allowed choice", "evaluations": config["shots"],"p_feasible": 1.0, "p_optimal": optimal,
         "mean_gap": float((kept.costs.mean() - best) / (worst - best)), "samples_99": samples_for_99(optimal),
         "found_optimum": bool(kept.costs[draws].min() <= best + TOL)},
    ]
    gates = []
    for arm in (kept, penalty_arm(problem, factor)):
        arm_rows, angles = run_arm(arm, config, seed)
        rows += arm_rows
        for layers, params in angles.items():
            two_qubit, depth = gate_counts(build_circuit(arm, params))
            gates.append({"method": arm.name, "layers": layers, "qubits": arm.qubits,
                          "two_qubit_gates": two_qubit, "depth": depth})
    label = f"{size[0]} choose {size[1]}"
    return [{"size": label, "seed": seed, **row} for row in rows], [{"size": label, **row} for row in gates]


def summarise(rows, shots):
    """Markdown table, one line per size, method and depth."""
    lines = [f"| Size | Method | Layers | Obeys the rule | Chance of the optimum per sample (min to max) | Mean gap "
             f"| Samples for 99% | Optimum found ({shots} shots) | Evaluations |", "|---|---|---|---|---|---|---|---|---|"]
    groups = {}
    for row in rows:
        groups.setdefault((row["size"], row["method"], row.get("layers", "")), []).append(row)
    for (size, method, layers), mine in groups.items():
        found = f"{sum(row['found_optimum'] for row in mine)} of {len(mine)}"
        cells = ["", "", "", ""]
        if "p_optimal" in mine[0]:
            chance = [row["p_optimal"] for row in mine]
            cells = [f"{np.mean([row['p_feasible'] for row in mine]):.2f}",
                     f"{np.mean(chance):.4f} ({min(chance):.4f} to {max(chance):.4f})",
                     f"{np.mean([row['mean_gap'] for row in mine]):.3f}",
                     f"{np.median([row['samples_99'] for row in mine]):.0f}"]
        elif method != "Exact search":
            cells[2] = f"{np.mean([row['mean_gap'] for row in mine]):.3f}"
        tried = np.median([row["evaluations"] for row in mine])
        lines.append(f"| {size} | {method} | {layers} | " + " | ".join(cells) + f" | {found} | {tried:.0f} |")
    return "\n".join(lines) + "\n"


def benchmark(config, out=ROOT / "results", log=print):
    began = time.perf_counter()
    factor, tuning = tune_penalty(config, log)
    write_csv(out / "tuning.csv", tuning, ["factor", "seed", "p_optimal", "penalty_ok"])
    rows, gates = [], []
    for size in config["sizes"]:
        for seed in config["seeds"]:
            new_rows, new_gates = run_instance(config, size, seed, factor)
            rows += new_rows
            if seed == config["seeds"][0]:
                gates += new_gates
        log(f"{size[0]} choose {size[1]}: done, {time.perf_counter() - began:.0f} s so far")
    write_csv(out / "results.csv", rows, FIELDS)
    write_csv(out / "gates.csv", gates, ["size", "method", "layers", "qubits", "two_qubit_gates", "depth"])
    table = summarise(rows, config["shots"])
    (out / "summary.md").write_text(table, encoding="utf-8")
    return table
