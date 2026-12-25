"""Command line: python -m routing {demo,benchmark}. Run from delivery-routing/."""

import argparse

from .benchmark import benchmark, load_config, problem_for
from .classical import exact, local_search
from .qaoa import run_arm
from .quantum import constrained_arm


def demo(config, seed):
    stops = config["stops"][0]
    problem = problem_for(config, stops, seed)
    order, minutes, count = exact(problem)
    print(f"One van, {stops} simulated stops, seed {seed}")
    print(f"exact search: order {order}, {minutes:.1f} minutes, {count} rounds scored")
    order, minutes, scored = local_search(problem)
    print(f"local search: order {order}, {minutes:.1f} minutes, {scored} rounds scored")
    for row in run_arm(constrained_arm(problem, 1.0), config, seed)[0]:
        print(f"QAOA, {row['layers']} layer(s): chance of the optimum per shot {row['p_optimal']:.4f} "
              f"(random valid round {1 / count:.4f}), found in {config['shots']} shots: {row['found_optimum']}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("demo", help="one small instance, printed").add_argument("--seed", type=int, default=0)
    commands.add_parser("benchmark", help="every instance; writes results/")
    args = parser.parse_args()
    config = load_config()
    if args.command == "demo":
        demo(config, args.seed)
    else:
        print(benchmark(config))


if __name__ == "__main__":
    main()
