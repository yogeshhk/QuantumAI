"""Command line: python -m portfolio {demo,benchmark}. Run from portfolio-optimisation/."""

import argparse

from .benchmark import benchmark, load_config, problem_for
from .classical import exact, local_search
from .qaoa import run_arm
from .quantum import constrained_arm


def demo(config, seed):
    size = config["sizes"][0]
    problem = problem_for(config, size, seed)
    chosen, cost, count = exact(problem)
    print(f"Pick {size[1]} of {size[0]} simulated assets, seed {seed}")
    print(f"exact search: assets {chosen}, cost {cost:.5f}, {count} portfolios scored")
    chosen, cost, scored = local_search(problem)
    print(f"local search: assets {chosen}, cost {cost:.5f}, {scored} portfolios scored")
    for row in run_arm(constrained_arm(problem), config, seed)[0]:
        print(f"QAOA, {row['layers']} layer(s): chance of the optimum per shot {row['p_optimal']:.4f} "
              f"(random allowed choice {1 / count:.4f}), found in {config['shots']} shots: {row['found_optimum']}")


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
