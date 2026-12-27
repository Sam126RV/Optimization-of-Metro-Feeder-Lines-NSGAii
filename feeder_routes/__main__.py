"""Command line: python -m feeder_routes"""

import argparse
import csv
import json
from pathlib import Path

from .instance import load_instance, synthetic_instance
from .nsga2 import Settings, optimize
from .plots import plot_pareto, plot_routes
from .routes import STRATEGIES


def main() -> None:
    parser = argparse.ArgumentParser(prog="python -m feeder_routes", description=__doc__)
    parser.add_argument("--data", type=Path, help="folder with your own data")
    parser.add_argument("--out", type=Path, default=Path("results"))
    parser.add_argument("--strategy", choices=STRATEGIES, default="demand")
    parser.add_argument("--population", type=int, default=100)
    parser.add_argument("--generations", type=int, default=200)
    parser.add_argument("--buses", type=int, default=8)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    if args.data:
        inst = load_instance(args.data, n_buses=args.buses)
    else:
        inst = synthetic_instance(n_buses=args.buses)
    result = optimize(
        inst,
        Settings(
            population=args.population,
            generations=args.generations,
            strategy=args.strategy,
            seed=args.seed,
        ),
    )

    args.out.mkdir(parents=True, exist_ok=True)
    with open(args.out / "pareto.csv", "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["solution", "travel_time_min", "passengers_served"])
        for i, (time, served) in enumerate(result.objectives):
            writer.writerow([i, round(time, 1), int(served)])
    (args.out / "routes.json").write_text(json.dumps(result.solutions))
    plot_pareto(result, args.out / "pareto.png")
    time, served = result.objectives[-1]
    title = f"Highest-coverage solution: {served:.0f} passengers served"
    plot_routes(inst, result.solutions[-1], args.out / "routes.png", title)

    demand = inst.demand.sum()
    before = result.initial_objectives[:, 1].max()
    print(f"Demand:                 {demand:.0f} passengers")
    print(f"Best initial coverage:  {before:.0f} ({before / demand:.1%})")
    print(f"Best final coverage:    {served:.0f} ({served / demand:.1%})")
    print(f"Pareto solutions:       {len(result.solutions)}")
    print(f"Files written to:       {args.out}/")


if __name__ == "__main__":
    main()
