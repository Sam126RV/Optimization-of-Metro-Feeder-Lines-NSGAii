"""Compare the three ways of building the initial population, over several seeds."""

import numpy as np

from feeder_routes.instance import synthetic_instance
from feeder_routes.nsga2 import Settings, optimize
from feeder_routes.routes import STRATEGIES

SEEDS = range(5)

inst = synthetic_instance()
total = inst.demand.sum()
print("| Start | Best initial coverage | Best final coverage |")
print("|---|---|---|")
for strategy in STRATEGIES:
    runs = [optimize(inst, Settings(strategy=strategy, seed=s)) for s in SEEDS]
    first = np.array([r.initial_objectives[:, 1].max() for r in runs]) / total
    last = np.array([r.objectives[:, 1].max() for r in runs]) / total
    cells = [f"{v.mean():.1%} ± {v.std(ddof=1):.1%}" for v in (first, last)]
    print(f"| {strategy} | " + " | ".join(cells) + " |")
