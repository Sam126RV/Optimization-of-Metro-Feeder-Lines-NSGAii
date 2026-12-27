"""NSGA-II with operators that respect the station/stop structure of routes."""

from dataclasses import dataclass

import numpy as np

from .instance import Instance
from .routes import Route, Solution, build_solution, evaluate, repair


@dataclass(frozen=True)
class Settings:
    population: int = 100
    generations: int = 200
    crossover_rate: float = 0.8
    mutation_rate: float = 0.3
    route_mutation_rate: float = 0.4  # share of routes edited in a mutated solution
    strategy: str = "demand"
    seed: int = 42


@dataclass
class Result:
    solutions: list[Solution]  # non-dominated, sorted by passengers served
    objectives: np.ndarray  # columns: travel time (min), passengers served
    history: np.ndarray  # per generation: hypervolume, most passengers served
    initial_objectives: np.ndarray
    reference: tuple[float, float]  # hypervolume reference point


def non_dominated_fronts(costs: np.ndarray) -> list[np.ndarray]:
    """Split rows into Pareto fronts. All columns are minimised."""
    no_worse = (costs[:, None] <= costs[None]).all(axis=2)
    better = (costs[:, None] < costs[None]).any(axis=2)
    dominates = no_worse & better
    count = dominates.sum(axis=0)
    fronts = []
    left = np.ones(len(costs), dtype=bool)
    while left.any():
        front = np.flatnonzero(left & (count == 0))
        fronts.append(front)
        left[front] = False
        count = count - dominates[front].sum(axis=0)
    return fronts


def crowding_distance(costs: np.ndarray) -> np.ndarray:
    distance = np.zeros(len(costs))
    for column in costs.T:
        order = np.argsort(column, kind="stable")
        distance[order[[0, -1]]] = np.inf
        span = column[order[-1]] - column[order[0]]
        if span > 0:
            distance[order[1:-1]] += (column[order[2:]] - column[order[:-2]]) / span
    return distance


def rank_and_crowding(costs: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    rank = np.empty(len(costs), dtype=int)
    crowding = np.empty(len(costs))
    for level, front in enumerate(non_dominated_fronts(costs)):
        rank[front] = level
        crowding[front] = crowding_distance(costs[front])
    return rank, crowding


def hypervolume(costs: np.ndarray, reference: tuple[float, float]) -> float:
    """Area dominated by a set of two-objective points, up to `reference`."""
    points = costs[(costs < np.asarray(reference)).all(axis=1)]
    area, ceiling = 0.0, reference[1]
    for x, y in points[np.lexsort((points[:, 1], points[:, 0]))]:
        if y < ceiling:
            area += (reference[0] - x) * (ceiling - y)
            ceiling = y
    return area


def crossover(a: Route, b: Route, inst: Instance, rng: np.random.Generator) -> Route:
    """Join the start of `a` and the end of `b`, cutting both at a station."""
    cut_a = rng.choice([i for i, node in enumerate(a) if inst.is_station(node)])
    cut_b = rng.choice([i for i, node in enumerate(b) if inst.is_station(node)])
    return repair(a[:cut_a] + b[cut_b:], inst)


def mutate(route: Route, inst: Instance, rng: np.random.Generator) -> Route:
    """Swap one node for another of the same type (station or stop)."""
    i = int(rng.integers(len(route)))
    if inst.is_station(route[i]):
        new = int(rng.integers(inst.n_stations))
    else:
        new = int(rng.integers(inst.n_stations, inst.n_nodes))
    return repair(route[:i] + [new] + route[i + 1 :], inst)


def optimize(inst: Instance, settings: Settings = Settings()) -> Result:
    rng = np.random.default_rng(settings.seed)
    size = settings.population

    def costs_of(solutions):
        values = np.array([evaluate(s, inst) for s in solutions])
        return values * [1, -1]  # minimise time, maximise passengers

    population = [build_solution(inst, rng, settings.strategy) for _ in range(size)]
    costs = costs_of(population)
    initial = costs * [1, -1]
    reference = (float(costs[:, 0].max()) * 1.1, 0.0)
    history = []

    def record():
        history.append((hypervolume(costs, reference), -costs[:, 1].min()))

    record()
    for _ in range(settings.generations):
        rank, crowding = rank_and_crowding(costs)

        def pick():
            i, j = rng.integers(size, size=2)
            return population[min((i, j), key=lambda k: (rank[k], -crowding[k]))]

        children = []
        while len(children) < size:
            a, b = pick(), pick()
            if rng.random() < settings.crossover_rate:
                child = [crossover(r, s, inst, rng) for r, s in zip(a, b)]
            else:
                child = a
            if rng.random() < settings.mutation_rate:
                child = [
                    mutate(r, inst, rng)
                    if rng.random() < settings.route_mutation_rate
                    else r
                    for r in child
                ]
            children.append(child)

        population = population + children
        costs = np.vstack([costs, costs_of(children)])
        rank, crowding = rank_and_crowding(costs)
        keep = np.lexsort((-crowding, rank))[:size]
        population = [population[k] for k in keep]
        costs = costs[keep]
        record()

    front = non_dominated_fronts(costs)[0]
    _, unique = np.unique(costs[front], axis=0, return_index=True)
    front = front[unique]
    front = front[np.argsort(-costs[front, 1])]
    return Result(
        solutions=[population[k] for k in front],
        objectives=costs[front] * [1, -1],
        history=np.array(history),
        initial_objectives=initial,
        reference=reference,
    )
