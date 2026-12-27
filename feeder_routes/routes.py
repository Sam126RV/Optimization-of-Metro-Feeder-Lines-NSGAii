"""Route construction, repair and evaluation.

A solution is a list of routes, one per bus. A route is a list of node ids that
starts and ends at a metro station and fits inside the operating horizon.
"""

import numpy as np

from .instance import Instance

Route = list[int]
Solution = list[Route]
STRATEGIES = ("random", "demand", "greedy")


def arrival_times(route: Route, inst: Instance) -> list[float]:
    """Minutes since the start of service at which the bus reaches each node."""
    times = [0.0]
    for a, b in zip(route, route[1:]):
        now = times[-1]
        times.append(now + float(inst.travel_times[inst.hour(now), a, b]))
    return times


def repair(route: Route, inst: Instance) -> Route:
    """Drop repeated nodes and cut the route at its last station in the horizon."""
    clean = [node for i, node in enumerate(route) if i == 0 or node != route[i - 1]]
    times = arrival_times(clean, inst)
    end = max(
        i
        for i, node in enumerate(clean)
        if inst.is_station(node) and times[i] <= inst.horizon
    )
    return clean[: end + 1]


def evaluate(solution: Solution, inst: Instance) -> tuple[float, float]:
    """Return (travel time, passengers served).

    Travel time adds, for every stop visited, the minutes until the bus reaches
    the next station. Passengers board until the bus is full and leave at the
    next station. Demand is shared: a passenger is served by one bus only.
    """
    remaining = inst.demand.astype(float)
    total_time = served = 0.0
    visits = []
    for bus, route in enumerate(solution):
        times = arrival_times(route, inst)
        next_station_time = None
        for i in range(len(route) - 1, -1, -1):
            if inst.is_station(route[i]):
                next_station_time = times[i]
            else:
                total_time += next_station_time - times[i]
        visits += [(t, bus, i, node) for i, (t, node) in enumerate(zip(times, route))]

    # Process visits in clock order so that buses compete for the same demand.
    load = [0.0] * len(solution)
    for time, bus, _, node in sorted(visits):
        if inst.is_station(node):
            load[bus] = 0.0
            continue
        hour = inst.hour(time)
        boarding = min(inst.capacity - load[bus], remaining[hour, node])
        remaining[hour, node] -= boarding
        load[bus] += boarding
        served += boarding
    return total_time, served


def build_solution(
    inst: Instance, rng: np.random.Generator, strategy: str = "demand"
) -> Solution:
    """Build one solution.

    random  next node chosen uniformly
    demand  next stop chosen with probability proportional to waiting demand
    greedy  next stop chosen from the top 25% by demand per minute of travel

    The last two send the bus to a nearby station once it is full.
    """
    if strategy not in STRATEGIES:
        raise ValueError(f"strategy must be one of {STRATEGIES}")
    remaining = inst.demand.astype(float)
    solution = []
    for _ in range(inst.n_buses):
        route = [int(rng.integers(inst.n_stations))]
        time = load = 0.0
        while time <= inst.horizon:
            here, hour = route[-1], inst.hour(time)
            minutes = inst.travel_times[hour, here]
            if strategy == "random":
                node = int(rng.integers(inst.n_nodes))
            elif load >= inst.capacity:
                nearest = np.argsort(minutes[: inst.n_stations])[:5]
                node = int(rng.choice(nearest))
            else:
                node = _next_stop(remaining[hour], minutes, inst, rng, strategy)
            if node == here:
                continue
            time += float(minutes[node])
            route.append(node)
            if inst.is_station(node):
                load = 0.0
            else:
                slot = inst.hour(time)
                boarding = min(inst.capacity - load, remaining[slot, node])
                remaining[slot, node] -= boarding
                load += boarding
        solution.append(repair(route, inst))
    return solution


def _next_stop(waiting, minutes, inst, rng, strategy) -> int:
    stops = np.arange(inst.n_stations, inst.n_nodes)
    score = waiting[stops].copy()
    if strategy == "greedy":
        score /= np.maximum(minutes[stops], 1e-9)
    score[minutes[stops] == 0] = 0  # the current stop
    if score.sum() == 0:
        return int(rng.integers(inst.n_nodes))
    if strategy == "demand":
        return int(rng.choice(stops, p=score / score.sum()))
    top = np.argsort(score)[-max(1, len(stops) // 4) :]
    return int(rng.choice(stops[top]))
