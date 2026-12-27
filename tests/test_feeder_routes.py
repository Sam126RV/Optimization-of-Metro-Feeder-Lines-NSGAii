import numpy as np
import pytest

from feeder_routes.instance import Instance, load_instance, synthetic_instance
from feeder_routes.nsga2 import (
    Settings,
    crossover,
    hypervolume,
    mutate,
    non_dominated_fronts,
    optimize,
)
from feeder_routes.routes import (
    STRATEGIES,
    arrival_times,
    build_solution,
    evaluate,
    repair,
)


@pytest.fixture
def tiny():
    """Station 0 and stops 1, 2. Every trip takes 10 minutes."""
    times = np.full((1, 3, 3), 10.0)
    times[0][np.diag_indices(3)] = 0
    demand = np.array([[0, 20, 30]])
    coords = np.array([[0, 0], [1, 0], [0, 1]])
    return Instance(coords, 1, times, demand, n_buses=1, capacity=35, horizon=60)


@pytest.fixture
def city():
    return synthetic_instance(n_stations=4, n_stops=20, n_buses=3)


def assert_valid(route, inst):
    assert inst.is_station(route[0]) and inst.is_station(route[-1])
    assert all(a != b for a, b in zip(route, route[1:]))
    assert arrival_times(route, inst)[-1] <= inst.horizon


def test_evaluate_limits_boarding_to_capacity(tiny):
    # 20 board at stop 1, only 15 seats are left at stop 2.
    # Stop 1 is 20 minutes from the station and stop 2 is 10.
    assert evaluate([[0, 1, 2, 0]], tiny) == (30, 35)


def test_evaluate_empties_the_bus_at_a_station(tiny):
    assert evaluate([[0, 1, 0, 2, 0]], tiny) == (20, 50)


def test_buses_share_demand(tiny):
    assert evaluate([[0, 1, 0], [0, 1, 0]], tiny)[1] == 20


def test_repair_removes_repeats_and_late_stops(tiny):
    assert repair([0, 1, 1, 0, 2], tiny) == [0, 1, 0]
    assert repair([0, 1, 0, 1, 0, 1, 2, 1, 0], tiny) == [0, 1, 0, 1, 0]


@pytest.mark.parametrize("strategy", STRATEGIES)
def test_built_routes_are_valid(city, strategy):
    rng = np.random.default_rng(0)
    for _ in range(10):
        solution = build_solution(city, rng, strategy)
        assert len(solution) == city.n_buses
        for route in solution:
            assert_valid(route, city)


def test_operators_keep_routes_valid(city):
    rng = np.random.default_rng(0)
    a, b, _ = build_solution(city, rng, "random")
    for _ in range(200):
        a, b = crossover(a, b, city, rng), mutate(b, city, rng)
        assert_valid(a, city)
        assert_valid(b, city)
        if len(a) == 1:
            a = build_solution(city, rng, "random")[0]


def test_non_dominated_fronts():
    costs = np.array([[1, 4], [2, 2], [4, 1], [3, 3], [5, 5]])
    assert [f.tolist() for f in non_dominated_fronts(costs)] == [[0, 1, 2], [3], [4]]


def test_hypervolume():
    costs = np.array([[1.0, 2.0], [2.0, 1.0], [2.0, 2.0]])
    assert hypervolume(costs, (3, 3)) == 3


def test_optimizer_improves_and_is_reproducible(city):
    settings = Settings(population=20, generations=15)
    first, second = optimize(city, settings), optimize(city, settings)
    assert np.array_equal(first.objectives, second.objectives)
    assert first.history[-1, 0] > first.history[0, 0]
    assert len(non_dominated_fronts(first.objectives * [1, -1])) == 1
    for solution, expected in zip(first.solutions, first.objectives):
        assert np.allclose(evaluate(solution, city), expected)


def test_load_instance_round_trip(city, tmp_path):
    flags = np.arange(city.n_nodes) < city.n_stations
    np.savetxt(
        tmp_path / "nodes.csv",
        np.column_stack([city.coords, flags]),
        delimiter=",",
        header="x,y,is_station",
        comments="",
    )
    np.savetxt(tmp_path / "demand.csv", city.demand, delimiter=",")
    for i, matrix in enumerate(city.travel_times):
        np.savetxt(tmp_path / f"travel_times_{i}.csv", matrix, delimiter=",")
    loaded = load_instance(tmp_path, n_buses=3)
    assert loaded.n_stations == city.n_stations
    assert np.allclose(loaded.travel_times, city.travel_times)
    assert np.array_equal(loaded.demand, city.demand)
