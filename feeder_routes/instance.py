"""Problem data: nodes, hourly travel times and hourly demand."""

from dataclasses import dataclass
from pathlib import Path

import numpy as np


@dataclass(frozen=True)
class Instance:
    """Nodes 0..n_stations-1 are metro stations; the rest are bus stops."""

    coords: np.ndarray  # (nodes, 2), kilometres or degrees; only used for plots
    n_stations: int
    travel_times: np.ndarray  # (hours, nodes, nodes), minutes
    demand: np.ndarray  # (hours, nodes), passengers; zero at stations
    n_buses: int = 8
    capacity: int = 35
    horizon: float = 360.0  # minutes of operation, e.g. 06:00-12:00

    def __post_init__(self):
        n = len(self.coords)
        hours = len(self.demand)
        if not 0 < self.n_stations < n:
            raise ValueError("need at least one station and one stop")
        if self.demand.shape != (hours, n):
            raise ValueError("demand must have shape (hours, nodes)")
        if self.travel_times.shape != (hours, n, n):
            raise ValueError("travel_times must have shape (hours, nodes, nodes)")
        if (self.travel_times < 0).any() or (self.demand < 0).any():
            raise ValueError("travel times and demand cannot be negative")
        if self.demand[:, : self.n_stations].any():
            raise ValueError("demand must be zero at stations")

    @property
    def n_nodes(self) -> int:
        return len(self.coords)

    def is_station(self, node: int) -> bool:
        return node < self.n_stations

    def hour(self, minute: float) -> int:
        """Hour slot for a time, clamped to the last slot with data."""
        return min(int(minute // 60), len(self.demand) - 1)


def synthetic_instance(
    n_stations: int = 8, n_stops: int = 60, n_buses: int = 8, seed: int = 42
) -> Instance:
    """Build a made-up city: one metro line crossing scattered bus stops.

    It contains no real locations, trips or survey records.
    """
    rng = np.random.default_rng(seed)
    x = np.linspace(-9, 9, n_stations)
    stations = np.column_stack([x, 1.5 * np.sin(x / 4)])
    stops = rng.uniform([-12, -8], [12, 8], size=(n_stops, 2))
    coords = np.vstack([stations, stops])

    road_factor, speed_kmh, dwell_min = 1.3, 25, 1.0
    km = np.linalg.norm(coords[:, None] - coords[None], axis=2) * road_factor
    base = km / speed_kmh * 60 + dwell_min
    np.fill_diagonal(base, 0)
    congestion = np.array([1.1, 1.5, 1.4, 1.1, 1.0, 1.1])  # 06:00 to 11:59
    travel_times = congestion[:, None, None] * base

    peak = np.array([0.8, 1.6, 1.3, 0.8, 0.6, 0.9])
    daily = rng.gamma(shape=2.0, scale=5.0, size=n_stops)
    demand = np.zeros((len(peak), len(coords)), dtype=int)
    demand[:, n_stations:] = rng.poisson(peak[:, None] * daily)
    return Instance(coords, n_stations, travel_times, demand, n_buses=n_buses)


def load_instance(folder: str | Path, **settings) -> Instance:
    """Load your own data from `folder`.

    nodes.csv            header `x,y,is_station`; stations first
    demand.csv           no header; one row per hour, one column per node
    travel_times_<i>.csv no header; node-by-node minutes for hour slot i = 0, 1...
    """
    folder = Path(folder)
    nodes = np.loadtxt(folder / "nodes.csv", delimiter=",", skiprows=1, ndmin=2)
    is_station = nodes[:, 2].astype(bool)
    n_stations = int(is_station.sum())
    if not is_station[:n_stations].all():
        raise ValueError("list all stations before the stops in nodes.csv")
    demand = np.loadtxt(folder / "demand.csv", delimiter=",", ndmin=2)
    travel_times = np.stack(
        [
            np.loadtxt(folder / f"travel_times_{i}.csv", delimiter=",", ndmin=2)
            for i in range(len(demand))
        ]
    )
    return Instance(nodes[:, :2], n_stations, travel_times, demand, **settings)
