"""Figures for a finished run."""

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from .instance import Instance
from .nsga2 import Result
from .routes import Solution


def plot_routes(inst: Instance, solution: Solution, path, title: str) -> None:
    fig, ax = plt.subplots(figsize=(9, 6.5))
    colors = plt.get_cmap("tab10")
    for i, route in enumerate(solution):
        xy = inst.coords[route]
        ax.plot(*xy.T, color=colors(i % 10), lw=1.4, alpha=0.75, label=f"Bus {i + 1}")
    stations, stops = np.split(inst.coords, [inst.n_stations])
    size = 12 + inst.demand[:, inst.n_stations :].sum(axis=0)
    ax.scatter(*stops.T, s=size, color="#555555", zorder=3, label="Stop (size = demand)")
    ax.scatter(
        *stations.T, s=110, marker="s", color="black", zorder=4, label="Metro station"
    )
    ax.set(title=title, xlabel="x", ylabel="y", aspect="equal")
    ax.legend(loc="center left", bbox_to_anchor=(1, 0.5), frameon=False, fontsize=8)
    _save(fig, path)


def plot_pareto(result: Result, path) -> None:
    fig, ax = plt.subplots(figsize=(7, 4.5))
    start, end = result.initial_objectives, result.objectives
    ax.scatter(start[:, 1], start[:, 0] / 60, s=14, color="#aaaaaa", label="Initial")
    ax.scatter(end[:, 1], end[:, 0] / 60, s=18, color="#1f77b4", label="Final Pareto front")
    ax.set(
        title="Trade-off between coverage and travel time",
        xlabel="Passengers served (more is better)",
        ylabel="Travel time to station (h, less is better)",
    )
    ax.legend(frameon=False)
    _save(fig, path)


def _save(fig, path) -> None:
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
