# Optimization of Metro Feeder Lines with NSGA-II

Many homes in the Monterrey Metropolitan Area (Mexico) are too far from a metro
station to walk. Feeder buses close that gap. This project designs feeder routes
with a multi-objective genetic algorithm that balances two goals:

- **serve more passengers**
- **spend less time travelling to a station**

The result is a set of trade-off solutions that a planner can choose from.

![Feeder routes on the synthetic city](docs/demo/routes.png)

*Highest-coverage solution for the made-up city included in this repository.*

## Paper

S. Ruelas-Valtierra, J. A. Lucio-Rojas and Y. Á. Ríos-Solís (2025).
[Optimization of Metro Feeder Lines in the Monterrey Metropolitan Area Using
Multi-objective Genetic Algorithms: Preliminary Evaluation](https://doi.org/10.1007/978-3-031-97913-2_7).
COMIA 2025, Communications in Computer and Information Science, vol. 2554,
pp. 78–92. Springer.

In the Monterrey study, the optimized network served about **28% more
passengers** with about **17% less travel time** than the current feeder
configuration with the same fleet size. These are modelled results on real data,
which this repository does not include.

## Quick start

Requires Python 3.10 or later.

```bash
git clone https://github.com/Sam126RV/Optimization-of-Metro-Feeder-Lines-NSGAii.git
cd Optimization-of-Metro-Feeder-Lines-NSGAii
pip install -r requirements.txt
python -m feeder_routes
```

The demo takes a few seconds and writes the routes, the Pareto front and two
figures to `results/`. Run `python -m feeder_routes --help` to see the options.

## Method

Each solution holds one route per bus. A route starts and ends at a metro station
and must fit in a six-hour morning shift. Buses carry up to 35 passengers, who
leave at the next station. Travel times and demand change every hour.

| Step | What it does |
|---|---|
| Initial routes | Random, demand-weighted or greedy (demand per minute of travel) |
| Crossover | Cuts both parents at a station, so each half stays a valid route |
| Mutation | Swaps a station for a station, or a stop for a stop |
| Selection | Non-dominated sorting and crowding distance (NSGA-II) |

## Demo results

The demo uses a made-up city with 8 stations, 60 stops, 8 buses and 3,628
passengers. After 200 generations, the final solutions serve more passengers in
far less travel time than the initial ones:

![Pareto front before and after optimization](docs/demo/pareto.png)

The starting strategy matters. This table shows the share of demand served by the
highest-coverage solution (mean ± standard deviation over 5 seeds):

| Start | Best initial coverage | Best final coverage |
|---|---|---|
| Random | 9.3% ± 1.1% | 21.4% ± 1.7% |
| Demand-weighted (default) | 20.2% ± 0.7% | 26.6% ± 1.4% |
| Greedy | 27.7% ± 0.7% | 30.4% ± 1.3% |

Run `python compare_strategies.py` to reproduce it (about 3 minutes).

## Data

The study combined census indicators (INEGI), socioeconomic levels (AMAI), the
PIMUS origin–destination survey and the locations of Metrorrey and Ecovía
stations. The survey contains individual trips, so no real data is published here.

To use your own data, follow the file format described in `load_instance` in
[`feeder_routes/instance.py`](feeder_routes/instance.py), then run:

```bash
python -m feeder_routes --data path/to/folder
```

## Scope

- This is a cleaned-up rewrite of the research notebooks. It follows the same
  approach, but it is not the exact code behind the published figures.
- The neural-network demand model from the study is not included.
- The demo measures travel times in straight lines with a road factor, not on a
  street network.

## Code

```
feeder_routes/
  instance.py   problem data, synthetic city and data loader
  routes.py     route construction, repair and evaluation
  nsga2.py      genetic algorithm
  plots.py      figures
tests/          unit tests (run with: python -m pytest)
```
