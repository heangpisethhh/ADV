# Intelligent Graph Search: Dijkstra vs A*

A Python system that finds the shortest route between two places in Phnom Penh.
It implements Dijkstra's algorithm and A* from scratch, tests them on different
graph structures, and compares their execution time and path cost.

**Main result:** both algorithms always found the same path cost. A* was about
2 to 7 times faster on the sparse, dense and grid graphs, but slower on the tree
and on the small 20-place map.

![Cells visited by Dijkstra and A* on the same grid](results/3_explored.png)

*Same grid, same path cost. Dijkstra visits 1070 cells and A\* visits 118.*

## Contents
1. [Quick start](#1-quick-start)
2. [Required activities](#2-required-activities)
3. [Project structure](#3-project-structure)
4. [Theory](#4-theory)
5. [How the system works](#5-how-the-system-works)
6. [Testing](#6-testing)
7. [Benchmark](#7-benchmark)
8. [Use your own data](#8-use-your-own-data)
9. [Limitations and future work](#9-limitations-and-future-work)
10. [Conclusion](#10-conclusion)

## 1. Quick start

You need Python 3. The route finder and the tests use only the standard library.
The benchmark also needs `matplotlib` to draw its charts.

```bash
cd graph-search
python3 -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

| Command | What it does |
|---|---|
| `python main.py` | Lists the places and asks for a start and a goal |
| `python main.py "Old Airport" "Wat Phnom"` | Finds that route directly |
| `python -m unittest -v` | Runs the tests |
| `python benchmark.py` | Compares both algorithms and rewrites `results/` |

Place names ignore upper and lower case. Part of a name works too if only one
place matches, such as `koh` for Koh Pich.

**Example**

```text
$ python main.py "Old Airport" "Wat Phnom"

Dijkstra
  Old Airport -> RUPP  (7.35 km)
  RUPP -> ITC  (1.12 km)
  ITC -> Central Market  (3.19 km)
  Central Market -> Wat Phnom  (0.99 km)
  Total: 12.65 km | visited 13 of 20 places

A*
  Old Airport -> RUPP  (7.35 km)
  RUPP -> ITC  (1.12 km)
  ITC -> Central Market  (3.19 km)
  Central Market -> Wat Phnom  (0.99 km)
  Total: 12.65 km | visited 6 of 20 places
```

## 2. Required activities

| # | Activity | Where |
|---|---|---|
| 1 | Study graph theory and Dijkstra's algorithm | [Theory](#4-theory) |
| 2 | Implement the algorithm using Python | `search.py` |
| 3 | Represent data as nodes and weighted edges | `graph.py`, `city_map.py` |
| 4 | Develop a system to calculate the shortest path | `main.py` |
| 5 | Test with different graph structures | `generators.py`, `test_search.py` |
| 6 | Compare Dijkstra with A* | `benchmark.py`, `results/` |

## 3. Project structure

```text
graph-search/
├── graph.py          Graph class (adjacency list)
├── search.py         Dijkstra, A* and the three heuristics
├── city_map.py       Phnom Penh map: 20 places, 29 roads
├── main.py           Route finder for the terminal
├── generators.py     Builds grid, sparse, dense and tree graphs
├── test_search.py    11 tests
├── benchmark.py      Time and cost comparison, tables and charts
├── requirements.txt
└── results/          CSV tables and PNG charts from the benchmark
```

## 4. Theory

### Graphs
A graph is **G = (V, E)**: a set of nodes V joined by a set of edges E. In a
weighted graph, each edge has a cost.

| Graph term | In this project |
|---|---|
| Node | A place, such as ITC |
| Edge | A road between two places |
| Weight | Road length in km |
| Path | A route from start to goal |
| Path cost | Total km of the route |

The graph is stored as an **adjacency list**: each node keeps only its own
neighbors. This needs O(V + E) memory, while a full matrix needs O(V²).

### Dijkstra's algorithm
Imagine water spreading from the start along every road at the same speed. The
first time it reaches a place, it came by the shortest route.

1. **Pick** the unvisited node with the smallest cost so far, g(n).
2. **Relax** its neighbors: if going through this node is cheaper, save the new
   cost.
3. **Repeat** until the goal is picked.

Worked example, from A to D, with roads A–B 4, A–C 2, C–B 1, B–D 5 and C–D 8:

| Visit | A | B | C | D |
|---|---|---|---|---|
| start | 0 | ∞ | ∞ | ∞ |
| A | 0 | 4 | 2 | ∞ |
| C | 0 | **3** | 2 | 10 |
| B | 0 | 3 | 2 | **8** |
| D | 0 | 3 | 2 | 8 |

The shortest path is A → C → B → D, with cost 8.

**Weights cannot be negative.** Dijkstra assumes that a visited node can never
become cheaper later, and a negative edge would break that. `Graph.add_edge`
rejects negative weights.

### A* search
A* works the same way, but it also estimates how far each node is from the goal:

```text
f(n) = g(n) + h(n)

g(n) = real cost from the start to n
h(n) = estimated cost from n to the goal (the heuristic)
```

Dijkstra spreads in every direction, while A* leans towards the goal. If
h(n) = 0 everywhere, A* becomes Dijkstra.

| Heuristic | Used for | Meaning |
|---|---|---|
| Haversine | Phnom Penh map | Straight-line km on Earth |
| Euclidean | Tree, sparse, dense | Straight line on a flat plane |
| Manhattan | Grids | Up, down, left and right moves only |

### Why A* still finds the shortest path
The heuristic must be **consistent**: for every edge from a to b,

```text
h(a) <= weight(a, b) + h(b)     and     h(goal) = 0
```

This also means that h never guesses more than the real remaining cost. It holds
here because no edge is shorter than the straight-line (or grid) distance between
its two ends.

### Comparison

| | Dijkstra | A* |
|---|---|---|
| Priority | g(n) | g(n) + h(n) |
| Needs coordinates | No | Yes, for these heuristics |
| Shortest path guaranteed | Yes, if weights >= 0 | Yes, if h is also consistent |
| Worst-case time (binary heap) | O((V + E) log V) | Same, with a consistent h that is cheap to compute |
| Good for | No useful heuristic, or many goals | One goal with a good heuristic |

## 5. How the system works

1. `city_map.py` builds the graph from a list of places and roads.
2. `main.py` reads the start and the goal.
3. `search.py` runs Dijkstra and A*. Each returns a `Result` with the `path`, the
   `cost` and the `visited` nodes.
4. `main.py` prints each road, the total distance and the nodes visited.

Implementation details:

- **Priority queue:** `heapq` gives the node with the smallest priority.
- **Old entries:** when a node gets a cheaper cost, it is pushed again. The older
  entry is skipped when it comes out, because the node is already in `done`.
- **Tie-breaker:** a counter decides between equal priorities, so Python never
  has to compare the nodes themselves.
- **Rebuilding the path:** `came_from` stores the previous node of each node. The
  path is read backwards from the goal, then reversed.
- **No route:** the result is an empty path with infinite cost.

## 6. Testing

```bash
python -m unittest -v
```

All 11 tests pass. For the generated graphs and the city map, 20 random pairs per
graph are checked against **Bellman-Ford**, a different algorithm used as an
independent answer key. The tests also add up each path's edges to confirm that
the reported cost is correct.

| Structure or case | What it checks |
|---|---|
| Hand example | Same answer as the worked example above |
| Phnom Penh map | Real use case |
| Grid, grid with walls | Many equal-looking routes, blocked cells |
| Sparse, dense | Few and many edges per node |
| Tree | Only one path between two nodes |
| Directed graph | One-way edges (Dijkstra) |
| Disconnected graph | No route exists |
| Start is the goal | Cost is 0 |
| Bad input | Negative weight, unknown place |

## 7. Benchmark

### Method
- Each graph uses the same 30 random start and goal pairs for both algorithms.
- Each search is timed 5 times and the fastest is kept, to reduce noise.
- The tables show the average over the 30 pairs.
- Random seeds are fixed, so graphs and path costs are the same on every run.
  **Times change from one computer to another.**

### Different structures

| Graph | Nodes | Dijkstra (ms) | A* (ms) | Speedup | Dijkstra visited | A* visited | Same cost |
|---|---:|---:|---:|---:|---:|---:|:---:|
| Phnom Penh map | 20 | 0.008 | 0.012 | 0.64× | 11 | 6 | Yes |
| Tree | 2000 | 0.772 | 0.851 | 0.91× | 1034 | 884 | Yes |
| Sparse | 2000 | 1.163 | 0.586 | 1.98× | 1095 | 416 | Yes |
| Dense | 2000 | 10.582 | 1.452 | 7.29× | 1063 | 130 | Yes |
| Grid | 2025 | 1.152 | 0.490 | 2.35× | 1078 | 333 | Yes |
| Grid + walls | 2005 | 0.961 | 0.352 | 2.73× | 1019 | 278 | Yes |

A speedup below 1 means that A* was slower.

![Time and nodes visited for each graph structure](results/1_structures.png)

- **Path cost** was the same for every pair. A* saves work; it does not find a
  better path.
- **Dense graphs** gained the most. Every visited node has many edges to check, so
  each skipped node saves a lot of work.
- **The tree** gained little in visits. Its links join random points, so being
  close to the goal on the plane says little about being close in the tree.
- **The small map** has almost nothing to skip, so computing h(n) costs more time
  than it saves.

### Growing graph size

| Grid | Nodes | Dijkstra (ms) | A* (ms) | Speedup |
|---|---:|---:|---:|---:|
| 20×20 | 400 | 0.227 | 0.083 | 2.75× |
| 40×40 | 1600 | 0.915 | 0.430 | 2.13× |
| 60×60 | 3600 | 2.207 | 0.863 | 2.56× |
| 80×80 | 6400 | 4.639 | 2.033 | 2.28× |
| 100×100 | 10000 | 8.731 | 3.602 | 2.42× |
| 120×120 | 14400 | 10.533 | 3.705 | 2.84× |

![Execution time as the grid grows](results/2_scaling.png)

A* stayed 2 to 3 times faster at every size, so the time saved in ms grew with the
graph.

### What if the heuristic guesses too high?
Here h is multiplied by a number on a 50×50 grid. Above 1, h is no longer
guaranteed to stay below the real cost.

| h multiplied by | Nodes visited | Average extra cost | Worst extra cost |
|---:|---:|---:|---:|
| 0 (same as Dijkstra) | 1539 | 0% | 0% |
| 1 (normal A*) | 765 | 0% | 0% |
| 1.5 | 274 | 0.66% | 3.61% |
| 2 | 51 | 6.79% | 17.65% |
| 3 | 41 | 10.80% | 27.21% |

A bigger guess visits fewer nodes but gives longer paths. This is a trade-off
between speed and path quality.

## 8. Use your own data

**Add a place or a road** in `city_map.py`. The third value is the real distance
in km. Without it, the distance is estimated.

```python
PLACES = {
    ...
    "My Office": (11.5600, 104.9000),
}

ROADS = [
    ...
    ("My Office", "ITC", 1.4),
]
```

**Use the algorithms in your own code:**

```python
from graph import Graph
from search import dijkstra

g = Graph()
g.add_edge("A", "B", 4)
g.add_edge("A", "C", 2)
g.add_edge("C", "B", 1)
g.add_edge("B", "D", 5, directed=True)   # one-way

result = dijkstra(g, "A", "D")
print(result.path, result.cost)          # ['A', 'C', 'B', 'D'] 8
```

For A*, give each node coordinates with `g.add_node(name, (x, y))` and pass a
heuristic. No edge may be shorter than the heuristic distance between its ends.

## 9. Limitations and future work

- **Estimated map data:** coordinates are approximate, and road length is the
  straight line × 1.3. The routes are a demonstration, not real navigation.
- **Small map:** it has 20 places and 29 roads. OpenStreetMap data could provide
  the full road network.
- **Distance only:** there is no traffic, and all roads on the map are two-way.
  Using travel time would need a new heuristic: straight-line distance divided by
  the highest possible speed.
- **Possible extensions:** bidirectional search, routes with several stops, and a
  map interface.

## 10. Conclusion

Dijkstra and A* both find the shortest path. Dijkstra needs no extra information
and works with any non-negative weights. A* uses a heuristic to visit fewer nodes,
which made it clearly faster on the larger sparse, dense and grid graphs. The gain
depends on the graph: on a very small graph, or when the heuristic says little
about the real distance, Dijkstra can be faster.
