"""Activity 6: compare Dijkstra with A* on time and path cost.

Run: python benchmark.py     (writes the results/ folder)
"""
import csv
import math
import os
import random
import statistics
import time

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from city_map import build_city
from generators import grid, random_points, tree
from search import astar, dijkstra, euclidean, haversine, manhattan

BLUE, ORANGE = "#257de0", "#f47230"
INK, MUTED, LINE, PALE = "#0b0b0b", "#52514e", "#e1e0d9", "#f0efec"
PAIRS, REPEATS = 30, 5
OUT = "results"


def best_time(run):
    """Fastest of several runs, in ms. The minimum has the least noise."""
    times = []
    for _ in range(REPEATS):
        t = time.perf_counter()
        run()
        times.append(time.perf_counter() - t)
    return min(times) * 1000


def compare(name, graph, heuristic):
    """Average both algorithms over the same random start/goal pairs."""
    rng = random.Random(7)
    nodes = list(graph.edges)
    rows = []
    while len(rows) < PAIRS:
        s, t = rng.sample(nodes, 2)
        d, a = dijkstra(graph, s, t), astar(graph, s, t, heuristic)
        if not d.path:
            continue  # no route: nothing to compare
        rows.append((best_time(lambda: dijkstra(graph, s, t)),
                     best_time(lambda: astar(graph, s, t, heuristic)),
                     len(d.visited), len(a.visited), d.cost, a.cost))
    dt, at, dv, av, dc, ac = (statistics.mean(c) for c in zip(*rows))
    return {"graph": name, "nodes": len(graph), "links": graph.edge_count(),
            "dijkstra_ms": round(dt, 4), "astar_ms": round(at, 4),
            "speedup": round(dt / at, 2),
            "dijkstra_visited": round(dv, 1), "astar_visited": round(av, 1),
            "dijkstra_cost": round(dc, 4), "astar_cost": round(ac, 4),
            "same_cost": all(math.isclose(r[4], r[5]) for r in rows)}


def save_csv(filename, rows):
    with open(os.path.join(OUT, filename), "w", newline="") as f:
        w = csv.DictWriter(f, rows[0])
        w.writeheader()
        w.writerows(rows)


def clean(ax):
    ax.spines[["top", "right", "left"]].set_visible(False)
    ax.spines["bottom"].set_color(LINE)
    ax.tick_params(length=0, colors=MUTED)
    ax.set_axisbelow(True)


def bar_chart(rows):
    fig, axes = plt.subplots(1, 2, figsize=(12, 5.2), sharey=True)
    ys = range(len(rows))
    for ax, key, title, fmt in ((axes[0], "ms", "Average time (ms)", "{:.3f}"),
                           (axes[1], "visited", "Average nodes visited", "{:.0f}")):
        for off, algo, color, label in ((-.2, "dijkstra", BLUE, "Dijkstra"),
                                        (.2, "astar", ORANGE, "A*")):
            vals = [r[f"{algo}_{key}"] for r in rows]
            bars = ax.barh([y + off for y in ys], vals, .36, color=color, label=label)
            ax.bar_label(bars, [fmt.format(v) for v in vals], padding=4,
                         color=MUTED, fontsize=9)
        ax.set_title(title, loc="left", color=INK, fontsize=12)
        clean(ax)
        ax.set_xticks([])
        ax.margins(x=.12)
    axes[0].set_yticks(list(ys), [f"{r['graph']}\n{r['nodes']} nodes" for r in rows])
    axes[0].invert_yaxis()
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper right", ncols=2, frameon=False)
    fig.suptitle("Dijkstra vs A* on different graph structures",
                 x=.01, ha="left", color=INK, fontsize=14, weight="bold")
    fig.tight_layout()
    fig.savefig(f"{OUT}/1_structures.png", dpi=160)
    plt.close(fig)


def scaling_chart(rows):
    fig, ax = plt.subplots(figsize=(8, 4.8))
    for key, color, label in (("dijkstra_ms", BLUE, "Dijkstra"),
                              ("astar_ms", ORANGE, "A*")):
        xs, ys = [r["nodes"] for r in rows], [r[key] for r in rows]
        ax.plot(xs, ys, color=color, lw=2, marker="o", ms=7, label=label)
        ax.annotate(f"{label}  {ys[-1]:.1f} ms", (xs[-1], ys[-1]), xytext=(9, 0),
                    textcoords="offset points", va="center", color=INK)
    clean(ax)
    ax.grid(axis="y", color=LINE, lw=.8)
    ax.set_xlim(0, rows[-1]["nodes"] * 1.22)
    ax.set_ylim(-.3)
    ax.set_xlabel("Nodes in the grid", color=MUTED)
    ax.set_ylabel("Average time (ms)", color=MUTED)
    ax.set_title("How time grows with graph size", loc="left", color=INK,
                 fontsize=14, weight="bold")
    ax.legend(frameon=False, loc="upper left")
    fig.tight_layout()
    fig.savefig(f"{OUT}/2_scaling.png", dpi=160)
    plt.close(fig)


def explored_chart():
    """Show which cells each algorithm visits on the same maze-like grid."""
    size = 45
    g = grid(size, seed=3, max_weight=1.1, wall_rate=.2)
    start, goal = (8, 22), (36, 22)
    for c in (start, goal):
        assert c in g, "start/goal is a wall, pick another seed"
    fig, axes = plt.subplots(1, 2, figsize=(11, 6))
    for ax, name, color, r in (
            (axes[0], "Dijkstra", BLUE, dijkstra(g, start, goal)),
            (axes[1], "A*", ORANGE, astar(g, start, goal, manhattan))):
        img = [[matplotlib.colors.to_rgb(PALE if (x, y) in g else "#898781")
                for x in range(size)] for y in range(size)]
        for x, y in r.visited:
            img[y][x] = tuple(.55 + .45 * c for c in matplotlib.colors.to_rgb(color))
        ax.imshow(img, origin="lower")
        ax.plot(*zip(*r.path), color=INK, lw=2.5)
        for (x, y), text in ((start, "Start"), (goal, "Goal")):
            ax.plot(x, y, "o", ms=9, color=INK, mec="white", mew=2)
            ax.annotate(text, (x, y), xytext=(0, 10), textcoords="offset points",
                        ha="center", color=INK, weight="bold",
                        bbox=dict(fc="white", ec="none", pad=1.5))
        ax.set_title(f"{name}: visited {len(r.visited)} cells, cost {r.cost:.2f}",
                     loc="left", color=INK, fontsize=12)
        ax.axis("off")
    fig.suptitle("Colored = visited, gray = wall, black line = shortest path",
                 x=.02, ha="left", color=MUTED, fontsize=11)
    fig.tight_layout(rect=(0, 0, 1, .97))
    fig.savefig(f"{OUT}/3_explored.png", dpi=160)
    plt.close(fig)


def bad_heuristic():
    """Multiply h to break the guarantee: faster, but the path can cost more."""
    g = grid(50, seed=5, max_weight=3)
    rng = random.Random(7)
    pairs = [rng.sample(list(g.edges), 2) for _ in range(PAIRS)]
    rows = []
    for k in (0, 1, 1.5, 2, 3):
        extra, visited = [], []
        for s, t in pairs:
            best = dijkstra(g, s, t).cost
            r = astar(g, s, t, lambda a, b: k * manhattan(a, b))
            extra.append((r.cost / best - 1) * 100)
            visited.append(len(r.visited))
        rows.append({"h_multiplier": k, "avg_visited": round(statistics.mean(visited), 1),
                     "avg_extra_cost_%": round(statistics.mean(extra), 2),
                     "worst_extra_cost_%": round(max(extra), 2)})
    return rows


def table(rows):
    keys = list(rows[0])
    widths = [max(len(k), *(len(str(r[k])) for r in rows)) for k in keys]
    for line in [keys] + [[r[k] for k in keys] for r in rows]:
        print("  ".join(str(v).rjust(w) for v, w in zip(line, widths)))
    print()


def main():
    os.makedirs(OUT, exist_ok=True)
    print("1. Different structures")
    structures = [
        compare("Phnom Penh map", build_city(), haversine),
        compare("Tree", tree(2000), euclidean),
        compare("Sparse", random_points(2000, 4), euclidean),
        compare("Dense", random_points(2000, 60), euclidean),
        compare("Grid", grid(45), manhattan),
        compare("Grid + walls", grid(50, wall_rate=.2), manhattan),
    ]
    table(structures)
    print("2. Growing grid")
    scaling = [compare(f"{n}x{n}", grid(n), manhattan) for n in (20, 40, 60, 80, 100, 120)]
    table(scaling)
    print("3. What if h guesses too high?")
    bad = bad_heuristic()
    table(bad)

    save_csv("structures.csv", structures)
    save_csv("scaling.csv", scaling)
    save_csv("heuristic.csv", bad)
    bar_chart(structures)
    scaling_chart(scaling)
    explored_chart()
    print(f"Saved tables and charts in {OUT}/")


if __name__ == "__main__":
    main()
