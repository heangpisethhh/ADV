"""Activity 5: tests.  Run: python -m unittest -v"""
import math
import random
import unittest
from city_map import build_city
from generators import grid, random_points, tree
from graph import Graph
from search import astar, dijkstra, euclidean, haversine, manhattan


def bellman_ford(graph, start):
    """A different, slower algorithm used as an independent answer key."""
    dist = {n: math.inf for n in graph.edges}
    dist[start] = 0
    changed = True
    while changed:
        changed = False
        for a in graph.edges:
            for b, w in graph.neighbors(a).items():
                if dist[a] + w < dist[b]:
                    dist[b] = dist[a] + w
                    changed = True
    return dist


class TestSearch(unittest.TestCase):
    def check(self, graph, heuristic, pairs=20):
        rng = random.Random(1)
        nodes = list(graph.edges)
        for _ in range(pairs):
            start, goal = rng.choice(nodes), rng.choice(nodes)
            answer = bellman_ford(graph, start)[goal]
            for r in (dijkstra(graph, start, goal),
                      astar(graph, start, goal, heuristic)):
                if answer == math.inf:
                    self.assertEqual((r.path, r.cost), ([], math.inf))
                    continue
                self.assertAlmostEqual(r.cost, answer)
                self.assertEqual((r.path[0], r.path[-1]), (start, goal))
                total = sum(graph.neighbors(a)[b]
                            for a, b in zip(r.path, r.path[1:]))
                self.assertAlmostEqual(total, answer)

    def test_hand_example(self):
        g = Graph()
        for a, b, w in [("A", "B", 4), ("A", "C", 2), ("C", "B", 1),
                        ("B", "D", 5), ("C", "D", 8)]:
            g.add_edge(a, b, w)
        r = dijkstra(g, "A", "D")
        self.assertEqual((r.path, r.cost), (["A", "C", "B", "D"], 8))

    def test_city(self):
        self.check(build_city(), haversine)

    def test_grid(self):
        self.check(grid(12), manhattan)

    def test_grid_with_walls(self):
        self.check(grid(12, wall_rate=0.3), manhattan)

    def test_sparse(self):
        self.check(random_points(120, 3), euclidean)

    def test_dense(self):
        self.check(random_points(80, 40), euclidean)

    def test_tree(self):
        self.check(tree(100), euclidean)

    def test_directed(self):
        g = Graph()
        g.add_edge("A", "B", 1, directed=True)
        self.assertEqual(dijkstra(g, "A", "B").cost, 1)
        self.assertEqual(dijkstra(g, "B", "A").path, [])

    def test_disconnected(self):
        g = Graph()
        g.add_node("A", (0, 0))
        g.add_node("B", (1, 1))
        self.assertEqual(dijkstra(g, "A", "B").cost, math.inf)
        self.assertEqual(astar(g, "A", "B", euclidean).cost, math.inf)

    def test_start_is_goal(self):
        r = dijkstra(build_city(), "ITC", "ITC")
        self.assertEqual((r.path, r.cost), (["ITC"], 0))

    def test_bad_input(self):
        with self.assertRaises(ValueError):
            Graph().add_edge("A", "B", -1)
        with self.assertRaises(KeyError):
            dijkstra(build_city(), "ITC", "Mars")


if __name__ == "__main__":
    unittest.main()
