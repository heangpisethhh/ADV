"""Different graph structures for testing (activity 5)."""
import random
from graph import Graph
from search import euclidean


def grid(size, seed=0, max_weight=1.5, wall_rate=0.0):
    """City blocks. Each step costs 1 to max_weight. Walls are removed cells."""
    rng = random.Random(seed)
    corners = {(0, 0), (size - 1, size - 1)}
    g = Graph()
    for x in range(size):
        for y in range(size):
            if (x, y) in corners or rng.random() >= wall_rate:
                g.add_node((x, y), (x, y))
    for x, y in list(g.edges):
        for other in ((x + 1, y), (x, y + 1)):
            if other in g:
                g.add_edge((x, y), other, rng.uniform(1, max_weight))
    return g


def random_points(n, links, seed=0):
    """Random points, each linked to its `links` nearest points.
    Few links = sparse, many links = dense. Weight >= straight line."""
    rng = random.Random(seed)
    g = Graph()
    pts = [(rng.random() * 100, rng.random() * 100) for _ in range(n)]
    for i, p in enumerate(pts):
        g.add_node(i, p)
    for i, p in enumerate(pts):
        near = sorted((j for j in range(n) if j != i),
                      key=lambda j: euclidean(p, pts[j]))[:links]
        for j in near:
            if j not in g.neighbors(i):
                g.add_edge(i, j, euclidean(p, pts[j]) * rng.uniform(1, 1.5))
    return g


def tree(n, seed=0):
    """No cycles: exactly one path between any two nodes."""
    rng = random.Random(seed)
    g = Graph()
    g.add_node(0, (50, 50))
    for i in range(1, n):
        parent = rng.randrange(i)
        p = (rng.random() * 100, rng.random() * 100)
        g.add_node(i, p)
        g.add_edge(i, parent, euclidean(p, g.coords[parent]) * rng.uniform(1, 1.5))
    return g
