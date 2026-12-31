"""Activity 3: represent data as nodes and weighted edges (adjacency list)."""


class Graph:
    def __init__(self):
        self.edges = {}   # node -> {neighbor: weight}
        self.coords = {}  # node -> (x, y) or (lat, lon), used by A*

    def add_node(self, name, coord=None):
        self.edges.setdefault(name, {})
        if coord is not None:
            self.coords[name] = coord

    def add_edge(self, a, b, weight, directed=False):
        if weight < 0:
            raise ValueError("Dijkstra needs non-negative weights")
        self.add_node(a)
        self.add_node(b)
        self.edges[a][b] = weight
        if not directed:
            self.edges[b][a] = weight

    def neighbors(self, node):
        return self.edges[node]

    def __contains__(self, node):
        return node in self.edges

    def __len__(self):
        return len(self.edges)

    def edge_count(self):
        """Number of stored links (an undirected road counts twice)."""
        return sum(len(n) for n in self.edges.values())
