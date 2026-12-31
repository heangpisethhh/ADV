"""Activities 2 and 6: Dijkstra and A*, written from scratch."""
import heapq
import math
from dataclasses import dataclass, field


@dataclass
class Result:
    path: list                                   # [] when no route exists
    cost: float                                  # math.inf when no route exists
    visited: list = field(default_factory=list)  # nodes in the order visited


def dijkstra(graph, start, goal):
    """Always visit the node with the smallest cost so far, g(n)."""
    _check(graph, start, goal)
    cost = {start: 0}
    came_from = {}
    done = set()
    visited = []
    queue = [(0, 0, start)]  # (priority, tie-breaker, node)
    counter = 0

    while queue:
        _, _, node = heapq.heappop(queue)        # 1. PICK the closest node
        if node in done:
            continue                             # old, more expensive entry
        done.add(node)
        visited.append(node)
        if node == goal:
            return Result(_rebuild(came_from, goal), cost[goal], visited)

        for neighbor, weight in graph.neighbors(node).items():
            if neighbor in done:
                continue
            new_cost = cost[node] + weight
            if new_cost < cost.get(neighbor, math.inf):  # 2. RELAX
                cost[neighbor] = new_cost
                came_from[neighbor] = node
                counter += 1
                heapq.heappush(queue, (new_cost, counter, neighbor))
                                                 # 3. REPEAT
    return Result([], math.inf, visited)


def astar(graph, start, goal, heuristic):
    """Same as Dijkstra, but the priority is f(n) = g(n) + h(n).

    h(n) guesses the remaining cost to the goal. The path is guaranteed to be
    the shortest when h is consistent: h(a) <= weight(a, b) + h(b), h(goal) = 0.
    """
    _check(graph, start, goal)
    target = graph.coords[goal]
    cost = {start: 0}
    came_from = {}
    done = set()
    visited = []
    queue = [(heuristic(graph.coords[start], target), 0, start)]
    counter = 0

    while queue:
        _, _, node = heapq.heappop(queue)
        if node in done:
            continue
        done.add(node)
        visited.append(node)
        if node == goal:
            return Result(_rebuild(came_from, goal), cost[goal], visited)

        for neighbor, weight in graph.neighbors(node).items():
            if neighbor in done:
                continue
            new_cost = cost[node] + weight
            if new_cost < cost.get(neighbor, math.inf):
                cost[neighbor] = new_cost
                came_from[neighbor] = node
                counter += 1
                # The only real difference from Dijkstra: + h(n)
                priority = new_cost + heuristic(graph.coords[neighbor], target)
                heapq.heappush(queue, (priority, counter, neighbor))
    return Result([], math.inf, visited)


def _check(graph, start, goal):
    for node in (start, goal):
        if node not in graph:
            raise KeyError(f"Unknown node: {node}")


def _rebuild(came_from, goal):
    """Walk backwards from the goal to the start, then reverse."""
    path = [goal]
    while path[-1] in came_from:
        path.append(came_from[path[-1]])
    return path[::-1]


# ---------- heuristics ----------

def euclidean(a, b):
    """Straight line on a flat plane."""
    return math.hypot(a[0] - b[0], a[1] - b[1])


def manhattan(a, b):
    """Grid distance: only up, down, left and right moves."""
    return abs(a[0] - b[0]) + abs(a[1] - b[1])


def haversine(a, b):
    """Straight-line km between two (lat, lon) points on Earth."""
    lat1, lon1, lat2, lon2 = map(math.radians, (*a, *b))
    h = (math.sin((lat2 - lat1) / 2) ** 2
         + math.cos(lat1) * math.cos(lat2) * math.sin((lon2 - lon1) / 2) ** 2)
    return 2 * 6371 * math.asin(math.sqrt(h))
