"""Activity 4: the route finder.

    python main.py                              interactive
    python main.py "Old Airport" "Wat Phnom"    direct
"""
import sys
from city_map import build_city
from search import astar, dijkstra, haversine


def pick(places, question):
    while True:
        text = input(question).strip()
        if text.isdigit() and 1 <= int(text) <= len(places):
            return places[int(text) - 1]
        found = match(places, text)
        if found:
            return found
        print("  Not found (or not specific enough). Type a number or a name.")


def match(places, text):
    """Exact name first, then a unique partial match. Ignores case."""
    text = text.lower()
    exact = [p for p in places if p.lower() == text]
    partial = [p for p in places if text and text in p.lower()]
    hits = exact or partial
    return hits[0] if len(hits) == 1 else None


def show(name, graph, result):
    print(f"\n{name}")
    if not result.path:
        print("  No route exists.")
        return
    for a, b in zip(result.path, result.path[1:]):
        print(f"  {a} -> {b}  ({graph.neighbors(a)[b]:.2f} km)")
    print(f"  Total: {result.cost:.2f} km | "
          f"visited {len(result.visited)} of {len(graph)} places")


def main():
    graph = build_city()
    places = list(graph.edges)
    if len(sys.argv) == 3:
        start, goal = (match(places, a) for a in sys.argv[1:])
        if not start or not goal:
            sys.exit("Place not found. Options: " + ", ".join(places))
    elif len(sys.argv) == 1:
        for i, p in enumerate(places, 1):
            print(f"{i:>2}. {p}")
        start = pick(places, "\nStart: ")
        goal = pick(places, "Goal:  ")
    else:
        sys.exit(__doc__)

    show("Dijkstra", graph, dijkstra(graph, start, goal))
    show("A*", graph, astar(graph, start, goal, haversine))


if __name__ == "__main__":
    main()
