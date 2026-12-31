"""A small Phnom Penh map.

Coordinates are approximate. Road length is ESTIMATED as straight line x 1.3.
To use a real distance, put the km as a third value: ("ITC", "RUPP", 1.1).
A real road is never shorter than the straight line, so A* stays correct.
"""
from graph import Graph
from search import haversine

ROAD_FACTOR = 1.3

PLACES = {
    "Wat Phnom": (11.5761, 104.9231),
    "Night Market": (11.5745, 104.9270),
    "Central Market": (11.5696, 104.9210),
    "Royal Palace": (11.5637, 104.9310),
    "Independence Monument": (11.5564, 104.9282),
    "Orussey Market": (11.5640, 104.9145),
    "Olympic Stadium": (11.5583, 104.9120),
    "Tuol Sleng": (11.5494, 104.9176),
    "Russian Market": (11.5404, 104.9152),
    "Aeon Mall 1": (11.5480, 104.9335),
    "Koh Pich": (11.5500, 104.9400),
    "Chbar Ampov": (11.5330, 104.9370),
    "Stueng Mean Chey": (11.5370, 104.8950),
    "ITC": (11.5704, 104.8985),
    "RUPP": (11.5690, 104.8907),
    "TK Avenue": (11.5800, 104.8990),
    "Camko City": (11.5900, 104.8980),
    "Aeon Sen Sok": (11.5990, 104.8840),
    "Chroy Changvar Bridge": (11.5880, 104.9240),
    "Old Airport": (11.5466, 104.8441),
}

ROADS = [
    ("Wat Phnom", "Night Market"), ("Wat Phnom", "Central Market"),
    ("Wat Phnom", "Chroy Changvar Bridge"), ("Wat Phnom", "TK Avenue"),
    ("Night Market", "Royal Palace"), ("Central Market", "Royal Palace"),
    ("Central Market", "Orussey Market"), ("Central Market", "ITC"),
    ("Royal Palace", "Independence Monument"),
    ("Independence Monument", "Orussey Market"),
    ("Independence Monument", "Tuol Sleng"),
    ("Independence Monument", "Aeon Mall 1"),
    ("Aeon Mall 1", "Koh Pich"), ("Aeon Mall 1", "Chbar Ampov"),
    ("Orussey Market", "Olympic Stadium"), ("Olympic Stadium", "Tuol Sleng"),
    ("Olympic Stadium", "ITC"), ("Olympic Stadium", "Stueng Mean Chey"),
    ("Tuol Sleng", "Russian Market"), ("Russian Market", "Chbar Ampov"),
    ("Russian Market", "Stueng Mean Chey"),
    ("Stueng Mean Chey", "Old Airport"), ("ITC", "RUPP"),
    ("ITC", "TK Avenue"), ("RUPP", "Old Airport"),
    ("RUPP", "Aeon Sen Sok"), ("TK Avenue", "Camko City"),
    ("Camko City", "Aeon Sen Sok"), ("Camko City", "Chroy Changvar Bridge"),
]


def build_city():
    g = Graph()
    for name, coord in PLACES.items():
        g.add_node(name, coord)
    for a, b, *km in ROADS:
        g.add_edge(a, b, km[0] if km else
                   round(haversine(PLACES[a], PLACES[b]) * ROAD_FACTOR, 2))
    return g
