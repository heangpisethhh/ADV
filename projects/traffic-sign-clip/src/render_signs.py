"""
Step 2a - Draw a clean template image for every sign class.

WHY: synthetic data needs a clean picture of each sign to paste onto streets.
Best source = real sign graphics from Wikimedia (see fetch_templates.py).
This file is the OFFLINE FALLBACK: it draws simplified versions of each sign
with plain shapes (circles, diamonds, arrows), so the pipeline always works,
even without internet.

Analogy: like a kid drawing road signs from memory - not perfect,
but the shape + colour + symbol are right, and that is what CLIP learns from.

Run:  python src/render_signs.py           -> writes data/templates/<slug>.png
"""
import math
import os
import sys

from PIL import Image, ImageDraw, ImageFont

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from config import SIGNS_CSV, TEMPLATE_DIR, load_signs  # noqa: E402

S = 512                     # draw big, shrink later = smooth edges
C = S // 2                  # centre
RED = (200, 16, 46)
BLUE = (0, 82, 165)
YELLOW = (255, 204, 0)
BLACK = (20, 20, 20)
WHITE = (255, 255, 255)
GREEN = (0, 150, 70)
AMBER = (255, 160, 0)

FONT_PATHS = [
    "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
    "/usr/share/fonts/truetype/liberation/LiberationSans-Bold.ttf",
    "C:/Windows/Fonts/arialbd.ttf",
]


def font(size):
    for p in FONT_PATHS:
        if os.path.exists(p):
            return ImageFont.truetype(p, size)
    return ImageFont.load_default()


# ---------------------------------------------------------------- shapes
def canvas():
    return Image.new("RGBA", (S, S), (0, 0, 0, 0))


def circle_sign(fill=WHITE, ring=RED):
    im = canvas()
    d = ImageDraw.Draw(im)
    d.ellipse([8, 8, S - 8, S - 8], fill=ring)
    r = 0.80 * (S / 2 - 8)
    d.ellipse([C - r, C - r, C + r, C + r], fill=fill)
    return im, d


def disc_sign(fill=BLUE):
    im = canvas()
    d = ImageDraw.Draw(im)
    d.ellipse([8, 8, S - 8, S - 8], fill=WHITE)
    d.ellipse([18, 18, S - 18, S - 18], fill=fill)
    return im, d


def diamond_sign(fill=YELLOW, edge=BLACK):
    im = canvas()
    d = ImageDraw.Draw(im)
    d.polygon([(C, 6), (S - 6, C), (C, S - 6), (6, C)], fill=edge)
    k = 26
    d.polygon([(C, 6 + k), (S - 6 - k, C), (C, S - 6 - k), (6 + k, C)], fill=fill)
    return im, d


def priority_diamond():
    im = canvas()
    d = ImageDraw.Draw(im)
    d.polygon([(C, 6), (S - 6, C), (C, S - 6), (6, C)], fill=BLACK)
    d.polygon([(C, 14), (S - 14, C), (C, S - 14), (14, C)], fill=WHITE)
    k = 90
    d.polygon([(C, 6 + k), (S - 6 - k, C), (C, S - 6 - k), (6 + k, C)], fill=YELLOW)
    return im, d


def octagon_sign():
    im = canvas()
    d = ImageDraw.Draw(im)

    def octo(r):
        return [(C + r * math.cos(math.radians(22.5 + 45 * i)),
                 C + r * math.sin(math.radians(22.5 + 45 * i))) for i in range(8)]
    d.polygon(octo(S / 2 - 6), fill=WHITE)
    d.polygon(octo(S / 2 - 22), fill=RED)
    return im, d


def inverted_triangle():
    im = canvas()
    d = ImageDraw.Draw(im)
    d.polygon([(10, 40), (S - 10, 40), (C, S - 30)], fill=RED)
    d.polygon([(80, 80), (S - 80, 80), (C, S - 110)], fill=WHITE)
    return im, d


def rect_sign(fill=BLUE, square=False):
    im = canvas()
    d = ImageDraw.Draw(im)
    if square:
        box = [30, 30, S - 30, S - 30]
    else:
        box = [10, 140, S - 10, S - 140]
    d.rounded_rectangle(box, radius=24, fill=WHITE)
    b2 = [box[0] + 10, box[1] + 10, box[2] - 10, box[3] - 10]
    d.rounded_rectangle(b2, radius=18, fill=fill)
    return im, d


# ---------------------------------------------------------------- symbols
def arrow(d, pts, color=BLACK, w=34, head=70):
    """Polyline with a triangle head at the last point."""
    pts = [(float(x), float(y)) for x, y in pts]
    (x1, y1), (x2, y2) = pts[-2], pts[-1]
    ang = math.atan2(y2 - y1, x2 - x1)
    # stop the shaft before the head so the tip stays sharp
    bx, by = x2 - math.cos(ang) * head * 0.8, y2 - math.sin(ang) * head * 0.8
    d.line(pts[:-1] + [(bx, by)], fill=color, width=w, joint="curve")
    left = (x2 - head * math.cos(ang - 0.5), y2 - head * math.sin(ang - 0.5))
    right = (x2 - head * math.cos(ang + 0.5), y2 - head * math.sin(ang + 0.5))
    d.polygon([(x2, y2), left, right], fill=color)


def arc_pts(cx, cy, r, a0, a1, n=24):
    return [(cx + r * math.cos(math.radians(a0 + (a1 - a0) * i / n)),
             cy + r * math.sin(math.radians(a0 + (a1 - a0) * i / n))) for i in range(n + 1)]


def slash(d, color=RED, w=40):
    o = 0.70 * (S / 2 - 8) / math.sqrt(2)
    d.line([(C - o, C - o), (C + o, C + o)], fill=color, width=w)


def car(d, cx, cy, sc=1.0, color=BLACK):
    w, h = 150 * sc, 55 * sc
    d.rounded_rectangle([cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2], radius=14 * sc, fill=color)
    d.polygon([(cx - w * 0.3, cy - h / 2), (cx - w * 0.18, cy - h * 1.25),
               (cx + w * 0.2, cy - h * 1.25), (cx + w * 0.32, cy - h / 2)], fill=color)
    for dx in (-w * 0.3, w * 0.3):
        r = 20 * sc
        d.ellipse([cx + dx - r, cy + h / 2 - r, cx + dx + r, cy + h / 2 + r], fill=color)


def truck(d, cx, cy, color=BLACK):
    d.rectangle([cx - 110, cy - 70, cx + 40, cy + 30], fill=color)
    d.polygon([(cx + 50, cy - 40), (cx + 100, cy - 40), (cx + 115, cy), (cx + 115, cy + 30), (cx + 50, cy + 30)], fill=color)
    for dx in (-80, -30, 85):
        d.ellipse([cx + dx - 22, cy + 22, cx + dx + 22, cy + 66], fill=color)


def motorcycle(d, cx, cy, color=BLACK):
    for dx in (-75, 75):
        d.ellipse([cx + dx - 42, cy + 10, cx + dx + 42, cy + 94], outline=color, width=16)
    d.line([(cx - 75, cy + 52), (cx - 10, cy), (cx + 50, cy), (cx + 75, cy + 52)], fill=color, width=18)
    d.line([(cx + 50, cy), (cx + 60, cy - 45)], fill=color, width=14)
    d.ellipse([cx - 30, cy - 120, cx + 10, cy - 80], fill=color)            # rider head
    d.line([(cx - 15, cy - 80), (cx - 5, cy - 5)], fill=color, width=22)     # rider body
    d.line([(cx - 10, cy - 55), (cx + 55, cy - 45)], fill=color, width=14)   # arm


def person(d, cx, cy, sc=1.0, color=BLACK):
    r = 22 * sc
    d.ellipse([cx - r, cy - 110 * sc - r, cx + r, cy - 110 * sc + r], fill=color)
    w = int(20 * sc)
    d.line([(cx, cy - 85 * sc), (cx - 5 * sc, cy)], fill=color, width=w)
    d.line([(cx - 5 * sc, cy), (cx - 40 * sc, cy + 70 * sc)], fill=color, width=w)
    d.line([(cx - 5 * sc, cy), (cx + 30 * sc, cy + 70 * sc)], fill=color, width=w)
    d.line([(cx, cy - 70 * sc), (cx - 40 * sc, cy - 20 * sc)], fill=color, width=w)
    d.line([(cx, cy - 70 * sc), (cx + 40 * sc, cy - 30 * sc)], fill=color, width=w)


def text(d, s, size, color=BLACK, cy=C, cx=C):
    f = font(size)
    box = d.textbbox((0, 0), s, font=f)
    d.text((cx - (box[2] - box[0]) / 2 - box[0], cy - (box[3] - box[1]) / 2 - box[1]), s, font=f, fill=color)


# ---------------------------------------------------------------- one function per sign
def r_no_turn(direction):
    im, d = circle_sign()
    sx = -1 if direction == "left" else 1
    arrow(d, [(C - sx * 50, C + 140), (C - sx * 50, C - 10), (C + sx * 110, C - 10)])
    slash(d)
    return im


def r_no_u_turn():
    im, d = circle_sign()
    pts = [(C + 70, C + 140), (C + 70, C - 20)] + arc_pts(C, C - 20, 70, 0, -180)[1:] + [(C - 70, C + 90)]
    arrow(d, pts)
    slash(d)
    return im


def r_no_entry():
    im = canvas()
    d = ImageDraw.Draw(im)
    d.ellipse([8, 8, S - 8, S - 8], fill=WHITE)
    d.ellipse([16, 16, S - 16, S - 16], fill=RED)
    d.rectangle([C - 170, C - 40, C + 170, C + 40], fill=WHITE)
    return im


def r_closed_all():
    im, d = circle_sign()
    return im


def r_vehicle_ban(kind):
    im, d = circle_sign()
    {"motorcycle": lambda: motorcycle(d, C, C - 10), "truck": lambda: truck(d, C, C + 10)}[kind]()
    return im


def r_no_parking(mark=None):
    im, d = circle_sign(fill=BLUE, ring=RED)
    slash(d, w=44)
    if mark == "x":
        o = 0.70 * (S / 2 - 8) / math.sqrt(2)
        d.line([(C + o, C - o), (C - o, C + o)], fill=RED, width=44)
    elif mark in ("I", "II"):
        text(d, mark, 120, WHITE, cy=C + 95, cx=C - 95)
    return im


def r_no_overtaking():
    im, d = circle_sign()
    car(d, C - 85, C + 20, 0.75, RED)
    car(d, C + 85, C + 20, 0.75, BLACK)
    return im


def r_no_honking():
    im, d = circle_sign()
    d.polygon([(C - 130, C - 30), (C - 40, C - 30), (C + 110, C - 110), (C + 110, C + 110), (C - 40, C + 30), (C - 130, C + 30)], fill=BLACK)
    slash(d)
    return im


def r_speed(n):
    im, d = circle_sign()
    text(d, str(n), 210)
    return im


def r_height_limit():
    im, d = circle_sign()
    text(d, "3.5m", 120)
    d.polygon([(C - 40, C - 165), (C + 40, C - 165), (C, C - 110)], fill=BLACK)
    d.polygon([(C - 40, C + 165), (C + 40, C + 165), (C, C + 110)], fill=BLACK)
    return im


def r_keep(direction):
    im, d = disc_sign()
    sx = 1 if direction == "right" else -1
    arrow(d, [(C - sx * 110, C - 110), (C + sx * 100, C + 100)], WHITE, w=42, head=90)
    return im


def r_turn(direction):
    im, d = disc_sign()
    sx = 1 if direction == "right" else -1
    pts = [(C - sx * 60, C + 150), (C - sx * 60, C)] + [(C - sx * 60 + sx * 40 * (1 - math.cos(t / 8 * math.pi / 2)), C - 40 * math.sin(t / 8 * math.pi / 2)) for t in range(1, 9)] + [(C + sx * 150, C - 40)]
    arrow(d, pts, WHITE, w=42, head=90)
    return im


def r_straight(branch=None):
    im, d = disc_sign()
    arrow(d, [(C, C + 160), (C, C - 160)], WHITE, w=42, head=90)
    if branch:
        sx = 1 if branch == "right" else -1
        arrow(d, [(C, C + 40), (C + sx * 40, C), (C + sx * 160, C)], WHITE, w=42, head=90)
    return im


def r_pedestrians_only():
    im, d = disc_sign()
    person(d, C, C + 30, 1.3, WHITE)
    return im


def r_stop():
    im, d = octagon_sign()
    text(d, "STOP", 140, WHITE)
    return im


def r_give_way():
    im, d = inverted_triangle()
    return im


def r_priority(end=False):
    im, d = priority_diamond()
    if end:
        stripes = canvas()
        sd = ImageDraw.Draw(stripes)
        for off in (-60, -20, 20, 60):
            sd.line([(C - 220 + off, C + 220 + off), (C + 220 + off, C - 220 + off)], fill=BLACK, width=12)
        # keep stripes only where the sign is (use the sign's alpha as a mask)
        mask = Image.new("L", (S, S), 0)
        ImageDraw.Draw(mask).polygon([(C, 14), (S - 14, C), (C, S - 14), (14, C)], fill=255)
        im.paste(stripes, (0, 0), Image.composite(stripes, canvas(), mask).getchannel("A"))
    return im


def r_give_way_oncoming():
    im, d = circle_sign()
    arrow(d, [(C - 60, C + 150), (C - 60, C - 150)], RED, w=38, head=80)
    arrow(d, [(C + 60, C - 150), (C + 60, C + 150)], BLACK, w=38, head=80)
    return im


def w(draw_fn):
    im, d = diamond_sign()
    draw_fn(d)
    return im


def r_warning(kind):
    def other(d):
        d.rounded_rectangle([C - 22, C - 140, C + 22, C + 50], radius=16, fill=BLACK)
        d.ellipse([C - 26, C + 80, C + 26, C + 132], fill=BLACK)

    def curve(sx):
        def f(d):
            pts = [(C - sx * 40, C + 150), (C - sx * 40, C + 20)] + [(C - sx * 40 + sx * 90 * (1 - math.cos(t / 10 * math.pi / 2)), C + 20 - 110 * math.sin(t / 10 * math.pi / 2)) for t in range(1, 11)]
            arrow(d, pts, BLACK, w=34, head=70)
        return f

    def cross(d):
        d.rectangle([C - 20, C - 150, C + 20, C + 150], fill=BLACK)
        d.rectangle([C - 150, C - 20, C + 150, C + 20], fill=BLACK)

    def tee(d):
        d.rectangle([C - 20, C - 60, C + 20, C + 150], fill=BLACK)
        d.rectangle([C - 150, C - 100, C + 150, C - 60], fill=BLACK)

    def roundabout(d):
        for a in (0, 120, 240):
            pts = arc_pts(C, C, 90, a + 10, a + 100, 10)
            arrow(d, pts, BLACK, w=26, head=50)

    def ped(d):
        for i in range(5):
            d.rectangle([C - 130 + i * 55, C + 110, C - 100 + i * 55, C + 140], fill=BLACK)
        person(d, C, C + 20, 1.0)

    def school(d):
        person(d, C - 50, C + 40, 1.0)
        person(d, C + 60, C + 70, 0.75)

    def lights(d):
        d.rounded_rectangle([C - 50, C - 150, C + 50, C + 150], radius=20, fill=BLACK)
        for i, col in enumerate((RED, AMBER, GREEN)):
            y = C - 95 + i * 95
            d.ellipse([C - 35, y - 35, C + 35, y + 35], fill=col)

    def narrows(d):
        d.line([(C - 110, C + 150), (C - 110, C + 20), (C - 50, C - 40), (C - 50, C - 150)], fill=BLACK, width=26)
        d.line([(C + 110, C + 150), (C + 110, C + 20), (C + 50, C - 40), (C + 50, C - 150)], fill=BLACK, width=26)

    def slippery(d):
        car(d, C, C - 40, 0.9)
        d.line([(C - 90, C + 40), (C - 60, C + 80), (C - 90, C + 120), (C - 60, C + 150)], fill=BLACK, width=16)
        d.line([(C + 90, C + 40), (C + 60, C + 80), (C + 90, C + 120), (C + 60, C + 150)], fill=BLACK, width=16)

    def hump(d):
        d.rectangle([C - 150, C + 40, C + 150, C + 70], fill=BLACK)
        d.pieslice([C - 90, C - 50, C + 90, C + 130], 180, 360, fill=BLACK)

    def two_way(d):
        arrow(d, [(C - 55, C + 150), (C - 55, C - 150)], BLACK, w=30, head=70)
        arrow(d, [(C + 55, C - 150), (C + 55, C + 150)], BLACK, w=30, head=70)

    def workers(d):
        person(d, C - 20, C + 30, 1.0)
        d.line([(C + 20, C - 60), (C + 110, C + 80)], fill=BLACK, width=14)
        d.polygon([(C + 40, C + 140), (C + 140, C + 140), (C + 100, C + 90)], fill=BLACK)

    table = {
        "other_danger": other, "curve_right": curve(1), "curve_left": curve(-1),
        "crossroad": cross, "t_junction": tee, "roundabout_ahead": roundabout,
        "pedestrian_crossing_warning": ped, "school_ahead": school,
        "traffic_lights_ahead": lights, "road_narrows": narrows,
        "slippery_road": slippery, "hump": hump, "two_way_traffic": two_way,
        "workers_ahead": workers,
    }
    return w(table[kind])


def r_one_way():
    im, d = rect_sign()
    arrow(d, [(C - 190, C), (C + 200, C)], WHITE, w=40, head=80)
    return im


def r_parking():
    im, d = rect_sign(square=True)
    text(d, "P", 300, WHITE)
    return im


RENDERERS = {
    "no_left_turn": lambda: r_no_turn("left"),
    "no_right_turn": lambda: r_no_turn("right"),
    "no_u_turn": r_no_u_turn,
    "no_entry": r_no_entry,
    "closed_all_vehicles": r_closed_all,
    "no_motorcycles": lambda: r_vehicle_ban("motorcycle"),
    "no_trucks": lambda: r_vehicle_ban("truck"),
    "no_parking": lambda: r_no_parking(),
    "no_stopping": lambda: r_no_parking("x"),
    "no_parking_odd_days": lambda: r_no_parking("I"),
    "no_parking_even_days": lambda: r_no_parking("II"),
    "no_overtaking": r_no_overtaking,
    "no_honking": r_no_honking,
    "speed_limit_20": lambda: r_speed(20),
    "speed_limit_50": lambda: r_speed(50),
    "height_limit": r_height_limit,
    "keep_right": lambda: r_keep("right"),
    "keep_left": lambda: r_keep("left"),
    "turn_right": lambda: r_turn("right"),
    "turn_left": lambda: r_turn("left"),
    "go_straight": lambda: r_straight(),
    "go_straight_or_right": lambda: r_straight("right"),
    "go_straight_or_left": lambda: r_straight("left"),
    "pedestrians_only": r_pedestrians_only,
    "stop": r_stop,
    "give_way": r_give_way,
    "priority_road": lambda: r_priority(False),
    "end_priority_road": lambda: r_priority(True),
    "give_way_oncoming": r_give_way_oncoming,
    "one_way": r_one_way,
    "parking_lot": r_parking,
}
for k in ["other_danger", "curve_right", "curve_left", "crossroad", "t_junction",
          "roundabout_ahead", "pedestrian_crossing_warning", "school_ahead",
          "traffic_lights_ahead", "road_narrows", "slippery_road", "hump",
          "two_way_traffic", "workers_ahead"]:
    RENDERERS[k] = (lambda kk: (lambda: r_warning(kk)))(k)


def r_side_road():
    im, d = diamond_sign()
    d.rectangle([C - 22, C - 150, C + 22, C + 150], fill=BLACK)
    d.rectangle([C + 22, C - 50, C + 135, C - 8], fill=BLACK)
    return im


RENDERERS["speed_limit_40"] = lambda: r_speed(40)
RENDERERS["side_road_right"] = r_side_road


def r_divided_road():
    """Divided road ahead: a median island splits the road, traffic keeps to each side."""
    im, d = diamond_sign()
    d.polygon([(222, 140), (290, 140), (278, 210), (234, 210)], fill=BLACK)          # median island
    d.ellipse([233, 188, 279, 234], fill=BLACK)
    arrow(d, [(210, 160), (192, 225), (212, 290), (196, 345), (182, 392)], w=28, head=56)   # down, left side
    arrow(d, [(302, 400), (300, 345), (318, 290), (306, 235), (326, 152)], w=28, head=56)   # up, right side
    return im


RENDERERS["divided_road"] = r_divided_road


def render(slug, size=256):
    im = RENDERERS[slug]()
    return im.resize((size, size), Image.LANCZOS)


def main(overwrite=False):
    os.makedirs(TEMPLATE_DIR, exist_ok=True)
    signs = load_signs()
    made, kept = 0, 0
    for row in signs:
        if row["category"] == "none":     # not_a_sign has no picture
            continue
        out = os.path.join(TEMPLATE_DIR, f"{row['slug']}.png")
        if os.path.exists(out) and not overwrite:
            kept += 1          # a real Wikimedia template is already there - keep it
            continue
        render(row["slug"]).save(out)
        made += 1
    print(f"templates: drew {made}, kept {kept} existing -> {TEMPLATE_DIR}")


if __name__ == "__main__":
    main(overwrite="--overwrite" in sys.argv)
