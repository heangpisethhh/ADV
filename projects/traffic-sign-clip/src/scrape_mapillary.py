"""
Step 3b - Real street photos of signs from Mapillary (free, CC BY-SA).

Mapillary already runs a sign detector on its street-level photos.
We ask: "which traffic signs were found inside this map area?", then for each
sign we download the photo and CROP the box around the sign.

Flow:
  map area (bbox) -> split into small tiles -> /map_features (signs + their type)
  -> keep types we can map to our classes -> /<feature>/detections (image + box)
  -> download image -> crop -> data/raw/<slug>/mly_<id>.jpg

Run:  export MAPILLARY_TOKEN="MLY|..."      (free: mapillary.com/developer -> register app)
      python src/scrape_mapillary.py --bbox 104.85,11.52,104.95,11.60 --max-per-class 150
      python src/scrape_mapillary.py --scenes --max-scenes 600     (whole photos + ALL sign boxes, for the detector)
The default bbox is central Phnom Penh. Use --dry-run first to see which sign types exist.

Needs: pip install requests mapbox-vector-tile
Note: Mapillary's labels use its own global taxonomy, so a few signs may be mislabeled -
clean.py and a quick look by eye catch most of these.
"""
import argparse
import base64
import collections
import csv
import io
import os
import sys
import time

import requests
from PIL import Image

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from config import DATA, RAW_DIR, load_signs  # noqa: E402

GRAPH = "https://graph.mapillary.com"
PHNOM_PENH = (104.85, 11.52, 104.95, 11.60)   # lon_min, lat_min, lon_max, lat_max
TILE = 0.01                                      # degrees per tile (the API limits bbox size)

# Mapillary sign value (e.g. 'regulatory--no-u-turn--g1') -> our slug.
# Matching = "does this text appear in the value". Longest/most specific first.
# Best guess of Mapillary's names: run --dry-run, open mapillary_values_seen.csv,
# and add any value that is clearly one of our signs.
VALUE_MAP = [
    ("go-straight-or-turn-right", "go_straight_or_right"),
    ("go-straight-or-turn-left", "go_straight_or_left"),
    ("no-left-turn", "no_left_turn"),
    ("no-right-turn", "no_right_turn"),
    ("no-u-turn", "no_u_turn"),
    ("no-entry", "no_entry"),
    ("road-closed-to-vehicles", "closed_all_vehicles"),
    ("no-motorcycles", "no_motorcycles"),
    ("no-heavy-goods-vehicles", "no_trucks"),
    ("no-trucks", "no_trucks"),
    ("no-stopping", "no_stopping"),
    ("no-parking-or-no-stopping", "no_stopping"),
    ("no-parking", "no_parking"),
    ("no-overtaking", "no_overtaking"),
    ("no-horn", "no_honking"),
    ("no-hon", "no_honking"),
    ("maximum-speed-limit-20", "speed_limit_20"),
    ("maximum-speed-limit-50", "speed_limit_50"),
    ("maximum-speed-limit-40", "speed_limit_40"),
    ("maximum-height", "height_limit"),
    ("height-limit", "height_limit"),
    ("keep-right", "keep_right"),
    ("keep-left", "keep_left"),
    ("turn-right-ahead", None),            # different sign - skip
    ("turn-left-ahead", None),
    ("turn-right", "turn_right"),
    ("turn-left", "turn_left"),
    ("go-straight", "go_straight"),
    ("pedestrians-only", "pedestrians_only"),
    ("regulatory--stop", "stop"),
    ("regulatory--yield", "give_way"),
    ("end-of-priority-road", "end_priority_road"),
    ("priority-road", "priority_road"),
    ("give-way-to-oncoming-traffic", "give_way_oncoming"),
    ("warning--other-danger", "other_danger"),
    ("warning--curve-right", "curve_right"),
    ("warning--curve-left", "curve_left"),
    ("warning--crossroads", "crossroad"),
    ("junction-with-a-side-road-perpendicular-right", "side_road_right"),
    ("warning--t-roads", "t_junction"),
    ("warning--roundabout", "roundabout_ahead"),
    ("warning--pedestrians-crossing", "pedestrian_crossing_warning"),
    ("warning--school-zone", "school_ahead"),
    ("warning--children", "school_ahead"),
    ("warning--traffic-signals", "traffic_lights_ahead"),
    ("warning--road-narrows", "road_narrows"),
    ("warning--slippery-road-surface", "slippery_road"),
    ("warning--road-bump", "hump"),
    ("warning--speed-bump", "hump"),
    ("warning--two-way-traffic", "two_way_traffic"),
    ("warning--roadworks", "workers_ahead"),
    ("one-way", "one_way"),
    ("information--parking", "parking_lot"),
]


def to_slug(value):
    for key, slug in VALUE_MAP:
        if key in value:
            return slug
    return None


def get(path, token, **params):
    params["access_token"] = token
    for attempt in range(4):
        r = requests.get(f"{GRAPH}/{path}", params=params, timeout=60)
        if r.status_code == 429:                  # rate limit - wait and retry
            time.sleep(5 * (attempt + 1))
            continue
        r.raise_for_status()
        return r.json()
    r.raise_for_status()


def tiles(bbox):
    x0, y0, x1, y1 = bbox
    x = x0
    while x < x1:
        y = y0
        while y < y1:
            yield (round(x, 5), round(y, 5), round(min(x + TILE, x1), 5), round(min(y + TILE, y1), 5))
            y += TILE
        x += TILE


def sign_features(bbox, token):
    """All traffic-sign map features in the area: [(feature_id, value)]."""
    out = {}
    for t in tiles(bbox):
        data = get("map_features", token, bbox=",".join(map(str, t)), fields="id,object_value")
        for f in data.get("data", []):
            v = f.get("object_value", "")
            if v.split("--")[0] in ("regulatory", "warning", "information", "complementary"):
                out[f["id"]] = v
    return list(out.items())


def decode_box(geometry_b64, img_w, img_h):
    """Detection geometry = base64 vector tile (coords 0..4096). Return pixel box."""
    import mapbox_vector_tile
    tile = mapbox_vector_tile.decode(base64.b64decode(geometry_b64), default_options={"y_coord_down": True})
    layer = next(iter(tile.values()))
    ext = layer.get("extent", 4096)
    coords = layer["features"][0]["geometry"]["coordinates"]
    while isinstance(coords[0][0], (list, tuple)):   # polygon nesting -> flat list of points
        coords = coords[0]
    xs = [p[0] / ext * img_w for p in coords]
    ys = [p[1] / ext * img_h for p in coords]
    return min(xs), min(ys), max(xs), max(ys)


def crop_sign(feature_id, token, pad=0.25):
    """Download the best photo of one sign and crop around it. Returns PIL image or None."""
    dets = get(f"{feature_id}/detections", token, fields="image,geometry").get("data", [])
    for det in dets[:3]:                              # try up to 3 photos of this sign
        img_id = det["image"]["id"] if isinstance(det["image"], dict) else det["image"]
        meta = get(img_id, token, fields="thumb_2048_url,width,height")
        r = requests.get(meta["thumb_2048_url"], timeout=60)
        if r.status_code != 200:
            continue
        im = Image.open(io.BytesIO(r.content)).convert("RGB")
        x0, y0, x1, y1 = decode_box(det["geometry"], im.width, im.height)
        w, h = x1 - x0, y1 - y0
        if min(w, h) < 24:                            # too small to be useful
            continue
        side = max(w, h) * (1 + 2 * pad)              # square crop with some context
        cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
        box = (int(cx - side / 2), int(cy - side / 2), int(cx + side / 2), int(cy + side / 2))
        return im.crop(box).resize((256, 256))
    return None


SCENE_DIR = os.path.join(DATA, "scenes")
SIGN_PREFIXES = ("regulatory", "warning", "information", "complementary")


def save_scene(image_id, token, class_ids, other_id=None, size=1024):
    """Whole street photo + a YOLO box for EVERY sign Mapillary found in it (for the detector).
    Signs that are not one of our 45 get class 'other_sign' - the detector still learns to find them."""
    other_id = len(class_ids) if other_id is None else other_id
    dets = get(f"{image_id}/detections", token, fields="value,geometry").get("data", [])
    dets = [d for d in dets if d.get("value", "").split("--")[0] in SIGN_PREFIXES]
    if not dets:
        return 0
    meta = get(str(image_id), token, fields="thumb_1024_url")
    r = requests.get(meta["thumb_1024_url"], timeout=60)
    r.raise_for_status()
    im = Image.open(io.BytesIO(r.content)).convert("RGB")
    if im.width / im.height >= 1.9:          # 360-degree panorama: bent signs, skip
        return 0
    lines = []
    for d in dets:
        try:
            x0, y0, x1, y1 = decode_box(d["geometry"], im.width, im.height)
        except Exception:
            continue
        if min(x1 - x0, y1 - y0) < 6:
            continue
        cls = class_ids.get(to_slug(d["value"]), other_id)
        lines.append(f"{cls} {(x0 + x1) / 2 / im.width:.6f} {(y0 + y1) / 2 / im.height:.6f} "
                     f"{(x1 - x0) / im.width:.6f} {(y1 - y0) / im.height:.6f}")
    if not lines:
        return 0
    split = "mapillary_val" if int(str(image_id)[-1]) < 2 else "mapillary_train"   # ~80/20, stable per image
    for sub in ("images", "labels"):
        os.makedirs(os.path.join(SCENE_DIR, split, sub), exist_ok=True)
    im.save(os.path.join(SCENE_DIR, split, "images", f"mly_{image_id}.jpg"), quality=90)
    with open(os.path.join(SCENE_DIR, split, "labels", f"mly_{image_id}.txt"), "w") as f:
        f.write("\n".join(lines) + "\n")
    return len(lines)


def scenes_mode(feats, token, max_scenes):
    """One photo per sign feature (first detection), deduplicated, up to max_scenes photos."""
    class_ids = {r["slug"]: r["class_id"] for r in load_signs()}
    done, n_boxes = set(), 0
    for fid, _ in feats:
        if len(done) >= max_scenes:
            break
        try:
            dets = get(f"{fid}/detections", token, fields="image").get("data", [])
            if not dets:
                continue
            img_id = dets[0]["image"]["id"] if isinstance(dets[0]["image"], dict) else dets[0]["image"]
            if img_id in done:
                continue
            n_boxes += save_scene(img_id, token, class_ids)
            done.add(img_id)
        except Exception as e:
            print("  skip", fid, str(e)[:60])
        if len(done) % 25 == 0 and done:
            print(f"  scenes {len(done)}  boxes {n_boxes}")
    print(f"saved {len(done)} street photos with {n_boxes} sign boxes -> {SCENE_DIR}/mapillary_*")


def main(bbox, max_per_class, dry_run, scenes=False, max_scenes=600):
    token = os.environ.get("MAPILLARY_TOKEN")
    if not token:
        sys.exit("Set MAPILLARY_TOKEN first (free at mapillary.com/developer).")
    ours = {r["slug"] for r in load_signs()}
    feats = sign_features(bbox, token)
    print(f"{len(feats)} traffic-sign features in bbox {bbox}")

    seen = collections.Counter(v for _, v in feats)
    with open(os.path.join(DATA, "mapillary_values_seen.csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["mapillary_value", "count", "our_slug"])
        for v, c in seen.most_common():
            w.writerow([v, c, to_slug(v) or ""])
    print("wrote data/mapillary_values_seen.csv - check which values map to which slug")
    if dry_run:
        return
    if scenes:
        scenes_mode(feats, token, max_scenes)
        return

    counts = collections.Counter()
    for fid, value in feats:
        slug = to_slug(value)
        if slug not in ours or counts[slug] >= max_per_class:
            continue
        try:
            crop = crop_sign(fid, token)
        except Exception as e:
            print("  skip", fid, str(e)[:60])
            continue
        if crop is None:
            continue
        out = os.path.join(RAW_DIR, slug)
        os.makedirs(out, exist_ok=True)
        crop.save(os.path.join(out, f"mly_{fid}.jpg"), quality=92)
        counts[slug] += 1
        if sum(counts.values()) % 25 == 0:
            print("  downloaded", sum(counts.values()))
    print("per class:", dict(counts))
    print("Images are CC BY-SA (Mapillary). Credit Mapillary in your report.")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--bbox", default=",".join(map(str, PHNOM_PENH)))
    ap.add_argument("--max-per-class", type=int, default=150)
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--scenes", action="store_true", help="save whole photos + all sign boxes (detector data)")
    ap.add_argument("--max-scenes", type=int, default=600)
    a = ap.parse_args()
    main(tuple(float(x) for x in a.bbox.split(",")), a.max_per_class, a.dry_run, a.scenes, a.max_scenes)
