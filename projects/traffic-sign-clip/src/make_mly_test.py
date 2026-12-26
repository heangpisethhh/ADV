"""
Make a REAL-photo test set from the held-out Mapillary street photos (data/scenes/mapillary_val).

  single sign : crop every box of OUR classes (>= 20 px) -> data/test_mly/<slug>/*.jpg
                and add them to data/splits.csv as split "test_mly"
                -> python src/evaluate.py --split test_mly
  many signs  : copy the whole photos + boxes -> data/test_scenes/
                -> python src/evaluate_multi.py   (reported as the "real" set)

Caveats (write them in the report):
  - Mapillary labels come from Mapillary's own detector, not checked by us.
  - mapillary_val was used by the detector only to pick the best epoch (never trained on).
  - Some photos may overlap with the earlier Mapillary crops used to train CLIP.
Run:  python src/make_mly_test.py
"""
import csv
import glob
import os
import shutil
import sys

from PIL import Image

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from config import DATA, SPLITS_CSV, load_signs  # noqa: E402
from multisign import square_crop  # noqa: E402

SRC = os.path.join(DATA, "scenes", "mapillary_val")
OUT = os.path.join(DATA, "test_mly")
SCENES_OUT = os.path.join(DATA, "test_scenes")
MIN_PX = 20


def main():
    signs = load_signs()
    slug_of = {s["class_id"]: s["slug"] for s in signs}
    root = os.path.dirname(DATA)
    shutil.rmtree(OUT, ignore_errors=True)
    rows, n_small = [], 0
    for ip in sorted(glob.glob(os.path.join(SRC, "images", "*.jpg"))):
        stem = os.path.splitext(os.path.basename(ip))[0]
        lp = os.path.join(SRC, "labels", stem + ".txt")
        if not os.path.exists(lp):
            continue
        img = Image.open(ip).convert("RGB")
        w, h = img.size
        for k, line in enumerate(open(lp)):
            p = line.split()
            if len(p) != 5:
                continue
            c, cx, cy, bw, bh = int(p[0]), *map(float, p[1:])
            if c not in slug_of:
                continue                                   # other_sign: not one of our classes
            box = ((cx - bw / 2) * w, (cy - bh / 2) * h, (cx + bw / 2) * w, (cy + bh / 2) * h)
            if min(bw * w, bh * h) < MIN_PX:
                n_small += 1
                continue
            d = os.path.join(OUT, slug_of[c])
            os.makedirs(d, exist_ok=True)
            fp = os.path.join(d, f"{stem}_{k}.jpg")
            square_crop(img, box).save(fp, quality=92)
            rows.append([os.path.relpath(fp, root), slug_of[c], "test_mly", "mapillary"])

    # "not a sign" crops from the same held-out photos (made by make_negatives.py)
    for fp in sorted(glob.glob(os.path.join(DATA, "test_neg", "*", "*.jpg"))):
        rows.append([os.path.relpath(fp, root), os.path.basename(os.path.dirname(fp)), "test_mly", "mapillary"])

    # splits.csv: drop old test_mly rows, append the new ones
    old = [["path", "label", "split", "source"]]
    if os.path.exists(SPLITS_CSV):
        with open(SPLITS_CSV, newline="") as f:
            old = [r for r in csv.reader(f)]
    header, body = old[0], [r for r in old[1:] if r[2] != "test_mly"]
    with open(SPLITS_CSV, "w", newline="") as f:
        csv.writer(f).writerows([header] + body + rows)

    # whole photos for the multi-sign test
    shutil.rmtree(SCENES_OUT, ignore_errors=True)
    shutil.copytree(SRC, SCENES_OUT)

    from collections import Counter
    c = Counter(r[1] for r in rows)
    print(f"single-sign real test: {len(rows)} crops, {len(c)} classes (skipped {n_small} boxes < {MIN_PX}px)")
    for slug, n in c.most_common():
        print(f"  {slug:28s} {n}")
    n_photos = len(glob.glob(os.path.join(SCENES_OUT, "images", "*.jpg")))
    print(f"multi-sign real test: {n_photos} street photos -> {SCENES_OUT}")


if __name__ == "__main__":
    main()
