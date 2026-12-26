"""
"Not a traffic sign" examples (class `not_a_sign`), so CLIP can say "this box is not a sign".

Where the pictures come from (all real Mapillary street photos, no internet needed):
  1. Detector mistakes ("hard negatives"): run YOLO at a low threshold and keep every box that
     does not touch any labelled sign (IoU < 0.1). These are exactly the logos, lamps, windows
     and banners the app wrongly boxes.
  2. Random background patches that do not touch any labelled sign (trees, walls, sky, cars).

  data/scenes/mapillary_train -> data/clean/not_a_sign/      (split 80/20 into train/val by splits.py)
  data/scenes/mapillary_val   -> data/test_neg/not_a_sign/   (added to the real test set by make_mly_test.py)

Run BEFORE splits.py:   python src/make_negatives.py
"""
import glob
import os
import random
import shutil
import sys

from PIL import Image

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from config import DATA, SEED  # noqa: E402

SLUG = "not_a_sign"
JOBS = [  # (source photos, output folder, max detector-mistake crops, max random crops)
    ("mapillary_train", os.path.join(DATA, "clean", SLUG), 450, 150),
    ("mapillary_val", os.path.join(DATA, "test_neg", SLUG), 80, 20),
]
MIN_PX = 16


def iou(a, b):
    ix = max(0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = ix * iy
    union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / union if union > 0 else 0.0


def gt_boxes(label_path, w, h):
    out = []
    if os.path.exists(label_path):
        for line in open(label_path):
            p = line.split()
            if len(p) == 5:
                cx, cy, bw, bh = map(float, p[1:])
                out.append(((cx - bw / 2) * w, (cy - bh / 2) * h, (cx + bw / 2) * w, (cy + bh / 2) * h))
    return out


def main():
    from multisign import YoloDetector, square_crop
    det = YoloDetector(conf=0.05)
    rng = random.Random(SEED)
    for src, out, cap_fp, cap_rand in JOBS:
        folder = os.path.join(DATA, "scenes", src)
        photos = sorted(glob.glob(os.path.join(folder, "images", "*.jpg")))
        if not photos:
            print(f"  ! no photos in {folder} - skipped")
            continue
        shutil.rmtree(out, ignore_errors=True)
        os.makedirs(out)
        fp, rnd = [], []
        for ip in photos:
            stem = os.path.splitext(os.path.basename(ip))[0]
            img = Image.open(ip).convert("RGB")
            w, h = img.size
            gts = gt_boxes(os.path.join(folder, "labels", stem + ".txt"), w, h)
            for k, (box, score) in enumerate(det(img)):
                if min(box[2] - box[0], box[3] - box[1]) < MIN_PX:
                    continue
                if all(iou(box, g) < 0.1 for g in gts):
                    fp.append((score, ip, box, f"{stem}_fp{k}"))
            for k in range(3):                                   # random background patches
                s = rng.randint(32, 160)
                x, y = rng.randint(0, max(0, w - s)), rng.randint(0, max(0, int(h * 0.75) - s))
                box = (x, y, x + s, y + s)
                if all(iou(box, g) == 0 for g in gts):
                    rnd.append((0.0, ip, box, f"{stem}_bg{k}"))
        fp.sort(key=lambda t: -t[0])                             # most convincing mistakes first
        rng.shuffle(rnd)
        keep = fp[:cap_fp] + rnd[:cap_rand]
        cache = {}
        for _, ip, box, name in keep:
            if ip not in cache:
                cache.clear()
                cache[ip] = Image.open(ip).convert("RGB")
            square_crop(cache[ip], box).save(os.path.join(out, name + ".jpg"), quality=92)
        print(f"  {src}: {len(fp)} detector mistakes, {len(rnd)} background patches "
              f"-> kept {min(len(fp), cap_fp)} + {min(len(rnd), cap_rand)} in {out}")


if __name__ == "__main__":
    main()
