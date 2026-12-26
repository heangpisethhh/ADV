"""
Step 9a - Multi-sign synthetic SCENES (for the detector).

Same cut-and-paste idea as synth.py, but now on a full 640x640 street picture
with 1-5 signs at once - sometimes 2-3 stacked on the same pole, sometimes far
away and tiny. Because WE paste the signs, we know exactly where each one is,
so the bounding-box labels are free.

Label format = YOLO, one line per sign:   class_id  x_center  y_center  width  height
(all numbers 0..1, relative to the image size). class_id = row in signs.csv.

We also paste "hard negatives": red circles, blue boards, yellow shop signs that
are NOT traffic signs, so the detector learns not to box every colourful thing.

Run:  python src/synth_scenes.py --train 3000 --val 300 --test 300
Output: data/scenes/{train,val,test}/images/*.jpg + labels/*.txt + tags.csv
        data/scenes/classes.txt   (class names, for annotation tools like CVAT/Roboflow)
"""
import argparse
import os
import random
import sys

import numpy as np
from PIL import Image, ImageDraw, ImageEnhance, ImageFilter

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from config import DATA, SEED, TEMPLATE_DIR, load_signs  # noqa: E402
import synth  # noqa: E402  (re-use the effects: fade, perspective, night, rain, blur...)

SCENE_DIR = os.path.join(DATA, "scenes")
SIZE = 640
OTHER_SIGN = None        # = len(signs);  class id for "a sign that is not one of our 45" (Mapillary / real photos)


def iou(a, b):
    x0, y0 = max(a[0], b[0]), max(a[1], b[1])
    x1, y1 = min(a[2], b[2]), min(a[3], b[3])
    inter = max(0, x1 - x0) * max(0, y1 - y0)
    area = lambda r: (r[2] - r[0]) * (r[3] - r[1])  # noqa: E731
    return inter / max(1e-6, area(a) + area(b) - inter)


def prepare_sign(template, side, rng, tags):
    """Fade / rotate / tilt one sign and resize it so its longest side = side px."""
    sign = template.copy()
    if rng.random() < 0.3:
        sign = synth.fade(sign, rng)
        tags.add("faded")
    sign = sign.rotate(rng.uniform(-8, 8), resample=Image.BICUBIC, expand=True)
    if rng.random() < 0.6:
        sign = synth.perspective(sign, rng, strength=0.15)
        tags.add("angle")
    scale = side / max(sign.size)
    sign = sign.resize((max(2, int(sign.width * scale)), max(2, int(sign.height * scale))), Image.LANCZOS)
    box = sign.getchannel("A").point(lambda a: 255 if a > 40 else 0).getbbox()   # tight box around paint
    return sign, box


def hard_negative(img, rng):
    """Colourful things that are NOT traffic signs (tail lights, shop boards, logos)."""
    d = ImageDraw.Draw(img)
    s = rng.randint(14, 90)
    x, y = rng.randint(0, SIZE - s), rng.randint(0, SIZE - s)
    kind = rng.choice(["red_disc", "blue_board", "yellow_board", "ring"])
    if kind == "red_disc":
        d.ellipse([x, y, x + s, y + s], fill=(rng.randint(170, 230), 20, 30))
    elif kind == "blue_board":
        d.rectangle([x, y, x + 2 * s, y + s], fill=(20, 70, rng.randint(150, 200)))
        for i in range(3):  # fake text lines
            d.line([(x + 6, y + 8 + i * s // 4), (x + 2 * s - 6, y + 8 + i * s // 4)], fill=(240, 240, 240), width=2)
    elif kind == "yellow_board":
        d.rectangle([x, y, x + 2 * s, y + s // 2 + 6], fill=(250, 200, 20))
        d.line([(x + 6, y + s // 4), (x + 2 * s - 6, y + s // 4)], fill=(30, 30, 30), width=3)
    else:
        d.ellipse([x, y, x + s, y + s], outline=(200, 30, 40), width=max(2, s // 10))


def make_scene(templates, signs, bg_files, rng):
    """-> (image, labels[(cls, x0, y0, x1, y1)], tags)"""
    tags = set()
    img = synth.get_background(bg_files, rng, SIZE)
    for _ in range(rng.choice([0, 0, 1, 2, 3])):
        hard_negative(img, rng)

    n = rng.choices([1, 2, 3, 4, 5], weights=[25, 30, 22, 14, 9])[0]
    labels, boxes = [], []
    while len(labels) < n:
        # a "pole group" = 1-3 signs stacked vertically on one pole (very common in Phnom Penh)
        group = min(n - len(labels), rng.choices([1, 2, 3], weights=[60, 30, 10])[0])
        side = int(np.exp(rng.uniform(np.log(22), np.log(190))))        # log-uniform: many small signs
        if side < 40:
            tags.add("far")
        picked = [rng.choice(signs) for _ in range(group)]
        prepped = [prepare_sign(templates[s["slug"]], side, rng, tags) for s in picked]
        total_h = sum(p[0].height for p in prepped) + 4 * (group - 1)
        max_w = max(p[0].width for p in prepped)
        placed = False
        for _attempt in range(30):
            gx = rng.randint(0, max(0, SIZE - max_w))
            gy = rng.randint(0, max(0, SIZE - total_h))
            cand, y = [], gy
            for (sg, bb), s in zip(prepped, picked):
                x = gx + (max_w - sg.width) // 2
                cand.append((s, sg, bb, x, y))
                y += sg.height + 4
            new_boxes = [(x + bb[0], yy + bb[1], x + bb[2], yy + bb[3]) for _, _, bb, x, yy in cand]
            if all(iou(a, b) < 0.05 for a in new_boxes for b in boxes):
                placed = True
                break
        if not placed:
            break                                            # scene is full, stop adding
        if rng.random() < 0.8:                               # the pole under the lowest sign
            s_last, sg, bb, x, yy = cand[-1]
            synth.add_pole(img, x, yy, sg.width, sg.height, rng)
        for (s, sg, bb, x, yy), b in zip(cand, new_boxes):
            img.paste(sg, (x, yy), sg)
            labels.append((s["class_id"], *b))
            boxes.append(b)

    img = ImageEnhance.Brightness(img).enhance(rng.uniform(0.7, 1.3))
    img = ImageEnhance.Contrast(img).enhance(rng.uniform(0.75, 1.25))
    if rng.random() < 0.12:
        img = synth.occlude(img, rng); tags.add("occluded")
    if rng.random() < 0.15:
        img = synth.night(img, rng); tags.add("night")
    elif rng.random() < 0.12:
        img = synth.rain(img, rng); tags.add("rain")
    r = rng.random()
    if r < 0.12:
        img = synth.motion_blur(img, rng); tags.add("blur")
    elif r < 0.25:
        img = img.filter(ImageFilter.GaussianBlur(rng.uniform(0.6, 1.8))); tags.add("blur")
    img = synth.jpeg(img, rng)
    tags.add(f"n{len(labels)}")                              # number of signs, for analysis by crowd size
    return img, labels, sorted(tags)


def write_split(name, count, templates, signs, bg_files, seed):
    rng = random.Random(seed)
    np.random.seed(seed)
    img_dir = os.path.join(SCENE_DIR, name, "images")
    lab_dir = os.path.join(SCENE_DIR, name, "labels")
    os.makedirs(img_dir, exist_ok=True)
    os.makedirs(lab_dir, exist_ok=True)
    tag_lines, total = [], 0
    for i in range(count):
        img, labels, tags = make_scene(templates, signs, bg_files, rng)
        stem = f"scene_{i:05d}"
        img.save(os.path.join(img_dir, stem + ".jpg"), quality=90)
        with open(os.path.join(lab_dir, stem + ".txt"), "w") as f:
            for c, x0, y0, x1, y1 in labels:
                f.write(f"{c} {(x0 + x1) / 2 / SIZE:.6f} {(y0 + y1) / 2 / SIZE:.6f} "
                        f"{(x1 - x0) / SIZE:.6f} {(y1 - y0) / SIZE:.6f}\n")
        tag_lines.append(f"{stem}.jpg,{'|'.join(tags)}")
        total += len(labels)
    with open(os.path.join(SCENE_DIR, name, "tags.csv"), "w") as f:
        f.write("file,tags\n" + "\n".join(tag_lines) + "\n")
    print(f"  {name:6s} {count} scenes, {total} signs ({total / max(1, count):.1f} per scene)")


def write_classes(signs):
    os.makedirs(SCENE_DIR, exist_ok=True)
    with open(os.path.join(SCENE_DIR, "classes.txt"), "w") as f:
        f.write("\n".join([s["slug"] for s in signs] + ["other_sign"]) + "\n")


def main(n_train, n_val, n_test):
    signs = load_signs()
    templates = {}
    for s in signs:
        p = os.path.join(TEMPLATE_DIR, f"{s['slug']}.png")
        if os.path.exists(p):
            templates[s["slug"]] = Image.open(p).convert("RGBA")
    signs = [s for s in signs if s["slug"] in templates]
    bg_files = synth.load_backgrounds()
    print(f"{len(signs)} sign templates, {len(bg_files)} background photos"
          + ("" if bg_files else " (none -> procedural backgrounds)"))
    write_classes(load_signs())
    write_split("train", n_train, templates, signs, bg_files, SEED + 11)
    write_split("val", n_val, templates, signs, bg_files, SEED + 22)
    write_split("test", n_test, templates, signs, bg_files, SEED + 33)
    print(f"-> {SCENE_DIR}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--train", type=int, default=3000)
    ap.add_argument("--val", type=int, default=300)
    ap.add_argument("--test", type=int, default=300)
    a = ap.parse_args()
    main(a.train, a.val, a.test)
