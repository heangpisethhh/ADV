"""
Step 2b - Synthetic data generator.

IDEA: take each clean sign template and paste it onto a background,
then make it look like a real phone photo: tilted, blurred, dark, rainy,
faded, partly blocked... Labels are FREE because we know which sign we pasted.

Analogy: a flight simulator for the model - thousands of practice photos
before it ever sees a real street.

Run:  python src/synth.py                 (uses config.SYNTH_PER_CLASS)
      python src/synth.py --per-class 20  (quick test)
Output: data/synthetic/<slug>/<n>.jpg
"""
import argparse
import glob
import io
import os
import random
import sys

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageEnhance, ImageFilter

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from config import (BACKGROUND_DIR, IMAGE_SIZE, SEED, SYNTH_DIR,  # noqa: E402
                    SYNTH_PER_CLASS, TEMPLATE_DIR, load_signs)

OUT = IMAGE_SIZE  # final image size (224)


# ------------------------------------------------------------ backgrounds
def load_backgrounds():
    files = []
    for ext in ("jpg", "jpeg", "png", "webp"):
        files += glob.glob(os.path.join(BACKGROUND_DIR, "**", f"*.{ext}"), recursive=True)
    return files


def procedural_background(rng, size=None):
    """No street photos? Fake one: sky gradient + buildings/trees blocks + road + noise."""
    w = h = size or OUT
    k = w / OUT                                  # scale object sizes with the image
    top = np.array([rng.randint(120, 210), rng.randint(150, 220), rng.randint(190, 250)])
    bot = np.array([rng.randint(60, 200)] * 3) + rng.randint(-20, 20)
    t = np.linspace(0, 1, h)[:, None, None]
    img = (top * (1 - t) + bot * t).repeat(w, axis=1).astype(np.uint8)
    pil = Image.fromarray(img)
    d = ImageDraw.Draw(pil)
    for _ in range(int(rng.randint(3, 9) * max(1, k))):   # buildings, trees, wires, shop signs
        x0, y0 = rng.randint(-40, w), rng.randint(0, h)
        x1, y1 = x0 + int(rng.randint(20, 140) * k), y0 + int(rng.randint(20, 160) * k)
        col = tuple(int(c) for c in rng.choice([
            (rng.randint(40, 120), rng.randint(90, 160), rng.randint(40, 90)),     # tree green
            (rng.randint(150, 230),) * 3,                                           # concrete
            (rng.randint(100, 230), rng.randint(60, 200), rng.randint(40, 180)),    # painted wall
        ]))
        d.rectangle([x0, y0, x1, y1], fill=col)
    for _ in range(rng.randint(0, 3)):
        y = rng.randint(0, h)
        d.line([(0, y), (w, y + rng.randint(-30, 30))], fill=(30, 30, 30), width=1)
    arr = np.asarray(pil).astype(np.int16) + np.random.randint(-12, 12, (h, w, 3))
    return Image.fromarray(np.clip(arr, 0, 255).astype(np.uint8))


def get_background(bg_files, rng, size=None):
    size = size or OUT
    if bg_files and rng.random() < 0.85:
        im = Image.open(rng.choice(bg_files)).convert("RGB")
        s = rng.randint(min(size, min(im.size)), max(min(size, min(im.size)) + 1, min(im.size)))
        x = rng.randint(0, max(0, im.width - s))
        y = rng.randint(0, max(0, im.height - s))
        return im.crop((x, y, x + s, y + s)).resize((size, size))
    return procedural_background(rng, size)


# ------------------------------------------------------------ sign effects
def perspective(sign, rng, strength=0.18):
    """Tilt the sign as if seen from the side of the road."""
    a = np.array(sign)
    h, w = a.shape[:2]
    j = lambda: rng.uniform(-strength, strength) * w  # noqa: E731
    src = np.float32([[0, 0], [w, 0], [w, h], [0, h]])
    dst = np.float32([[j(), j()], [w + j(), j()], [w + j(), h + j()], [j(), h + j()]])
    dst -= dst.min(axis=0)
    size = (int(dst[:, 0].max()) + 1, int(dst[:, 1].max()) + 1)
    M = cv2.getPerspectiveTransform(src, dst)
    return Image.fromarray(cv2.warpPerspective(a, M, size, flags=cv2.INTER_LINEAR,
                                               borderValue=(0, 0, 0, 0)))


def fade(sign, rng):
    """Old sun-faded paint: less saturation, lighter, a little dirt."""
    rgb, alpha = sign.convert("RGB"), sign.getchannel("A")
    rgb = ImageEnhance.Color(rgb).enhance(rng.uniform(0.35, 0.9))
    rgb = ImageEnhance.Brightness(rgb).enhance(rng.uniform(0.85, 1.2))
    arr = np.asarray(rgb).astype(np.int16)
    dirt = cv2.GaussianBlur(np.random.randint(-40, 10, arr.shape[:2]).astype(np.float32), (0, 0), 6)
    arr = np.clip(arr + dirt[..., None], 0, 255).astype(np.uint8)
    out = Image.fromarray(arr).convert("RGBA")
    out.putalpha(alpha)
    return out


def add_pole(bg, x, y, w, h, rng):
    d = ImageDraw.Draw(bg)
    pw = max(3, w // 12)
    col = tuple([rng.randint(90, 170)] * 3)
    d.rectangle([x + w // 2 - pw // 2, y + h // 2, x + w // 2 + pw // 2, bg.height], fill=col)


# ------------------------------------------------------------ whole-photo effects
def occlude(img, rng):
    """A branch, wire or pole partly covering the sign."""
    d = ImageDraw.Draw(img)
    W, H = img.size
    k = W / OUT
    kind = rng.choice(["branch", "pole", "blob"])
    col = (rng.randint(20, 80), rng.randint(60, 120), rng.randint(20, 60)) if kind != "pole" else (60, 60, 60)
    if kind == "pole":
        x = rng.randint(0, W)
        d.rectangle([x, 0, x + int(rng.randint(8, 22) * k), H], fill=col)
    elif kind == "branch":
        x0, y0 = rng.choice([(0, rng.randint(0, H)), (rng.randint(0, W), 0)])
        d.line([(x0, y0), (int(rng.randint(60, 170) * k), int(rng.randint(60, 170) * k))], fill=col,
               width=int(rng.randint(4, 12) * k))
    else:
        cx, cy, r = rng.randint(0, W), rng.randint(0, H), int(rng.randint(20, 50) * k)
        d.ellipse([cx - r, cy - r, cx + r, cy + r], fill=col)
    return img


def night(img, rng):
    arr = np.asarray(img).astype(np.float32) * rng.uniform(0.25, 0.5)
    arr[..., 2] *= 1.15                                   # bluish
    glow = np.zeros(arr.shape[:2], np.float32)            # headlight / street-light glow
    H, W = arr.shape[:2]
    k = W / OUT
    cv2.circle(glow, (rng.randint(0, W), rng.randint(0, H)), int(rng.randint(30, 90) * k), 1.0, -1)
    glow = cv2.GaussianBlur(glow, (0, 0), 25 * k)[..., None] * rng.uniform(40, 110)
    arr = arr + glow * np.array([1.0, 0.85, 0.5])
    arr += np.random.normal(0, 6, arr.shape)              # sensor noise
    return Image.fromarray(np.clip(arr, 0, 255).astype(np.uint8))


def rain(img, rng):
    layer = Image.new("RGBA", img.size, (0, 0, 0, 0))
    d = ImageDraw.Draw(layer)
    slant = rng.randint(-6, 6)
    W, H = img.size
    k = W / OUT
    for _ in range(int(rng.randint(80, 200) * k * k)):
        x, y = rng.randint(0, W), rng.randint(0, H)
        L = int(rng.randint(8, 20) * k)
        d.line([(x, y), (x + slant, y + L)], fill=(220, 220, 230, rng.randint(70, 150)), width=1)
    out = Image.alpha_composite(img.convert("RGBA"), layer).convert("RGB")
    return ImageEnhance.Contrast(out).enhance(rng.uniform(0.6, 0.85))


def motion_blur(img, rng):
    k = rng.choice([5, 7, 9, 11])
    kernel = np.zeros((k, k), np.float32)
    kernel[k // 2, :] = 1.0 / k
    M = cv2.getRotationMatrix2D((k / 2, k / 2), rng.uniform(0, 180), 1)
    kernel = cv2.warpAffine(kernel, M, (k, k))
    kernel /= kernel.sum() + 1e-6
    return Image.fromarray(cv2.filter2D(np.asarray(img), -1, kernel))


def jpeg(img, rng):
    buf = io.BytesIO()
    img.save(buf, "JPEG", quality=rng.randint(25, 85))
    return Image.open(io.BytesIO(buf.getvalue())).convert("RGB")


# ------------------------------------------------------------ one sample
def make_sample(template, bg_files, rng):
    """Returns (image, tags). tags = list of effects used (handy for robustness analysis)."""
    tags = []
    bg = get_background(bg_files, rng)

    sign = template.copy()
    if rng.random() < 0.35:
        sign = fade(sign, rng); tags.append("faded")
    sign = sign.rotate(rng.uniform(-12, 12), resample=Image.BICUBIC, expand=True)
    if rng.random() < 0.7:
        sign = perspective(sign, rng); tags.append("angle")

    # size: mostly the sign fills the crop (like a detector crop), sometimes it's far away
    frac = rng.uniform(0.35, 0.95) if rng.random() > 0.2 else rng.uniform(0.18, 0.35)
    if frac < 0.35:
        tags.append("far")
    side = int(OUT * frac)
    scale = side / max(sign.size)
    sign = sign.resize((max(1, int(sign.width * scale)), max(1, int(sign.height * scale))), Image.LANCZOS)
    x = rng.randint(0, max(0, OUT - sign.width))
    y = rng.randint(0, max(0, OUT - sign.height))
    if rng.random() < 0.5:
        add_pole(bg, x, y, sign.width, sign.height, rng)
    bg.paste(sign, (x, y), sign)
    img = bg

    # lighting
    img = ImageEnhance.Brightness(img).enhance(rng.uniform(0.7, 1.3))
    img = ImageEnhance.Contrast(img).enhance(rng.uniform(0.75, 1.25))

    if rng.random() < 0.15:
        img = occlude(img, rng); tags.append("occluded")
    if rng.random() < 0.15:
        img = night(img, rng); tags.append("night")
    elif rng.random() < 0.12:
        img = rain(img, rng); tags.append("rain")
    r = rng.random()
    if r < 0.15:
        img = motion_blur(img, rng); tags.append("blur")
    elif r < 0.30:
        img = img.filter(ImageFilter.GaussianBlur(rng.uniform(0.8, 2.2))); tags.append("blur")
    img = jpeg(img, rng)
    return img, tags


def main(per_class=SYNTH_PER_CLASS, seed=SEED, only=None):
    """only = list of slugs -> make just those classes and keep the other classes' tags."""
    rng = random.Random(seed)
    np.random.seed(seed)
    bg_files = load_backgrounds()
    print(f"backgrounds: {len(bg_files)} photos" + ("" if bg_files else " (none -> using procedural backgrounds)"))
    signs = load_signs()
    log = []
    if only:
        signs = [r for r in signs if r["slug"] in only]
    signs = [r for r in signs if r["category"] != "none"]   # not_a_sign: real crops only
    for row in signs:
        slug = row["slug"]
        tpl_path = os.path.join(TEMPLATE_DIR, f"{slug}.png")
        if not os.path.exists(tpl_path):
            print(f"  ! missing template for {slug}, run render_signs.py first")
            continue
        template = Image.open(tpl_path).convert("RGBA")
        out_dir = os.path.join(SYNTH_DIR, slug)
        os.makedirs(out_dir, exist_ok=True)
        for i in range(per_class):
            img, tags = make_sample(template, bg_files, rng)
            name = f"{i:04d}.jpg"
            img.save(os.path.join(out_dir, name), quality=92)
            log.append(f"{slug}/{name},{'|'.join(tags)}")
        print(f"  {slug}: {per_class}")
    tag_path = os.path.join(SYNTH_DIR, "tags.csv")
    if only and os.path.exists(tag_path):            # keep the tags of the classes we did not touch
        old = [l.rstrip("\n") for l in open(tag_path)][1:]
        log = [l for l in old if l and l.split("/")[0] not in only] + log
    with open(tag_path, "w") as f:
        f.write("file,tags\n" + "\n".join(log) + "\n")
    print(f"done -> {SYNTH_DIR}  ({len(log)} images)")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--per-class", type=int, default=SYNTH_PER_CLASS)
    ap.add_argument("--seed", type=int, default=SEED)
    ap.add_argument("--only", nargs="+", default=None, help="slugs to (re)make, e.g. --only divided_road")
    ap.add_argument("--out", default=None, help="output folder (default data/synthetic)")
    a = ap.parse_args()
    if a.out:
        SYNTH_DIR = a.out
    main(a.per_class, a.seed, a.only)
