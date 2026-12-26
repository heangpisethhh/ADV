"""
Step 4 - Clean the scraped images (data/raw -> data/clean).

Scraped data is messy. Four filters, cheapest first:
  1. broken / tiny files        -> drop
  2. near-duplicates            -> keep one (perceptual hash: similar images get similar hashes)
  3. CLIP zero-shot check       -> drop if CLIP thinks it is clearly NOT this sign
  4. YOU look at a contact sheet -> delete obvious mistakes (outputs/clean_review/<slug>.jpg)

Analogy: sorting rice - remove stones first (broken files), then double grains
(duplicates), then the bad grains (wrong signs).

Run:  python src/clean.py               (CLIP check: true class must be in CLIP's top-5)
      python src/clean.py --topk 10     (looser)    --no-clip  (skip step 3)
"""
import argparse
import os
import shutil
import sys

from PIL import Image

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from config import CLEAN_DIR, OUT, RAW_DIR, load_signs  # noqa: E402

MIN_SIDE = 48
HASH_DIST = 5          # hashes closer than this = duplicate


def ok_image(path):
    try:
        with Image.open(path) as im:
            im.verify()
        with Image.open(path) as im:
            return min(im.size) >= MIN_SIDE
    except Exception:
        return False


def dedupe(paths):
    import imagehash
    kept, hashes = [], []
    for p in paths:
        h = imagehash.phash(Image.open(p).convert("RGB"))
        if all(h - other > HASH_DIST for other in hashes):
            kept.append(p)
            hashes.append(h)
    return kept


def clip_filter(per_class, signs, topk):
    import torch
    from model import DEVICE, class_text_embeddings, load_clip
    model, _, tf, tok = load_clip()
    text = class_text_embeddings(model, tok, signs)
    slugs = [s["slug"] for s in signs]
    kept = {}
    for slug, paths in per_class.items():
        if slug not in slugs:
            continue
        idx = slugs.index(slug)
        keep = []
        for i in range(0, len(paths), 64):
            batch = paths[i:i + 64]
            x = torch.stack([tf(Image.open(p).convert("RGB")) for p in batch]).to(DEVICE)
            with torch.no_grad():
                f = torch.nn.functional.normalize(model.encode_image(x).float(), dim=-1)
            rank = (f @ text.T).argsort(dim=1, descending=True)[:, :topk]
            keep += [p for p, r in zip(batch, rank) if idx in r.tolist()]
        kept[slug] = keep
        print(f"  {slug:28s} CLIP kept {len(keep)}/{len(paths)}")
    return kept


def contact_sheet(paths, out_path, cols=10, size=96):
    if not paths:
        return
    rows = (len(paths) + cols - 1) // cols
    sheet = Image.new("RGB", (cols * size, rows * size), "white")
    for i, p in enumerate(paths):
        sheet.paste(Image.open(p).convert("RGB").resize((size, size)), ((i % cols) * size, (i // cols) * size))
    sheet.save(out_path, quality=85)


def main(topk, use_clip):
    signs = load_signs()
    per_class = {}
    for s in signs:
        d = os.path.join(RAW_DIR, s["slug"])
        if not os.path.isdir(d):
            continue
        files = sorted(os.path.join(d, f) for f in os.listdir(d))
        good = [p for p in files if ok_image(p)]
        uniq = dedupe(good)
        per_class[s["slug"]] = uniq
        print(f"{s['slug']:28s} raw {len(files):4d}  readable {len(good):4d}  unique {len(uniq):4d}")
    if not per_class:
        sys.exit("No scraped images in data/raw - run scrape_bing.py / scrape_mapillary.py first.")

    if use_clip:
        per_class = clip_filter(per_class, signs, topk)

    review = os.path.join(OUT, "clean_review")
    os.makedirs(review, exist_ok=True)
    total = 0
    for slug, paths in per_class.items():
        out = os.path.join(CLEAN_DIR, slug)
        os.makedirs(out, exist_ok=True)
        for p in paths:
            shutil.copy(p, os.path.join(out, os.path.basename(p)))
        contact_sheet(paths[:100], os.path.join(review, f"{slug}.jpg"))
        total += len(paths)
    print(f"\n{total} clean images -> {CLEAN_DIR}")
    print(f"LOOK at {review}/<slug>.jpg and delete wrong images from data/clean/<slug>/ (10 min well spent).")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--topk", type=int, default=5)
    ap.add_argument("--no-clip", action="store_true")
    a = ap.parse_args()
    main(a.topk, not a.no_clip)
