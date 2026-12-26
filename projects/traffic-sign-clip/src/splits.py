"""
Step 5 - Decide which image is used for what: train / val / test.

  train  = the model learns from these
  val    = we check progress during training (pick the best epoch)
  test   = the FINAL exam. Never seen during training. Must be REAL photos.

Sources -> splits:
  data/synthetic/<slug>/   -> 90% train, 10% val
  data/clean/<slug>/       -> 80% train, 20% val   (scraped real photos)
  data/test_real/<slug>/   -> test                 (YOUR photos, different places)

No real test photos yet? We generate a separate synthetic test set with another
random seed (split = "test_synth") so the pipeline still runs - but report it
honestly: a synthetic test is easier than real streets.

Run:  python src/splits.py
"""
import csv
import os
import random
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from config import CLEAN_DIR, DATA, SEED, SPLITS_CSV, SYNTH_DIR, TEST_DIR, load_signs  # noqa: E402

IMG_EXT = (".jpg", ".jpeg", ".png", ".webp")
SYNTH_TEST_DIR = os.path.join(DATA, "synthetic_test")


def list_images(folder):
    if not os.path.isdir(folder):
        return []
    return sorted(os.path.join(folder, f) for f in os.listdir(folder) if f.lower().endswith(IMG_EXT))


def split_list(paths, val_frac, rng):
    paths = paths[:]
    rng.shuffle(paths)
    n_val = max(1, int(len(paths) * val_frac)) if len(paths) >= 2 else 0
    return paths[n_val:], paths[:n_val]


def main():
    rng = random.Random(SEED)
    signs = load_signs()
    rows = []
    n_test_real = 0
    for s in signs:
        slug = s["slug"]
        tr, va = split_list(list_images(os.path.join(SYNTH_DIR, slug)), 0.10, rng)
        rows += [(p, slug, "train", "synthetic") for p in tr] + [(p, slug, "val", "synthetic") for p in va]
        tr, va = split_list(list_images(os.path.join(CLEAN_DIR, slug)), 0.20, rng)
        rows += [(p, slug, "train", "scraped") for p in tr] + [(p, slug, "val", "scraped") for p in va]
        te = list_images(os.path.join(TEST_DIR, slug))
        rows += [(p, slug, "test", "real") for p in te]
        n_test_real += len(te)

    if n_test_real == 0:
        print("No real test photos in data/test_real/<slug>/ -> making a synthetic test set instead.")
        if not os.path.isdir(SYNTH_TEST_DIR):
            synth_main_to(SYNTH_TEST_DIR, per_class=30, seed=SEED + 1000)
        for s in signs:
            rows += [(p, s["slug"], "test_synth", "synthetic") for p in list_images(os.path.join(SYNTH_TEST_DIR, s["slug"]))]

    # store paths relative to the project root so the folder can be moved (e.g. to Colab/Drive)
    root = os.path.dirname(DATA)
    with open(SPLITS_CSV, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["path", "label", "split", "source"])
        for p, lab, sp, src in rows:
            w.writerow([os.path.relpath(p, root), lab, sp, src])

    from collections import Counter
    c = Counter((r[2], r[3]) for r in rows)
    for k in sorted(c):
        print(f"  {k[0]:10s} {k[1]:10s} {c[k]:6d}")
    print(f"-> {SPLITS_CSV}")


def synth_main_to(out_dir, per_class, seed):
    """Run synth.py but write into another folder (for the synthetic test set)."""
    import synth
    old = synth.SYNTH_DIR
    synth.SYNTH_DIR = out_dir
    try:
        synth.main(per_class=per_class, seed=seed)
    finally:
        synth.SYNTH_DIR = old


if __name__ == "__main__":
    main()
