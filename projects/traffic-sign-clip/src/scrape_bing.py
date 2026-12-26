"""
Step 3a - Scrape real photos from Bing image search.

For every sign we search a few queries ("Cambodia no U-turn road sign", ...)
and save the results to data/raw/<slug>/bing_*.jpg.
We also grab plain Phnom Penh street photos into data/backgrounds/
(used by synth.py so fake images look like real Cambodian streets).

Search results are NOISY: wrong signs, drawings, memes. clean.py fixes that.
Copyright: images belong to their owners - use for training/research only,
do NOT republish them.

Run:  python src/scrape_bing.py --per-query 60
Needs: pip install icrawler
"""
import argparse
import logging
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from config import BACKGROUND_DIR, RAW_DIR, load_signs  # noqa: E402

BACKGROUND_QUERIES = [
    "Phnom Penh street", "Phnom Penh road traffic", "Cambodia road",
    "Siem Reap street", "Cambodia national road", "Phnom Penh boulevard",
]


def queries_for(row):
    name = row["name_en"]
    return [f"Cambodia {name} road sign", f"{name} traffic sign", f"{name} sign photo street"]


def crawl(query, out_dir, n, prefix):
    from icrawler.builtin import BingImageCrawler
    os.makedirs(out_dir, exist_ok=True)
    existing = len(os.listdir(out_dir))
    c = BingImageCrawler(storage={"root_dir": out_dir}, log_level=logging.ERROR,
                         downloader_threads=4)
    # file_idx_offset avoids overwriting files from the previous query
    c.crawl(keyword=query, max_num=n, file_idx_offset=existing, min_size=(80, 80))
    # prefix new files so we know where they came from
    for f in sorted(os.listdir(out_dir)):
        if not f.startswith(("bing_", "mly_")):
            os.rename(os.path.join(out_dir, f), os.path.join(out_dir, f"{prefix}_{f}"))


def main(per_query, skip_backgrounds):
    signs = load_signs()
    for row in signs:
        out = os.path.join(RAW_DIR, row["slug"])
        for q in queries_for(row):
            print(f"[{row['slug']}] {q}")
            try:
                crawl(q, out, per_query, "bing")
            except Exception as e:
                print("   failed:", e)
    if not skip_backgrounds:
        for q in BACKGROUND_QUERIES:
            print(f"[background] {q}")
            try:
                crawl(q, BACKGROUND_DIR, per_query, "bing")
            except Exception as e:
                print("   failed:", e)
    print("done. Next: python src/clean.py")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--per-query", type=int, default=60)
    ap.add_argument("--skip-backgrounds", action="store_true")
    a = ap.parse_args()
    main(a.per_query, a.skip_backgrounds)
