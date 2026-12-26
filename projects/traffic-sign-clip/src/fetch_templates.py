"""
Step 2a (better version) - download REAL sign graphics from Wikipedia/Wikimedia.

How it works:
  1. Ask the Wikipedia API for the page "Road signs in Cambodia"
  2. Read every gallery item: its image file + its caption ("No U-turn")
  3. Match each caption to our signs.csv names (fuzzy text match)
  4. Download a 256px PNG of the matched image into data/templates/<slug>.png

Signs with no good match keep the hand-drawn template from render_signs.py.
Run this BEFORE render_signs.py (render_signs never overwrites real templates).

Run:  python src/fetch_templates.py
Needs internet (works on Colab; Wikimedia is free to use - check each file's license page).
"""
import difflib
import io
import os
import re
import sys
import time

import requests
from PIL import Image

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from config import TEMPLATE_DIR, load_signs  # noqa: E402

API = "https://en.wikipedia.org/w/api.php"
PAGE = "Road_signs_in_Cambodia"
HEADERS = {"User-Agent": "traffic-sign-clip-student-project/1.0 (educational use)"}
MIN_SCORE = 0.72        # how similar a caption must be to count as a match


def gallery_items():
    """Return list of (file_name, caption) from the page's galleries."""
    r = requests.get(API, params={"action": "parse", "page": PAGE, "prop": "text",
                                  "format": "json", "formatversion": 2},
                     headers=HEADERS, timeout=30)
    r.raise_for_status()
    html = r.json()["parse"]["text"]
    items = []
    # each gallery box:  ...href="/wiki/File:XYZ.svg"... <div class="gallerytext">Caption</div>
    for block in re.split(r'<li class="gallerybox"', html)[1:]:
        f = re.search(r'/wiki/File:([^"#?]+)"', block)
        cap = re.search(r'class="gallerytext"[^>]*>(.*?)</div>', block, re.S)
        if f and cap:
            caption = re.sub(r"<[^>]+>", "", cap.group(1)).strip()
            items.append((requests.utils.unquote(f.group(1)), caption))
    return items


def norm(s):
    s = s.lower().replace("km/h", "").replace("-", " ")
    s = re.sub(r"\(.*?\)", "", s)
    return re.sub(r"[^a-z0-9 ]", "", s).strip()


def best_match(name, items):
    scored = [(difflib.SequenceMatcher(None, norm(name), norm(cap)).ratio(), f, cap) for f, cap in items]
    scored.sort(reverse=True)
    return scored[0] if scored else (0, None, None)


def download_png(file_name, size=256):
    url = f"https://commons.wikimedia.org/wiki/Special:FilePath/{requests.utils.quote(file_name)}"
    r = requests.get(url, params={"width": size}, headers=HEADERS, timeout=30)
    r.raise_for_status()
    im = Image.open(io.BytesIO(r.content)).convert("RGBA")
    # square canvas, sign centred, transparent around it
    side = max(im.size)
    sq = Image.new("RGBA", (side, side), (0, 0, 0, 0))
    sq.paste(im, ((side - im.width) // 2, (side - im.height) // 2), im)
    return sq.resize((size, size), Image.LANCZOS)


def main():
    os.makedirs(TEMPLATE_DIR, exist_ok=True)
    items = gallery_items()
    print(f"found {len(items)} gallery images on the Wikipedia page")
    report = []
    for row in load_signs():
        score, f, cap = best_match(row["name_en"], items)
        if score < MIN_SCORE:
            report.append((row["slug"], "NO MATCH", f"best was '{cap}' ({score:.2f})"))
            continue
        try:
            download_png(f).save(os.path.join(TEMPLATE_DIR, f"{row['slug']}.png"))
            report.append((row["slug"], "OK", f"{cap} <- {f} ({score:.2f})"))
        except Exception as e:  # keep going, the hand-drawn template is the fallback
            report.append((row["slug"], "FAILED", str(e)[:80]))
        time.sleep(0.3)  # be polite to Wikimedia
    for slug, status, info in report:
        print(f"{status:8s} {slug:28s} {info}")
    ok = sum(1 for r in report if r[1] == "OK")
    print(f"\n{ok}/{len(report)} real templates saved. Now run render_signs.py to draw the rest.")
    print("CHECK data/templates/ by eye - a wrong match means wrong training data!")


if __name__ == "__main__":
    main()
