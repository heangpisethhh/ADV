"""
Turn data/mapillary_raw (photos + meta.jsonl from the download cell) into detector
training scenes: data/scenes/mapillary_train|mapillary_val/{images,labels}.
Skips 360-degree panoramas. Signs outside our classes become 'other_sign'.
Run:  python src/mapillary_raw_to_scenes.py
"""
import json, os, shutil, sys
from PIL import Image
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from config import DATA, load_signs  # noqa: E402
from scrape_mapillary import SIGN_PREFIXES, decode_box, to_slug  # noqa: E402

RAW = os.path.join(DATA, "mapillary_raw")
SCENES = os.path.join(DATA, "scenes")


def main():
    signs = load_signs()
    ids = {s["slug"]: s["class_id"] for s in signs}
    other = len(signs)
    n_img = n_box = n_pano = 0
    for line in open(os.path.join(RAW, "meta.jsonl")):
        m = json.loads(line)
        src = os.path.join(RAW, "images", f"{m['image_id']}.jpg")
        if not os.path.exists(src):
            continue
        im = Image.open(src)
        if im.width / im.height >= 1.9:
            n_pano += 1
            continue
        out = []
        for d in m.get("detections", []):
            v = d.get("value", "")
            if v.split("--")[0] not in SIGN_PREFIXES:
                continue
            try:
                x0, y0, x1, y1 = decode_box(d["geometry"], im.width, im.height)
            except Exception:
                continue
            if min(x1 - x0, y1 - y0) < 6:
                continue
            c = ids.get(to_slug(v), other)
            out.append(f"{c} {(x0 + x1) / 2 / im.width:.6f} {(y0 + y1) / 2 / im.height:.6f} "
                       f"{(x1 - x0) / im.width:.6f} {(y1 - y0) / im.height:.6f}")
        if not out:
            continue
        split = "mapillary_val" if int(str(m["image_id"])[-1]) < 2 else "mapillary_train"
        for sub in ("images", "labels"):
            os.makedirs(os.path.join(SCENES, split, sub), exist_ok=True)
        shutil.copy(src, os.path.join(SCENES, split, "images", f"mly_{m['image_id']}.jpg"))
        open(os.path.join(SCENES, split, "labels", f"mly_{m['image_id']}.txt"), "w").write("\n".join(out) + "\n")
        n_img += 1
        n_box += len(out)
    print(f"{n_img} street photos, {n_box} sign boxes -> {SCENES}/mapillary_*  (skipped {n_pano} panoramas)")


if __name__ == "__main__":
    main()
