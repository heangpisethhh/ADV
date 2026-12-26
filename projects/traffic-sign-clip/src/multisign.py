"""
Step 9c - Explain MANY signs in one photo.

    street photo
        |  1. DETECTOR finds every sign  ->  boxes            ("where?")
        |  2. crop each box (+25% margin, square)
        |  3. fine-tuned CLIP names each crop + confidence     ("which one?")
        |  4. card per sign from signs.csv                     ("what does it mean? fine?")
        v  5. one combined summary: DON'T / MUST / WATCH OUT / INFO

Analogy: a spotter points at every sign on the street (detector),
then a reader identifies each one (CLIP), then a teacher sums up the rules (summary).

Detectors:
  "yolo"   - our trained YOLO11n (outputs/detector/best.pt)
  "owlv2"  - zero-shot OWLv2 (Google): you just type "a traffic sign", no training.
             It is ALSO built on CLIP-style image-text matching -> nice baseline.

Run:  python src/multisign.py street.jpg                 -> prints the explanation, saves street_explained.jpg
      python src/multisign.py street.jpg --detector owlv2
"""
import argparse
import os
import sys

from PIL import Image, ImageDraw, ImageFont

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import config  # noqa: E402

CATEGORY_GROUP = {            # how each sign category reads to a driver
    "prohibitory": "DON'T",
    "mandatory": "MUST",
    "priority": "MUST",
    "warning": "WATCH OUT",
    "temporary": "WATCH OUT",
    "information": "INFO",
}
GROUP_ORDER = ["DON'T", "MUST", "WATCH OUT", "INFO"]
GROUP_COLOR = {"DON'T": (210, 30, 45), "MUST": (20, 90, 200), "WATCH OUT": (235, 170, 0),
               "INFO": (40, 150, 90), "?": (140, 140, 140)}


# ------------------------------------------------------------------ detectors
class YoloDetector:
    def __init__(self, weights=None, conf=None):
        conf = config.DETECT_CONF if conf is None else conf
        from ultralytics import YOLO
        self.model = YOLO(weights or os.path.join(config.OUT, "detector", "best.pt"))
        self.conf = conf

    def __call__(self, img):
        r = self.model.predict(img, conf=self.conf, verbose=False)[0]
        return [(tuple(b.xyxy[0].tolist()), float(b.conf[0])) for b in r.boxes]


class OwlDetector:
    """Zero-shot: text queries -> boxes. No training needed."""
    QUERIES = ["a traffic sign", "a road sign", "a circular road sign", "a warning sign"]

    def __init__(self, conf=0.15, name="google/owlv2-base-patch16-ensemble"):
        import torch
        from transformers import Owlv2ForObjectDetection, Owlv2Processor
        self.torch = torch
        self.dev = "cuda" if torch.cuda.is_available() else "cpu"
        self.proc = Owlv2Processor.from_pretrained(name)
        self.model = Owlv2ForObjectDetection.from_pretrained(name).to(self.dev).eval()
        self.conf = conf

    def __call__(self, img):
        img = img.convert("RGB")
        inp = self.proc(text=[self.QUERIES], images=img, return_tensors="pt").to(self.dev)
        with self.torch.no_grad():
            out = self.model(**inp)
        side = max(img.size)                     # OWLv2 pads the image to a square
        res = (getattr(self.proc, "post_process_object_detection", None) or self.proc.post_process_grounded_object_detection)(out, threshold=self.conf,
                                                      target_sizes=self.torch.tensor([[side, side]]))[0]
        boxes = [(tuple(b.tolist()), float(s)) for b, s in zip(res["boxes"], res["scores"])]
        return nms(boxes, 0.5)                   # several queries can box the same sign


def nms(boxes, thr):
    """Keep the best box when several overlap a lot (non-maximum suppression)."""
    keep = []
    for b, s in sorted(boxes, key=lambda x: -x[1]):
        if all(iou(b, k) < thr for k, _ in keep):
            keep.append((b, s))
    return keep


def iou(a, b):
    x0, y0, x1, y1 = max(a[0], b[0]), max(a[1], b[1]), min(a[2], b[2]), min(a[3], b[3])
    inter = max(0, x1 - x0) * max(0, y1 - y0)
    return inter / max(1e-6, (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter)


def make_detector(kind="yolo", **kw):
    return OwlDetector(**kw) if kind == "owlv2" else YoloDetector(**kw)


# ------------------------------------------------------------------ explainer
def square_crop(img, box, pad=0.25):
    """Square crop around a box with some margin - matches how CLIP was trained (sign fills the crop)."""
    x0, y0, x1, y1 = box
    side = max(x1 - x0, y1 - y0) * (1 + 2 * pad)
    cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
    return img.crop((int(cx - side / 2), int(cy - side / 2), int(cx + side / 2), int(cy + side / 2)))


class MultiSignExplainer:
    def __init__(self, detector="yolo", method=None, predictor=None, det_kw=None):
        from predictor import Predictor
        self.detector = make_detector(detector, **(det_kw or {}))
        if predictor is None:
            has_ft = os.path.exists(os.path.join(config.OUT, "finetune", "lora.pt"))
            predictor = Predictor(method or ("finetune" if has_ft else "zeroshot"))
        self.pred = predictor

    def explain(self, img, max_signs=12, hide_unsure=True):
        """hide_unsure: drop boxes where the detector is weak AND CLIP is not sure (usually not a sign).
        evaluate_multi.py passes False so every box is counted."""
        img = img.convert("RGB")
        dets = sorted(self.detector(img), key=lambda d: -d[1])[:max_signs]
        dets = sorted(dets, key=lambda d: (d[0][0], d[0][1]))          # number signs left -> right
        if not dets:
            return []
        P = self.pred.probs([square_crop(img, b) for b, _ in dets])
        results = []
        for (box, dscore), p in zip(dets, P):
            top = p.topk(3)
            top3 = [(self.pred.signs[i], v) for v, i in zip(top.values.tolist(), top.indices.tolist())]
            row, prob = top3[0]
            results.append({"box": box, "det_score": dscore, "sign": row, "prob": prob, "top3": top3,
                            "confident": prob >= config.CONFIDENCE_THRESHOLD})
        results = [r for r in results if r["sign"]["category"] != "none"]   # CLIP says: not a sign -> drop the box
        if hide_unsure:
            results = [r for r in results if r["confident"] or r["det_score"] >= config.HIDE_UNSURE_BELOW]
        return results


# ------------------------------------------------------------------ combined explanation
def group_of(r):
    return CATEGORY_GROUP.get(r["sign"]["category"], "INFO") if r["confident"] else "?"


def summarize(results):
    """-> list of (group, line). Plain-language rules for the whole scene, most important first."""
    if not results:
        return [("INFO", "No traffic signs found. Try a closer or sharper photo.")]
    lines, seen = [], set()
    for g in GROUP_ORDER + ["?"]:
        for i, r in enumerate(results, 1):
            if group_of(r) != g:
                continue
            s = r["sign"]
            if g == "?":
                guesses = " / ".join(x["name_en"] for x, _ in r["top3"])
                lines.append(("?", f"#{i} not sure - maybe {guesses}. Look again."))
                continue
            if s["slug"] in seen:                      # same sign twice (e.g. both sides of the road)
                continue
            seen.add(s["slug"])
            fine = s.get("fine_riel", "")
            fine_txt = f"  (fine: {fine})" if fine and not fine.lower().startswith("no fine") else ""
            lines.append((g, f"#{i} {s['name_en']} - {s['meaning_draft']}{fine_txt}"))
    slugs = {r["sign"]["slug"] for r in results if r["confident"]}
    if "parking_lot" in slugs and slugs & {"no_parking", "no_stopping", "no_parking_odd_days", "no_parking_even_days"}:
        lines.append(("INFO", "Parking signs seem to disagree - check which one applies to your spot."))
    return lines


def summary_text(results):
    n = len(results)
    head = f"{n} sign{'s' if n != 1 else ''} found."
    return head + "\n" + "\n".join(f"[{g}] {t}" for g, t in summarize(results))


def draw(img, results):
    """Numbered, colour-coded boxes on a copy of the photo."""
    out = img.convert("RGB").copy()
    d = ImageDraw.Draw(out)
    w = max(2, out.width // 300)
    try:
        f = ImageFont.truetype("DejaVuSans-Bold.ttf", max(14, out.width // 45))
    except OSError:
        f = ImageFont.load_default()
    for i, r in enumerate(results, 1):
        col = GROUP_COLOR[group_of(r)]
        x0, y0, x1, y1 = r["box"]
        d.rectangle([x0, y0, x1, y1], outline=col, width=w)
        tag = f"{i}" if r["confident"] else f"{i}?"
        tb = d.textbbox((0, 0), tag, font=f)
        tw, th = tb[2] - tb[0] + 10, tb[3] - tb[1] + 8
        ty = y0 - th if y0 - th >= 0 else y1
        d.rectangle([x0, ty, x0 + tw, ty + th], fill=col)
        d.text((x0 + 5, ty + 2 - tb[1]), tag, font=f, fill=(255, 255, 255))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("image")
    ap.add_argument("--detector", choices=["yolo", "owlv2"], default="yolo")
    a = ap.parse_args()
    ex = MultiSignExplainer(a.detector)
    img = Image.open(a.image)
    res = ex.explain(img)
    print(summary_text(res))
    out = os.path.splitext(a.image)[0] + "_explained.jpg"
    draw(img, res).save(out, quality=92)
    print("->", out)


if __name__ == "__main__":
    main()
