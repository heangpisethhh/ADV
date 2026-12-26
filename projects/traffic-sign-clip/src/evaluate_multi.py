"""
Step 9d - Evaluate MULTI-SIGN photos (detector + CLIP together).

Three levels, from "did we see it?" to "did we get the whole photo right?":

  1. DETECTION   (where are the signs?)
     Precision = of the boxes we drew, how many are real signs?
     Recall    = of the real signs, how many did we box?    <- most important: a missed sign = no warning
     AP@0.5    = area under the precision-recall curve; a box "counts" when IoU >= 0.5
     IoU       = overlap / union of predicted and true box (1 = perfect, 0.5 = half overlap)

  2. PER SIGN    (found AND named correctly?)
     A true sign is correct only if a box matched it AND CLIP named it right.
     A missed sign counts as wrong.

  3. PER PHOTO   (is the whole explanation right?)
     % of photos where EVERY sign was found and named correctly.

Also split by crowd size (1, 2, 3, 4-5 signs) and sign size (small < 32 px, medium, large).

Test sets:
  data/scenes/test        synthetic scenes (made by synth_scenes.py)
  data/test_scenes        YOUR real photos, boxes drawn in CVAT/Roboflow (YOLO format,
                          class ids from data/scenes/classes.txt)  <- the honest exam

Run:  python src/evaluate_multi.py --detectors yolo owlv2
Output: outputs/eval_multi/results_multi.md, metrics.json, examples/*.jpg
"""
import argparse
import glob
import json
import os
import sys
from collections import defaultdict

import numpy as np
from PIL import Image

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import config  # noqa: E402
from multisign import MultiSignExplainer, draw, iou  # noqa: E402

OTHER_SIGN = len(config.load_signs())   # 'other_sign' = one past our classes


def load_set(folder):
    """-> list of (image_path, [(cls, x0, y0, x1, y1), ...]) in pixels."""
    items = []
    for ip in sorted(glob.glob(os.path.join(folder, "images", "*"))):
        lp = os.path.join(folder, "labels", os.path.splitext(os.path.basename(ip))[0] + ".txt")
        w, h = Image.open(ip).size
        gts = []
        if os.path.exists(lp):
            for line in open(lp):
                p = line.split()
                if len(p) == 5:
                    c, cx, cy, bw, bh = int(p[0]), *map(float, p[1:])
                    gts.append((c, (cx - bw / 2) * w, (cy - bh / 2) * h, (cx + bw / 2) * w, (cy + bh / 2) * h))
        items.append((ip, gts))
    return items


def match(preds, gts, thr=0.5):
    """Greedy matching, best-scoring box first. -> dict gt_index -> pred_index, and per-pred TP flags."""
    used, pairs, tp = set(), {}, []
    for pi in sorted(range(len(preds)), key=lambda i: -preds[i]["det_score"]):
        best, bj = thr, None
        for j, g in enumerate(gts):
            if j in used:
                continue
            o = iou(preds[pi]["box"], g[1:])
            if o >= best:
                best, bj = o, j
        if bj is None:
            tp.append((preds[pi]["det_score"], 0))
        else:
            used.add(bj)
            pairs[bj] = pi
            tp.append((preds[pi]["det_score"], 1))
    return pairs, tp


def average_precision(tp_list, n_gt):
    """AP@0.5 from (score, is_true_positive) over the whole test set (all-point interpolation)."""
    if n_gt == 0 or not tp_list:
        return 0.0
    tp_list = sorted(tp_list, key=lambda x: -x[0])
    tps = np.cumsum([t for _, t in tp_list])
    fps = np.cumsum([1 - t for _, t in tp_list])
    rec = tps / n_gt
    prec = tps / np.maximum(tps + fps, 1)
    prec = np.maximum.accumulate(prec[::-1])[::-1]
    r = np.concatenate([[0], rec])
    return float(np.sum((r[1:] - r[:-1]) * prec))


def size_bucket(g):
    side = max(g[3] - g[1], g[4] - g[2])
    return "small(<32px)" if side < 32 else ("medium" if side < 96 else "large(>=96px)")


def crowd_bucket(n):
    return f"{n} sign" + ("s" if n > 1 else "") if n <= 3 else "4-5 signs"


def evaluate(explainer, items, report_conf, ex_dir, n_examples=6):
    all_tp, n_gt_all = [], 0
    det_found = defaultdict(lambda: [0, 0])          # bucket -> [found, total]
    e2e = defaultdict(lambda: [0, 0])                # bucket -> [correct, total]
    photos_ok = photos = 0
    fp_total = 0
    os.makedirs(ex_dir, exist_ok=True)
    for k, (ip, gts) in enumerate(items):
        img = Image.open(ip).convert("RGB")
        res = explainer.explain(img, max_signs=30, hide_unsure=False)
        pairs, tp = match(res, gts)
        all_tp += tp
        n_gt_all += len(gts)
        fp_total += sum(1 for s, t in tp if t == 0 and s >= report_conf)
        ours = [j for j, g in enumerate(gts) if g[0] != OTHER_SIGN]
        all_right = True
        for j, g in enumerate(gts):
            found = j in pairs and res[pairs[j]]["det_score"] >= report_conf
            for b in ("all", size_bucket(g), crowd_bucket(len(gts))):
                det_found[b][0] += found
                det_found[b][1] += 1
            if j in ours:
                ok = found and res[pairs[j]]["sign"]["class_id"] == g[0]
                for b in ("all", size_bucket(g), crowd_bucket(len(gts))):
                    e2e[b][0] += ok
                    e2e[b][1] += 1
                all_right &= ok
        if ours:
            photos += 1
            photos_ok += all_right
        if k < n_examples:
            draw(img, [r for r in res if r["det_score"] >= report_conf]).save(
                os.path.join(ex_dir, os.path.basename(ip)), quality=88)
    tp_at = sum(1 for s, t in all_tp if t and s >= report_conf)
    pred_at = sum(1 for s, _ in all_tp if s >= report_conf)
    return {
        "images": len(items), "true_signs": n_gt_all,
        "detection": {"AP50": average_precision(all_tp, n_gt_all),
                      "precision": tp_at / max(1, pred_at), "recall": tp_at / max(1, n_gt_all),
                      "false_boxes_per_photo": fp_total / max(1, len(items)),
                      "recall_by": {b: v[0] / max(1, v[1]) for b, v in sorted(det_found.items())}},
        "per_sign_accuracy": {b: v[0] / max(1, v[1]) for b, v in sorted(e2e.items())},
        "per_photo_all_correct": photos_ok / max(1, photos),
    }


def write_md(all_res, path):
    L = ["# Multi-sign results\n",
         "| Test set | Detector | Photos | Signs | AP@0.5 | Precision | Recall | False boxes / photo | Per-sign acc. | Whole photo correct |",
         "|---|---|---|---|---|---|---|---|---|---|"]
    for (ts, det), m in all_res.items():
        d = m["detection"]
        L.append(f"| {ts} | {det} | {m['images']} | {m['true_signs']} | {d['AP50']:.3f} | {d['precision']:.3f} | "
                 f"{d['recall']:.3f} | {d['false_boxes_per_photo']:.2f} | {m['per_sign_accuracy'].get('all', 0):.3f} | "
                 f"{m['per_photo_all_correct']:.3f} |")
    for (ts, det), m in all_res.items():
        L += [f"\n## {ts} · {det}: by sign size and crowd size\n", "| Group | Detection recall | Per-sign accuracy |", "|---|---|---|"]
        for b, r in m["detection"]["recall_by"].items():
            L.append(f"| {b} | {r:.3f} | {m['per_sign_accuracy'].get(b, float('nan')):.3f} |")
    open(path, "w").write("\n".join(L) + "\n")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--detectors", nargs="+", default=["yolo"], choices=["yolo", "owlv2"])
    ap.add_argument("--method", default=None, help="CLIP method: finetune (default if trained) / zeroshot / probe")
    ap.add_argument("--conf", type=float, default=0.25, help="detector confidence used for precision/recall")
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--clip-model", default=None, help="smoke tests only")
    ap.add_argument("--clip-pretrained", default="default", help="smoke tests only ('none')")
    a = ap.parse_args()

    sets = {}
    for name, folder in (("synthetic", os.path.join(config.DATA, "scenes", "test")),
                         ("real", os.path.join(config.DATA, "test_scenes"))):
        if os.path.isdir(os.path.join(folder, "images")):
            sets[name] = load_set(folder)[:a.limit] if a.limit else load_set(folder)
    if not sets:
        sys.exit("No test scenes. Run synth_scenes.py, or put real photos in data/test_scenes/images + labels.")

    predictor = None
    if a.clip_model:
        from predictor import Predictor
        predictor = Predictor(a.method or "zeroshot", model_name=a.clip_model,
                              pretrained=None if a.clip_pretrained == "none" else a.clip_pretrained)
    out_dir = os.path.join(config.OUT, "eval_multi")
    all_res = {}
    for det in a.detectors:
        ex = MultiSignExplainer(det, method=a.method, predictor=predictor, det_kw={"conf": 0.05})
        predictor = ex.pred                       # load CLIP once, share between detectors
        for ts, items in sets.items():
            print(f"== {det} on {ts} ({len(items)} photos)")
            m = evaluate(ex, items, a.conf, os.path.join(out_dir, "examples", f"{ts}_{det}"))
            all_res[(ts, det)] = m
            d = m["detection"]
            print(f"   AP50 {d['AP50']:.3f}  recall {d['recall']:.3f}  per-sign acc {m['per_sign_accuracy'].get('all', 0):.3f}"
                  f"  whole-photo {m['per_photo_all_correct']:.3f}")
    os.makedirs(out_dir, exist_ok=True)
    json.dump({f"{k[0]}|{k[1]}": v for k, v in all_res.items()}, open(os.path.join(out_dir, "metrics.json"), "w"), indent=2)
    write_md(all_res, os.path.join(out_dir, "results_multi.md"))
    print(f"-> {out_dir}/results_multi.md  (example pictures in {out_dir}/examples/)")
    if "real" not in sets:
        print("NOTE: synthetic scenes only. Label ~50 real street photos for honest numbers (see README).")


if __name__ == "__main__":
    main()
